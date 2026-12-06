//! Real-time, connection-pool-safe custom dictionary & stop-word synchronization
//! across ALL PostgreSQL backends — WITHOUT reconnecting or restarting pools!
//!
//! Architecture (Triple-Layer Sync):
//!
//! 1. **Shared Memory Epoch Table (`PgAtomic`, when in `shared_preload_libraries`)**
//!    - Fixed-size lock-free table of per-database `AtomicU64` epochs in Postgres
//!      shared memory.
//!    - Hot-path check: a single `AtomicU64::load(Acquire)` (~1 nanosecond).
//!    - Bumped inside `XACT_EVENT_COMMIT` callback (AFTER transaction commit) so
//!      other pooled backends always read the newly committed snapshot.
//!
//! 2. **PostgreSQL Shared Invalidation (`CacheInvalidateRelcacheByRelid` +
//!    `CacheRegisterRelcacheCallback` + `AcceptInvalidationMessages`)**
//!    - Active ALWAYS, even when `pg_gse` is NOT in `shared_preload_libraries`!
//!    - Statement-level triggers on `pg_gse_custom_word` and `pg_gse_stop_word`
//!      call `CacheInvalidateRelcacheByRelid(table_oid)`. Postgres queues the
//!      sinval message until `COMMIT` and broadcasts it to EVERY backend in the
//!      cluster automatically (and drops it on `ROLLBACK`).
//!    - Hot-path check when not preloaded: `AcceptInvalidationMessages()` (~5ns
//!      shared-memory head==tail check) + local `AtomicBool`.
//!
//! 3. **Transaction, Savepoint, & MVCC Isolation Safety**
//!    - Modifying session sees its own uncommitted changes immediately (local
//!      dirty flag set inside the trigger).
//!    - On `ROLLBACK` (`XACT_EVENT_ABORT`) or `ROLLBACK TO SAVEPOINT`
//!      (`SUBXACT_EVENT_ABORT_SUB`), local dirty flag is re-armed so rolled-back
//!      words are evicted immediately.
//!    - Under `REPEATABLE READ` / `SERIALIZABLE` (`IsolationUsesXactSnapshot()`),
//!      reloads use the current transaction snapshot without advancing the cached
//!      epoch past commits invisible to that snapshot, ensuring the next
//!      transaction sees newly committed words.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use pgrx::pg_sys;
use pgrx::prelude::*;
use pgrx::{pg_shmem_init, PGRXSharedMemory, PgAtomic};

// Standard PostgreSQL sinval C API (utils/inval.h, stable across PG 14-18).
extern "C-unwind" {
    fn AcceptInvalidationMessages();
    fn CacheInvalidateRelcacheByRelid(relid: pg_sys::Oid);
    fn CacheRegisterRelcacheCallback(
        func: Option<unsafe extern "C-unwind" fn(arg: pg_sys::Datum, relid: pg_sys::Oid)>,
        arg: pg_sys::Datum,
    );
}

#[inline]
fn isolation_uses_xact_snapshot() -> bool {
    // Matches PostgreSQL's `#define IsolationUsesXactSnapshot() (XactIsoLevel >= XACT_REPEATABLE_READ)`
    unsafe { pg_sys::XactIsoLevel >= pg_sys::XACT_REPEATABLE_READ as i32 }
}

use crate::gse::dat::CustomDictOverlay;
use crate::gse::stopwords::CustomStopOverlay;
use crate::gse::{GseEngine, BASE_DICT};
use crate::guc;

const SHMEM_DB_SLOTS: usize = 64;

/// Lock-free shared-memory epoch table for per-database dict & stop-word invalidation.
#[repr(C)]
pub struct ShmemSyncState {
    initialized: AtomicBool,
    global_dict_epoch: AtomicU64,
    global_stop_epoch: AtomicU64,
    db_oids: [AtomicU32; SHMEM_DB_SLOTS],
    dict_epochs: [AtomicU64; SHMEM_DB_SLOTS],
    stop_epochs: [AtomicU64; SHMEM_DB_SLOTS],
}

unsafe impl PGRXSharedMemory for ShmemSyncState {}

impl Default for ShmemSyncState {
    fn default() -> Self {
        Self {
            initialized: AtomicBool::new(true),
            global_dict_epoch: AtomicU64::new(1),
            global_stop_epoch: AtomicU64::new(1),
            db_oids: std::array::from_fn(|_| AtomicU32::new(0)),
            dict_epochs: std::array::from_fn(|_| AtomicU64::new(1)),
            stop_epochs: std::array::from_fn(|_| AtomicU64::new(1)),
        }
    }
}

impl ShmemSyncState {
    fn find_or_claim_slot(&self, db_oid: u32) -> Option<usize> {
        if db_oid == 0 {
            return None;
        }
        let start = (db_oid as usize) % SHMEM_DB_SLOTS;
        for probe in 0..SHMEM_DB_SLOTS {
            let idx = (start + probe) % SHMEM_DB_SLOTS;
            let cur = self.db_oids[idx].load(Ordering::Acquire);
            if cur == db_oid {
                return Some(idx);
            }
            if cur == 0 {
                match self.db_oids[idx].compare_exchange(
                    0,
                    db_oid,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return Some(idx),
                    Err(actual) if actual == db_oid => return Some(idx),
                    Err(_) => continue,
                }
            }
        }
        None
    }

    #[inline]
    fn current_dict_epoch(&self, db_oid: u32) -> u64 {
        let g = self.global_dict_epoch.load(Ordering::Acquire);
        if let Some(idx) = self.find_or_claim_slot(db_oid) {
            self.dict_epochs[idx]
                .load(Ordering::Acquire)
                .wrapping_add(g)
        } else {
            g
        }
    }

    #[inline]
    fn current_stop_epoch(&self, db_oid: u32) -> u64 {
        let g = self.global_stop_epoch.load(Ordering::Acquire);
        if let Some(idx) = self.find_or_claim_slot(db_oid) {
            self.stop_epochs[idx]
                .load(Ordering::Acquire)
                .wrapping_add(g)
        } else {
            g
        }
    }

    fn bump_dict_epoch(&self, db_oid: u32) -> u64 {
        if let Some(idx) = self.find_or_claim_slot(db_oid) {
            self.dict_epochs[idx].fetch_add(1, Ordering::Release);
        } else {
            self.global_dict_epoch.fetch_add(1, Ordering::Release);
        }
        self.current_dict_epoch(db_oid)
    }

    fn bump_stop_epoch(&self, db_oid: u32) -> u64 {
        if let Some(idx) = self.find_or_claim_slot(db_oid) {
            self.stop_epochs[idx].fetch_add(1, Ordering::Release);
        } else {
            self.global_stop_epoch.fetch_add(1, Ordering::Release);
        }
        self.current_stop_epoch(db_oid)
    }
}

static SHMEM_SYNC: PgAtomic<ShmemSyncState> = unsafe { PgAtomic::new(c"pg_gse_sync_state") };
static SHMEM_ENABLED: AtomicBool = AtomicBool::new(false);

// Backend-local invalidation flags (safe to write inside Postgres C callbacks).
static LOCAL_DICT_DIRTY: AtomicBool = AtomicBool::new(true);
static LOCAL_STOP_DIRTY: AtomicBool = AtomicBool::new(true);
static LOCAL_DICT_LOADED: AtomicBool = AtomicBool::new(false);
static LOCAL_STOP_LOADED: AtomicBool = AtomicBool::new(false);

// Cached OIDs of `pg_gse_custom_word` and `pg_gse_stop_word` for fast sinval matching.
static CUSTOM_WORD_OID: AtomicU32 = AtomicU32::new(0);
static STOP_WORD_OID: AtomicU32 = AtomicU32::new(0);

// Tracks whether the current in-progress transaction modified custom dict / stop words.
static TXN_DICT_MODIFIED: AtomicBool = AtomicBool::new(false);
static TXN_STOP_MODIFIED: AtomicBool = AtomicBool::new(false);

// Last synced epochs observed by this backend.
static LOCAL_DICT_EPOCH: AtomicU64 = AtomicU64::new(0);
static LOCAL_STOP_EPOCH: AtomicU64 = AtomicU64::new(0);

// Re-entrancy guard (never recurse into SPI during reload).
static IN_RELOAD: AtomicBool = AtomicBool::new(false);

// Backend-local GSE engine holding dynamic custom overlays.
thread_local! {
    static ENGINE: RefCell<GseEngine> = RefCell::new(GseEngine::new());
}

/// Snapshot of runtime dictionary sync diagnostics.
pub struct DictSyncStatus {
    pub dict_epoch: u64,
    pub stop_epoch: u64,
    pub shmem_enabled: bool,
    pub base_word_count: usize,
    pub custom_word_count: usize,
    pub deleted_word_count: usize,
    pub base_stop_count: usize,
    pub custom_stop_added: usize,
    pub custom_stop_disabled: usize,
    pub dict_loaded: bool,
    pub stop_loaded: bool,
}

#[inline]
fn my_db_oid() -> u32 {
    unsafe { pg_sys::MyDatabaseId.to_u32() }
}

#[inline]
pub fn is_shmem_enabled() -> bool {
    SHMEM_ENABLED.load(Ordering::Acquire)
}

/// Called from `_PG_init()`. Sets up shared memory (if preloaded), relcache
/// sinval callback, and transaction/subtransaction lifecycle callbacks.
pub fn init_sync_hooks() {
    unsafe {
        if pg_sys::process_shared_preload_libraries_in_progress {
            #[allow(unexpected_cfgs)]
            {
                pg_shmem_init!(SHMEM_SYNC);
            }
            SHMEM_ENABLED.store(true, Ordering::Release);
        }

        CacheRegisterRelcacheCallback(Some(gse_relcache_callback), pg_sys::Datum::from(0));
        pg_sys::RegisterXactCallback(Some(gse_xact_callback), std::ptr::null_mut());
        pg_sys::RegisterSubXactCallback(Some(gse_subxact_callback), std::ptr::null_mut());
    }
}

/// PostgreSQL relcache invalidation callback: fires in EVERY backend when
/// `pg_gse_custom_word` or `pg_gse_stop_word` is modified and committed (or
/// when the sinval queue overflows with `relid == InvalidOid`).
///
/// Must do NO allocations and NO SPI — only flip atomic flags.
unsafe extern "C-unwind" fn gse_relcache_callback(_arg: pg_sys::Datum, relid: pg_sys::Oid) {
    let oid = relid.to_u32();
    if oid == 0 {
        // Sinval queue reset: conservatively mark both dirty.
        LOCAL_DICT_DIRTY.store(true, Ordering::Release);
        LOCAL_STOP_DIRTY.store(true, Ordering::Release);
        return;
    }
    let cw_oid = CUSTOM_WORD_OID.load(Ordering::Acquire);
    if cw_oid == 0 || oid == cw_oid {
        LOCAL_DICT_DIRTY.store(true, Ordering::Release);
    }
    let sw_oid = STOP_WORD_OID.load(Ordering::Acquire);
    if sw_oid == 0 || oid == sw_oid {
        LOCAL_STOP_DIRTY.store(true, Ordering::Release);
    }
}

/// PostgreSQL top-level transaction callback.
///
/// - On `COMMIT`: bumps shared-memory epoch AFTER commit visibility so other
///   pooled backends reload the newly committed rows with zero race condition.
/// - On `ABORT`: evicts uncommitted changes on this backend by marking dirty.
unsafe extern "C-unwind" fn gse_xact_callback(
    event: pg_sys::XactEvent::Type,
    _arg: *mut std::ffi::c_void,
) {
    match event {
        pg_sys::XactEvent::XACT_EVENT_COMMIT | pg_sys::XactEvent::XACT_EVENT_PARALLEL_COMMIT => {
            let db = my_db_oid();
            if TXN_DICT_MODIFIED.swap(false, Ordering::AcqRel) && is_shmem_enabled() {
                SHMEM_SYNC.get().bump_dict_epoch(db);
            }
            if TXN_STOP_MODIFIED.swap(false, Ordering::AcqRel) && is_shmem_enabled() {
                SHMEM_SYNC.get().bump_stop_epoch(db);
            }
        }
        pg_sys::XactEvent::XACT_EVENT_ABORT | pg_sys::XactEvent::XACT_EVENT_PARALLEL_ABORT => {
            if TXN_DICT_MODIFIED.swap(false, Ordering::AcqRel) {
                LOCAL_DICT_DIRTY.store(true, Ordering::Release);
            }
            if TXN_STOP_MODIFIED.swap(false, Ordering::AcqRel) {
                LOCAL_STOP_DIRTY.store(true, Ordering::Release);
            }
        }
        _ => {}
    }
}

/// PostgreSQL subtransaction callback (handles `ROLLBACK TO SAVEPOINT`).
unsafe extern "C-unwind" fn gse_subxact_callback(
    event: pg_sys::SubXactEvent::Type,
    _my_subid: pg_sys::SubTransactionId,
    _parent_subid: pg_sys::SubTransactionId,
    _arg: *mut std::ffi::c_void,
) {
    if event == pg_sys::SubXactEvent::SUBXACT_EVENT_ABORT_SUB {
        if TXN_DICT_MODIFIED.load(Ordering::Acquire) {
            LOCAL_DICT_DIRTY.store(true, Ordering::Release);
        }
        if TXN_STOP_MODIFIED.load(Ordering::Acquire) {
            LOCAL_STOP_DIRTY.store(true, Ordering::Release);
        }
    }
}

/// Notify the cluster that `pg_gse_custom_word` changed (called from the
/// statement trigger or manual sync).
pub fn notify_custom_word_change(table_oid: Option<pg_sys::Oid>) {
    LOCAL_DICT_DIRTY.store(true, Ordering::Release);
    TXN_DICT_MODIFIED.store(true, Ordering::Release);
    if let Some(oid) = table_oid {
        let raw = oid.to_u32();
        if raw != 0 {
            CUSTOM_WORD_OID.store(raw, Ordering::Release);
            unsafe {
                CacheInvalidateRelcacheByRelid(oid);
            }
        }
    } else {
        let raw = CUSTOM_WORD_OID.load(Ordering::Acquire);
        if raw != 0 {
            unsafe {
                CacheInvalidateRelcacheByRelid(pg_sys::Oid::from(raw));
            }
        }
    }
}

/// Notify the cluster that `pg_gse_stop_word` changed.
pub fn notify_stop_word_change(table_oid: Option<pg_sys::Oid>) {
    LOCAL_STOP_DIRTY.store(true, Ordering::Release);
    TXN_STOP_MODIFIED.store(true, Ordering::Release);
    if let Some(oid) = table_oid {
        let raw = oid.to_u32();
        if raw != 0 {
            STOP_WORD_OID.store(raw, Ordering::Release);
            unsafe {
                CacheInvalidateRelcacheByRelid(oid);
            }
        }
    } else {
        let raw = STOP_WORD_OID.load(Ordering::Acquire);
        if raw != 0 {
            unsafe {
                CacheInvalidateRelcacheByRelid(pg_sys::Oid::from(raw));
            }
        }
    }
}

/// Ensure this backend's custom dictionary and stop words are up to date, then
/// invoke `f(&GseEngine)`.
///
/// Fast path when nothing changed: ~1ns (with Shmem) or ~5ns (sinval check).
#[inline]
pub fn with_fresh_engine<R, F: FnOnce(&GseEngine) -> R>(f: F) -> R {
    if guc::current_auto_sync()
        || !LOCAL_DICT_LOADED.load(Ordering::Acquire)
        || !LOCAL_STOP_LOADED.load(Ordering::Acquire)
    {
        ensure_fresh(false);
    }
    ENGINE.with(|cell| f(&cell.borrow()))
}

/// Force an immediate reload of both `pg_gse_custom_word` and `pg_gse_stop_word`
/// in this backend AND broadcast invalidation to all other backends in the pool.
pub fn force_sync_all() -> bool {
    let ok = ensure_fresh(true);
    let db = my_db_oid();
    if is_shmem_enabled() {
        let new_d = SHMEM_SYNC.get().bump_dict_epoch(db);
        let new_s = SHMEM_SYNC.get().bump_stop_epoch(db);
        LOCAL_DICT_EPOCH.store(new_d, Ordering::Release);
        LOCAL_STOP_EPOCH.store(new_s, Ordering::Release);
    }
    let cw = CUSTOM_WORD_OID.load(Ordering::Acquire);
    if cw != 0 {
        unsafe {
            CacheInvalidateRelcacheByRelid(pg_sys::Oid::from(cw));
        }
    }
    let sw = STOP_WORD_OID.load(Ordering::Acquire);
    if sw != 0 {
        unsafe {
            CacheInvalidateRelcacheByRelid(pg_sys::Oid::from(sw));
        }
    }
    ok
}

/// Check freshness and reload custom dict / stop words from SPI if stale.
pub fn ensure_fresh(force: bool) -> bool {
    // Never attempt SPI outside a valid transaction state or recursively.
    if unsafe { !pg_sys::IsTransactionState() } {
        return false;
    }
    if IN_RELOAD.swap(true, Ordering::AcqRel) {
        return false;
    }
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            IN_RELOAD.store(false, Ordering::Release);
        }
    }
    let _guard = Guard;

    let shmem = is_shmem_enabled();
    let db = my_db_oid();

    // Always process pending sinval messages when not preloaded (~5ns no-op when empty).
    if !shmem {
        unsafe {
            AcceptInvalidationMessages();
        }
    }

    let shmem_dict_epoch = if shmem {
        SHMEM_SYNC.get().current_dict_epoch(db)
    } else {
        0
    };
    let shmem_stop_epoch = if shmem {
        SHMEM_SYNC.get().current_stop_epoch(db)
    } else {
        0
    };

    let need_dict = force
        || !LOCAL_DICT_LOADED.load(Ordering::Acquire)
        || LOCAL_DICT_DIRTY.load(Ordering::Acquire)
        || (shmem && shmem_dict_epoch != LOCAL_DICT_EPOCH.load(Ordering::Acquire));

    let need_stop = force
        || !LOCAL_STOP_LOADED.load(Ordering::Acquire)
        || LOCAL_STOP_DIRTY.load(Ordering::Acquire)
        || (shmem && shmem_stop_epoch != LOCAL_STOP_EPOCH.load(Ordering::Acquire));

    if !need_dict && !need_stop {
        return true;
    }

    let uses_xact_snap = isolation_uses_xact_snapshot();

    if need_dict {
        if let Some((oid, overlay)) = load_custom_words_from_db() {
            CUSTOM_WORD_OID.store(oid, Ordering::Release);
            ENGINE.with(|cell| {
                cell.borrow_mut().replace_custom_dict(overlay);
            });
            LOCAL_DICT_LOADED.store(true, Ordering::Release);
            // Under REPEATABLE READ / SERIALIZABLE, a concurrent commit may not be
            // visible to this transaction's snapshot yet — keep dirty for next txn!
            if !uses_xact_snap {
                LOCAL_DICT_DIRTY.store(false, Ordering::Release);
                if shmem {
                    LOCAL_DICT_EPOCH.store(shmem_dict_epoch, Ordering::Release);
                }
            }
        } else {
            // Table doesn't exist yet (e.g. during extension bootstrap); keep clean until next sinval.
            LOCAL_DICT_DIRTY.store(false, Ordering::Release);
        }
    }

    if need_stop {
        if let Some((oid, overlay)) = load_stop_words_from_db() {
            STOP_WORD_OID.store(oid, Ordering::Release);
            ENGINE.with(|cell| {
                cell.borrow_mut().replace_custom_stop(overlay);
            });
            LOCAL_STOP_LOADED.store(true, Ordering::Release);
            if !uses_xact_snap {
                LOCAL_STOP_DIRTY.store(false, Ordering::Release);
                if shmem {
                    LOCAL_STOP_EPOCH.store(shmem_stop_epoch, Ordering::Release);
                }
            }
        } else {
            LOCAL_STOP_DIRTY.store(false, Ordering::Release);
        }
    }

    true
}

/// Resolve the schema where `pg_gse` is installed (works even with `search_path = ''`!),
/// and return `(table_oid, qualified_sql_ident)` for `table_name`.
fn resolve_extension_table(table_name: &str) -> Option<(u32, String)> {
    // Query pg_catalog directly so `SET search_path = ''` never breaks dict sync.
    let sql = format!(
        "SELECT c.oid::oid, pg_catalog.quote_ident(n.nspname) || '.' || pg_catalog.quote_ident(c.relname) \
         FROM pg_catalog.pg_class c \
         JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace \
         LEFT JOIN pg_catalog.pg_extension e ON e.extname = 'pg_gse' \
         WHERE c.relname = '{}' AND c.relkind IN ('r', 'p', 'v', 'm') \
         ORDER BY (c.relnamespace = e.extnamespace) DESC NULLS LAST, \
                  (n.nspname = 'public') DESC \
         LIMIT 1",
        table_name
    );

    Spi::connect(|client| {
        let tup_table = client.select(&sql, Some(1), &[]).ok()?;
        let row = tup_table.into_iter().next()?;
        let oid: pg_sys::Oid = row.get::<pg_sys::Oid>(1).ok()??;
        let ident: String = row.get::<String>(2).ok()??;
        Some((oid.to_u32(), ident))
    })
}

fn load_custom_words_from_db() -> Option<(u32, CustomDictOverlay)> {
    let (oid, qualified) = resolve_extension_table("pg_gse_custom_word")?;
    let sql = format!(
        "SELECT word, tf::float8, COALESCE(pos, 'n'), COALESCE(enabled, true) FROM {}",
        qualified
    );
    let rows: Vec<(String, f64, String, bool)> = Spi::connect(|client| {
        let tup_table = match client.select(&sql, None, &[]) {
            Ok(t) => t,
            Err(_) => {
                // Backwards compatibility if an older table schema lacks `enabled`.
                let fallback = format!(
                    "SELECT word, tf::float8, COALESCE(pos, 'n'), true FROM {}",
                    qualified
                );
                client.select(&fallback, None, &[]).ok()?
            }
        };
        let mut out = Vec::new();
        for row in tup_table {
            let word: Option<String> = row.get(1).ok().flatten();
            let tf: Option<f64> = row.get(2).ok().flatten();
            let pos: Option<String> = row.get(3).ok().flatten();
            let enabled: Option<bool> = row.get(4).ok().flatten();
            if let Some(w) = word {
                out.push((
                    w,
                    tf.unwrap_or(100.0),
                    pos.unwrap_or_else(|| "n".to_string()),
                    enabled.unwrap_or(true),
                ));
            }
        }
        Some(out)
    })?;

    let overlay = CustomDictOverlay::from_rows(
        &BASE_DICT,
        rows.iter()
            .map(|(w, tf, pos, en)| (w.as_str(), *tf, pos.as_str(), *en)),
    );
    Some((oid, overlay))
}

fn load_stop_words_from_db() -> Option<(u32, CustomStopOverlay)> {
    let (oid, qualified) = resolve_extension_table("pg_gse_stop_word")?;
    let sql = format!("SELECT word, COALESCE(enabled, true) FROM {}", qualified);
    let rows: Vec<(String, bool)> = Spi::connect(|client| {
        let tup_table = client.select(&sql, None, &[]).ok()?;
        let mut out = Vec::new();
        for row in tup_table {
            let word: Option<String> = row.get(1).ok().flatten();
            let enabled: Option<bool> = row.get(2).ok().flatten();
            if let Some(w) = word {
                out.push((w, enabled.unwrap_or(true)));
            }
        }
        Some(out)
    })?;

    let overlay = CustomStopOverlay::from_rows(rows.iter().map(|(w, en)| (w.as_str(), *en)));
    Some((oid, overlay))
}

/// Return current runtime diagnostics for `gse_dict_status()`.
pub fn current_status() -> DictSyncStatus {
    with_fresh_engine(|eng| {
        let shmem = is_shmem_enabled();
        let db = my_db_oid();
        let dict_epoch = if shmem {
            SHMEM_SYNC.get().current_dict_epoch(db)
        } else {
            LOCAL_DICT_EPOCH.load(Ordering::Acquire)
        };
        let stop_epoch = if shmem {
            SHMEM_SYNC.get().current_stop_epoch(db)
        } else {
            LOCAL_STOP_EPOCH.load(Ordering::Acquire)
        };
        DictSyncStatus {
            dict_epoch,
            stop_epoch,
            shmem_enabled: shmem,
            base_word_count: BASE_DICT.word_count(),
            custom_word_count: eng.custom_dict.custom_word_count(),
            deleted_word_count: eng.custom_dict.deleted_word_count(),
            base_stop_count: crate::gse::BASE_STOP_WORDS.word_count(),
            custom_stop_added: eng.custom_stop.added_count(),
            custom_stop_disabled: eng.custom_stop.disabled_count(),
            dict_loaded: LOCAL_DICT_LOADED.load(Ordering::Acquire),
            stop_loaded: LOCAL_STOP_LOADED.load(Ordering::Acquire),
        }
    })
}

/// Resolve the schema-qualified name of an extension table for SQL helper mutations.
pub fn extension_table_ident(table_name: &str) -> Option<String> {
    resolve_extension_table(table_name).map(|(_, ident)| ident)
}
