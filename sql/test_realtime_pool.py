#!/usr/bin/env python3
"""
Live multi-connection pool verification for pg_gse real-time custom dictionary
and stop-word synchronization WITHOUT reconnecting pooled connections.

Opens two persistent psql sessions (Conn A = writer, Conn B = long-lived pooled
reader). Verifies that Conn B's `pg_backend_pid()` NEVER changes across the
entire test, yet every INSERT, UPDATE, DELETE, TRUNCATE, built-in word
suppression, custom stop word change, ROLLBACK, SAVEPOINT rollback,
REPEATABLE READ isolation transition, and `SET search_path = ''` works in real
time with zero reconnects and zero manual `gse_sync_custom_word()` calls!
"""

import os
import subprocess
import sys


class PersistentPsql:
    def __init__(self, psql_bin: str, host: str, port: int, db: str):
        self.proc = subprocess.Popen(
            [psql_bin, "-X", "-h", host, "-p", str(port), "-d", db, "-q", "-t", "-A"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._sentinel_id = 0

    def query(self, sql: str) -> list[str]:
        self._sentinel_id += 1
        marker = f"__PG_GSE_END_{self._sentinel_id}__"
        self.proc.stdin.write(f"{sql};\nSELECT '{marker}';\n")
        self.proc.stdin.flush()
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read()
                raise RuntimeError(f"psql exited unexpectedly while running: {sql}\nstderr: {err}")
            line = line.rstrip("\r\n")
            if line == marker:
                break
            lines.append(line)
        return lines

    def scalar(self, sql: str) -> str:
        res = [l for l in self.query(sql) if l != ""]
        return res[-1] if res else ""

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write("\\q\n")
                self.proc.stdin.flush()
            except Exception:
                pass
            self.proc.wait(timeout=5)


def assert_eq(label: str, got, expected):
    if got != expected:
        raise AssertionError(f"FAIL [{label}]: got={got!r}, expected={expected!r}")
    print(f"PASS [{label}]")


def main():
    psql_bin = os.environ.get("PSQL_BIN", "psql")
    host = os.environ.get("PGHOST", "/tmp")
    port = int(os.environ.get("PGPORT", "55432"))
    db = os.environ.get("PGDATABASE", "postgres")
    expect_shmem = os.environ.get("EXPECT_SHMEM", "")

    conn_a = PersistentPsql(psql_bin, host, port, db)
    conn_b = PersistentPsql(psql_bin, host, port, db)

    try:
        conn_a.query("CREATE EXTENSION IF NOT EXISTS pg_gse")
        conn_a.query("TRUNCATE pg_gse_custom_word")
        conn_a.query("TRUNCATE pg_gse_stop_word")

        pid_a = conn_a.scalar("SELECT pg_backend_pid()")
        pid_b = conn_b.scalar("SELECT pg_backend_pid()")
        assert pid_a != pid_b, f"Expected two distinct backend PIDs, got {pid_a} == {pid_b}"
        print(f"Connected two persistent backends: Conn A PID={pid_a}, Conn B PID={pid_b}")

        if expect_shmem in ("t", "f"):
            shmem_b = conn_b.scalar("SELECT shmem_enabled FROM gse_dict_status()")
            assert_eq("shmem_mode", shmem_b, expect_shmem)

        # Warm up Conn B (pooled connection already initialized and caching OIDs!)
        before = conn_b.scalar("SELECT '超弦量子引擎' = ANY(gse_cut('新一代超弦量子引擎发布'))")
        assert_eq("before_insert_not_single_word", before, "f")

        # 1) Conn A inserts custom word (NO gse_sync_custom_word() call!)
        conn_a.query("INSERT INTO pg_gse_custom_word(word, tf, pos) VALUES ('超弦量子引擎', 8000, 'nz')")

        # Conn B MUST see it immediately WITHOUT reconnecting!
        assert_eq("conn_b_same_pid_1", conn_b.scalar("SELECT pg_backend_pid()"), pid_b)
        after_ins = conn_b.scalar("SELECT '超弦量子引擎' = ANY(gse_cut('新一代超弦量子引擎发布'))")
        assert_eq("realtime_insert_visible_in_pool", after_ins, "t")
        after_tsv = conn_b.scalar(
            "SELECT to_tsvector('gse_chinese', '新一代超弦量子引擎发布') @@ to_tsquery('gse_chinese', '超弦量子引擎')"
        )
        assert_eq("realtime_insert_tsvector_match", after_tsv, "t")
        after_pos = conn_b.scalar(
            "SELECT pos FROM gse_pos('新一代超弦量子引擎发布') WHERE token = '超弦量子引擎'"
        )
        assert_eq("realtime_insert_custom_pos", after_pos, "nz")

        # 2) Conn A updates custom word POS -> Conn B sees updated POS without reconnect
        conn_a.query("UPDATE pg_gse_custom_word SET pos = 'nt' WHERE word = '超弦量子引擎'")
        upd_pos = conn_b.scalar(
            "SELECT pos FROM gse_pos('新一代超弦量子引擎发布') WHERE token = '超弦量子引擎'"
        )
        assert_eq("realtime_update_pos_visible_in_pool", upd_pos, "nt")

        # 3) Conn A suppresses a built-in dictionary word ('自然语言') via gse_delete_word
        conn_a.query("SELECT gse_delete_word('自然语言')")
        suppressed = conn_b.scalar("SELECT '自然语言' = ANY(gse_cut('自然语言处理'))")
        assert_eq("realtime_suppress_builtin_word", suppressed, "f")
        split_ok = conn_b.scalar(
            "SELECT ('自然' = ANY(gse_cut('自然语言处理'))) AND ('语言' = ANY(gse_cut('自然语言处理')))"
        )
        assert_eq("realtime_suppress_builtin_splits_cleanly", split_ok, "t")

        # 4) Transaction isolation & ROLLBACK safety
        conn_a.query("BEGIN")
        conn_a.query("INSERT INTO pg_gse_custom_word(word, tf, pos) VALUES ('回滚隔离词', 9000, 'n')")
        # Conn A sees its own uncommitted insert
        a_uncommitted = conn_a.scalar("SELECT '回滚隔离词' = ANY(gse_cut('测试回滚隔离词效果'))")
        assert_eq("txn_uncommitted_visible_to_writer", a_uncommitted, "t")
        # Conn B MUST NOT see uncommitted insert
        b_uncommitted = conn_b.scalar("SELECT '回滚隔离词' = ANY(gse_cut('测试回滚隔离词效果'))")
        assert_eq("txn_uncommitted_hidden_from_pool", b_uncommitted, "f")
        # Now ROLLBACK Conn A
        conn_a.query("ROLLBACK")
        a_rolled_back = conn_a.scalar("SELECT '回滚隔离词' = ANY(gse_cut('测试回滚隔离词效果'))")
        assert_eq("txn_rollback_evicted_on_writer", a_rolled_back, "f")
        b_rolled_back = conn_b.scalar("SELECT '回滚隔离词' = ANY(gse_cut('测试回滚隔离词效果'))")
        assert_eq("txn_rollback_hidden_from_pool", b_rolled_back, "f")

        # 5) SAVEPOINT + ROLLBACK TO SAVEPOINT safety
        conn_a.query("BEGIN")
        conn_a.query("SAVEPOINT sp1")
        conn_a.query("INSERT INTO pg_gse_custom_word(word, tf, pos) VALUES ('保存点测试词', 9000, 'n')")
        assert_eq(
            "savepoint_visible_before_rollback",
            conn_a.scalar("SELECT '保存点测试词' = ANY(gse_cut('验证保存点测试词功能'))"),
            "t",
        )
        conn_a.query("ROLLBACK TO SAVEPOINT sp1")
        assert_eq(
            "savepoint_evicted_after_rollback",
            conn_a.scalar("SELECT '保存点测试词' = ANY(gse_cut('验证保存点测试词功能'))"),
            "f",
        )
        conn_a.query("COMMIT")

        # 6) REPEATABLE READ MVCC isolation safety!
        conn_b.query("BEGIN ISOLATION LEVEL REPEATABLE READ")
        # Establish snapshot in Conn B
        assert_eq(
            "rr_snapshot_before",
            conn_b.scalar("SELECT '可重复读新词' = ANY(gse_cut('检验可重复读新词行为'))"),
            "f",
        )
        # Conn A inserts & commits AFTER Conn B's RR snapshot started
        conn_a.query("INSERT INTO pg_gse_custom_word(word, tf, pos) VALUES ('可重复读新词', 9000, 'n')")
        # Inside Conn B's RR snapshot, it should NOT see the later commit yet
        assert_eq(
            "rr_snapshot_isolated",
            conn_b.scalar("SELECT '可重复读新词' = ANY(gse_cut('检验可重复读新词行为'))"),
            "f",
        )
        # Once Conn B finishes its RR txn, the VERY NEXT query MUST reload and see it!
        conn_b.query("COMMIT")
        assert_eq(
            "rr_after_commit_reloads_realtime",
            conn_b.scalar("SELECT '可重复读新词' = ANY(gse_cut('检验可重复读新词行为'))"),
            "t",
        )

        # 7) TRUNCATE real-time sync across pool
        conn_a.query("TRUNCATE pg_gse_custom_word")
        assert_eq(
            "realtime_truncate_visible_in_pool",
            conn_b.scalar("SELECT '超弦量子引擎' = ANY(gse_cut('新一代超弦量子引擎发布'))"),
            "f",
        )
        # Built-in word '自然语言' is restored after TRUNCATE!
        assert_eq(
            "realtime_truncate_restores_builtin",
            conn_b.scalar("SELECT '自然语言' = ANY(gse_cut('自然语言处理'))"),
            "t",
        )

        # 8) Real-time custom stop words sync across pool (add + disable built-in)
        assert_eq("stop_before_add", conn_b.scalar("SELECT gse_is_stop('量子力学')"), "f")
        conn_a.query("SELECT gse_add_stop_word('量子力学')")
        assert_eq("realtime_stop_add_in_pool", conn_b.scalar("SELECT gse_is_stop('量子力学')"), "t")

        assert_eq("builtin_stop_before_disable", conn_b.scalar("SELECT gse_is_stop('的')"), "t")
        conn_a.query("SELECT gse_remove_stop_word('的')")
        assert_eq("realtime_stop_disable_builtin_in_pool", conn_b.scalar("SELECT gse_is_stop('的')"), "f")
        conn_a.query("TRUNCATE pg_gse_stop_word")
        assert_eq("realtime_stop_truncate_restores", conn_b.scalar("SELECT gse_is_stop('的')"), "t")

        # 9) Empty search_path safety (PgBouncer / hardened schemas)
        conn_a.query("INSERT INTO pg_gse_custom_word(word, tf, pos) VALUES ('安全路径词', 8000, 'nz')")
        conn_b.query("SET search_path = ''")
        assert_eq(
            "empty_search_path_realtime_sync",
            conn_b.scalar("SELECT '安全路径词' = ANY(public.gse_cut('测试安全路径词生效'))"),
            "t",
        )
        conn_b.query("RESET search_path")
        conn_a.query("TRUNCATE pg_gse_custom_word")

        # 10) Unsupervised gse_discover_words(auto_add => true) real-time pool sync!
        conn_a.query("DROP TABLE IF EXISTS pool_discover_corpus")
        conn_a.query("CREATE TABLE pool_discover_corpus (content text)")
        conn_a.query(
            """
            INSERT INTO pool_discover_corpus (content) VALUES
              ('专家指出，平台经济领域的算法共谋行为隐蔽性强。'),
              ('业内认为，治理算法共谋需要技术审查与合规指引。'),
              ('调研发现，利用动态定价实施算法共谋的风险正在上升。'),
              ('监管机构重点排查算法共谋与纵向垄断问题。'),
              ('针对大型科技企业的扼杀式收购，多国已建立审查机制。'),
              ('近年来，关于扼杀式收购的法律界定持续完善。'),
              ('风险投资界高度关注反垄断对扼杀式收购的审查标准。'),
              ('政策文件提出坚决防范扼杀式收购行为。')
            """
        )
        assert_eq(
            "discover_before_auto_add",
            conn_b.scalar("SELECT '算法共谋' = ANY(gse_cut('警惕算法共谋与扼杀式收购'))"),
            "f",
        )
        added_cnt = conn_a.scalar(
            "SELECT count(*) FROM gse_discover_words("
            "'SELECT content FROM pool_discover_corpus', 3, 1.5, 0.7, 6, 20, true) "
            "WHERE word IN ('算法共谋', '扼杀式收购') AND added"
        )
        assert_eq("discover_auto_add_count", added_cnt, "2")
        # Immediately visible on Conn B (same persistent PID, ZERO reconnect!)
        assert_eq(
            "discover_auto_add_realtime_in_pool_1",
            conn_b.scalar("SELECT '算法共谋' = ANY(gse_cut('警惕算法共谋与扼杀式收购'))"),
            "t",
        )
        assert_eq(
            "discover_auto_add_realtime_in_pool_2",
            conn_b.scalar("SELECT '扼杀式收购' = ANY(gse_cut('警惕算法共谋与扼杀式收购'))"),
            "t",
        )
        conn_a.query("DROP TABLE pool_discover_corpus")
        conn_a.query("TRUNCATE pg_gse_custom_word")

        # 11) Error-path unwind survival across pooled connections (regression for P0 panic="abort")
        # Invalid arguments must return clean SQL ERRORs without aborting backends or
        # disconnecting sibling pooled connection Conn B.
        for err_label, bad_sql, expected_substr in [
            ("err_tokenize_bad_mode", "SELECT * FROM gse_tokenize('测试', 'bad_mode');", "unknown mode"),
            ("err_set_mode_invalid", "SELECT gse_set_mode('非法值');", "unknown mode"),
            ("err_add_word_empty", "SELECT gse_add_word('');", "must not be empty"),
        ]:
            proc = subprocess.run(
                [psql_bin, "-X", "-h", host, "-p", str(port), "-d", db, "-v", "ON_ERROR_STOP=1", "-c", bad_sql],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15,
            )
            assert proc.returncode == 1, (
                f"FAIL [{err_label}]: expected psql rc=1 (SQL ERROR), got rc={proc.returncode}, stderr={proc.stderr!r}"
            )
            assert "ERROR:" in proc.stderr and expected_substr in proc.stderr, (
                f"FAIL [{err_label}]: unexpected stderr={proc.stderr!r}"
            )
            assert "server closed the connection unexpectedly" not in proc.stderr, (
                f"FAIL [{err_label}]: backend crashed instead of unwinding! stderr={proc.stderr!r}"
            )
            assert_eq(f"{err_label}_conn_b_survived", conn_b.scalar("SELECT pg_backend_pid()"), pid_b)
            print(f"PASS [{err_label}]")

        # Final verification: Conn B NEVER reconnected!
        assert_eq("conn_b_same_pid_final", conn_b.scalar("SELECT pg_backend_pid()"), pid_b)
        print("ALL REALTIME POOL TESTS PASSED (ZERO RECONNECTS)!")
    finally:
        conn_a.close()
        conn_b.close()


if __name__ == "__main__":
    main()
