//! High-speed zero-regex Unicode text classification, normalization, and
//! cleaning utilities mirroring and extending `go-ego/gse`'s `trim.go`.

use unicode_normalization::UnicodeNormalization;

/// Returns true if `c` is a CJK Unified Ideograph (main block, Ext A, Compatibility).
#[inline(always)]
pub fn is_han(c: char) -> bool {
    matches!(
        c,
        '\u{4E00}'..='\u{9FFF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2A6DF}'
            | '\u{2A700}'..='\u{2B73F}'
            | '\u{2B740}'..='\u{2B81F}'
            | '\u{2B820}'..='\u{2CEAF}'
            | '\u{3007}' // 〇
    )
}

#[inline(always)]
pub fn is_hiragana(c: char) -> bool {
    matches!(c, '\u{3040}'..='\u{309F}')
}

#[inline(always)]
pub fn is_katakana(c: char) -> bool {
    matches!(c, '\u{30A0}'..='\u{30FF}' | '\u{31F0}'..='\u{31FF}')
}

#[inline(always)]
pub fn is_hangul(c: char) -> bool {
    matches!(
        c,
        '\u{AC00}'..='\u{D7AF}' | '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}'
    )
}

/// Returns true if `c` is part of a CJK/multilingual script segmentable by the DAG.
#[inline(always)]
pub fn is_cjk_or_kana(c: char) -> bool {
    is_han(c) || is_hiragana(c) || is_katakana(c) || is_hangul(c)
}

/// Returns true if `c` is a Unicode emoji or pictograph.
#[inline(always)]
pub fn is_emoji(c: char) -> bool {
    matches!(
        c,
        '\u{1F300}'..='\u{1F9FF}'
            | '\u{1FA00}'..='\u{1FAFF}'
            | '\u{2600}'..='\u{26FF}'
            | '\u{2700}'..='\u{27BF}'
            | '\u{FE0E}'..='\u{FE0F}'
            | '\u{200D}'
    )
}

/// Returns true if `c` is punctuation or symbol (ASCII or CJK/Unicode).
#[inline(always)]
pub fn is_punct_or_symbol(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_punctuation();
    }
    if c.is_alphanumeric() || c.is_whitespace() {
        return false;
    }
    // CJK symbols & punctuation, fullwidth punctuation, general punctuation, box drawing, emojis.
    matches!(
        c,
        '\u{2000}'..='\u{206F}'
            | '\u{2100}'..='\u{27BF}'
            | '\u{2E00}'..='\u{2E7F}'
            | '\u{3000}'..='\u{303F}'
            | '\u{FE10}'..='\u{FE1F}'
            | '\u{FE30}'..='\u{FE6F}'
            | '\u{FF01}'..='\u{FF0F}'
            | '\u{FF1A}'..='\u{FF20}'
            | '\u{FF3B}'..='\u{FF40}'
            | '\u{FF5B}'..='\u{FF65}'
            | '\u{FFE0}'..='\u{FFEF}'
            | '\u{1F300}'..='\u{1FAFF}'
    ) || !c.is_alphanumeric()
}

/// Returns true if an entire token consists solely of punctuation / symbols.
#[inline]
pub fn is_all_punct(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_punct_or_symbol)
}

/// Returns true if an entire token consists solely of whitespace.
#[inline]
pub fn is_all_whitespace(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_whitespace() || c == '\u{3000}')
}

/// Normalize fullwidth ASCII letters/digits (`Ａ-Ｚ`, `ａ-ｚ`, `０-９`, fullwidth space)
/// to halfwidth ASCII, and optionally lowercase ASCII letters.
///
/// Fast path: if text has no fullwidth chars and doesn't need lowercasing, avoids extra work.
pub fn normalize_text(text: &str, normalize_width: bool, lowercase: bool) -> String {
    if !normalize_width && !lowercase {
        return text.to_string();
    }
    if normalize_width {
        let mut out = String::with_capacity(text.len());
        for c in text.chars() {
            match c {
                // Normalize fullwidth ASCII letters & digits only, preserving authentic
                // Chinese fullwidth punctuation (，！？：（）) for clean ts_headline output.
                '\u{FF10}'..='\u{FF19}' | '\u{FF21}'..='\u{FF3A}' | '\u{FF41}'..='\u{FF5A}' => {
                    let ascii = ((c as u32) - 0xFEE0) as u8 as char;
                    out.push(if lowercase {
                        ascii.to_ascii_lowercase()
                    } else {
                        ascii
                    });
                }
                '\u{3000}' => out.push(' '),
                c if c.is_ascii() => {
                    out.push(if lowercase { c.to_ascii_lowercase() } else { c });
                }
                c => {
                    // Use NFKC for halfwidth katakana & enclosed alphanumerics.
                    if ('\u{FF61}'..='\u{FF9F}').contains(&c)
                        || ('\u{2460}'..='\u{24FF}').contains(&c)
                    {
                        for nc in c.nfkc() {
                            out.push(if lowercase && nc.is_ascii() {
                                nc.to_ascii_lowercase()
                            } else {
                                nc
                            });
                        }
                    } else {
                        out.push(c);
                    }
                }
            }
        }
        out
    } else {
        // Lowercase ASCII only while preserving non-ASCII UTF-8 bytes verbatim.
        let mut out = String::with_capacity(text.len());
        for c in text.chars() {
            out.push(if c.is_ascii() {
                c.to_ascii_lowercase()
            } else {
                c
            });
        }
        out
    }
}

/// Strip HTML tags, `<script>`/`<style>` blocks, and decode common HTML entities
/// (mirrors `go-ego/gse` `FilterHtml`).
pub fn filter_html(input: &str) -> String {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;

    while i < len {
        if bytes[i] == b'<' {
            // Check for <script ...> or <style ...> blocks (case-insensitive).
            let rest = &input[i..];
            if starts_with_ignore_ascii_case(rest, "<script") {
                if let Some(end_rel) = find_ignore_ascii_case(&rest[7..], "</script>") {
                    i += 7 + end_rel + 9;
                    out.push(' ');
                    continue;
                }
            } else if starts_with_ignore_ascii_case(rest, "<style") {
                if let Some(end_rel) = find_ignore_ascii_case(&rest[6..], "</style>") {
                    i += 6 + end_rel + 8;
                    out.push(' ');
                    continue;
                }
            } else if let Some(comment_rest) = rest.strip_prefix("<!--") {
                if let Some(end_rel) = comment_rest.find("-->") {
                    i += 4 + end_rel + 3;
                    continue;
                }
            }

            // Skip until closing '>'.
            if let Some(gt) = input[i + 1..].find('>') {
                i = i + 1 + gt + 1;
                if !out.ends_with(' ') && !out.is_empty() {
                    out.push(' ');
                }
                continue;
            }
        }

        if bytes[i] == b'&' {
            if let Some(semi) = input[i + 1..].find(';') {
                if semi > 0 && semi <= 10 {
                    let entity = &input[i + 1..i + 1 + semi];
                    if let Some(decoded) = decode_html_entity(entity) {
                        out.push(decoded);
                        i = i + 1 + semi + 1;
                        continue;
                    }
                }
            }
        }

        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    // Collapse repeated spaces introduced by tag stripping.
    let mut collapsed = String::with_capacity(out.len());
    let mut prev_space = false;
    for c in out.trim().chars() {
        if c == ' ' || c == '\t' || c == '\n' || c == '\r' {
            if !prev_space {
                collapsed.push(' ');
                prev_space = true;
            }
        } else {
            collapsed.push(c);
            prev_space = false;
        }
    }
    collapsed
}

fn decode_html_entity(entity: &str) -> Option<char> {
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some(' '),
        s if s.starts_with("#x") || s.starts_with("#X") => u32::from_str_radix(&s[2..], 16)
            .ok()
            .and_then(char::from_u32),
        s if s.starts_with('#') => s[1..].parse::<u32>().ok().and_then(char::from_u32),
        _ => None,
    }
}

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len()
        && s.as_bytes()[..prefix.len()]
            .iter()
            .zip(prefix.as_bytes())
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
}

fn find_ignore_ascii_case(haystack: &str, needle: &str) -> Option<usize> {
    let nb = needle.as_bytes();
    let hb = haystack.as_bytes();
    if nb.is_empty() || nb.len() > hb.len() {
        return None;
    }
    for i in 0..=(hb.len() - nb.len()) {
        if hb[i..i + nb.len()]
            .iter()
            .zip(nb)
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
        {
            return Some(i);
        }
    }
    None
}

/// Remove punctuation and symbols from text (mirrors `go-ego/gse` `FilterSymbol`).
pub fn filter_symbol(input: &str) -> String {
    input.chars().filter(|&c| !is_punct_or_symbol(c)).collect()
}

/// Remove emoji characters from text (mirrors `go-ego/gse` `FilterEmoji`).
pub fn filter_emoji(input: &str) -> String {
    input.chars().filter(|&c| !is_emoji(c)).collect()
}

/// Keep only characters belonging to the requested Unicode script / language
/// (mirrors `go-ego/gse` `FilterLang`).
pub fn filter_lang(input: &str, lang: &str) -> String {
    match lang.to_ascii_lowercase().as_str() {
        "han" | "zh" | "chinese" | "cjk" => input.chars().filter(|&c| is_han(c)).collect(),
        "latin" | "en" | "english" | "alpha" => input
            .chars()
            .filter(|&c| c.is_ascii_alphabetic() || c == ' ')
            .collect(),
        "hiragana" => input.chars().filter(|&c| is_hiragana(c)).collect(),
        "katakana" => input.chars().filter(|&c| is_katakana(c)).collect(),
        "jp" | "japanese" => input
            .chars()
            .filter(|&c| is_han(c) || is_hiragana(c) || is_katakana(c))
            .collect(),
        "hangul" | "ko" | "korean" => input.chars().filter(|&c| is_hangul(c)).collect(),
        "digit" | "num" | "number" => input.chars().filter(|&c| c.is_ascii_digit()).collect(),
        "alnum" | "alphanum" => input
            .chars()
            .filter(|&c| c.is_ascii_alphanumeric() || c == ' ')
            .collect(),
        _ => input.to_string(),
    }
}

/// Filter out pure punctuation or whitespace tokens from a slice (mirrors `go-ego/gse` `TrimPunct`).
pub fn trim_punct(tokens: &[String]) -> Vec<String> {
    tokens
        .iter()
        .filter(|t| !t.is_empty() && !is_all_whitespace(t) && !is_all_punct(t))
        .cloned()
        .collect()
}
