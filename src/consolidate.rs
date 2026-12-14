//! Consolidation helpers: is_key / summarize / window_chunks (Python consolidate.py).

fn is_key_char(c: char) -> bool { c.is_ascii_digit() }

const KEY_WORDS: &[&str] = &["结论", "因此", "所以", "导致", "因为", "必须", "禁止", "should", "must", "never"];

pub fn is_key(text: &str) -> bool {
    if text.chars().any(is_key_char) { return true; }
    KEY_WORDS.iter().any(|w| text.contains(w))
}

/// Extractive summary: keep all key facts first, then fill with high-importance
/// items within the remaining budget. Connector `。` counts toward the budget.
pub fn summarize(contents: &[(String, f64)], target_chars: usize) -> String {
    let mut keys: Vec<&String> = Vec::new();
    let mut others: Vec<(&String, f64)> = Vec::new();
    for (c, imp) in contents {
        if is_key(c) { keys.push(c); } else { others.push((c, *imp)); }
    }
    others.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut parts: Vec<String> = keys.iter().map(|s| (*s).clone()).collect();
    let mut used: usize = parts.iter().map(|p| p.chars().count()).sum::<usize>()
        + parts.len().saturating_sub(1);
    for (c, _) in others {
        let nxt = c.chars().count() + 1;
        if used + nxt > target_chars { break; }
        parts.push(c.clone());
        used += nxt;
    }
    parts.join("。")
}

/// Sliding windows: step = window - overlap; no chunk when fewer than min_len remain.
pub fn window_chunks<T: Clone>(items: &[T], window: usize, overlap: usize, min_len: usize) -> Vec<(usize, Vec<T>)> {
    let step = (window.saturating_sub(overlap)).max(1);
    let mut out = Vec::new();
    let mut i = 0;
    while i + min_len <= items.len() {
        let end = (i + window).min(items.len());
        out.push((i, items[i..end].to_vec()));
        i += step;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn key_detection_and_summary() {
        assert!(is_key("值是 42"));
        assert!(is_key("因此结论成立"));
        assert!(!is_key("普通记录无信号词也无数字"));
        let pairs = vec![("结论是 42".to_string(), 0.1), ("背景填充很长很长很长".to_string(), 0.9)];
        let s = summarize(&pairs, 100);
        assert!(s.contains("42"));
    }
    #[test]
    fn windows_step() {
        let items: Vec<i32> = (0..10).collect();
        let w = window_chunks(&items, 4, 1, 3);
        assert_eq!(w[0].0, 0);
        assert_eq!(w[1].0, 3);
    }
}
