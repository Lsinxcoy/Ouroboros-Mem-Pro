//! W3: deterministic causal-edge generator (Python edge_gen.py).

use std::collections::HashSet;

const STRONG: &[&str] = &["因为", "由于", "源于", "导致", "引发", "造成", "使得", "以致", "because", "leads to", "caused by", "resulted in"];
const WEAK: &[&str] = &["可能导致", "可能引起", "maybe causes", "might lead to"];

fn grams(text: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if ('\u{4e00}'..='\u{9fff}').contains(&chars[i]) {
            let mut j = i;
            while j < chars.len() && ('\u{4e00}'..='\u{9fff}').contains(&chars[j]) { j += 1; }
            for w in chars[i..j].windows(2) { out.insert(w.iter().collect()); }
            i = j;
        } else if chars[i].is_ascii_alphabetic() {
            let mut j = i;
            while j < chars.len() && (chars[j].is_ascii_alphanumeric() || chars[j] == '_' || chars[j] == '-') { j += 1; }
            out.insert(chars[i..j].iter().collect::<String>().to_lowercase());
            i = j;
        } else { i += 1; }
    }
    out
}

/// 0 = no marker; 0.6 = weak; 1.0 = strong.
pub fn marker_strength(content: &str) -> f64 {
    if WEAK.iter().any(|w| content.contains(w)) { return 0.6; }
    if STRONG.iter().any(|w| content.contains(w)) { return 1.0; }
    0.0
}

/// Edge weight (0 = no edge): strong/weak marker x high topical overlap.
pub fn should_link(new_content: &str, other_content: &str, threshold: f64) -> f64 {
    let s = marker_strength(new_content);
    if s <= 0.0 { return 0.0; }
    let a = grams(new_content);
    let b = grams(other_content);
    if a.is_empty() || b.is_empty() { return 0.0; }
    let j = a.intersection(&b).count() as f64 / a.union(&b).count() as f64;
    if j >= threshold { s } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn markers() {
        assert_eq!(marker_strength("因为缓存满了"), 1.0);
        assert_eq!(marker_strength("可能导致超时"), 0.6);
        assert_eq!(marker_strength("普通记录"), 0.0);
        assert!(should_link("因为部署端口是八零八零，所以失败", "部署端口是八零八零导致失败", 0.5) > 0.0);
    }
}
