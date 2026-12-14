//! Write admission pure functions (Python admission.py): EVAF dual-factor gate.

use std::collections::HashSet;

pub const BOUNDARY_LO: f64 = 0.30;
pub const BOUNDARY_HI: f64 = 0.70;

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) }
}

pub fn admission_score(surprise: f64, valence: f64, k_s: f64, k_v: f64, tau_s: f64, tau_v: f64) -> f64 {
    let s = surprise.clamp(0.0, 1.0);
    let v = valence.clamp(0.0, 1.0);
    sigmoid(k_s * (s - tau_s)) * sigmoid(k_v * (v - tau_v))
}

pub fn median_warmup_threshold(history: &[f64], fallback: f64, min_n: usize) -> f64 {
    let mut vals: Vec<f64> = history.to_vec();
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if vals.len() < min_n { return fallback; }
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 { vals[mid] } else { 0.5 * (vals[mid - 1] + vals[mid]) }
}

/// matched random gate counterfactual: same-size seeded random subset.
/// Uses a small deterministic xorshift PRNG (same seed -> same subset for a
/// given input order; not bit-identical to Python's random.sample).
pub fn matched_random_gate<T: Clone>(events: &[T], n_write: usize, seed: u64) -> Vec<T> {
    let n = n_write.min(events.len());
    if n == 0 || events.is_empty() { return Vec::new(); }
    let mut idx: Vec<usize> = (0..events.len()).collect();
    let mut state = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut next = move || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
    for i in (1..idx.len()).rev() {
        let j = (next() % (i as u64 + 1)) as usize;
        idx.swap(i, j);
    }
    idx[..n].iter().map(|&i| events[i].clone()).collect()
}

fn bigrams_of(text: &str) -> HashSet<String> {
    use crate::bigrams_normalized;
    bigrams_normalized(&crate::normalize(text))
}

/// Bigram Jaccard of normalized texts; both empty -> 1.0, one empty -> 0.0.
pub fn bigram_jaccard(a: &str, b: &str) -> f64 {
    let ga = bigrams_of(a);
    let gb = bigrams_of(b);
    if ga.is_empty() && gb.is_empty() { return 1.0; }
    if ga.is_empty() || gb.is_empty() { return 0.0; }
    let inter = ga.intersection(&gb).count() as f64;
    let union = ga.union(&gb).count() as f64;
    if union > 0.0 { inter / union } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gate_and_jaccard() {
        assert!(admission_score(1.0, 1.0, 1.0, 10.0, 0.5, 0.5) > 0.5);
        assert!(admission_score(0.0, 0.0, 1.0, 10.0, 0.5, 0.5) < 0.1);
        assert_eq!(bigram_jaccard("相同文本", "相同文本"), 1.0);
        assert_eq!(median_warmup_threshold(&[0.1, 0.5, 0.9], 0.5, 5), 0.5);
        assert_eq!(median_warmup_threshold(&[0.1, 0.3, 0.5, 0.7, 0.9], 0.5, 5), 0.5);
    }
}
