//! Query term expansion + lexical features (Python expansion.py).

use crate::bm25::{CorpusStats, tokenize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};

fn sentences(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if matches!(c, '。' | '！' | '？' | '\n') {
            if !cur.trim().is_empty() { out.push(cur.clone()); }
            cur.clear();
            i += 1;
            continue;
        }
        if matches!(c, '.' | '!' | '?') {
            // sentence break only when followed by whitespace (approx of lookbehind)
            let next_is_ws = chars.get(i + 1).map(|n| n.is_whitespace()).unwrap_or(false);
            let prev_upper = i > 0 && chars[i - 1].is_ascii_uppercase();
            if next_is_ws && !prev_upper {
                if !cur.trim().is_empty() { out.push(cur.clone()); }
                cur.clear();
                i += 1;
                continue;
            }
        }
        cur.push(c);
        i += 1;
    }
    if !cur.trim().is_empty() { out.push(cur); }
    out
}

pub fn lexical_features(scores: &[f64]) -> Value {
    let mut s: Vec<f64> = scores.to_vec();
    s.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n == 0 {
        return json!({"n": 0, "top1": 0.0, "top1_gap_ratio": 0.0, "top1_top5_ratio": 0.0, "head_mean": 0.0});
    }
    let top1 = s[0];
    let gap = if n == 1 { 1.0 } else if top1 > 0.0 { (top1 - s[1]) / top1 } else { 0.0 };
    let top5 = &s[..n.min(5)];
    let top5_mean = top5.iter().sum::<f64>() / top5.len() as f64;
    let head = &s[..n.min(3)];
    let head_mean = head.iter().sum::<f64>() / head.len() as f64;
    json!({
        "n": n, "top1": top1, "top1_gap_ratio": gap,
        "top1_top5_ratio": if top5_mean > 0.0 { top1 / top5_mean } else { 0.0 },
        "head_mean": head_mean,
    })
}

pub fn expand_terms(
    query: &str, seeds: &[String], stats: Option<&CorpusStats>,
    limit: usize, max_df_ratio: f64, seed_scores: Option<&[f64]>,
) -> Vec<String> {
    let Some(stats) = stats else { return Vec::new() };
    if stats.n_docs() == 0 { return Vec::new(); }
    let qterms: HashSet<String> = tokenize(query).into_iter().collect();
    let mut counts: HashMap<String, i64> = HashMap::new();
    for text in seeds {
        for term in tokenize(text).into_iter().collect::<HashSet<_>>() {
            if term.chars().count() >= 2 { *counts.entry(term).or_insert(0) += 1; }
        }
    }
    let eligible = |term: &str| -> bool {
        if qterms.contains(term) { return false; }
        let df = stats.df_of(term) as f64;
        df > 0.0 && (df / stats.n_docs() as f64) <= max_df_ratio
    };
    match seed_scores {
        None => {
            let mut ranked: Vec<(f64, i64, String)> = counts.iter()
                .filter(|(t, _)| eligible(t))
                .map(|(t, hits)| (stats.idf(t), *hits, t.clone()))
                .collect();
            ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                .then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
            ranked.into_iter().take(limit).map(|(_, _, t)| t).collect()
        }
        Some(scores) => {
            let mut tf: HashMap<String, i64> = HashMap::new();
            let mut ctx: HashMap<String, f64> = HashMap::new();
            for text in seeds {
                for term in tokenize(text) {
                    if term.chars().count() >= 2 { *tf.entry(term).or_insert(0) += 1; }
                }
                for sent in sentences(text) {
                    let toks: HashSet<String> = tokenize(&sent).into_iter().collect();
                    let c: f64 = toks.intersection(&qterms).map(|t| stats.idf(t)).sum();
                    for term in toks {
                        if term.chars().count() >= 2 {
                            let e = ctx.entry(term).or_insert(0.0);
                            if c > *e { *e = c; }
                        }
                    }
                }
            }
            let max_seed = scores.iter().cloned().fold(0.0f64, f64::max);
            let mut seed_weight: HashMap<String, f64> = HashMap::new();
            for (idx, text) in seeds.iter().enumerate() {
                let raw = scores.get(idx).copied().unwrap_or(0.0);
                let w = 0.5 + 0.5 * if max_seed > 0.0 && raw > 0.0 { raw / max_seed } else { 0.0 };
                for term in tokenize(text).into_iter().collect::<HashSet<_>>() {
                    if term.chars().count() >= 2 {
                        let e = seed_weight.entry(term).or_insert(0.5);
                        if w > *e { *e = w; }
                    }
                }
            }
            let mut weighted: Vec<(f64, String)> = counts.keys()
                .filter(|t| eligible(t))
                .map(|term| {
                    let idf = stats.idf(term);
                    let score = (1.0 + (*tf.get(term).unwrap_or(&1) as f64).ln()) * idf
                        * (1.0 + ctx.get(term).copied().unwrap_or(0.0))
                        * seed_weight.get(term).copied().unwrap_or(0.5);
                    (score, term.clone())
                }).collect();
            weighted.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
            weighted.into_iter().take(limit).map(|(_, t)| t).collect()
        }
    }
}

pub fn features_map(scores: &[f64]) -> Map<String, Value> {
    lexical_features(scores).as_object().cloned().unwrap_or_default()
}
