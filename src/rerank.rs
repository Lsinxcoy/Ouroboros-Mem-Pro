//! Candidate-level reranker interface (Python rerank.py). Default no-op.

use crate::retrieval::relevance_of;
use crate::Hit;
use std::collections::HashMap;

/// Rank candidates; returns (id, score) pairs.
pub trait Reranker {
    fn rank(&self, query: &str, candidates: &[Hit]) -> Vec<(String, f64)>;
}

#[derive(Debug, Default, Clone)]
pub struct NoopReranker;

impl Reranker for NoopReranker {
    fn rank(&self, _query: &str, candidates: &[Hit]) -> Vec<(String, f64)> {
        candidates.iter().map(|h| (h.item.id.clone(), h.score)).collect()
    }
}

/// Zero-dependency deterministic utility: lexical overlap + authority prior - penalty.
pub struct LexicalUtilityReranker;

fn authority_prior(a: &str) -> f64 {
    match a { "direct" => 1.0, "tool" => 0.6, "inferred" => 0.25, _ => 0.0 }
}

impl Reranker for LexicalUtilityReranker {
    fn rank(&self, query: &str, candidates: &[Hit]) -> Vec<(String, f64)> {
        let mut out: Vec<(String, f64)> = candidates.iter().map(|h| {
            let rel = relevance_of(query, &h.item.content);
            let penalty = if h.item.negative || h.item.tainted != 0 { 1.0 } else { 0.0 };
            let score = rel + 0.15 * authority_prior(&h.item.authority) - 0.5 * penalty;
            (h.item.id.clone(), (score * 1e6).round() / 1e6)
        }).collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
        out
    }
}

pub fn candidate_set_hash(candidates: &[Hit]) -> String {
    let ids: Vec<&str> = candidates.iter().map(|h| h.item.id.as_str()).collect();
    let joined = ids.join(",");
    crate::sha256_hex(&joined)[..16].to_string()
}

pub fn apply_rerank(query: &str, hits: Vec<Hit>, reranker: &dyn Reranker) -> Vec<Hit> {
    let ranked: HashMap<String, f64> = reranker.rank(query, &hits).into_iter().collect();
    let mut out = hits;
    for h in out.iter_mut() {
        if let Some(s) = ranked.get(&h.item.id) { h.score = *s; }
    }
    out.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal).then(a.item.id.cmp(&b.item.id)));
    out
}
