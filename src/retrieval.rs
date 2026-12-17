//! Retrieval scoring (Python retrieval.py): relevance / recency / importance /
//! structure + candidate-set min-max + utility posterior, RRF fusion, unit rows.

use crate::{bigrams_normalized, effective_importance, normalize, Hit, Item};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

pub const UTILITY_PRIOR: f64 = 0.5;
pub const UTILITY_K: f64 = 5.0;
pub const UTILITY_GAIN: f64 = 0.4;
pub const MIN_INDIRECT_EVIDENCE: i64 = 2;

#[derive(Debug, Clone)]
pub struct UtilityRec { pub retrieved: i64, pub helpful: i64 }

pub type UtilityMap = HashMap<String, UtilityRec>;

/// Posterior shrinkage: (helpful + K*prior) / (retrieved + K); no evidence -> neutral 0.5.
pub fn utility_score(rec: Option<&UtilityRec>) -> (f64, i64) {
    match rec {
        None => (UTILITY_PRIOR, 0),
        Some(r) if r.retrieved <= 0 => (UTILITY_PRIOR, 0),
        Some(r) => (
            (r.helpful as f64 + UTILITY_K * UTILITY_PRIOR) / (r.retrieved as f64 + UTILITY_K),
            r.retrieved,
        ),
    }
}

pub fn relevance_of(query: &str, content: &str) -> f64 {
    let q2 = bigrams_normalized(&normalize(query));
    relevance_pre(&q2, content, None)
}

pub fn relevance_pre(q2: &HashSet<String>, content: &str, bg: Option<&str>) -> f64 {
    if q2.is_empty() { return 0.0; }
    // D3.0 性能：不建 per-item HashSet<String>。
    // - bg 字符串由 encode_bigrams 生成（HashSet 去重后 join '\u{1f}'）→ token 无重复，
    //   直接 split + filter 计数 == |q2 ∩ c2|。
    // - 无 bg 分支：bigram 集成员 ⇔ 该两字符窗是归一化文本的子串 → 对 q2 成员逐个 contains。
    let hit_n: usize = match bg {
        Some(b) if !b.is_empty() => b.split('\u{1f}').filter(|t| q2.contains(*t)).count(),
        // 无 bg（少见：仅无缓存的新行）保留旧集合语义（q 为单字符时 q2 是单字符 token，
        // 不能用子串 contains 代替窗口集合成员检验）。
        _ => q2.intersection(&bigrams_normalized(&normalize(content))).count(),
    };
    hit_n as f64 / q2.len() as f64
}

pub fn structure_score_item(item: &Item) -> f64 {
    let tier = match item.tier.as_str() { "long" => 1.0, _ => 0.5 };
    let access = ((item.access_count as f64 + 1.0).ln() / (11.0f64).ln()).clamp(0.0, 1.0);
    let penalty = if item.negative { 0.0 } else { 1.0 };
    0.40 * item.source_trust + 0.30 * tier + 0.20 * access + 0.10 * penalty
}

pub fn violation_of_item(item: &Item, now: f64) -> Option<&'static str> {
    if item.negative { return Some("negative"); }
    if item.tainted != 0 { return Some("tainted"); }
    if let Some(vt) = item.valid_to { if vt <= now { return Some("invalid"); } }
    None
}

#[derive(Debug, Clone)]
pub struct Weights { pub relevance: f64, pub recency: f64, pub importance: f64, pub structure: f64 }
impl Default for Weights {
    fn default() -> Self { Self { relevance: 0.45, recency: 0.20, importance: 0.25, structure: 0.10 } }
}

/// Score + sort candidates (violation-first, then score desc, id asc).
/// If `stats` is Some, relevance comes from BM25 instead of bigrams.
pub fn score_items_ex(
    query: &str,
    items: &[Item],
    now: f64,
    weights: &Weights,
    utils: &UtilityMap,
    stats: Option<&crate::bm25::CorpusStats>,
) -> Vec<Hit> {
    let qnorm = normalize(query);
    let q2 = bigrams_normalized(&qnorm);
    if q2.is_empty() && stats.is_none() { return Vec::new(); }
    let q_tokens = stats.map(|_| crate::bm25::tokenize(query));
    struct Raw { idx: usize, relevance: f64, recency: f64, importance: f64, structure: f64, utility: f64, indirect: bool }
    let mut raw: Vec<Raw> = Vec::new();
    for (idx, it) in items.iter().enumerate() {
        let rel = match (stats, &q_tokens) {
            (Some(st), Some(qt)) => st.score(qt, &it.content),
            _ => relevance_pre(&q2, &it.content, it.content_bg.as_deref()),
        };
        let (utility, evidence) = utility_score(utils.get(&it.id));
        if rel <= 0.0 && evidence < MIN_INDIRECT_EVIDENCE { continue; }
        let hours = ((now - it.last_access) / 3600.0).max(0.0);
        raw.push(Raw {
            idx, relevance: rel,
            recency: (-it.decay_rate * hours).exp(),
            importance: effective_importance(it),
            structure: structure_score_item(it),
            utility, indirect: rel <= 0.0,
        });
    }
    if raw.is_empty() { return Vec::new(); }
    fn minmax(rows: &mut [Raw], get: fn(&Raw) -> f64, set: fn(&mut Raw, f64)) {
        let lo = rows.iter().map(get).fold(f64::INFINITY, f64::min);
        let hi = rows.iter().map(get).fold(f64::NEG_INFINITY, f64::max);
        for r in rows.iter_mut() {
            let v = if hi > lo { (get(r) - lo) / (hi - lo) } else { 1.0 };
            set(r, v);
        }
    }
    minmax(&mut raw, |r| r.relevance, |r, v| r.relevance = v);
    minmax(&mut raw, |r| r.recency, |r, v| r.recency = v);
    minmax(&mut raw, |r| r.importance, |r, v| r.importance = v);
    minmax(&mut raw, |r| r.structure, |r, v| r.structure = v);
    let round4 = |x: f64| (x * 10000.0).round() / 10000.0;
    let mut out: Vec<Hit> = Vec::new();
    for r in &raw {
        let it = &items[r.idx];
        let base = weights.relevance * r.relevance + weights.recency * r.recency
            + weights.importance * r.importance + weights.structure * r.structure;
        let factor = 1.0 + UTILITY_GAIN * (r.utility - UTILITY_PRIOR);
        let total = round4(base * factor);
        let mut breakdown = Map::new();
        breakdown.insert("relevance".into(), json!(round4(r.relevance)));
        breakdown.insert("recency".into(), json!(round4(r.recency)));
        breakdown.insert("importance".into(), json!(round4(r.importance)));
        breakdown.insert("structure".into(), json!(round4(r.structure)));
        breakdown.insert("utility".into(), json!(r.utility));
        breakdown.insert("indirect".into(), json!(r.indirect));
        match violation_of_item(it, now) {
            Some(v) => breakdown.insert("violation".into(), Value::String(v.to_string())),
            None => breakdown.insert("violation".into(), Value::Null),
        };
        breakdown.insert("total".into(), json!(total));
        out.push(Hit { item: it.clone(), score: total, breakdown });
    }
    out.sort_by(|a, b| {
        let av = a.breakdown.get("violation").is_some_and(|v| !v.is_null());
        let bv = b.breakdown.get("violation").is_some_and(|v| !v.is_null());
        av.cmp(&bv)
            .then_with(|| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.item.id.cmp(&b.item.id))
    });
    out
}

/// Reciprocal Rank Fusion by rank (k=60 default). Returns id -> fused score.
pub fn rrf_fuse(rankings: &[Vec<String>], k: f64, weights: Option<&[f64]>) -> BTreeMap<String, f64> {
    let ws: Vec<f64> = match weights {
        Some(w) => w.to_vec(),
        None => vec![1.0; rankings.len()],
    };
    let mut out: BTreeMap<String, f64> = BTreeMap::new();
    for (ranking, w) in rankings.iter().zip(ws.iter()) {
        for (i, id) in ranking.iter().enumerate() {
            let rank = (i + 1) as f64;
            *out.entry(id.clone()).or_insert(0.0) += w / (k + rank);
        }
    }
    out
}

/// Retrieval unit granularity: item (as-is) / chunk / raw / segment aggregation.
pub fn unit_rows(rows: Vec<Item>, unit: &str) -> Result<Vec<Item>, String> {
    match unit {
        "item" | "auto" | "" => Ok(rows),
        "chunk" => Ok(rows.into_iter().filter(|r| r.kind == "chunk").collect()),
        "raw" => Ok(rows.into_iter().filter(|r| r.kind == "chunk").map(|mut r| {
            if let Some(st) = &r.structured {
                if let Some(raw) = st.get("raw").and_then(|v| v.as_str()) {
                    r.content = raw.to_string();
                }
            }
            r.id = format!("R-{}", r.id);
            r.kind = "raw".into();
            r
        }).collect()),
        "segment" => {
            let mut order: Vec<String> = Vec::new();
            let mut groups: HashMap<String, Vec<Item>> = HashMap::new();
            for r in rows {
                let key = r.structured.as_ref()
                    .and_then(|v| v.get("segment").or_else(|| v.get("entity")))
                    .and_then(|v| v.as_str()).map(|s| s.to_string())
                    .unwrap_or_else(|| r.id.clone());
                if !groups.contains_key(&key) { order.push(key.clone()); }
                groups.entry(key).or_default().push(r);
            }
            let mut out = Vec::new();
            for key in order {
                let members = groups.remove(&key).unwrap();
                if members.len() == 1 { out.push(members.into_iter().next().unwrap()); continue; }
                let mut first = members[0].clone();
                first.id = format!("S-{key}");
                first.content = members.iter().map(|m| m.content.clone()).collect::<Vec<_>>().join("。");
                first.importance = members.iter().map(|m| m.importance).fold(0.0f64, f64::max);
                first.source_trust = members.iter().map(|m| m.source_trust).fold(0.0f64, f64::max);
                first.created_at = members.iter().map(|m| m.created_at).fold(0.0f64, f64::max);
                first.access_count = members.iter().map(|m| m.access_count).sum();
                first.tainted = members.iter().map(|m| m.tainted).max().unwrap_or(0);
                first.authority = members.iter()
                    .map(|m| m.authority.clone())
                    .min_by_key(|a| crate::authority_rank(a)).unwrap_or_else(|| "unknown".into());
                first.kind = "segment".into();
                out.push(first);
            }
            Ok(out)
        }
        other => Err(format!("unknown retrieval unit: {other}")),
    }
}

#[cfg(test)]
mod rel_pre_tests {
    use super::*;
    fn old_rel(q2: &HashSet<String>, content: &str, bg: Option<&str>) -> f64 {
        if q2.is_empty() { return 0.0; }
        let c2: HashSet<String> = match bg {
            Some(b) if !b.is_empty() => b.split('\u{1f}').map(|s| s.to_string()).collect(),
            _ => crate::bigrams_normalized(&crate::normalize(content)),
        };
        q2.intersection(&c2).count() as f64 / q2.len() as f64
    }
    #[test]
    fn relevance_pre_matches_reference() {
        let samples = ["部署 记忆", "abc", "a", "", "重复重复", "  spaced  out ", "hello world 42", "中文混合 abc 123", "aa"];
        let contents = ["部署 记忆系统的方式", "abc", "abcabc", "重复重复重复", "", "HELLO world", "12345", "aa a"];
        for q in samples {
            for c in contents {
                let q2 = crate::bigrams_normalized(&crate::normalize(q));
                let bg = crate::encode_bigrams(c);
                for bgopt in [None, Some(bg.as_str())] {
                    let a = relevance_pre(&q2, c, bgopt);
                    let b = old_rel(&q2, c, bgopt);
                    assert_eq!(a, b, "q={q} c={c} bg={bgopt:?}");
                }
            }
        }
    }
}
