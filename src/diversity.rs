//! DPP-style diversity reranking (Python diversity.py). Pure reorder; never adds/removes.

use crate::{normalize, Hit};

pub const DEFAULT_TOP_N: usize = 32;
pub const RIDGE: f64 = 1e-6;

fn bigrams(text: &str) -> std::collections::HashSet<String> {
    let s = normalize(text);
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= 1 {
        if chars.is_empty() { return Default::default(); }
        return [chars[0].to_string()].into_iter().collect();
    }
    chars.windows(2).map(|w| w.iter().collect()).collect()
}

fn similarity(a: &str, b: &str) -> f64 {
    let ga = bigrams(a);
    let gb = bigrams(b);
    if ga.is_empty() || gb.is_empty() { return 0.0; }
    ga.intersection(&gb).count() as f64 / ga.union(&gb).count() as f64
}

/// Greedy DPP over the first `top_n` hits; tail keeps its order.
/// Quality = 1 + max(0, score); kernel diagonal q_i^2 + ridge.
pub fn dpp_order(mut hits: Vec<Hit>, top_n: usize, ridge: f64) -> Vec<Hit> {
    let n = hits.len().min(top_n);
    if n < 3 { return hits; }
    let quality: Vec<f64> = hits[..n].iter().map(|h| 1.0 + h.score.max(0.0)).collect();
    let mut l = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        l[i][i] = quality[i] * quality[i] + ridge;
        for j in (i + 1)..n {
            let sim = similarity(&hits[i].item.content, &hits[j].item.content);
            let v = quality[i] * quality[j] * sim;
            l[i][j] = v;
            l[j][i] = v;
        }
    }
    let mut selected: Vec<usize> = Vec::new();
    let mut d: Vec<f64> = Vec::new();
    while selected.len() < n {
        let mut best: Option<usize> = None;
        let mut best_var = -1.0f64;
        for i in 0..n {
            if selected.contains(&i) { continue; }
            let mut var = l[i][i];
            for (k, &j) in selected.iter().enumerate() {
                let denom = if d[k] > ridge { d[k] } else { ridge };
                var -= l[i][j] * l[i][j] / denom;
            }
            let var = var.max(0.0);
            if var > best_var { best = Some(i); best_var = var; }
        }
        match best {
            Some(b) => { selected.push(b); d.push(best_var); }
            None => break,
        }
    }
    let mut out: Vec<Hit> = selected.iter().map(|&i| hits[i].clone()).collect();
    out.extend(hits[n..].iter().cloned());
    for (rank, h) in out.iter_mut().enumerate() {
        h.breakdown.insert("dpp_rank".into(), serde_json::json!(rank));
        h.breakdown.insert("diversity".into(), serde_json::Value::String("dpp".into()));
    }
    let _ = &mut hits;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Item;
    #[test]
    fn dpp_reorders() {
        let mk = |id: &str, content: &str, score: f64| Hit {
            item: Item {
                id: id.into(), kind: "semantic".into(), content: content.into(),
                structured: None, source_type: "interaction".into(), source_ref: None,
                source_trust: 0.9, authority: "direct".into(), provenance: None, tainted: 0,
                tier: "long".into(), importance: 0.5, importance_llm: None, confidence: 0.9,
                created_at: 1.0, last_access: 1.0, access_count: 0, decay_rate: 0.001,
                negative: false, hash: id.into(), compiled_at: None, split: "dev".into(),
                valid_from: None, valid_to: None, depth: None, slot: None, polarity: 1,
                scope: "default".into(), support: 0, version: 0, node_type: "fact".into(),
                memory_type: "core".into(), network: "semantic".into(),
                memory_tier: "semantic".into(), skill_kind: None, content_bg: None,
                schema_unit: Some(0),
        protected: 0, archived_at: None, source_channel: None, gate_status: None, m_source: None,
            },
            score,
            breakdown: Default::default(),
        };
        let hits = vec![
            mk("a", "部署端口是八零八零", 0.9),
            mk("b", "部署端口是八零八零", 0.8),
            mk("c", "完全不相关的内容记录", 0.7),
        ];
        let out = dpp_order(hits, DEFAULT_TOP_N, RIDGE);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].item.id, "a");
    }
}
