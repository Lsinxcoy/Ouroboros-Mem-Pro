//! Hybrid / expanded / schema-channel queries (Python api.py hybrid family).

use crate::retrieval::rrf_fuse;
use crate::{Hit, MemoryCore, QueryOpts};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

fn r6(x: f64) -> f64 { (x * 1000000.0).round() / 1000000.0 }

fn sort_score_id(hits: &mut [Hit]) {
    hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal).then(a.item.id.cmp(&b.item.id)));
}

fn hits_from_value(v: &Value) -> Vec<Hit> {
    match v {
        Value::Array(a) => a.iter().filter_map(|h| serde_json::from_value::<Hit>(h.clone()).ok()).collect(),
        Value::Object(_) => v.get("hits").and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|h| serde_json::from_value::<Hit>(h.clone()).ok()).collect())
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

fn query_with(core: &MemoryCore, q: &str, k: usize, o: &QueryOpts) -> Vec<Hit> {
    // D4：直取 Vec<Hit>，不再走 query_full 的 Value 往返。
    match core.query_core(q, k, o) {
        Ok(out) => out.hits,
        Err(_) => Vec::new(),
    }
}

fn fresh_quota(mut hits: Vec<Hit>, k: usize, quota: i64) -> Vec<Hit> {
    if quota <= 0 || k == 0 || hits.len() <= k { return hits.into_iter().take(k).collect(); }
    let quota = (quota as usize).min(k);
    let mut head: Vec<Hit> = hits.iter().take(k).cloned().collect();
    let mut newest = hits.clone();
    newest.sort_by(|a, b| b.item.created_at.partial_cmp(&a.item.created_at)
        .unwrap_or(std::cmp::Ordering::Equal).then(b.item.id.cmp(&a.item.id)));
    let newest = newest.into_iter().take(quota).collect::<Vec<_>>();
    let must: HashSet<String> = newest.iter().map(|h| h.item.id.clone()).collect();
    for cand in &newest {
        if head.iter().any(|h| h.item.id == cand.item.id) { continue; }
        for idx in (0..head.len()).rev() {
            if !must.contains(&head[idx].item.id) {
                head[idx] = cand.clone();
                break;
            }
        }
    }
    for h in head.iter_mut() {
        if must.contains(&h.item.id) {
            h.breakdown.insert("fresh_quota".into(), json!(true));
        }
    }
    hits.truncate(0);
    head
}

fn record_event_wrap(core: &MemoryCore, q: &str, k: usize, hits: &[Hit], mode: &str, route_stats: Option<Value>) -> String {
    if !core.slot_bool_pub("recall_events", true) { return String::new(); }
    let now = crate::now_seconds();
    let rid = crate::new_public_id("Q", now);
    let _ = core.ledger_record(&crate::LedgerRecord {
        recall_id: rid.clone(), ts: now, query: q.to_string(), mode: mode.to_string(),
        scope: None, k: k as i64,
        selected_ids: hits.iter().map(|h| h.item.id.clone()).collect(),
        scores: hits.iter().map(|h| r6(h.score)).collect(),
        used_ids: None, zero_result: hits.is_empty(),
        budget_used: None, dropped: 0, route_stats,
        parent_id: None, policy_id: Some(core.policy_snapshot(mode)),
    });
    rid
}

impl MemoryCore {
    pub fn query_hybrid_surf(&self, q: &str, k: usize, opts: &QueryOpts, return_meta: bool, fresh_quota_in: Option<i64>, route_weights: Option<&Value>) -> Value {
        let mut args = opts.clone();
        args.track = Some(false);
        args.review_budget = 0;
        args.record_event = Some(false);
        let n = k.max(32);
        let mut o1 = args.clone(); o1.relevance_mode = Some("bigram".into());
        let mut o2 = args.clone(); o2.relevance_mode = Some("bm25".into());
        let lexical = query_with(self, q, n, &o1);
        let bm25 = query_with(self, q, n, &o2);
        let toks: Vec<String> = q.to_lowercase().split_whitespace().map(|s| s.to_string()).collect();
        let now = crate::now_seconds();
        let mut rows: Vec<crate::Item> = self.store.with_conn(|c| {
            crate::store::all_items_filtered(c, true, false, None, true, None)
                .map_err(|e| crate::OuroError::InvalidPayload(e))
        }).unwrap_or_default();
        let chunks = self.store.with_conn(|c| Ok(crate::store::all_chunks(c, Some(now), false, None))).unwrap_or_default();
        rows.extend(chunks);
        let mut scored: Vec<(i64, String)> = Vec::new();
        for r in &rows {
            let blob = r.structured.as_ref().map(|v| serde_json::to_string(v).unwrap_or_default()).unwrap_or_default().to_lowercase();
            let slot = r.slot.clone().unwrap_or_default().to_lowercase();
            let hit = toks.iter().filter(|t| blob.contains(t.as_str()) || slot.contains(t.as_str())).count() as i64;
            if hit > 0 { scored.push((hit, r.id.clone())); }
        }
        scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let structured_ids: Vec<String> = scored.into_iter().map(|(_, id)| id).collect();
        let channels = ["bigram", "bm25", "structured"];
        let rankings = vec![
            lexical.iter().map(|h| h.item.id.clone()).collect::<Vec<_>>(),
            bm25.iter().map(|h| h.item.id.clone()).collect::<Vec<_>>(),
            structured_ids.clone(),
        ];
        let weights: Option<Vec<f64>> = match route_weights {
            Some(Value::Object(m)) => Some(channels.iter().map(|c| m.get(*c).and_then(|v| v.as_f64()).unwrap_or(1.0)).collect()),
            Some(Value::Array(a)) => Some(a.iter().map(|x| x.as_f64().unwrap_or(1.0)).collect()),
            _ => {
                match self.config.map.get("hybrid_route_weights") {
                    Some(Value::Object(m)) => Some(channels.iter().map(|c| m.get(*c).and_then(|v| v.as_f64()).unwrap_or(1.0)).collect()),
                    Some(Value::Array(a)) => Some(a.iter().map(|x| x.as_f64().unwrap_or(1.0)).collect()),
                    _ => None,
                }
            }
        };
        let fused = rrf_fuse(&rankings, 60.0, weights.as_deref());
        let mut by_id: HashMap<String, Hit> = HashMap::new();
        for hits in [&lexical, &bm25] {
            for h in hits { by_id.entry(h.item.id.clone()).or_insert_with(|| h.clone()); }
        }
        for iid in &structured_ids {
            if by_id.contains_key(iid) { continue; }
            if let Some(it) = self.get_item(iid).ok().flatten() {
                let mut breakdown = serde_json::Map::new();
                breakdown.insert("relevance".into(), json!(0.0));
                breakdown.insert("recency".into(), json!(0.0));
                breakdown.insert("importance".into(), json!(0.0));
                breakdown.insert("structure".into(), json!(0.0));
                breakdown.insert("utility".into(), json!(0.5));
                breakdown.insert("indirect".into(), json!(false));
                match crate::violation_of(&it, now) {
                    Some(v) => { breakdown.insert("violation".into(), json!(v)); }
                    None => { breakdown.insert("violation".into(), Value::Null); }
                }
                by_id.insert(iid.clone(), Hit { item: it, score: 0.0, breakdown });
            }
        }
        let mut out: Vec<Hit> = Vec::new();
        for (iid, score) in &fused {
            if let Some(h) = by_id.get(iid) {
                let mut hh = h.clone();
                hh.score = r6(*score);
                hh.breakdown.insert("fusion".into(), json!("rrf"));
                hh.breakdown.insert("channels".into(), json!(channels));
                out.push(hh);
            }
        }
        sort_score_id(&mut out);
        let fq = fresh_quota_in.unwrap_or_else(|| self.slot_i64_pub("hybrid_fresh_quota", 0));
        out = fresh_quota(out, k, fq);
        let selected: HashSet<String> = out.iter().take(k).map(|h| h.item.id.clone()).collect();
        let meta = self.record_routes_pub(&channels, &rankings, &selected);
        record_event_wrap(self, q, k, &out[..out.len().min(k)], "hybrid", Some(meta.clone()));
        if return_meta {
            json!({"hits": out[..out.len().min(k)].iter().map(|h| serde_json::to_value(h).unwrap()).collect::<Vec<_>>(),
                   "route_meta": meta})
        } else {
            Value::Array(out.into_iter().take(k).map(|h| serde_json::to_value(&h).unwrap()).collect())
        }
    }

    pub fn corpus_fingerprint_pub(&self, now: f64) -> String {
        self.store.with_conn(|c| {
            let row = c.query_row(
                "SELECT COUNT(*), COALESCE(SUM(length(content)),0), COALESCE(MAX(created_at),0), COALESCE(MAX(version),0), COALESCE(SUM(length(hash)),0) FROM items WHERE kind != 'metric' AND tier != 'archived' AND valid_from <= ?1 AND (valid_to IS NULL OR valid_to > ?1)",
                rusqlite::params![now, now],
                |r| Ok(format!("{}|{}|{}|{}|{}", r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, f64>(2)?, r.get::<_, i64>(3)?, r.get::<_, i64>(4)?)),
            ).unwrap_or_default();
            let crow = c.query_row(
                "SELECT COUNT(*), COALESCE(SUM(length(summary)),0), COALESCE(MAX(start_ts),0), COALESCE(MAX(end_ts),0) FROM chunks WHERE (valid_from IS NULL OR valid_from <= ?1) AND (valid_to IS NULL OR valid_to > ?1)",
                rusqlite::params![now, now],
                |r| Ok(format!("{}|{}|{}|{}", r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, f64>(2)?, r.get::<_, f64>(3)?)),
            ).unwrap_or_default();
            Ok(format!("{}|{}|{}", now as i64, row, crow))
        }).unwrap_or_default()
    }

    pub fn query_expanded_surf(&self, q: &str, k: usize, opts: &QueryOpts, expansion_limit: usize, max_df_ratio: f64, gate: Option<&Value>) -> Vec<Hit> {
        let mut args = opts.clone();
        args.track = Some(false);
        args.record_event = Some(false);
        let base = query_with(self, q, k.max(32), &args);
        if base.is_empty() {
            record_event_wrap(self, q, k, &[], "expanded", None);
            return Vec::new();
        }
        // expansion gate
        let gate_cfg = gate.cloned().unwrap_or_else(|| json!(self.config.map.get("expansion_gate").cloned().unwrap_or(json!({}))));
        let gate_enabled = gate_cfg.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false);
        let mut gate_features: Option<Value> = None;
        let mut gate_skip = false;
        if gate_enabled {
            let scores: Vec<f64> = base.iter().map(|h| h.score).collect();
            let feats = crate::expansion::lexical_features(&scores);
            gate_features = Some(feats.clone());
            let top1 = feats.get("top1").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let gap = feats.get("top1_gap_ratio").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let top1_min = gate_cfg.get("top1_min").and_then(|v| v.as_f64()).unwrap_or(0.9);
            let gap_min = gate_cfg.get("gap_min").and_then(|v| v.as_f64()).unwrap_or(0.3);
            gate_skip = top1 >= top1_min && gap >= gap_min;
            let _ = self.record_effect_surf("expansion.gate", None, None, "query",
                Some(if gate_skip { "skipped" } else { "expanded" }), None,
                Some(&json!({"features": feats})));
        }
        if gate_skip {
            let mut out: Vec<Hit> = Vec::new();
            let protected_n = 5.min(k).min(base.len());
            for (i, h) in base.iter().enumerate() {
                let mut hh = h.clone();
                hh.breakdown.insert("gate".into(), json!({"expanded": false, "features": gate_features.clone().unwrap_or(Value::Null)}));
                if i < protected_n { hh.breakdown.insert("protected".into(), json!(true)); }
                out.push(hh);
            }
            out.truncate(k);
            record_event_wrap(self, q, k, &out, "expanded", None);
            return out;
        }
        let now = crate::now_seconds();
        let rows = self.store.with_conn(|c| {
            crate::store::all_items_filtered(c, false, true, Some(now), false, None)
                .map_err(|e| crate::OuroError::InvalidPayload(e))
        }).unwrap_or_default();
        let chunks = self.store.with_conn(|c| Ok(crate::store::all_chunks(c, Some(now), false, None))).unwrap_or_default();
        let docs: Vec<String> = rows.iter().chain(chunks.iter()).map(|r| r.content.clone()).collect();
        let stats = crate::bm25::CorpusStats::new(&docs);
        let seed_hits = &base[..base.len().min(2)];
        let seeds: Vec<String> = seed_hits.iter().map(|h| h.item.content.clone()).collect();
        let seed_scores: Vec<f64> = seed_hits.iter().map(|h| h.score).collect();
        let terms = crate::expansion::expand_terms(q, &seeds, Some(&stats), expansion_limit, max_df_ratio, Some(&seed_scores));
        let mut seen: HashSet<String> = base.iter().map(|h| h.item.id.clone()).collect();
        let mut per_term: Vec<Vec<Hit>> = Vec::new();
        for term in &terms {
            per_term.push(query_with(self, term, k.max(32), &args));
        }
        let mut extra: Vec<Hit> = Vec::new();
        let depth = per_term.iter().map(|l| l.len()).max().unwrap_or(0);
        for rank in 0..depth {
            for (ti, lst) in per_term.iter().enumerate() {
                if rank >= lst.len() { continue; }
                let h = &lst[rank];
                if seen.contains(&h.item.id) { continue; }
                seen.insert(h.item.id.clone());
                let mut hh = h.clone();
                hh.breakdown.insert("expansion".into(), json!(true));
                hh.breakdown.insert("expansion_term".into(), json!(terms[ti]));
                extra.push(hh);
            }
        }
        let protected_n = 5.min(k).min(base.len());
        let mut out_base: Vec<Hit> = Vec::new();
        for (i, h) in base.iter().enumerate() {
            let mut hh = h.clone();
            if i < protected_n { hh.breakdown.insert("protected".into(), json!(true)); }
            out_base.push(hh);
        }
        let mut merged = out_base;
        merged.extend(extra);
        // R5 rerank same-pool (slot expansion_rerank default True in Python W2)
        let rerank = self.slot_bool_pub("expansion_rerank", true);
        if rerank && merged.len() > protected_n {
            let head: Vec<Hit> = merged.iter().filter(|h| h.breakdown.get("protected").and_then(|v| v.as_bool()).unwrap_or(false)).cloned().collect();
            let mut rest: Vec<Hit> = merged.iter().filter(|h| !h.breakdown.get("protected").and_then(|v| v.as_bool()).unwrap_or(false)).cloned().collect();
            sort_score_id(&mut rest);
            let mut pooled = head.clone();
            pooled.extend(rest);
            if pooled.len() >= 3 {
                pooled = crate::diversity::dpp_order(pooled, 10, crate::diversity::RIDGE);
            }
            let pinned: Vec<Hit> = pooled.iter().filter(|h| h.breakdown.get("protected").and_then(|v| v.as_bool()).unwrap_or(false)).cloned().collect();
            let tail: Vec<Hit> = pooled.into_iter().filter(|h| !h.breakdown.get("protected").and_then(|v| v.as_bool()).unwrap_or(false)).collect();
            let mut m2 = pinned;
            m2.extend(tail);
            merged = m2;
        }
        merged.truncate(k);
        record_event_wrap(self, q, k, &merged, "expanded", None);
        merged
    }

    fn active_item(&self, item_id: &str, as_of: Option<f64>, scope: Option<&str>, safe: bool) -> Option<crate::Item> {
        // 镜像 Python _active()：archived / 时间有效性 / scope / tainted(safe)。
        let it = self.get_item(item_id).ok().flatten()?;
        if it.tier == "archived" { return None; }
        let at = as_of.unwrap_or_else(crate::now_seconds);
        if let Some(vt) = it.valid_to { if vt <= at { return None; } }
        if let Some(sc) = scope {
            let isc = if it.scope.is_empty() { "default" } else { it.scope.as_str() };
            if isc != sc { return None; }
        }
        if safe && it.tainted != 0 { return None; }
        Some(it)
    }

    pub fn query_hybrid_v2_surf(&self, q: &str, k: usize, opts: &QueryOpts, weights: Option<&Value>, use_schema: Option<bool>, rerank_flag: bool, record_event: bool) -> Value {
        let has_emb = self.intel.embedder.lock().map(|g| g.is_some()).unwrap_or(false);
        let intel_on = self.slot_bool_pub("intelligence_enabled", false) || has_emb;
        if !intel_on || !has_emb {
            let mut o = opts.clone();
            if opts.return_meta {
                o.return_meta = true;
                let v = self.query_full(q, k, &o).unwrap_or(json!({"hits": []}));
                return v;
            }
            return self.query_full(q, k, &o).unwrap_or(Value::Array(vec![]));
        }
        // ---- Python parity（api.py::query_hybrid_v2）----
        let mut w: HashMap<String, f64> = HashMap::from([
            ("lexical".to_string(), 0.40), ("vector".to_string(), 0.40),
            ("structured".to_string(), 0.10), ("graph".to_string(), 0.10),
        ]);
        if let Some(Value::Object(m)) = weights {
            for (key, v) in m { if let Some(f) = v.as_f64() { w.insert(key.clone(), f); } }
        }
        let schema_on = use_schema.unwrap_or_else(|| self.slot_bool_pub("schema_retrieval_enabled", false));
        let timings_on = opts.return_meta && self.slot_bool_pub("perf_timings_enabled", false);
        let t0 = std::time::Instant::now();
        let (mut embed_ms, mut vector_ms, mut structured_ms, mut graph_ms, mut schema_ms, mut rerank_ms) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0);
        let now = crate::now_seconds();
        let mut rankings: Vec<Vec<String>> = Vec::new();
        let mut channel_names: Vec<String> = Vec::new();
        let mut by_id: HashMap<String, Hit> = HashMap::new();

        // 1) lexical（非空才入列）
        let mut lo = opts.clone();
        lo.track = Some(false);
        lo.record_event = Some(false);
        if schema_on {
            let mut f = lo.filters.clone().unwrap_or_default();
            f.entry("schema_unit".to_string()).or_insert_with(|| json!(0));
            lo.filters = Some(f);
        }
        let t_lex = std::time::Instant::now();
        let lexical = query_with(self, q, k.max(16), &lo);
        let lexical_ms = crate::ms(t_lex.elapsed());
        if !lexical.is_empty() {
            channel_names.push("lexical".into());
            rankings.push(lexical.iter().map(|h| h.item.id.clone()).collect());
            for h in &lexical { by_id.entry(h.item.id.clone()).or_insert_with(|| h.clone()); }
        }

        // 2) vector（宿主注入优先，否则内置精确索引；_active + content_hash 过滤）
        let t_emb = std::time::Instant::now();
        let qvec = {
            let g = self.intel.embedder.lock().unwrap();
            g.as_ref().map(|e| e.embed(&[q.to_string()]).into_iter().next().unwrap_or_default()).unwrap_or_default()
        };
        embed_ms = crate::ms(t_emb.elapsed());
        if !qvec.is_empty() {
            let t_vec = std::time::Instant::now();
            let model_id = {
                let g = self.intel.embedder.lock().unwrap();
                g.as_ref().unwrap().spec().model_id.clone()
            };
            let vk = k.saturating_mul(2).max(16);
            let allowed: Option<Vec<String>> = if schema_on {
                Some(self.store.with_conn(|c| {
                    let mut stmt = c.prepare("SELECT id FROM items WHERE schema_unit = 0 ORDER BY created_at ASC, id ASC")?;
                    let mut rows = stmt.query([])?;
                    let mut v = Vec::new();
                    while let Some(r) = rows.next()? { v.push(r.get::<_, String>(0)?); }
                    Ok::<Vec<String>, crate::OuroError>(v)
                }).unwrap_or_default())
            } else { None };
            let host: Option<Vec<crate::intelligence::VectorHit>> = {
                let g = self.intel.vector_index.lock().unwrap();
                g.as_ref().map(|vi| vi.search(&qvec, vk, &model_id, allowed.as_deref()))
            };
            let vh: Vec<crate::intelligence::VectorHit> = match host {
                Some(v) => v,
                None => self.store.with_conn(|c| {
                    Ok(crate::intelligence::vector_index::search(c, &qvec, vk, &model_id, allowed.as_deref()))
                }).unwrap_or_default(),
            };
            let hash_map: HashMap<String, String> = self.store.with_conn(|c| {
                let mut m: HashMap<String, String> = HashMap::new();
                if let Ok(mut st) = c.prepare_cached("SELECT item_id, content_hash FROM item_vectors WHERE model_id=?1") {
                    if let Ok(mut rs) = st.query(rusqlite::params![&model_id]) {
                        while let Ok(Some(r)) = rs.next() {
                            let id: String = r.get(0).unwrap_or_default();
                            if let Ok(Some(h)) = r.get::<_, Option<String>>(1) { m.insert(id, h); }
                        }
                    }
                }
                Ok(m)
            }).unwrap_or_default();
            let mut vrows: Vec<Hit> = Vec::new();
            for v in vh {
                let Some(it) = self.active_item(&v.item_id, opts.as_of, opts.scope.as_deref(), opts.safe) else { continue };
                if schema_on && it.schema_unit.unwrap_or(0) != 0 { continue; }
                if hash_map.get(&v.item_id).map(|s| s.as_str()) != Some(it.hash.as_str()) { continue; }
                let mut h = crate::make_hit(&it, now, 0.0, None);
                h.score = v.score;
                h.breakdown.insert("vector".into(), json!(v.score));
                h.breakdown.insert("fusion".into(), json!("rrf"));
                by_id.entry(it.id.clone()).or_insert_with(|| h.clone());
                vrows.push(h);
            }
            if !vrows.is_empty() {
                channel_names.push("vector".into());
                rankings.push(vrows.iter().map(|h| h.item.id.clone()).collect());
            }
            vector_ms = crate::ms(t_vec.elapsed());
        }

        // 3) structured（slot + structured 文本子串；schema_on 时跳过）
        let toks: Vec<String> = q.to_lowercase().split_whitespace().map(|s| s.to_string()).collect();
        if !toks.is_empty() && !schema_on {
            let t_struct = std::time::Instant::now();
            let rows = self.store.with_conn(|c| {
                crate::store::all_items_filtered(c, false, true, opts.as_of, false, None)
                    .map_err(|e| crate::OuroError::InvalidPayload(e))
            }).unwrap_or_default();
            let mut srows: Vec<Hit> = Vec::new();
            for it in rows {
                if let Some(sc) = opts.scope.as_deref() {
                    let isc = if it.scope.is_empty() { "default" } else { it.scope.as_str() };
                    if isc != sc { continue; }
                }
                let slot = it.slot.clone().unwrap_or_default();
                let st = it.structured.as_ref().map(|v| serde_json::to_string(v).unwrap_or_default()).unwrap_or_else(|| "{}".to_string());
                let blob = format!("{} {}", slot, st).to_lowercase();
                if toks.iter().any(|t| blob.contains(t.as_str())) {
                    let mut h = crate::make_hit(&it, now, 1.0, None);
                    h.breakdown.insert("structured".into(), json!(1.0));
                    h.breakdown.insert("fusion".into(), json!("rrf"));
                    by_id.entry(it.id.clone()).or_insert_with(|| h.clone());
                    srows.push(h);
                }
            }
            if !srows.is_empty() {
                channel_names.push("structured".into());
                rankings.push(srows.iter().take(k.max(16)).map(|h| h.item.id.clone()).collect());
            }
            structured_ms = crate::ms(t_struct.elapsed());
        }

        // 4) graph（EntityGraph.expand，lexical 前 5 做种子，hops=1）
        let mut grows: Vec<Hit> = Vec::new();
        {
            let t_graph = std::time::Instant::now();
            let seeds: Vec<String> = lexical.iter().take(5).map(|h| h.item.id.clone()).collect();
            if !seeds.is_empty() {
                let eg = crate::intelligence::entities::EntityGraph::new(self);
                for row in eg.expand(&seeds, 1, opts.as_of) {
                    let Some(iid) = row.get("item_id").and_then(|v| v.as_str()).map(|s| s.to_string()) else { continue };
                    let Some(it) = self.active_item(&iid, opts.as_of, opts.scope.as_deref(), opts.safe) else { continue };
                    let sc = row.get("score").and_then(|v| v.as_f64()).filter(|s| *s != 0.0).unwrap_or(0.5);
                    let mut h = crate::make_hit(&it, now, sc, None);
                    h.breakdown.insert("graph".into(), json!(sc));
                    h.breakdown.insert("via_entity".into(), row.get("via_entity").cloned().unwrap_or(Value::Null));
                    h.breakdown.insert("hop".into(), row.get("hop").cloned().unwrap_or(Value::Null));
                    h.breakdown.insert("fusion".into(), json!("rrf"));
                    by_id.entry(it.id.clone()).or_insert_with(|| h.clone());
                    grows.push(h);
                }
            }
            graph_ms = crate::ms(t_graph.elapsed());
        }
        if !grows.is_empty() {
            channel_names.push("graph".into());
            rankings.push(grows.iter().map(|h| h.item.id.clone()).collect());
        }

        // 5) schema（use_schema 覆盖；非空才入列并取 schema_retrieval_weight）
        if schema_on {
            let t_schema = std::time::Instant::now();
            let sh = self.schema_channel(q, k.max(16), opts.as_of, opts.scope.as_deref(), opts.safe, use_schema);
            if !sh.is_empty() {
                channel_names.push("schema".into());
                rankings.push(sh.iter().map(|h| h.item.id.clone()).collect());
                w.insert("schema".to_string(), self.slot_f64_pub("schema_retrieval_weight", 0.10));
                for h in &sh {
                    let iid = h.item.id.clone();
                    if let Some(ex) = by_id.get_mut(&iid) {
                        for key in ["schema", "via_schema_link", "link_from"] {
                            if let Some(v) = h.breakdown.get(key) { ex.breakdown.insert(key.to_string(), v.clone()); }
                        }
                    } else {
                        by_id.insert(iid, h.clone());
                    }
                }
            }
            schema_ms = crate::ms(t_schema.elapsed());
        }

        if channel_names.is_empty() {
            let mut fo = opts.clone();
            fo.return_meta = false;
            return self.query_full(q, k, &fo).unwrap_or(Value::Array(vec![]));
        }
        let ws: Vec<f64> = channel_names.iter().map(|c| *w.get(c.as_str()).unwrap_or(&0.0)).collect();
        let fused = rrf_fuse(&rankings, 60.0, Some(&ws));
        let mut out: Vec<Hit> = Vec::new();
        for (iid, score) in &fused {
            if let Some(h) = by_id.get(iid) {
                let mut hh = h.clone();
                hh.score = r6(*score);
                hh.breakdown.insert("fusion".into(), json!("rrf"));
                hh.breakdown.insert("channels".into(), json!(channel_names));
                out.push(hh);
            }
        }
        sort_score_id(&mut out);
        if rerank_flag {
            let t_rr = std::time::Instant::now();
            // Python parity：rerank=True 且宿主 reranker 有绑定时调用 rerank；无绑定不重排。
            let reranked: Option<Vec<Hit>> = {
                let g = self.intel.reranker.lock().unwrap();
                g.as_ref().map(|rr| rr.rerank(q, &out, k))
            };
            if let Some(r) = reranked { out = r; }
            rerank_ms = crate::ms(t_rr.elapsed());
        }
        out.truncate(k);
        let w_val = serde_json::to_value(&w).unwrap_or_else(|_| json!({}));
        let rid = if record_event {
            record_event_wrap(self, q, k, &out, "hybrid_v2", Some(json!({
                "weights": w_val.clone(), "channels": channel_names,
                "actual_source": "hybrid_v2", "degraded": false, "degraded_reason": "",
            })))
        } else { String::new() };
        if record_event && !rid.is_empty() {
            let _ = self.store.log(now, "consume", None, &json!({
                "query_id": rid,
                "ids": out.iter().map(|h| h.item.id.clone()).collect::<Vec<_>>(),
            }));
        }
        let t_ser = std::time::Instant::now();
        let hits_val = Value::Array(out.iter().map(|h| serde_json::to_value(h).unwrap()).collect());
        let serialize_ms = crate::ms(t_ser.elapsed());
        if opts.return_meta {
            let mut meta = json!({"hits": hits_val, "recall_id": rid, "channels": channel_names, "weights": w_val});
            if timings_on {
                if let Some(m) = meta.as_object_mut() {
                    m.insert("timings".into(), json!({
                        "channels": {
                            "lexical_ms": lexical_ms, "embed_ms": embed_ms, "vector_ms": vector_ms,
                            "structured_ms": structured_ms, "graph_ms": graph_ms, "schema_ms": schema_ms,
                            "rerank_ms": rerank_ms, "serialize_ms": serialize_ms,
                        },
                        "total_ms": crate::ms(t0.elapsed()),
                    }));
                }
            }
            meta
        } else {
            hits_val
        }
    }

    pub fn schema_channel(&self, q: &str, k: usize, as_of: Option<f64>, scope: Option<&str>, safe: bool, use_schema: Option<bool>) -> Vec<Hit> {
        let flag = use_schema.unwrap_or_else(|| self.slot_bool_pub("schema_retrieval_enabled", false));
        if !flag { return Vec::new(); }
        let now = as_of.unwrap_or_else(crate::now_seconds);
        let units = self.store.with_conn(|c| {
            Ok(crate::store::schema_unit_items(c, scope, Some(now), false, safe))
        }).unwrap_or_default();
        if units.is_empty() { return Vec::new(); }
        let mut prepared: Vec<crate::Item> = Vec::new();
        let mut originals: HashMap<String, crate::Item> = HashMap::new();
        for it in units {
            let st = crate::intelligence::schema_units::st_obj(&it);
            let schema = st.get("schema").and_then(|v| v.as_object()).cloned().unwrap_or_default();
            let jv = |key: &str| -> String {
                schema.get(key).and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(" "))
                    .unwrap_or_default()
            };
            let blob = format!("{} {} {}", it.content, jv("keywords"), jv("tags")).trim().to_string();
            if blob.is_empty() { continue; }
            let mut clone = it.clone();
            clone.content = blob;
            clone.content_bg = Some(crate::encode_bigrams(&clone.content));
            originals.insert(it.id.clone(), it);
            prepared.push(clone);
        }
        if prepared.is_empty() { return Vec::new(); }
        let mut hits = crate::score_items(q, &prepared, now);
        // restore originals, keep prepared score
        for h in hits.iter_mut() {
            if let Some(orig) = originals.get(&h.item.id) { h.item = orig.clone(); }
        }
        let scan_max = self.slot_i64_pub("schema_scan_max", 8).max(0) as usize;
        if scan_max > 0 { hits.truncate(scan_max.max(k.min(hits.len()))); }
        let seed_n = (k.max(8)).min(self.slot_i64_pub("schema_expand_seeds", 4).max(0) as usize).max(1);
        let seed_ids: Vec<String> = hits.iter().take(seed_n).map(|h| h.item.id.clone()).collect();
        let mut out: Vec<Hit> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for h in hits {
            if !seen.insert(h.item.id.clone()) { continue; }
            let mut hh = h.clone();
            hh.breakdown.insert("schema".into(), json!(h.score));
            hh.breakdown.insert("via_schema_link".into(), json!(false));
            hh.breakdown.insert("fusion".into(), json!("rrf"));
            out.push(hh);
        }
        let max_links = self.slot_i64_pub("schema_expand_max", 8).max(0) as usize;
        let min_conf = self.slot_f64_pub("schema_link_min_confidence", 0.6);
        for seed_id in &seed_ids {
            let links = self.store.with_conn(|c| {
                Ok(crate::store::schema_links_of(c, seed_id, Some(now), "both", false))
            }).unwrap_or_default();
            for link in links {
                let conf = link.get("confidence").and_then(|v| v.as_f64()).unwrap_or(0.0);
                if conf < min_conf { continue; }
                let other_id = if link.get("from_item_id").and_then(|v| v.as_str()) == Some(seed_id.as_str()) {
                    link.get("to_item_id").and_then(|v| v.as_str()).unwrap_or("").to_string()
                } else {
                    link.get("from_item_id").and_then(|v| v.as_str()).unwrap_or("").to_string()
                };
                if other_id.is_empty() { continue; }
                if seen.contains(&other_id) || !originals.contains_key(&other_id) {
                    if let Some(ex) = out.iter_mut().find(|h| h.item.id == other_id) {
                        ex.breakdown.insert("via_schema_link".into(), json!(true));
                        ex.breakdown.insert("link_from".into(), json!(seed_id));
                    }
                    continue;
                }
                let Some(item) = originals.get(&other_id).cloned() else { continue };
                if item.tier == "archived" { continue; }
                if let Some(vt) = item.valid_to { if vt <= now { continue; } }
                if let Some(sc) = scope { if item.scope != sc { continue; } }
                if safe && item.tainted != 0 { continue; }
                seen.insert(other_id.clone());
                let mut hh = crate::make_hit(&item, now, 0.0, None);
                hh.score = r6(conf);
                hh.breakdown.insert("schema".into(), json!(conf));
                hh.breakdown.insert("via_schema_link".into(), json!(true));
                hh.breakdown.insert("link_from".into(), json!(seed_id));
                hh.breakdown.insert("fusion".into(), json!("rrf"));
                out.push(hh);
                if out.len() >= k.max(8) + max_links { return out; }
            }
        }
        out
    }
}
