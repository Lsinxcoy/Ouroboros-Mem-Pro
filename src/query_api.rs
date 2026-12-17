//! Full query surface (Python api.query parity): filters/levels/unit/safe/
//! utility/rerank/rrf/expand/diversity/budget/trace/track + meta return.

use crate::retrieval::{UtilityMap, UtilityRec, Weights};
use crate::{Hit, Item, MemoryCore, QueryOpts};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};

pub const SUPERSEDE_FACTOR: f64 = 0.5;
pub const HOP_RESERVE_MAX: usize = 2;
pub const EXPAND_SEEDS: usize = 3;
pub const EDGE_GAIN: f64 = 0.25;
pub const HOP_DECAY: f64 = 0.5;

fn fget<'a>(f: &'a Map<String, Value>, k: &str) -> Option<&'a Value> { f.get(k) }
fn fbool(f: &Map<String, Value>, k: &str) -> bool { f.get(k).and_then(|v| v.as_bool()).unwrap_or(false) }
fn fstr(f: &Map<String, Value>, k: &str) -> Option<String> {
    f.get(k).and_then(|v| v.as_str()).map(|s| s.to_string())
        .or_else(|| f.get(k).and_then(|v| v.as_i64()).map(|n| n.to_string()))
}
fn fnum(f: &Map<String, Value>, k: &str) -> Option<f64> { f.get(k).and_then(|v| v.as_f64()) }
fn fstrlist(f: &Map<String, Value>, k: &str) -> Option<Vec<String>> {
    match f.get(k) {
        Some(Value::Array(a)) => Some(a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()),
        Some(Value::String(s)) => Some(vec![s.clone()]),
        _ => None,
    }
}

fn fresh_of(item: &Item, now: f64, max_age_days: f64) -> Option<bool> {
    let compiled = item.compiled_at.or(Some(item.created_at))?;
    Some(now - compiled <= max_age_days * 86400.0)
}

fn tax_match(item: &Item, key: &str, want: &Value) -> bool {
    let got = match key {
        "node_type" => &item.node_type,
        "memory_type" => &item.memory_type,
        "network" => &item.network,
        _ => &item.memory_tier,
    };
    match want {
        Value::Array(a) => {
            let mut wants: HashSet<String> = a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect();
            if key == "network" && (wants.contains("working") || wants.contains("experience")) {
                wants.insert("working".into()); wants.insert("experience".into());
            }
            wants.contains(got)
        }
        Value::String(s) => {
            if key == "network" && (s == "working" || s == "experience") {
                got == "working" || got == "experience"
            } else { got == s }
        }
        _ => false,
    }
}

/// D4：query_full 的内部结果（Vec<Hit> 直通，不再进 serde_json::Value 往返）。
pub struct QueryOutcome {
    pub hits: Vec<Hit>,
    pub quarantine: Vec<Item>,
    pub vetoed_ids: HashSet<String>,
    pub query_id: String,
    pub trace_id: Option<String>,
    pub plan: Value,
    pub rerank: Value,
    pub budget_used: i64,
    pub dropped: i64,
    /// D7.1：slot `perf_timings_enabled` 且 return_meta 时的相位耗时。
    pub timings: Option<Value>,
}

impl MemoryCore {
    /// Full query (Python `query` parity). `opts` carries filters as JSON map.
    pub(crate) fn query_core(&self, q: &str, k_in: usize, opts: &QueryOpts) -> Result<QueryOutcome, String> {
        let timings_on = opts.return_meta && self.slot_bool("perf_timings_enabled", false);
        let t0 = std::time::Instant::now();
        let now = opts.as_of.unwrap_or_else(crate::now_seconds);
        let track = opts.track.unwrap_or(true);
        let record_event = opts.record_event.unwrap_or(true);
        let filters: Map<String, Value> = opts.filters.clone().unwrap_or_default();
        let mut levels: Vec<String> = opts.levels.clone()
            .unwrap_or_else(|| {
                let lv = self.slot_str("retrieval_levels", "item+chunk");
                if lv == "item+chunk" { vec!["item".into(), "chunk".into()] } else { vec!["item".into()] }
            });
        let mut k = k_in;
        let mut expand = opts.expand;
        let mut max_tokens = opts.max_tokens;
        let mut plan_json = Value::Null;
        if opts.auto_plan {
            let p = crate::intent_plan(q);
            plan_json = p.clone();
            levels = p.get("levels").and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                .unwrap_or(levels);
            expand = expand.max(p.get("expand").and_then(|v| v.as_i64()).unwrap_or(0) as usize);
            k = k.max(p.get("k").and_then(|v| v.as_i64()).unwrap_or(0) as usize);
            if max_tokens.is_none() {
                max_tokens = p.get("token_budget").and_then(|v| v.as_i64()).map(|n| n as usize);
            }
        }

        let mut rows: Vec<Item> = Vec::new();
        if levels.iter().any(|l| l == "item") {
            let su = fget(&filters, "schema_unit").map(|v| v.as_bool().unwrap_or(false));
            let got = self.store.with_conn(|c| {
                crate::store::all_items_filtered(c, false, true, Some(opts.as_of.unwrap_or(now)), opts.include_invalid, su)
                    .map_err(|e| crate::OuroError::InvalidPayload(e))
            }).map_err(|e| e.to_string())?;
            rows.extend(got);
        }
        if levels.iter().any(|l| l == "chunk") {
            let chunks = self.store.with_conn(|c| {
                Ok(crate::store::all_chunks(c, Some(opts.as_of.unwrap_or(now)), opts.include_invalid, opts.scope.as_deref()))
            }).map_err(|e| e.to_string())?;
            rows.extend(chunks);
        }
        let t_load = t0.elapsed();

        // scope / share
        if let Some(scope) = &opts.scope {
            if opts.share {
                rows.retain(|r| &r.scope == scope || crate::authority_rank(&r.authority) >= 2);
            } else {
                rows.retain(|r| &r.scope == scope);
            }
        }
        if let Some(kind) = fstr(&filters, "kind") { rows.retain(|r| r.kind == kind); }
        if let Some(tier) = fstr(&filters, "tier") { rows.retain(|r| r.tier == tier); }
        for tk in ["node_type", "memory_type", "network", "memory_tier"] {
            if let Some(want) = filters.get(tk) {
                let key = tk.to_string();
                rows.retain(|r| tax_match(r, &key, want));
            }
        }
        if let Some(st2) = fstr(&filters, "source_type") { rows.retain(|r| r.source_type == st2); }
        if let Some(su) = fget(&filters, "schema_unit").and_then(|v| v.as_bool()) {
            rows.retain(|r| (r.schema_unit.unwrap_or(0) != 0) == su);
        }
        if let Some(sk) = fstr(&filters, "skill_kind") {
            rows.retain(|r| r.skill_kind.as_deref().unwrap_or("") == sk);
        }
        if fstr(&filters, "network").as_deref() == Some("procedural") && !fbool(&filters, "include_factual") {
            rows.retain(|r| r.skill_kind.as_deref() != Some("factual"));
        }
        if let Some(mi) = fnum(&filters, "min_importance") { rows.retain(|r| r.importance >= mi); }
        if let Some(ma) = fstr(&filters, "min_authority") {
            let floor = crate::authority_rank(&ma);
            rows.retain(|r| crate::authority_rank(&r.authority) >= floor);
        }
        if let Some(depths) = fstrlist(&filters, "depth") {
            let wants: HashSet<String> = depths.into_iter().collect();
            rows.retain(|r| wants.contains(r.depth.as_deref().unwrap_or("semantic")));
        }
        if fbool(&filters, "exclude_tainted") { rows.retain(|r| r.tainted == 0); }
        if let Some(since) = fnum(&filters, "since_ts") { rows.retain(|r| r.created_at >= since); }
        // freshness marking (not a filter unless fresh_only)
        let mut fresh_map: HashMap<String, bool> = HashMap::new();
        for r in &rows {
            if let Some(fv) = fresh_of(r, now, 90.0) { fresh_map.insert(r.id.clone(), fv); }
        }
        if fbool(&filters, "fresh_only") {
            rows.retain(|r| fresh_map.get(&r.id).copied() != Some(false));
        }
        if opts.negative_only {
            rows.retain(|r| r.negative || r.polarity == -1);
        }
        // unit granularity
        let unit = if opts.unit.is_empty() { "item" } else { &opts.unit };
        if unit != "item" {
            rows = crate::retrieval::unit_rows(rows, unit).map_err(|e| e)?;
        }

        let quarantine: Vec<Item> = rows.iter().filter(|r| r.tainted != 0 || r.authority == "unknown").cloned().collect();
        if opts.safe {
            let qids: HashSet<String> = quarantine.iter().map(|r| r.id.clone()).collect();
            rows.retain(|r| !qids.contains(&r.id));
        }

        // utility evidence
        let utils: UtilityMap = self.load_utility();
        let mode = opts.relevance_mode.clone().unwrap_or_else(|| self.slot_str("relevance_mode", "bigram"));
        let stats = if mode == "bm25" {
            Some(crate::bm25::CorpusStats::new(&rows.iter().map(|r| r.content.clone()).collect::<Vec<_>>()))
        } else { None };
        let mut hits = crate::retrieval::score_items_ex(q, &rows, now, &Weights::default(), &utils, stats.as_ref());
        let t_score = t0.elapsed();

        // rerank (candidate-only)
        let mut rerank_meta = Value::Null;
        if opts.rerank.is_some() && !hits.is_empty() {
            let impl_name = opts.rerank.clone().unwrap_or_default();
            let ranked: HashMap<String, f64> = if impl_name == "noop" {
                hits.iter().map(|h| (h.item.id.clone(), h.score)).collect()
            } else {
                { use crate::rerank::Reranker as _; crate::rerank::LexicalUtilityReranker.rank(q, &hits) }.into_iter().collect()
            };
            for h in hits.iter_mut() {
                h.score = ranked.get(&h.item.id).copied().unwrap_or(h.score);
            }
            hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal).then(a.item.id.cmp(&b.item.id)));
            rerank_meta = json!({
                "candidate_set_hash": crate::rerank::candidate_set_hash(&hits),
                "reranker": if impl_name == "noop" { "NoopReranker" } else { "LexicalUtilityReranker" },
                "n": hits.len(),
            });
        }

        // RRF fusion (score rank vs relevance rank)
        if opts.fusion.as_deref() == Some("rrf") && !hits.is_empty() {
            let mut by_score: Vec<String> = hits.iter().map(|h| h.item.id.clone()).collect();
            by_score.sort_by(|a, b| {
                let sa = hits.iter().find(|h| h.item.id == *a).map(|h| h.score).unwrap_or(0.0);
                let sb = hits.iter().find(|h| h.item.id == *b).map(|h| h.score).unwrap_or(0.0);
                sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b))
            });
            let mut by_rel: Vec<String> = hits.iter().map(|h| h.item.id.clone()).collect();
            by_rel.sort_by(|a, b| {
                let ra = hits.iter().find(|h| h.item.id == *a).and_then(|h| h.breakdown.get("relevance")).and_then(|v| v.as_f64()).unwrap_or(0.0);
                let rb = hits.iter().find(|h| h.item.id == *b).and_then(|h| h.breakdown.get("relevance")).and_then(|v| v.as_f64()).unwrap_or(0.0);
                rb.partial_cmp(&ra).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b))
            });
            let fused = crate::retrieval::rrf_fuse(&[by_score, by_rel], 60.0, None);
            for h in hits.iter_mut() {
                h.score = (fused.get(&h.item.id).copied().unwrap_or(0.0) * 1e6).round() / 1e6;
            }
            hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal).then(a.item.id.cmp(&b.item.id)));
            let _ = self.record_routes(&["score", "relevance"], &[by_score_ids(&hits), by_rel_ids(&hits)], &HashSet::new());
        }

        // supersede demotion (Python superseded_by parity via map)
        let demote = crate::superseded_map_pub(&rows);
        let mut vetoed_ids: HashSet<String> = HashSet::new();
        for h in hits.iter_mut() {
            if let Some(sup) = demote.get(&h.item.id) {
                vetoed_ids.insert(h.item.id.clone());
                h.breakdown.insert("violation".into(), Value::String("superseded".into()));
                h.breakdown.insert("superseded_by".into(), Value::String(sup.clone()));
                h.score = (h.score * SUPERSEDE_FACTOR * 10000.0).round() / 10000.0;
            }
        }
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal).then(a.item.id.cmp(&b.item.id)));

        // margin-based review enqueue (track only)
        if track && opts.review_budget > 0 {
            let _ = self.enqueue_rank_critical(&hits[..k.min(hits.len())], opts.review_budget);
        }

        // hop expansion
        let view_now = opts.as_of.unwrap_or(now);
        if expand > 0 {
            hits = self.expand_hits(&hits, q, view_now, expand, opts.include_invalid);
        }
        // conflict marking
        hits = self.mark_conflicts(hits, view_now);

        // utility-in-ranking multiplier (HM melt gate)
        // 开槽门（P0-3，2026-12-16）：插件此前恒 helpful=True（侧车率恒 1.0），
        // 须待侧车 helpful 率落入 [0.3,0.9] 且样本 ≥200 条目后方可开槽，
        // 否则乘子是常数放大、无排序信息。
        if self.slot_bool("utility_in_ranking", false) && !self.utility_melted() {
            for h in hits.iter_mut() {
                let rate = self.utility_helpful_rate(&h.item.id);
                if rate > 0.0 {
                    h.score = h.score * (1.0 + 0.3 * rate);
                    h.breakdown.insert("utility_rate".into(), json!((rate * 1e6).round() / 1e6));
                }
            }
        }

        // constraint-first ordering: violation, conflict, hop, score, id
        hits.sort_by(|a, b| {
            let viol = |h: &Hit| h.breakdown.get("violation").is_some_and(|v| !v.is_null());
            let conf = |h: &Hit| h.breakdown.get("conflict").is_some_and(|v| !v.is_null());
            let hop = |h: &Hit| h.breakdown.get("hop").and_then(|v| v.as_i64()).unwrap_or(0);
            viol(a).cmp(&viol(b))
                .then(conf(a).cmp(&conf(b)))
                .then(hop(a).cmp(&hop(b)))
                .then(b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal))
                .then(a.item.id.cmp(&b.item.id))
        });

        // diversity DPP grouped
        if opts.diversity && hits.len() >= 3 {
            let mut groups: std::collections::BTreeMap<(bool, bool, i64), Vec<Hit>> = Default::default();
            for h in hits {
                let b = &h.breakdown;
                let key = (
                    b.get("violation").is_some_and(|v| !v.is_null()),
                    b.get("conflict").is_some_and(|v| !v.is_null()),
                    b.get("hop").and_then(|v| v.as_i64()).unwrap_or(0),
                );
                groups.entry(key).or_default().push(h);
            }
            let mut ordered = Vec::new();
            for (_, g) in groups {
                ordered.extend(crate::diversity::dpp_order(g, opts.diversity_top_n, crate::diversity::RIDGE));
            }
            hits = ordered;
        }

        // slot_current: keep only current version per slot
        let want_current = opts.slot_current.unwrap_or_else(|| self.slot_bool("slot_current_enabled", false));
        if want_current {
            keep_current(&mut hits);
        }

        let mut out = assemble_hits(&hits, k, opts.reserve_slots);
        let mut budget_used: i64 = out.iter().map(|h| ((h.item.content.chars().count() / 2).max(1)) as i64).sum();
        let mut dropped_for_budget: i64 = 0;
        if let Some(mt) = max_tokens {
            let mut packed = Vec::new();
            let mut used: i64 = 0;
            for h in out {
                let cost = (h.item.content.chars().count() / 2).max(1) as i64;
                if (used + cost) as usize > mt { dropped_for_budget += 1; continue; }
                used += cost;
                packed.push(h);
            }
            out = packed;
            budget_used = used;
        }

        // gravity ordering opt-in
        if opts.order == "gravity" {
            let prof = self.slot_str("decay_profile", "kind-layered");
            for h in out.iter_mut() {
                let age = (now - h.item.created_at).max(0.0);
                let ret = crate::retention_for(&h.item.kind, h.item.importance, h.item.decay_rate, age, &prof, h.item.access_count);
                let g = crate::lifecycle::gravity(&h.item, now, ret);
                h.breakdown.insert("gravity".into(), json!(g));
            }
            out.sort_by(|a, b| {
                let ga = a.breakdown.get("gravity").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let gb = b.breakdown.get("gravity").and_then(|v| v.as_f64()).unwrap_or(0.0);
                gb.partial_cmp(&ga).unwrap_or(std::cmp::Ordering::Equal).then(a.item.id.cmp(&b.item.id))
            });
        }

        let t_post = t0.elapsed();
        let qid = opts.event_id.clone().unwrap_or_else(|| crate::new_public_id("Q", now));
        let mode_str = opts.event_mode.clone().unwrap_or_else(|| "query".to_string());
        let ledger_on = record_event && self.slot_bool("recall_events", true);
        let route_stats = if ledger_on && opts.fusion.as_deref() == Some("rrf") {
            self.last_route_meta()
        } else { None };
        let ledger_rec = if ledger_on {
            Some(crate::LedgerRecord {
                recall_id: qid.clone(), ts: now, query: q.to_string(),
                mode: mode_str.clone(), scope: opts.scope.clone(), k: k as i64,
                selected_ids: out.iter().map(|h| h.item.id.clone()).collect(),
                scores: out.iter().map(|h| (h.score * 1e6).round() / 1e6).collect(),
                used_ids: None, zero_result: out.is_empty(),
                budget_used: Some(budget_used), dropped: dropped_for_budget,
                route_stats, parent_id: None,
                policy_id: Some(self.policy_snapshot(&mode_str)),
            })
        } else { None };

        // D6.3：查询尾写（ledger + track touch + audit log×2）合并为单事务。
        let log_query = json!({
            "q": q.chars().take(80).collect::<String>(), "k": k,
            "hits": hits.len().min(k) as i64, "levels": levels, "query_id": qid,
            "consumed": out.iter().map(|h| h.item.id.clone()).collect::<Vec<_>>(),
            "safe": opts.safe, "scope": opts.scope,
        });
        let log_consume = json!({
            "query_id": qid, "ids": out.iter().map(|h| h.item.id.clone()).collect::<Vec<_>>(),
        });
        let tx_res = self.store.with_tx(|c| {
            if let Some(rec) = &ledger_rec { let _ = Self::ledger_record_on(c, rec); }
            if track {
                for h in &out {
                    if h.item.kind == "chunk" { continue; }
                    let _ = c.execute(
                        "UPDATE items SET access_count = access_count + 1, last_access = ?1, importance = MAX(importance, ?2) WHERE id = ?3",
                        rusqlite::params![now, h.item.importance, h.item.id],
                    );
                }
            }
            let _ = crate::Store::log_on(c, now, "query", None, &log_query);
            let _ = crate::Store::log_on(c, now, "consume", None, &log_consume);
            Ok(())
        });
        let _ = tx_res;

        // track: utility retrieved increments（CPU / 侧车文件，不占事务）
        let mut util_now = utils;
        if track {
            for h in &out {
                let rec = util_now.entry(h.item.id.clone()).or_insert(UtilityRec { retrieved: 0, helpful: 0 });
                rec.retrieved += 1;
            }
            let pending = {
                let mut p = self.util_pending.lock().unwrap();
                *p += 1;
                *p
            };
            if pending >= 20 {
                let mut snap = util_now.clone();
                self.save_utility(&snap);
                snap.clear();
                let _ = &snap;
            }
        }

        let mut trace_id: Option<String> = None;
        if opts.trace {
            let tm = opts.trace_meta.clone().unwrap_or_default();
            let answer = out.first().map(|h| h.item.content.chars().take(200).collect::<String>());
            let tid = format!("TR-{}-{}", now as i64, crate::sha256_hex(&format!("{}{}", q, now))[..8].to_string());
            let trace_v = json!({
                "trace_id": tid, "ts": now, "query": q,
                "session": tm.get("session"), "generation": tm.get("generation").and_then(|v| v.as_i64()),
                "harness_version": tm.get("harness_version"), "snapshot_id": tm.get("snapshot_id"),
                "retrieved_ids": out.iter().map(|h| h.item.id.clone()).collect::<Vec<_>>(),
                "answer": answer, "gold": tm.get("gold"), "outcome": tm.get("outcome"),
                "tokens": budget_used, "split": tm.get("split").and_then(|v| v.as_str()).unwrap_or("dev"),
                "relation_type": tm.get("relation_type"), "source": tm.get("source").and_then(|v| v.as_str()).unwrap_or("host"),
                "parent_trace": tm.get("parent_trace"),
                "detail": {"query_id": qid, "safe": opts.safe, "scope": opts.scope, "k": k, "levels": levels},
            });
            let _ = self.record_trace_value(&trace_v);
            trace_id = Some(tid);
        }

        if track && expand > 0 {
            let ids: Vec<String> = out.iter().map(|h| h.item.id.clone()).collect();
            let _ = self.reinforce_refs(&ids);
        }

        let t_ledger = t0.elapsed();
        let timings = if timings_on {
            Some(json!({
                "load_ms": crate::ms(t_load),
                "score_ms": crate::ms(t_score.saturating_sub(t_load)),
                "post_ms": crate::ms(t_post.saturating_sub(t_score)),
                "ledger_ms": crate::ms(t_ledger.saturating_sub(t_post)),
                "total_ms": crate::ms(t_ledger),
            }))
        } else { None };

        Ok(QueryOutcome {
            hits: out, quarantine, vetoed_ids, query_id: qid, trace_id,
            plan: plan_json, rerank: rerank_meta, budget_used, dropped: dropped_for_budget,
            timings,
        })
    }

    pub fn query_full(&self, q: &str, k_in: usize, opts: &QueryOpts) -> Result<Value, String> {
        let t_full = std::time::Instant::now();
        let o = self.query_core(q, k_in, opts)?;
        if opts.return_meta {
            let neg: Vec<Value> = o.hits.iter()
                .filter(|h| h.item.negative || h.item.polarity == -1)
                .map(|h| serde_json::to_value(h).unwrap()).collect();
            let vetoed: Vec<Value> = o.hits.iter().filter(|h| o.vetoed_ids.contains(&h.item.id))
                .map(|h| serde_json::to_value(h).unwrap()).collect();
            let quar: Vec<Value> = o.quarantine.iter()
                .map(|it| serde_json::to_value(it).unwrap()).collect();
            let mut meta = json!({
                "hits": o.hits, "quarantine": quar, "negative_evidence": neg,
                "vetoed": vetoed, "query_id": o.query_id, "recall_id": o.query_id,
                "trace_id": o.trace_id, "safe": opts.safe, "scope": opts.scope,
                "plan": o.plan, "budget_used": o.budget_used,
                "dropped_for_budget": o.dropped, "rerank": o.rerank,
            });
            if let Some(mut tv) = o.timings {
                if let Some(m) = tv.as_object_mut() {
                    let full_ms = crate::ms(t_full.elapsed());
                    let core_total = m.get("total_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    m.insert("serialize_ms".into(), json!(((full_ms - core_total).max(0.0) * 1000.0).round() / 1000.0));
                    m.insert("full_ms".into(), json!(full_ms));
                }
                if let Some(m) = meta.as_object_mut() { m.insert("timings".into(), tv); }
            }
            return Ok(meta);
        }
        Ok(Value::Array(o.hits.iter().map(|h| serde_json::to_value(h).unwrap()).collect()))
    }

    pub fn query_ex_full(&self, q: &str, k: usize, opts: &QueryOpts) -> Result<Value, String> {
        let mut o = opts.clone();
        o.return_meta = true;
        self.query_full(q, k, &o)
    }

    fn mark_conflicts(&self, mut hits: Vec<Hit>, now: f64) -> Vec<Hit> {
        if hits.is_empty() { return hits; }
        let ids: Vec<String> = hits.iter().map(|h| h.item.id.clone()).collect();
        let edges = self.store.with_conn(|c| Ok(crate::store::contradicts_between(c, &ids, Some(now)))).unwrap_or_default();
        let mut by_id: HashMap<String, usize> = HashMap::new();
        for (i, h) in hits.iter().enumerate() { by_id.insert(h.item.id.clone(), i); }
        for (f, t) in edges {
            if f == t { continue; }
            for (src, peer) in [(&f, &t), (&t, &f)] {
                if let Some(&i) = by_id.get(src) {
                    hits[i].breakdown.entry("conflict".to_string())
                        .or_insert_with(|| Value::String(peer.clone()));
                }
            }
        }
        hits
    }

    fn expand_hits(&self, hits: &[Hit], q: &str, now: f64, hops: usize, include_invalid: bool) -> Vec<Hit> {
        let mut seen: HashSet<String> = hits.iter().map(|h| h.item.id.clone()).collect();
        let mut out: Vec<Hit> = hits.to_vec();
        for h in out.iter_mut() {
            h.breakdown.insert("hop".into(), json!(0));
        }
        let mut frontier: Vec<Hit> = hits.iter().take(EXPAND_SEEDS).cloned().collect();
        for hop in 1..=hops.max(1) {
            let mut nxt: Vec<Hit> = Vec::new();
            for seed in &frontier {
                let pid = seed.item.id.clone();
                let pent = seed.item.structured.as_ref()
                    .and_then(|v| v.get("entity")).and_then(|v| v.as_str()).map(|s| s.to_string());
                let refs = self.refs_at(&pid, now);
                for (f, t, rel, w_ref) in refs {
                    let nid = if f == pid { t.clone() } else { f.clone() };
                    if seen.contains(&nid) { continue; }
                    let Some(item) = self.get_item(&nid).map_err(|e| e.to_string()).ok().flatten() else { continue };
                    if item.tier == "archived" { continue; }
                    if !include_invalid {
                        if let Some(vt) = item.valid_to { if vt <= now { continue; } }
                    }
                    let own = crate::relevance_of(q, &item.content);
                    let ent = item.structured.as_ref().and_then(|v| v.get("entity")).and_then(|v| v.as_str());
                    if own <= 0.0 && !(pent.is_some() && ent == pent.as_deref()) { continue; }
                    seen.insert(nid.clone());
                    let wfac = 1.0 + EDGE_GAIN * (w_ref.max(0.0) - crate::HEBBIAN_ETA) / (crate::EDGE_W_CAP - crate::HEBBIAN_ETA);
                    let sc = seed.score * HOP_DECAY.powi(hop as i32) * wfac;
                    let root = seed.breakdown.get("root").and_then(|v| v.as_str()).unwrap_or(&pid).to_string();
                    let mut b = Map::new();
                    b.insert("hop".into(), json!(hop as i64));
                    b.insert("parent".into(), json!(pid));
                    b.insert("root".into(), json!(root));
                    b.insert("relation".into(), json!(rel));
                    b.insert("edge_weight".into(), json!((w_ref * 10000.0).round() / 10000.0));
                    b.insert("evidence".into(), json!((own * 10000.0).round() / 10000.0));
                    match crate::violation_of(&item, now) {
                        Some(v) => { b.insert("violation".into(), Value::String(v.to_string())); }
                        None => { b.insert("violation".into(), Value::Null); }
                    }
                    let entry = Hit { item, score: (sc * 10000.0).round() / 10000.0, breakdown: b };
                    out.push(entry.clone());
                    nxt.push(entry);
                }
            }
            frontier = nxt;
            if frontier.is_empty() { break; }
        }
        out
    }

    pub fn refs_at(&self, item_id: &str, now: f64) -> Vec<(String, String, String, f64)> {
        self.store.with_conn(|c| {
            let mut stmt = c.prepare(
                "SELECT from_id, to_id, relation, weight FROM refs WHERE (from_id=?1 OR to_id=?1)
                 AND (valid_from IS NULL OR valid_from <= ?2) AND (valid_to IS NULL OR valid_to > ?2)",
            )?;
            let mut rows = stmt.query(rusqlite::params![item_id, now])?;
            let mut out = Vec::new();
            while let Some(r) = rows.next()? {
                let w: Option<f64> = r.get(3)?;
                out.push((r.get(0)?, r.get(1)?, r.get(2)?, w.unwrap_or(crate::HEBBIAN_ETA)));
            }
            Ok(out)
        }).unwrap_or_default()
    }
}

fn by_score_ids(hits: &[Hit]) -> Vec<String> { hits.iter().map(|h| h.item.id.clone()).collect() }
fn by_rel_ids(hits: &[Hit]) -> Vec<String> { hits.iter().map(|h| h.item.id.clone()).collect() }

fn keep_current(hits: &mut Vec<Hit>) {
    let mut best: HashMap<String, ((i64, f64), usize)> = HashMap::new();
    for (i, h) in hits.iter().enumerate() {
        let Some(slot) = &h.item.slot else { continue };
        if slot.is_empty() { continue; }
        let key = (h.item.version, h.item.created_at);
        match best.get(slot) {
            None => { best.insert(slot.clone(), (key, i)); }
            Some(&(cur, _)) => {
                if key > cur { best.insert(slot.clone(), (key, i)); }
            }
        }
    }
    let keep: HashSet<usize> = best.values().map(|v| v.1).collect();
    let mut idx = 0usize;
    hits.retain(|h| {
        let drop_it = h.item.slot.as_deref().map(|s| !s.is_empty()).unwrap_or(false) && !keep.contains(&idx);
        idx += 1;
        !drop_it
    });
}

pub fn assemble_hits(hits: &[Hit], k: usize, reserve_slots: Option<usize>) -> Vec<Hit> {
    let hop_n: Vec<Hit> = hits.iter().filter(|h| h.breakdown.get("hop").and_then(|v| v.as_i64()).unwrap_or(0) > 0).cloned().collect();
    if hop_n.is_empty() { return hits.iter().take(k).cloned().collect(); }
    let r = reserve_slots.unwrap_or(HOP_RESERVE_MAX).min(k);
    if r == 0 { return hits.iter().take(k).cloned().collect(); }
    let hop0: Vec<Hit> = hits.iter().filter(|h| h.breakdown.get("hop").and_then(|v| v.as_i64()).unwrap_or(0) == 0).cloned().collect();
    let order: HashMap<String, usize> = hop0.iter().enumerate().map(|(i, h)| (h.item.id.clone(), i)).collect();
    let mut hop_sorted = hop_n;
    hop_sorted.sort_by(|a, b| {
        let ra = a.breakdown.get("root").and_then(|v| v.as_str()).and_then(|s| order.get(s)).copied().unwrap_or(999);
        let rb = b.breakdown.get("root").and_then(|v| v.as_str()).and_then(|s| order.get(s)).copied().unwrap_or(999);
        ra.cmp(&rb)
            .then(a.breakdown.get("hop").and_then(|v| v.as_i64()).unwrap_or(0)
                .cmp(&b.breakdown.get("hop").and_then(|v| v.as_i64()).unwrap_or(0)))
            .then(b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal))
            .then(a.item.id.cmp(&b.item.id))
    });
    let mut picked: Vec<Hit> = hop0.iter().take(k.saturating_sub(r)).cloned().collect();
    picked.extend(hop_sorted.iter().take(r).cloned());
    if picked.len() < k {
        let chosen: HashSet<String> = picked.iter().map(|h| format!("{}|{:p}", h.item.id, h)).collect();
        let _ = chosen;
        let picked_ids: HashSet<String> = picked.iter().map(|h| h.item.id.clone()).collect();
        for h in hits {
            if picked.len() >= k { break; }
            if !picked_ids.contains(&h.item.id) { picked.push(h.clone()); }
        }
    }
    picked.truncate(k);
    picked
}
