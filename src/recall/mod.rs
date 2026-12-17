//! Recall strategies (Python recall/ parity): 16 modes, registry, dispatch,
//! fail-open fallback to query, ledger recording.

use crate::retrieval::rrf_fuse;
use crate::{Hit, Item, MemoryCore, QueryOpts};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

pub const CANONICAL: &[&str] = &[
    "global", "by_query", "memory_v2", "hela", "decay", "adaptive",
    "diverse", "causal", "confident", "beam", "state_grounded",
    "generative", "evidence", "goal_directed", "iterative", "four_network",
];

pub fn aliases() -> HashMap<&'static str, &'static str> {
    HashMap::from([
        ("recall", "global"), ("recall_by_query", "by_query"),
        ("query_memory_v2", "memory_v2"), ("recall_with_hela", "hela"),
        ("recall_with_decay", "decay"), ("recall_adaptive", "adaptive"),
        ("recall_diverse", "diverse"), ("recall_causal", "causal"),
        ("recall_confident", "confident"), ("recall_beam", "beam"),
        ("recall_state_grounded", "state_grounded"), ("recall_generative", "generative"),
        ("recall_with_evidence", "evidence"), ("recall_goal_directed", "goal_directed"),
        ("recall_iterative", "iterative"), ("four_network", "four_network"),
    ])
}

pub fn canonical_mode(mode: &str) -> Result<String, String> {
    let key = mode.trim();
    let resolved = aliases().get(key).copied().unwrap_or(key);
    if CANONICAL.contains(&resolved) {
        Ok(resolved.to_string())
    } else {
        Err(format!("unknown recall mode: {mode}"))
    }
}

pub fn mode_layer(mode: &str) -> Result<&'static str, String> {
    let c = canonical_mode(mode)?;
    Ok(match c.as_str() {
        "by_query" | "causal" | "hela" | "iterative" => "candidate",
        "global" | "four_network" => "view",
        "adaptive" | "beam" | "decay" | "diverse" | "goal_directed" | "state_grounded" => "rerank",
        "confident" | "evidence" | "generative" => "annotate",
        _ => "facade",
    })
}

#[derive(Debug, Clone)]
pub struct RecallRequest {
    pub q: String,
    pub k: usize,
    pub mode: String,
    pub filters: Option<Map<String, Value>>,
    pub as_of: Option<f64>,
    pub safe: bool,
    pub levels: Option<Vec<String>>,
    pub unit: String,
    pub track: bool,
    pub goal: Option<String>,
    pub session: Option<String>,
    pub scope: Option<String>,
    pub working_state: Option<Value>,
    pub budget: usize,
    pub extras: Map<String, Value>,
}

impl Default for RecallRequest {
    fn default() -> Self {
        Self {
            q: String::new(), k: 8, mode: "global".into(), filters: None,
            as_of: None, safe: true, levels: None, unit: "item".into(),
            track: false, goal: None, session: None, scope: None,
            working_state: None, budget: 32, extras: Map::new(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct RecallResult {
    pub hits: Vec<Hit>,
    pub meta: Map<String, Value>,
    pub text: Option<String>,
}

fn r6(x: f64) -> f64 { (x * 1000000.0).round() / 1000000.0 }
fn r4(x: f64) -> f64 { (x * 10000.0).round() / 10000.0 }

fn st_map(item: &Item) -> Map<String, Value> {
    match &item.structured {
        Some(Value::Object(m)) => m.clone(),
        Some(Value::String(s)) => serde_json::from_str::<Map<String, Value>>(s).unwrap_or_default(),
        _ => Map::new(),
    }
}

fn get_ws_goal(core: &MemoryCore, session: &str) -> Option<String> {
    let ws = core.get_working_state_pub(session)?;
    ws.get("goal").and_then(|v| v.as_str()).map(|s| s.to_string())
}

pub fn rows_for(core: &MemoryCore, req: &RecallRequest) -> Vec<Item> {
    let now = req.as_of.unwrap_or_else(crate::now_seconds);
    let mut rows = core.store.with_conn(|c| {
        crate::store::all_items_filtered(c, false, true, Some(now), false, None)
            .map_err(|e| crate::OuroError::InvalidPayload(e))
    }).unwrap_or_default();
    let f = req.filters.clone().unwrap_or_default();
    if let Some(k) = f.get("kind").and_then(|v| v.as_str()) {
        rows.retain(|r| r.kind == k);
    }
    if let Some(t) = f.get("tier").and_then(|v| v.as_str()) {
        rows.retain(|r| r.tier == t);
    }
    for key in ["node_type", "memory_type", "network", "memory_tier"] {
        if let Some(want) = f.get(key) {
            let get = |r: &Item| -> String {
                match key {
                    "node_type" => r.node_type.clone(),
                    "memory_type" => r.memory_type.clone(),
                    "network" => r.network.clone(),
                    _ => r.memory_tier.clone(),
                }
            };
            match want {
                Value::Array(a) => {
                    let mut wants: HashSet<String> = a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect();
                    if key == "network" && (wants.contains("working") || wants.contains("experience")) {
                        wants.insert("working".into()); wants.insert("experience".into());
                    }
                    rows.retain(|r| wants.contains(&get(r)));
                }
                Value::String(s) => {
                    if key == "network" && (s == "working" || s == "experience") {
                        rows.retain(|r| { let g = get(r); g == "working" || g == "experience" });
                    } else {
                        rows.retain(|r| &get(r) == s);
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(mi) = f.get("min_importance").and_then(|v| v.as_f64()) {
        rows.retain(|r| r.importance >= mi);
    }
    if let Some(scope) = &req.scope {
        rows.retain(|r| &r.scope == scope);
    }
    if req.safe {
        rows.retain(|r| r.tainted == 0 && r.authority != "unknown");
    }
    rows
}

pub fn make_hit(item: &Item, now: f64, relevance: f64, extra: Option<Map<String, Value>>) -> Hit {
    crate::make_hit(item, now, relevance, extra)
}

pub fn dedupe_hits(hits: Vec<Hit>, k: usize) -> Vec<Hit> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for h in hits {
        if seen.insert(h.item.id.clone()) {
            out.push(h);
            if out.len() >= k { break; }
        }
    }
    out
}

fn sort_score_id(hits: &mut [Hit]) {
    hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal).then(a.item.id.cmp(&b.item.id)));
}

fn record_routes_pub(core: &MemoryCore, channels: &[&str], rankings: &[Vec<String>], selected: &HashSet<String>) -> Value {
    core.record_routes_pub(channels, rankings, selected)
}

fn query_opts_from_req(req: &RecallRequest, _k: usize, track: bool) -> QueryOpts {
    let mut q = QueryOpts::default();
    q.filters = req.filters.clone();
    q.levels = req.levels.clone();
    if !req.unit.is_empty() { q.unit = req.unit.clone(); }
    q.track = Some(track);
    q.safe = req.safe;
    q.scope = req.scope.clone();
    q.as_of = req.as_of;
    q.event_id = req.extras.get("event_id").and_then(|v| v.as_str()).map(|s| s.to_string());
    q
}

fn query_hits(core: &MemoryCore, q: &str, k: usize, req: &RecallRequest) -> Vec<Hit> {
    let o = query_opts_from_req(req, k, false);
    match core.query_full(q, k, &o) {
        Ok(Value::Array(a)) => a.into_iter().filter_map(|h| serde_json::from_value::<Hit>(h).ok()).collect(),
        Ok(_) => Vec::new(),
        Err(_) => Vec::new(),
    }
}

fn fts_hits(core: &MemoryCore, q: &str, k: usize, now: f64) -> Vec<Hit> {
    let has = core.store.with_conn(|c| Ok(crate::fts::ensure_fts(c))).unwrap_or(false);
    if has {
        let rows_found: Vec<(String, f64)> = core.store.with_conn(|c| {
            Ok(crate::fts::fts_ids(c, q, k))
        }).unwrap_or_default();
        let mut lh: Vec<Hit> = Vec::new();
        for (iid, rank) in rows_found {
            if let Some(item) = core.get_item(&iid).ok().flatten() {
                let rel = 1.0 / (1.0 + rank.abs());
                let mut h = crate::make_hit(&item, now, rel, None);
                h.breakdown.insert("fts".into(), json!(true));
                h.breakdown.insert("fts_rank".into(), json!(rank));
                lh.push(h);
            }
        }
        lh
    } else {
        let rows = core.store.with_conn(|c| {
            crate::store::all_items_filtered(c, false, true, Some(now), false, None)
                .map_err(|e| crate::OuroError::InvalidPayload(e))
        }).unwrap_or_default();
        crate::fts::bm25_search(&rows, q, k, now)
    }
}

fn has_fts(core: &MemoryCore) -> bool {
    core.store.with_conn(|c| Ok(crate::fts::ensure_fts(c))).unwrap_or(false)
}

// ---------------------------------------------------------------- strategies

fn run_global(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let now = req.as_of.unwrap_or_else(crate::now_seconds);
    let rows = rows_for(core, req);
    let n = (req.k * 2).max(32);
    let mut ranked: BTreeMap<String, Vec<Item>> = BTreeMap::new();
    let mut r_active = rows.clone();
    r_active.sort_by(|a, b| b.importance.partial_cmp(&a.importance).unwrap_or(std::cmp::Ordering::Equal)
        .then(b.access_count.cmp(&a.access_count)).then(a.id.cmp(&b.id)));
    ranked.insert("active".into(), r_active);
    let mut r_long: Vec<Item> = rows.iter().filter(|r| r.tier == "long").cloned().collect();
    r_long.sort_by(|a, b| b.created_at.partial_cmp(&a.created_at).unwrap_or(std::cmp::Ordering::Equal).then(a.id.cmp(&b.id)));
    ranked.insert("long_term".into(), r_long);
    let mut r_short: Vec<Item> = rows.iter().filter(|r| r.tier == "short").cloned().collect();
    r_short.sort_by(|a, b| b.created_at.partial_cmp(&a.created_at).unwrap_or(std::cmp::Ordering::Equal).then(a.id.cmp(&b.id)));
    ranked.insert("short_term".into(), r_short);
    let mut r_concept: Vec<Item> = rows.iter().filter(|r| r.node_type == "concept").cloned().collect();
    r_concept.sort_by(|a, b| b.importance.partial_cmp(&a.importance).unwrap_or(std::cmp::Ordering::Equal).then(a.id.cmp(&b.id)));
    ranked.insert("concept".into(), r_concept);
    let mut r_recent = rows.clone();
    r_recent.sort_by(|a, b| b.created_at.partial_cmp(&a.created_at).unwrap_or(std::cmp::Ordering::Equal).then(a.id.cmp(&b.id)));
    ranked.insert("recent".into(), r_recent);

    let routes = ["active", "long_term", "short_term", "concept", "recent"];
    let mut rankings: Vec<Vec<String>> = Vec::new();
    let mut by_id: HashMap<String, Hit> = HashMap::new();
    for name in routes {
        let list = ranked.get(name).cloned().unwrap_or_default();
        let hits: Vec<Hit> = list[..n.min(list.len())].iter().map(|it| make_hit(it, now, 0.0, None)).collect();
        for h in &hits { by_id.entry(h.item.id.clone()).or_insert_with(|| h.clone()); }
        rankings.push(hits.iter().map(|h| h.item.id.clone()).collect());
    }
    let default_w = vec![3.0, 1.0, 1.0, 1.0, 1.0];
    let weights: Vec<f64> = match req.extras.get("route_weights") {
        Some(Value::Array(a)) if a.len() == routes.len() => a.iter().map(|x| x.as_f64().unwrap_or(1.0)).collect(),
        _ => default_w.clone(),
    };
    let fused = rrf_fuse(&rankings, 60.0, Some(&weights));
    let mut out: Vec<Hit> = Vec::new();
    for (iid, score) in &fused {
        if let Some(h) = by_id.get(iid) {
            let mut hh = h.clone();
            hh.score = r6(*score);
            hh.breakdown.insert("fusion".into(), json!("rrf"));
            hh.breakdown.insert("channels".into(), json!(routes));
            out.push(hh);
        }
    }
    sort_score_id(&mut out);
    out = dedupe_hits(crate::query_api::assemble_hits(&out, req.k, None), req.k);
    if let Some(qid) = req.extras.get("event_id").and_then(|v| v.as_str()) {
        let _ = core.store.log(now, "consume", None,
            &json!({"query_id": qid, "ids": out.iter().map(|h| h.item.id.clone()).collect::<Vec<_>>() }));
    }
    let selected: HashSet<String> = out.iter().map(|h| h.item.id.clone()).collect();
    let route_meta = record_routes_pub(core, &routes, &rankings, &selected);
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("global"));
    meta.insert("routes".into(), route_meta);
    meta.insert("candidates".into(), json!(rows.len()));
    meta.insert("route_weights".into(), json!(weights));
    meta.insert("view_only".into(), json!(true));
    meta.insert("actual_source".into(), json!("global"));
    meta.insert("activation".into(), json!({"query_ignored": true, "routes": routes}));
    RecallResult { hits: out, meta, text: None }
}

fn run_by_query(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let now = req.as_of.unwrap_or_else(crate::now_seconds);
    let has = has_fts(core);
    let wide = (req.k * 4).max(32);
    let bigram_all = query_hits(core, &req.q, wide, req);
    let lexical_all = if has {
        // NOTE: fts_search callbacks get_item per hit; must NOT hold the
        // connection lock while calling back (Mutex is non-reentrant -> deadlock).
        // Fetch ids+ranks under lock via a free helper, then hydrate outside.
        let rows_found: Vec<(String, f64)> = core.store.with_conn(|c| {
            Ok(crate::fts::fts_ids(c, &req.q, wide))
        }).unwrap_or_default();
        let mut lh: Vec<Hit> = Vec::new();
        for (iid, rank) in rows_found {
            if let Some(item) = core.get_item(&iid).ok().flatten() {
                let rel = 1.0 / (1.0 + rank.abs());
                let mut h = crate::make_hit(&item, now, rel, None);
                h.breakdown.insert("fts".into(), json!(true));
                h.breakdown.insert("fts_rank".into(), json!(rank));
                lh.push(h);
            }
        }
        lh
    } else {
        let rows = core.store.with_conn(|c| {
            crate::store::all_items_filtered(c, false, true, Some(now), false, None)
                .map_err(|e| crate::OuroError::InvalidPayload(e))
        }).unwrap_or_default();
        crate::fts::bm25_search(&rows, &req.q, wide, now)
    };
    let allowed: HashSet<String> = rows_for(core, req).into_iter().map(|r| r.id).collect();
    let bigram: Vec<Hit> = bigram_all.into_iter().filter(|h| allowed.contains(&h.item.id)).collect();
    let lexical: Vec<Hit> = lexical_all.into_iter().filter(|h| allowed.contains(&h.item.id)).collect();
    if lexical.is_empty() && bigram.is_empty() {
        let g = run_global(core, req);
        let mut meta = Map::new();
        meta.insert("mode".into(), json!("by_query"));
        meta.insert("has_fts".into(), json!(has));
        meta.insert("routes".into(), g.meta.get("routes").cloned().unwrap_or(Value::Null));
        meta.insert("degraded".into(), json!(true));
        meta.insert("reason".into(), json!("no-lexical-hit"));
        meta.insert("degraded_reason".into(), json!("no-lexical-hit"));
        meta.insert("actual_source".into(), json!("global_fallback"));
        meta.insert("activation".into(), json!({"bigram_n": 0, "fts_n": 0}));
        return RecallResult { hits: g.hits, meta, text: None };
    }
    let rankings = vec![
        bigram.iter().map(|h| h.item.id.clone()).collect::<Vec<_>>(),
        lexical.iter().map(|h| h.item.id.clone()).collect::<Vec<_>>(),
    ];
    let fused = rrf_fuse(&rankings, 60.0, Some(&[3.0, 1.0]));
    let mut by_id: HashMap<String, Hit> = HashMap::new();
    for h in bigram.iter().chain(lexical.iter()) { by_id.entry(h.item.id.clone()).or_insert_with(|| h.clone()); }
    let mut out: Vec<Hit> = Vec::new();
    for (iid, score) in &fused {
        if let Some(h) = by_id.get(iid) {
            let mut hh = h.clone();
            hh.score = r6(*score);
            hh.breakdown.insert("fusion".into(), json!("rrf"));
            hh.breakdown.insert("channels".into(), json!(["bigram", "fts"]));
            out.push(hh);
        }
    }
    sort_score_id(&mut out);
    out.truncate(req.k);
    let selected: HashSet<String> = out.iter().map(|h| h.item.id.clone()).collect();
    let route_meta = record_routes_pub(core, &["bigram", "fts"], &rankings, &selected);
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("by_query"));
    meta.insert("has_fts".into(), json!(has));
    meta.insert("routes".into(), route_meta);
    meta.insert("candidates".into(), json!(by_id.len()));
    meta.insert("actual_source".into(), json!("by_query_lexical"));
    meta.insert("activation".into(), json!({"bigram_n": bigram.len(), "fts_n": lexical.len()}));
    RecallResult { hits: out, meta, text: None }
}

fn expand_graph(core: &MemoryCore, req: &RecallRequest, seeds_in: &[Hit], hop: usize, decay: f64, causal_only: bool, seed_source: String) -> (Vec<Hit>, usize, usize, String) {
    let now = req.as_of.unwrap_or_else(crate::now_seconds);
    let mut by_id: HashMap<String, Hit> = HashMap::new();
    for h in seeds_in { by_id.insert(h.item.id.clone(), h.clone()); }
    let mut frontier: Vec<String> = by_id.keys().cloned().collect();
    let mut expanded = 0usize;
    let mut edges = 0usize;
    let causal_rels: HashSet<&str> = ["causes","caused_by","causal","leads_to","because","prevents"].into_iter().collect();
    for depth in 1..=hop.max(1) {
        let mut nxt: Vec<String> = Vec::new();
        for sid in &frontier {
            for (f, t, rel, w) in core.refs_of(sid).unwrap_or_default() {
                let nid = if f == *sid { t.clone() } else { f.clone() };
                if causal_only {
                    if !causal_rels.contains(rel.as_str()) { continue; }
                    edges += 1;
                }
                if by_id.contains_key(&nid) || nxt.contains(&nid) { continue; }
                let Some(item) = core.get_item(&nid).ok().flatten() else { continue };
                let relv = if causal_only { 0.3 } else { 0.25 } / depth as f64;
                let extra = {
                    let mut m = Map::new();
                    m.insert("indirect".into(), json!(true));
                    m.insert("hops".into(), json!(depth));
                    m.insert("via".into(), json!(sid));
                    m.insert("relation".into(), json!(rel));
                    m.insert("edge_weight".into(), json!(w));
                    m
                };
                let mut h = make_hit(&item, now, relv, Some(extra));
                h.breakdown.insert("indirect".into(), json!(true));
                h.score = r6(h.score * decay.powi(depth as i32));
                by_id.insert(nid.clone(), h);
                nxt.push(nid);
                expanded += 1;
            }
        }
        frontier = nxt;
        if frontier.is_empty() { break; }
    }
    let mut hits: Vec<Hit> = by_id.into_values().collect();
    sort_score_id(&mut hits);
    hits.truncate(req.k);
    let mut fuse_mode = "mult_decay".to_string();
    let graph_active = if causal_only { edges } else { expanded };
    if graph_active > 0 && core.slot_bool_pub("graph_rrf_fuse", false) {
        let seed_rank: Vec<String> = seeds_in.iter().map(|h| h.item.id.clone()).collect();
        let seed_set: HashSet<String> = seed_rank.iter().cloned().collect();
        let graph_rank: Vec<String> = hits.iter().filter(|h| !seed_set.contains(&h.item.id)).map(|h| h.item.id.clone()).collect();
        if !graph_rank.is_empty() {
            let fused = rrf_fuse(&[seed_rank.clone(), graph_rank.clone()], 60.0, None);
            let by_score: HashMap<String, Hit> = hits.iter().map(|h| (h.item.id.clone(), h.clone())).collect();
            let mut ordered: Vec<(String, f64)> = fused.into_iter().collect();
            ordered.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
            let mut merged: Vec<Hit> = Vec::new();
            for (iid, score) in ordered {
                if let Some(h) = by_score.get(&iid) {
                    let mut hh = h.clone();
                    hh.score = r6(score);
                    hh.breakdown.insert("fusion".into(), json!("rrf"));
                    let gr = graph_rank.iter().position(|x| x == &iid).map(|p| p as i64).unwrap_or(-1);
                    hh.breakdown.insert("graph_rank".into(), json!(gr));
                    merged.push(hh);
                }
            }
            merged.truncate(req.k);
            hits = merged;
            fuse_mode = "rrf".into();
        }
    }
    let source = if graph_active > 0 {
        if causal_only { "causal_graph".into() } else { "hela_graph".into() }
    } else { seed_source };
    (hits, expanded, edges, { let _ = &fuse_mode; source })
}

fn seeds_for_graph(core: &MemoryCore, req: &RecallRequest) -> (Vec<Hit>, String, bool) {
    let now = req.as_of.unwrap_or_else(crate::now_seconds);
    let has = has_fts(core);
    let wide = (req.k * 3).max(24);
    let bigram = if !req.q.trim().is_empty() { query_hits(core, &req.q, wide, req) } else { Vec::new() };
    let lexical = if has { fts_hits(core, &req.q, wide, now) } else { Vec::new() };
    let mut seeds: Vec<Hit> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for h in bigram.iter().chain(lexical.iter()) {
        if seen.insert(h.item.id.clone()) { seeds.push(h.clone()); }
    }
    if seeds.is_empty() {
        (run_global(core, req).hits, "global_fallback".into(), has)
    } else {
        (seeds, "lexical".into(), has)
    }
}

fn run_causal(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let deep = req.extras.get("deep").and_then(|v| v.as_i64()).unwrap_or(3).max(1) as usize;
    let (seeds, seed_source, has) = seeds_for_graph(core, req);
    let seed_n = seeds.len();
    let (hits, _expanded, edges, source) = expand_graph(core, req, &seeds, deep, 0.7, true, seed_source);
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("causal"));
    meta.insert("has_fts".into(), json!(has));
    meta.insert("causal_edges".into(), json!(edges));
    meta.insert("seed_count".into(), json!(seed_n));
    meta.insert("actual_source".into(), json!(source));
    meta.insert("activation".into(), json!({
        "seeds_n": seed_n, "edges_seen": edges,
        "expanded_n": seed_n.saturating_sub(seed_n),
        "seed_source": if edges > 0 { "lexical" } else { "lexical" },
        "fuse": "mult_decay",
    }));
    // expanded_n accurate:
    let expanded_n = hits.len().saturating_sub(seed_n);
    if let Some(a) = meta.get_mut("activation").and_then(|v| v.as_object_mut()) {
        a.insert("expanded_n".into(), json!(expanded_n));
    }
    if edges == 0 {
        meta.insert("degraded".into(), json!(true));
        meta.insert("degraded_reason".into(), json!("no_graph_edges"));
    }
    RecallResult { hits, meta, text: None }
}

fn run_hela(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let hop = req.extras.get("hop").and_then(|v| v.as_i64()).unwrap_or(2).max(1) as usize;
    let (seeds, seed_source, has) = seeds_for_graph(core, req);
    let seed_n = seeds.len();
    let (hits, expanded, _edges, source) = expand_graph(core, req, &seeds, hop, 0.6, false, seed_source);
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("hela"));
    meta.insert("has_fts".into(), json!(has));
    meta.insert("expanded".into(), json!(expanded));
    meta.insert("hops".into(), json!(hop));
    meta.insert("seed_count".into(), json!(seed_n));
    meta.insert("actual_source".into(), json!(source));
    meta.insert("activation".into(), json!({
        "seeds_n": seed_n, "expanded_n": expanded,
        "seed_source": if expanded > 0 { "lexical" } else { "lexical" },
        "fuse": "mult_decay",
    }));
    if expanded == 0 {
        meta.insert("degraded".into(), json!(true));
        meta.insert("degraded_reason".into(), json!("no_graph_edges"));
    }
    RecallResult { hits, meta, text: None }
}

fn run_iterative(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let base = if !req.q.trim().is_empty() { run_by_query(core, req) } else { run_global(core, req) };
    let rounds = req.extras.get("rounds").and_then(|v| v.as_i64()).unwrap_or(2).max(1) as usize;
    let budget = req.extras.get("budget").and_then(|v| v.as_i64()).unwrap_or(req.budget as i64).max(1) as usize;
    let mut ids: HashSet<String> = base.hits.iter().map(|h| h.item.id.clone()).collect();
    let mut out: Vec<Hit> = base.hits.clone();
    let mut terms_all: Vec<String> = Vec::new();
    let mut used_rounds = 0usize;
    let now = req.as_of.unwrap_or_else(crate::now_seconds);
    let rows = core.store.with_conn(|c| {
        crate::store::all_items_filtered(c, false, true, None, true, None)
            .map_err(|e| crate::OuroError::InvalidPayload(e))
    }).unwrap_or_default();
    let stats = crate::bm25::CorpusStats::new(&rows.iter().map(|r| r.content.clone()).collect::<Vec<_>>());
    for _round in 0..rounds {
        if out.len() >= budget { break; }
        let seeds: Vec<String> = out.iter().take(3).map(|h| h.item.content.clone()).collect();
        let mut terms = crate::expansion::expand_terms(&req.q, &seeds, Some(&stats), 3, 1.0, None);
        terms.retain(|t| !terms_all.contains(t));
        if terms.is_empty() { break; }
        terms_all.extend(terms.iter().cloned());
        let mut per_term: Vec<Vec<Hit>> = Vec::new();
        for term in &terms {
            per_term.push(fts_hits(core, term, (req.k).max(8), now));
        }
        let mut cursors = vec![0usize; per_term.len()];
        let mut added = 0usize;
        let mut progress = true;
        while progress && out.len() < budget {
            progress = false;
            for (ti, term) in terms.iter().enumerate() {
                if out.len() >= budget { break; }
                let lst = &per_term[ti];
                while cursors[ti] < lst.len() {
                    let mut h = lst[cursors[ti]].clone();
                    cursors[ti] += 1;
                    if !ids.insert(h.item.id.clone()) { continue; }
                    h.breakdown.insert("iterative".into(), json!(true));
                    h.breakdown.insert("expanded_term".into(), json!(term));
                    out.push(h);
                    added += 1;
                    progress = true;
                    break;
                }
            }
        }
        used_rounds += 1;
        if added == 0 { break; }
    }
    sort_score_id(&mut out);
    let added_n = out.len().saturating_sub(base.hits.len());
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("iterative"));
    meta.insert("rounds".into(), json!(used_rounds));
    meta.insert("expanded_terms".into(), json!(terms_all));
    meta.insert("budget_used".into(), json!(out.len()));
    meta.insert("budget".into(), json!(budget));
    meta.insert("routes".into(), base.meta.get("routes").cloned().unwrap_or(Value::Null));
    meta.insert("actual_source".into(), json!(if added_n > 0 { "iterative_expand".to_string() } else { base.meta.get("actual_source").and_then(|v| v.as_str()).unwrap_or("by_query").to_string() }));
    meta.insert("activation".into(), json!({"rounds_used": used_rounds, "terms": terms_all, "added_n": added_n}));
    if added_n == 0 {
        meta.insert("degraded".into(), json!(true));
        meta.insert("degraded_reason".into(), json!("no_expansion_added"));
    }
    out.truncate(req.k);
    RecallResult { hits: out, meta, text: None }
}

fn detect_intent(q: &str) -> &'static str {
    let low = q.to_lowercase();
    let has = |pats: &[&str]| pats.iter().any(|p| low.contains(&p.to_lowercase()));
    if has(&["怎么","如何","步骤","流程","安装","配置","部署","how to","step","install","deploy"]) { return "procedural"; }
    if has(&["昨天","今天","最近","上次","时间","何时","when","last time","recent"]) { return "temporal"; }
    if has(&["为什么","原因","导致","因为","why","cause","because"]) { return "causal"; }
    if has(&["是什么","定义","含义","what is","define","meaning"]) { return "factual"; }
    "semantic"
}

fn run_adaptive(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let base = if !req.q.trim().is_empty() { run_by_query(core, req) } else { run_global(core, req) };
    let intent = detect_intent(&req.q);
    let boosts_table = req.extras.get("intent_boosts").cloned();
    let default_table = json!({
        "procedural": {"procedure": 1.5, "rule": 1.1},
        "temporal": {"episode": 1.5, "fact": 1.1},
        "causal": {"relation": 1.5, "concept": 1.2},
        "factual": {"fact": 1.5, "concept": 1.2},
        "semantic": {},
    });
    let table = boosts_table.as_ref().filter(|v| v.is_object()).unwrap_or(&default_table);
    let boosts = table.get(intent).and_then(|v| v.as_object()).cloned().unwrap_or_default();
    let mut out: Vec<Hit> = Vec::new();
    let mut boosted = 0usize;
    for h in &base.hits {
        let boost = boosts.get(&h.item.node_type).and_then(|v| v.as_f64()).unwrap_or(1.0);
        if boost != 1.0 { boosted += 1; }
        let mut hh = h.clone();
        hh.score = r6(hh.score * boost);
        hh.breakdown.insert("intent".into(), json!(intent));
        hh.breakdown.insert("intent_boost".into(), json!(boost));
        out.push(hh);
    }
    sort_score_id(&mut out);
    out.truncate(req.k);
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("adaptive"));
    meta.insert("intent".into(), json!(intent));
    meta.insert("routes".into(), base.meta.get("routes").cloned().unwrap_or(Value::Null));
    meta.insert("actual_source".into(), json!(base.meta.get("actual_source").and_then(|v| v.as_str()).unwrap_or("by_query")));
    meta.insert("activation".into(), json!({"transform_applied": boosted > 0, "intent": intent, "boosted_n": boosted}));
    if boosted == 0 {
        meta.insert("degraded".into(), json!(true));
        meta.insert("degraded_reason".into(), json!("no_intent_boost"));
    }
    RecallResult { hits: out, meta, text: None }
}

fn run_beam(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let mut weights = vec![0.5, 0.3, 0.2];
    if let Some(Value::Array(a)) = req.extras.get("beam_weights") {
        if a.len() == 3 && a.iter().all(|x| x.as_f64().is_some()) {
            weights = a.iter().map(|x| x.as_f64().unwrap()).collect();
        }
    }
    let mut wide_req = req.clone();
    wide_req.k = req.k.max(32);
    let base = run_by_query(core, &wide_req);
    let take_n = req.k.max(32);
    let mut out: Vec<Hit> = Vec::new();
    for h in base.hits.iter().take(take_n) {
        let relevance = h.breakdown.get("relevance").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let fts_v = if h.breakdown.get("fts").map(|v| !v.is_null()).unwrap_or(false) { 1.0 } else { 0.0 };
        let imp = crate::effective_importance(&h.item);
        let score = weights[0] * relevance + weights[1] * fts_v + weights[2] * imp;
        let mut hh = h.clone();
        hh.score = r6(score);
        hh.breakdown.insert("beam_relevance".into(), json!(r4(relevance)));
        hh.breakdown.insert("beam_fts".into(), json!(fts_v));
        hh.breakdown.insert("beam_importance".into(), json!(r4(imp)));
        hh.breakdown.insert("beam_proxy".into(), json!(true));
        out.push(hh);
    }
    sort_score_id(&mut out);
    out.truncate(req.k);
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("beam"));
    meta.insert("weights".into(), json!(weights));
    meta.insert("proxy".into(), json!(true));
    meta.insert("routes".into(), base.meta.get("routes").cloned().unwrap_or(Value::Null));
    meta.insert("actual_source".into(), json!(base.meta.get("actual_source").and_then(|v| v.as_str()).unwrap_or("by_query")));
    meta.insert("activation".into(), json!({"transform_applied": true, "wide_k": take_n}));
    RecallResult { hits: out, meta, text: None }
}

fn label_for(conf: f64) -> &'static str {
    if conf >= 0.9 { "high" } else if conf >= 0.7 { "medium" } else if conf >= 0.4 { "low" } else { "abstain" }
}

fn run_confident(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let base = if !req.q.trim().is_empty() { run_by_query(core, req) } else { run_global(core, req) };
    let mut counts: BTreeMap<String, i64> = BTreeMap::new();
    for k in ["high","medium","low","abstain"] { counts.insert(k.into(), 0); }
    let mut out: Vec<Hit> = Vec::new();
    for h in &base.hits {
        let conf = crate::effective_importance(&h.item);
        let mut hh = h.clone();
        hh.breakdown.insert("confidence".into(), json!(r4(conf)));
        let lvl = label_for(conf);
        hh.breakdown.insert("confidence_level".into(), json!(lvl));
        *counts.entry(lvl.to_string()).or_insert(0) += 1;
        out.push(hh);
    }
    out.truncate(req.k);
    let all_abstain = !out.is_empty() && out.iter().all(|h| h.breakdown.get("confidence_level").and_then(|v| v.as_str()) == Some("abstain"));
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("confident"));
    meta.insert("levels".into(), json!(counts));
    meta.insert("thresholds".into(), json!([0.9, 0.7, 0.4]));
    meta.insert("routes".into(), base.meta.get("routes").cloned().unwrap_or(Value::Null));
    meta.insert("confidence_semantics".into(), json!("importance_label_not_probability"));
    meta.insert("actual_source".into(), json!(base.meta.get("actual_source").and_then(|v| v.as_str()).unwrap_or("by_query")));
    meta.insert("activation".into(), json!({"transform_applied": true, "label_counts": counts}));
    if all_abstain {
        meta.insert("degraded".into(), json!(true));
        meta.insert("degraded_reason".into(), json!("all_abstain_labels"));
    }
    RecallResult { hits: out, meta, text: None }
}

fn decay_weight(mt: &str, age_seconds: f64) -> f64 {
    let (shape, scale) = match mt {
        "procedural" => (0.0, 1.0),
        "critical" => (0.8, 1200.0),
        "core" => (1.0, 240.0),
        "background" => (2.0, 4.0),
        _ => (1.5, 100.0),
    };
    if shape == 0.0 { return 1.0; }
    let hours = (age_seconds.max(0.0)) / 3600.0;
    (-((hours / scale).powf(shape))).exp()
}

fn run_decay(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let now = req.as_of.unwrap_or_else(crate::now_seconds);
    let base = if !req.q.trim().is_empty() { run_by_query(core, req) } else { run_global(core, req) };
    let mut out: Vec<Hit> = Vec::new();
    for h in &base.hits {
        let age = (now - h.item.created_at).max(0.0);
        let w = decay_weight(&h.item.memory_type, age);
        let mut hh = h.clone();
        hh.score = r6(hh.score * w);
        hh.breakdown.insert("decay".into(), json!(r4(w)));
        out.push(hh);
    }
    sort_score_id(&mut out);
    out.truncate(req.k);
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("decay"));
    meta.insert("decayed".into(), json!(out.len()));
    meta.insert("routes".into(), base.meta.get("routes").cloned().unwrap_or(Value::Null));
    meta.insert("actual_source".into(), json!(base.meta.get("actual_source").and_then(|v| v.as_str()).unwrap_or("by_query")));
    meta.insert("activation".into(), json!({"transform_applied": true, "decayed_n": out.len()}));
    RecallResult { hits: out, meta, text: None }
}

fn run_diverse(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let mut wide_req = req.clone();
    wide_req.k = req.k.max(32);
    let base = if !req.q.trim().is_empty() { run_by_query(core, &wide_req) } else { run_global(core, &wide_req) };
    let applied = base.hits.len() >= 3;
    let mut hits = crate::diversity::dpp_order(base.hits.clone(), base.hits.len(), crate::diversity::RIDGE);
    hits.truncate(req.k);
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("diverse"));
    meta.insert("diversity_applied".into(), json!(applied));
    meta.insert("candidates".into(), json!(base.hits.len()));
    meta.insert("routes".into(), base.meta.get("routes").cloned().unwrap_or(Value::Null));
    meta.insert("actual_source".into(), json!(base.meta.get("actual_source").and_then(|v| v.as_str()).unwrap_or("by_query")));
    meta.insert("activation".into(), json!({"transform_applied": applied, "candidates_n": base.hits.len()}));
    if !applied {
        meta.insert("degraded".into(), json!(true));
        meta.insert("degraded_reason".into(), json!("too_few_candidates_for_dpp"));
    }
    RecallResult { hits, meta, text: None }
}

fn merge_list(dst: &mut Vec<String>, src: Option<&Value>) {
    if let Some(Value::Array(a)) = src {
        for x in a {
            if let Some(s) = x.as_str() {
                if !s.is_empty() && !dst.iter().any(|d| d == s) { dst.push(s.to_string()); }
            }
        }
    }
}

fn run_evidence(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let mut base = if !req.q.trim().is_empty() { run_by_query(core, req) } else { run_global(core, req) };
    let (mut ids, mut neg, mut refs): (Vec<String>, Vec<String>, Vec<String>) = (Vec::new(), Vec::new(), Vec::new());
    for h in base.hits.iter_mut() {
        let st = st_map(&h.item);
        merge_list(&mut ids, st.get("evidence_ids"));
        merge_list(&mut neg, st.get("negative_evidence"));
        merge_list(&mut refs, st.get("evidence_refs"));
        if !ids.is_empty() || !neg.is_empty() {
            h.breakdown.insert("evidence".into(), json!({"ids": ids.clone(), "negative": neg.clone()}));
        }
    }
    let has_ev = !ids.is_empty() || !neg.is_empty();
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("evidence"));
    meta.insert("appended".into(), json!(has_ev));
    meta.insert("evidence".into(), json!({"ids": ids, "negative": neg, "refs": refs, "appended": has_ev}));
    meta.insert("routes".into(), base.meta.get("routes").cloned().unwrap_or(Value::Null));
    meta.insert("actual_source".into(), json!(base.meta.get("actual_source").and_then(|v| v.as_str()).unwrap_or("by_query")));
    meta.insert("activation".into(), json!({"transform_applied": has_ev, "evidence_n": ids_len(&meta)}));
    if !has_ev {
        meta.insert("degraded".into(), json!(true));
        meta.insert("degraded_reason".into(), json!("no_evidence_fields"));
    }
    RecallResult { hits: base.hits, meta, text: None }
}
fn ids_len(meta: &Map<String, Value>) -> usize {
    meta.get("evidence").and_then(|v| v.get("ids")).and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0)
}

fn run_four_network(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let networks = ["working", "semantic", "procedural", "episodic"];
    let mut rankings: Vec<Vec<String>> = Vec::new();
    let mut by_id: HashMap<String, Hit> = HashMap::new();
    let mut per_net: BTreeMap<String, usize> = BTreeMap::new();
    for net in networks {
        let mut f = req.filters.clone().unwrap_or_default();
        f.insert("network".into(), json!(net));
        let mut sub = req.clone();
        sub.filters = Some(f);
        sub.k = req.k.max(8);
        let res = run_global(core, &sub);
        per_net.insert(net.to_string(), res.hits.len());
        rankings.push(res.hits.iter().map(|h| h.item.id.clone()).collect());
        for mut h in res.hits {
            h.breakdown.insert("network".into(), json!(net));
            by_id.entry(h.item.id.clone()).or_insert(h);
        }
    }
    let fused = rrf_fuse(&rankings, 60.0, None);
    let mut out: Vec<Hit> = Vec::new();
    for (iid, score) in &fused {
        if let Some(h) = by_id.get(iid) {
            let mut hh = h.clone();
            hh.score = r6(*score);
            hh.breakdown.insert("fusion".into(), json!("rrf"));
            hh.breakdown.insert("channels".into(), json!(networks));
            out.push(hh);
        }
    }
    sort_score_id(&mut out);
    out.truncate(req.k);
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("four_network"));
    meta.insert("networks".into(), json!(per_net));
    meta.insert("view_only".into(), json!(true));
    meta.insert("actual_source".into(), json!("four_network_view"));
    meta.insert("activation".into(), json!({"query_ignored": true, "networks": per_net}));
    RecallResult { hits: out, meta, text: None }
}

fn run_generative(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let mut base = if !req.q.trim().is_empty() { run_by_query(core, req) } else { run_global(core, req) };
    let mut gists: Vec<String> = Vec::new();
    for h in base.hits.iter_mut() {
        let st = st_map(&h.item);
        let g = st.get("gist").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        if !g.is_empty() {
            gists.push(g.clone());
            h.breakdown.insert("gist".into(), json!(g));
        }
    }
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("generative"));
    meta.insert("generative".into(), json!(!gists.is_empty()));
    meta.insert("gists".into(), json!(gists.len()));
    meta.insert("llm_calls".into(), json!(0));
    meta.insert("routes".into(), base.meta.get("routes").cloned().unwrap_or(Value::Null));
    meta.insert("actual_source".into(), json!(base.meta.get("actual_source").and_then(|v| v.as_str()).unwrap_or("by_query")));
    meta.insert("activation".into(), json!({"transform_applied": !gists.is_empty(), "gist_n": gists.len()}));
    if gists.is_empty() {
        meta.insert("degraded".into(), json!(true));
        meta.insert("degraded_reason".into(), json!("no_gist_fields"));
    }
    let text = gists.iter().take(req.k).cloned().collect::<Vec<_>>().join("\n");
    RecallResult { hits: base.hits, meta, text: if text.is_empty() { None } else { Some(text) } }
}

fn run_goal_directed(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let mut goal = req.goal.clone();
    if goal.is_none() {
        if let Some(session) = &req.session {
            goal = get_ws_goal(core, session);
        }
    }
    let base = if !req.q.trim().is_empty() { run_by_query(core, req) } else { run_global(core, req) };
    let Some(goal_s) = goal else {
        let mut b = base.clone();
        b.meta.insert("mode".into(), json!("goal_directed"));
        b.meta.insert("goal".into(), Value::Null);
        b.meta.insert("degraded".into(), json!(true));
        b.meta.insert("degraded_reason".into(), json!("no_goal"));
        let src = base.meta.get("actual_source").and_then(|v| v.as_str()).unwrap_or("by_query").to_string();
        b.meta.insert("actual_source".into(), json!(src));
        b.meta.insert("activation".into(), json!({"transform_applied": false, "goal_present": false}));
        return b;
    };
    let matching: Vec<Hit> = base.hits.iter()
        .filter(|h| st_map(&h.item).get("goal").and_then(|v| v.as_str()).map(|g| g == goal_s).unwrap_or(false))
        .cloned().collect();
    let mut hits: Vec<Hit> = if matching.is_empty() { base.hits.clone() } else { matching.clone() };
    for h in hits.iter_mut() {
        if st_map(&h.item).get("goal").and_then(|v| v.as_str()).map(|g| g == goal_s).unwrap_or(false) {
            h.breakdown.insert("goal_match".into(), json!(true));
        }
    }
    hits.truncate(req.k);
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("goal_directed"));
    meta.insert("goal".into(), json!(goal_s));
    meta.insert("matched".into(), json!(matching.len()));
    meta.insert("routes".into(), base.meta.get("routes").cloned().unwrap_or(Value::Null));
    meta.insert("actual_source".into(), json!(base.meta.get("actual_source").and_then(|v| v.as_str()).unwrap_or("by_query")));
    meta.insert("activation".into(), json!({"transform_applied": !matching.is_empty(), "goal_present": true}));
    if matching.is_empty() {
        meta.insert("degraded".into(), json!(true));
        meta.insert("degraded_reason".into(), json!("goal_no_match"));
    }
    RecallResult { hits, meta, text: None }
}

fn run_state_grounded(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    let ws_goal = req.session.as_deref().and_then(|s| get_ws_goal(core, s));
    let ws_present = req.session.is_some() || req.working_state.is_some();
    if !ws_present {
        let mut res = if !req.q.trim().is_empty() { run_by_query(core, req) } else { run_global(core, req) };
        let src = res.meta.get("actual_source").and_then(|v| v.as_str()).unwrap_or("by_query").to_string();
        res.meta.insert("mode".into(), json!("state_grounded"));
        res.meta.insert("grounded".into(), json!(false));
        res.meta.insert("degraded".into(), json!(true));
        res.meta.insert("degraded_reason".into(), json!("no_working_state"));
        res.meta.insert("actual_source".into(), json!(src));
        res.meta.insert("activation".into(), json!({"transform_applied": false, "state_present": false}));
        return res;
    }
    let goal = ws_goal.or_else(|| req.working_state.as_ref().and_then(|w| w.get("goal")).and_then(|v| v.as_str()).map(|s| s.to_string()));
    let base = if !req.q.trim().is_empty() { run_by_query(core, req) } else { run_global(core, req) };
    let mut out: Vec<Hit> = Vec::new();
    for h in &base.hits {
        let st = st_map(&h.item);
        if let Some(session) = &req.session {
            if st.get("session").and_then(|v| v.as_str()).map(|s| s != session).unwrap_or(true) { continue; }
        }
        let boost = if let Some(g) = &goal {
            if st.get("goal").and_then(|v| v.as_str()).map(|s| s == g).unwrap_or(false) { 1.3 } else { 1.0 }
        } else { 1.0 };
        let mut hh = h.clone();
        hh.score = r6(hh.score * boost);
        hh.breakdown.insert("grounded".into(), json!(true));
        hh.breakdown.insert("state_boost".into(), json!(boost));
        out.push(hh);
    }
    sort_score_id(&mut out);
    out.truncate(req.k);
    let mut meta = Map::new();
    meta.insert("mode".into(), json!("state_grounded"));
    meta.insert("grounded".into(), json!(true));
    meta.insert("session".into(), json!(req.session.clone().unwrap_or_default()));
    meta.insert("goal".into(), goal.map(|g| json!(g)).unwrap_or(Value::Null));
    meta.insert("routes".into(), base.meta.get("routes").cloned().unwrap_or(Value::Null));
    meta.insert("actual_source".into(), json!(base.meta.get("actual_source").and_then(|v| v.as_str()).unwrap_or("by_query")));
    meta.insert("activation".into(), json!({"transform_applied": true, "state_present": true, "state_hits": out.len()}));
    RecallResult { hits: out, meta, text: None }
}

fn run_memory_v2(core: &MemoryCore, req: &RecallRequest) -> RecallResult {
    if req.q.trim().is_empty() {
        let mut res = run_global(core, req);
        res.meta.insert("mode".into(), json!("memory_v2"));
        res.meta.insert("strategy".into(), json!("facade-global"));
        res.meta.insert("degraded".into(), json!(true));
        res.meta.insert("degraded_reason".into(), json!("facade_global"));
        res.meta.insert("actual_source".into(), json!("global_fallback"));
        res.meta.insert("activation".into(), json!({"facade": true, "transform_applied": false}));
        return res;
    }
    let mut res = run_by_query(core, req);
    let base_src = res.meta.get("actual_source").and_then(|v| v.as_str()).unwrap_or("by_query_lexical").to_string();
    res.meta.insert("mode".into(), json!("memory_v2"));
    res.meta.insert("strategy".into(), json!("facade-fts"));
    res.meta.insert("actual_source".into(), json!(base_src));
    res.meta.insert("activation".into(), json!({"facade": true, "transform_applied": false}));
    if res.meta.get("degraded").and_then(|v| v.as_bool()).unwrap_or(false) {
        let dr = res.meta.get("degraded_reason").and_then(|v| v.as_str()).unwrap_or("facade_fts_base_degraded").to_string();
        res.meta.insert("degraded_reason".into(), json!(dr));
    } else {
        res.meta.insert("degraded".into(), json!(true));
        res.meta.insert("degraded_reason".into(), json!("facade_fts_identity"));
    }
    res
}

pub fn run_strategy(core: &MemoryCore, req: &RecallRequest) -> Result<RecallResult, String> {
    match req.mode.as_str() {
        "global" => Ok(run_global(core, req)),
        "by_query" => Ok(run_by_query(core, req)),
        "causal" => Ok(run_causal(core, req)),
        "hela" => Ok(run_hela(core, req)),
        "iterative" => Ok(run_iterative(core, req)),
        "adaptive" => Ok(run_adaptive(core, req)),
        "beam" => Ok(run_beam(core, req)),
        "confident" => Ok(run_confident(core, req)),
        "decay" => Ok(run_decay(core, req)),
        "diverse" => Ok(run_diverse(core, req)),
        "evidence" => Ok(run_evidence(core, req)),
        "four_network" => Ok(run_four_network(core, req)),
        "generative" => Ok(run_generative(core, req)),
        "goal_directed" => Ok(run_goal_directed(core, req)),
        "state_grounded" => Ok(run_state_grounded(core, req)),
        "memory_v2" => Ok(run_memory_v2(core, req)),
        other => Err(format!("unknown recall mode: {other}")),
    }
}

fn long_query(core: &MemoryCore, q: &str) -> bool {
    let min_units = core.config.map.get("iterative_long_min").and_then(|v| v.as_i64());
    match min_units {
        None | Some(0) => q.split_whitespace().count() >= 8,
        Some(mn) => {
            let mut words = 0usize;
            let mut cjk_units = 0usize;
            let chars: Vec<char> = q.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                if chars[i].is_ascii_alphabetic() {
                    words += 1;
                    while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '-') { i += 1; }
                    continue;
                }
                if ('\u{4e00}'..='\u{9fff}').contains(&chars[i]) {
                    let mut j = i;
                    while j < chars.len() && ('\u{4e00}'..='\u{9fff}').contains(&chars[j]) { j += 1; }
                    cjk_units += (j - i - 1).max(1);
                    i = j;
                    continue;
                }
                i += 1;
            }
            (words + cjk_units) as i64 >= mn
        }
    }
}

impl MemoryCore {
    pub fn recall(&self, q: &str, k: usize, mode: Option<&str>, opts: &QueryOpts) -> Value {
        let timings_on = self.slot_bool("perf_timings_enabled", false);
        let t0 = std::time::Instant::now();
        let q_trim = q.trim();
        let mut req = RecallRequest::default();
        req.q = q.to_string();
        req.k = k;
        req.safe = true;
        req.filters = opts.filters.clone();
        req.levels = opts.levels.clone();
        if !opts.unit.is_empty() { req.unit = opts.unit.clone(); }
        req.track = opts.track.unwrap_or(false);
        req.scope = opts.scope.clone();
        req.as_of = opts.as_of;
        if opts.event_id.is_some() { req.extras.insert("event_id".into(), json!(opts.event_id.clone().unwrap())); }

        let canonical: String = match mode {
            Some(m) => match canonical_mode(m) {
                Ok(c) => c,
                Err(e) => {
                    let _ = e;
                    // fail-open: unknown mode -> query fallback with degraded meta
                    let hits = self.query(q, k, opts).unwrap_or_default();
                    return json!({"hits": hits, "meta": {"mode": m, "degraded": true, "actual_source": "query_fallback", "degraded_reason": "unknown_mode"}, "text": null});
                }
            },
            None => {
                if q_trim.is_empty() { "global".into() }
                else if opts.filters.as_ref().and_then(|f| f.get("goal")).is_some() { "goal_directed".into() }
                else if long_query(self, q) { "iterative".into() }
                else { "by_query".into() }
            }
        };
        req.mode = canonical.clone();
        let now0 = crate::now_seconds();
        let qid = format!("Q-{}-{}", now0 as i64, &crate::sha256_hex(&format!("{}{}{}", q, now0, crate::rand_tag()))[..6].to_string());
        req.extras.insert("event_id".into(), json!(qid.clone()));

        let t_strat = std::time::Instant::now();
        let mut res = match run_strategy(self, &req) {
            Ok(r) => r,
            Err(e) => {
                let hits = self.query(q, k, opts).unwrap_or_default();
                let mut meta = Map::new();
                meta.insert("mode".into(), json!(canonical.clone()));
                meta.insert("degraded".into(), json!(true));
                meta.insert("error".into(), json!("RecallError"));
                meta.insert("detail".into(), json!(e.chars().take(120).collect::<String>()));
                meta.insert("actual_source".into(), json!("query_fallback"));
                meta.insert("degraded_reason".into(), json!("exception:RecallError"));
                meta.insert("activation".into(), json!({"exception": true}));
                RecallResult { hits, meta, text: None }
            }
        };
        let query_ms = crate::ms(t_strat.elapsed());
        res.meta.entry::<String>("mode".into()).or_insert_with(|| json!(canonical.clone()));
        if !res.meta.contains_key("degraded") { res.meta.insert("degraded".into(), json!(false)); }
        if res.meta.get("actual_source").map(|v| v.is_null()).unwrap_or(true) {
            res.meta.insert("actual_source".into(), json!(canonical.clone()));
            if !res.meta.contains_key("degraded_reason") {
                res.meta.insert("degraded_reason".into(), json!("meta_source_missing"));
            }
        }
        if res.meta.get("degraded").and_then(|v| v.as_bool()).unwrap_or(false)
            && !res.meta.contains_key("degraded_reason") {
            let dr = res.meta.get("reason").and_then(|v| v.as_str()).unwrap_or("identity_transform").to_string();
            res.meta.insert("degraded_reason".into(), json!(dr));
        }
        let now = crate::now_seconds();
        let ids: Vec<String> = res.hits.iter().map(|h| h.item.id.clone()).collect();
        let scores: Vec<f64> = res.hits.iter().map(|h| r6(h.score)).collect();
        let route_stats = json!({
            "degraded": res.meta.get("degraded").cloned().unwrap_or(json!(false)),
            "degraded_reason": res.meta.get("degraded_reason").cloned().unwrap_or_else(|| res.meta.get("reason").cloned().unwrap_or(json!(""))),
            "requested_mode": canonical.clone(),
            "actual_source": res.meta.get("actual_source").cloned().unwrap_or(json!(canonical.clone())),
            "activation": res.meta.get("activation").cloned().unwrap_or(json!({})),
            "candidates_n": res.meta.get("candidates").cloned().unwrap_or(json!(0)),
        });
        let _ = self.ledger_record(&crate::LedgerRecord {
            recall_id: qid.clone(), ts: now, query: q.to_string(),
            mode: format!("recall:{}", canonical), scope: req.scope.clone(),
            k: k as i64, selected_ids: ids, scores, used_ids: None,
            zero_result: res.hits.is_empty(), budget_used: None, dropped: 0,
            route_stats: Some(route_stats), parent_id: None,
            policy_id: Some(self.policy_snapshot(&format!("recall:{}", canonical))),
        });
        res.meta.insert("recall_id".into(), json!(qid));
        if timings_on {
            let total_ms = crate::ms(t0.elapsed());
            res.meta.insert("timings".into(), json!({
                "query_ms": query_ms,
                "assemble_ms": ((total_ms - query_ms).max(0.0) * 1000.0).round() / 1000.0,
                "total_ms": total_ms,
            }));
        }
        json!({
            "hits": res.hits.iter().map(|h| serde_json::to_value(h).unwrap_or(json!({}))).collect::<Vec<_>>(),
            "meta": Value::Object(res.meta),
            "text": res.text.map(|t| json!(t)).unwrap_or(Value::Null),
        })
    }
}
