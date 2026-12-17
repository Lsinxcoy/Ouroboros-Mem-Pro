//! Utility evidence (Python api utility surface): <db>.utility.json sidecar.

use crate::retrieval::{UtilityMap, UtilityRec};
use crate::MemoryCore;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::PathBuf;

impl MemoryCore {
    pub fn utility_file(&self) -> PathBuf {
        let mut p = self.store.db_path.clone().into_os_string();
        p.push(".utility.json");
        PathBuf::from(p)
    }

    pub fn load_utility(&self) -> UtilityMap {
        let path = self.utility_file();
        let sig: Option<(u64, u128)> = std::fs::metadata(&path).ok().map(|m| {
            let mtime = m.modified().ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos()).unwrap_or(0);
            (m.len(), mtime)
        });
        let Some(sig) = sig else { return HashMap::new(); };
        if let Ok(g) = self.utility_cache.lock() {
            if let Some((k, m)) = g.as_ref() {
                if *k == sig { return m.clone(); }
            }
        }
        let txt = match std::fs::read_to_string(&path) { Ok(t) => t, Err(_) => return HashMap::new() };
        let v: Value = match serde_json::from_str(&txt) { Ok(v) => v, Err(_) => return HashMap::new() };
        let items = v.get("items").and_then(|x| x.as_object());
        let mut out = HashMap::new();
        if let Some(items) = items {
            for (k, rec) in items {
                out.insert(k.clone(), UtilityRec {
                    retrieved: rec.get("retrieved").and_then(|x| x.as_i64()).unwrap_or(0),
                    helpful: rec.get("helpful").and_then(|x| x.as_i64()).unwrap_or(0),
                });
            }
        }
        if let Ok(mut g) = self.utility_cache.lock() { *g = Some((sig, out.clone())); }
        out
    }

    pub fn save_utility(&self, data: &UtilityMap) {
        let mut items = Map::new();
        for (k, r) in data {
            items.insert(k.clone(), json!({"retrieved": r.retrieved, "helpful": r.helpful}));
        }
        let payload = json!({"items": items});
        let path = self.utility_file();
        let tmp = path.with_extension("json.tmp");
        let _ = std::fs::write(&tmp, serde_json::to_string(&payload).unwrap());
        let _ = std::fs::rename(&tmp, &path);
        *self.util_pending.lock().unwrap() = 0;
    }

    pub fn record_utility(
        &self, item_ids: &[String], helpful: bool,
        query_id: Option<&str>, effect: Option<f64>, status: Option<&str>,
    ) -> Result<Value, String> {
        if let Some(qid) = query_id {
            let consumed = self.store.with_conn(|c| Ok(crate::store::consumed_ids(c, qid)))
                .map_err(|e| e.to_string())?;
            let missing: Vec<String> = item_ids.iter().filter(|i| !consumed.contains(*i)).cloned().collect();
            if !missing.is_empty() {
                return Err(format!("utility ids not consumed by {qid}: {missing:?}"));
            }
        }
        let mut data = self.load_utility();
        for iid in item_ids {
            let rec = data.entry(iid.clone()).or_insert(UtilityRec { retrieved: 0, helpful: 0 });
            rec.retrieved += 1;
            if helpful { rec.helpful += 1; }
        }
        self.save_utility(&data);
        if let Some(qid) = query_id {
            let st = status.unwrap_or(if helpful { "helpful" } else { "unhelpful" });
            let _ = self.ledger_mark_effect(qid, effect, st);
        }
        Ok(json!({"updated": item_ids.len(), "helpful": helpful}))
    }

    pub fn utility_helpful_rate(&self, item_id: &str) -> f64 {
        let data = self.load_utility();
        match data.get(item_id) {
            Some(r) if r.retrieved > 0 => r.helpful as f64 / r.retrieved as f64,
            _ => 0.0,
        }
    }

    /// HM melt gate: any kind axis with samples and helpful rate 0 -> melted.
    pub fn utility_melted(&self) -> bool {
        let data = self.load_utility();
        if data.is_empty() { return false; }
        let mut by_kind: HashMap<String, Vec<f64>> = HashMap::new();
        let items = self.store.with_conn(|c| {
            crate::store::all_items_filtered(c, false, true, None, false, None).map_err(|e| crate::OuroError::InvalidPayload(e))
        }).unwrap_or_default();
        let kind_of: HashMap<String, String> = items.iter().map(|it| (it.id.clone(), it.kind.clone())).collect();
        for (iid, rec) in &data {
            if rec.retrieved <= 0 { continue; }
            let kind = kind_of.get(iid).cloned().unwrap_or_else(|| "semantic".into());
            by_kind.entry(kind).or_default().push(rec.helpful as f64 / rec.retrieved as f64);
        }
        by_kind.values().any(|rates| !rates.is_empty() && rates.iter().sum::<f64>() / rates.len() as f64 == 0.0)
    }

    pub fn utility_distribution(&self) -> Value {
        let data = self.load_utility();
        if data.is_empty() {
            return json!({"am": 0.0, "hm": 0.0, "n_items": 0, "buckets": [0, 0, 0, 0, 0]});
        }
        let items = self.store.with_conn(|c| {
            crate::store::all_items_filtered(c, false, true, None, false, None).map_err(|e| crate::OuroError::InvalidPayload(e))
        }).unwrap_or_default();
        let kind_of: HashMap<String, String> = items.iter().map(|it| (it.id.clone(), it.kind.clone())).collect();
        let mut by_kind: HashMap<String, Vec<f64>> = HashMap::new();
        let mut buckets = [0i64; 5];
        for (iid, rec) in &data {
            if rec.retrieved <= 0 { continue; }
            let rate = rec.helpful as f64 / rec.retrieved as f64;
            by_kind.entry(kind_of.get(iid).cloned().unwrap_or_else(|| "semantic".into())).or_default().push(rate);
            let b = ((rate * 5.0) as usize).min(4);
            buckets[b] += 1;
        }
        let axes: Vec<f64> = by_kind.values().filter(|v| !v.is_empty())
            .map(|v| v.iter().sum::<f64>() / v.len() as f64).collect();
        if axes.is_empty() {
            return json!({"am": 0.0, "hm": 0.0, "n_items": 0, "buckets": buckets});
        }
        let am = axes.iter().sum::<f64>() / axes.len() as f64;
        let prod: f64 = axes.iter().product();
        let hm = if prod > 0.0 { prod.powf(1.0 / axes.len() as f64) } else { 0.0 };
        json!({
            "am": (am * 1e6).round() / 1e6,
            "hm": (hm * 1e6).round() / 1e6,
            "n_items": by_kind.values().map(|v| v.len()).sum::<usize>(),
            "buckets": buckets,
        })
    }

    /// Margin-based review enqueue (Python _enqueue_rank_critical parity).
    pub fn enqueue_rank_critical(&self, hits: &[crate::Hit], budget: usize) -> Vec<String> {
        let mut cand: Vec<(f64, String)> = Vec::new();
        for (i, h) in hits.iter().enumerate() {
            if h.item.importance_llm.is_some() { continue; }
            let imp = h.item.importance;
            let head_room = 1.0 - imp;
            if head_room <= 1e-9 { continue; }
            let nb = if i > 0 { Some(&hits[i - 1]) } else if hits.len() > 1 { Some(&hits[1]) } else { None };
            let Some(nb) = nb else { continue };
            let gap = (nb.item.importance - imp).abs();
            if head_room > gap {
                cand.push((gap / head_room, h.item.id.clone()));
            }
        }
        cand.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
        let mut queued = Vec::new();
        self.store.with_conn(|c| {
            let clock = || crate::now_seconds();
            let q = crate::queue::ImportanceQueue::new(c, &clock);
            for (_, iid) in cand.iter().take(budget) {
                let it = hits.iter().find(|h| h.item.id == *iid);
                if let Some(it) = it {
                    if q.enqueue(iid, it.item.importance) { queued.push(iid.clone()); }
                }
            }
            Ok(())
        }).ok();
        queued
    }

    pub fn apply_label(&self, item_id: &str, score: Option<f64>) -> Result<Value, String> {
        if let Some(s) = score {
            if !(0.0..=1.0).contains(&s) {
                return Err(format!("importance_llm must be within [0,1], got {s}"));
            }
        }
        let exists = self.get_item(item_id).map_err(|e| e.to_string())?.is_some();
        if !exists {
            return Ok(json!({"updated": false, "reason": "not-found", "id": item_id}));
        }
        let now = crate::now_seconds();
        self.store.with_conn(|c| {
            c.execute("UPDATE items SET importance_llm=?1 WHERE id=?2", rusqlite::params![score, item_id])?;
            c.execute("UPDATE importance_queue SET labeled=1, labeled_at=?1 WHERE item_id=?2", rusqlite::params![now, item_id])?;
            Ok(())
        }).map_err(|e| e.to_string())?;
        Ok(json!({"updated": true, "id": item_id, "importance_llm": score, "labeled_at": now}))
    }

    pub fn set_importance_llm(&self, item_id: &str, score: Option<f64>) -> Result<Value, String> {
        if let Some(s) = score {
            if !(0.0..=1.0).contains(&s) {
                return Err(format!("importance_llm must be within [0,1], got {s}"));
            }
        }
        let exists = self.get_item(item_id).map_err(|e| e.to_string())?.is_some();
        if !exists {
            return Ok(json!({"updated": false, "reason": "not-found", "id": item_id}));
        }
        self.store.with_conn(|c| {
            c.execute("UPDATE items SET importance_llm=?1 WHERE id=?2", rusqlite::params![score, item_id])?;
            Ok(())
        }).map_err(|e| e.to_string())?;
        Ok(json!({"updated": true, "id": item_id, "importance_llm": score}))
    }

    pub fn record_routes(
        &self, channels: &[&str], rankings: &[Vec<String>], selected: &std::collections::HashSet<String>,
    ) -> Value {
        let mut meta = Map::new();
        let mut guard = self.route_stats.lock().unwrap();
        let mut root = guard.clone();
        let calls = root.get("calls").and_then(|v| v.as_i64()).unwrap_or(0) + 1;
        let mut ch_map = root.get("channels").and_then(|v| v.as_object()).cloned().unwrap_or_default();
        for (ci, name) in channels.iter().enumerate() {
            let ids = &rankings[ci];
            let set: std::collections::HashSet<&str> = ids.iter().map(|s| s.as_str()).collect();
            let mine: Vec<&String> = selected.iter().filter(|s| set.contains(s.as_str())).collect();
            let mut others: std::collections::HashSet<String> = Default::default();
            for (oi, _oname) in channels.iter().enumerate() {
                if oi != ci { for x in &rankings[oi] { others.insert(x.clone()); } }
            }
            let uniq = mine.iter().filter(|s| !others.contains(s.as_str())).count();
            let _ = oname_unused(name);
            meta.insert(name.to_string(), json!({
                "candidates": ids.len(), "selected": mine.len(), "unique": uniq,
                "top1_in_final": !ids.is_empty() && selected.contains(&ids[0]),
            }));
            let acc = ch_map.entry(name.to_string()).or_insert_with(|| json!({
                "calls": 0, "candidates": 0, "selected": 0, "unique": 0, "top1_in_final": 0,
            })).as_object_mut().unwrap();
            for k in ["calls"] { let v = acc.get(k).and_then(|x| x.as_i64()).unwrap_or(0); acc.insert(k.into(), json!(v + 1)); }
            let cand_v = acc.get("candidates").and_then(|x| x.as_i64()).unwrap_or(0);
            acc.insert("candidates".into(), json!(cand_v + ids.len() as i64));
            let sel_v = acc.get("selected").and_then(|x| x.as_i64()).unwrap_or(0);
            acc.insert("selected".into(), json!(sel_v + mine.len() as i64));
            let uniq_v = acc.get("unique").and_then(|x| x.as_i64()).unwrap_or(0);
            acc.insert("unique".into(), json!(uniq_v + uniq as i64));
            if !ids.is_empty() && selected.contains(&ids[0]) {
                let t = acc.get("top1_in_final").and_then(|x| x.as_i64()).unwrap_or(0);
                acc.insert("top1_in_final".into(), json!(t + 1));
            }
        }
        root.as_object_mut().unwrap().insert("calls".into(), json!(calls));
        root.as_object_mut().unwrap().insert("channels".into(), Value::Object(ch_map));
        root.as_object_mut().unwrap().insert("last".into(), Value::Object(meta.clone()));
        *guard = root;
        Value::Object(meta)
    }

    pub fn last_route_meta(&self) -> Option<Value> {
        self.route_stats.lock().unwrap().get("last").cloned().filter(|v| !v.is_null())
    }

    pub fn route_stats_value(&self) -> Value {
        let g = self.route_stats.lock().unwrap().clone();
        json!({
            "calls": g.get("calls").cloned().unwrap_or(json!(0)),
            "channels": g.get("channels").cloned().unwrap_or(json!({})),
            "last": g.get("last").cloned().unwrap_or(Value::Null),
        })
    }

    pub fn record_trace_value(&self, trace: &Value) -> Result<Value, String> {
        let now = trace.get("ts").and_then(|v| v.as_f64()).unwrap_or_else(crate::now_seconds);
        let mut rec = trace.as_object().cloned().unwrap_or_default();
        if rec.get("trace_id").map(|v| v.as_str().map(|s| s.is_empty()).unwrap_or(true)).unwrap_or(true) {
            rec.insert("trace_id".into(), json!(format!("TR-{}-{}", now as i64, &crate::sha256_hex(&format!("{}{}", now, crate::rand_tag()))[..8])));
        }
        rec.insert("ts".into(), json!(now));
        if !rec.contains_key("split") { rec.insert("split".into(), json!("dev")); }
        if !rec.contains_key("generation") { rec.insert("generation".into(), json!(0)); }
        if !rec.contains_key("source") { rec.insert("source".into(), json!("host")); }
        // failure_component validation (Python parity)
        if let Some(fc) = rec.get("failure_component").and_then(|v| v.as_str()) {
            if !matches!(fc, "E" | "W" | "RHO" | "C" | "ENV" | "UNKNOWN") {
                return Err(format!("unknown failure_component: {fc}"));
            }
        }
        if let Some(st) = rec.get("steps") {
            if !st.is_null() && !st.is_array() {
                return Err("steps must be a list of dicts".into());
            }
            if let Some(arr) = st.as_array() {
                if arr.iter().any(|s| !s.is_object()) {
                    return Err("each step must be a dict".into());
                }
            }
        }
        let v = Value::Object(rec);
        self.store.with_conn(|c| { crate::store::record_trace(c, &v); Ok(()) }).map_err(|e| e.to_string())?;
        let _ = self.store.log(now, "trace",
            v.get("trace_id").and_then(|x| x.as_str()),
            &json!({
                "query": v.get("query").and_then(|x| x.as_str()).unwrap_or("").chars().take(80).collect::<String>(),
                "split": v.get("split"), "generation": v.get("generation"), "outcome": v.get("outcome"),
            }));
        Ok(json!({"trace_id": v.get("trace_id"), "recorded": true, "ts": now}))
    }

    pub fn list_traces(
        &self, split: Option<&str>, generation: Option<i64>, session: Option<&str>, limit: Option<usize>,
    ) -> Vec<Value> {
        self.store.with_conn(|c| Ok(crate::store::list_traces(c, split, generation, session, limit))).unwrap_or_default()
    }
}

fn oname_unused(_s: &str) {}

impl UtilityRec {
    pub fn empty() -> Self { Self { retrieved: 0, helpful: 0 } }
}
