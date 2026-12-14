//! Schema link validation + job (Python schema_links.py).

use super::contracts::{SchemaLinkCandidate, SchemaUnitView};
use crate::MemoryCore;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};

pub const SCHEMA_RELATIONS: &[&str] = &["schema_link", "supports", "contradicts", "updates", "elaborates"];

fn text_ok(v: &str, limit: usize) -> bool {
    v.trim().chars().count() <= limit
}

pub fn validate_schema_links(
    links: &[SchemaLinkCandidate],
    units_by_id: &HashMap<String, SchemaUnitView>,
    active_ids: &HashSet<String>,
    scopes: &HashMap<String, String>,
    max_per_unit: i64,
    min_confidence: f64,
    existing_counts: Option<&HashMap<String, i64>>,
    safe: bool,
) -> (Vec<Map<String, Value>>, Vec<Value>) {
    let mut accepted: Vec<Map<String, Value>> = Vec::new();
    let mut rejected: Vec<Value> = Vec::new();
    let mut counts: HashMap<String, i64> = existing_counts.cloned().unwrap_or_default();
    for (idx, link) in links.iter().enumerate() {
        let from_id = link.from_id.clone();
        let to_id = link.to_id.clone();
        let relation = if link.relation.is_empty() { "schema_link".to_string() } else { link.relation.clone() };
        let mut reason: Option<String> = None;
        if from_id.is_empty() || to_id.is_empty() {
            reason = Some("missing-endpoint".into());
        } else if from_id == to_id {
            reason = Some("self-link".into());
        } else if !active_ids.contains(&from_id) || !active_ids.contains(&to_id) {
            reason = Some("endpoint-inactive".into());
        } else if !units_by_id.contains_key(&from_id) {
            reason = Some("source-not-schema-unit".into());
        } else if !units_by_id.contains_key(&to_id) {
            reason = Some("target-not-schema-unit".into());
        } else if scopes.get(&from_id).map(|s| s.as_str()).unwrap_or("default")
            != scopes.get(&to_id).map(|s| s.as_str()).unwrap_or("default") {
            reason = Some("cross-scope".into());
        } else if !SCHEMA_RELATIONS.contains(&relation.as_str()) {
            reason = Some("relation-not-allowed".into());
        } else {
            let conf = link.confidence;
            if !conf.is_finite() || conf < min_confidence || conf > 1.0 {
                reason = Some("low-confidence".into());
            } else if !text_ok(&link.reason, 200) {
                reason = Some("reason-too-long".into());
            } else if !text_ok(&link.evidence, 500) {
                reason = Some("evidence-too-long".into());
            } else if counts.get(&from_id).copied().unwrap_or(0) >= max_per_unit {
                reason = Some("over-cap".into());
            } else if safe && (units_by_id[&from_id].tainted || units_by_id[&to_id].tainted) {
                reason = Some("tainted-endpoint".into());
            }
        }
        if let Some(r) = reason {
            rejected.push(json!({"index": idx, "from_id": from_id, "to_id": to_id, "reason": r}));
            continue;
        }
        let mut m = Map::new();
        m.insert("from_id".into(), json!(from_id.clone()));
        m.insert("to_id".into(), json!(to_id));
        m.insert("relation".into(), json!(relation));
        m.insert("confidence".into(), json!(link.confidence));
        m.insert("reason".into(), json!(link.reason.trim()));
        m.insert("evidence".into(), json!(link.evidence.trim()));
        m.insert("source_rank".into(), link.source_rank.map(|v| json!(v)).unwrap_or(Value::Null));
        m.insert("source_score".into(), link.source_score.map(|v| json!(v)).unwrap_or(Value::Null));
        m.insert("scope".into(), json!(scopes.get(&from_id).cloned().unwrap_or_else(|| "default".into())));
        accepted.push(m);
        *counts.entry(from_id).or_insert(0) += 1;
    }
    (accepted, rejected)
}

pub fn run_schema_link_job(core: &MemoryCore, payload: &Value) -> Value {
    let unit_ids: Vec<String> = payload.get("unit_ids").and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).filter(|s| !s.is_empty()).collect())
        .unwrap_or_default();
    if unit_ids.is_empty() {
        return json!({"status": "skipped", "reason": "no-schema-units", "written": 0});
    }
    if !core.has_schema_linker() {
        return json!({"status": "failed", "reason": "schema-linker-not-bound"});
    }
    let units = core.schema_unit_views(Some(&unit_ids));
    if units.is_empty() {
        return json!({"status": "skipped", "reason": "no-active-schema-units", "written": 0});
    }
    let k = core.slot_i64_pub("schema_link_candidates", 5).max(1) as usize;
    let mut candidates: Vec<SchemaUnitView> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for unit in &units {
        for cand in core.schema_candidates(&unit.item_id, k) {
            if !seen.contains(&cand.item_id) && !unit_ids.contains(&cand.item_id) {
                seen.insert(cand.item_id.clone());
                candidates.push(cand);
            }
        }
    }
    let links = {
        let g = core.intel.schema_linker.lock().unwrap();
        g.as_ref().unwrap().link(&units, &candidates)
    };
    let (model_id, pv) = {
        let g = core.intel.schema_linker.lock().unwrap();
        (g.as_ref().unwrap().model_id().to_string(), g.as_ref().unwrap().prompt_version().to_string())
    };
    let th = payload.get("turn_hash").and_then(|v| v.as_str());
    let mut result = core.link_schema_units(&links, &model_id, &pv, th, false);
    if let Some(m) = result.as_object_mut() {
        m.insert("status".into(), json!("ok"));
        m.insert("candidates".into(), json!(candidates.len()));
    }
    result
}
