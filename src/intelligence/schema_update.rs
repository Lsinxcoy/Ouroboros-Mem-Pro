//! Schema update job (Python schema_update.py).

use crate::MemoryCore;
use serde_json::{json, Value};
use std::collections::HashSet;

pub fn run_schema_update_job(core: &MemoryCore, payload: &Value) -> Value {
    let unit_ids: Vec<String> = payload.get("unit_ids").and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).filter(|s| !s.is_empty()).collect())
        .unwrap_or_default();
    if unit_ids.is_empty() {
        return json!({"status": "skipped", "reason": "no-schema-units", "written": 0});
    }
    if !core.has_schema_updater() {
        return json!({"status": "failed", "reason": "schema-updater-not-bound"});
    }
    let units = core.schema_unit_views(Some(&unit_ids));
    if units.is_empty() {
        return json!({"status": "skipped", "reason": "no-active-schema-units", "written": 0});
    }
    let k = core.slot_i64_pub("schema_link_candidates", 5).max(1) as usize;
    let mut candidates = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for unit in &units {
        for cand in core.schema_candidates(&unit.item_id, k) {
            if !seen.contains(&cand.item_id) && !unit_ids.contains(&cand.item_id) {
                seen.insert(cand.item_id.clone());
                candidates.push(cand);
            }
        }
    }
    let patches = {
        let g = core.intel.schema_updater.lock().unwrap();
        g.as_ref().unwrap().update(&units, &candidates)
    };
    let (model_id, pv) = {
        let g = core.intel.schema_updater.lock().unwrap();
        (g.as_ref().unwrap().model_id().to_string(), g.as_ref().unwrap().prompt_version().to_string())
    };
    let th = payload.get("turn_hash").and_then(|v| v.as_str());
    let mut result = core.apply_schema_patches(&patches, &model_id, &pv, th);
    if let Some(m) = result.as_object_mut() {
        m.insert("status".into(), json!("ok"));
        m.insert("candidates".into(), json!(candidates.len()));
    }
    result
}
