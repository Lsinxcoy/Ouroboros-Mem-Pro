//! Mental-model pages (Python intelligence/pages.py).

use crate::{MemoryCore, Source, WriteOpts};
use rusqlite::{params, OptionalExtension};
use serde_json::{json, Map, Value};

pub const PAGE_TYPES: &[&str] = &["mental_model", "profile", "topic_summary"];

pub fn evidence_hash(ids: &[String]) -> String {
    let mut sorted = ids.to_vec();
    sorted.sort();
    let joined = sorted.join("|");
    crate::sha256_hex(&joined)[..10].to_string()
}

pub fn rebuild_page(core: &MemoryCore, page_type: &str, topic: &str, evidence_ids: Option<&[String]>, content_override: Option<&str>) -> Value {
    if !PAGE_TYPES.contains(&page_type) {
        return json!({"error": format!("unknown page_type: {page_type}"), "id": Value::Null});
    }
    if topic.trim().is_empty() {
        return json!({"error": "page requires topic", "id": Value::Null});
    }
    let ids: Vec<String> = evidence_ids.map(|v| v.to_vec()).unwrap_or_default();
    if ids.is_empty() {
        return json!({"error": "page requires evidence_ids", "id": Value::Null});
    }
    let now = crate::now_seconds();
    let mut items: Vec<crate::Item> = Vec::new();
    for iid in &ids {
        let Some(it) = core.get_item(iid).ok().flatten() else {
            return json!({"error": format!("page evidence missing: {iid}"), "id": Value::Null});
        };
        if let Some(vt) = it.valid_to {
            if vt <= now {
                return json!({"error": format!("page evidence inactive: {iid}"), "id": Value::Null});
            }
        }
        items.push(it);
    }
    let trust = items.iter().map(|it| it.source_trust).fold(f64::INFINITY, f64::min);
    let tainted = if items.iter().any(|it| it.tainted != 0) { 1 } else { 0 };
    let ev_hash = evidence_hash(&ids);
    let body = match content_override {
        Some(c) => c.to_string(),
        None => {
            let pairs: Vec<(String, f64)> = items.iter().map(|it| (it.content.clone(), it.importance)).collect();
            crate::consolidate::summarize(&pairs, 600)
        }
    };
    let text = format!("[page:{}:{} #{}] {}", page_type, topic, ev_hash, body);
    let slot = format!("page:{}:{}", page_type, topic);
    let active: Vec<crate::Item> = core.store.with_conn(|c| {
        Ok(crate::store::by_slot_items(c, &slot, false, Some(now)))
    }).unwrap_or_default();
    for old in &active {
        let same_ev = old.structured.as_ref()
            .and_then(|v| v.get("evidence_ids")).and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect::<std::collections::HashSet<_>>())
            == Some(ids.iter().cloned().collect::<std::collections::HashSet<_>>());
        if old.node_type == "concept" && same_ev && old.content == text {
            return json!({"id": old.id, "unchanged": true, "evidence_ids": ids, "stale": false});
        }
    }
    let mut old_ids: Vec<String> = Vec::new();
    for old in &active {
        let _ = core.store.with_conn(|c| {
            c.execute("UPDATE items SET valid_to=?1 WHERE id=?2", params![now, old.id])?;
            Ok::<(), crate::OuroError>(())
        });
        old_ids.push(old.id.clone());
    }
    let mut src = Source::new("inference", trust);
    src.tainted = Some(tainted != 0);
    src.tool = Some("page_rebuild".into());
    let mut o = WriteOpts::default();
    o.structured = Some({
        let mut m = Map::new();
        m.insert("page_type".into(), json!(page_type));
        m.insert("topic".into(), json!(topic));
        m.insert("evidence_ids".into(), json!(ids));
        m.insert("evidence_hash".into(), json!(ev_hash));
        m
    });
    o.slot = Some(slot);
    o.importance = Some(0.5);
    o.node_type = Some("concept".into());
    o.memory_type = Some("core".into());
    o.network = Some("semantic".into());
    o.memory_tier = Some("semantic".into());
    match core.write("semantic", &text, &src, &o) {
        Ok(r) => json!({"id": r.id, "unchanged": false, "old_ids": old_ids, "evidence_ids": ids, "stale": false}),
        Err(e) => json!({"error": e.to_string(), "id": Value::Null}),
    }
}

pub fn page_is_stale(core: &MemoryCore, page_id: &str, as_of: Option<f64>) -> bool {
    let Some(item) = core.get_item(page_id).ok().flatten() else { return true };
    let now = as_of.unwrap_or_else(crate::now_seconds);
    let evs: Vec<String> = item.structured.as_ref()
        .and_then(|v| v.get("evidence_ids")).and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default();
    for iid in evs {
        let Some(ev) = core.get_item(&iid).ok().flatten() else { return true };
        if let Some(vt) = ev.valid_to { if vt <= now { return true; } }
    }
    false
}
