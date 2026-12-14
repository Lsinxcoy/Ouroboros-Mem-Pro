//! Turn ingestion (Python intelligence/ingest.py): raw-first writes +
//! extractor candidate writes, idempotent turn hash.

use super::contracts::{IngestTurn, MemoryCandidate};
use super::entities::EntityGraph;
use super::extractor::validate_candidates;
use super::schema_units;
use crate::{MemoryCore, QueryOpts, Source, WriteOpts};
use rusqlite::{params, OptionalExtension};
use serde_json::{json, Map, Value};

pub fn turn_hash(user_text: &str, assistant_text: &str, extractor: &str, model_id: &str, prompt_version: &str, session: Option<&str>) -> String {
    let raw = format!("{}\u{1e}{}\u{1e}{}\u{1e}{}\u{1e}{}\u{1e}{}",
        user_text, assistant_text, extractor, model_id, prompt_version, session.unwrap_or(""));
    crate::sha256_hex(&raw)[..24].to_string()
}

fn record_run(core: &MemoryCore, payload: &Value, status: &str, candidates: i64, written: i64, merged: i64, rejected: &Value, th: &str) {
    let now = crate::now_seconds();
    let rid = format!("G-{}", &crate::sha256_hex(&format!("{}:{}:{}",
        th, payload.get("extractor").and_then(|v| v.as_str()).unwrap_or(""), now))[..12]);
    let _ = core.store.with_conn(|c| {
        c.execute(
            "INSERT OR IGNORE INTO ingest_runs(id,turn_hash,extractor,model_id,prompt_version,status,candidates,written,merged,rejected,detail,created_at) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)",
            params![rid, th,
                payload.get("extractor").and_then(|v| v.as_str()).unwrap_or(""),
                payload.get("model_id").and_then(|v| v.as_str()).unwrap_or(""),
                payload.get("prompt_version").and_then(|v| v.as_str()).unwrap_or(""),
                status, candidates, written, merged,
                rejected.as_array().map(|a| a.len() as i64).unwrap_or(0),
                serde_json::to_string(rejected).unwrap(), now],
        )?;
        Ok::<(), crate::OuroError>(())
    });
}

pub fn run_payload(core: &MemoryCore, payload: &Value) -> Value {
    let th = payload.get("turn_hash").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let has_extractor = core.intel.extractor.lock().map(|g| g.is_some()).unwrap_or(false);
    if !has_extractor {
        record_run(core, payload, "failed", 0, 0, 0, &json!([{"reason": "extractor-not-bound"}]), &th);
        return json!({"ingest_status": "failed", "written": [], "merged": []});
    }
    let mut source_map = payload.get("source").and_then(|v| v.as_object()).cloned().unwrap_or_default();
    let turn = IngestTurn {
        user_text: payload.get("user_text").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        assistant_text: payload.get("assistant_text").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        ts: payload.get("ts").and_then(|v| v.as_f64()).unwrap_or_else(crate::now_seconds),
        session: payload.get("session").and_then(|v| v.as_str()).map(|s| s.to_string()),
        source: source_map.clone(),
    };
    let cands: Vec<MemoryCandidate> = {
        let g = core.intel.extractor.lock().unwrap();
        g.as_ref().unwrap().extract(&turn)
    };
    let raw_text = format!("{}\n{}", turn.user_text, turn.assistant_text);
    let spec = json!({
        "min_confidence": core.slot_f64_pub("extraction_min_confidence", 0.5),
        "max_content_chars": core.slot_i64_pub("extraction_max_content_chars", 2000),
        "max_candidates_per_turn": core.slot_i64_pub("extraction_max_candidates", 12),
        "schema_units_enabled": core.slot_bool_pub("schema_units_enabled", false),
        "schema_max_keywords": core.slot_i64_pub("schema_max_keywords", 12),
        "schema_max_tags": core.slot_i64_pub("schema_max_tags", 8),
    });
    let (accepted, rejected) = validate_candidates(&raw_text, &cands, &spec);
    let rejected_v = Value::Array(rejected);
    let cap = core.slot_f64_pub("extraction_trust_cap", 0.5);
    let src_obj = payload.get("source").cloned().unwrap_or(json!({}));
    let raw_trust = src_obj.get("trust").and_then(|v| v.as_f64()).unwrap_or(0.9);
    let trust = raw_trust.min(cap);
    let tainted: i64 = if src_obj.get("tainted").and_then(|v| v.as_bool()).unwrap_or(false) { 1 } else { 0 };
    let parent_ids: Vec<String> = payload.get("raw_ids").and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
    let mut written: Vec<String> = Vec::new();
    let mut merged: Vec<String> = Vec::new();
    let mut schema_ids: Vec<String> = Vec::new();
    let schema_enabled = core.slot_bool_pub("schema_units_enabled", false);
    let eg = EntityGraph::new(core);
    for cand in &accepted {
        let mut st: Map<String, Value> = cand.structured.clone().unwrap_or_default();
        st.insert("evidence".into(), json!(cand.evidence));
        st.insert("extractor".into(), json!(payload.get("extractor").and_then(|v| v.as_str()).unwrap_or("")));
        st.insert("model_id".into(), json!(payload.get("model_id").and_then(|v| v.as_str()).unwrap_or("")));
        st.insert("prompt_version".into(), json!(payload.get("prompt_version").and_then(|v| v.as_str()).unwrap_or("")));
        let has_schema = schema_enabled && cand.proposition.is_some();
        if has_schema {
            st.insert("schema_unit".into(), json!(true));
            st.insert("schema".into(), Value::Object(schema_units::schema_payload(cand)));
            st.insert("schema_key".into(), json!(schema_units::schema_key(cand)));
            st.insert("source_item_ids".into(), json!(parent_ids));
            st.insert("source_turn_hash".into(), json!(th));
        }
        let mut src = Source::new("extraction", trust);
        src.session = turn.session.clone();
        src.parents = parent_ids.clone();
        src.tainted = Some(tainted != 0);
        src.tool = Some(payload.get("extractor").and_then(|v| v.as_str()).unwrap_or("extractor").to_string());
        let mut o = WriteOpts::default();
        o.structured = Some(st);
        o.importance = Some(0.5);
        o.schema_unit = Some(has_schema);
        let r = core.write(&cand.kind, &cand.content, &src, &o);
        let Ok(r) = r else { continue };
        let Some(iid) = r.id.clone() else { continue };
        if ["merged", "gated", "quarantined"].contains(&r.status.as_str()) {
            merged.push(iid.clone());
        } else {
            written.push(iid.clone());
        }
        if has_schema { schema_ids.push(iid.clone()); }
        for ent in &cand.entities {
            if let Ok(eid) = eg.upsert_entity(&ent.name, &ent.entity_type, &ent.aliases) {
                let _ = eg.add_mention(&eid, &iid, &ent.name, ent.span_start, ent.span_end, cand.confidence);
            }
        }
        for rel in &cand.relations {
            if let (Ok(f_ent), Ok(t_ent)) = (eg.upsert_entity(&rel.from_name, "unknown", &[]), eg.upsert_entity(&rel.to_name, "unknown", &[])) {
                let _ = eg.add_relation(&f_ent, &t_ent, &rel.relation, rel.valid_from, rel.valid_to,
                    rel.confidence, Some(&iid),
                    Some(&json!({"extractor": payload.get("extractor").cloned().unwrap_or(Value::Null)})));
            }
        }
    }
    let status = if rejected_v.as_array().map(|a| a.is_empty()).unwrap_or(true) {
        "ok"
    } else if !written.is_empty() || !merged.is_empty() { "partial" } else { "failed" };
    let mut link_status: Option<String> = None;
    let mut link_job_id: Value = Value::Null;
    if !schema_ids.is_empty() && core.slot_bool_pub("schema_links_enabled", false) {
        if !core.has_schema_linker() {
            link_status = Some("not-bound".into());
        } else if core.slot_bool_pub("schema_link_inline", false) {
            let payload2 = json!({"unit_ids": schema_ids, "turn_hash": th});
            let res = super::schema_links::run_schema_link_job(core, &payload2);
            link_status = res.get("status").and_then(|v| v.as_str()).map(|s| s.to_string());
        } else {
            let job = core.jobs_enqueue_surf("schema_link_turn",
                Some(&json!({"unit_ids": schema_ids, "turn_hash": th})));
            link_job_id = job.get("id").cloned().unwrap_or(Value::Null);
            link_status = job.get("status").and_then(|v| v.as_str()).map(|s| s.to_string());
        }
    }
    if !schema_ids.is_empty()
        && core.slot_bool_pub("schema_update_enabled", false)
        && core.has_schema_updater()
        && !core.slot_bool_pub("schema_link_inline", false) {
        let _ = core.jobs_enqueue_surf("schema_update_turn",
            Some(&json!({"unit_ids": schema_ids, "turn_hash": th})));
    }
    record_run(core, payload, status, cands.len() as i64, written.len() as i64, merged.len() as i64, &rejected_v, &th);
    json!({
        "ingest_status": status, "written": written, "merged": merged,
        "rejected": rejected_v, "candidates": cands.len(),
        "schema_ids": schema_ids.clone(), "schema_count": schema_ids.len(),
        "schema_link_status": link_status, "schema_link_job_id": link_job_id,
    })
}

pub fn run_extract_job(core: &MemoryCore, payload: &Value) -> Value {
    run_payload(core, payload)
}

pub fn ingest_turn(
    core: &MemoryCore, user_text: Option<&str>, assistant_text: Option<&str>,
    source: Option<&Value>, session_id: Option<&str>, inline: bool,
) -> Value {
    let mut src_val = source.cloned().unwrap_or_else(|| json!({"type": "interaction", "trust": 0.9}));
    if let Some(sess) = session_id {
        if let Some(m) = src_val.as_object_mut() {
            m.entry("session".to_string()).or_insert_with(|| json!(sess));
        }
    }
    let src_type = src_val.get("type").and_then(|v| v.as_str()).unwrap_or("interaction").to_string();
    let src_trust = src_val.get("trust").and_then(|v| v.as_f64()).unwrap_or(0.9);
    let pairs: Vec<(String, &str)> = vec![
        (user_text.unwrap_or("").trim().to_string(), "user"),
        (assistant_text.unwrap_or("").trim().to_string(), "assistant"),
    ];
    let mut written: Vec<String> = Vec::new();
    let mut merged: Vec<String> = Vec::new();
    let mut raw_ids: Vec<String> = Vec::new();
    for (text, role) in &pairs {
        if text.is_empty() { continue; }
        let mut s = Source::new(&src_type, src_trust);
        s.session = session_id.map(|x| x.to_string());
        s.ref_ = Some(format!("turn:{}:{}", session_id.unwrap_or("default"), role));
        if let Some(m) = src_val.as_object() {
            if let Some(t) = m.get("tool").and_then(|v| v.as_str()) { s.tool = Some(t.to_string()); }
            if let Some(sc) = m.get("scope").and_then(|v| v.as_str()) { s.scope = Some(sc.to_string()); }
        }
        let mut o = WriteOpts::default();
        o.memory_tier = Some("raw".into());
        if let Ok(r) = core.write("episodic", text, &s, &o) {
            if let Some(id) = &r.id {
                raw_ids.push(id.clone());
                if ["merged", "gated", "quarantined"].contains(&r.status.as_str()) {
                    merged.push(id.clone());
                } else {
                    written.push(id.clone());
                }
            }
        }
    }
    let mut result = json!({
        "written": written, "merged": merged,
        "count": (written.len() + merged.len()) as i64, "raw_ids": raw_ids,
    });
    let has_extractor = core.intel.extractor.lock().map(|g| g.is_some()).unwrap_or(false);
    if !has_extractor { return result; }
    let (extractor_id, model_id, pv) = {
        let g = core.intel.extractor.lock().unwrap();
        let e = g.as_ref().unwrap();
        (e.model_id().to_string(), e.model_id().to_string(), e.prompt_version().to_string())
    };
    let th = turn_hash(user_text.unwrap_or(""), assistant_text.unwrap_or(""),
        &extractor_id, &model_id, &pv, session_id);
    let existing = core.store.with_conn(|c| {
        let row = c.query_row("SELECT status FROM ingest_runs WHERE turn_hash=?1",
            params![th], |r| r.get::<_, String>(0)).optional().map_err(|e| crate::OuroError::Db(e))?;
        Ok(row)
    }).ok().flatten();
    if let Some(status) = existing {
        if let Some(m) = result.as_object_mut() {
            m.insert("turn_hash".into(), json!(th));
            m.insert("ingest_status".into(), json!(status));
            m.insert("deduplicated".into(), json!(true));
        }
        return result;
    }
    let payload = json!({
        "turn_hash": th,
        "user_text": user_text.unwrap_or(""),
        "assistant_text": assistant_text.unwrap_or(""),
        "ts": crate::now_seconds(),
        "session": session_id,
        "raw_ids": raw_ids,
        "source": src_val,
        "extractor": extractor_id,
        "model_id": model_id,
        "prompt_version": pv,
    });
    if !inline {
        let job = core.jobs_enqueue_surf("extract_turn", Some(&payload));
        if let Some(m) = result.as_object_mut() {
            m.insert("turn_hash".into(), json!(th));
            m.insert("job_id".into(), job.get("id").cloned().unwrap_or(Value::Null));
            m.insert("inline".into(), json!(false));
        }
        return result;
    }
    let ran = run_payload(core, &payload);
    if let Some(m) = result.as_object_mut() {
        if let Some(rm) = ran.as_object() {
            for (k, v) in rm { m.insert(k.clone(), v.clone()); }
        }
        m.insert("inline".into(), json!(true));
    }
    result
}
