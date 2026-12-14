//! Schema-unit helpers (Python schema_units.py).

use super::contracts::{MemoryCandidate, Proposition, SchemaUnitView};
use serde_json::{json, Map, Value};

pub fn norm_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn bounded_text(v: &Value, limit: usize) -> Option<String> {
    let s = v.as_str()?;
    let t = norm_ws(s);
    if t.is_empty() || t.chars().count() > limit { None } else { Some(t) }
}

fn bounded_list(vals: &[Value], limit: usize, text_limit: usize) -> Option<Vec<String>> {
    let mut out = Vec::new();
    for v in vals {
        match bounded_text(v, text_limit) {
            Some(t) => out.push(t),
            None => return None,
        }
    }
    out.truncate(limit);
    Some(out)
}

pub fn validate_proposition(raw_text: &str, cand: &MemoryCandidate, spec: &Value) -> Option<String> {
    let prop = cand.proposition.as_ref()?;
    let get_i = |k: &str, d: i64| spec.get(k).and_then(|v| v.as_i64()).unwrap_or(d);
    if norm_ws(&prop.content) != norm_ws(&cand.content) {
        return Some("schema-content-mismatch".into());
    }
    let evidence = norm_ws(&cand.evidence);
    let raw = norm_ws(raw_text);
    if evidence.is_empty() || !raw.contains(&evidence) {
        return Some("schema-evidence-missing".into());
    }
    let max_kw = get_i("schema_max_keywords", 12).max(0) as usize;
    let max_tags = get_i("schema_max_tags", 8).max(0) as usize;
    let text_limit = get_i("schema_text_limit", 64).max(1) as usize;
    if prop.keywords.len() > max_kw { return Some("schema-keywords-cap".into()); }
    if prop.tags.len() > max_tags { return Some("schema-tags-cap".into()); }
    for v in &prop.keywords {
        if bounded_text(&json!(v), text_limit).is_none() { return Some("schema-keyword-invalid".into()); }
    }
    for v in &prop.tags {
        if bounded_text(&json!(v), text_limit).is_none() { return Some("schema-tag-invalid".into()); }
    }
    if let Some(p) = &prop.predicate {
        if bounded_text(&json!(p), text_limit).is_none() { return Some("schema-predicate-invalid".into()); }
    }
    let max_args = get_i("schema_max_arguments", 8).max(0) as usize;
    if prop.arguments.len() > max_args { return Some("schema-arguments-cap".into()); }
    for v in &prop.arguments {
        if bounded_text(&json!(v), text_limit).is_none() { return Some("schema-arguments-invalid".into()); }
    }
    if let Some((a, b)) = prop.source_span {
        if a < 0 || b < a || (b as usize) > raw_text.chars().count() {
            return Some("schema-span-invalid".into());
        }
    }
    None
}

pub fn schema_payload(cand: &MemoryCandidate) -> Map<String, Value> {
    let mut m = Map::new();
    let Some(prop) = cand.proposition.as_ref() else { return m };
    m.insert("content".into(), json!(norm_ws(&prop.content)));
    m.insert("keywords".into(), json!(prop.keywords.iter().map(|x| norm_ws(x)).collect::<Vec<_>>()));
    m.insert("tags".into(), json!(prop.tags.iter().map(|x| norm_ws(x)).collect::<Vec<_>>()));
    if let Some(p) = &prop.predicate { m.insert("predicate".into(), json!(norm_ws(p))); }
    if !prop.arguments.is_empty() { m.insert("arguments".into(), json!(prop.arguments.iter().map(|x| norm_ws(x)).collect::<Vec<_>>())); }
    if let Some((a, b)) = prop.source_span { m.insert("source_span".into(), json!([a, b])); }
    m
}

pub fn schema_key(cand: &MemoryCandidate) -> String {
    let Some(prop) = cand.proposition.as_ref() else { return String::new() };
    let material = format!("{}|{}|{}", norm_ws(&prop.content),
        norm_ws(prop.predicate.as_deref().unwrap_or("")),
        prop.arguments.iter().map(|x| norm_ws(x)).collect::<Vec<_>>().join("|"));
    format!("sha256:{}", &crate::sha256_hex(&material)[..16])
}

pub fn st_obj(item: &crate::Item) -> Map<String, Value> {
    match &item.structured {
        Some(Value::Object(m)) => m.clone(),
        Some(Value::String(s)) => serde_json::from_str::<Map<String, Value>>(s).unwrap_or_default(),
        _ => Map::new(),
    }
}

fn str_list(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str()).filter(|s| !s.trim().is_empty()).map(|s| s.to_string()).collect(),
        _ => Vec::new(),
    }
}

pub fn schema_unit_view(item: &crate::Item) -> Option<SchemaUnitView> {
    if item.schema_unit.unwrap_or(0) == 0 { return None; }
    let st = st_obj(item);
    let schema = st.get("schema").and_then(|v| v.as_object()).cloned().unwrap_or_default();
    let keywords = {
        let a = str_list(schema.get("keywords"));
        if a.is_empty() { str_list(st.get("keywords")) } else { a }
    };
    let tags = {
        let a = str_list(schema.get("tags"));
        if a.is_empty() { str_list(st.get("tags")) } else { a }
    };
    let arguments = str_list(schema.get("arguments"));
    let source_item_ids = {
        let a = str_list(schema.get("source_item_ids"));
        if a.is_empty() { str_list(st.get("source_item_ids")) } else { a }
    };
    let predicate = schema.get("predicate").and_then(|v| v.as_str()).map(|s| s.to_string());
    Some(SchemaUnitView {
        item_id: item.id.clone(),
        content: item.content.clone(),
        keywords, tags, predicate, arguments, source_item_ids,
        scope: item.scope.clone(),
        tainted: item.tainted != 0,
    })
}

pub fn _unused_bounded_list(vals: &[Value], limit: usize, tl: usize) -> Option<Vec<String>> {
    bounded_list(vals, limit, tl)
}
