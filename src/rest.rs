//! Local-only REST surface (Python rest.py): framework-free handler dispatch
//! over MemoryCore. No HTTP server in the core crate; `handle_rest` maps
//! (method, path, query, body, auth) -> (status, content_type, body bytes).

use crate::{MemoryCore, QueryOpts, Source, WriteOpts};
use serde_json::{json, Map, Value};

pub const MAX_BODY: usize = 2 * 1024 * 1024;

pub struct RestResponse {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
}

fn send_json(status: u16, obj: &Value) -> RestResponse {
    RestResponse {
        status,
        content_type: "application/json".into(),
        body: serde_json::to_string(obj).unwrap_or_default().into_bytes(),
    }
}

fn authorized(token: Option<&str>, auth_header: Option<&str>) -> bool {
    match token {
        None => true,
        Some(t) if t.is_empty() => true,
        Some(t) => auth_header.map(|h| h == format!("Bearer {t}")).unwrap_or(false),
    }
}

fn parse_query(qs: &str) -> std::collections::HashMap<String, String> {
    let mut m = std::collections::HashMap::new();
    for pair in qs.split('&') {
        if pair.is_empty() { continue; }
        let mut it = pair.splitn(2, '=');
        let k = it.next().unwrap_or("").to_string();
        let v = it.next().unwrap_or("").to_string();
        m.entry(k).or_insert(v);
    }
    m
}

fn source_from(v: Option<&Value>) -> Source {
    match v {
        Some(val) => serde_json::from_value::<Source>(val.clone())
            .unwrap_or_else(|_| Source::new("api", 0.6)),
        None => Source::new("api", 0.6),
    }
}

pub fn handle_rest(
    core: &MemoryCore, method: &str, target: &str,
    body: &[u8], auth_header: Option<&str>, token: Option<&str>,
) -> RestResponse {
    if !authorized(token, auth_header) {
        return send_json(401, &json!({"error": "unauthorized"}));
    }
    let (path_raw, query_raw) = match target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (target, ""),
    };
    let path = path_raw.trim_end_matches('/');
    let path = if path.is_empty() { "/" } else { path };
    let qs = parse_query(query_raw);
    let get_q = |k: &str| qs.get(k).cloned();
    if body.len() > MAX_BODY {
        return send_json(400, &json!({"error": "ValueError: body too large"}));
    }
    let parse_body = || -> Result<Map<String, Value>, String> {
        if body.is_empty() { return Ok(Map::new()); }
        let v: Value = serde_json::from_slice(body).map_err(|_| "invalid JSON body".to_string())?;
        v.as_object().cloned().ok_or_else(|| "JSON body must be an object".to_string())
    };

    match method {
        "GET" => {
            if path == "/healthz" {
                let count = core.stats_surf().get("count").cloned().unwrap_or(json!(0));
                return send_json(200, &json!({"ok": true, "items": count}));
            }
            if path == "/v1/search" {
                let q = get_q("q").unwrap_or_default();
                let k: usize = get_q("k").and_then(|s| s.parse().ok()).unwrap_or(8);
                let safe = match get_q("safe").as_deref() {
                    Some("0") | Some("false") | Some("False") => false,
                    _ => true,
                };
                let scope = get_q("scope");
                let mut o = QueryOpts::default();
                o.safe = safe;
                o.scope = scope.clone();
                match core.query_full(&q, k, &o) {
                    Ok(Value::Array(a)) => {
                        return send_json(200, &json!({"hits": a, "count": a.len()}));
                    }
                    Ok(v) => return send_json(200, &json!({"hits": [], "count": 0, "raw": v})),
                    Err(e) => return send_json(400, &json!({"error": format!("InvalidPayload: {e}")})),
                }
            }
            if path == "/v1/schema" {
                return send_json(200, &core.schema_info_surf());
            }
            if path == "/v1/jobs" {
                let status = get_q("status");
                let limit: usize = get_q("limit").and_then(|s| s.parse().ok()).unwrap_or(100);
                return send_json(200, &json!({
                    "jobs": core.jobs_list_surf(status.as_deref(), limit),
                    "stats": core.jobs_stats_surf(),
                }));
            }
            if path == "/v1/export" {
                let fmt = get_q("format").unwrap_or_else(|| "jsonl".into());
                let redact_flag = matches!(get_q("redact").as_deref(), Some("1") | Some("true") | Some("True"));
                let scope = get_q("scope");
                if fmt == "markdown" {
                    let items = core.list_items_surf(scope.as_deref(), None, false).iter().filter_map(|v| serde_json::from_value::<crate::Item>(v.clone()).ok()).collect::<Vec<_>>();
                    let text = crate::export::export_markdown(&items, scope.as_deref(), None, redact_flag, "Ouroboros Mem");
                    return RestResponse { status: 200, content_type: "text/markdown".into(), body: text.into_bytes() };
                }
                let items = core.list_items_surf(scope.as_deref(), None, false).iter().filter_map(|v| serde_json::from_value::<crate::Item>(v.clone()).ok()).collect::<Vec<_>>();
                let text = crate::export::export_jsonl(&items, scope.as_deref(), None, redact_flag);
                return RestResponse { status: 200, content_type: "application/x-ndjson".into(), body: text.into_bytes() };
            }
            if let Some(id) = path.strip_prefix("/v1/items/") {
                match core.get_item(id) {
                    Ok(Some(it)) => return send_json(200, &serde_json::to_value(&it).unwrap_or(json!({}))),
                    Ok(None) => return send_json(404, &json!({"error": "not-found"})),
                    Err(e) => return send_json(400, &json!({"error": format!("OuroError: {e}")})),
                }
            }
            send_json(404, &json!({"error": "not-found"}))
        }
        "POST" => {
            let body_map = match parse_body() {
                Ok(m) => m,
                Err(e) => return send_json(400, &json!({"error": format!("ValueError: {e}")})),
            };
            if path == "/v1/ingest" {
                let mut user = body_map.get("user_text").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let mut assistant = body_map.get("assistant_text").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if body_map.get("redact").and_then(|v| v.as_bool()).unwrap_or(false) {
                    user = crate::redact::redact(&user);
                    assistant = crate::redact::redact(&assistant);
                }
                let session = body_map.get("session").and_then(|v| v.as_str());
                let res = core.ingest_turn(Some(&user), Some(&assistant), None, session, true);
                return send_json(200, &res);
            }
            if path == "/v1/write" {
                let mut content = body_map.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if body_map.get("redact").and_then(|v| v.as_bool()).unwrap_or(false) {
                    content = crate::redact::redact(&content);
                }
                let kind = body_map.get("kind").and_then(|v| v.as_str()).unwrap_or("semantic").to_string();
                let src = source_from(body_map.get("source"));
                let mut o = WriteOpts::default();
                o.importance = body_map.get("importance").and_then(|v| v.as_f64());
                o.structured = body_map.get("structured").and_then(|v| v.as_object()).cloned();
                o.scope = body_map.get("scope").and_then(|v| v.as_str()).map(|s| s.to_string());
                return match core.write(&kind, &content, &src, &o) {
                    Ok(r) => send_json(200, &serde_json::to_value(&r).unwrap_or(json!({}))),
                    Err(e) => send_json(400, &json!({"error": format!("OuroError: {e}")})),
                };
            }
            send_json(404, &json!({"error": "not-found"}))
        }
        "PATCH" => {
            let Some(id) = path.strip_prefix("/v1/items/") else {
                return send_json(404, &json!({"error": "not-found"}));
            };
            let body_map = match parse_body() {
                Ok(m) => m,
                Err(e) => return send_json(400, &json!({"error": format!("ValueError: {e}")})),
            };
            let mut content = body_map.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
            if body_map.get("redact").and_then(|v| v.as_bool()).unwrap_or(false) {
                content = crate::redact::redact(&content);
            }
            let src = source_from(body_map.get("source"));
            match core.update_item_surf(id, &content, &src, None) {
                Ok(r) => send_json(200, &r),
                Err(e) => send_json(400, &json!({"error": format!("OuroError: {e}")})),
            }
        }
        "DELETE" => {
            let Some(id) = path.strip_prefix("/v1/items/") else {
                return send_json(404, &json!({"error": "not-found"}));
            };
            match core.delete_item_surf(id, "delete") {
                Ok(r) => send_json(200, &r),
                Err(e) => send_json(400, &json!({"error": format!("OuroError: {e}")})),
            }
        }
        _ => send_json(404, &json!({"error": "not-found"})),
    }
}
