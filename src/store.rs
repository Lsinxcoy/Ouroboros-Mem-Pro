//! Store helpers built on the core connection: chunks, traces, refs validity,
//! schema_links, versions/tombstones, graph/metrics (Python store.py parity).

use crate::Item;
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};

fn opt_i64(row: &rusqlite::Row<'_>, name: &str) -> Option<i64> {
    row.get::<_, Option<i64>>(name).ok().flatten()
}
fn opt_f64(row: &rusqlite::Row<'_>, name: &str) -> Option<f64> {
    row.get::<_, Option<f64>>(name).ok().flatten()
}
fn opt_str(row: &rusqlite::Row<'_>, name: &str) -> Option<String> {
    row.get::<_, Option<String>>(name).ok().flatten()
}

pub fn row_to_json(row: &rusqlite::Row<'_>) -> Value {
    // Generic fallback (P2-5, 2026-12-16): Python parity is dict(row) over
    // every column; typed mappers (items/traces) stay preferred where column
    // sets are known. Column names come from stmt metadata is unavailable on
    // Row, so callers pass tables whose column order is fixed below via the
    // explicit per-table projection in schema_links_surf/tombstones — this
    // catch-all reads the known schema_links/tombstone columns by name and
    // skips absent ones (get::<Option> errs -> skipped), matching dict(row).
    let mut m = serde_json::Map::new();
    for name in [
        "id", "item_id", "from_item_id", "to_item_id", "relation",
        "confidence", "reason", "evidence", "model_id", "prompt_version",
        "source_rank", "source_score", "scope", "provenance",
        "valid_from", "valid_to", "created_at",
        "content_hash", "ts", "detail",
    ] {
        if let Ok(v) = row.get::<_, Option<String>>(name) {
            m.insert(name.into(), v.map(Value::String).unwrap_or(Value::Null));
        } else if let Ok(v) = row.get::<_, Option<f64>>(name) {
            m.insert(name.into(), v.map(|x| json!(x)).unwrap_or(Value::Null));
        } else if let Ok(v) = row.get::<_, Option<i64>>(name) {
            m.insert(name.into(), v.map(|x| json!(x)).unwrap_or(Value::Null));
        }
    }
    Value::Object(m)
}

// ---- items extended queries ----

pub fn all_items_filtered(
    conn: &Connection,
    include_metric: bool,
    exclude_archived: bool,
    as_of: Option<f64>,
    include_invalid: bool,
    schema_unit: Option<bool>,
) -> Result<Vec<Item>, String> {
    let mut conds: Vec<String> = Vec::new();
    if !include_metric { conds.push("kind != 'metric'".into()); }
    if exclude_archived { conds.push("tier != 'archived'".into()); }
    if let Some(su) = schema_unit { conds.push(format!("schema_unit = {}", if su { 1 } else { 0 })); }
    if !include_invalid {
        match as_of {
            Some(_) => {
                conds.push("valid_from <= ?1".into());
                conds.push("(valid_to IS NULL OR valid_to > ?1)".into());
            }
            None => conds.push("valid_to IS NULL".into()),
        }
    }
    let mut sql = "SELECT * FROM items".to_string();
    if !conds.is_empty() { sql.push_str(" WHERE "); sql.push_str(&conds.join(" AND ")); }
    let mut stmt = conn.prepare_cached(&sql).map_err(|e| e.to_string())?;
    let mut rows = match as_of {
        Some(t) if !include_invalid => stmt.query(params![t]).map_err(|e| e.to_string())?,
        _ => stmt.query([]).map_err(|e| e.to_string())?,
    };
    let mut out = Vec::new();
    while let Some(r) = rows.next().map_err(|e| e.to_string())? {
        // tolerant manual map for light rows (structured may be skipped by caller filter)
        out.push(crate::row_to_item_pub(r).map_err(|e| e.to_string())?);
    }
    Ok(out)
}

pub fn insert_chunk(
    conn: &Connection,
    cid: &str, episode_id: &str, start_ts: f64, end_ts: f64, summary: &str,
    importance: f64, source_trust: f64, decay_rate: f64, tier: &str,
    parents: &[String], tainted: i64, authority: &str,
    provenance: Option<&Value>, raw: Option<&str>,
    valid_from: Option<f64>, valid_to: Option<f64>,
    scope: &str, support: i64,
) -> Result<(), String> {
    conn.execute(
        "INSERT OR IGNORE INTO chunks (id, episode_id, start_ts, end_ts, summary,
           importance, source_trust, decay_rate, last_access, access_count, tier,
           parents, tainted, authority, provenance, raw, valid_from, valid_to, scope, support, content_bg)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,0,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20)",
        params![cid, episode_id, start_ts, end_ts, summary, importance, source_trust,
            decay_rate, end_ts, tier,
            serde_json::to_string(&parents).unwrap(), tainted, authority,
            provenance.map(|p| serde_json::to_string(p).unwrap()),
            raw, valid_from.unwrap_or(end_ts), valid_to, scope, support,
            crate::encode_bigrams(summary)],
    ).map_err(|e| e.to_string())?;
    Ok(())
}

#[derive(Debug, Clone)]
pub struct Chunk {
    pub id: String,
    pub episode_id: String,
    pub start_ts: f64,
    pub end_ts: f64,
    pub summary: String,
    pub raw: String,
    pub parents: Vec<String>,
    pub tainted: i64,
    pub authority: String,
    pub provenance: Option<Value>,
    pub valid_from: Option<f64>,
    pub valid_to: Option<f64>,
    pub scope: String,
    pub support: i64,
    pub importance: f64,
    pub source_trust: f64,
    pub decay_rate: f64,
    pub last_access: Option<f64>,
    pub access_count: i64,
    pub tier: String,
    pub content_bg: Option<String>,
}

pub fn get_chunk(conn: &Connection, cid: &str) -> Option<Chunk> {
    let mut stmt = conn.prepare_cached("SELECT * FROM chunks WHERE id=?1").ok()?;
    let mut rows = stmt.query(params![cid]).ok()?;
    let r = rows.next().ok()??;
    let parents_raw: Option<String> = r.get("parents").ok().flatten();
    let parents: Vec<String> = parents_raw.as_deref()
        .and_then(|s| serde_json::from_str::<Vec<String>>(s).ok()).unwrap_or_default();
    let prov_raw: Option<String> = r.get("provenance").ok().flatten();
    let provenance = prov_raw.as_deref().and_then(|s| serde_json::from_str::<Value>(s).ok());
    Some(Chunk {
        id: r.get::<_, String>("id").unwrap_or_default(),
        episode_id: r.get::<_, String>("episode_id").unwrap_or_default(),
        start_ts: r.get::<_, f64>("start_ts").unwrap_or(0.0),
        end_ts: r.get::<_, f64>("end_ts").unwrap_or(0.0),
        summary: r.get::<_, Option<String>>("summary").ok().flatten().unwrap_or_default(),
        raw: r.get::<_, Option<String>>("raw").ok().flatten().unwrap_or_default(),
        parents,
        tainted: r.get::<_, i64>("tainted").unwrap_or(0),
        authority: r.get::<_, String>("authority").unwrap_or_else(|_| "unknown".into()),
        provenance,
        valid_from: opt_f64(r, "valid_from"),
        valid_to: opt_f64(r, "valid_to"),
        scope: r.get::<_, String>("scope").unwrap_or_else(|_| "default".into()),
        support: r.get::<_, i64>("support").unwrap_or(0),
        importance: r.get::<_, f64>("importance").unwrap_or(0.5),
        source_trust: r.get::<_, f64>("source_trust").unwrap_or(0.5),
        decay_rate: r.get::<_, f64>("decay_rate").unwrap_or(0.001),
        last_access: opt_f64(r, "last_access"),
        access_count: r.get::<_, i64>("access_count").unwrap_or(0),
        tier: r.get::<_, String>("tier").unwrap_or_else(|_| "long".into()),
        content_bg: r.get::<_, Option<String>>("content_bg").ok().flatten(),
    })
}

pub fn chunk_exists(conn: &Connection, episode_id: &str, start_ts: f64) -> bool {
    conn.query_row("SELECT 1 FROM chunks WHERE episode_id=?1 AND start_ts=?2",
        params![episode_id, start_ts], |r| r.get::<_, i64>(0))
        .optional().ok().flatten().is_some()
}

/// Map chunk to score_items-compatible Item shape.
pub fn chunk_as_item(ch: &Chunk) -> Item {
    Item {
        id: ch.id.clone(), kind: "chunk".into(),
        content: ch.summary.clone(),
        structured: None, source_type: "consolidation".into(), source_ref: None,
        source_trust: ch.source_trust, authority: ch.authority.clone(),
        provenance: ch.provenance.clone()
            .or_else(|| Some(json!({"parents": ch.parents, "kind": "chunk"}))),
        tainted: ch.tainted, tier: ch.tier.clone(),
        importance: ch.importance, importance_llm: None, confidence: 0.9,
        created_at: ch.start_ts,
        last_access: ch.last_access.unwrap_or(ch.end_ts),
        access_count: ch.access_count, decay_rate: ch.decay_rate,
        negative: false, hash: ch.id.clone(), compiled_at: None,
        split: "dev".into(), valid_from: ch.valid_from, valid_to: ch.valid_to,
        depth: None, slot: None, polarity: 0, scope: ch.scope.clone(),
        support: ch.support, version: 0, node_type: "concept".into(),
        memory_type: "normal".into(), network: "semantic".into(),
        memory_tier: "long_term".into(), skill_kind: None,
        content_bg: ch.content_bg.clone(), schema_unit: Some(0), protected: 0, archived_at: None, source_channel: None, gate_status: None, m_source: None,
    }
}

pub fn all_chunks(conn: &Connection, as_of: Option<f64>, include_invalid: bool, scope: Option<&str>) -> Vec<Item> {
    let mut conds: Vec<String> = Vec::new();
    let mut binds: Vec<f64> = Vec::new();
    if let Some(t) = as_of {
        if !include_invalid {
            conds.push("valid_from <= ?".into());
            conds.push("(valid_to IS NULL OR valid_to > ?)".into());
            binds.push(t); binds.push(t);
        }
    }
    let mut sql = "SELECT id, episode_id, start_ts, end_ts, summary, importance, source_trust, decay_rate, \
        last_access, access_count, tier, parents, tainted, authority, provenance, valid_from, valid_to, \
        scope, support, content_bg FROM chunks".to_string();
    if !conds.is_empty() { sql.push_str(" WHERE "); sql.push_str(&conds.join(" AND ")); }
    let mut stmt = match conn.prepare_cached(&sql) { Ok(s) => s, Err(_) => return Vec::new() };
    let mut rows = match stmt.query(rusqlite::params_from_iter(binds.iter())) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        let parents_raw: Option<String> = r.get("parents").ok().flatten();
        let parents: Vec<String> = parents_raw.as_deref()
            .and_then(|s| serde_json::from_str::<Vec<String>>(s).ok()).unwrap_or_default();
        let prov_raw: Option<String> = r.get("provenance").ok().flatten();
        let provenance = prov_raw.as_deref().and_then(|s| serde_json::from_str::<Value>(s).ok());
        let cid: String = r.get::<_, String>("id").unwrap_or_default();
        let summary_val: String = r.get::<_, Option<String>>("summary").ok().flatten().unwrap_or_default();
        let mut content_bg: Option<String> = r.get::<_, Option<String>>("content_bg").ok().flatten();
        if content_bg.is_none() {
            let b = crate::encode_bigrams(&summary_val);
            let _ = conn.execute("UPDATE chunks SET content_bg=?1 WHERE id=?2", params![b, cid]);
            content_bg = Some(b);
        }
        let ch = Chunk {
            id: cid,
            episode_id: r.get::<_, String>("episode_id").unwrap_or_default(),
            start_ts: r.get::<_, f64>("start_ts").unwrap_or(0.0),
            end_ts: r.get::<_, f64>("end_ts").unwrap_or(0.0),
            summary: summary_val,
            raw: String::new(),
            parents,
            tainted: r.get::<_, i64>("tainted").unwrap_or(0),
            authority: r.get::<_, String>("authority").unwrap_or_else(|_| "unknown".into()),
            provenance,
            valid_from: opt_f64(r, "valid_from"),
            valid_to: opt_f64(r, "valid_to"),
            scope: r.get::<_, String>("scope").unwrap_or_else(|_| "default".into()),
            support: r.get::<_, i64>("support").unwrap_or(0),
            importance: r.get::<_, f64>("importance").unwrap_or(0.5),
            source_trust: r.get::<_, f64>("source_trust").unwrap_or(0.5),
            decay_rate: r.get::<_, f64>("decay_rate").unwrap_or(0.001),
            last_access: opt_f64(r, "last_access"),
            access_count: r.get::<_, i64>("access_count").unwrap_or(0),
            tier: r.get::<_, String>("tier").unwrap_or_else(|_| "long".into()),
            content_bg,
        };
        let item = chunk_as_item(&ch);
        if scope.map(|s| item.scope == s).unwrap_or(true) { out.push(item); }
    }
    out
}

// ---- refs validity / schema links / versions / tombstones / traces ----

pub fn link_validity_edge(conn: &Connection, from_id: &str, to_id: &str, relation: &str, at: f64) {
    let _ = conn.execute(
        "INSERT OR IGNORE INTO refs (from_id, to_id, relation, valid_from) VALUES (?1,?2,?3,?4)",
        params![from_id, to_id, relation, at],
    );
}

pub fn expire_ref(conn: &Connection, from_id: &str, to_id: &str, relation: &str, at: f64) {
    let _ = conn.execute(
        "UPDATE refs SET valid_to=?1 WHERE from_id=?2 AND to_id=?3 AND relation=?4 AND (valid_to IS NULL OR valid_to > ?1)",
        params![at, from_id, to_id, relation],
    );
}

pub fn all_refs(conn: &Connection, as_of: Option<f64>) -> Vec<Value> {
    let sql = match as_of {
        Some(_) => "SELECT from_id, to_id, relation, weight, valid_from, valid_to FROM refs
                    WHERE (valid_from IS NULL OR valid_from <= ?1) AND (valid_to IS NULL OR valid_to > ?1)",
        None => "SELECT from_id, to_id, relation, weight, valid_from, valid_to FROM refs",
    };
    let mut stmt = match conn.prepare(sql) { Ok(s) => s, Err(_) => return Vec::new() };
    let rows = match as_of { Some(t) => stmt.query(params![t]), None => stmt.query([]) };
    let mut rows = match rows { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        let w: Option<f64> = r.get(3).ok().flatten();
        out.push(json!({
            "from": r.get::<_, String>(0).unwrap_or_default(),
            "to": r.get::<_, String>(1).unwrap_or_default(),
            "relation": r.get::<_, String>(2).unwrap_or_default(),
            "weight": w.unwrap_or(crate::HEBBIAN_ETA),
            "valid_from": r.get::<_, Option<f64>>(4).unwrap_or(None),
            "valid_to": r.get::<_, Option<f64>>(5).unwrap_or(None),
        }));
    }
    out
}

pub fn contradicts_between(conn: &Connection, ids: &[String], now: Option<f64>) -> Vec<(String, String)> {
    if ids.is_empty() { return Vec::new(); }
    let marks = vec!["?"; ids.len()].join(",");
    let mut sql = format!(
        "SELECT from_id, to_id FROM refs WHERE relation='contradicts' AND from_id IN ({marks}) AND to_id IN ({marks})"
    );
    if now.is_some() {
        sql.push_str(" AND (valid_from IS NULL OR valid_from <= ?) AND (valid_to IS NULL OR valid_to > ?)");
    }
    let mut stmt = match conn.prepare(&sql) { Ok(s) => s, Err(_) => return Vec::new() };
    let mut binds: Vec<rusqlite::types::Value> = ids.iter().map(|s| rusqlite::types::Value::Text(s.clone())).collect();
    binds.extend(ids.iter().map(|s| rusqlite::types::Value::Text(s.clone())));
    if let Some(t) = now {
        binds.push(rusqlite::types::Value::Real(t));
        binds.push(rusqlite::types::Value::Real(t));
    }
    let mut rows = match stmt.query(rusqlite::params_from_iter(binds.iter())) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        out.push((r.get::<_, String>(0).unwrap_or_default(), r.get::<_, String>(1).unwrap_or_default()));
    }
    out
}

pub fn derived_children(conn: &Connection, item_id: &str) -> Vec<String> {
    let mut stmt = match conn.prepare(
        "SELECT from_id FROM refs WHERE to_id=?1 AND relation IN ('derived_from','derived','summarized_from','reflects_on','consolidates_to')",
    ) { Ok(s) => s, Err(_) => return Vec::new() };
    let mut rows = match stmt.query(params![item_id]) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() { out.push(r.get::<_, String>(0).unwrap_or_default()); }
    out
}

pub fn orphans(conn: &Connection) -> Vec<Value> {
    let mut stmt = match conn.prepare(
        "SELECT r.from_id AS child, r.to_id AS parent, r.relation FROM refs r
         JOIN items c ON c.id=r.from_id JOIN items p ON p.id=r.to_id
         WHERE r.relation IN ('derived_from','derived','summarized_from','reflects_on')
         AND p.valid_to IS NOT NULL AND c.valid_to IS NULL",
    ) { Ok(s) => s, Err(_) => return Vec::new() };
    let mut rows = match stmt.query([]) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        out.push(json!({
            "child": r.get::<_, String>(0).unwrap_or_default(),
            "parent": r.get::<_, String>(1).unwrap_or_default(),
            "relation": r.get::<_, String>(2).unwrap_or_default(),
        }));
    }
    out
}

pub fn add_schema_link(
    conn: &Connection,
    from_item_id: &str, to_item_id: &str, relation: &str, confidence: f64,
    reason: &str, evidence: &str, model_id: &str, prompt_version: &str,
    scope: &str, provenance: Option<&Value>,
    source_rank: Option<i64>, source_score: Option<f64>, valid_from: Option<f64>,
    now: f64,
) -> (bool, String) {
    let link_id = format!("L-{}", &crate::sha256_hex(&format!("{}|{}|{}", from_item_id, to_item_id, relation))[..12.min(crate::sha256_hex(&format!("{}|{}|{}", from_item_id, to_item_id, relation)).len())]);
    let t = valid_from.unwrap_or(now);
    let cur = conn.execute(
        "INSERT OR IGNORE INTO schema_links
           (id,from_item_id,to_item_id,relation,confidence,reason,evidence,
            model_id,prompt_version,source_rank,source_score,scope,provenance,
            valid_from,valid_to,created_at)
         VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,NULL,?15)",
        params![link_id, from_item_id, to_item_id, relation, confidence, reason, evidence,
            model_id, prompt_version, source_rank, source_score, scope,
            provenance.map(|p| serde_json::to_string(p).unwrap()), t, t],
    );
    (cur.map(|n| n > 0).unwrap_or(false), link_id)
}

pub fn schema_links_of(
    conn: &Connection, item_id: &str, now: Option<f64>,
    direction: &str, include_invalid: bool,
) -> Vec<Value> {
    let mut conds: Vec<String> = Vec::new();
    let mut binds: Vec<rusqlite::types::Value> = Vec::new();
    match direction {
        "out" => { conds.push("from_item_id = ?".into()); binds.push(rusqlite::types::Value::Text(item_id.into())); }
        "in" => { conds.push("to_item_id = ?".into()); binds.push(rusqlite::types::Value::Text(item_id.into())); }
        _ => {
            conds.push("(from_item_id = ? OR to_item_id = ?)".into());
            binds.push(rusqlite::types::Value::Text(item_id.into()));
            binds.push(rusqlite::types::Value::Text(item_id.into()));
        }
    }
    if let Some(t) = now {
        conds.push("(valid_from IS NULL OR valid_from <= ?)".into());
        conds.push("(valid_to IS NULL OR valid_to > ?)".into());
        binds.push(rusqlite::types::Value::Real(t));
        binds.push(rusqlite::types::Value::Real(t));
    } else if !include_invalid {
        conds.push("valid_to IS NULL".into());
    }
    let mut sql = format!("SELECT id, from_item_id, to_item_id, relation, confidence, reason, evidence, model_id, prompt_version, source_rank, source_score, scope, provenance, valid_from, valid_to, created_at FROM schema_links WHERE {} ORDER BY confidence DESC, created_at ASC, id ASC", conds.join(" AND "));
    let mut stmt = match conn.prepare(&sql) { Ok(s) => s, Err(_) => return Vec::new() };
    let mut rows = match stmt.query(rusqlite::params_from_iter(binds.iter())) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        let prov_raw: Option<String> = r.get(12).ok().flatten();
        let prov = prov_raw.as_deref().and_then(|s| serde_json::from_str::<Value>(s).ok());
        out.push(json!({
            "id": r.get::<_, String>(0).unwrap_or_default(),
            "from_item_id": r.get::<_, String>(1).unwrap_or_default(),
            "to_item_id": r.get::<_, String>(2).unwrap_or_default(),
            "relation": r.get::<_, String>(3).unwrap_or_default(),
            "confidence": r.get::<_, f64>(4).unwrap_or(0.0),
            "reason": r.get::<_, String>(5).unwrap_or_default(),
            "evidence": r.get::<_, String>(6).unwrap_or_default(),
            "model_id": r.get::<_, String>(7).unwrap_or_default(),
            "prompt_version": r.get::<_, String>(8).unwrap_or_default(),
            "source_rank": r.get::<_, Option<i64>>(9).unwrap_or(None),
            "source_score": r.get::<_, Option<f64>>(10).unwrap_or(None),
            "scope": r.get::<_, String>(11).unwrap_or_else(|_| "default".into()),
            "provenance": prov,
            "valid_from": r.get::<_, Option<f64>>(13).unwrap_or(None),
            "valid_to": r.get::<_, Option<f64>>(14).unwrap_or(None),
            "created_at": r.get::<_, f64>(15).unwrap_or(0.0),
        }));
    }
    let _ = &mut sql;
    out
}

pub fn expire_schema_link(conn: &Connection, link_id: &str, at: f64) -> bool {
    conn.execute(
        "UPDATE schema_links SET valid_to=?1 WHERE id=?2 AND (valid_to IS NULL OR valid_to > ?1)",
        params![at, link_id],
    ).map(|n| n > 0).unwrap_or(false)
}

pub fn schema_unit_items(
    conn: &Connection, scope: Option<&str>, as_of: Option<f64>, include_invalid: bool, safe: bool,
) -> Vec<Item> {
    let mut conds = vec!["schema_unit = 1".to_string()];
    let mut binds: Vec<rusqlite::types::Value> = Vec::new();
    if let Some(s) = scope { conds.push("scope = ?".into()); binds.push(rusqlite::types::Value::Text(s.into())); }
    if !include_invalid {
        match as_of {
            None => conds.push("valid_to IS NULL".into()),
            Some(t) => {
                conds.push("valid_from <= ?".into());
                conds.push("(valid_to IS NULL OR valid_to > ?)".into());
                binds.push(rusqlite::types::Value::Real(t));
                binds.push(rusqlite::types::Value::Real(t));
            }
        }
    }
    if safe { conds.push("tainted = 0".into()); conds.push("negative = 0".into()); }
    let sql = format!("SELECT * FROM items WHERE {} ORDER BY created_at ASC, id ASC", conds.join(" AND "));
    let mut stmt = match conn.prepare(&sql) { Ok(s) => s, Err(_) => return Vec::new() };
    let mut rows = match stmt.query(rusqlite::params_from_iter(binds.iter())) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        if let Ok(it) = crate::row_to_item_pub(r) { out.push(it); }
    }
    out
}

pub fn add_version(conn: &Connection, item_id: &str, version: i64, content: Option<&str>, ts: f64, op: &str, parents: &[String]) {
    let ch = content.map(|c| crate::content_hash(c));
    let _ = conn.execute(
        "INSERT INTO item_versions (item_id, version, content, content_hash, ts, op, parents) VALUES (?1,?2,?3,?4,?5,?6,?7)",
        params![item_id, version, content, ch, ts, op, serde_json::to_string(&parents).unwrap()],
    );
}

pub fn versions(conn: &Connection, item_id: &str) -> Vec<Value> {
    let mut stmt = match conn.prepare(
        "SELECT id, item_id, version, content, content_hash, ts, op, parents FROM item_versions WHERE item_id=?1 ORDER BY version ASC, id ASC",
    ) { Ok(s) => s, Err(_) => return Vec::new() };
    let mut rows = match stmt.query(params![item_id]) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        let parents_raw: Option<String> = r.get(7).ok().flatten();
        let parents = parents_raw.as_deref().and_then(|s| serde_json::from_str::<Value>(s).ok());
        out.push(json!({
            "id": r.get::<_, i64>(0).unwrap_or(0),
            "item_id": r.get::<_, String>(1).unwrap_or_default(),
            "version": r.get::<_, i64>(2).unwrap_or(0),
            "content": r.get::<_, Option<String>>(3).unwrap_or(None),
            "content_hash": r.get::<_, Option<String>>(4).unwrap_or(None),
            "ts": r.get::<_, f64>(5).unwrap_or(0.0),
            "op": r.get::<_, Option<String>>(6).unwrap_or(None),
            "parents": parents,
        }));
    }
    out
}

pub fn tombstone(conn: &Connection, item_id: &str, hash: Option<&str>, ts: f64, reason: &str, detail: Option<&Value>) {
    let _ = conn.execute(
        "INSERT OR REPLACE INTO tombstones (id, item_id, content_hash, ts, reason, detail) VALUES (?1,?2,?3,?4,?5,?6)",
        params![format!("T-{}", item_id), item_id, hash, ts, reason,
            detail.map(|d| serde_json::to_string(d).unwrap())],
    );
}

pub fn tombstones(conn: &Connection) -> Vec<Value> {
    let mut stmt = match conn.prepare("SELECT id, item_id, content_hash, ts, reason, detail FROM tombstones ORDER BY ts DESC") {
        Ok(s) => s, Err(_) => return Vec::new(),
    };
    let mut rows = match stmt.query([]) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        let d_raw: Option<String> = r.get(5).ok().flatten();
        let detail = d_raw.as_deref().and_then(|s| serde_json::from_str::<Value>(s).ok());
        out.push(json!({
            "id": r.get::<_, String>(0).unwrap_or_default(),
            "item_id": r.get::<_, String>(1).unwrap_or_default(),
            "content_hash": r.get::<_, Option<String>>(2).unwrap_or(None),
            "ts": r.get::<_, f64>(3).unwrap_or(0.0),
            "reason": r.get::<_, Option<String>>(4).unwrap_or(None),
            "detail": detail,
        }));
    }
    out
}

pub fn record_trace(conn: &Connection, trace: &Value) {
    let get_s = |k: &str| trace.get(k).and_then(|v| v.as_str()).map(|s| s.to_string());
    let get_f = |k: &str| trace.get(k).and_then(|v| v.as_f64());
    let get_i = |k: &str| trace.get(k).and_then(|v| v.as_i64());
    let detail = trace.get("detail").map(|d| {
        if let Some(s) = d.as_str() { s.to_string() } else { serde_json::to_string(d).unwrap() }
    });
    let steps = trace.get("steps").map(|d| {
        if let Some(s) = d.as_str() { s.to_string() } else { serde_json::to_string(d).unwrap() }
    });
    let retrieved = trace.get("retrieved_ids").map(|v| serde_json::to_string(v).unwrap())
        .unwrap_or_else(|| "[]".to_string());
    let _ = conn.execute(
        "INSERT OR REPLACE INTO task_traces
           (trace_id, ts, session, generation, harness_version, snapshot_id,
            query, retrieved_ids, answer, gold, outcome, tokens, split,
            relation_type, source, parent_trace, detail, steps, failure_component)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19)",
        params![
            get_s("trace_id").unwrap_or_default(), get_f("ts").unwrap_or(0.0),
            get_s("session"), get_i("generation").unwrap_or(0),
            get_s("harness_version"), get_s("snapshot_id"), get_s("query"),
            retrieved, get_s("answer"), get_s("gold"),
            get_i("outcome"), get_i("tokens"),
            get_s("split").unwrap_or_else(|| "dev".into()), get_s("relation_type"),
            get_s("source"), get_s("parent_trace"), detail, steps,
            get_s("failure_component"),
        ],
    );
}

pub fn list_traces(conn: &Connection, split: Option<&str>, generation: Option<i64>, session: Option<&str>, limit: Option<usize>) -> Vec<Value> {
    let mut conds: Vec<String> = Vec::new();
    let mut binds: Vec<rusqlite::types::Value> = Vec::new();
    if let Some(s) = split { conds.push("split=?".into()); binds.push(rusqlite::types::Value::Text(s.into())); }
    if let Some(g) = generation { conds.push("generation=?".into()); binds.push(rusqlite::types::Value::Integer(g)); }
    if let Some(s) = session { conds.push("session=?".into()); binds.push(rusqlite::types::Value::Text(s.into())); }
    let mut sql = "SELECT * FROM task_traces".to_string();
    if !conds.is_empty() { sql.push_str(" WHERE "); sql.push_str(&conds.join(" AND ")); }
    sql.push_str(" ORDER BY ts, trace_id");
    if let Some(l) = limit { sql.push_str(&format!(" LIMIT {l}")); }
    let mut stmt = match conn.prepare(&sql) { Ok(s) => s, Err(_) => return Vec::new() };
    let mut rows = match stmt.query(rusqlite::params_from_iter(binds.iter())) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        let parse = |raw: Option<String>| -> Value {
            raw.as_deref().and_then(|s| serde_json::from_str::<Value>(s).ok()).unwrap_or(Value::Null)
        };
        out.push(json!({
            "trace_id": opt_str(r, "trace_id"),
            "ts": opt_f64(r, "ts"),
            "session": opt_str(r, "session"),
            "generation": opt_i64(r, "generation").unwrap_or(0),
            "harness_version": opt_str(r, "harness_version"),
            "snapshot_id": opt_str(r, "snapshot_id"),
            "query": opt_str(r, "query"),
            "retrieved_ids": parse(opt_str(r, "retrieved_ids")),
            "answer": opt_str(r, "answer"),
            "gold": opt_str(r, "gold"),
            "outcome": opt_i64(r, "outcome"),
            "tokens": opt_i64(r, "tokens"),
            "split": opt_str(r, "split"),
            "relation_type": opt_str(r, "relation_type"),
            "source": opt_str(r, "source"),
            "parent_trace": opt_str(r, "parent_trace"),
            "detail": parse(opt_str(r, "detail")),
            "steps": parse(opt_str(r, "steps")),
            "failure_component": opt_str(r, "failure_component"),
        }));
    }
    out
}

pub fn ref_relation_counts(conn: &Connection) -> std::collections::BTreeMap<String, i64> {
    let mut stmt = match conn.prepare("SELECT relation, COUNT(*) FROM refs GROUP BY relation") {
        Ok(s) => s, Err(_) => return Default::default(),
    };
    let mut rows = match stmt.query([]) { Ok(r) => r, Err(_) => return Default::default() };
    let mut out: std::collections::BTreeMap<String, i64> = Default::default();
    while let Ok(Some(r)) = rows.next() {
        out.insert(r.get::<_, String>(0).unwrap_or_default(), r.get::<_, i64>(1).unwrap_or(0));
    }
    out
}

pub fn scopes(conn: &Connection) -> Vec<String> {
    let mut stmt = match conn.prepare("SELECT DISTINCT scope FROM items WHERE scope IS NOT NULL ORDER BY scope") {
        Ok(s) => s, Err(_) => return Vec::new(),
    };
    let mut rows = match stmt.query([]) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() { out.push(r.get::<_, String>(0).unwrap_or_default()); }
    out
}

pub fn consumed_ids(conn: &Connection, query_id: &str) -> std::collections::HashSet<String> {
    // Union over ALL consume rows for this query_id (2026-12-15): a query can
    // emit two consume rows (wide query() + narrow strategy); taking only the
    // latest (ORDER BY ts DESC LIMIT 1) lets the narrow row shadow the wide
    // one and the delivered set vanishes from the check.
    let mut out: std::collections::HashSet<String> = Default::default();
    let mut stmt = match conn.prepare(
        "SELECT detail FROM audit WHERE action='consume' AND json_extract(detail,'$.query_id')=?1 ORDER BY ts ASC",
    ) {
        Ok(s) => s,
        Err(_) => return out,
    };
    let rows = stmt.query(params![query_id]);
    let Ok(mut rows) = rows else { return out };
    while let Ok(Some(r)) = rows.next() {
        let Some(detail) = r.get::<_, Option<String>>(0).ok().flatten() else { continue };
        let v: Value = match serde_json::from_str(&detail) { Ok(v) => v, Err(_) => continue };
        if let Some(a) = v.get("ids").and_then(|x| x.as_array()) {
            for x in a {
                if let Some(s) = x.as_str() { out.insert(s.to_string()); }
            }
        }
    }
    out
}

pub fn audit_since(conn: &Connection, ts: f64) -> Vec<Value> {
    let mut stmt = match conn.prepare("SELECT ts, action, target, detail FROM audit WHERE ts >= ?1 ORDER BY id ASC") {
        Ok(s) => s, Err(_) => return Vec::new(),
    };
    let mut rows = match stmt.query(params![ts]) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        let d_raw: Option<String> = r.get(3).ok().flatten();
        let detail = d_raw.as_deref().and_then(|s| serde_json::from_str::<Value>(s).ok());
        out.push(json!({
            "ts": r.get::<_, f64>(0).unwrap_or(0.0),
            "action": r.get::<_, String>(1).unwrap_or_default(),
            "target": r.get::<_, Option<String>>(2).unwrap_or(None),
            "detail": detail,
        }));
    }
    out
}

pub fn reflect_count(conn: &Connection, episode: &str) -> i64 {
    conn.query_row(
        "SELECT COUNT(*) FROM items WHERE kind='reflective' AND json_extract(structured,'$.episode')=?1",
        params![episode], |r| r.get::<_, i64>(0),
    ).unwrap_or(0)
}

pub fn metrics(conn: &Connection, metric: &str) -> Vec<Item> {
    let mut stmt = match conn.prepare(
        "SELECT * FROM items WHERE kind='metric' AND json_extract(structured,'$.metric')=?1 ORDER BY created_at ASC",
    ) { Ok(s) => s, Err(_) => return Vec::new() };
    let mut rows = match stmt.query(params![metric]) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        if let Ok(it) = crate::row_to_item_pub(r) { out.push(it); }
    }
    out
}

pub fn metric_names(conn: &Connection, prefix: &str) -> Vec<String> {
    let mut stmt = match conn.prepare(
        "SELECT DISTINCT json_extract(structured,'$.metric') AS m FROM items WHERE kind='metric'",
    ) { Ok(s) => s, Err(_) => return Vec::new() };
    let mut rows = match stmt.query([]) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        let m: Option<String> = r.get(0).ok().flatten();
        if let Some(m) = m { if m.starts_with(prefix) { out.push(m); } }
    }
    out
}

pub fn by_split_items(conn: &Connection, split: &str) -> Vec<Item> {
    let mut stmt = match conn.prepare("SELECT * FROM items WHERE split=?1 AND archived_at IS NULL") {
        Ok(s) => s, Err(_) => return Vec::new(),
    };
    let mut rows = match stmt.query(params![split]) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        if let Ok(it) = crate::row_to_item_pub(r) { out.push(it); }
    }
    out
}

pub fn by_entity(conn: &Connection, entity: &str, window: Option<usize>) -> Vec<Item> {
    let sql = match window {
        Some(w) => format!("SELECT * FROM items WHERE json_extract(structured,'$.entity')=?1 ORDER BY created_at DESC LIMIT {w}"),
        None => "SELECT * FROM items WHERE json_extract(structured,'$.entity')=?1 ORDER BY created_at DESC".to_string(),
    };
    let mut stmt = match conn.prepare(&sql) { Ok(s) => s, Err(_) => return Vec::new() };
    let mut rows = match stmt.query(params![entity]) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        if let Ok(it) = crate::row_to_item_pub(r) { out.push(it); }
    }
    out
}

pub fn by_slot_items(conn: &Connection, slot: &str, include_invalid: bool, as_of: Option<f64>) -> Vec<Item> {
    let (sql, binds): (String, Vec<rusqlite::types::Value>) = if include_invalid {
        ("SELECT * FROM items WHERE slot=?1".into(), vec![rusqlite::types::Value::Text(slot.into())])
    } else if let Some(t) = as_of {
        ("SELECT * FROM items WHERE slot=?1 AND valid_from <= ?2 AND (valid_to IS NULL OR valid_to > ?2)".into(),
         vec![rusqlite::types::Value::Text(slot.into()), rusqlite::types::Value::Real(t)])
    } else {
        ("SELECT * FROM items WHERE slot=?1 AND valid_to IS NULL".into(), vec![rusqlite::types::Value::Text(slot.into())])
    };
    let mut stmt = match conn.prepare(&sql) { Ok(s) => s, Err(_) => return Vec::new() };
    let mut rows = match stmt.query(rusqlite::params_from_iter(binds.iter())) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut out = Vec::new();
    while let Ok(Some(r)) = rows.next() {
        if let Ok(it) = crate::row_to_item_pub(r) { out.push(it); }
    }
    out
}

pub fn update_content(
    conn: &Connection, item_id: &str, content: &str, digest: &str,
    importance: Option<f64>, tainted_max: Option<i64>, provenance: Option<&Value>,
) -> bool {
    let mut sets = vec!["content=?".to_string(), "hash=?".to_string(), "content_bg=?".to_string(), "version=version+1".to_string()];
    let mut binds: Vec<rusqlite::types::Value> = vec![
        rusqlite::types::Value::Text(content.into()),
        rusqlite::types::Value::Text(digest.into()),
        rusqlite::types::Value::Text(crate::encode_bigrams(content)),
    ];
    if let Some(imp) = importance {
        sets.push("importance=MAX(importance, ?)".into());
        binds.push(rusqlite::types::Value::Real(imp));
    }
    if let Some(t) = tainted_max {
        sets.push("tainted=MAX(tainted, ?)".into());
        binds.push(rusqlite::types::Value::Integer(t));
    }
    if let Some(p) = provenance {
        sets.push("provenance=?".into());
        binds.push(rusqlite::types::Value::Text(serde_json::to_string(p).unwrap()));
    }
    binds.push(rusqlite::types::Value::Text(item_id.into()));
    let sql = format!("UPDATE items SET {} WHERE id=?", sets.join(", "));
    conn.execute(&sql, rusqlite::params_from_iter(binds.iter())).map(|n| n > 0).unwrap_or(false)
}
