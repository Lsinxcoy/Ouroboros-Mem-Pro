//! Append-only SHA-256 provenance chain (Python provenance.py).

use rusqlite::{params, Connection, OptionalExtension};
use serde_json::Value;

pub const GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";

fn chain_hash(prev: &str, memory_id: &str, op: &str, content_hash: Option<&str>, ts: f64) -> String {
    let payload = format!("{}|{}|{}|{}|{:.6}", prev, memory_id, op, content_hash.unwrap_or(""), ts);
    crate::sha256_hex(&payload)
}

pub struct ProvenanceLedger<'a> { pub conn: &'a Connection }

impl<'a> ProvenanceLedger<'a> {
    pub fn new(conn: &'a Connection) -> Self { Self { conn } }

    pub fn append(
        &self, memory_id: &str, op: &str, ts: f64,
        content_hash: Option<&str>, actor: Option<&str>, detail: Option<&Value>,
    ) -> Result<Value, String> {
        let prev: String = self.conn.query_row(
            "SELECT current_hash FROM provenance_chain ORDER BY seq DESC LIMIT 1",
            [], |r| r.get(0),
        ).optional().map_err(|e| e.to_string())?.unwrap_or_else(|| GENESIS.to_string());
        let current = chain_hash(&prev, memory_id, op, content_hash, ts);
        self.conn.execute(
            "INSERT INTO provenance_chain (ts, memory_id, op, actor, content_hash, prev_hash, current_hash, detail)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
            params![ts, memory_id, op, actor, content_hash, prev, current,
                detail.map(|d| serde_json::to_string(d).unwrap())],
        ).map_err(|e| e.to_string())?;
        Ok(serde_json::json!({
            "memory_id": memory_id, "op": op, "prev_hash": prev,
            "current_hash": current, "ts": ts,
        }))
    }

    pub fn entries(&self, memory_id: Option<&str>, limit: Option<usize>) -> Vec<Value> {
        let sql = match (memory_id, limit) {
            (Some(_), Some(l)) => format!("SELECT seq, ts, memory_id, op, actor, content_hash, prev_hash, current_hash, detail FROM provenance_chain WHERE memory_id=?1 ORDER BY seq ASC LIMIT {l}"),
            (Some(_), None) => "SELECT seq, ts, memory_id, op, actor, content_hash, prev_hash, current_hash, detail FROM provenance_chain WHERE memory_id=?1 ORDER BY seq ASC".to_string(),
            (None, Some(l)) => format!("SELECT seq, ts, memory_id, op, actor, content_hash, prev_hash, current_hash, detail FROM provenance_chain ORDER BY seq ASC LIMIT {l}"),
            (None, None) => "SELECT seq, ts, memory_id, op, actor, content_hash, prev_hash, current_hash, detail FROM provenance_chain ORDER BY seq ASC".to_string(),
        };
        let mut stmt = match self.conn.prepare(&sql) { Ok(s) => s, Err(_) => return Vec::new() };
        let rows = if memory_id.is_some() {
            stmt.query(params![memory_id.unwrap()])
        } else { stmt.query([]) };
        let mut rows = match rows { Ok(r) => r, Err(_) => return Vec::new() };
        let mut out = Vec::new();
        while let Ok(Some(r)) = rows.next() {
            let detail_raw: Option<String> = r.get(8).unwrap_or(None);
            let detail = detail_raw.as_deref().and_then(|s| serde_json::from_str::<Value>(s).ok());
            out.push(serde_json::json!({
                "seq": r.get::<_, i64>(0).unwrap_or(0),
                "ts": r.get::<_, f64>(1).unwrap_or(0.0),
                "memory_id": r.get::<_, String>(2).unwrap_or_default(),
                "op": r.get::<_, String>(3).unwrap_or_default(),
                "actor": r.get::<_, Option<String>>(4).unwrap_or(None),
                "content_hash": r.get::<_, Option<String>>(5).unwrap_or(None),
                "prev_hash": r.get::<_, String>(6).unwrap_or_default(),
                "current_hash": r.get::<_, String>(7).unwrap_or_default(),
                "detail": detail,
            }));
        }
        out
    }

    pub fn verify(&self, memory_id: Option<&str>) -> Value {
        let rows = self.entries(None, None);
        let total = rows.len();
        let mut prev = GENESIS.to_string();
        let mut last_seq: Option<i64> = None;
        for row in &rows {
            let seq = row.get("seq").and_then(|v| v.as_i64()).unwrap_or(0);
            if let Some(ls) = last_seq {
                if seq != ls + 1 {
                    return serde_json::json!({"valid": false, "checked": total, "broken_at": seq, "reason": "seq-gap"});
                }
            }
            let expected = chain_hash(
                &prev,
                row.get("memory_id").and_then(|v| v.as_str()).unwrap_or(""),
                row.get("op").and_then(|v| v.as_str()).unwrap_or(""),
                row.get("content_hash").and_then(|v| v.as_str()),
                row.get("ts").and_then(|v| v.as_f64()).unwrap_or(0.0),
            );
            if row.get("prev_hash").and_then(|v| v.as_str()).unwrap_or("") != prev {
                return serde_json::json!({"valid": false, "checked": total, "broken_at": seq, "reason": "prev-mismatch"});
            }
            if row.get("current_hash").and_then(|v| v.as_str()).unwrap_or("") != expected {
                return serde_json::json!({"valid": false, "checked": total, "broken_at": seq, "reason": "hash-mismatch"});
            }
            prev = row.get("current_hash").and_then(|v| v.as_str()).unwrap_or("").to_string();
            last_seq = Some(seq);
        }
        let checked = match memory_id {
            None => total,
            Some(mid) => rows.iter().filter(|r| r.get("memory_id").and_then(|v| v.as_str()) == Some(mid)).count(),
        };
        serde_json::json!({"valid": true, "checked": checked, "broken_at": Value::Null, "reason": Value::Null})
    }
}
