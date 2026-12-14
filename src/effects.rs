//! Mechanism effect ledger (Python effects.py).

use rusqlite::{params, Connection, OptionalExtension};
use serde_json::Value;

pub struct EffectLedger<'a> {
    pub conn: &'a Connection,
    pub clock: &'a dyn Fn() -> f64,
}

impl<'a> EffectLedger<'a> {
    pub fn new(conn: &'a Connection, clock: &'a dyn Fn() -> f64) -> Self { Self { conn, clock } }

    pub fn record(
        &self, name: &str, effect: Option<f64>,
        pair_id: Option<&str>, execution_mode: &str,
        effect_status: Option<&str>, outcome: Option<f64>,
        detail: Option<&Value>,
    ) -> Result<Value, String> {
        if name.trim().is_empty() { return Err("effect name is required".into()); }
        if let Some(s) = effect_status {
            if !matches!(s, "recorded" | "exception") {
                return Err("effect_status must be recorded/exception/None".into());
            }
        }
        let status = effect_status.map(|s| s.to_string())
            .or_else(|| effect.map(|_| "recorded".to_string()));
        let ts = (self.clock)();
        self.conn.execute(
            "INSERT INTO mechanism_effects (ts, name, effect, pair_id, execution_mode, effect_status, outcome, detail)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
            params![ts, name, effect, pair_id, execution_mode, status,
                outcome, detail.map(|d| serde_json::to_string(d).unwrap())],
        ).map_err(|e| e.to_string())?;
        let id: i64 = self.conn.last_insert_rowid();
        Ok(serde_json::json!({
            "id": id, "name": name, "effect": effect, "pair_id": pair_id,
            "execution_mode": execution_mode, "effect_status": status,
        }))
    }

    pub fn entries(&self, name: Option<&str>, pair_id: Option<&str>, limit: usize) -> Vec<Value> {
        let mut sql = "SELECT id, ts, name, effect, pair_id, execution_mode, effect_status, outcome, detail FROM mechanism_effects".to_string();
        let mut conds: Vec<String> = Vec::new();
        if name.is_some() { conds.push("name=?".into()); }
        if pair_id.is_some() { conds.push("pair_id=?".into()); }
        if !conds.is_empty() { sql.push_str(" WHERE "); sql.push_str(&conds.join(" AND ")); }
        sql.push_str(&format!(" ORDER BY id ASC LIMIT {limit}"));
        let mut stmt = match self.conn.prepare(&sql) { Ok(s) => s, Err(_) => return Vec::new() };
        let mut args: Vec<rusqlite::types::Value> = Vec::new();
        if let Some(n) = name { args.push(rusqlite::types::Value::Text(n.to_string())); }
        if let Some(p) = pair_id { args.push(rusqlite::types::Value::Text(p.to_string())); }
        let mut rows = match stmt.query(rusqlite::params_from_iter(args.iter())) { Ok(r) => r, Err(_) => return Vec::new() };
        let mut out = Vec::new();
        while let Ok(Some(r)) = rows.next() {
            let detail_raw: Option<String> = r.get(8).unwrap_or(None);
            let detail = detail_raw.as_deref().and_then(|s| serde_json::from_str::<Value>(s).ok());
            out.push(serde_json::json!({
                "id": r.get::<_, i64>(0).unwrap_or(0),
                "ts": r.get::<_, f64>(1).unwrap_or(0.0),
                "name": r.get::<_, String>(2).unwrap_or_default(),
                "effect": r.get::<_, Option<f64>>(3).unwrap_or(None),
                "pair_id": r.get::<_, Option<String>>(4).unwrap_or(None),
                "execution_mode": r.get::<_, String>(5).unwrap_or_default(),
                "effect_status": r.get::<_, Option<String>>(6).unwrap_or(None),
                "outcome": r.get::<_, Option<f64>>(7).unwrap_or(None),
                "detail": detail,
            }));
        }
        out
    }

    pub fn summary(&self, name: Option<&str>) -> Vec<Value> {
        let mut sql = "SELECT name, execution_mode, COUNT(*) AS n,
               SUM(CASE WHEN effect IS NOT NULL THEN 1 ELSE 0 END) AS non_null,
               AVG(effect) AS mean_effect, MIN(effect) AS min_effect,
               MAX(effect) AS max_effect,
               SUM(CASE WHEN effect_status='exception' THEN 1 ELSE 0 END) AS exceptions
               FROM mechanism_effects".to_string();
        if name.is_some() { sql.push_str(" WHERE name=?"); }
        sql.push_str(" GROUP BY name, execution_mode ORDER BY name, execution_mode");
        let mut stmt = match self.conn.prepare(&sql) { Ok(s) => s, Err(_) => return Vec::new() };
        let mut rows = match name {
            Some(n) => stmt.query(params![n]),
            None => stmt.query([]),
        };
        let mut rows = match rows { Ok(r) => r, Err(_) => return Vec::new() };
        let mut out = Vec::new();
        while let Ok(Some(r)) = rows.next() {
            let mean: Option<f64> = r.get(4).ok().flatten();
            let mean = match mean { Some(m) if m.is_nan() => None, other => other };
            out.push(serde_json::json!({
                "name": r.get::<_, String>(0).unwrap_or_default(),
                "execution_mode": r.get::<_, String>(1).unwrap_or_default(),
                "n": r.get::<_, i64>(2).unwrap_or(0),
                "non_null": r.get::<_, i64>(3).unwrap_or(0),
                "mean_effect": mean,
                "min_effect": r.get::<_, Option<f64>>(5).unwrap_or(None),
                "max_effect": r.get::<_, Option<f64>>(6).unwrap_or(None),
                "exceptions": r.get::<_, i64>(7).unwrap_or(0),
            }));
        }
        out
    }
}
