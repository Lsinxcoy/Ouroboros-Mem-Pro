//! Host-driven idempotent maintenance jobs (Python jobs.py).

use rusqlite::{params, Connection, OptionalExtension};
use serde_json::Value;

pub struct JobQueue<'a> {
    pub conn: &'a Connection,
    pub clock: &'a dyn Fn() -> f64,
}

fn new_job_id(now: f64) -> String {
    let suffix = crate::sha256_hex(&format!("{}-{}", now, crate::now_seconds()))[..8].to_string();
    format!("J-{}-{}", now as i64, suffix)
}

fn row_to_job(r: &rusqlite::Row<'_>) -> Value {
    let payload_raw: Option<String> = r.get("payload").ok().flatten();
    let payload = payload_raw.as_deref()
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .unwrap_or(Value::Object(Default::default()));
    serde_json::json!({
        "id": r.get::<_, String>("id").unwrap_or_default(),
        "kind": r.get::<_, String>("kind").unwrap_or_default(),
        "payload": payload,
        "status": r.get::<_, String>("status").unwrap_or_default(),
        "priority": r.get::<_, i64>("priority").unwrap_or(100),
        "run_at": r.get::<_, f64>("run_at").unwrap_or(0.0),
        "attempts": r.get::<_, i64>("attempts").unwrap_or(0),
        "max_attempts": r.get::<_, i64>("max_attempts").unwrap_or(3),
        "lease_until": r.get::<_, Option<f64>>("lease_until").unwrap_or(None),
        "idempotency_key": r.get::<_, Option<String>>("idempotency_key").unwrap_or(None),
        "last_error": r.get::<_, Option<String>>("last_error").unwrap_or(None),
        "created_at": r.get::<_, f64>("created_at").unwrap_or(0.0),
        "updated_at": r.get::<_, f64>("updated_at").unwrap_or(0.0),
    })
}

impl<'a> JobQueue<'a> {
    pub fn new(conn: &'a Connection, clock: &'a dyn Fn() -> f64) -> Self { Self { conn, clock } }

    pub fn enqueue(
        &self, kind: &str, payload: Option<&Value>,
        idempotency_key: Option<&str>, priority: i64,
        run_at: Option<f64>, max_attempts: i64,
    ) -> Result<Value, String> {
        let now = (self.clock)();
        let key = idempotency_key.map(|s| s.to_string())
            .unwrap_or_else(|| format!("{}:{}", kind, crate::sha256_hex(&format!("{}{}", kind, now))[..10.min(crate::sha256_hex(&format!("{}{}", kind, now)).len())].to_string()));
        let existing = self.conn.query_row(
            "SELECT id, status FROM jobs WHERE kind=?1 AND idempotency_key=?2",
            params![kind, key], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
        ).optional().map_err(|e| e.to_string())?;
        if let Some((id, status)) = existing {
            return Ok(serde_json::json!({"id": id, "status": status, "deduplicated": true}));
        }
        let job_id = new_job_id(now);
        let payload_s = serde_json::to_string(payload.unwrap_or(&Value::Object(Default::default()))).unwrap();
        self.conn.execute(
            "INSERT INTO jobs(id,kind,payload,status,priority,run_at,attempts,max_attempts,lease_until,idempotency_key,created_at,updated_at)
             VALUES(?1,?2,?3,'pending',?4,?5,0,?6,NULL,?7,?8,?9)",
            params![job_id, kind, payload_s, priority, run_at.unwrap_or(now), max_attempts, key, now, now],
        ).map_err(|e| e.to_string())?;
        Ok(serde_json::json!({"id": job_id, "status": "pending", "deduplicated": false}))
    }

    pub fn claim(&self, lease_seconds: f64) -> Option<Value> {
        let now = (self.clock)();
        let row = {
            let mut stmt = self.conn.prepare(
                "SELECT * FROM jobs WHERE status='pending' AND run_at <= ?1 ORDER BY priority ASC, run_at ASC, created_at ASC LIMIT 1",
            ).ok()?;
            let mut rows = stmt.query(params![now]).ok()?;
            let r = rows.next().ok()??;
            row_to_job(r)
        };
        let id = row.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let cur = self.conn.execute(
            "UPDATE jobs SET status='running', attempts=attempts+1, lease_until=?1, updated_at=?2 WHERE id=?3 AND status='pending'",
            params![now + lease_seconds, now, id],
        ).ok()?;
        if cur == 0 { return None; }
        let mut job = row;
        if let Some(obj) = job.as_object_mut() {
            let a = obj.get("attempts").and_then(|v| v.as_i64()).unwrap_or(0) + 1;
            obj.insert("attempts".into(), serde_json::json!(a));
        }
        Some(job)
    }

    pub fn finish(&self, job_id: &str, result: Option<&Value>) -> Value {
        let now = (self.clock)();
        let res = result.map(|v| serde_json::to_string(v).unwrap())
            .unwrap_or_else(|| "{}".to_string());
        let _ = self.conn.execute(
            "UPDATE jobs SET status='done', lease_until=NULL, updated_at=?1, last_error=?2 WHERE id=?3",
            params![now, res, job_id],
        );
        serde_json::json!({"ok": true, "id": job_id, "status": "done"})
    }

    pub fn fail(&self, job_id: &str, error: &str) -> Value {
        let now = (self.clock)();
        let row = self.conn.query_row(
            "SELECT attempts, max_attempts FROM jobs WHERE id=?1", params![job_id],
            |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)),
        ).optional().ok().flatten();
        let Some((attempts, max_attempts)) = row else {
            return serde_json::json!({"ok": false, "reason": "unknown-job"});
        };
        let (status, run_at) = if attempts >= max_attempts.max(3) {
            ("failed", now)
        } else {
            ("pending", now + (30.0 * (2f64).powi(attempts as i32)).min(3600.0))
        };
        let err = error.chars().take(500).collect::<String>();
        let _ = self.conn.execute(
            "UPDATE jobs SET status=?1, run_at=?2, lease_until=NULL, last_error=?3, updated_at=?4 WHERE id=?5",
            params![status, run_at, err, now, job_id],
        );
        serde_json::json!({"ok": true, "id": job_id, "status": status, "attempts": attempts})
    }

    pub fn list(&self, status: Option<&str>, limit: usize) -> Vec<Value> {
        let sql = match status {
            Some(_) => format!("SELECT * FROM jobs WHERE status=?1 ORDER BY created_at DESC LIMIT {limit}"),
            None => format!("SELECT * FROM jobs ORDER BY created_at DESC LIMIT {limit}"),
        };
        let mut stmt = match self.conn.prepare(&sql) { Ok(s) => s, Err(_) => return Vec::new() };
        let mut rows = match status {
            Some(s) => stmt.query(params![s]),
            None => stmt.query([]),
        };
        let mut rows = match rows { Ok(r) => r, Err(_) => return Vec::new() };
        let mut out = Vec::new();
        while let Ok(Some(r)) = rows.next() { out.push(row_to_job(r)); }
        out
    }

    pub fn stats(&self) -> Value {
        let mut stmt = match self.conn.prepare("SELECT status, COUNT(*) n FROM jobs GROUP BY status") {
            Ok(s) => s, Err(_) => return Value::Object(Default::default()),
        };
        let mut rows = match stmt.query([]) { Ok(r) => r, Err(_) => return Value::Object(Default::default()) };
        let mut out = serde_json::Map::new();
        while let Ok(Some(r)) = rows.next() {
            out.insert(
                r.get::<_, String>(0).unwrap_or_default(),
                serde_json::json!(r.get::<_, i64>(1).unwrap_or(0)),
            );
        }
        Value::Object(out)
    }
}
