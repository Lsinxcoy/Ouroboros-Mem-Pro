//! Boundary-sample LLM labeling queue (Python queue.py).

use rusqlite::{params, Connection, OptionalExtension};

pub const BOUNDARY_LO: f64 = 0.30;
pub const BOUNDARY_HI: f64 = 0.70;

/// Single judge point: (0.30, 0.70] — lower bound open.
pub fn is_boundary(importance: f64) -> bool {
    BOUNDARY_LO < importance && importance <= BOUNDARY_HI
}

pub struct ImportanceQueue<'a> {
    pub conn: &'a Connection,
    pub clock: &'a dyn Fn() -> f64,
}

impl<'a> ImportanceQueue<'a> {
    pub fn new(conn: &'a Connection, clock: &'a dyn Fn() -> f64) -> Self {
        let _ = conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS importance_queue (
                item_id TEXT PRIMARY KEY, importance REAL NOT NULL,
                enqueued_at REAL NOT NULL, labeled INTEGER NOT NULL DEFAULT 0,
                labeled_at REAL);",
        );
        Self { conn, clock }
    }

    pub fn enqueue(&self, item_id: &str, importance: f64) -> bool {
        let _ = self.conn.execute(
            "INSERT OR IGNORE INTO importance_queue(item_id, importance, enqueued_at) VALUES (?1,?2,?3)",
            params![item_id, importance, (self.clock)()],
        );
        true
    }

    pub fn pending(&self, limit: usize) -> Vec<(String, f64, f64)> {
        let mut stmt = self.conn.prepare(
            "SELECT item_id, importance, enqueued_at FROM importance_queue WHERE labeled=0 ORDER BY enqueued_at LIMIT ?1",
        ).unwrap();
        let mut rows = stmt.query(params![limit as i64]).unwrap();
        let mut out = Vec::new();
        while let Some(r) = rows.next().unwrap() {
            out.push((r.get(0).unwrap(), r.get(1).unwrap(), r.get(2).unwrap()));
        }
        out
    }

    pub fn mark_labeled(&self, item_id: &str) -> bool {
        self.conn.execute(
            "UPDATE importance_queue SET labeled=1, labeled_at=?1 WHERE item_id=?2",
            params![(self.clock)(), item_id],
        ).unwrap_or(0) > 0
    }

    pub fn stats(&self) -> (i64, i64) {
        let total: i64 = self.conn.query_row("SELECT COUNT(*) FROM importance_queue", [], |r| r.get(0)).unwrap_or(0);
        let labeled: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM importance_queue WHERE labeled=1", [], |r| r.get(0))
            .unwrap_or(0);
        (total, labeled)
    }
}

