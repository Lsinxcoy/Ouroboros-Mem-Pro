//! Session-level working_state persistence (Python working_state.py).

use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Map, Value};

pub fn get(conn: &Connection, session: &str) -> Option<Value> {
    let row = conn.query_row(
        "SELECT session, goal, step, state, updated_at FROM working_state WHERE session=?1",
        params![session],
        |r| Ok((
            r.get::<_, String>(0)?,
            r.get::<_, Option<String>>(1)?,
            r.get::<_, i64>(2)?,
            r.get::<_, String>(3)?,
            r.get::<_, f64>(4)?,
        )),
    ).optional().ok().flatten()?;
    let state: Value = serde_json::from_str(&row.3).unwrap_or_else(|_| json!({}));
    Some(json!({
        "session": row.0, "goal": row.1, "step": row.2,
        "state": state, "updated_at": row.4,
    }))
}

/// Merge-update: omitted fields keep existing values (Python semantics).
pub fn update(
    conn: &Connection, session: &str,
    goal: Option<Option<String>>, step: Option<i64>, state: Option<&Map<String, Value>>,
    now: f64,
) -> Value {
    let old = get(conn, session);
    let goal_v: Option<String> = match &goal {
        Some(Some(g)) => Some(g.clone()),
        Some(None) => None,
        None => old.as_ref().and_then(|o| o.get("goal")).and_then(|v| v.as_str().map(|s| s.to_string())),
    };
    let step_v: i64 = step.unwrap_or_else(|| old.as_ref().and_then(|o| o.get("step")).and_then(|v| v.as_i64()).unwrap_or(0));
    let state_v: Map<String, Value> = match state {
        Some(s) => s.clone(),
        None => old.as_ref().and_then(|o| o.get("state")).and_then(|v| v.as_object()).cloned().unwrap_or_default(),
    };
    let state_s = serde_json::to_string(&state_v).unwrap();
    let _ = conn.execute(
        "INSERT INTO working_state(session, goal, step, state, updated_at) VALUES (?1,?2,?3,?4,?5)
         ON CONFLICT(session) DO UPDATE SET goal=excluded.goal, step=excluded.step,
         state=excluded.state, updated_at=excluded.updated_at",
        params![session, goal_v, step_v, state_s, now],
    );
    json!({"session": session, "goal": goal_v, "step": step_v, "state": state_v, "updated_at": now})
}
