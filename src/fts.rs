//! SQLite FTS5 lexical layer with BM25 fallback (Python fts.py).

use crate::{Item, Hit};
use rusqlite::{params, Connection, OptionalExtension};

const FTS_DDL: &str = r#"
CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(
  item_id UNINDEXED, content, tokenize='trigram');
CREATE TRIGGER IF NOT EXISTS items_fts_ai AFTER INSERT ON items BEGIN
  INSERT INTO items_fts(item_id, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS items_fts_ad AFTER DELETE ON items BEGIN
  DELETE FROM items_fts WHERE item_id = old.id;
END;
CREATE TRIGGER IF NOT EXISTS items_fts_au AFTER UPDATE OF content ON items BEGIN
  DELETE FROM items_fts WHERE item_id = old.id;
  INSERT INTO items_fts(item_id, content) VALUES (new.id, new.content);
END;
"#;

/// Build FTS index if available; returns whether FTS is ready.
pub fn ensure_fts(conn: &Connection) -> bool {
    match conn.execute_batch(FTS_DDL) {
        Ok(()) => {
            let _ = conn.execute(
                "INSERT INTO items_fts(item_id, content) SELECT i.id, i.content FROM items i
                 WHERE NOT EXISTS (SELECT 1 FROM items_fts f WHERE f.item_id=i.id)", [],
            );
            true
        }
        Err(_) => false,
    }
}

fn terms(q: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = q.chars().collect();
    let mut i = 0;
    while i < chars.len() && out.len() < 8 {
        let c = chars[i];
        if c.is_ascii_alphanumeric() || c == '_' || (('\u{4e00}'..='\u{9fff}').contains(&c)) {
            let mut j = i;
            while j < chars.len() && (chars[j].is_ascii_alphanumeric() || chars[j] == '_' || (('\u{4e00}'..='\u{9fff}').contains(&chars[j]))) { j += 1; }
            let part: String = chars[i..j].iter().collect();
            if part.chars().count() >= 3 { out.push(part); }
            i = j;
        } else { i += 1; }
    }
    out
}

/// FTS ids+ranks only (no callback under lock; caller hydrates outside).
pub fn fts_ids(conn: &Connection, query: &str, k: usize) -> Vec<(String, f64)> {
    if !ensure_fts(conn) { return Vec::new(); }
    let ts = terms(query);
    if ts.is_empty() { return Vec::new(); }
    let m = ts.iter().map(|t| format!("\"{}\"", t.replace('"', ""))).collect::<Vec<_>>().join(" OR ");
    let mut stmt = match conn.prepare(
        "SELECT item_id, bm25(items_fts) AS rank FROM items_fts WHERE items_fts MATCH ?1 ORDER BY rank LIMIT ?2",
    ) { Ok(s) => s, Err(_) => return Vec::new() };
    let mut rs = match stmt.query(params![m, k.max(1) as i64]) { Ok(r) => r, Err(_) => return Vec::new() };
    let mut v = Vec::new();
    while let Ok(Some(r)) = rs.next() {
        v.push((r.get::<_, String>(0).unwrap_or_default(), r.get::<_, f64>(1).unwrap_or(0.0)));
    }
    v
}

/// FTS search returning hits built via make_hit semantics (relevance = 1/(1+|rank|)).
/// NOTE: get_item is called WITHOUT holding a lock in this helper's callers;
/// inside, rows are collected first, then the callback runs per hit.
pub fn fts_search(conn: &Connection, get_item: &dyn Fn(&str) -> Option<Item>, query: &str, k: usize, now: f64) -> Vec<Hit> {
    let rows = fts_ids(conn, query, k);
    let mut out = Vec::new();
    for (iid, rank) in rows {
        let Some(item) = get_item(&iid) else { continue };
        let rel = 1.0 / (1.0 + rank.abs());
        let mut h = crate::make_hit(&item, now, rel, None);
        h.breakdown.insert("fts".into(), serde_json::json!(true));
        h.breakdown.insert("fts_rank".into(), serde_json::json!(rank));
        out.push(h);
    }
    out
}

/// BM25 fallback search over all non-metric, non-archived items.
pub fn bm25_search(items: &[Item], query: &str, k: usize, now: f64) -> Vec<Hit> {
    if items.is_empty() { return Vec::new(); }
    let docs: Vec<String> = items.iter().map(|r| r.content.clone()).collect();
    let stats = crate::bm25::CorpusStats::new(&docs);
    let utils = crate::retrieval::UtilityMap::new();
    let mut hits = crate::retrieval::score_items_ex(query, items, now, &crate::retrieval::Weights::default(), &utils, Some(&stats));
    for h in hits.iter_mut() {
        h.breakdown.insert("fts".into(), serde_json::json!(true));
        h.breakdown.insert("bm25_fallback".into(), serde_json::json!(true));
    }
    hits.truncate(k.max(1));
    hits
}
