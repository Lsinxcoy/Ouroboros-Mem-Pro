//! Entity graph (Python intelligence/entities.py): entities/mentions/relations tables.

use crate::MemoryCore;
use rusqlite::{params, OptionalExtension};
use serde_json::{json, Value};
use std::collections::HashSet;

pub fn normalize_name(name: &str) -> String {
    name.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

pub struct EntityGraph<'a> { pub core: &'a MemoryCore }

impl<'a> EntityGraph<'a> {
    pub fn new(core: &'a MemoryCore) -> Self { Self { core } }

    pub fn upsert_entity(&self, name: &str, entity_type: &str, aliases: &[String]) -> Result<String, crate::OuroError> {
        let canon = normalize_name(name);
        if canon.is_empty() { return Err(crate::OuroError::InvalidPayload("empty entity name".into())); }
        let etype = if entity_type.trim().is_empty() { "unknown".to_string() } else { entity_type.trim().to_string() };
        let now = crate::now_seconds();
        self.core.store.with_conn(|c| {
            let row = c.query_row(
                "SELECT id, aliases FROM entities WHERE canonical_name=?1 AND entity_type=?2",
                params![canon, etype],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<String>>(1)?)),
            ).optional().map_err(|e| crate::OuroError::Db(e))?;
            if let Some((id, aliases_raw)) = row {
                let old: HashSet<String> = aliases_raw.as_deref()
                    .and_then(|s| serde_json::from_str::<Vec<String>>(s).ok())
                    .unwrap_or_default().into_iter().collect();
                let mut new_set = old;
                for a in aliases {
                    let n = normalize_name(a);
                    if !n.is_empty() { new_set.insert(n); }
                }
                let mut new_vec: Vec<String> = new_set.into_iter().collect();
                new_vec.sort();
                c.execute("UPDATE entities SET aliases=?1, updated_at=?2 WHERE id=?3",
                    params![serde_json::to_string(&new_vec).unwrap(), now, id]).map_err(|e| crate::OuroError::Db(e))?;
                return Ok(id);
            }
            let eid = format!("E-{}", &crate::sha256_hex(&format!("{}:{}", etype, canon))[..12]);
            let mut al: Vec<String> = aliases.iter().map(|a| normalize_name(a)).filter(|x| !x.is_empty()).collect();
            al.sort(); al.dedup();
            c.execute(
                "INSERT INTO entities(id,canonical_name,entity_type,aliases,created_at,updated_at) VALUES(?1,?2,?3,?4,?5,?6)",
                params![eid, canon, etype, serde_json::to_string(&al).unwrap(), now, now],
            ).map_err(|e| crate::OuroError::Db(e))?;
            Ok(eid)
        })
    }

    pub fn add_mention(&self, entity_id: &str, item_id: &str, surface: &str, span_start: Option<i64>, span_end: Option<i64>, confidence: f64) -> Result<(), crate::OuroError> {
        let now = crate::now_seconds();
        self.core.store.with_conn(|c| {
            c.execute(
                "INSERT OR IGNORE INTO entity_mentions(entity_id,item_id,surface,span_start,span_end,confidence,created_at) VALUES(?1,?2,?3,?4,?5,?6,?7)",
                params![entity_id, item_id, surface, span_start, span_end, confidence, now],
            ).map_err(|e| crate::OuroError::Db(e))?;
            Ok(())
        })
    }

    pub fn add_relation(
        &self, from_entity: &str, to_entity: &str, relation: &str,
        valid_from: Option<f64>, valid_to: Option<f64>, confidence: f64,
        source_item_id: Option<&str>, provenance: Option<&Value>,
    ) -> Result<String, crate::OuroError> {
        let mut rel = relation.to_string();
        if !super::contracts::RELATIONS.contains(&rel.as_str()) { rel = "related_to".into(); }
        let now = crate::now_seconds();
        let rid = format!("R-{}", &crate::sha256_hex(&format!("{}:{}:{}:{}", from_entity, to_entity, rel, now))[..12]);
        self.core.store.with_conn(|c| {
            c.execute(
                "INSERT OR IGNORE INTO entity_relations(id,from_entity,to_entity,relation,valid_from,valid_to,asserted_at,confidence,source_item_id,provenance) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
                params![rid, from_entity, to_entity, rel, valid_from, valid_to, now, confidence,
                    source_item_id, serde_json::to_string(&provenance.cloned().unwrap_or(json!({}))).unwrap()],
            ).map_err(|e| crate::OuroError::Db(e))?;
            Ok(rid.clone())
        })
    }

    pub fn lookup(&self, name: &str, entity_type: Option<&str>) -> Vec<Value> {
        let canon = normalize_name(name);
        self.core.store.with_conn(|c| {
            let mut stmt = c.prepare("SELECT id, canonical_name, entity_type, aliases FROM entities")?;
            let mut rows = stmt.query([])?;
            let mut out = Vec::new();
            while let Some(r) = rows.next()? {
                let id: String = r.get(0)?;
                let cname: String = r.get(1)?;
                let etype: String = r.get(2)?;
                let aliases_raw: Option<String> = r.get(3)?;
                let aliases: HashSet<String> = aliases_raw.as_deref()
                    .and_then(|s| serde_json::from_str::<Vec<String>>(s).ok())
                    .unwrap_or_default().into_iter().collect();
                if canon != cname && !aliases.contains(&canon) { continue; }
                if let Some(want) = entity_type {
                    if etype != want { continue; }
                }
                let mentions = {
                    let mut st2 = c.prepare("SELECT entity_id, item_id, surface, span_start, span_end, confidence, created_at FROM entity_mentions WHERE entity_id=?1")?;
                    let mut q = st2.query(params![id])?;
                    let mut ms = Vec::new();
                    while let Some(m) = q.next()? {
                        ms.push(json!({
                            "entity_id": m.get::<_, String>(0)?, "item_id": m.get::<_, String>(1)?,
                            "surface": m.get::<_, String>(2)?, "span_start": m.get::<_, Option<i64>>(3)?,
                            "span_end": m.get::<_, Option<i64>>(4)?, "confidence": m.get::<_, f64>(5)?,
                            "created_at": m.get::<_, f64>(6)?,
                        }));
                    }
                    ms
                };
                let mut al_vec: Vec<String> = aliases.into_iter().collect();
                al_vec.sort();
                out.push(json!({"id": id, "canonical_name": cname, "entity_type": etype,
                                "aliases": al_vec, "mentions": mentions}));
            }
            Ok::<Vec<Value>, crate::OuroError>(out)
        }).unwrap_or_default()
    }

    pub fn expand(&self, item_ids: &[String], hops: usize, as_of: Option<f64>) -> Vec<Value> {
        let now = as_of.unwrap_or_else(crate::now_seconds);
        let mut frontier: HashSet<String> = item_ids.iter().cloned().collect();
        let mut seen_entities: HashSet<String> = HashSet::new();
        let mut seen_items: HashSet<String> = frontier.clone();
        let mut out: Vec<Value> = Vec::new();
        for hop in 1..=hops.max(1) {
            if frontier.is_empty() { break; }
            let eids: HashSet<String> = self.core.store.with_conn(|c| {
                let marks = frontier.iter().map(|_| "?").collect::<Vec<_>>().join(",");
                let sql = format!("SELECT DISTINCT entity_id FROM entity_mentions WHERE item_id IN ({marks})");
                let mut stmt = c.prepare(&sql)?;
                let binds: Vec<rusqlite::types::Value> = frontier.iter().map(|s| rusqlite::types::Value::Text(s.clone())).collect();
                let mut rows = stmt.query(rusqlite::params_from_iter(binds.iter()))?;
                let mut s = HashSet::new();
                while let Some(r) = rows.next()? { s.insert(r.get::<_, String>(0)?); }
                Ok::<HashSet<String>, crate::OuroError>(s)
            }).unwrap_or_default();
            let fresh: HashSet<String> = eids.difference(&seen_entities).cloned().collect();
            if fresh.is_empty() { break; }
            seen_entities.extend(fresh.iter().cloned());
            let rels: Vec<(String, String, String, f64)> = self.core.store.with_conn(|c| {
                let mut out_rels = Vec::new();
                for eid in &fresh {
                    let mut stmt = c.prepare(
                        "SELECT from_entity, to_entity, relation, confidence FROM entity_relations WHERE (from_entity=?1 OR to_entity=?1) AND (valid_from IS NULL OR valid_from <= ?2) AND (valid_to IS NULL OR valid_to > ?2)",
                    )?;
                    let mut rows = stmt.query(params![eid, now])?;
                    while let Some(r) = rows.next()? {
                        out_rels.push((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                                       r.get::<_, Option<f64>>(3)?.unwrap_or(0.5)));
                    }
                }
                Ok::<Vec<(String, String, String, f64)>, crate::OuroError>(out_rels)
            }).unwrap_or_default();
            let mut nxt: HashSet<String> = HashSet::new();
            for (f, t, rel, conf) in &rels {
                let other = if fresh.contains(f) { t.clone() } else { f.clone() };
                let items = self.core.store.with_conn(|c| {
                    let mut stmt = c.prepare("SELECT item_id FROM entity_mentions WHERE entity_id=?1")?;
                    let mut rows = stmt.query(params![other])?;
                    let mut v = Vec::new();
                    while let Some(r) = rows.next()? { v.push(r.get::<_, String>(0)?); }
                    Ok::<Vec<String>, crate::OuroError>(v)
                }).unwrap_or_default();
                for iid in items {
                    if seen_items.contains(&iid) { continue; }
                    nxt.insert(iid.clone());
                    out.push(json!({"item_id": iid, "via_entity": other, "relation": rel, "hop": hop, "score": conf}));
                }
            }
            seen_items.extend(nxt.iter().cloned());
            frontier = nxt;
            if frontier.is_empty() { break; }
        }
        out
    }
}

impl MemoryCore {
    pub fn entity_lookup(&self, name: &str, entity_type: Option<&str>) -> Vec<Value> {
        EntityGraph::new(self).lookup(name, entity_type)
    }
    pub fn graph_expand(&self, item_ids: &[String], hops: usize) -> Vec<Value> {
        EntityGraph::new(self).expand(item_ids, hops, None)
    }
}
