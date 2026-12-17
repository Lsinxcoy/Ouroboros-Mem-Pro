//! Intelligence surface (Python intelligence/ parity): contracts, entities,
//! extractor validation, ingest, pages, schema units/links/update, vector index.
//! Host-injected traits; core never calls network.

use crate::{MemoryCore, Source, WriteOpts};
use rusqlite::params;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

pub mod contracts;
pub mod entities;
pub mod extractor;
pub mod fakes;
pub mod ingest;
pub mod pages;
pub mod schema_links;
pub mod schema_units;
pub mod schema_update;
pub mod vector_index;

pub use contracts::*;

// ---------------------------------------------------------------- host slots on core
// Embedder/extractor/etc are host-owned; stored as trait objects behind Mutex<Option<...>>.
// For the Rust port we keep them as erased dyn boxes so api_surface can call them.

pub struct IntelligenceSlots {
    pub embedder: Mutex<Option<Box<dyn Embedder + Send + Sync>>>,
    pub extractor: Mutex<Option<Box<dyn Extractor + Send + Sync>>>,
    pub vector_index: Mutex<Option<Box<dyn VectorIndex + Send + Sync>>>,
    pub reranker: Mutex<Option<Box<dyn Reranker + Send + Sync>>>,
    pub schema_linker: Mutex<Option<Box<dyn SchemaLinker + Send + Sync>>>,
    pub schema_updater: Mutex<Option<Box<dyn SchemaUpdater + Send + Sync>>>,
}

impl Default for IntelligenceSlots {
    fn default() -> Self {
        Self {
            embedder: Mutex::new(None), extractor: Mutex::new(None),
            vector_index: Mutex::new(None), reranker: Mutex::new(None),
            schema_linker: Mutex::new(None), schema_updater: Mutex::new(None),
        }
    }
}

impl MemoryCore {
    pub fn bind_intelligence(
        &self,
        embedder: Option<Box<dyn Embedder + Send + Sync>>,
        extractor: Option<Box<dyn Extractor + Send + Sync>>,
        vector_index: Option<Box<dyn VectorIndex + Send + Sync>>,
        reranker: Option<Box<dyn Reranker + Send + Sync>>,
        schema_linker: Option<Box<dyn SchemaLinker + Send + Sync>>,
        schema_updater: Option<Box<dyn SchemaUpdater + Send + Sync>>,
    ) -> Value {
        if embedder.is_some() { *self.intel.embedder.lock().unwrap() = embedder; }
        if extractor.is_some() { *self.intel.extractor.lock().unwrap() = extractor; }
        if vector_index.is_some() { *self.intel.vector_index.lock().unwrap() = vector_index; }
        if reranker.is_some() { *self.intel.reranker.lock().unwrap() = reranker; }
        if schema_linker.is_some() { *self.intel.schema_linker.lock().unwrap() = schema_linker; }
        if schema_updater.is_some() { *self.intel.schema_updater.lock().unwrap() = schema_updater; }
        json!({
            "embedder": self.intel.embedder.lock().unwrap().is_some(),
            "extractor": self.intel.extractor.lock().unwrap().is_some(),
            "vector_index": self.intel.vector_index.lock().unwrap().is_some(),
            "reranker": self.intel.reranker.lock().unwrap().is_some(),
            "schema_linker": self.intel.schema_linker.lock().unwrap().is_some(),
            "schema_updater": self.intel.schema_updater.lock().unwrap().is_some(),
        })
    }

    pub fn has_embedder(&self) -> bool { self.intel.embedder.lock().unwrap().is_some() }
    pub fn has_extractor(&self) -> bool { self.intel.extractor.lock().unwrap().is_some() }
    pub fn has_schema_linker(&self) -> bool { self.intel.schema_linker.lock().unwrap().is_some() }
    pub fn has_schema_updater(&self) -> bool { self.intel.schema_updater.lock().unwrap().is_some() }

    pub fn schema_unit_views(&self, item_ids: Option<&[String]>) -> Vec<SchemaUnitView> {
        let items: Vec<crate::Item> = match item_ids {
            None => self.store.with_conn(|c| Ok(crate::store::schema_unit_items(c, None, None, false, false))).unwrap_or_default(),
            Some(ids) => ids.iter().filter_map(|i| self.get_item(i).ok().flatten()).collect(),
        };
        items.iter().filter_map(|it| schema_units::schema_unit_view(it)).collect()
    }

    pub fn schema_candidates(&self, unit_id: &str, k: usize) -> Vec<SchemaUnitView> {
        let Some(target) = self.get_item(unit_id).ok().flatten() else { return Vec::new() };
        let Some(view) = schema_units::schema_unit_view(&target) else { return Vec::new() };
        let now = crate::now_seconds();
        let items = self.store.with_conn(|c| Ok(crate::store::schema_unit_items(c, Some(&view.scope), Some(now), false, false))).unwrap_or_default();
        let linked: HashSet<String> = self.store.with_conn(|c| {
            Ok(crate::store::schema_links_of(c, unit_id, Some(now), "out", false))
        }).unwrap_or_default().into_iter()
            .filter_map(|l| l.get("to_item_id").and_then(|v| v.as_str()).map(|s| s.to_string())).collect();
        let mut originals: HashMap<String, crate::Item> = HashMap::new();
        let mut ranked_inputs: Vec<crate::Item> = Vec::new();
        for item in items {
            let iid = item.id.clone();
            if iid == view.item_id || linked.contains(&iid) { continue; }
            let st = schema_units::st_obj(&item);
            let schema = st.get("schema").and_then(|v| v.as_object()).cloned().unwrap_or_default();
            let join_vals = |key: &str| -> String {
                schema.get(key).and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(" "))
                    .unwrap_or_default()
            };
            let blob = format!("{} {} {}", item.content, join_vals("keywords"), join_vals("tags")).trim().to_string();
            if blob.is_empty() { continue; }
            let mut clone = item.clone();
            clone.content = blob;
            clone.content_bg = None;
            originals.insert(iid, item);
            ranked_inputs.push(clone);
        }
        if ranked_inputs.is_empty() { return Vec::new(); }
        let query = format!("{} {} {}", view.content,
            view.keywords.join(" "), view.tags.join(" ")).trim().to_string();
        let hits = crate::score_items(&query, &ranked_inputs, now);
        let mut out = Vec::new();
        for h in hits {
            if let Some(orig) = originals.get(&h.item.id) {
                if let Some(v) = schema_units::schema_unit_view(orig) { out.push(v); }
            }
            if out.len() >= k { break; }
        }
        out
    }

    pub fn schema_links_surf(&self, item_id: Option<&str>, direction: &str) -> Vec<Value> {
        match item_id {
            Some(iid) => self.store.with_conn(|c| {
                Ok(crate::store::schema_links_of(c, iid, Some(crate::now_seconds()), direction, false))
            }).unwrap_or_default(),
            None => self.store.with_conn(|c| {
                let mut stmt = c.prepare("SELECT * FROM schema_links WHERE valid_to IS NULL ORDER BY confidence DESC, created_at ASC, id ASC")?;
                let mut rows = stmt.query([])?;
                let mut out = Vec::new();
                while let Some(r) = rows.next()? { out.push(crate::store::row_to_json(r)); }
                Ok::<Vec<Value>, crate::OuroError>(out)
            }).unwrap_or_default(),
        }
    }

    pub fn link_schema_units(
        &self, links: &[SchemaLinkCandidate], model_id: &str, prompt_version: &str,
        turn_hash: Option<&str>, safe: bool,
    ) -> Value {
        let now = crate::now_seconds();
        let mut endpoint_ids: HashSet<String> = HashSet::new();
        for l in links {
            if !l.from_id.is_empty() { endpoint_ids.insert(l.from_id.clone()); }
            if !l.to_id.is_empty() { endpoint_ids.insert(l.to_id.clone()); }
        }
        let views_ids: Vec<String> = endpoint_ids.iter().cloned().collect();
        let views: HashMap<String, SchemaUnitView> = self.schema_unit_views(Some(&views_ids))
            .into_iter().map(|v| (v.item_id.clone(), v)).collect();
        let mut active_ids: HashSet<String> = HashSet::new();
        let mut scopes: HashMap<String, String> = HashMap::new();
        for iid in &endpoint_ids {
            if let Some(item) = self.get_item(iid).ok().flatten() {
                if let Some(vt) = item.valid_to { if vt <= now { continue; } }
                active_ids.insert(iid.clone());
                scopes.insert(iid.clone(), item.scope.clone());
            }
        }
        let existing_counts: HashMap<String, i64> = self.store.with_conn(|c| {
            let mut stmt = c.prepare("SELECT from_item_id, COUNT(*) FROM schema_links WHERE valid_to IS NULL GROUP BY from_item_id")?;
            let mut rows = stmt.query([])?;
            let mut m = HashMap::new();
            while let Some(r) = rows.next()? {
                m.insert(r.get::<_, String>(0)?, r.get::<_, i64>(1)?);
            }
            Ok::<HashMap<String, i64>, crate::OuroError>(m)
        }).unwrap_or_default();
        let max_per = self.slot_i64_pub("schema_link_max_per_unit", 8);
        let min_conf = self.slot_f64_pub("schema_link_min_confidence", 0.6);
        let (accepted, rejected) = schema_links::validate_schema_links(
            links, &views, &active_ids, &scopes, max_per, min_conf, Some(&existing_counts), safe);
        let mut written_ids: Vec<String> = Vec::new();
        for row in &accepted {
            let inserted = self.store.with_conn(|c| {
                Ok(crate::store::add_schema_link(c,
                    row.get("from_id").and_then(|v| v.as_str()).unwrap_or(""),
                    row.get("to_id").and_then(|v| v.as_str()).unwrap_or(""),
                    row.get("relation").and_then(|v| v.as_str()).unwrap_or("schema_link"),
                    row.get("confidence").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    row.get("reason").and_then(|v| v.as_str()).unwrap_or(""),
                    row.get("evidence").and_then(|v| v.as_str()).unwrap_or(""),
                    model_id, prompt_version,
                    row.get("scope").and_then(|v| v.as_str()).unwrap_or("default"),
                    Some(&json!({"turn_hash": turn_hash, "model_id": model_id, "prompt_version": prompt_version})),
                    row.get("source_rank").and_then(|v| v.as_i64()),
                    row.get("source_score").and_then(|v| v.as_f64()),
                    Some(now), now,
                ))
            }).unwrap_or((false, String::new()));
            if inserted.0 { written_ids.push(inserted.1); }
        }
        let _ = self.store.log(now, "schema.link", None,
            &json!({"written": written_ids.len(), "rejected": rejected.len(),
                    "model_id": model_id, "prompt_version": prompt_version}));
        let mut unit_sorted: Vec<String> = endpoint_ids.into_iter().collect();
        unit_sorted.sort();
        json!({"written": written_ids.len(), "link_ids": written_ids,
               "rejected": rejected, "unit_ids": unit_sorted})
    }

    pub fn apply_schema_patches(
        &self, patches: &[SchemaPatchCandidate], model_id: &str,
        prompt_version: &str, turn_hash: Option<&str>,
    ) -> Value {
        if !self.slot_bool_pub("schema_update_enabled", false) {
            return json!({"written": 0, "new_ids": [], "rejected": [{"reason": "schema-update-disabled"}]});
        }
        let now = crate::now_seconds();
        let min_conf = self.slot_f64_pub("schema_update_min_confidence", 0.7);
        let mut accepted: Vec<Value> = Vec::new();
        let mut rejected: Vec<Value> = Vec::new();
        let mut new_ids: Vec<String> = Vec::new();
        for (idx, patch) in patches.iter().enumerate() {
            let target_id = patch.target_id.clone();
            let target = self.get_item(&target_id).ok().flatten();
            let view = target.as_ref().and_then(|t| schema_units::schema_unit_view(t));
            let Some(target) = target else {
                rejected.push(json!({"index": idx, "target_id": target_id, "reason": "target-not-schema-unit"}));
                continue;
            };
            if view.is_none() {
                rejected.push(json!({"index": idx, "target_id": target_id, "reason": "target-not-schema-unit"}));
                continue;
            }
            if let Some(vt) = target.valid_to {
                if vt <= now {
                    rejected.push(json!({"index": idx, "target_id": target_id, "reason": "target-inactive"}));
                    continue;
                }
            }
            let confidence = patch.confidence;
            if !confidence.is_finite() || confidence < min_conf {
                rejected.push(json!({"index": idx, "target_id": target_id, "reason": "low-confidence"}));
                continue;
            }
            let action = if patch.action.is_empty() { "update".to_string() } else { patch.action.clone() };
            if action != "update" && action != "strengthen" {
                rejected.push(json!({"index": idx, "target_id": target_id, "reason": "action-not-allowed"}));
                continue;
            }
            let content = patch.content.trim().to_string();
            if content.chars().count() < 4 {
                rejected.push(json!({"index": idx, "target_id": target_id, "reason": "content-too-short"}));
                continue;
            }
            if crate::normalize(&content) == crate::normalize(&target.content) {
                rejected.push(json!({"index": idx, "target_id": target_id, "reason": "no-change"}));
                continue;
            }
            let base_st = target.structured.clone().unwrap_or(json!({}));
            let have_schema = base_st.get("schema").and_then(|v| v.as_object()).cloned().unwrap_or_default();
            let mut schema = have_schema;
            schema.insert("content".into(), json!(content));
            let kws: Vec<String> = if !patch.keywords.is_empty() { patch.keywords.clone() }
                else { schema.get("keywords").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default() };
            let tags: Vec<String> = if !patch.tags.is_empty() { patch.tags.clone() }
                else { schema.get("tags").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default() };
            schema.insert("keywords".into(), json!(kws));
            schema.insert("tags".into(), json!(tags));
            schema.insert("supersedes".into(), json!(target_id));
            schema.insert("patch_reason".into(), json!(patch.reason));
            let src_ids: Vec<Value> = base_st.get("source_item_ids").and_then(|v| v.as_array()).cloned().unwrap_or_default();
            schema.insert("source_item_ids".into(), json!(src_ids));
            schema.insert("model_id".into(), json!(model_id));
            schema.insert("prompt_version".into(), json!(prompt_version));
            let mut st = base_st.as_object().cloned().unwrap_or_default();
            st.insert("schema_unit".into(), json!(true));
            st.insert("schema".into(), Value::Object(schema));
            let skey = format!("sha256:{}", &crate::content_hash(&content)[..16]);
            st.insert("schema_key".into(), json!(skey));
            let mut src = Source::new("inference", 0.5);
            src.session = None;
            src.parents = vec![target_id.clone()];
            src.tool = Some("schema_update".into());
            let mut o = WriteOpts::default();
            o.refs = Some(vec![target_id.clone()]);
            o.structured = Some(st);
            o.importance = Some(target.importance);
            o.slot = target.slot.clone();
            o.scope = Some(target.scope.clone());
            o.node_type = Some(target.node_type.clone());
            o.memory_type = Some(target.memory_type.clone());
            o.network = Some(target.network.clone());
            o.memory_tier = Some(target.memory_tier.clone());
            o.schema_unit = Some(true);
            let w = self.write("semantic", &content, &src, &o);
            let new_id = w.ok().and_then(|r| r.id).unwrap_or_default();
            if new_id.is_empty() || new_id == target_id {
                rejected.push(json!({"index": idx, "target_id": target_id, "reason": "no-successor"}));
                continue;
            }
            let _ = self.add_ref(&new_id, &target_id, "supersedes");
            let _ = self.add_ref(&target_id, &new_id, "superseded_by");
            let _ = self.store.with_conn(|c| {
                c.execute("UPDATE items SET valid_to=?1 WHERE id=?2", params![now, target_id])?;
                Ok::<(), crate::OuroError>(())
            });
            let _ = self.store.with_conn(|c| {
                crate::store::add_schema_link(c, &new_id, &target_id, "updates", confidence,
                    &patch.reason, "", model_id, prompt_version,
                    &target.scope, Some(&json!({"turn_hash": turn_hash, "patch": true})),
                    None, None, Some(now), now);
                Ok::<(), crate::OuroError>(())
            });
            accepted.push(json!({"target_id": target_id, "new_id": new_id, "confidence": confidence}));
            new_ids.push(new_id);
        }
        let _ = self.store.log(now, "schema.update", None,
            &json!({"written": new_ids.len(), "rejected": rejected.len(),
                    "model_id": model_id, "prompt_version": prompt_version}));
        json!({"written": new_ids.len(), "new_ids": new_ids, "accepted": accepted, "rejected": rejected})
    }

    pub fn index_items(&self, item_ids: &[String], model_id: Option<&str>) -> Value {
        self.index_items_inner(item_ids, model_id)
    }

    fn index_items_inner(&self, item_ids: &[String], model_id: Option<&str>) -> Value {
        if !self.slot_bool_pub("intelligence_enabled", false) {
            return json!({"indexed": 0, "reason": "intelligence-disabled"});
        }
        let has_emb = self.intel.embedder.lock().map(|g| g.is_some()).unwrap_or(false);
        if !has_emb {
            return json!({"indexed": 0, "reason": "no-embedder"});
        }
        // Grab spec + embed under lock briefly via scoped clone of behavior:
        // we call embed while holding embedder lock (host embedders are sync).
        let (spec_model, spec_dim) = {
            let g = self.intel.embedder.lock().unwrap();
            let e = g.as_ref().unwrap();
            (e.spec().model_id.clone(), e.spec().dim)
        };
        let mid = model_id.map(|s| s.to_string()).unwrap_or(spec_model);
        let items: Vec<crate::Item> = if item_ids.is_empty() {
            self.store.with_conn(|c| {
                crate::store::all_items_filtered(c, false, true, None, false, None)
                    .map_err(|e| crate::OuroError::InvalidPayload(e))
            }).unwrap_or_default()
        } else {
            item_ids.iter().filter_map(|i| self.get_item(i).ok().flatten()).collect()
        };
        // D6.1（槽 index_skip_unchanged，默认关）：跳过 content_hash 未变的已向量化条目。
        let skip_unchanged = self.slot_bool_pub("index_skip_unchanged", false);
        let mut skipped = 0i64;
        let items: Vec<crate::Item> = if skip_unchanged {
            let existing: std::collections::HashMap<String, String> = self.store.with_conn(|c| {
                let mut m = std::collections::HashMap::new();
                if let Ok(mut st) = c.prepare_cached("SELECT item_id, content_hash FROM item_vectors WHERE model_id=?1") {
                    if let Ok(mut rs) = st.query(rusqlite::params![&mid]) {
                        while let Ok(Some(r)) = rs.next() {
                            let id: String = r.get(0).unwrap_or_default();
                            if let Ok(Some(h)) = r.get::<_, Option<String>>(1) { m.insert(id, h); }
                        }
                    }
                }
                Ok(m)
            }).unwrap_or_default();
            items.into_iter().filter(|it| {
                let same = !it.hash.is_empty() && existing.get(&it.id).map(|h| h == &it.hash).unwrap_or(false);
                if same { skipped += 1; false } else { true }
            }).collect()
        } else { items };
        let mut indexed = 0i64;
        let mut idx = 0usize;
        let now = crate::now_seconds();
        while idx < items.len() {
            let end = (idx + 32).min(items.len());
            let batch = &items[idx..end];
            let texts: Vec<String> = batch.iter().map(|it| it.content.clone()).collect();
            let vecs = {
                let g = self.intel.embedder.lock().unwrap();
                g.as_ref().unwrap().embed(&texts)
            };
            if vecs.len() != batch.len() {
                let _ = self.record_effect_surf("intelligence.embed", None, None, "batch",
                    Some("exception"), None,
                    Some(&json!({"error": "embedder returned wrong batch size"})));
                return json!({"indexed": indexed, "error": "embedder returned wrong batch size"});
            }
            for (it, vec) in batch.iter().zip(vecs.iter()) {
                if vec.len() != spec_dim {
                    let _ = self.record_effect_surf("intelligence.embed", None, None, "batch",
                        Some("exception"), None,
                        Some(&json!({"error": format!("dim mismatch: {} != {}", vec.len(), spec_dim)})));
                    return json!({"indexed": indexed, "error": format!("dim mismatch: {} != {}", vec.len(), spec_dim)});
                }
                // Python parity：宿主注入 vector_index 时写入宿主 `_vector().upsert`，
                // 否则写内置 SQLite 精确索引（intelligence::vector_index）。
                let has_host_vi = self.intel.vector_index.lock().unwrap().is_some();
                if has_host_vi {
                    let g = self.intel.vector_index.lock().unwrap();
                    if let Some(vi) = g.as_ref() {
                        vi.upsert(&it.id, vec, &mid, &it.hash, now);
                    }
                } else {
                    let _ = self.store.with_conn(|c| {
                        vector_index::upsert(c, &it.id, vec, &mid, &it.hash, now, spec_dim)
                            .map_err(|e| crate::OuroError::InvalidPayload(e))?;
                        Ok::<(), crate::OuroError>(())
                    });
                }
                indexed += 1;
            }
            idx = end;
        }
        if skip_unchanged {
            json!({"indexed": indexed, "skipped": skipped, "model_id": mid})
        } else {
            json!({"indexed": indexed, "model_id": mid})
        }
    }

    pub fn ingest_turn(
        &self, user_text: Option<&str>, assistant_text: Option<&str>,
        source: Option<&Value>, session_id: Option<&str>, inline: bool,
    ) -> Value {
        ingest::ingest_turn(self, user_text, assistant_text, source, session_id, inline)
    }

    pub fn rebuild_page(&self, page_type: &str, topic: &str, evidence_ids: Option<&[String]>) -> Value {
        pages::rebuild_page(self, page_type, topic, evidence_ids, None)
    }
}

pub fn index_items(core: &MemoryCore, ids: &[String], model: Option<&str>) -> Value {
    core.index_items(ids, model)
}

pub fn rebuild_page(core: &MemoryCore, page_type: &str, topic: &str, evidence_ids: Option<&[String]>) -> Value {
    pages::rebuild_page(core, page_type, topic, evidence_ids, None)
}

pub fn norm_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}
