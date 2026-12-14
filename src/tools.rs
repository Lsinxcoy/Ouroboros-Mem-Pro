//! Six memory primitives facade (Python tools.py, T85):
//! LTM ADD/UPDATE/DELETE + STM RETRIEVE/SUMMARY/FILTER. No second storage logic.

use crate::{MemoryCore, QueryOpts, Source, WriteOpts};
use serde_json::{json, Value};

pub struct MemoryTools<'a> { pub core: &'a MemoryCore }

impl<'a> MemoryTools<'a> {
    pub fn new(core: &'a MemoryCore) -> Self { Self { core } }

    pub fn add(&self, content: &str, source: &Source, kind: &str, opts: &WriteOpts) -> Result<Value, String> {
        let r = self.core.write(kind, content, source, opts).map_err(|e| e.to_string())?;
        Ok(serde_json::to_value(&r).unwrap())
    }

    pub fn update(&self, old_id: &str, content: &str, source: &Source, kind: &str, reason: &str) -> Result<Value, String> {
        let by = source.ref_.clone().unwrap_or_else(|| "update".to_string());
        self.core.invalidate_cascade(old_id, reason, &by).map_err(|e| e.to_string())?;
        let r = self.core.write(kind, content, source, &WriteOpts::default()).map_err(|e| e.to_string())?;
        Ok(serde_json::to_value(&r).unwrap())
    }

    pub fn delete(&self, item_id: &str, reason: &str, by: &str) -> Result<Value, String> {
        let r = self.core.invalidate_cascade(item_id, reason, by).map_err(|e| e.to_string())?;
        Ok(serde_json::to_value(&r).unwrap())
    }

    pub fn retrieve(&self, q: &str, k: usize, opts: &QueryOpts) -> Result<Vec<crate::Hit>, String> {
        self.core.query(q, k, opts).map_err(|e| e.to_string())
    }

    pub fn filter_messages(messages: &[Value], criterion: Option<&str>, threshold: f64) -> Value {
        let mut kept: Vec<Value> = Vec::new();
        let mut dropped: Vec<Value> = Vec::new();
        for m in messages {
            let text = m.get("content").and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| m.to_string());
            let sim = criterion.map(|c| crate::retrieval::relevance_of(c, &text)).unwrap_or(0.0);
            let sim4 = (sim * 10000.0).round() / 10000.0;
            if sim > threshold {
                dropped.push(json!({"message": m, "similarity": sim4}));
            } else {
                kept.push(m.clone());
            }
        }
        json!({"kept": kept, "dropped": dropped, "threshold": threshold})
    }
}
