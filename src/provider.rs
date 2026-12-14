//! Host lifecycle adapter (Python provider.py): prefetch / sync_turn / maintenance.

use crate::{MemoryCore, QueryOpts, Source, WriteOpts};
use serde_json::{json, Value};
use std::sync::Mutex;

pub const NO_RETRIEVE_PATTERNS: &[&str] = &["你好", "谢谢", "在吗", "收到", "ok", "继续"];
pub const RETRIEVE_PATTERNS: &[&str] = &["之前", "上次", "记得", "历史", "偏好", "我说过", "recall"];

pub fn should_retrieve(query: &str) -> (bool, &'static str) {
    let q = query.trim();
    if q.is_empty() { return (false, "empty"); }
    let low = q.to_lowercase();
    if RETRIEVE_PATTERNS.iter().any(|p| q.contains(p) || low.contains(p)) {
        return (true, "history-pattern");
    }
    if q.chars().count() < 12 && NO_RETRIEVE_PATTERNS.iter().any(|p| q.contains(p) || low.contains(p)) {
        return (false, "greeting");
    }
    (true, "default")
}

pub struct MemoryProvider {
    pub core: std::sync::Arc<MemoryCore>,
    pub k: usize,
    pub session_id: Option<String>,
    pub source_type: String,
    pub trust: f64,
    pub attribute: bool,
    pub use_hybrid_v2: bool,
    pending: Mutex<Option<(String, Vec<String>)>>,
}

impl MemoryProvider {
    pub fn new(core: std::sync::Arc<MemoryCore>) -> Self {
        Self {
            core, k: 5, session_id: None, source_type: "interaction".into(),
            trust: 0.9, attribute: true, use_hybrid_v2: false,
            pending: Mutex::new(None),
        }
    }

    fn source_of(&self, override_src: Option<&Source>) -> Source {
        let mut s = Source::new(&self.source_type, self.trust);
        s.session = self.session_id.clone();
        s.tool = Some("memory_provider".into());
        if let Some(o) = override_src {
            s = o.clone();
            if s.session.is_none() { s.session = self.session_id.clone(); }
        }
        s
    }

    pub fn prefetch(&self, query: &str, k: Option<usize>, opts: &QueryOpts) -> Vec<crate::Hit> {
        let q = query.trim();
        if q.is_empty() { return Vec::new(); }
        if self.core.slot_bool_pub("prefetch_decision", false) {
            let (ok, reason) = should_retrieve(q);
            if !ok {
                let _ = self.core.record_skip(q, reason);
                return Vec::new();
            }
        }
        let mut o = opts.clone();
        o.track = Some(false);
        o.record_event = opts.record_event;
        o.safe = true;
        o.review_budget = 0;
        o.return_meta = true;
        let kk = k.unwrap_or(self.k);
        let res = if self.use_hybrid_v2 && self.core.has_embedder() {
            self.core.query_hybrid_v2_surf(q, kk, &o, None, None, false, true)
        } else {
            match self.core.query_full(q, kk, &o) {
                Ok(v) => v,
                Err(_) => return Vec::new(),
            }
        };
        let hits_arr = res.get("hits").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let hits: Vec<crate::Hit> = hits_arr.iter()
            .filter_map(|h| serde_json::from_value::<crate::Hit>(h.clone()).ok()).collect();
        if self.attribute {
            let rid = res.get("recall_id").and_then(|v| v.as_str())
                .or_else(|| res.get("query_id").and_then(|v| v.as_str())).unwrap_or("").to_string();
            let ids: Vec<String> = hits.iter().map(|h| h.item.id.clone()).collect();
            if !rid.is_empty() {
                let _ = self.core.ledger_attribute(&rid, &ids);
                *self.pending.lock().unwrap() = Some((rid, ids));
            }
        }
        hits
    }

    pub fn sync_turn(&self, user_text: Option<&str>, assistant_text: Option<&str>, source: Option<&Source>) -> Value {
        let pend = self.pending.lock().unwrap().take();
        if let Some((rid, ids)) = pend {
            if !rid.is_empty() && !ids.is_empty() {
                let _ = self.core.record_utility(&ids, true, Some(&rid), None, None);
            }
        }
        if self.core.has_extractor() {
            let src = self.source_of(source);
            let mut src_map = serde_json::Map::new();
            src_map.insert("type".into(), json!(src.source_type));
            src_map.insert("trust".into(), json!(src.trust));
            if let Some(s) = &src.session { src_map.insert("session".into(), json!(s)); }
            if let Some(t) = &src.tool { src_map.insert("tool".into(), json!(t)); }
            return self.core.ingest_turn(user_text, assistant_text,
                Some(&Value::Object(src_map)), self.session_id.as_deref(), false);
        }
        let src = self.source_of(source);
        let mut written: Vec<Value> = Vec::new();
        let mut merged: Vec<Value> = Vec::new();
        for text in [user_text, assistant_text] {
            let text = text.unwrap_or("").trim();
            if text.is_empty() { continue; }
            let o = WriteOpts::default();
            if let Ok(r) = self.core.write("episodic", text, &src, &o) {
                let id = r.id.map(|v| json!(v)).unwrap_or(Value::Null);
                if r.status == "merged" { merged.push(id); } else { written.push(id); }
            }
        }
        json!({"written": written, "merged": merged,
               "count": (written.len() + merged.len()) as i64})
    }

    pub fn maintenance(&self, budget_ms: i64, max_jobs: usize) -> Value {
        if !self.core.slot_bool_pub("jobs_enabled", false) {
            return json!({"skipped": true, "reason": "jobs-disabled"});
        }
        self.core.jobs_pump_surf(budget_ms, max_jobs)
    }

    pub fn on_session_end(&self, consolidate: bool, episode_id: Option<&str>) -> Value {
        if !consolidate {
            return json!({"ok": true, "consolidate": Value::Null});
        }
        let ep = episode_id.or(self.session_id.as_deref()).unwrap_or("default");
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.core.consolidate_surf(Some(ep), 20, 4)
        })) {
            Ok(res) => json!({"ok": true, "consolidate": res}),
            Err(_) => {
                let _ = self.core.record_effect_surf("provider.session_end", None, None,
                    "lifecycle", Some("exception"), None,
                    Some(&json!({"error": "panic"})));
                json!({"ok": false, "error": "panic"})
            }
        }
    }
}
