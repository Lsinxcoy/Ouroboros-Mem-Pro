//! E1-5 explainable maintenance + promotion (Python lifecycle.py). Pure functions.

use crate::Item;
use serde_json::{json, Value};

const UNIQUE_KINDS: &[&str] = &["procedural", "reflective", "metric"];

pub fn is_self_item(item: &Item) -> bool {
    item.node_type == "identity"
        || item.structured.as_ref().and_then(|v| v.get("self")).and_then(|v| v.as_bool()).unwrap_or(false)
}

pub fn is_unique_signature(item: &Item, slot_count: usize) -> bool {
    if UNIQUE_KINDS.contains(&item.kind.as_str()) { return true; }
    if item.slot.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false) { return slot_count <= 1; }
    item.importance >= 0.7
}

pub fn promotion_target(item: &Item, now: f64) -> Option<&'static str> {
    let tier = item.memory_tier.as_str();
    if !matches!(tier, "raw" | "working" | "short_term" | "episodic" | "semantic") { return None; }
    if tier == "semantic" && item.kind != "procedural" { return None; }
    let (target, min_age, min_imp, min_acc) = match tier {
        "raw" | "working" | "short_term" => ("episodic", 60.0, 0.3, 1i64),
        "episodic" => ("semantic", 3600.0, 0.5, 3),
        "semantic" => ("procedural", 86400.0, 0.7, 5),
        _ => return None,
    };
    let age = (now - item.created_at).max(0.0);
    if age < min_age { return None; }
    if item.importance < min_imp { return None; }
    if item.access_count < min_acc { return None; }
    Some(target)
}

pub fn gravity(item: &Item, now: f64, retention: f64) -> f64 {
    let age_days = ((now - item.created_at) / 86400.0).max(0.0);
    let v = item.importance * (1.0 + (item.access_count as f64 + 1.0).ln()) * retention / (1.0 + age_days);
    (v * 1e6).round() / 1e6
}

pub fn decide_action(
    effect_count: i64, access_count: i64,
    unique_signature: bool, is_self: bool, age_days: f64,
) -> Value {
    if is_self {
        return json!({"action": "KEEP", "reasons": ["self-protected"]});
    }
    if access_count > 0 && effect_count > 0 {
        return json!({"action": "KEEP", "reasons": ["accessed-and-effective"]});
    }
    if access_count > 0 && effect_count == 0 && age_days > 30.0 {
        return json!({"action": "ARCHIVE", "reasons": ["accessed-but-no-effect"]});
    }
    if access_count == 0 && effect_count == 0 {
        if unique_signature {
            return json!({"action": "KEEP", "reasons": ["unique-signature"]});
        }
        return json!({"action": "DELETE", "reasons": ["zero-access", "zero-effect", "not-unique"]});
    }
    json!({"action": "KEEP", "reasons": ["insufficient-evidence"]})
}
