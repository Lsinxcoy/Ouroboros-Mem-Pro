//! Extractor output validation (Python extractor.py): untrusted host output.

use super::contracts::MemoryCandidate;
use super::schema_units;
use serde_json::{json, Value};

const SECRET_PATTERNS: &[&str] = &[
    "-----BEGIN ", "AKIA", "ghp_", "sk-",
];

fn has_secret(text: &str) -> bool {
    SECRET_PATTERNS.iter().any(|p| text.contains(p))
}

fn norm_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn validate_candidates(raw_text: &str, candidates: &[MemoryCandidate], spec: &Value) -> (Vec<MemoryCandidate>, Vec<Value>) {
    let get_f = |k: &str, d: f64| spec.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
    let get_i = |k: &str, d: i64| spec.get(k).and_then(|v| v.as_i64()).unwrap_or(d);
    let min_conf = get_f("min_confidence", 0.5);
    let max_chars = get_i("max_content_chars", 2000).max(0) as usize;
    let max_n = get_i("max_candidates_per_turn", 12).max(0) as usize;
    let raw_norm = norm_ws(raw_text);
    let mut accepted: Vec<MemoryCandidate> = Vec::new();
    let mut rejected: Vec<Value> = Vec::new();
    for (idx, cand) in candidates.iter().enumerate() {
        let content = cand.content.trim().to_string();
        let evidence = cand.evidence.trim().to_string();
        let kind = cand.kind.trim().to_string();
        let conf = cand.confidence;
        let mut reason: Option<String> = None;
        if evidence.is_empty() {
            reason = Some("evidence-missing".into());
        } else if !raw_norm.contains(&norm_ws(&evidence)) {
            reason = Some("evidence-not-verbatim".into());
        } else if conf < min_conf {
            reason = Some("low-confidence".into());
        } else if !crate::VALID_KINDS.contains(&kind.as_str()) {
            reason = Some("kind-not-allowed".into());
        } else if content.chars().count() < 4 || content.chars().count() > max_chars {
            reason = Some("content-length".into());
        } else if has_secret(&content) || has_secret(&evidence) {
            reason = Some("secret".into());
        } else {
            match { let empty = serde_json::Map::new(); crate::resolve_taxonomy(&kind, &content, cand.structured.as_ref().unwrap_or(&empty), None, None, None, None) } {
                Err(_) => reason = Some("taxonomy-invalid".into()),
                Ok(_) => {
                    if reason.is_none() && spec.get("schema_units_enabled").and_then(|v| v.as_bool()).unwrap_or(false) {
                        reason = schema_units::validate_proposition(raw_text, cand, spec);
                    }
                }
            }
        }
        if reason.is_none() && accepted.len() >= max_n {
            reason = Some("over-cap".into());
        }
        if let Some(r) = reason {
            rejected.push(json!({"index": idx, "reason": r,
                "content": content.chars().take(80).collect::<String>()}));
            continue;
        }
        accepted.push(cand.clone());
    }
    (accepted, rejected)
}
