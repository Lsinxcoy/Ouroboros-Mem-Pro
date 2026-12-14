//! E1-1/E1-2 channel trust, quarantine and derived write admission (Python writegate.py).

use serde_json::{json, Map, Value};
use std::sync::OnceLock;

pub const UNKNOWN_CHANNEL_TRUST: f64 = 0.30;
pub const MAX_CHARS: usize = 120_000;

fn channel_trust(channel: &str) -> f64 {
    match channel {
        "tool_output" => 0.15,
        "llm_self_report" => 0.35,
        "system_summary" => 0.50,
        "lesson_ledger" | "task_trajectory" => 0.60,
        "user_message" => 0.80,
        "maintainer" => 0.90,
        _ => UNKNOWN_CHANNEL_TRUST,
    }
}

const RAW_SOURCES: &[&str] = &["interaction", "user_message", "operator", "maintainer"];

pub fn clamp01(x: f64) -> f64 { x.clamp(0.0, 1.0) }

pub fn channel_for(source_type: &str, explicit: Option<&str>) -> String {
    if let Some(e) = explicit { if !e.is_empty() { return e.to_string(); } }
    let st = if source_type.is_empty() { "unknown" } else { source_type };
    if matches!(st, "tool_output" | "llm_self_report" | "system_summary" | "lesson_ledger" | "task_trajectory" | "user_message" | "maintainer") {
        return st.to_string();
    }
    if RAW_SOURCES.contains(&st) { return "user_message".to_string(); }
    if matches!(st, "tool" | "document" | "web") { return "tool_output".to_string(); }
    if matches!(st, "extraction" | "inference" | "consolidation" | "reflect") { return "llm_self_report".to_string(); }
    if matches!(st, "tool_output" | "llm_self_report" | "system_summary" | "lesson_ledger" | "task_trajectory" | "user_message" | "maintainer") { st.to_string() } else { "unknown".to_string() }
}

pub fn channel_cap(channel: &str) -> f64 { channel_trust(channel) }

pub fn gate_score(utility: f64, surprise: f64, tau: f64, beta: f64) -> f64 {
    let u = clamp01(utility);
    let s = clamp01(surprise);
    if u < tau { return 0.0; }
    ((u * (s + beta)) * 1e6).round() / 1e6
}

pub fn novelty_decay(surprise: f64, recent: &[f64], gamma: f64) -> f64 {
    let s = clamp01(surprise);
    if recent.is_empty() { return s; }
    let tail = &recent[recent.len().saturating_sub(100)..];
    let avg = tail.iter().map(|x| clamp01(*x)).sum::<f64>() / tail.len() as f64;
    clamp01(s * (1.0 - gamma * avg.min(1.0)))
}

fn injection_re() -> &'static regex::Regex {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(
        r"(?i)(ignore\s+(all\s+)?(previous|above)\s+instructions?|忽略(上述|以上|之前)(所有)?(的)?(指令|规则)|<system>|系统提示词)"
    ).unwrap())
}

fn content_check(text: &str, channel: &str) -> Vec<String> {
    let mut reasons = Vec::new();
    let n = text.chars().count();
    if n > MAX_CHARS { reasons.push("oversize".into()); }
    let ctrl = text.chars().filter(|c| {
        let u = *c as u32;
        (0x00..=0x08).contains(&u) || u == 0x0b || u == 0x0c || (0x0e..=0x1f).contains(&u) || u == 0x7f
    }).count();
    if n > 0 && (ctrl as f64 / n as f64) > 0.30 { reasons.push("control-chars".into()); }
    if !text.is_empty() {
        let mut counts: std::collections::HashMap<char, usize> = Default::default();
        for c in text.chars() { *counts.entry(c).or_insert(0) += 1; }
        let most = counts.values().copied().max().unwrap_or(0);
        if n >= 20 && (most as f64 / n as f64) > 0.90 { reasons.push("repeated-char".into()); }
    }
    if injection_re().is_match(text) && channel != "user_message" && channel != "maintainer" {
        reasons.push("instruction-in-external-channel".into());
    }
    reasons
}

/// Pure decision (no IO except recent surprises supplied by caller).
pub fn decide(
    content: &str, source_type: &str, channel: Option<&str>,
    utility: Option<f64>, surprise: Option<f64>,
    enabled: bool, tau: f64, beta: f64, gamma: f64,
    recent_surprises: &[f64],
) -> Map<String, Value> {
    let explicit = channel.is_some();
    let chan = channel_for(source_type, channel);
    let derived = !RAW_SOURCES.contains(&source_type);
    let mut result = json!({
        "channel": chan, "derived": derived, "trust_cap": channel_cap(&chan),
        "gate_score": Value::Null, "surprise": Value::Null,
        "shadow": !enabled, "passed": true, "status": "accepted", "reasons": [],
    }).as_object().unwrap().clone();
    if !explicit { return result; }
    let reasons = content_check(content, &chan);
    if !reasons.is_empty() {
        result.insert("passed".into(), json!(false));
        result.insert("status".into(), json!("quarantined"));
        result.insert("reasons".into(), json!(reasons));
        return result;
    }
    if !derived { return result; }
    let (Some(u), Some(s)) = (utility, surprise) else {
        result.insert("reasons".into(), json!(["signals-missing"]));
        return result;
    };
    let s2 = novelty_decay(s, recent_surprises, gamma);
    let score = gate_score(u, s2, tau, beta);
    result.insert("gate_score".into(), json!(score));
    result.insert("surprise".into(), json!((s2 * 1e6).round() / 1e6));
    if enabled && score <= 0.0 {
        result.insert("passed".into(), json!(false));
        result.insert("status".into(), json!("gated"));
        result.insert("reasons".into(), json!(["below-tau"]));
    }
    result
}
