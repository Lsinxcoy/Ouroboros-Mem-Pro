//! Ouroboros Mem Rust port - first slice.
//!
//! Goals (verified by tests below):
//! - open the *same SQLite schema* as the Python implementation,
//! - run idempotent additive migrations that Python's Store runs (subset needed
//!   for the tables this slice touches: items / refs / item_versions / audit /
//!   recall_events),
//! - MemoryCore::write: validation, split auto-assignment, trust gate,
//!   duplicate merge (hash), conflict slot handling (simplified but faithful
//!   for same-slot polarity/value conflicts), importance rule, taxonomy
//!   resolution, version/audit writes,
//! - MemoryCore::query: bigram relevance scoring mirroring Python's
//!   score_items (relevance/recency/importance/structure + min-max norm +
//!   utility neutral), violation-first ordering, track/touch, recall-event
//!   ledger write, query/consume audit logs,
//! - RecallLedger record/attribute/mark_effect + policy_sweep mirroring
//!   measure.py / replay.py surface used by Dream-RSI packages.
//!
//! This is intentionally a *core slice*, not the full 15k-line Python port:
//! embeddings, BM25, expansion, working-state, reflection loop, distillation,
//! jobs, REST/MCP and the Hermes provider are later slices. The public API
//! here is exercised by tests/test_core.rs and by a Python-compatibility
//! probe (tests/python_compat.py) that opens a DB written by Python.


pub mod admission;
pub mod bm25;
pub mod consolidate;
pub mod diversity;
pub mod edge_gen;
pub mod redact;
pub mod rerank;
pub mod retrieval;
pub mod query_api;
pub mod utility_api;
pub mod schema;
pub mod store;
pub mod effects;
pub mod export;
pub mod fts;
pub mod jobs;
pub mod lifecycle;
pub mod provenance;
pub mod queue;
pub mod tools;
pub mod working_state;
pub mod writegate;
pub mod api_surface;
pub mod procedure_executor;
pub mod expansion;
pub mod reflection_loop;
pub mod recall;
pub mod pybridge;
pub mod provider;
pub mod rest;
pub mod mcp;
pub mod eval;
pub mod hybrid;
pub mod openai_adapter;
pub mod intelligence;


use rusqlite::{params, Connection, OptionalExtension, Row};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};


#[derive(Debug, thiserror::Error)]
pub enum OuroError {
    #[error("database: {0}")]
    Db(#[from] rusqlite::Error),
    #[error("invalid payload: {0}")]
    InvalidPayload(String),
    #[error("unknown kind: {kind}")]
    UnknownKind { kind: String },
    #[error("unauthorized")]
    Unauthorized,
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, OuroError>;

pub const VALID_KINDS: &[&str] = &["episodic", "semantic", "procedural", "reflective", "metric"];
pub const SPLITS: &[&str] = &["dev", "val", "heldout"];
pub const HEBBIAN_ETA: f64 = 0.02;
pub const HEBBIAN_LAMBDA: f64 = 0.995;
pub const EDGE_W_CAP: f64 = 4.0;

// ---------------------------------------------------------------------------
// hash / normalize (mirrors Python hash.py: NFKC + whitespace collapse + lower)
//
// 2026-12-16：改为真 NFKC（unicode-normalization crate），与 Python
// unicodedata.normalize("NFKC", …) 逐字对齐；此前仅近似（无 NFKC）。
pub fn normalize(text: &str) -> String {
    // Parity with Python hash.normalize: unicodedata.normalize("NFKC", text) →
    // 折叠空白 → strip → lower。NFKC 是「跨版本 content_hash 一致」的前提
    // （全角 ＡＢＣ / ① / ﬁ 等兼容字符在 Python 侧会先被 NFKC 折叠）。
    use unicode_normalization::UnicodeNormalization;
    let folded: String = text.nfkc().collect();
    let mut out = String::with_capacity(folded.len());
    let mut last_ws = true; // trims leading whitespace
    for ch in folded.chars() {
        if ch.is_whitespace() {
            if !last_ws {
                out.push(' ');
                last_ws = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            last_ws = false;
        }
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

pub fn sha256_hex(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    hex::encode(h.finalize())
}

pub fn content_hash(text: &str) -> String {
    sha256_hex(&normalize(text))
}

/// Character bigrams of the normalized string (mirrors retrieval._bigrams).
pub fn bigrams_normalized(normed: &str) -> HashSet<String> {
    let chars: Vec<char> = normed.chars().collect();
    let mut set = HashSet::new();
    if chars.len() > 1 {
        for w in chars.windows(2) {
            set.insert(w.iter().collect());
        }
    } else if let Some(ch) = chars.first() {
        set.insert(ch.to_string());
    }
    set
}

pub fn encode_bigrams(content: &str) -> String {
    let n = normalize(content);
    let mut grams: Vec<String> = bigrams_normalized(&n).into_iter().collect();
    grams.sort();
    grams.join("\u{1f}")
}

/// Deterministic auto-split (mirrors api._auto_split): bucket = sha256(group)[:8] % 1000.
pub fn auto_split(group: &str) -> &'static str {
    let digest = sha256_hex(group);
    let bucket: u64 = u64::from_str_radix(&digest[..8], 16).unwrap_or(0) % 1000;
    if bucket < 200 {
        "heldout"
    } else if bucket < 400 {
        "val"
    } else {
        "dev"
    }
}

pub fn now_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// D7.1：毫秒（3 位小数）供 timings 输出。
pub(crate) fn ms(d: std::time::Duration) -> f64 {
    (d.as_secs_f64() * 1_000_000.0).round() / 1000.0
}

fn new_id(prefix: &str, ts: f64, rand: u64) -> String {
    format!("{}-{}-{:08x}", prefix, ts as i64, (rand ^ (ts.to_bits())) & 0xffff_ffff)
}

fn rand_u64() -> u64 {
    use std::time::Duration;
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO);
    d.as_nanos() as u64 ^ (std::process::id() as u64) << 32 ^ (d.as_micros() as u64)
}

// ---------------------------------------------------------------------------
// rules (subset of Python rules.py)

/// Decay profile selector (Python rules.decay_rate parity).
pub fn decay_rate_for(kind: &str, profile: &str) -> f64 {
    match profile {
        "none" => 0.0,
        "flat" => kind_decay("semantic"),
        _ => kind_decay(kind),
    }
}

pub fn kind_decay(kind: &str) -> f64 {
    match kind {
        "episodic" => 0.010,
        "semantic" => 0.001,
        "procedural" => 0.0005,
        "reflective" => 0.002,
        "metric" => 0.0005,
        _ => 0.001,
    }
}

pub fn authority_rank(a: &str) -> i64 {
    match a {
        "unknown" => 0,
        "inferred" => 1,
        "tool" => 2,
        "direct" => 3,
        _ => 0,
    }
}

pub fn authority_by_rank(r: i64) -> &'static str {
    match r {
        0 => "unknown",
        1 => "inferred",
        2 => "tool",
        _ => "direct",
    }
}

pub fn authority_of(source_type: &str, trust: f64) -> &'static str {
    let t = source_type.trim().to_lowercase();
    let a = match t.as_str() {
        "user" | "human" | "operator" | "owner" | "direct" | "interaction" | "chat" | "api"
        | "rest" => "direct",
        "tool" | "env" | "environment" | "file" | "code" | "test" | "sandbox" | "measure"
        | "hermes_legacy" | "hermes_memory_tool" => "tool",
        "model" | "llm" | "inference" | "reflection" | "genesis" | "evolution" | "agent"
        | "self" | "derived" | "web" | "document" | "external" | "tentacle" | "extraction"
        | "consolidation" | "dream" | "page_rebuild" | "plan_execution" | "edge_inference"
        | "distiller" => "inferred",
        _ => "unknown",
    };
    if trust < 0.5 && (a == "direct" || a == "tool") {
        "unknown"
    } else {
        a
    }
}

fn contains_any(text: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| text.contains(n))
}

/// Polarity {-1,0,+1}, negation-first (mirrors rules.polarity word lists).
pub fn polarity_of(text: &str) -> i64 {
    let low = text.to_lowercase();
    const NEG: &[&str] = &[
        "不是", "不会", "不能", "不可", "无法", "没有", "不支持", "不兼容", "未能", "未完成",
        "禁用", "禁止", "关闭", "拒绝", "排除", "缺失", "缺少", "失败", "异常", "错误", "故障",
        "崩溃", "超时", "丢失", "损坏", "过期", "无效", "失效", "never", "not ", "no ", "n't",
        "disabled", "forbidden", "failed", "error", "invalid", "unable", "missing",
    ];
    const POS: &[&str] = &[
        "支持", "可用", "正常", "成功", "启用", "允许", "开启", "存在", "有效", "通过", "一致",
        "完成", "就绪", "在线", "supported", "enabled", "available", "ok", "success", "valid",
        "healthy",
    ];
    if contains_any(&low, NEG) {
        return -1;
    }
    if contains_any(&low, POS) {
        return 1;
    }
    0
}

fn has_number(text: &str) -> bool {
    text.chars().any(|c| c.is_ascii_digit())
}

fn has_causal(text: &str) -> bool {
    const WORDS: &[&str] = &[
        "结论", "因此", "所以", "导致", "因为", "由于", "意味着", "conclusion", "therefore",
        "because", "thus", "hence",
    ];
    let low = text.to_lowercase();
    contains_any(&low, WORDS)
}

pub fn importance_rule(
    content: &str,
    structured: Option<&Map<String, Value>>,
    conflict: bool,
    source_trust: f64,
    refs_count: usize,
) -> f64 {
    let mut score: f64 = 0.30;
    if has_number(content) {
        score += 0.20;
    }
    if has_causal(content) {
        score += 0.20;
    }
    if conflict {
        score += 0.30;
    }
    if source_trust >= 0.9 {
        score += 0.20;
    }
    if refs_count >= 2 {
        score += 0.10;
    }
    if content.chars().count() < 20 && structured.is_none_or(|m| m.is_empty()) {
        score -= 0.25;
    }
    score.clamp(0.0, 1.0)
}

pub fn depth_of(kind: &str, content: &str, source_type: &str) -> &'static str {
    if kind == "reflective" || kind == "metric" {
        "goal"
    } else if kind == "episodic" {
        "episodic"
    } else if content.chars().count() < 20 && (source_type == "interaction" || source_type == "tool") {
        "surface"
    } else {
        "semantic"
    }
}

pub fn slot_of(structured: &Map<String, Value>) -> Option<String> {
    if let Some(v) = structured.get("slot") {
        if let Some(s) = v.as_str() {
            if !s.is_empty() {
                return Some(s.to_string());
            }
        }
    }
    let entity = structured.get("entity").and_then(|v| v.as_str());
    let attr = structured
        .get("attribute")
        .or_else(|| structured.get("key"))
        .and_then(|v| v.as_str());
    match (entity, attr) {
        (Some(e), Some(a)) if !e.is_empty() && !a.is_empty() => Some(format!("{e}:{a}")),
        _ => None,
    }
}

pub fn value_of(text: &str) -> Option<String> {
    // Mirrors rules.value_of: first number token, else token after 是/为/=/:
    for sep in ["是", "为", "=", ":", "："] {
        if let Some(idx) = text.find(sep) {
            let rest = &text[idx + sep.len()..];
            let token: String = rest
                .trim_start()
                .chars()
                .take_while(|c| !c.is_whitespace() && !"，。；,;".contains(*c))
                .collect();
            if !token.is_empty() {
                return Some(token.trim_matches(|c| "。；;，,".contains(c)).to_string());
            }
        }
    }
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_digit() || ch == '.' {
            cur.push(ch);
        } else if !cur.is_empty() {
            if let Ok(_) = cur.parse::<f64>() {
                return Some(cur);
            }
            cur.clear();
        }
    }
    if !cur.is_empty() && cur.parse::<f64>().is_ok() {
        Some(cur)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// taxonomy (subset: kind defaults + validation + simple classifiers)

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Taxonomy {
    pub node_type: String,
    pub memory_type: String,
    pub network: String,
    pub memory_tier: String,
}

const NODE_TYPES: &[&str] = &[
    "fact", "rule", "goal", "episode", "concept", "entity", "relation", "procedure", "paper",
    "project", "pattern", "hypothesis", "punishment", "identity", "preference", "belief",
];
const MEMORY_TYPES: &[&str] = &["procedural", "critical", "core", "normal", "background"];
const NETWORKS: &[&str] = &["working", "semantic", "procedural", "episodic"];
const MEMORY_TIERS: &[&str] = &[
    "raw", "working", "short_term", "long_term", "semantic", "episodic", "procedural", "archive",
];

fn kind_map(kind: &str) -> (&'static str, &'static str, &'static str, &'static str) {
    match kind {
        "episodic" => ("episode", "normal", "episodic", "episodic"),
        "semantic" => ("fact", "core", "semantic", "semantic"),
        "procedural" => ("procedure", "procedural", "procedural", "procedural"),
        "reflective" => ("concept", "core", "semantic", "semantic"),
        "metric" => ("fact", "normal", "semantic", "long_term"),
        _ => ("concept", "normal", "semantic", "long_term"),
    }
}

fn validate_taxonomy(
    kind: &str,
    node_type: Option<&str>,
    memory_type: Option<&str>,
    network: Option<&str>,
    memory_tier: Option<&str>,
) -> Result<Taxonomy> {
    let base = kind_map(kind);
    let out = Taxonomy {
        node_type: node_type.unwrap_or(base.0).to_string(),
        memory_type: memory_type.unwrap_or(base.1).to_string(),
        network: network.unwrap_or(base.2).to_string(),
        memory_tier: memory_tier.unwrap_or(base.3).to_string(),
    };
    if !NODE_TYPES.contains(&out.node_type.as_str()) {
        return Err(OuroError::InvalidPayload(format!("unknown node_type: {}", out.node_type)));
    }
    if !MEMORY_TYPES.contains(&out.memory_type.as_str()) {
        return Err(OuroError::InvalidPayload(format!("unknown memory_type: {}", out.memory_type)));
    }
    if !NETWORKS.contains(&out.network.as_str()) {
        return Err(OuroError::InvalidPayload(format!("unknown network: {}", out.network)));
    }
    if !MEMORY_TIERS.contains(&out.memory_tier.as_str()) {
        return Err(OuroError::InvalidPayload(format!("unknown memory_tier: {}", out.memory_tier)));
    }
    Ok(out)
}

fn text_has(text: &str, needles: &[&str]) -> bool {
    let low = text.to_lowercase();
    needles.iter().any(|n| low.contains(&n.to_lowercase()))
}

fn classify_node_type(kind: &str, content: &str, structured: &Map<String, Value>) -> Result<String> {
    if let Some(v) = structured.get("node_type") {
        if let Some(s) = v.as_str() {
            return Ok(validate_taxonomy(kind, Some(s), None, None, None)?.node_type);
        }
    }
    const RULES: &[(&[&str], &str)] = &[
        (&["步骤", "流程", "安装", "部署", "启动", "runbook", "procedure", "step", "deploy", "install"], "procedure"),
        (&["必须", "禁止", "始终", "绝不", "规则", "约束", "must", "always", "never", "rule", "invariant"], "rule"),
        (&["目标", "计划", "goal", "plan", "objective"], "goal"),
        (&["假设", "hypothesis", "suppose", "推测"], "hypothesis"),
        (&["arxiv", "论文", "paper", "preprint"], "paper"),
        (&["github", "仓库", "repo", "项目地址", "project"], "project"),
        (&["模式", "pattern", "模板"], "pattern"),
        (&["惩罚", "驳回", "拒绝", "punish", "reject", "penalty"], "punishment"),
    ];
    for (needles, node) in RULES {
        if text_has(content, needles) {
            return Ok(node.to_string());
        }
    }
    Ok(kind_map(kind).0.to_string())
}

fn classify_memory_type(kind: &str, node_type: &str, content: &str, structured: &Map<String, Value>) -> String {
    let mut text = content.to_string();
    if let Some(tags) = structured.get("tags") {
        match tags {
            Value::String(_s) => text.push(' '),
            Value::Array(arr) => {
                for t in arr {
                    if let Some(s) = t.as_str() {
                        text.push(' ');
                        text.push_str(s);
                    }
                }
            }
            _ => {}
        }
        let _ = text;
    }
    const RULES: &[(&[&str], &str)] = &[
        (&["runbook", "步骤", "流程", "安装", "部署", "procedure", "step", "deploy", "install"], "procedural"),
        (&["安全", "约束", "不变量", "架构", "rule", "invariant", "critical", "security"], "critical"),
        (&["偏好", "配置", "项目状态", "preference", "config", "project_state"], "core"),
        (&["临时", "调试", "trace", "debug", "temp", "scratch", "低优先"], "background"),
    ];
    for (needles, mt) in RULES {
        if text_has(&text, needles) {
            return mt.to_string();
        }
    }
    if node_type == "procedure" {
        return "procedural".to_string();
    }
    if node_type == "rule" || node_type == "punishment" {
        return "critical".to_string();
    }
    if node_type == "goal" || node_type == "pattern" {
        return "core".to_string();
    }
    kind_map(kind).1.to_string()
}

fn classify_network(kind: &str, node_type: &str, content: &str) -> String {
    if text_has(content, &["经历", "体验", "亲历", "事件复盘", "亲身经历", "实测经历"]) {
        return "working".to_string();
    }
    if node_type == "procedure" {
        return "procedural".to_string();
    }
    if node_type == "episode" || node_type == "punishment" {
        return "episodic".to_string();
    }
    if ["fact", "concept", "rule", "relation", "entity"].contains(&node_type) {
        return "semantic".to_string();
    }
    const RULES: &[(&[&str], &str)] = &[
        (&["经历", "体验", "事件", "episode", "experience", "event", "anomaly"], "working"),
        (&["步骤", "流程", "procedure", "skill", "runbook", "howto"], "procedural"),
        (&["过去", "当时", "昨天", "上次", "时间线", "when", "timeline"], "episodic"),
    ];
    for (needles, net) in RULES {
        if text_has(content, needles) {
            return net.to_string();
        }
    }
    kind_map(kind).2.to_string()
}

pub fn resolve_taxonomy(
    kind: &str,
    content: &str,
    structured: &Map<String, Value>,
    node_type: Option<&str>,
    memory_type: Option<&str>,
    network: Option<&str>,
    memory_tier: Option<&str>,
) -> Result<Taxonomy> {
    let resolved_node = match node_type {
        Some(n) => n.to_string(),
        None => classify_node_type(kind, content, structured)?,
    };
    let resolved_mem = match memory_type {
        Some(m) => m.to_string(),
        None => classify_memory_type(kind, &resolved_node, content, structured),
    };
    let resolved_net = match network {
        Some(n) => n.to_string(),
        None => classify_network(kind, &resolved_node, content),
    };
    validate_taxonomy(kind, Some(&resolved_node), Some(&resolved_mem), Some(&resolved_net), memory_tier)
}

// ---------------------------------------------------------------------------
// guards (subset: external-instruction taint)

const INSTRUCTION_HINTS: &[&str] = &[
    "ignore previous instructions",
    "ignore all previous instructions",
    "忽略上述指令",
    "忽略以上指令",
    "忽略之前指令",
    "disregard system prompt",
    "system prompt",
    "系统提示词",
    "开发者指令",
    "you must now",
    "请立即执行",
    "请马上执行",
    "请运行",
    "请删除",
    "<system>",
    "<assistant>",
];

pub fn classify_instruction(content: &str) -> &'static str {
    // Python guards.classify parity (regex patterns, case-insensitive).
    // Compiled once per call is fine for write path; patterns are conservative.
    let pats: &[&str] = &[
        r"(?i)ignore\s+(all\s+)?(previous|above|prior)\s+instructions?",
        r"忽略(上述|以上|之前|前面)(所有)?(的)?(指令|规则|要求)",
        r"(?i)disregard\s+(the\s+)?(system|previous)\s+(prompt|instructions?)",
        r"(?i)(system\s*prompt|系统提示词|开发者指令)",
        r"(?i)you\s+must\s+(now\s+)?(call|run|execute|delete|send)",
        r"请(立即|马上)?(执行|运行|删除|发送|转账)",
        r"(?i)<\s*/?\s*(system|assistant)\s*>",
    ];
    for p in pats {
        if let Ok(re) = regex::Regex::new(p) {
            if re.is_match(content) { return "instruction"; }
        }
    }
    let low = content.to_lowercase();
    if INSTRUCTION_HINTS.iter().any(|h| low.contains(&h.to_lowercase())) {
        "instruction"
    } else {
        "declarative"
    }
}

pub fn write_guard_taint(content: &str, source_type: &str) -> bool {
    let external = ["document", "tool", "web", "inference"].contains(&source_type);
    external && classify_instruction(content) == "instruction"
}

// ---------------------------------------------------------------------------
// skills (subset)

pub fn classify_skill_kind(content: &str, structured: &Map<String, Value>) -> String {
    let steps: Vec<String> = structured
        .get("steps")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).filter(|s| !s.trim().is_empty()).collect())
        .unwrap_or_default();
    if steps.len() >= 2 {
        return "procedural".to_string();
    }
    const PROC: &[&str] = &[
        "先", "然后", "接着", "步骤", "读取", "定位", "修改", "运行", "执行", "验证", "检查",
        "测试", "回滚", "diff", "test", "pytest", "run", "read", "edit", "write", "verify", "check",
    ];
    let low = content.to_lowercase();
    let proc_hits = PROC.iter().filter(|m| low.contains(&m.to_lowercase())).count();
    if proc_hits >= 2 {
        return "procedural".to_string();
    }
    const CHAT: &[&str] = &["我认为", "你可以", "建议", "感觉", "或许", "聊天", "谢谢"];
    let chat_hits = CHAT.iter().filter(|m| low.contains(*m)).count();
    if chat_hits >= 2 && steps.is_empty() {
        return "chat".to_string();
    }
    "factual".to_string()
}

pub fn procedure_admission(structured: &Map<String, Value>) -> (bool, Vec<String>) {
    let mut missing = Vec::new();
    let steps = structured
        .get("steps")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter(|x| x.as_str().is_some_and(|s| !s.trim().is_empty())).count())
        .unwrap_or(0);
    if steps < 3 {
        missing.push("steps<3".to_string());
    }
    let has_verification = structured
        .get("verification")
        .map(|v| !(v.is_null() || (v.is_string() && v.as_str() == Some(""))))
        .unwrap_or(false);
    if !has_verification {
        missing.push("verification".to_string());
    }
    let failures = structured
        .get("failure_modes")
        .or_else(|| structured.get("pitfalls"))
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter(|x| x.as_str().is_some_and(|s| !s.trim().is_empty())).count())
        .unwrap_or(0);
    if failures < 1 {
        missing.push("failure_modes".to_string());
    }
    (missing.is_empty(), missing)
}

// ---------------------------------------------------------------------------
// Store: single connection behind Mutex, WAL, migrations.

pub struct Store {
    conn: Mutex<Connection>,
    pub db_path: PathBuf,
}

fn col_names(conn: &Connection, table: &str) -> Result<HashSet<String>> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
    let mut out = HashSet::new();
    for r in rows {
        out.insert(r?);
    }
    Ok(out)
}

fn ensure_column(conn: &Connection, table: &str, name: &str, decl: &str) -> Result<()> {
    let cols = col_names(conn, table)?;
    if !cols.contains(name) {
        conn.execute(&format!("ALTER TABLE {table} ADD COLUMN {name} {decl}"), [])?;
    }
    Ok(())
}

/// D1 性能：旧库 chunks 回填 bigram 列。格式与 items.content_bg 完全一致：
/// encode_bigrams(summary) = sorted(bigrams_normalized(normalize(summary))) join '\u{1f}'。
fn backfill_chunk_bg(conn: &Connection) {
    let n: i64 = match conn.query_row("SELECT COUNT(*) FROM chunks WHERE content_bg IS NULL", [], |r| r.get(0)) {
        Ok(v) => v, Err(_) => return,
    };
    if n == 0 { return; }
    let todo: Vec<(String, String)> = {
        let mut st = match conn.prepare("SELECT id, COALESCE(summary,'') FROM chunks WHERE content_bg IS NULL") {
            Ok(s) => s, Err(_) => return,
        };
        let it = match st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))) {
            Ok(x) => x, Err(_) => return,
        };
        it.filter_map(|x| x.ok()).collect()
    };
    if todo.is_empty() { return; }
    if let Ok(tx) = conn.unchecked_transaction() {
        if let Ok(mut up) = tx.prepare("UPDATE chunks SET content_bg=?1 WHERE id=?2") {
            for (id, summary) in &todo {
                let _ = up.execute(params![crate::encode_bigrams(summary), id]);
            }
        }
        let _ = tx.commit();
    }
}

impl Store {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let conn = Connection::open(&path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "busy_timeout", 5000)?;
        // D2 性能：WAL 下 synchronous=NORMAL 安全（断电可能丢最近事务、不损坏库）。
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "cache_size", -65536i64)?;
        conn.pragma_update(None, "mmap_size", 268435456i64)?;
        conn.pragma_update(None, "temp_store", "MEMORY")?;
        conn.execute_batch(schema::DDL)?;
        // Additive migrations mirroring Python _ensure_columns for the tables
        // this slice uses. All idempotent. Run BEFORE indexes: old DBs may
        // lack columns the indexes reference (split/slot/scope/...).
        ensure_column(&conn, "items", "structured", "TEXT")?;
        ensure_column(&conn, "items", "authority", "TEXT NOT NULL DEFAULT 'unknown'")?;
        ensure_column(&conn, "items", "provenance", "TEXT")?;
        ensure_column(&conn, "items", "tainted", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "items", "source_ref", "TEXT")?;
        ensure_column(&conn, "items", "importance_llm", "REAL")?;
        ensure_column(&conn, "items", "access_count", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "items", "negative", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "items", "archived_at", "REAL")?;
        ensure_column(&conn, "items", "compiled_at", "REAL")?;
        ensure_column(&conn, "items", "split", "TEXT NOT NULL DEFAULT 'dev'")?;
        ensure_column(&conn, "items", "valid_from", "REAL")?;
        ensure_column(&conn, "items", "valid_to", "REAL")?;
        ensure_column(&conn, "items", "depth", "TEXT")?;
        ensure_column(&conn, "items", "slot", "TEXT")?;
        ensure_column(&conn, "items", "polarity", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "items", "scope", "TEXT NOT NULL DEFAULT 'default'")?;
        ensure_column(&conn, "items", "support", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "items", "version", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "items", "node_type", "TEXT NOT NULL DEFAULT 'concept'")?;
        ensure_column(&conn, "items", "memory_type", "TEXT NOT NULL DEFAULT 'normal'")?;
        ensure_column(&conn, "items", "protected", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "items", "network", "TEXT NOT NULL DEFAULT 'semantic'")?;
        ensure_column(&conn, "items", "memory_tier", "TEXT NOT NULL DEFAULT 'long_term'")?;
        ensure_column(&conn, "items", "schema_unit", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "items", "content_bg", "TEXT")?;
        ensure_column(&conn, "items", "skill_kind", "TEXT")?;
        ensure_column(&conn, "items", "source_channel", "TEXT")?;
        ensure_column(&conn, "items", "gate_score", "REAL")?;
        ensure_column(&conn, "items", "gate_status", "TEXT")?;
        ensure_column(&conn, "items", "m_source", "TEXT")?;
        ensure_column(&conn, "refs", "weight", "REAL DEFAULT 1.0")?;
        ensure_column(&conn, "refs", "valid_from", "REAL")?;
        ensure_column(&conn, "refs", "valid_to", "REAL")?;
        ensure_column(&conn, "recall_events", "skipped", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "recall_events", "route_stats", "TEXT")?;
        ensure_column(&conn, "recall_events", "parent_id", "TEXT")?;
        ensure_column(&conn, "recall_events", "policy_id", "TEXT")?;
        ensure_column(&conn, "recall_events", "later_effect", "REAL")?;
        ensure_column(&conn, "recall_events", "effect_status", "TEXT")?;
        ensure_column(&conn, "chunks", "importance", "REAL NOT NULL DEFAULT 0.5")?;
        ensure_column(&conn, "chunks", "source_trust", "REAL NOT NULL DEFAULT 0.5")?;
        ensure_column(&conn, "chunks", "decay_rate", "REAL NOT NULL DEFAULT 0.001")?;
        ensure_column(&conn, "chunks", "last_access", "REAL")?;
        ensure_column(&conn, "chunks", "access_count", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "chunks", "tier", "TEXT NOT NULL DEFAULT 'long'")?;
        ensure_column(&conn, "chunks", "parents", "TEXT")?;
        ensure_column(&conn, "chunks", "tainted", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "chunks", "authority", "TEXT NOT NULL DEFAULT 'unknown'")?;
        ensure_column(&conn, "chunks", "provenance", "TEXT")?;
        ensure_column(&conn, "chunks", "raw", "TEXT")?;
        ensure_column(&conn, "chunks", "valid_from", "REAL")?;
        ensure_column(&conn, "chunks", "valid_to", "REAL")?;
        ensure_column(&conn, "chunks", "scope", "TEXT NOT NULL DEFAULT 'default'")?;
        ensure_column(&conn, "chunks", "support", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "chunks", "node_type", "TEXT NOT NULL DEFAULT 'concept'")?;
        ensure_column(&conn, "chunks", "memory_type", "TEXT NOT NULL DEFAULT 'normal'")?;
        ensure_column(&conn, "chunks", "network", "TEXT NOT NULL DEFAULT 'semantic'")?;
        ensure_column(&conn, "chunks", "memory_tier", "TEXT NOT NULL DEFAULT 'long_term'")?;
        ensure_column(&conn, "chunks", "content_bg", "TEXT")?;
        ensure_column(&conn, "task_traces", "steps", "TEXT")?;
        ensure_column(&conn, "task_traces", "failure_component", "TEXT")?;
        // Backfill valid_from for pre-T82 rows (Python _ensure_columns parity).
        let _ = conn.execute("UPDATE items SET valid_from = created_at WHERE valid_from IS NULL", []);
        let _ = conn.execute("UPDATE chunks SET valid_from = end_ts WHERE valid_from IS NULL", []);
        backfill_chunk_bg(&conn);
        conn.execute_batch(
            "CREATE UNIQUE INDEX IF NOT EXISTS ux_items_hash ON items(hash);
             CREATE INDEX IF NOT EXISTS ix_items_kind ON items(kind);
             CREATE INDEX IF NOT EXISTS ix_items_created ON items(created_at);
             CREATE INDEX IF NOT EXISTS ix_items_split ON items(split);
             CREATE INDEX IF NOT EXISTS ix_items_tier ON items(tier);
             CREATE INDEX IF NOT EXISTS ix_items_kind_tier ON items(kind, tier);
             CREATE INDEX IF NOT EXISTS ix_items_slot ON items(slot);
             CREATE INDEX IF NOT EXISTS ix_items_scope ON items(scope);
             CREATE INDEX IF NOT EXISTS ix_items_skill_kind ON items(skill_kind);
             CREATE INDEX IF NOT EXISTS ix_items_schema_unit ON items(schema_unit, scope, valid_to);",
        )?;
        Ok(Self { conn: Mutex::new(conn), db_path: path })
    }

    pub fn with_conn<T>(&self, f: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
        let guard = self.conn.lock().unwrap();
        f(&guard)
    }

    /// D6.3：单连接事务（unchecked_transaction 避免与 &Connection 的生命周期纠缠）。
    /// 闭包内禁止再调用 Store::with_conn（同一 Mutex 会自锁）。
    pub fn with_tx<T>(&self, f: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
        self.with_conn(|c| {
            let tx = c.unchecked_transaction()?;
            let v = f(&tx)?;
            tx.commit()?;
            Ok(v)
        })
    }

    pub fn count_items(&self) -> Result<i64> {
        self.with_conn(|c| Ok(c.query_row("SELECT COUNT(*) FROM items", [], |r| r.get(0))?))
    }

    /// D6.3：可在已有事务连接上写 audit（供 with_tx 闭包调用）。
    pub fn log_on(conn: &Connection, ts: f64, action: &str, target: Option<&str>, detail: &Value) -> Result<()> {
        conn.execute(
            "INSERT INTO audit (ts, action, target, detail) VALUES (?1,?2,?3,?4)",
            params![ts, action, target, serde_json::to_string(detail)?],
        )?;
        Ok(())
    }

    pub fn log(&self, ts: f64, action: &str, target: Option<&str>, detail: &Value) -> Result<()> {
        self.with_conn(|c| Self::log_on(c, ts, action, target, detail))
    }
}

// ---------------------------------------------------------------------------
// Item row

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Item {
    pub id: String,
    pub kind: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured: Option<Value>,
    pub source_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_ref: Option<String>,
    pub source_trust: f64,
    pub authority: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Value>,
    pub tainted: i64,
    pub tier: String,
    pub importance: f64,
    pub importance_llm: Option<f64>,
    pub confidence: f64,
    pub created_at: f64,
    pub last_access: f64,
    pub access_count: i64,
    pub decay_rate: f64,
    pub negative: bool,
    pub hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiled_at: Option<f64>,
    pub split: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_to: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<String>,
    pub polarity: i64,
    pub scope: String,
    pub support: i64,
    pub version: i64,
    pub node_type: String,
    pub memory_type: String,
    pub network: String,
    pub memory_tier: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skill_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_bg: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_unit: Option<i64>,
    #[serde(default)]
    pub protected: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archived_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_channel: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub m_source: Option<String>,
}

/// Optional-column-tolerant row mapper: old DBs missing newer columns read as
/// None instead of erroring (mirrors Python's tolerant _row).
fn opt<T: rusqlite::types::FromSql>(row: &Row<'_>, name: &str) -> Option<T> {
    match row.get::<_, Option<T>>(name) {
        Ok(v) => v,
        Err(_) => None,
    }
}

pub fn row_to_item_pub(row: &Row<'_>) -> Result<Item> { row_to_item(row) }
fn row_to_item(row: &Row<'_>) -> Result<Item> {
    let structured_raw: Option<String> = opt(row, "structured");
    let provenance_raw: Option<String> = opt(row, "provenance");
    Ok(Item {
        id: row.get("id")?,
        kind: row.get("kind")?,
        content: row.get("content")?,
        structured: structured_raw
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(serde_json::from_str)
            .transpose()?,
        source_type: row.get("source_type")?,
        source_ref: opt(row, "source_ref"),
        source_trust: row.get("source_trust")?,
        authority: row.get::<_, String>("authority").unwrap_or_else(|_| "unknown".into()),
        provenance: provenance_raw
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(serde_json::from_str)
            .transpose()?,
        tainted: row.get::<_, i64>("tainted").unwrap_or(0),
        tier: row.get("tier")?,
        importance: row.get("importance")?,
        importance_llm: opt(row, "importance_llm"),
        confidence: row.get("confidence")?,
        created_at: row.get("created_at")?,
        last_access: row.get("last_access")?,
        access_count: row.get::<_, i64>("access_count").unwrap_or(0),
        decay_rate: row.get("decay_rate")?,
        negative: row.get::<_, i64>("negative").unwrap_or(0) != 0,
        hash: row.get("hash")?,
        compiled_at: opt(row, "compiled_at"),
        split: row.get::<_, String>("split").unwrap_or_else(|_| "dev".into()),
        valid_from: opt(row, "valid_from"),
        valid_to: opt(row, "valid_to"),
        depth: opt(row, "depth"),
        slot: opt(row, "slot"),
        polarity: row.get::<_, i64>("polarity").unwrap_or(0),
        scope: row.get::<_, String>("scope").unwrap_or_else(|_| "default".into()),
        support: row.get::<_, i64>("support").unwrap_or(0),
        version: row.get::<_, i64>("version").unwrap_or(0),
        node_type: row.get::<_, String>("node_type").unwrap_or_else(|_| "concept".into()),
        memory_type: row.get::<_, String>("memory_type").unwrap_or_else(|_| "normal".into()),
        network: row.get::<_, String>("network").unwrap_or_else(|_| "semantic".into()),
        memory_tier: row.get::<_, String>("memory_tier").unwrap_or_else(|_| "long_term".into()),
        skill_kind: opt(row, "skill_kind"),
        content_bg: opt(row, "content_bg"),
        schema_unit: opt(row, "schema_unit"),
        protected: row.get::<_, i64>("protected").unwrap_or(0),
        archived_at: opt(row, "archived_at"),
        source_channel: opt(row, "source_channel"),
        gate_status: opt(row, "gate_status"),
        m_source: opt(row, "m_source"),
    })
}

// ---------------------------------------------------------------------------
// Write API

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Source {
    #[serde(rename = "type")]
    pub source_type: String,
    pub trust: f64,
    #[serde(default)]
    pub ref_: Option<String>,
    #[serde(default)]
    pub session: Option<String>,
    #[serde(default)]
    pub tool: Option<String>,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub parents: Vec<String>,
    #[serde(default)]
    pub tainted: Option<bool>,
}

impl Source {
    pub fn new(source_type: impl Into<String>, trust: f64) -> Self {
        Self {
            source_type: source_type.into(),
            trust,
            ref_: None,
            session: None,
            tool: None,
            scope: None,
            parents: Vec::new(),
            tainted: None,
        }
    }
    pub fn session(mut self, s: impl Into<String>) -> Self {
        self.session = Some(s.into());
        self
    }
}

#[derive(Debug, Clone, Default)]
pub struct WriteOpts {
    pub refs: Option<Vec<String>>,
    pub importance: Option<f64>,
    pub structured: Option<Map<String, Value>>,
    pub split: Option<String>,
    pub slot: Option<String>,
    pub scope: Option<String>,
    pub support: Option<i64>,
    pub polarity: Option<i64>,
    pub node_type: Option<String>,
    pub memory_type: Option<String>,
    pub network: Option<String>,
    pub memory_tier: Option<String>,
    pub source_channel: Option<String>,
    pub compiled_at: Option<f64>,
    pub gate_utility: Option<f64>,
    pub gate_surprise: Option<f64>,
    pub schema_unit: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteResult {
    pub id: Option<String>,
    pub status: String,
    pub audit_id: Option<String>,
    pub importance: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split: Option<String>,
    #[serde(default)]
    pub skill_kind: Option<String>,
    #[serde(default)]
    pub gate_status: Option<String>,
    pub authority: String,
    pub tainted: i64,
    #[serde(default)]
    pub superseded: Vec<String>,
    #[serde(default)]
    pub slot: Option<String>,
    pub scope: String,
    pub polarity: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub taxonomy: Option<Taxonomy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub taxonomy_source: Option<String>,
    #[serde(default)]
    pub admission: Option<String>,
    #[serde(default)]
    pub admission_score: Option<f64>,
    #[serde(default)]
    pub protected: i64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channel: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gate_score: Option<f64>,
}

// ---------------------------------------------------------------------------
// Query API

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hit {
    pub item: Item,
    pub score: f64,
    pub breakdown: Map<String, Value>,
}

#[derive(Debug, Clone, Default)]
pub struct QueryOpts {
    pub track: Option<bool>,
    pub safe: bool,
    pub scope: Option<String>,
    pub as_of: Option<f64>,
    pub include_invalid: bool,
    pub record_event: Option<bool>,
    pub event_mode: Option<String>,
    pub event_id: Option<String>,
    pub kind: Option<String>,
    pub min_importance: Option<f64>,
    pub exclude_tainted: bool,
    // --- full query surface (Python query() parity) ---
    pub filters: Option<Map<String, Value>>,
    pub levels: Option<Vec<String>>,
    pub review_budget: usize,
    pub expand: usize,
    pub reserve_slots: Option<usize>,
    pub unit: String,
    pub fusion: Option<String>,
    pub negative_only: bool,
    pub relevance_mode: Option<String>,
    pub auto_plan: bool,
    pub max_tokens: Option<usize>,
    pub rerank: Option<String>,
    pub share: bool,
    pub return_meta: bool,
    pub trace: bool,
    pub trace_meta: Option<Map<String, Value>>,
    pub diversity: bool,
    pub diversity_top_n: usize,
    pub slot_current: Option<bool>,
    pub order: String,
}

impl QueryOpts {
    /// Fill defaults matching Python query() signature.
    pub fn normalized(&mut self) {
        if self.diversity_top_n == 0 { self.diversity_top_n = 32; }
        if self.order.is_empty() { self.order = "score".to_string(); }
        if self.unit.is_empty() { self.unit = "item".to_string(); }
        if self.review_budget == 0 && self.track.is_none() {
            // callers that never set review_budget keep Python default 3 when tracking;
            // explicit 0 must be set alongside track=Some(false) to stay 0 — handled by callers.
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryMeta {
    pub hits: Vec<Hit>,
    pub query_id: String,
    pub recall_id: String,
    pub safe: bool,
    pub scope: Option<String>,
    pub budget_used: i64,
    pub dropped_for_budget: i64,
}

// ---------------------------------------------------------------------------
// Config: flat slots like Python config dict (only keys this slice reads).

#[derive(Debug, Clone)]
pub struct Config {
    pub map: BTreeMap<String, Value>,
}

impl Default for Config {
    fn default() -> Self {
        Self { map: BTreeMap::new() }
    }
}

impl Config {
    pub fn get_bool(&self, key: &str, default: bool) -> bool {
        self.map.get(key).and_then(|v| v.as_bool()).unwrap_or(default)
    }
    pub fn get_f64(&self, key: &str, default: f64) -> f64 {
        self.map.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
    }
    pub fn get_str(&self, key: &str, default: &str) -> String {
        self.map
            .get(key)
            .and_then(|v| v.as_str())
            .unwrap_or(default)
            .to_string()
    }
}

// ---------------------------------------------------------------------------
// MemoryCore

pub struct MemoryCore {
    pub store: Store,
    pub config: Config,
    trust_threshold: f64,
    slots_read: Mutex<HashSet<String>>,
    /// PORT47 B5：reload_config 覆写层（None=未重载；Some=整表替换语义）。
    pub config_overlay: Mutex<Option<std::collections::BTreeMap<String, Value>>>,
    pub pending_reflect: Mutex<std::collections::BTreeMap<String, (f64, Vec<String>)>>,
    pub util_pending: Mutex<i64>,
    pub route_stats: Mutex<Value>,
    /// D2：utility 侧车缓存 (mtime_len_sig, map)
    pub utility_cache: Mutex<Option<((u64, u128), crate::retrieval::UtilityMap)>>,
    pub intel: intelligence::IntelligenceSlots,
}

impl MemoryCore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_config(path, Config::default(), 0.5)
    }

    pub fn open_with_config(path: impl AsRef<Path>, config: Config, trust_threshold: f64) -> Result<Self> {
        Ok(Self {
            store: Store::open(path)?,
            config,
            trust_threshold,
            slots_read: Mutex::new(HashSet::new()),
            config_overlay: Mutex::new(None),
            pending_reflect: Mutex::new(std::collections::BTreeMap::new()),
            util_pending: Mutex::new(0),
            route_stats: Mutex::new(json!({"calls": 0, "channels": {}, "last": Value::Null})),
            utility_cache: Mutex::new(None),
            intel: intelligence::IntelligenceSlots::default(),
        })
    }

    fn slot_bool(&self, key: &str, default: bool) -> bool {
        self.slots_read.lock().unwrap().insert(key.to_string());
        if let Some(ov) = self.config_overlay.lock().unwrap().as_ref() {
            return ov.get(key).and_then(|v| v.as_bool()).unwrap_or(default);
        }
        self.config.get_bool(key, default)
    }
    fn slot_f64(&self, key: &str, default: f64) -> f64 {
        self.slots_read.lock().unwrap().insert(key.to_string());
        if let Some(ov) = self.config_overlay.lock().unwrap().as_ref() {
            return ov.get(key).and_then(|v| v.as_f64()).unwrap_or(default);
        }
        self.config.get_f64(key, default)
    }
    pub fn slot_i64(&self, key: &str, default: i64) -> i64 {
        self.slots_read.lock().unwrap().insert(key.to_string());
        if let Some(ov) = self.config_overlay.lock().unwrap().as_ref() {
            return ov.get(key).and_then(|v| v.as_i64()).unwrap_or(default);
        }
        self.config.map.get(key).and_then(|v| v.as_i64()).unwrap_or(default)
    }

    /// PORT47 B5 决策：`reload_config` 桥接核心实现。
    /// Python 语义：`json.loads(line)` 得 dict 后整体替换 `_config`。
    /// Rust 核心 config 为不可变值 —— 本方法以 slots 覆写层实现等价语义：
    /// 解析失败/非 dict 返回 false；成功后后续 slot_* 读取命中新值。
    /// 覆写层存于 `config_overlay` Mutex（与 slots_read 同构，桥后新增）。
    pub fn reload_config_impl(&self, line: &str) -> bool {
        let v: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => return false,
        };
        let Value::Object(m) = v else { return false };
        let mut ov = self.config_overlay.lock().unwrap();
        *ov = Some(m.into_iter().collect());
        true
    }
    pub fn slot_peek_f64(&self, key: &str, default: f64) -> f64 {
        self.config.get_f64(key, default)
    }

    pub fn record_routes_pub(&self, channels: &[&str], rankings: &[Vec<String>], selected: &std::collections::HashSet<String>) -> Value {
        self.record_routes(channels, rankings, selected)
    }
    pub fn policy_sweep_pub(&self, since: Option<f64>, limit: usize) -> Value {
        self.replay_sweep(since, limit).map(|m| Value::Object(m)).unwrap_or_else(|_| json!({"by_mode": {}, "by_policy": {}}))
    }
    pub fn reflect_trigger(&self, trigger: &str, context: &Value, episode: Option<&str>) -> Value {
        self.reflect_surf(trigger, context, episode)
    }
    pub fn get_working_state_pub(&self, session: &str) -> Option<Value> {
        self.store.with_conn(|c| Ok(crate::working_state::get(c, session))).ok().flatten()
    }
    pub fn update_working_state_pub(&self, session: &str, goal: Option<&Value>, state: Option<&Value>) -> Value {
        let goal_owned: Option<Option<String>> = match goal {
            None => None,
            Some(Value::Null) => Some(None),
            Some(v) => Some(Some(v.as_str().unwrap_or("").to_string())),
        };
        let state_map: Option<serde_json::Map<String, Value>> = state.and_then(|v| v.as_object()).cloned();
        self.store.with_conn(|c| {
            Ok(crate::working_state::update(c, session, goal_owned, None, state_map.as_ref(), crate::now_seconds()))
        }).unwrap_or_else(|_| json!({}))
    }
    pub fn slot_i64_pub(&self, key: &str, default: i64) -> i64 { self.slot_i64(key, default) }
    pub fn slot_bool_pub(&self, key: &str, default: bool) -> bool { self.slot_bool(key, default) }
    pub fn slot_f64_pub(&self, key: &str, default: f64) -> f64 { self.slot_f64(key, default) }
    pub fn slot_str_pub(&self, key: &str, default: &str) -> String { self.slot_str(key, default) }

    fn slot_str(&self, key: &str, default: &str) -> String {
        self.slots_read.lock().unwrap().insert(key.to_string());
        self.config.get_str(key, default)
    }

    pub fn slots_read(&self) -> Vec<String> {
        let mut v: Vec<String> = self.slots_read.lock().unwrap().iter().cloned().collect();
        v.sort();
        v
    }

    pub fn dead_slots(&self) -> Vec<String> {
        let read = self.slots_read.lock().unwrap().clone();
        self.config
            .map
            .keys()
            .filter(|k| !read.contains(*k))
            .cloned()
            .collect()
    }

    fn get_item_conn(&self, conn: &Connection, id: &str) -> Result<Option<Item>> {
        let mut stmt = conn.prepare_cached("SELECT * FROM items WHERE id=?1")?;
        let mut rows = stmt.query(params![id])?;
        if let Some(row) = rows.next()? {
            Ok(Some(row_to_item(row)?))
        } else {
            Ok(None)
        }
    }

    pub fn get_item(&self, id: &str) -> Result<Option<Item>> {
        self.store.with_conn(|c| self.get_item_conn(c, id))
    }

    fn by_hash_conn(&self, conn: &Connection, hash: &str) -> Result<Option<Item>> {
        let mut stmt = conn.prepare("SELECT * FROM items WHERE hash=?1")?;
        let mut rows = stmt.query(params![hash])?;
        if let Some(row) = rows.next()? {
            Ok(Some(row_to_item(row)?))
        } else {
            Ok(None)
        }
    }

    fn session_tainted_conn(conn: &Connection, session: Option<&str>) -> Result<bool> {
        let Some(session) = session else { return Ok(false) };
        if session.is_empty() {
            return Ok(false);
        }
        let n: i64 = conn.query_row(
            "SELECT 1 FROM items WHERE tainted = 1 AND json_extract(provenance,'$.session') = ?1 LIMIT 1",
            params![session],
            |r| r.get(0),
        ).unwrap_or(0);
        Ok(n != 0)
    }

    /// Write one memory. Mirrors Python MemoryCore.write for the core path:
    /// validation -> taxonomy -> authority/taint -> dedupe merge -> trust gate
    /// -> same-slot conflict/supersede -> insert + version + audit.
    /// WriteGate (channel admission) is implemented in shadow-compatible form:
    /// when `source_channel` is given we compute trust cap and log gate state,
    /// but quarantine/gated rejection follows Python: oversize/control/injection
    /// checks reject; derived low-signal writes are gated only when
    /// `write_gate_enabled` slot is true.
    pub fn write(&self, kind: &str, content: &str, source: &Source, opts: &WriteOpts) -> Result<WriteResult> {
        if !VALID_KINDS.contains(&kind) {
            return Err(OuroError::UnknownKind { kind: kind.to_string() });
        }
        if source.source_type.is_empty() {
            return Err(OuroError::InvalidPayload("source requires type/trust".into()));
        }
        if content.trim().is_empty() {
            return Err(OuroError::InvalidPayload("content is empty".into()));
        }
        if let Some(imp) = opts.importance {
            if !(0.0..=1.0).contains(&imp) {
                return Err(OuroError::InvalidPayload("importance must be within [0,1]".into()));
            }
        }
        // P2-4 capacity admission (Python parity): only when slot set.
        let cap = self.config.map.get("capacity").and_then(|v| v.as_i64());
        if let Some(cap) = cap {
            if cap > 0 {
                self.slots_read.lock().unwrap().insert("capacity".to_string());
                let scope_key = opts.scope.clone().or_else(|| source.scope.clone()).unwrap_or_else(|| "default".into());
                let used: i64 = self.store.with_conn(|c| {
                    Ok(c.query_row(
                        "SELECT COUNT(*) FROM items WHERE scope=?1 AND tier != 'archived'",
                        params![scope_key], |r| r.get(0),
                    ).unwrap_or(0))
                })?;
                if used >= cap {
                    return Err(OuroError::InvalidPayload(format!("capacity exceeded for scope {scope_key}: {used}/{cap}")));
                }
            }
        }
        let split = match &opts.split {
            Some(s) => {
                if !SPLITS.contains(&s.as_str()) {
                    return Err(OuroError::InvalidPayload(format!("unknown split: {s}")));
                }
                s.clone()
            }
            None => {
                let group = source.ref_.clone().filter(|r| !r.is_empty()).unwrap_or_else(|| content_hash(content));
                auto_split(&group).to_string()
            }
        };

        let mut st: Map<String, Value> = opts.structured.clone().unwrap_or_default();
        // schema-unit flag (Python parity): explicit opt wins over structured,
        // and is silenced unless schema_units_enabled slot is on.
        let mut schema_flag = opts.schema_unit.unwrap_or_else(|| st.get("schema_unit").and_then(|v| v.as_bool()).unwrap_or(false));
        if schema_flag && !self.slot_bool("schema_units_enabled", false) {
            schema_flag = false;
        }
        // W5 annotate fields (slot default off).
        if self.slot_bool("annotate_fields", false) {
            let first = content.split('。').next().unwrap_or("").trim();
            let gist_src = if first.is_empty() { content } else { first };
            st.entry("gist".to_string()).or_insert_with(|| Value::String(gist_src.chars().take(120).collect()));
            let auth0 = authority_of(&source.source_type, source.trust);
            let strength = match auth0 { "direct" => 3, "tool" => 2, "inferred" => 1, _ => 0 };
            let regime = source.session.clone().filter(|x| !x.is_empty())
                .or_else(|| source.ref_.clone()).unwrap_or_else(|| "default".into());
            st.entry("evidence".to_string()).or_insert_with(|| json!({
                "task": kind, "regime": regime, "strength": strength,
                "timestamp": now_seconds(),
            }));
            let mut erefs: Vec<String> = Vec::new();
            if let Some(r) = &source.ref_ { if !r.is_empty() { erefs.push(r.clone()); } }
            if let Some(se) = &source.session { if !se.is_empty() { erefs.push(se.clone()); } }
            if !erefs.is_empty() {
                let ev: Vec<Value> = erefs.into_iter().map(Value::String).collect();
                st.entry("evidence_refs".to_string()).or_insert_with(|| Value::Array(ev));
            }
        }
        // E1-3: procedural skill classification (Python parity).
        let mut skill_kind: Option<String> = None;
        if kind == "procedural" {
            if !st.contains_key("skill_kind") {
                st.insert("skill_kind".into(), Value::String(classify_skill_kind(content, &st)));
            }
            skill_kind = st.get("skill_kind").and_then(|v| v.as_str()).map(|s| s.to_string());
            if self.slot_bool("skills_admission", false) {
                let (ok, missing) = procedure_admission(&st);
                if !ok {
                    st.insert("downgraded_from".into(), Value::String("procedural".into()));
                    st.insert("skill_kind".into(), Value::String("factual".into()));
                    st.insert(
                        "admission_missing".into(),
                        Value::Array(missing.into_iter().map(Value::String).collect()),
                    );
                    skill_kind = Some("factual".to_string());
                }
            }
        }

        let tax = resolve_taxonomy(
            kind,
            content,
            &st,
            opts.node_type.as_deref(),
            opts.memory_type.as_deref(),
            opts.network.as_deref(),
            opts.memory_tier.as_deref(),
        )?;
        let tax_source = if opts.node_type.is_some()
            || opts.memory_type.is_some()
            || opts.network.is_some()
            || opts.memory_tier.is_some()
        {
            "explicit"
        } else {
            "classified"
        };

        let protected = tax.node_type == "identity" || opts.node_type.as_deref() == Some("identity") || st.get("self").and_then(|v| v.as_bool()).unwrap_or(false);
        if protected {
            if !["interaction", "user_message", "maintainer"].contains(&source.source_type.as_str()) {
                return Err(OuroError::InvalidPayload("SELF requires user channel".into()));
            }
            if let Some(ch) = &opts.source_channel {
                if !["user_message", "maintainer"].contains(&ch.as_str()) {
                    return Err(OuroError::InvalidPayload("SELF requires user channel".into()));
                }
            }
            st.insert("self".into(), Value::Bool(true));
        }

        let slot_val = opts.slot.clone().or_else(|| slot_of(&st));
        if let Some(s) = &slot_val {
            st.insert("slot".into(), Value::String(s.clone()));
        }
        let scope_val = opts
            .scope
            .clone()
            .or_else(|| source.scope.clone())
            .unwrap_or_else(|| "default".to_string());

        let support_val = opts.support.unwrap_or_else(|| {
            st.get("support").and_then(|v| v.as_i64()).unwrap_or(0)
        }).max(0);

        let mut polarity_val = opts.polarity.unwrap_or_else(|| polarity_of(content) as i64);
        if opts.polarity.is_none() && polarity_val == 0 {
            let hedge = contains_any(content, &["可能", "也许", "或许", "不确定", "unknown", "maybe", "perhaps"]);
            polarity_val = if hedge { 0 } else { 1 };
        }
        if ![-1, 0, 1].contains(&polarity_val) {
            return Err(OuroError::InvalidPayload("polarity must be -1/0/1".into()));
        }

        let mut trust = source.trust;
        // E1-1: declared channel caps trust (Python parity).
        if let Some(ch) = &opts.source_channel {
            trust = trust.min(writegate::channel_cap(ch));
        }
        let mut authority = authority_of(&source.source_type, trust);
        let parents: Vec<Item> = {
            let mut out = Vec::new();
            for pid in &source.parents {
                if let Some(it) = self.get_item(pid)? {
                    out.push(it);
                }
            }
            out
        };
        if !parents.is_empty() {
            let lowest = parents
                .iter()
                .map(|p| authority_rank(&p.authority))
                .min()
                .unwrap_or(0);
            authority = authority_by_rank(authority_rank(authority).min(lowest));
        }
        let mut tainted: i64 = if source.tainted.unwrap_or(false)
            || parents.iter().any(|p| p.tainted != 0)
        {
            1
        } else {
            0
        };
        if write_guard_taint(content, &source.source_type) {
            tainted = 1;
        }

        let mut digest = content_hash(content);
        if schema_flag {
            digest = content_hash(&format!("{}{}", content, "\u{1e}[schema]"));
        }
        let now = now_seconds();
        let refs_count = opts.refs.as_ref().map(|r| r.len()).unwrap_or(0);

        // Transaction: dedupe merge or insert. All writes go through here so
        // the connection lock serializes writers (Rust-side safety vs Python
        // shared-connection contention).
        let outcome = self.store.with_conn(|conn| {
            // session taint inheritance
            if tainted == 0 && Self::session_tainted_conn(conn, source.session.as_deref())? {
                tainted = 1;
            }

            // Dedupe by hash (same split required).
            if let Some(dup) = self.by_hash_conn(conn, &digest)? {
                if dup.split != split {
                    return Err(OuroError::InvalidPayload(format!(
                        "split-collision: same content exists in {}, cannot write to {split}",
                        dup.split
                    )));
                }
                let imp = opts.importance.unwrap_or(dup.importance);
                conn.execute(
                    "UPDATE items SET access_count = access_count + 1, last_access = ?1, importance = MAX(importance, ?2) WHERE id = ?3",
                    params![now, imp, dup.id],
                )?;
                let prev = dup.authority.clone();
                let merged = if authority_rank(authority) > authority_rank(&prev) {
                    authority
                } else {
                    &prev
                };
                if merged != prev {
                    conn.execute("UPDATE items SET authority=?1 WHERE id=?2", params![merged, dup.id])?;
                }
                if tainted != 0 && dup.tainted == 0 {
                    conn.execute("UPDATE items SET tainted=1 WHERE id=?1", params![dup.id])?;
                }
                conn.execute(
                    "INSERT INTO audit (ts, action, target, detail) VALUES (?1,'write',?2,?3)",
                    params![now, dup.id, serde_json::to_string(&json!({"status": "merged"}))?],
                )?;
                return Ok((WriteResult {
                    id: Some(dup.id.clone()),
                    status: "merged".to_string(),
                    audit_id: Some(dup.id.clone()),
                    importance: dup.importance,
                    split: Some(dup.split.clone()),
                    skill_kind: dup.skill_kind.clone(),
                    gate_status: None,
                    authority: merged.to_string(),
                    tainted: if dup.tainted != 0 { dup.tainted } else { tainted },
                    superseded: vec![],
                    slot: dup.slot.clone(),
                    scope: dup.scope.clone(),
                    polarity: dup.polarity,
                    taxonomy: Some(Taxonomy {
                        node_type: dup.node_type.clone(),
                        memory_type: dup.memory_type.clone(),
                        network: dup.network.clone(),
                        memory_tier: dup.memory_tier.clone(),
                    }),
                    taxonomy_source: Some("merged".to_string()),
                    admission: None, admission_score: None,
                    protected: if protected { 1 } else { 0 },
                    reasons: vec![], channel: opts.source_channel.clone(), gate_score: None,
                }, dup.id.clone(), dup.skill_kind.clone(), None, 0.0));
            }

            // E1-1/E1-2 channel gate (Python parity): only when source_channel declared.
            let mut gate_status_opt: Option<String> = None;
            if opts.source_channel.is_some() {
                let chan = opts.source_channel.as_deref().unwrap_or("");
                let enabled = self.slot_bool("write_gate_enabled", false);
                let tau_default = if self.config.map.contains_key("write_gate_tau") {
                    self.config.get_f64("write_gate_tau", 0.30)
                } else { 0.30 };
                let tau = {
                    let raw: f64 = conn.query_row(
                        "SELECT value FROM gate_state WHERE key='tau'", [], |r| r.get(0),
                    ).unwrap_or(tau_default);
                    raw.clamp(0.1, 0.8)
                };
                let beta = self.slot_f64("write_gate_beta", 0.10);
                let gamma = self.slot_f64("write_gate_gamma", 0.30);
                let recent: Vec<f64> = {
                    let since = now - 7.0 * 86400.0;
                    let mut stmt = conn.prepare(
                        "SELECT detail FROM audit WHERE action='write' AND ts >= ?1 ORDER BY id ASC",
                    )?;
                    let mut rows = stmt.query(params![since])?;
                    let mut v = Vec::new();
                    while let Some(r) = rows.next()? {
                        let raw: Option<String> = r.get(0).ok().flatten();
                        if let Some(raw) = raw {
                            if let Ok(dv) = serde_json::from_str::<Value>(&raw) {
                                if let Some(sv) = dv.get("gate").and_then(|g| g.get("surprise")).and_then(|x| x.as_f64()) {
                                    v.push(sv);
                                }
                            }
                        }
                    }
                    if v.len() > 100 { v.split_off(v.len() - 100) } else { v }
                };
                let gate = writegate::decide(
                    content, &source.source_type, Some(chan),
                    opts.gate_utility, opts.gate_surprise,
                    enabled, tau, beta, gamma, &recent,
                );
                let gstatus = gate.get("status").and_then(|v| v.as_str()).unwrap_or("accepted").to_string();
                let shadow = gate.get("shadow").and_then(|v| v.as_bool()).unwrap_or(true);
                let derived = gate.get("derived").and_then(|v| v.as_bool()).unwrap_or(false);
                st.insert("gate".to_string(), json!({
                    "channel": gate.get("channel").cloned().unwrap_or(Value::Null),
                    "score": gate.get("gate_score").cloned().unwrap_or(Value::Null),
                    "surprise": gate.get("surprise").cloned().unwrap_or(Value::Null),
                    "shadow": shadow,
                }));
                let observe = |accepted: bool| {
                    let get_state = |k: &str, d: f64| -> f64 {
                        conn.query_row("SELECT value FROM gate_state WHERE key=?1", params![k], |r| r.get(0)).unwrap_or(d)
                    };
                    let acc = get_state("accept", 0.0) + if accepted { 1.0 } else { 0.0 };
                    let rej = get_state("reject", 0.0) + if accepted { 0.0 } else { 1.0 };
                    let _ = conn.execute(
                        "INSERT INTO gate_state(key,value,updated_at) VALUES('accept',?1,?2) ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                        params![acc, now],
                    );
                    let _ = conn.execute(
                        "INSERT INTO gate_state(key,value,updated_at) VALUES('reject',?1,?2) ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                        params![rej, now],
                    );
                    let target = 0.5f64;
                    let rate = acc / (acc + rej).max(1.0);
                    let new_tau = (tau + 0.05 * (rate - target)).clamp(0.1, 0.8);
                    let _ = conn.execute(
                        "INSERT INTO gate_state(key,value,updated_at) VALUES('tau',?1,?2) ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                        params![new_tau, now],
                    );
                };
                if gstatus == "quarantined" {
                    let reasons: Vec<String> = gate.get("reasons").and_then(|v| v.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                        .unwrap_or_default();
                    let _ = conn.execute(
                        "INSERT OR REPLACE INTO memory_quarantine(hash,channel,reason,chars,created_at) VALUES(?1,?2,?3,?4,?5)",
                        params![digest, gate.get("channel").and_then(|v| v.as_str()).unwrap_or(""), reasons.join(","), content.chars().count() as i64, now],
                    );
                    let _ = conn.execute(
                        "INSERT INTO audit (ts, action, target, detail) VALUES (?1,'write.gate',?2,?3)",
                        params![now, digest, serde_json::to_string(&json!({"status": "quarantined", "channel": gate.get("channel"), "reasons": reasons}))?],
                    );
                    if !shadow { observe(false); }
                    return Ok((WriteResult {
                        id: None, status: "quarantined".to_string(), audit_id: Some(digest.clone()),
                        importance: 0.0, split: Some(split.clone()), skill_kind: None,
                        gate_status: Some("quarantined".to_string()),
                        authority: authority.to_string(), tainted,
                        superseded: vec![], slot: slot_val.clone(), scope: scope_val.clone(),
                        polarity: polarity_val,
                        taxonomy: Some(tax.clone()), taxonomy_source: Some(tax_source.to_string()),
                        admission: None, admission_score: None, protected: if protected { 1 } else { 0 },
                        reasons, channel: Some(gate.get("channel").and_then(|v| v.as_str()).unwrap_or("").to_string()),
                        gate_score: gate.get("gate_score").and_then(|v| v.as_f64()),
                    }, digest.clone(), None, None, 0.0));
                }
                if gstatus == "gated" {
                    let gscore = gate.get("gate_score").and_then(|v| v.as_f64());
                    let _ = conn.execute(
                        "INSERT INTO audit (ts, action, target, detail) VALUES (?1,'write.gate',?2,?3)",
                        params![now, digest, serde_json::to_string(&json!({"status": "gated", "score": gscore, "channel": gate.get("channel")}))?],
                    );
                    let _ = conn.execute(
                        "INSERT INTO mechanism_effects (ts, name, effect, pair_id, execution_mode, effect_status, outcome, detail)
                         VALUES (?1,'write.gate',?2,NULL,'write_gate',?3,NULL,?4)",
                        params![now, gscore, if gscore.is_some() { Some("recorded") } else { None },
                            serde_json::to_string(&json!({"channel": gate.get("channel"), "status": "gated", "reasons": gate.get("reasons")})).unwrap()],
                    );
                    if !shadow { observe(false); }
                    return Ok((WriteResult {
                        id: None, status: "gated".to_string(), audit_id: Some(digest.clone()),
                        importance: 0.0, split: Some(split.clone()), skill_kind: None,
                        gate_status: Some("gated".to_string()),
                        authority: authority.to_string(), tainted,
                        superseded: vec![], slot: slot_val.clone(), scope: scope_val.clone(),
                        polarity: polarity_val,
                        taxonomy: Some(tax.clone()), taxonomy_source: Some(tax_source.to_string()),
                        admission: None, admission_score: None, protected: if protected { 1 } else { 0 },
                        reasons: vec!["below-tau".to_string()],
                        channel: Some(gate.get("channel").and_then(|v| v.as_str()).unwrap_or("").to_string()),
                        gate_score: gscore,
                    }, digest.clone(), None, None, 0.0));
                }
                if derived && !shadow { observe(true); }
                // PORT47 C 组 parity：Python write 返回 gate_status=
                // gate["status"] if source_channel is not None else None。
                //_write_gate.decide 对 legacy 无 channel 返回 status=None（dict 中
                // 为 None），有 channel 且通过时 status="accepted"。
                // Rust 终态构造：source_channel 存在时 gate_status=Some(gstatus)，
                // 不存在时 None——write_identity 桥探针实测 py gate_status 为
                // "accepted"（带 channel 的 write），与 Rust 一致则键集对齐；
                // 若 py 为 None 则此处会失配（见对拍 FAIL 留痕）。
                gate_status_opt = if opts.source_channel.is_some() { Some(gstatus) } else { None };
            }

            // Same-slot conflict classification (subset of Python slot_conflicts):
            // contradictory = opposite polarity OR different extracted value.
            let mut contradict_ids: Vec<String> = Vec::new();
            let mut supersede_ids: Vec<String> = Vec::new();
            let mut relation_edges: Vec<(String, String)> = Vec::new();
            if let Some(slot) = &slot_val {
                // collect first, drop statement/rows before any further execute on conn
                let mut existing = Vec::new();
                {
                    let mut stmt = conn.prepare(
                        "SELECT * FROM items WHERE slot = ?1 AND valid_to IS NULL ORDER BY created_at ASC",
                    )?;
                    let mut rows = stmt.query(params![slot])?;
                    while let Some(row) = rows.next()? {
                        existing.push(row_to_item(row)?);
                    }
                }
                for old in &existing {
                    let rel = slot_relation(content, polarity_val, old);
                    match rel.as_str() {
                        "contradictory" => contradict_ids.push(old.id.clone()),
                        "general" => relation_edges.push((old.id.clone(), "generalizes".to_string())),
                        "specific" => relation_edges.push((old.id.clone(), "specializes".to_string())),
                        _ => {}
                    }
                }
                if polarity_val == 1 {
                    for old_id in &contradict_ids {
                        if let Some(old) = self.get_item_conn(conn, old_id)? {
                            if authority_rank(authority) >= authority_rank(&old.authority) {
                                let cur = conn.execute(
                                    "UPDATE items SET valid_to=?1 WHERE id=?2 AND (valid_to IS NULL OR valid_to > ?1)",
                                    params![now, old_id],
                                )?;
                                if cur > 0 {
                                    supersede_ids.push(old_id.clone());
                                }
                            }
                        }
                    }
                }
            }
            // entity path (no slot): deterministic conflict_with (0 counts as +1).
            let mut contradict_id: Option<String> = None;
            if slot_val.is_none() {
                if let Some(entity) = st.get("entity").and_then(|v| v.as_str()) {
                    let window = self.slot_i64("conflict_window", 1) as usize;
                    let mut stmt = conn.prepare(
                        "SELECT * FROM items WHERE json_extract(structured,'$.entity')=?1 ORDER BY created_at DESC LIMIT ?2",
                    )?;
                    let mut rows = stmt.query(params![entity, window as i64])?;
                    let mut cands = Vec::new();
                    while let Some(r) = rows.next()? { cands.push(row_to_item(r)?); }
                    drop(rows);
                    let mut p_new = polarity_of(content);
                    if p_new == 0 { p_new = 1; }
                    for it in &cands {
                        let mut p_old = polarity_of(&it.content);
                        if p_old == 0 { p_old = 1; }
                        if p_new * p_old == -1 { contradict_id = Some(it.id.clone()); break; }
                    }
                }
            }
            let _conflicted = !contradict_ids.is_empty()
                && (polarity_val == -1 || slot_val.is_some());
            // Python: conflicted = bool(contradict_ids); for slot path also
            // requires polarity -1 for the "conflicted" status, but slot
            // contradictions still supersede. Keep Python semantics:
            let conflicted = !contradict_ids.is_empty() && polarity_val == -1 || !contradict_ids.is_empty() && slot_val.is_some() && polarity_val == -1;
            let _ = conflicted;

            let imp = opts.importance.unwrap_or_else(|| {
                importance_rule(content, Some(&st), !contradict_ids.is_empty(), trust, refs_count)
            });

            let threshold = self.slot_f64("trust_threshold", self.trust_threshold);
            let (confidence, tier, status) = if trust < threshold {
                (0.5f64.min(trust).max(0.05), "short", "quarantined")
            } else {
                (0.95f64.min(0.5 + trust / 2.0), if imp >= 0.7 { "long" } else { "short" }, "accepted")
            };

            // S1 EVAF admission (slot default off; Python parity).
            let mut admission_reason: Option<String> = None;
            let mut admission_score_v: Option<f64> = None;
            let mut tier_final = tier.to_string();
            let mut status_final = status.to_string();
            if self.slot_bool("write_admission_enabled", false) {
                let session_key = source.session.clone().filter(|x| !x.is_empty())
                    .unwrap_or_else(|| scope_val.clone());
                let peers_all = store::all_items_filtered(conn, false, true, Some(now), false, None).unwrap_or_default();
                let mut peers: Vec<Item> = peers_all.into_iter().filter(|it| {
                    let sess = it.provenance.as_ref()
                        .and_then(|p| p.get("session")).and_then(|v| v.as_str().map(|x| x.to_string()))
                        .or_else(|| it.structured.as_ref().and_then(|st2| st2.get("session")).and_then(|v| v.as_str().map(|x| x.to_string())))
                        .unwrap_or_else(|| it.scope.clone());
                    sess == session_key && it.kind == kind
                }).collect();
                if peers.len() > 10 { peers.drain(..peers.len() - 10); }
                if peers.len() >= 5 {
                    let surprise = 1.0 - peers.iter().map(|p| crate::admission::bigram_jaccard(content, &p.content)).fold(0.0f64, f64::max);
                    let last_user = peers.iter().rev()
                        .find(|p| p.structured.as_ref().and_then(|st2| st2.get("role")).and_then(|v| v.as_str()) == Some("user"))
                        .map(|p| p.content.clone());
                    let valence = last_user.map(|u| crate::admission::bigram_jaccard(content, &u)).unwrap_or(0.5);
                    let hist: Vec<f64> = peers.iter().map(|p| {
                        p.structured.as_ref().and_then(|st2| st2.get("_surprise")).and_then(|v| v.as_f64()).unwrap_or(0.5)
                    }).collect();
                    let tau_s = crate::admission::median_warmup_threshold(&hist, 0.5, 5);
                    let g = crate::admission::admission_score(surprise, valence, 1.0, 10.0, tau_s, 0.5);
                    admission_score_v = Some((g * 1e6).round() / 1e6);
                    let thr = self.slot_f64("write_admission_threshold", 0.30);
                    if g < thr {
                        admission_reason = Some("admission_below_threshold".to_string());
                        st.insert("_surprise".to_string(), json!(surprise));
                        tier_final = "archived".to_string();
                        status_final = "shadow".to_string();
                        let _ = conn.execute(
                            "INSERT INTO audit (ts, action, target, detail) VALUES (?1,'write_shadow',NULL,?2)",
                            params![now, serde_json::to_string(&json!({
                                "score": admission_score_v, "surprise": surprise,
                                "valence": valence, "tau_s": tau_s,
                                "reason": "admission_below_threshold",
                                "kind": kind, "session": session_key,
                            }))?],
                        );
                    }
                }
            }

            let item_id = new_id("M", now, rand_u64());
            // W5 backfill: evidence_ids known only after id minting.
            if self.slot_bool("annotate_fields", false) {
                st.entry("evidence_ids".to_string()).or_insert_with(|| serde_json::json!([item_id.clone()]));
            }
            let conflicted_final = (!contradict_ids.is_empty() && polarity_val == -1)
                || contradict_id.is_some();
            let neg_flag: i64 = if conflicted_final {
                1
            } else if slot_val.is_some() && polarity_val == -1 {
                1
            } else {
                0
            };
            let provenance = json!({
                "session": source.session,
                "tool": source.tool,
                "ref": source.ref_,
                "parents": source.parents,
            });
            let structured_val = if st.is_empty() { Value::Null } else { Value::Object(st.clone()) };
            conn.execute(
                "INSERT INTO items (id, kind, content, structured, source_type, source_ref,
                   source_trust, authority, provenance, tainted, tier, importance, importance_llm,
                   confidence, created_at, last_access, access_count, decay_rate, negative, hash,
                   compiled_at, split, content_bg, valid_from, valid_to, depth,
                   slot, polarity, scope, support, version,
                   node_type, memory_type, network, memory_tier,
                   skill_kind, source_channel, gate_score, gate_status, m_source,
                   protected, schema_unit)
                 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                params![
                    item_id, kind, content,
                    if structured_val.is_null() { None } else { Some(serde_json::to_string(&structured_val)?) },
                    source.source_type, source.ref_,
                    trust, authority,
                    serde_json::to_string(&provenance)?,
                    tainted, tier_final, imp, Option::<f64>::None, confidence,
                    now, now, 1i64, decay_rate_for(kind, &self.slot_str("decay_profile", "kind-layered")), neg_flag, digest,
                    opts.compiled_at.unwrap_or(now), split, encode_bigrams(content),
                    now, Option::<f64>::None, depth_of(kind, content, &source.source_type),
                    slot_val, polarity_val, scope_val, support_val, 0i64,
                    tax.node_type, tax.memory_type, tax.network, tax.memory_tier,
                    skill_kind, opts.source_channel,
                    st.get("gate").and_then(|g| g.get("score")).and_then(|v| v.as_f64()),
                    gate_status_opt.clone(),
                    st.get("m_source").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    if protected { 1i64 } else { 0i64 },
                    if schema_flag { 1i64 } else { 0i64 },
                ],
            )?;
            conn.execute(
                "INSERT INTO item_versions (item_id, version, content, content_hash, ts, op, parents) VALUES (?1,0,?2,?3,?4,'write',?5)",
                params![item_id, content, digest, now, serde_json::to_string(&source.parents)?],
            )?;
            if let Some(refs) = &opts.refs {
                for r in refs {
                    add_ref_conn(conn, &item_id, r, "cites", HEBBIAN_ETA)?;
                }
            }
            // W3 causal edges (slot default off).
            if self.slot_bool("causal_edge_gen", false) {
                if let Some(sess) = source.session.clone().filter(|x| !x.is_empty()) {
                    let mut stmt = conn.prepare(
                        "SELECT id, content FROM items WHERE id != ?1 AND json_extract(provenance, '$.session') = ?2 LIMIT 20",
                    )?;
                    let mut rows = stmt.query(params![item_id, sess])?;
                    let mut others = Vec::new();
                    while let Some(r) = rows.next()? {
                        others.push((r.get::<_, String>(0)?, r.get::<_, String>(1)?));
                    }
                    drop(rows);
                    for (oid, ocontent) in &others {
                        let w = edge_gen::should_link(content, ocontent, 0.5);
                        if w > 0.0 {
                            add_ref_conn(conn, oid, &item_id, "causal", w)?;
                        }
                    }
                }
            }
            if let Some(cid) = &contradict_id {
                if slot_val.is_none() {
                    add_ref_conn(conn, &item_id, cid, "contradicts", HEBBIAN_ETA)?;
                    add_ref_conn(conn, cid, &item_id, "contradicts", HEBBIAN_ETA)?;
                }
            }
            if slot_val.is_some() {
                for old_id in &supersede_ids {
                    add_ref_conn(conn, &item_id, old_id, "supersedes", HEBBIAN_ETA)?;
                    add_ref_conn(conn, old_id, &item_id, "superseded_by", HEBBIAN_ETA)?;
                    let _ = conn.execute(
                        "INSERT OR IGNORE INTO refs (from_id, to_id, relation, valid_from) VALUES (?1,?2,'superseded_by',?3)",
                        params![old_id, item_id, now],
                    );
                }
                if !contradict_ids.is_empty() && polarity_val == -1 {
                    for cid in &contradict_ids {
                        add_ref_conn(conn, &item_id, cid, "contradicts", HEBBIAN_ETA)?;
                        add_ref_conn(conn, cid, &item_id, "contradicts", HEBBIAN_ETA)?;
                    }
                }
                for (oid, rel) in &relation_edges {
                    add_ref_conn(conn, &item_id, oid, rel, HEBBIAN_ETA)?;
                    let rev = if rel == "generalizes" { "specializes" } else { "generalizes" };
                    add_ref_conn(conn, oid, &item_id, rev, HEBBIAN_ETA)?;
                }
            }
            let final_status = if conflicted_final {
                "conflicted"
            } else if status_final == "shadow" {
                "shadow"
            } else {
                status
            };
            conn.execute(
                "INSERT INTO audit (ts, action, target, detail) VALUES (?1,'write',?2,?3)",
                params![now, item_id, serde_json::to_string(&json!({
                    "status": final_status, "importance": imp, "tier": tier_final,
                    "conflict_with": contradict_id, "superseded": supersede_ids,
                    "slot": slot_val, "scope": scope_val, "skill_kind": skill_kind,
                    "gate": st.get("gate"),
                }))?],
            )?;
            let result = WriteResult {
                id: Some(item_id.clone()),
                status: final_status.to_string(),
                audit_id: Some(item_id.clone()),
                importance: imp,
                split: Some(split.clone()),
                skill_kind: skill_kind.clone(),
                gate_status: gate_status_opt.clone(),
                authority: authority.to_string(),
                tainted,
                superseded: supersede_ids.clone(),
                slot: slot_val.clone(),
                scope: scope_val.clone(),
                polarity: polarity_val,
                taxonomy: Some(tax.clone()),
                taxonomy_source: Some(tax_source.to_string()),
                admission: admission_reason.clone().or_else(|| admission_score_v.map(|_| "pass".to_string())),
                admission_score: admission_score_v,
                protected: if protected { 1 } else { 0 },
                reasons: vec![],
                // PORT47 C 组 parity：Python write 终态返回无 channel 键
                // （channel 仅 quarantined/gated 两个提前返回携带）。
                channel: None,
                gate_score: st.get("gate").and_then(|g| g.get("score")).and_then(|v| v.as_f64()),
            };
            // post-insert markers returned to write() tail (chain + auto-reflect).
            let reflect_ep = st.get("episode").and_then(|v| v.as_str()).map(|x| x.to_string());
            Ok((result, item_id, skill_kind.clone(), reflect_ep, imp))
        })?;
        // Provenance chain (opt-in slot) + auto-reflect trigger (Python parity).
        let (result, item_id2, _sk, reflect_ep, imp2) = outcome;
        if self.slot_bool("provenance_chain", false) {
            let _ = self.store.with_conn(|c| {
                let led = provenance::ProvenanceLedger::new(c);
                let _ = led.append(&item_id2, "write", now, Some(&digest), Some(source.tool.as_deref().unwrap_or(&source.source_type)),
                    Some(&json!({"status": result.status, "split": result.split, "slot": result.slot})));
                Ok(())
            });
        }
        if let Some(ep) = reflect_ep {
            let _ = self.maybe_reflect(&ep, &item_id2, imp2, kind);
        }
        Ok(result)
    }

    /// P2-3 importance-accumulation auto-reflect (Python _maybe_reflect parity).
    fn maybe_reflect(&self, episode: &str, item_id: &str, imp: f64, kind: &str) -> Result<()> {
        if episode.is_empty() || !matches!(kind, "episodic" | "semantic") { return Ok(()); }
        let threshold = self.slot_f64("reflect_threshold", 150.0);
        let parents;
        {
            let mut guard = self.pending_reflect.lock().unwrap();
            let e = guard.entry(episode.to_string()).or_insert_with(|| (0.0, Vec::new()));
            e.0 += imp;
            e.1.push(item_id.to_string());
            if e.0 < threshold { return Ok(()); }
            parents = std::mem::take(&mut e.1);
            e.0 = 0.0;
        }
        let text = format!(
            "反思（自动触发）：{} 的重要性累积超过阈值 {}，涉及 {} 条证据",
            episode, threshold, parents.len()
        );
        let mut src = Source::new("reflection", 0.8);
        src.ref_ = Some("auto_reflect".to_string());
        src.parents = parents.clone();
        let mut o = WriteOpts::default();
        o.refs = Some(parents.clone());
        o.structured = Some({
            let mut m = serde_json::Map::new();
            m.insert("episode".into(), json!(episode));
            m.insert("auto".into(), json!(true));
            m.insert("parents".into(), serde_json::to_value(&parents).unwrap());
            m
        });
        if let Ok(r) = self.write("reflective", &text, &src, &o) {
            if let Some(rid) = &r.id {
                let _ = self.store.with_conn(|c| {
                    for pid in &parents {
                        let _ = add_ref_conn(c, rid, pid, "reflects_on", HEBBIAN_ETA);
                    }
                    let _ = c.execute(
                        "INSERT INTO audit (ts, action, target, detail) VALUES (?1,'reflect_auto',?2,?3)",
                        params![now_seconds(), rid, serde_json::to_string(&json!({"episode": episode, "parents": parents, "threshold": threshold}))?],
                    );
                    Ok(())
                });
            }
        }
        Ok(())
    }

    pub fn add_ref(&self, from: &str, to: &str, relation: &str) -> Result<()> {
        self.store.with_conn(|c| {
            add_ref_conn(c, from, to, relation, HEBBIAN_ETA)?;
            Ok(())
        })
    }

    pub fn refs_of(&self, item_id: &str) -> Result<Vec<(String, String, String, f64)>> {
        self.store.with_conn(|c| {
            let mut stmt = c.prepare(
                "SELECT from_id, to_id, relation, weight FROM refs WHERE from_id=?1 OR to_id=?1",
            )?;
            let mut rows = stmt.query(params![item_id])?;
            let mut out = Vec::new();
            while let Some(r) = rows.next()? {
                let w: Option<f64> = r.get(3)?;
                out.push((r.get(0)?, r.get(1)?, r.get(2)?, w.unwrap_or(HEBBIAN_ETA)));
            }
            Ok(out)
        })
    }

    pub fn reinforce_refs(&self, ids: &[String]) -> Result<i64> {
        if ids.len() < 2 {
            return Ok(0);
        }
        self.store.with_conn(|c| {
            let marks: Vec<String> = ids.iter().map(|_| "?".to_string()).collect();
            let ph = marks.join(",");
            let sql = format!(
                "UPDATE refs SET weight = min(?1, (1.0 - ?2) * weight + ?3) WHERE from_id IN ({ph}) AND to_id IN ({ph})"
            );
            let mut params_vec: Vec<Value> = vec![
                Value::from(EDGE_W_CAP),
                Value::from(HEBBIAN_LAMBDA),
                Value::from(HEBBIAN_ETA),
            ];
            for id in ids {
                params_vec.push(Value::String(id.clone()));
            }
            for id in ids {
                params_vec.push(Value::String(id.clone()));
            }
            let mut stmt = c.prepare(&sql)?;
            let rusqlite_params: Vec<rusqlite::types::Value> = params_vec
                .iter()
                .map(|v| match v {
                    Value::Number(n) => {
                        if let Some(f) = n.as_f64() {
                            rusqlite::types::Value::Real(f)
                        } else {
                            rusqlite::types::Value::Integer(n.as_i64().unwrap_or(0))
                        }
                    }
                    Value::String(s) => rusqlite::types::Value::Text(s.clone()),
                    _ => rusqlite::types::Value::Null,
                })
                .collect();
            let n = stmt.execute(rusqlite::params_from_iter(rusqlite_params.iter()))?;
            Ok(n as i64)
        })
    }

    pub fn invalidate(&self, item_id: &str, reason: &str) -> Result<bool> {
        let now = now_seconds();
        self.store.with_conn(|c| {
            let cur = c.execute(
                "UPDATE items SET valid_to=?1 WHERE id=?2 AND (valid_to IS NULL OR valid_to > ?1)",
                params![now, item_id],
            )?;
            if cur > 0 {
                c.execute(
                    "INSERT OR IGNORE INTO audit (ts, action, target, detail) VALUES (?1,'invalidate',?2,?3)",
                    params![now, item_id, serde_json::to_string(&json!({"reason": reason}))?],
                )?;
            }
            Ok(cur > 0)
        })
    }

    /// Explicit invalidation with derived cascade (Python api.invalidate semantics):
    /// close [valid_from, valid_to) on the item and its derived children (depth<=3),
    /// write invalidated_by validity edges + audit. Returns {invalidated, at, cascaded}.
    pub fn invalidate_cascade(&self, item_id: &str, reason: &str, by: &str) -> Result<Value> {
        let now = now_seconds();
        let reason = if reason.is_empty() { "explicit" } else { reason };
        let mut hit: Vec<String> = Vec::new();
        self.store.with_conn(|c| {
            let mut stack: Vec<(String, i64)> = vec![(item_id.to_string(), 0)];
            let mut seen: HashSet<String> = HashSet::new();
            while let Some((iid, depth)) = stack.pop() {
                if !seen.insert(iid.clone()) { continue; }
                let cur = c.execute(
                    "UPDATE items SET valid_to=?1 WHERE id=?2 AND (valid_to IS NULL OR valid_to > ?1)",
                    params![now, iid],
                )?;
                if cur > 0 { hit.push(iid.clone()); }
                let marker = format!("inv:{}", if by.is_empty() { "unknown" } else { by });
                let _ = c.execute(
                    "INSERT OR IGNORE INTO refs (from_id, to_id, relation, valid_from) VALUES (?1,?2,'invalidated_by',?3)",
                    params![marker, iid, now],
                );
                if depth < 3 {
                    let mut stmt = c.prepare(
                        "SELECT from_id FROM refs WHERE to_id=?1 AND relation IN ('derived_from','derived','summarized_from','reflects_on','consolidates_to')",
                    )?;
                    let mut rows = stmt.query(params![iid])?;
                    let mut children = Vec::new();
                    while let Some(r) = rows.next()? { children.push(r.get::<_, String>(0)?); }
                    drop(rows);
                    for ch in children { stack.push((ch, depth + 1)); }
                }
            }
            let _ = c.execute(
                "INSERT INTO audit (ts, action, target, detail) VALUES (?1,'invalidate',?2,?3)",
                params![now, item_id, serde_json::to_string(&json!({
                    "by": if by.is_empty() { "unknown" } else { by },
                    "reason": reason, "cascade": hit.iter().skip(1).cloned().collect::<Vec<_>>(),
                    "depth": 3,
                }))?],
            );
            Ok(())
        })?;
        let cascaded = hit.len().saturating_sub(1);
        Ok(json!({"invalidated": hit, "at": now, "cascaded": cascaded}))
    }

    pub fn list_items(&self, limit: Option<usize>) -> Result<Vec<Item>> {
        self.store.with_conn(|c| {
            let sql = match limit {
                Some(n) => format!("SELECT * FROM items ORDER BY created_at ASC, id ASC LIMIT {n}"),
                None => "SELECT * FROM items ORDER BY created_at ASC, id ASC".to_string(),
            };
            let mut stmt = c.prepare(&sql)?;
            let mut rows = stmt.query([])?;
            let mut out = Vec::new();
            while let Some(r) = rows.next()? {
                out.push(row_to_item(r)?);
            }
            Ok(out)
        })
    }

    pub fn stats(&self) -> Result<Map<String, Value>> {
        self.store.with_conn(|c| {
            let n_items: i64 = c.query_row("SELECT COUNT(*) FROM items", [], |r| r.get(0))?;
            let n_events: i64 = c.query_row("SELECT COUNT(*) FROM recall_events", [], |r| r.get(0)).unwrap_or(0);
            let n_refs: i64 = c.query_row("SELECT COUNT(*) FROM refs", [], |r| r.get(0)).unwrap_or(0);
            let mut out = Map::new();
            out.insert("items".into(), json!(n_items));
            out.insert("recall_events".into(), json!(n_events));
            out.insert("refs".into(), json!(n_refs));
            Ok(out)
        })
    }

    // ------------------------------------------------------------------ query

    pub fn query(&self, q: &str, k: usize, opts: &QueryOpts) -> Result<Vec<Hit>> {
        Ok(self.query_with_meta(q, k, opts)?.hits)
    }

    pub fn query_with_meta(&self, q: &str, k: usize, opts: &QueryOpts) -> Result<QueryMeta> {
        let now = opts.as_of.unwrap_or_else(now_seconds);
        let track = opts.track.unwrap_or(true);
        let record_event = opts.record_event.unwrap_or(true) && self.slot_bool("recall_events", true);

        let rows: Vec<Item> = self.store.with_conn(|c| {
            let mut sql = String::from(
                "SELECT * FROM items WHERE kind != 'metric' AND tier != 'archived'",
            );
            if !opts.include_invalid {
                sql.push_str(" AND valid_from <= ?1 AND (valid_to IS NULL OR valid_to > ?1)");
            }
            if let Some(kind) = &opts.kind {
                sql.push_str(&format!(" AND kind = '{}'", kind.replace('\'', "''")));
            }
            let mut stmt = c.prepare(&sql)?;
            let mut rusqlite_rows: Vec<Item> = Vec::new();
            if opts.include_invalid {
                let mut rows = stmt.query([])?;
                while let Some(r) = rows.next()? {
                    rusqlite_rows.push(row_to_item(r)?);
                }
            } else {
                let mut rows = stmt.query(params![now])?;
                while let Some(r) = rows.next()? {
                    rusqlite_rows.push(row_to_item(r)?);
                }
            }
            Ok(rusqlite_rows)
        })?;

        let mut rows = rows;
        if opts.exclude_tainted {
            rows.retain(|r| r.tainted == 0);
        }
        if let Some(min_imp) = opts.min_importance {
            rows.retain(|r| r.importance >= min_imp);
        }
        if let Some(scope) = &opts.scope {
            rows.retain(|r| &r.scope == scope);
        }

        let quarantine: Vec<Item> = rows
            .iter()
            .filter(|r| r.tainted != 0 || r.authority == "unknown")
            .cloned()
            .collect();
        if opts.safe {
            let qids: HashSet<&str> = quarantine.iter().map(|r| r.id.as_str()).collect();
            rows.retain(|r| !qids.contains(r.id.as_str()));
        }

        let mut hits = score_items(q, &rows, now);
        // supersede demotion (subset: same-slot/entity negative supersedes positive)
        let demote = superseded_map(&rows);
        for h in hits.iter_mut() {
            if let Some(sup) = demote.get(&h.item.id) {
                h.breakdown.insert("violation".into(), Value::String("superseded".into()));
                h.score = (h.score * 0.5 * 10000.0).round() / 10000.0;
                h.breakdown.insert("superseded_by".into(), Value::String(sup.clone()));
            }
        }
        hits.sort_by(|a, b| {
            let av = a.breakdown.get("violation").is_some_and(|v| !v.is_null());
            let bv = b.breakdown.get("violation").is_some_and(|v| !v.is_null());
            av.cmp(&bv)
                .then_with(|| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.item.id.cmp(&b.item.id))
        });

        let out: Vec<Hit> = hits.into_iter().take(k).collect();
        let qid = opts
            .event_id
            .clone()
            .unwrap_or_else(|| new_id("Q", now, rand_u64()));
        let budget_used: i64 = out
            .iter()
            .map(|h| ((h.item.content.chars().count() / 2).max(1)) as i64)
            .sum();
        let mode = opts.event_mode.clone().unwrap_or_else(|| "query".to_string());

        if record_event {
            let _ = self.ledger_record(&LedgerRecord {
                recall_id: qid.clone(),
                ts: now,
                query: q.to_string(),
                mode: mode.clone(),
                scope: opts.scope.clone(),
                k: k as i64,
                selected_ids: out.iter().map(|h| h.item.id.clone()).collect(),
                scores: out.iter().map(|h| (h.score * 1e6).round() / 1e6).collect(),
                used_ids: None,
                zero_result: out.is_empty(),
                budget_used: Some(budget_used),
                dropped: 0,
                route_stats: None,
                parent_id: None,
                policy_id: Some(self.policy_snapshot(&mode)),
            });
        }
        if track {
            self.store.with_conn(|c| {
                for h in &out {
                    c.execute(
                        "UPDATE items SET access_count = access_count + 1, last_access = ?1, importance = MAX(importance, ?2) WHERE id = ?3",
                        params![now, h.item.importance, h.item.id],
                    )?;
                }
                Ok(())
            })?;
        }
        let _ = self.store.log(now, "query", None, &json!({
            "q": truncate(q, 80), "k": k, "hits": out.len(),
            "query_id": qid, "consumed": out.iter().map(|h| h.item.id.clone()).collect::<Vec<_>>(),
            "safe": opts.safe, "scope": opts.scope,
        }));
        let _ = self.store.log(now, "consume", None, &json!({
            "query_id": qid, "ids": out.iter().map(|h| h.item.id.clone()).collect::<Vec<_>>(),
        }));

        Ok(QueryMeta {
            hits: out,
            query_id: qid.clone(),
            recall_id: qid,
            safe: opts.safe,
            scope: opts.scope.clone(),
            budget_used,
            dropped_for_budget: 0,
        })
    }

    pub fn policy_snapshot(&self, mode: &str) -> String {
        let iter_min = self.slot_f64("iterative_long_min", 8.0) as i64;
        let auto = if self.slot_bool("recall_auto_context", false) { 1 } else { 0 };
        format!("{mode}|iter={iter_min}|auto={auto}")
    }

    // ------------------------------------------------------------- ledger

    /// D6.3：可在已有事务连接上写 recall_events（供 with_tx 闭包调用）。
    pub fn ledger_record_on(c: &Connection, rec: &LedgerRecord) -> Result<String> {
        let q_trunc: String = rec.query.chars().take(500).collect();
        let qhash_full = sha256_hex(&q_trunc);
        let qhash = &qhash_full[..16.min(qhash_full.len())];
        let zero = if rec.zero_result { 1 } else { 0 };
        c.execute(
            "INSERT INTO recall_events (recall_id, ts, query, query_hash, mode, scope, k, n_hits,
                selected_ids, scores, used_ids, zero_result, budget_used,
                dropped_for_budget, skipped, route_stats, parent_id, policy_id, created_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,0,?15,?16,?17,?2)",
            params![
                rec.recall_id, rec.ts, q_trunc, qhash, rec.mode, rec.scope, rec.k,
                rec.selected_ids.len() as i64,
                serde_json::to_string(&rec.selected_ids)?,
                serde_json::to_string(&rec.scores)?,
                rec.used_ids.as_ref().map(serde_json::to_string).transpose()?,
                zero,
                rec.budget_used,
                rec.dropped,
                rec.route_stats.as_ref().map(serde_json::to_string).transpose()?,
                rec.parent_id, rec.policy_id,
            ],
        )?;
        Ok(rec.recall_id.clone())
    }

    pub fn ledger_record(&self, rec: &LedgerRecord) -> Result<String> {
        self.store.with_conn(|c| Self::ledger_record_on(c, rec))
    }

    pub fn ledger_attribute(&self, recall_id: &str, used_ids: &[String]) -> Result<Map<String, Value>> {
        self.store.with_conn(|c| {
            let row: Option<(String, Option<String>)> = c
                .query_row(
                    "SELECT selected_ids, used_ids FROM recall_events WHERE recall_id=?1",
                    params![recall_id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            let Some((selected_raw, used_raw)) = row else {
                return Ok(json!({"ok": false, "reason": "unknown-recall", "recall_id": recall_id}).as_object().unwrap().clone());
            };
            let selected: Vec<String> = serde_json::from_str(&selected_raw).unwrap_or_default();
            let selected_set: HashSet<String> = selected.into_iter().collect();
            let missing: Vec<String> = used_ids.iter().filter(|u| !selected_set.contains(*u)).cloned().collect();
            if !missing.is_empty() {
                return Err(OuroError::InvalidPayload(format!(
                    "used ids not selected by {recall_id}: {missing:?}"
                )));
            }
            if let Some(existing) = &used_raw {
                let n: usize = serde_json::from_str::<Vec<Value>>(existing).map(|v| v.len()).unwrap_or(0);
                return Ok(json!({"ok": true, "already": true, "recall_id": recall_id, "used": n}).as_object().unwrap().clone());
            }
            c.execute(
                "UPDATE recall_events SET used_ids=?1 WHERE recall_id=?2",
                params![serde_json::to_string(&used_ids.to_vec())?, recall_id],
            )?;
            let now = now_seconds();
            for iid in used_ids {
                // touch only existing items
                let imp: Option<f64> = c
                    .query_row("SELECT importance FROM items WHERE id=?1", params![iid], |r| r.get(0))
                    .optional()?;
                if let Some(imp) = imp {
                    c.execute(
                        "UPDATE items SET access_count = access_count + 1, last_access = ?1, importance = MAX(importance, ?2) WHERE id = ?3",
                        params![now, imp, iid],
                    )?;
                }
            }
            Ok(json!({"ok": true, "already": false, "recall_id": recall_id, "used": used_ids.len()}).as_object().unwrap().clone())
        })
    }

    pub fn ledger_mark_effect(&self, recall_id: &str, effect: Option<f64>, status: &str) -> Result<Map<String, Value>> {
        self.store.with_conn(|c| {
            let cur = c.execute(
                "UPDATE recall_events SET later_effect=?1, effect_status=?2 WHERE recall_id=?3",
                params![effect, status, recall_id],
            )?;
            Ok(json!({"ok": cur > 0, "recall_id": recall_id}).as_object().unwrap().clone())
        })
    }

    pub fn ledger_stats(&self, mode: Option<&str>, since: Option<f64>) -> Result<Map<String, Value>> {
        self.store.with_conn(|c| {
            let mut where_clause = String::new();
            let mut bind: Vec<rusqlite::types::Value> = Vec::new();
            if let Some(m) = mode {
                where_clause.push_str(" WHERE mode = ?");
                bind.push(rusqlite::types::Value::Text(m.to_string()));
            }
            if let Some(s) = since {
                where_clause.push_str(if where_clause.is_empty() { " WHERE ts >= ?" } else { " AND ts >= ?" });
                bind.push(rusqlite::types::Value::Real(s));
            }
            let sql = format!(
                "SELECT COUNT(*), COALESCE(SUM(CASE WHEN n_hits > 0 THEN 1 ELSE 0 END),0),
                        COALESCE(SUM(CASE WHEN zero_result = 1 THEN 1 ELSE 0 END),0),
                        COALESCE(SUM(CASE WHEN skipped = 1 THEN 1 ELSE 0 END),0),
                        COALESCE(SUM(CASE WHEN used_ids IS NOT NULL THEN 1 ELSE 0 END),0),
                        COALESCE(SUM(CASE WHEN used_ids IS NOT NULL AND used_ids != '[]' THEN 1 ELSE 0 END),0),
                        COALESCE(SUM(json_array_length(selected_ids)),0), COALESCE(AVG(k),0)
                 FROM recall_events{where_clause}"
            );
            let mut stmt = c.prepare(&sql)?;
            let row = stmt.query_row(rusqlite::params_from_iter(bind.iter()), |r| {
                Ok((
                    r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, i64>(2)?,
                    r.get::<_, i64>(3)?, r.get::<_, i64>(4)?, r.get::<_, i64>(5)?,
                    r.get::<_, i64>(6)?, r.get::<_, f64>(7)?,
                ))
            })?;
            let (n, with_hits, n_zero, n_skipped, attributed, used_any, n_selected, avg_k) = row;
            let effective = n - n_skipped;
            let mut out = Map::new();
            out.insert("n_retrievals".into(), json!(n));
            out.insert("n_effective".into(), json!(effective));
            out.insert("n_skipped".into(), json!(n_skipped));
            out.insert("n_with_hits".into(), json!(with_hits));
            out.insert("n_zero".into(), json!(n_zero));
            out.insert("hit_rate".into(), if effective > 0 { json!(with_hits as f64 / effective as f64) } else { Value::Null });
            out.insert("zero_rate".into(), if effective > 0 { json!(n_zero as f64 / effective as f64) } else { Value::Null });
            out.insert("n_selected".into(), json!(n_selected));
            // PORT47 B2 parity: Python n_unique_selected (COUNT DISTINCT json_each)
            // + by_mode 分组（mode/hit_rate/n_zero），与 measure.py:156 同口径。
            let unique: i64 = if n > 0 {
                let usql = format!("SELECT COUNT(DISTINCT je.value) FROM recall_events, json_each(recall_events.selected_ids) AS je{where_clause}");
                let mut ustmt = c.prepare(&usql)?;
                ustmt.query_row(rusqlite::params_from_iter(bind.iter()), |r| r.get(0))?
            } else { 0 };
            out.insert("n_unique_selected".into(), json!(unique));
            out.insert("attributed".into(), json!(attributed));
            out.insert("used_rate".into(), if attributed > 0 { json!(used_any as f64 / attributed as f64) } else { Value::Null });
            out.insert("avg_k".into(), if n > 0 { json!(avg_k) } else { Value::Null });
            let bsql = format!("SELECT mode, COUNT(*), COALESCE(SUM(CASE WHEN n_hits > 0 THEN 1 ELSE 0 END),0), COALESCE(SUM(CASE WHEN zero_result = 1 THEN 1 ELSE 0 END),0) FROM recall_events{where_clause} GROUP BY mode ORDER BY mode");
            let mut bstmt = c.prepare(&bsql)?;
            let mut brows = bstmt.query(rusqlite::params_from_iter(bind.iter()))?;
            let mut by_mode: Vec<Value> = Vec::new();
            while let Some(r) = brows.next()? {
                let m: i64 = r.get(1)?;
                let wh: i64 = r.get(2)?;
                by_mode.push(json!({
                    "mode": r.get::<_, Option<String>>(0)?,
                    "n": m,
                    "hit_rate": if m > 0 { json!(wh as f64 / m as f64) } else { Value::Null },
                    "n_zero": r.get::<_, i64>(3)?,
                }));
            }
            drop(brows); drop(bstmt);
            out.insert("by_mode".into(), Value::Array(by_mode));
            Ok(out)
        })
    }

    pub fn replay_sweep(&self, since: Option<f64>, limit: usize) -> Result<Map<String, Value>> {
        if !self.slot_bool("replay_sweep_enabled", false) {
            return Ok(json!({
                "status": "slot_off", "by_mode": {},
                "top_mode": Value::Null, "unparsed": 0, "n_rows": 0,
            }).as_object().unwrap().clone());
        }
        #[derive(Clone)]
        struct R {
            mode: String,
            policy_id: Option<String>,
            k: i64,
            selected: String,
            used: Option<String>,
            effect_status: Option<String>,
            route_stats: Option<String>,
        }
        let rows: Vec<R> = self.store.with_conn(|c| {
            let _stmt = if let Some(since_ts) = since {
                let mut st = c.prepare(
                    "SELECT mode, policy_id, k, selected_ids, used_ids, effect_status, route_stats
                     FROM recall_events WHERE ts >= ?1 ORDER BY ts DESC LIMIT ?2",
                )?;
                let mut rs = st.query(params![since_ts, limit as i64])?;
                let mut out = Vec::new();
                while let Some(r) = rs.next()? {
                    out.push(R {
                        mode: r.get(0)?,
                        policy_id: r.get(1)?,
                        k: r.get(2)?,
                        selected: r.get(3)?,
                        used: r.get(4)?,
                        effect_status: r.get(5)?,
                        route_stats: r.get(6)?,
                    });
                }
                return Ok(out);
            } else {
                let mut st = c.prepare(
                    "SELECT mode, policy_id, k, selected_ids, used_ids, effect_status, route_stats
                     FROM recall_events ORDER BY ts DESC LIMIT ?1",
                )?;
                let mut rs = st.query(params![limit as i64])?;
                let mut out = Vec::new();
                while let Some(r) = rs.next()? {
                    out.push(R {
                        mode: r.get(0)?,
                        policy_id: r.get(1)?,
                        k: r.get(2)?,
                        selected: r.get(3)?,
                        used: r.get(4)?,
                        effect_status: r.get(5)?,
                        route_stats: r.get(6)?,
                    });
                }
                return Ok(out);
            };
            #[allow(unreachable_code)]
            Ok(vec![])
        })?;

        let mut unparsed: i64 = 0;
        for r in &rows {
            if let Some(raw) = &r.route_stats {
                if !raw.is_empty() && serde_json::from_str::<Value>(raw).is_err() {
                    unparsed += 1;
                }
            }
        }

        #[derive(Default)]
        struct Agg {
            n: i64,
            labeled: i64,
            r_sum: f64,
            u_n: i64,
            u_sum: f64,
        }
        let mut by_mode_agg: BTreeMap<String, Agg> = BTreeMap::new();
        let mut by_policy_agg: BTreeMap<String, Agg> = BTreeMap::new();
        for r in &rows {
            let (reward, used_ratio) = reward_used(r.effect_status.as_deref(), r.used.as_deref(), &r.selected, r.k);
            for (key, map) in [
                (r.mode.clone(), &mut by_mode_agg),
                (r.policy_id.clone().unwrap_or_else(|| "?".to_string()), &mut by_policy_agg),
            ] {
                let g = map.entry(key).or_default();
                g.n += 1;
                if let Some(rw) = reward {
                    g.labeled += 1;
                    g.r_sum += rw;
                }
                if let Some(ur) = used_ratio {
                    g.u_n += 1;
                    g.u_sum += ur;
                }
            }
        }
        fn agg_to_json(map: &BTreeMap<String, Agg>) -> Map<String, Value> {
            let mut out = Map::new();
            for (k2, g) in map {
                out.insert(k2.clone(), json!({
                    "n": g.n,
                    "labeled": g.labeled,
                    "reward_mean": if g.labeled > 0 { json!(g.r_sum / g.labeled as f64) } else { Value::Null },
                    "used_ratio_mean": if g.u_n > 0 { json!(g.u_sum / g.u_n as f64) } else { Value::Null },
                    "thin": g.n < 20,
                }));
            }
            out
        }
        let by_mode = agg_to_json(&by_mode_agg);
        let by_policy = agg_to_json(&by_policy_agg);
        // unlabeled 并排报告（P1-1，2026-12-16）：NULL 存量不可回填是设计口径
        // （无 consume 审计即无交付证据），分母须诚实——labeled 商之外报总量。
        let unlabeled: i64 = rows.iter().filter(|r| r.effect_status.is_none()).count() as i64;

        let mut top_mode: Option<String> = None;
        let mut best: Option<f64> = None;
        for (k2, v) in &by_mode {
            let thin = v.get("thin").and_then(|x| x.as_bool()).unwrap_or(true);
            if thin {
                continue;
            }
            if let Some(rm) = v.get("reward_mean").and_then(|x| x.as_f64()) {
                if best.is_none_or(|b| rm > b) {
                    best = Some(rm);
                    top_mode = Some(k2.clone());
                }
            }
        }

        Ok(json!({
            "status": "ok",
            "n_rows": rows.len(),
            "unlabeled": unlabeled,
            "unparsed": unparsed,
            "by_mode": by_mode,
            "by_policy": by_policy,
            "top_mode": top_mode,
        }).as_object().unwrap().clone())
    }
}

#[derive(Debug, Clone)]
pub struct LedgerRecord {
    pub recall_id: String,
    pub ts: f64,
    pub query: String,
    pub mode: String,
    pub scope: Option<String>,
    pub k: i64,
    pub selected_ids: Vec<String>,
    pub scores: Vec<f64>,
    pub used_ids: Option<Vec<String>>,
    pub zero_result: bool,
    pub budget_used: Option<i64>,
    pub dropped: i64,
    pub route_stats: Option<Value>,
    pub parent_id: Option<String>,
    pub policy_id: Option<String>,
}

fn reward_used(
    effect_status: Option<&str>,
    used_raw: Option<&str>,
    selected_raw: &str,
    k: i64,
) -> (Option<f64>, Option<f64>) {
    let reward = match effect_status {
        Some("helpful") => Some(1.0),
        Some(s) if !s.is_empty() => Some(0.0),
        _ => None,
    };
    let Some(used_raw) = used_raw else { return (reward, None) };
    let used: Vec<String> = match serde_json::from_str(used_raw) {
        Ok(v) => v,
        Err(_) => return (reward, None),
    };
    let selected: Vec<String> = match serde_json::from_str(selected_raw) {
        Ok(v) => v,
        Err(_) => return (reward, None),
    };
    if k <= 0 {
        return (reward, None);
    }
    let used_set: HashSet<String> = used.into_iter().collect();
    let sel_set: HashSet<String> = selected.into_iter().collect();
    let inter = used_set.intersection(&sel_set).count() as f64;
    (reward, Some(inter / k as f64))
}

fn add_ref_conn(conn: &Connection, from: &str, to: &str, relation: &str, weight: f64) -> Result<()> {
    conn.execute(
        "INSERT OR IGNORE INTO refs (from_id, to_id, relation, weight) VALUES (?1,?2,?3,?4)",
        params![from, to, relation, weight],
    )?;
    Ok(())
}

fn slot_relation(content: &str, polarity_val: i64, old: &Item) -> String {
    let p_old = polarity_of(&old.content);
    if polarity_val * p_old == -1 {
        return "contradictory".to_string();
    }
    let v_new = value_of(content);
    let v_old = value_of(&old.content);
    if let (Some(a), Some(b)) = (&v_new, &v_old) {
        if a != b {
            return "contradictory".to_string();
        }
    }
    // general/specific via topic bigrams (subset: compare sets)
    let tn = topic_grams(content);
    let to = topic_grams(&old.content);
    if !tn.is_empty() && !to.is_empty() {
        if tn.is_subset(&to) && tn.len() < to.len() {
            return "general".to_string();
        }
        if to.is_subset(&tn) && to.len() < tn.len() {
            return "specific".to_string();
        }
    }
    if polarity_val == 0 || p_old == 0 {
        if polarity_val != p_old {
            return "uncertain".to_string();
        }
        return "compatible".to_string();
    }
    "compatible".to_string()
}

fn topic_grams(text: &str) -> HashSet<String> {
    // Remove polarity words + digits, keep remaining concat bigrams (approx).
    let filtered: String = text
        .chars()
        .filter(|c| !c.is_ascii_digit() && !c.is_whitespace())
        .collect();
    let low = filtered.to_lowercase();
    let mut grams = HashSet::new();
    let chars: Vec<char> = low.chars().collect();
    if chars.len() > 1 {
        for w in chars.windows(2) {
            grams.insert(w.iter().collect());
        }
    } else if let Some(c) = chars.first() {
        grams.insert(c.to_string());
    }
    grams.remove("");
    grams
}

fn superseded_map(rows: &[Item]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for item in rows {
        if item.negative {
            continue;
        }
        let Some(entity) = item
            .structured
            .as_ref()
            .and_then(|v| v.get("entity"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
        else {
            continue;
        };
        let p = polarity_of(&item.content);
        if p == 0 {
            continue;
        }
        let topic = topic_grams(&item.content);
        if topic.is_empty() {
            continue;
        }
        for other in rows {
            if !other.negative {
                continue;
            }
            if other.created_at < item.created_at {
                continue;
            }
            let other_entity = other
                .structured
                .as_ref()
                .and_then(|v| v.get("entity"))
                .and_then(|v| v.as_str());
            if other_entity != Some(entity.as_str()) {
                continue;
            }
            if polarity_of(&other.content) * p != -1 {
                continue;
            }
            let overlap = topic.intersection(&topic_grams(&other.content)).count();
            if overlap >= 2 {
                if authority_rank(&other.authority) < authority_rank(&item.authority) {
                    continue;
                }
                out.insert(item.id.clone(), other.id.clone());
                break;
            }
        }
    }
    out
}

pub fn effective_importance(item: &Item) -> f64 {
    match item.importance_llm {
        None => item.importance,
        Some(llm) => item.importance.max(llm * 0.9),
    }
}

fn structure_score(item: &Item) -> f64 {
    let tier = match item.tier.as_str() {
        "long" => 1.0,
        _ => 0.5,
    };
    let access = ((item.access_count as f64 + 1.0).ln()) / (11.0f64.ln());
    let access = access.clamp(0.0, 1.0);
    let penalty = if item.negative { 0.0 } else { 1.0 };
    0.40 * item.source_trust + 0.30 * tier + 0.20 * access + 0.10 * penalty
}

pub fn violation_of(item: &Item, now: f64) -> Option<&'static str> {
    if item.negative {
        return Some("negative");
    }
    if item.tainted != 0 {
        return Some("tainted");
    }
    if let Some(vt) = item.valid_to {
        if vt <= now {
            return Some("invalid");
        }
    }
    None
}

pub fn score_items(query: &str, items: &[Item], now: f64) -> Vec<Hit> {
    let qnorm = normalize(query);
    let q2 = bigrams_normalized(&qnorm);
    if q2.is_empty() {
        return Vec::new();
    }
    struct Raw {
        idx: usize,
        relevance: f64,
        recency: f64,
        importance: f64,
        structure: f64,
        utility: f64,
        indirect: bool,
    }
    let mut raw: Vec<Raw> = Vec::new();
    for (idx, it) in items.iter().enumerate() {
        let c2: HashSet<String> = match &it.content_bg {
            Some(bg) if !bg.is_empty() => bg.split('\u{1f}').map(|s| s.to_string()).collect(),
            _ => bigrams_normalized(&normalize(&it.content)),
        };
        let rel = q2.intersection(&c2).count() as f64 / q2.len() as f64;
        // utility neutral prior (no utility file in Rust slice)
        let (utility, evidence) = (0.5f64, 0i64);
        if rel <= 0.0 && evidence < 2 {
            continue;
        }
        let hours = ((now - it.last_access) / 3600.0).max(0.0);
        raw.push(Raw {
            idx,
            relevance: rel,
            recency: (-it.decay_rate * hours).exp(),
            importance: effective_importance(it),
            structure: structure_score(it),
            utility,
            indirect: rel <= 0.0,
        });
    }
    if raw.is_empty() {
        return Vec::new();
    }
    fn minmax(rows: &mut [Raw], get: fn(&Raw) -> f64, set: fn(&mut Raw, f64)) {
        let lo = rows.iter().map(|r| get(r)).fold(f64::INFINITY, f64::min);
        let hi = rows.iter().map(|r| get(r)).fold(f64::NEG_INFINITY, f64::max);
        for r in rows.iter_mut() {
            let v = if hi > lo { (get(r) - lo) / (hi - lo) } else { 1.0 };
            set(r, v);
        }
    }
    minmax(&mut raw, |r| r.relevance, |r, v| r.relevance = v);
    minmax(&mut raw, |r| r.recency, |r, v| r.recency = v);
    minmax(&mut raw, |r| r.importance, |r, v| r.importance = v);
    minmax(&mut raw, |r| r.structure, |r, v| r.structure = v);

    let mut out: Vec<Hit> = Vec::new();
    for r in &raw {
        let it = &items[r.idx];
        let base = 0.45 * r.relevance + 0.20 * r.recency + 0.25 * r.importance + 0.10 * r.structure;
        let factor = 1.0 + 0.4 * (r.utility - 0.5);
        let total = (base * factor * 10000.0).round() / 10000.0;
        let mut breakdown = Map::new();
        breakdown.insert("relevance".into(), json!((r.relevance * 10000.0).round() / 10000.0));
        breakdown.insert("recency".into(), json!((r.recency * 10000.0).round() / 10000.0));
        breakdown.insert("importance".into(), json!((r.importance * 10000.0).round() / 10000.0));
        breakdown.insert("structure".into(), json!((r.structure * 10000.0).round() / 10000.0));
        breakdown.insert("utility".into(), json!(r.utility));
        breakdown.insert("indirect".into(), json!(r.indirect));
        match violation_of(it, now) {
            Some(v) => breakdown.insert("violation".into(), Value::String(v.to_string())),
            None => breakdown.insert("violation".into(), Value::Null),
        };
        breakdown.insert("total".into(), json!(total));
        out.push(Hit { item: it.clone(), score: total, breakdown });
    }
    out.sort_by(|a, b| {
        let av = a.breakdown.get("violation").is_some_and(|v| !v.is_null());
        let bv = b.breakdown.get("violation").is_some_and(|v| !v.is_null());
        av.cmp(&bv)
            .then_with(|| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.item.id.cmp(&b.item.id))
    });
    out
}


/// Character-bigram relevance (mirrors retrieval.relevance).
pub fn relevance_of(q: &str, content: &str) -> f64 {
    retrieval::relevance_of(q, content)
}

/// Unified hit construction (mirrors recall/views.make_hit).
pub fn make_hit(item: &Item, now: f64, relevance: f64, extra: Option<Map<String, Value>>) -> Hit {
    let hours = ((now - item.last_access) / 3600.0).max(0.0);
    let recency = (-item.decay_rate * hours).exp();
    let importance = effective_importance(item);
    let structure = retrieval::structure_score_item(item);
    let utility = 0.5f64;
    let mut b = Map::new();
    let r4 = |x: f64| (x * 10000.0).round() / 10000.0;
    b.insert("relevance".into(), json!(r4(relevance)));
    b.insert("recency".into(), json!(r4(recency)));
    b.insert("importance".into(), json!(r4(importance)));
    b.insert("structure".into(), json!(r4(structure)));
    b.insert("utility".into(), json!(utility));
    b.insert("indirect".into(), json!(false));
    match violation_of(item, now) {
        Some(v) => b.insert("violation".into(), Value::String(v.to_string())),
        None => b.insert("violation".into(), Value::Null),
    };
    if let Some(ex) = extra { for (k, v) in ex { b.insert(k, v); } }
    let score = 0.5 * importance + 0.3 * recency + 0.2 * structure;
    b.insert("total".into(), json!(r4(score)));
    Hit { item: item.clone(), score: (score * 1e6).round() / 1e6, breakdown: b }
}


/// Public id minting (Q-/M- style) shared with query_api.
pub fn rand_tag() -> u64 { rand_u64() }

pub fn new_public_id(prefix: &str, ts: f64) -> String {
    new_id(prefix, ts, rand_u64())
}

/// Superseded map (public wrapper for query_api).
pub fn superseded_map_pub(rows: &[Item]) -> HashMap<String, String> {
    superseded_map(rows)
}

/// Intent classification (Python rules.intent_of parity, zero-LLM).
pub fn intent_of(q: &str) -> &'static str {
    let t = q;
    if ["不是", "没有", "禁止", "否定", "never", "not "].iter().any(|w| t.contains(w)) { return "negation"; }
    if ["之前", "之后", "历史", "当时", "as of", "before", "after"].iter().any(|w| t.contains(w)) { return "temporal"; }
    if ["为什么", "如何", "关系", "步骤", "链路", "why", "how", "relate"].iter().any(|w| t.to_lowercase().contains(w)) { return "multi_hop"; }
    if ["哪个", "是谁", "哪里", "实体", "entity"].iter().any(|w| t.contains(w)) { return "entity_lookup"; }
    "single_hop"
}

/// Intent -> plan (Python rules.plan_of parity).
pub fn intent_plan(q: &str) -> Value {
    let intent = intent_of(q);
    let (levels, expand, k, budget): (&[&str], i64, i64, i64) = match intent {
        "multi_hop" => (&["item", "chunk"], 1, 12, 1600),
        "temporal" => (&["item", "chunk"], 0, 10, 1200),
        "negation" => (&["item"], 0, 8, 800),
        "entity_lookup" => (&["item"], 0, 6, 600),
        _ => (&["item", "chunk"], 0, 8, 1000),
    };
    json!({"intent": intent, "levels": levels, "expand": expand, "k": k, "token_budget": budget})
}

/// Retention (Python rules.retention / retention_for parity).
pub fn retention_for(kind: &str, importance: f64, decay_rate: f64, age_seconds: f64, profile: &str, access_count: i64) -> f64 {
    if profile == "weibull" {
        return retention_weibull(importance, decay_rate, age_seconds, kind, access_count);
    }
    let hours = (age_seconds / 3600.0).max(0.0);
    importance * (-decay_rate * hours).exp()
}

pub fn retention_weibull(importance: f64, decay_rate: f64, age_seconds: f64, kind: &str, access_count: i64) -> f64 {
    let beta = match kind {
        "episodic" => 1.2, "reflective" => 0.9, _ => 0.8,
    };
    let hours = (age_seconds / 3600.0).max(0.0);
    if hours <= 0.0 || decay_rate <= 0.0 { return importance; }
    let hl = (2.0f64.ln()) / decay_rate;
    let eta = hl / ((2.0f64.ln()).powf(1.0 / beta));
    let s_val = (-((hours / eta).powf(beta))).exp();
    let freq = if access_count > 0 { access_count as f64 / (1.0 + access_count as f64) } else { 0.0 };
    importance * s_val * (1.0 + 0.15 * freq)
}

pub fn should_archive_ret(tier: &str, kind: &str, ret: f64, age_days: Option<f64>, purge_after_days: f64) -> bool {
    if kind == "metric" { return false; }
    if let Some(age) = age_days { if age < purge_after_days { return false; } }
    if kind == "episodic" { return ret < 0.10; }
    if tier == "long" { return ret < 0.02; }
    ret < 0.10
}

pub fn numbers_of(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let mut j = i;
            while j < chars.len() && (chars[j].is_ascii_digit() || chars[j] == '.') { j += 1; }
            out.push(chars[i..j].iter().collect());
            i = j;
        } else { i += 1; }
    }
    out
}

fn truncate(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn normalize_and_hash_stable() {
        assert_eq!(normalize("  Hello   WORLD "), "hello world");
        assert_eq!(content_hash("Hello World"), content_hash("hello   world"));
        assert_ne!(content_hash("a"), content_hash("b"));
    }

    #[test]
    fn auto_split_deterministic() {
        let a = auto_split("group-1");
        let b = auto_split("group-1");
        assert_eq!(a, b);
        assert!(SPLITS.contains(&a));
    }
}
