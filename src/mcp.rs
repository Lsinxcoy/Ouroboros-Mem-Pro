//! MCP stdio dispatch (Python mcp_server.py): JSON-RPC 2.0 per-line framing.
//! Tools list + handle(name, args) over MemoryCore. Transport-agnostic:
//! `handle_message` takes one parsed JSON-RPC object, returns reply value.

use crate::{MemoryCore, QueryOpts, Source, WriteOpts};
use serde_json::{json, Map, Value};

pub const SERVER_NAME: &str = "ouroboros-mem";
pub const SERVER_VERSION: &str = "0.1.0";
pub const PROTOCOL_VERSION: &str = "2024-11-05";

fn tool(name: &str, desc: &str, required: &[&str]) -> Value {
    let props = match name {
        "memory_write" => json!({"kind": {"type": "string"}, "content": {"type": "string"},
            "source": {"type": "object"}, "importance": {"type": "number"},
            "structured": {"type": "object"}, "split": {"type": "string"},
            "slot": {"type": "string"}, "scope": {"type": "string"},
            "support": {"type": "integer"}, "polarity": {"type": "integer"},
            "node_type": {"type": "string"}, "memory_type": {"type": "string"},
            "network": {"type": "string"}, "memory_tier": {"type": "string"},
            "redact": {"type": "boolean"}}),
        "memory_recall" => json!({"q": {"type": "string"}, "k": {"type": "integer"},
            "mode": {"type": "string"}, "filters": {"type": "object"},
            "session": {"type": "string"}, "goal": {"type": "string"},
            "budget": {"type": "integer"}, "safe": {"type": "boolean"},
            "unit": {"type": "string"}}),
        "memory_query" => json!({"q": {"type": "string"}, "k": {"type": "integer"},
            "filters": {"type": "object"}, "levels": {"type": "array"},
            "track": {"type": "boolean"}, "as_of": {"type": "number"},
            "include_invalid": {"type": "boolean"}, "expand": {"type": "integer"},
            "safe": {"type": "boolean"}, "scope": {"type": "string"},
            "unit": {"type": "string"}, "fusion": {"type": "string"},
            "negative_only": {"type": "boolean"}, "diversity": {"type": "boolean"}}),
        "memory_query_expanded" => json!({"q": {"type": "string"}, "k": {"type": "integer"},
            "expansion_limit": {"type": "integer"}, "max_df_ratio": {"type": "number"}}),
        "memory_query_hybrid" => json!({"q": {"type": "string"}, "k": {"type": "integer"},
            "fresh_quota": {"type": "integer"}, "return_meta": {"type": "boolean"}}),
        "memory_effect_record" => json!({"name": {"type": "string"}, "effect": {"type": "number"},
            "pair_id": {"type": "string"}, "execution_mode": {"type": "string"},
            "effect_status": {"type": "string"}, "outcome": {"type": "number"},
            "detail": {"type": "object"}}),
        "memory_effect_list" => json!({"name": {"type": "string"}, "pair_id": {"type": "string"},
            "limit": {"type": "integer"}}),
        "memory_effect_summary" => json!({"name": {"type": "string"}}),
        "memory_provenance_verify" => json!({"memory_id": {"type": "string"}}),
        "memory_provenance_chain" => json!({"memory_id": {"type": "string"}, "limit": {"type": "integer"}}),
        "memory_query_ex" => json!({"q": {"type": "string"}, "k": {"type": "integer"},
            "safe": {"type": "boolean"}, "scope": {"type": "string"}, "as_of": {"type": "number"}}),
        "memory_forget" => json!({"policy": {"type": "string"}, "dry_run": {"type": "boolean"}}),
        "memory_stats" => json!({}),
        "memory_audit" => json!({"since_ts": {"type": "number"}}),
        "memory_restore" => json!({"id": {"type": "string"}}),
        "memory_purge" => json!({"id": {"type": "string"}, "hard": {"type": "boolean"}, "reason": {"type": "string"}}),
        "memory_benchmark" => json!({}),
        "memory_update" => json!({"id": {"type": "string"}, "content": {"type": "string"},
            "source": {"type": "object"}, "reason": {"type": "string"}, "redact": {"type": "boolean"}}),
        "memory_delete" => json!({"id": {"type": "string"}, "reason": {"type": "string"}}),
        "memory_list" => json!({"scope": {"type": "string"}, "limit": {"type": "integer"}, "kind": {"type": "string"}}),
        "memory_schema" => json!({}),
        "memory_ingest" => json!({"user_text": {"type": "string"}, "assistant_text": {"type": "string"},
            "session": {"type": "string"}, "inline": {"type": "boolean"}}),
        "memory_graph" => json!({"as_of": {"type": "number"}}),
        "memory_export" => json!({"format": {"type": "string"}, "scope": {"type": "string"},
            "limit": {"type": "integer"}, "redact": {"type": "boolean"}}),
        _ => json!({}),
    };
    json!({
        "name": name, "description": desc,
        "inputSchema": {"type": "object", "required": required, "properties": props},
    })
}

pub fn tools_list() -> Vec<Value> {
    vec![
        tool("memory_write", "写入一条记忆。同内容会自动合并；冲突会按规则记录。", &["kind", "content", "source"]),
        tool("memory_recall", "统一召回（16 策略模式，失败回退 query）。", &[]),
        tool("memory_query", "向量化零依赖的确定性检索（bigram/bm25/unit/fusion）。", &["q"]),
        tool("memory_query_expanded", "首轮保留 + 扩展词追加召回。", &["q"]),
        tool("memory_query_hybrid", "bigram/BM25/结构化 exact 三路 RRF。", &["q"]),
        tool("memory_effect_record", "记录机制效果到账本。", &["name"]),
        tool("memory_effect_list", "列出机制效果账本条目。", &[]),
        tool("memory_effect_summary", "机制效果汇总。", &[]),
        tool("memory_provenance_verify", "校验来源链完整性。", &[]),
        tool("memory_provenance_chain", "读取来源链条目。", &[]),
        tool("memory_query_ex", "显式 meta 的检索（hits/quarantine/negative/vetoed）。", &["q"]),
        tool("memory_forget", "按策略遗忘（retention/selective/purge）。", &[]),
        tool("memory_stats", "库统计（计数/来源/写入放大/检索统计）。", &[]),
        tool("memory_audit", "审计日志（since_ts 起）。", &[]),
        tool("memory_restore", "恢复归档/失效条目。", &["id"]),
        tool("memory_purge", "墓碑（默认）或硬删除（hard，需已归档）。", &["id"]),
        tool("memory_benchmark", "可复现内存基准（临时库，不污染调用方数据）。", &[]),
        tool("memory_update", "更新条目内容（版本链）。", &["id", "content", "source"]),
        tool("memory_delete", "显式失效条目（不删正文）。", &["id"]),
        tool("memory_list", "列出当前有效条目。", &[]),
        tool("memory_schema", "表结构与行数。", &[]),
        tool("memory_ingest", "回合摄入（raw-first + 可选抽取）。", &[]),
        tool("memory_graph", "双时间轴图（nodes/edges）。", &[]),
        tool("memory_export", "只读导出 JSONL/Markdown。", &[]),
    ]
}

fn source_from(v: &Value) -> Source {
    serde_json::from_value::<Source>(v.clone()).unwrap_or_else(|_| Source::new("mcp", 0.6))
}

fn query_opts_from(args: &Map<String, Value>, track_default: bool) -> QueryOpts {
    let mut o = QueryOpts::default();
    o.filters = args.get("filters").and_then(|v| v.as_object()).cloned();
    o.levels = args.get("levels").and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect());
    o.track = Some(args.get("track").and_then(|v| v.as_bool()).unwrap_or(track_default));
    o.as_of = args.get("as_of").and_then(|v| v.as_f64());
    o.include_invalid = args.get("include_invalid").and_then(|v| v.as_bool()).unwrap_or(false);
    o.expand = args.get("expand").and_then(|v| v.as_i64()).unwrap_or(0).max(0) as usize;
    o.safe = args.get("safe").and_then(|v| v.as_bool()).unwrap_or(true);
    o.scope = args.get("scope").and_then(|v| v.as_str()).map(|s| s.to_string());
    if let Some(u) = args.get("unit").and_then(|v| v.as_str()) { o.unit = u.to_string(); }
    o.fusion = args.get("fusion").and_then(|v| v.as_str()).map(|s| s.to_string());
    o.negative_only = args.get("negative_only").and_then(|v| v.as_bool()).unwrap_or(false);
    o.diversity = args.get("diversity").and_then(|v| v.as_bool()).unwrap_or(false);
    o
}

pub fn handle_tool(core: &MemoryCore, name: &str, args: &Map<String, Value>) -> Result<Value, String> {
    let err = |m: String| -> Result<Value, String> { Err(m) };
    match name {
        "memory_write" => {
            let mut content = args.get("content").and_then(|v| v.as_str())
                .ok_or_else(|| "missing content".to_string())?.to_string();
            if args.get("redact").and_then(|v| v.as_bool()).unwrap_or(false) {
                content = crate::redact::redact(&content);
            }
            let kind = args.get("kind").and_then(|v| v.as_str())
                .ok_or_else(|| "missing kind".to_string())?.to_string();
            let src = args.get("source").map(|v| source_from(v))
                .ok_or_else(|| "missing source".to_string())?;
            let mut o = WriteOpts::default();
            o.importance = args.get("importance").and_then(|v| v.as_f64());
            o.structured = args.get("structured").and_then(|v| v.as_object()).cloned();
            o.split = args.get("split").and_then(|v| v.as_str()).map(|s| s.to_string());
            o.slot = args.get("slot").and_then(|v| v.as_str()).map(|s| s.to_string());
            o.scope = args.get("scope").and_then(|v| v.as_str()).map(|s| s.to_string());
            o.support = args.get("support").and_then(|v| v.as_i64());
            o.polarity = args.get("polarity").and_then(|v| v.as_i64());
            o.node_type = args.get("node_type").and_then(|v| v.as_str()).map(|s| s.to_string());
            o.memory_type = args.get("memory_type").and_then(|v| v.as_str()).map(|s| s.to_string());
            o.network = args.get("network").and_then(|v| v.as_str()).map(|s| s.to_string());
            o.memory_tier = args.get("memory_tier").and_then(|v| v.as_str()).map(|s| s.to_string());
            match core.write(&kind, &content, &src, &o) {
                Ok(r) => Ok(serde_json::to_value(&r).unwrap_or(json!({}))),
                Err(e) => err(e.to_string()),
            }
        }
        "memory_recall" => {
            let q = args.get("q").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let k = args.get("k").and_then(|v| v.as_i64()).unwrap_or(8).max(0) as usize;
            let mode = args.get("mode").and_then(|v| v.as_str());
            let mut o = query_opts_from(args, false);
            o.filters = args.get("filters").and_then(|v| v.as_object()).cloned();
            o.scope = args.get("scope").and_then(|v| v.as_str()).map(|s| s.to_string());
            if let Some(g) = args.get("goal").and_then(|v| v.as_str()) {
                let mut f = o.filters.clone().unwrap_or_default();
                f.entry("goal".to_string()).or_insert_with(|| json!(g));
                o.filters = Some(f);
            }
            Ok(core.recall(&q, k, mode, &o))
        }
        "memory_query" => {
            let q = args.get("q").and_then(|v| v.as_str())
                .ok_or_else(|| "missing q".to_string())?.to_string();
            let k = args.get("k").and_then(|v| v.as_i64()).unwrap_or(8).max(0) as usize;
            let o = query_opts_from(args, true);
            match core.query_full(&q, k, &o) {
                Ok(v) => Ok(v),
                Err(e) => err(e),
            }
        }
        "memory_query_expanded" => {
            let q = args.get("q").and_then(|v| v.as_str())
                .ok_or_else(|| "missing q".to_string())?.to_string();
            let k = args.get("k").and_then(|v| v.as_i64()).unwrap_or(8).max(0) as usize;
            let limit = args.get("expansion_limit").and_then(|v| v.as_i64()).unwrap_or(3).max(0) as usize;
            let ratio = args.get("max_df_ratio").and_then(|v| v.as_f64()).unwrap_or(0.05);
            let o = query_opts_from(args, false);
            let hits = core.query_expanded_surf(&q, k, &o, limit, ratio, None);
            Ok(Value::Array(hits.iter().map(|h| serde_json::to_value(h).unwrap()).collect()))
        }
        "memory_query_hybrid" => {
            let q = args.get("q").and_then(|v| v.as_str())
                .ok_or_else(|| "missing q".to_string())?.to_string();
            let k = args.get("k").and_then(|v| v.as_i64()).unwrap_or(8).max(0) as usize;
            let fq = args.get("fresh_quota").and_then(|v| v.as_i64()).unwrap_or(0);
            let rm = args.get("return_meta").and_then(|v| v.as_bool()).unwrap_or(false);
            let o = query_opts_from(args, false);
            Ok(core.query_hybrid_surf(&q, k, &o, rm, Some(fq), None))
        }
        "memory_effect_record" => {
            let nm = args.get("name").and_then(|v| v.as_str())
                .ok_or_else(|| "missing name".to_string())?.to_string();
            let effect = args.get("effect").and_then(|v| v.as_f64());
            let pair = args.get("pair_id").and_then(|v| v.as_str());
            let mode = args.get("execution_mode").and_then(|v| v.as_str()).unwrap_or("regular");
            let st = args.get("effect_status").and_then(|v| v.as_str());
            let outcome = args.get("outcome").and_then(|v| v.as_f64());
            let detail = args.get("detail");
            match core.record_effect_surf(&nm, effect, pair, mode, st, outcome, detail) {
                Ok(v) => Ok(v),
                Err(e) => err(e.to_string()),
            }
        }
        "memory_effect_list" => {
            let nm = args.get("name").and_then(|v| v.as_str());
            let pair = args.get("pair_id").and_then(|v| v.as_str());
            let limit = args.get("limit").and_then(|v| v.as_i64()).unwrap_or(1000).max(0) as usize;
            Ok(Value::Array(core.effects_surf(nm, pair, limit)))
        }
        "memory_effect_summary" => {
            let nm = args.get("name").and_then(|v| v.as_str());
            Ok(Value::Array(core.effect_summary_surf(nm)))
        }
        "memory_provenance_verify" => {
            let mid = args.get("memory_id").and_then(|v| v.as_str());
            Ok(core.verify_provenance_surf(mid))
        }
        "memory_provenance_chain" => {
            let mid = args.get("memory_id").and_then(|v| v.as_str()).map(|s| s.to_string());
            let limit = args.get("limit").and_then(|v| v.as_i64()).unwrap_or(1000).max(0) as usize;
            Ok(Value::Array(core.provenance_chain_surf(mid.as_deref(), limit)))
        }
        "memory_query_ex" => {
            let q = args.get("q").and_then(|v| v.as_str())
                .ok_or_else(|| "missing q".to_string())?.to_string();
            let k = args.get("k").and_then(|v| v.as_i64()).unwrap_or(8).max(0) as usize;
            let mut o = query_opts_from(args, false);
            o.track = Some(false);
            o.review_budget = 0;
            o.return_meta = true;
            match core.query_full(&q, k, &o) {
                Ok(v) => Ok(v),
                Err(e) => err(e),
            }
        }
        "memory_forget" => {
            let policy = args.get("policy").and_then(|v| v.as_str()).unwrap_or("retention");
            let dry = args.get("dry_run").and_then(|v| v.as_bool()).unwrap_or(true);
            match core.forget_surf(policy, dry) {
                Ok(v) => Ok(v),
                Err(e) => err(e.to_string()),
            }
        }
        "memory_stats" => Ok(core.stats_surf()),
        "memory_audit" => {
            let since = args.get("since_ts").and_then(|v| v.as_f64()).unwrap_or(0.0);
            Ok(Value::Array(core.audit_surf(since)))
        }
        "memory_restore" => {
            let id = args.get("id").and_then(|v| v.as_str())
                .ok_or_else(|| "missing id".to_string())?.to_string();
            Ok(core.restore_item(&id))
        }
        "memory_purge" => {
            let id = args.get("id").and_then(|v| v.as_str())
                .ok_or_else(|| "missing id".to_string())?.to_string();
            let hard = args.get("hard").and_then(|v| v.as_bool()).unwrap_or(false);
            let reason = args.get("reason").and_then(|v| v.as_str()).unwrap_or("");
            Ok(core.purge_item_surf(&id, hard, reason))
        }
        "memory_benchmark" => Ok(crate::eval::run_memory_benchmark()),
        "memory_update" => {
            let id = args.get("id").and_then(|v| v.as_str())
                .ok_or_else(|| "missing id".to_string())?.to_string();
            let mut content = args.get("content").and_then(|v| v.as_str())
                .ok_or_else(|| "missing content".to_string())?.to_string();
            if args.get("redact").and_then(|v| v.as_bool()).unwrap_or(false) {
                content = crate::redact::redact(&content);
            }
            let src = args.get("source").map(|v| source_from(v))
                .ok_or_else(|| "missing source".to_string())?;
            match core.update_item_surf(&id, &content, &src, None) {
                Ok(v) => Ok(v),
                Err(e) => err(e.to_string()),
            }
        }
        "memory_delete" => {
            let id = args.get("id").and_then(|v| v.as_str())
                .ok_or_else(|| "missing id".to_string())?.to_string();
            let reason = args.get("reason").and_then(|v| v.as_str()).unwrap_or("delete");
            match core.delete_item_surf(&id, reason) {
                Ok(v) => Ok(v),
                Err(e) => err(e.to_string()),
            }
        }
        "memory_list" => {
            let scope = args.get("scope").and_then(|v| v.as_str());
            let limit = args.get("limit").and_then(|v| v.as_i64()).map(|n| n.max(0) as usize);
            let mut rows = core.list_items_surf(scope, limit, true);
            if let Some(kind) = args.get("kind").and_then(|v| v.as_str()) {
                rows.retain(|r| r.get("kind").and_then(|v| v.as_str()) == Some(kind));
            }
            Ok(Value::Array(rows))
        }
        "memory_schema" => Ok(core.schema_info_surf()),
        "memory_ingest" => {
            let user = args.get("user_text").and_then(|v| v.as_str());
            let assistant = args.get("assistant_text").and_then(|v| v.as_str());
            let session = args.get("session").and_then(|v| v.as_str());
            let inline = args.get("inline").and_then(|v| v.as_bool()).unwrap_or(false);
            Ok(core.ingest_turn(user, assistant, None, session, inline))
        }
        "memory_graph" => {
            let as_of = args.get("as_of").and_then(|v| v.as_f64());
            Ok(core.graph_surf(as_of))
        }
        "memory_export" => {
            let fmt = args.get("format").and_then(|v| v.as_str()).unwrap_or("jsonl");
            let scope = args.get("scope").and_then(|v| v.as_str());
            let limit = args.get("limit").and_then(|v| v.as_i64()).map(|n| n.max(0) as usize);
            let redact_flag = args.get("redact").and_then(|v| v.as_bool()).unwrap_or(false);
            let items = core.list_items_surf(scope, limit, false).iter()
                .filter_map(|v| serde_json::from_value::<crate::Item>(v.clone()).ok()).collect::<Vec<_>>();
            let text = if fmt == "markdown" || fmt == "md" {
                crate::export::export_markdown(&items, scope, limit, redact_flag, "Ouroboros Mem")
            } else {
                crate::export::export_jsonl(&items, scope, limit, redact_flag)
            };
            Ok(json!({"format": if fmt == "markdown" || fmt == "md" { "markdown" } else { "jsonl" },
                      "bytes": text.len(), "text": text}))
        }
        other => err(format!("unknown tool: {other}")),
    }
}

/// Handle one JSON-RPC message. Returns Some(reply) for requests with id,
/// None for notifications. Errors follow JSON-RPC 2.0 codes.
pub fn handle_message(core: &MemoryCore, msg: &Value) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let params = msg.get("params").cloned().unwrap_or(json!({}));
    let reply = |result: Value| -> Option<Value> {
        id.as_ref().map(|i| json!({"jsonrpc": "2.0", "id": i, "result": result}))
    };
    let reply_err = |code: i64, message: &str| -> Option<Value> {
        id.as_ref().map(|i| json!({"jsonrpc": "2.0", "id": i,
            "error": {"code": code, "message": message}}))
    };
    match method.as_str() {
        "initialize" => reply(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "capabilities": {"tools": {}},
        })),
        "notifications/initialized" => None,
        "ping" => reply(json!({})),
        "tools/list" => reply(json!({"tools": tools_list()})),
        "tools/call" => {
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let arguments = params.get("arguments").and_then(|v| v.as_object()).cloned().unwrap_or_default();
            match handle_tool(core, name, &arguments) {
                Ok(result) => reply(json!({
                    "content": [{"type": "text", "text": serde_json::to_string(&result).unwrap_or_default()}],
                    "structuredContent": result,
                    "isError": false,
                })),
                Err(e) => reply(json!({
                    "content": [{"type": "text", "text": e}],
                    "isError": true,
                })),
            }
        }
        "" => reply_err(-32600, "invalid request"),
        _ => reply_err(-32601, "method not found"),
    }
}
