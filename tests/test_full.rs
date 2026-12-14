use ouroboros_mem::*;
use ouroboros_mem::intelligence::Embedder;
use serde_json::{json, Map, Value};
use std::sync::Arc;

fn open_tmp(name: &str) -> (MemoryCore, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join(name);
    let core = MemoryCore::open(&db).unwrap();
    (core, dir)
}

fn src_main() -> Source {
    let mut s = Source::new("interaction", 0.9);
    s.ref_ = Some("test:user".into());
    s
}

#[test]
fn full_query_surface_smoke() {
    let (core, _d) = open_tmp("q.db");
    let src = src_main();
    for i in 0..5 {
        let mut o = WriteOpts::default();
        o.importance = Some(0.8);
        core.write("semantic", &format!("部署窗口是周五晚上八点第{}次确认 {}", i, i), &src, &o).unwrap();
    }
    let mut qo = QueryOpts::default();
    qo.track = Some(false);
    qo.review_budget = 0;
    let hits = core.query("部署窗口", 3, &qo).unwrap();
    assert_eq!(hits.len(), 3);
    let mut qo2 = QueryOpts::default();
    qo2.track = Some(false);
    qo2.return_meta = true;
    qo2.safe = true;
    let v = core.query_full("部署窗口是周五", 3, &qo2).unwrap();
    assert!(v.get("hits").is_some());
    assert!(v.get("query_id").is_some());
    let mut qo3 = QueryOpts::default();
    qo3.track = Some(false);
    qo3.diversity = true;
    let dh = core.query("部署窗口", 3, &qo3).unwrap();
    assert_eq!(dh.len(), 3);
    let mut qo4 = QueryOpts::default();
    qo4.track = Some(false);
    qo4.filters = Some({
        let mut m = Map::new();
        m.insert("kind".into(), json!("semantic"));
        m
    });
    let fh = core.query("部署窗口", 3, &qo4).unwrap();
    assert!(fh.iter().all(|h| h.item.kind == "semantic"));
}

#[test]
fn procedures_lifecycle() {
    let (core, _d) = open_tmp("p.db");
    let src = Source::new("operator", 0.9);
    let steps = vec!["第一步检查配置".to_string(), "第二步重启服务".to_string()];
    let r = core.write_procedure("deploy-check", &steps, &src, "default", "high",
        &[], &[], "", "draft", "success", &[], &json!({}),
        &[], &[], &[], &[], None, None, None, None, 0).unwrap();
    assert!(r.get("id").is_some());
    let got = core.get_procedure("deploy-check", None).unwrap();
    assert!(!got.is_null());
    let listed = core.list_procedures(None);
    assert_eq!(listed.len(), 1);
    let app = core.apply_procedure("deploy-check", false, None);
    assert_eq!(app.get("applied").and_then(|v| v.as_bool()), Some(false));
    let app2 = core.apply_procedure("deploy-check", true, None);
    assert_eq!(app2.get("applied").and_then(|v| v.as_bool()), Some(true));
    let v = core.record_procedure_violation("deploy-check", 1, None).unwrap();
    assert_eq!(v.get("violation_count").and_then(|x| x.as_i64()), Some(1));
    let ver = core.verify_procedure("deploy-check", Some(true), false, None, None, None, None, None).unwrap();
    assert_eq!(ver.get("status").and_then(|x| x.as_str()), Some("provisional"));
}

#[test]
fn procedure_verdict_gates() {
    let (core, _d) = open_tmp("pv.db");
    let probes = json!({
        "source_replay": {"passed": true},
        "near_transfer": {"gain": 0.3},
        "falsification": {"failure_rate": 0.0},
        "regression": {"damage": 0.0},
        "boundary_contrast": {"passed": true},
        "paired": {"repairs": 2, "regressions": 0, "no_edit_flips": 0},
        "repeat": 2, "sealed": true, "matched_control": true,
    });
    let v = core.procedure_verdict(&probes, None, None, None);
    assert_eq!(v.get("status").and_then(|x| x.as_str()), Some("confirmed"));
    let bad = json!({"source_replay": {"passed": false}});
    let v2 = core.procedure_verdict(&bad, None, None, None);
    assert_eq!(v2.get("status").and_then(|x| x.as_str()), Some("contradicted"));
}

#[test]
fn forget_and_consolidate() {
    let (core, _d) = open_tmp("f.db");
    let src = src_main();
    let mut o = WriteOpts::default();
    o.importance = Some(0.05);
    o.support = Some(3);
    for i in 0..4 {
        let _ = core.write("episodic", &format!("临时记录第{}条内容需要复核处理", i), &src, &o);
    }
    let dry = core.forget_surf("retention", true).unwrap();
    assert!(dry.get("candidates").is_some());
    let cons = core.consolidate_surf(None, 20, 4);
    assert!(cons.get("chunks").is_some());
    let health = core.library_health();
    assert!(health.get("by_kind").is_some());
}

#[test]
fn hybrid_expanded_smoke() {
    let (core, _d) = open_tmp("h.db");
    let src = src_main();
    for t in ["部署端口是八零八零", "部署窗口是周五晚上", "完全不相关的另一条记录内容"] {
        core.write("semantic", t, &src, &WriteOpts::default()).unwrap();
    }
    let mut o = QueryOpts::default();
    o.track = Some(false);
    let hv = core.query_hybrid_surf("部署端口", 3, &o, false, None, None);
    assert!(hv.as_array().map(|a| !a.is_empty()).unwrap_or(false));
    let ex = core.query_expanded_surf("部署端口", 3, &o, 3, 0.05, None);
    assert!(!ex.is_empty());
    let zones = core.query_zones_surf("部署端口", 3, &o);
    assert!(zones.get("hits").is_some());
    let fused = core.query_fused_surf("部署端口", &["item"], 3, &o).unwrap();
    assert!(!fused.is_empty());
}

#[test]
fn recall_modes_smoke() {
    let (core, _d) = open_tmp("r.db");
    let src = src_main();
    for t in ["端口配置是八零八零", "窗口时间是周五晚上", "无关的另一条记录"] {
        core.write("semantic", t, &src, &WriteOpts::default()).unwrap();
    }
    for mode in ["global", "by_query", "adaptive", "beam", "confident", "decay", "diverse", "evidence", "generative", "goal_directed", "state_grounded", "causal", "hela", "iterative", "four_network", "memory_v2"] {
        let v = core.recall("端口", 3, Some(mode), &QueryOpts::default());
        assert!(v.get("hits").is_some(), "mode {mode} missing hits: {v}");
        assert!(v.get("meta").is_some(), "mode {mode} missing meta");
    }
    let empty_q = core.recall("", 3, None, &QueryOpts::default());
    assert!(empty_q.get("hits").is_some());
    let bad = core.recall("端口", 3, Some("nope_mode"), &QueryOpts::default());
    assert_eq!(bad.get("meta").and_then(|m| m.get("degraded")).and_then(|v| v.as_bool()), Some(true));
}

#[test]
fn reflect_plan_loop() {
    let dir2 = tempfile::tempdir().unwrap();
    let mut cfgmap = std::collections::BTreeMap::new();
    cfgmap.insert("reflect_network_enabled".into(), json!(true));
    cfgmap.insert("plan_enabled".into(), json!(true));
    cfgmap.insert("plan_execute_enabled".into(), json!(true));
    let cfg = Config { map: cfgmap };
    let cfg_core = MemoryCore::open_with_config(dir2.path().join("rp.db"), cfg, 0.5).unwrap();
    let _d = dir2;
    let src = src_main();
    let mut o = WriteOpts::default();
    o.structured = Some({
        let mut m = Map::new();
        m.insert("episode".into(), json!("ep1"));
        m
    });
    cfg_core.write("episodic", "部署窗口需要复核，端口已确认变更关闭状态", &src, &o).unwrap();
    let rn = crate::reflection_loop::reflect_network(&cfg_core, "部署窗口", "ep1", 3, 10);
    assert!(rn.get("status").is_some());
    let _ = cfg_core.write("reflective", "反思结论：部署窗口需要复核，矛盾已处理跨系对齐", &src, &WriteOpts::default());
    let plan = crate::reflection_loop::plan_from_reflections(&cfg_core, "ep1", "", 3);
    assert_eq!(plan.get("status").and_then(|v| v.as_str()), Some("planned"));
    let exec = crate::reflection_loop::execute_plan(&cfg_core, "ep1", -1, None);
    assert!(matches!(exec.get("status").and_then(|v| v.as_str()), Some("done") | Some("executing")));
}

#[test]
fn provider_and_rest_mcp() {
    let (core, _d) = open_tmp("pr.db");
    let src = src_main();
    core.write("semantic", "用户偏好使用深色主题界面", &src, &WriteOpts::default()).unwrap();
    let arc = Arc::new(core);
    let prov = crate::provider::MemoryProvider::new(arc.clone());
    let hits = prov.prefetch("用户偏好", None, &QueryOpts::default());
    assert!(!hits.is_empty());
    let (ok, _r) = crate::provider::should_retrieve("你好");
    assert!(!ok);
    // REST dispatch
    let resp = crate::rest::handle_rest(&arc, "GET", "/healthz", b"", None, None);
    assert_eq!(resp.status, 200);
    let resp2 = crate::rest::handle_rest(&arc, "GET", "/v1/search?q=偏好&k=3", b"", None, None);
    assert_eq!(resp2.status, 200);
    let body = format!("{{\"kind\":\"semantic\",\"content\":\"REST写入测试条目\",\"source\":{{\"type\":\"api\",\"trust\":0.6}}}}");
    let resp3 = crate::rest::handle_rest(&arc, "POST", "/v1/write", body.as_bytes(), None, None);
    assert_eq!(resp3.status, 200, "rest write: {}", String::from_utf8_lossy(&resp3.body));
    let resp4 = crate::rest::handle_rest(&arc, "GET", "/v1/search?q=REST", b"", None, Some("secret"));
    assert_eq!(resp4.status, 401);
    // MCP dispatch
    let tools = crate::mcp::tools_list();
    assert!(tools.iter().any(|t| t.get("name").and_then(|v| v.as_str()) == Some("memory_write")));
    let reply = crate::mcp::handle_message(&arc, &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
    assert!(reply.is_some());
    let call = crate::mcp::handle_message(&arc, &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "memory_stats", "arguments": {}}}));
    assert!(call.is_some());
    let init = crate::mcp::handle_message(&arc, &json!({"jsonrpc": "2.0", "id": 3, "method": "initialize"}));
    assert!(init.is_some());
}

#[test]
fn intelligence_ingest_and_pages() {
    let (core, _d) = open_tmp("i.db");
    let ex = crate::intelligence::fakes::FakeSchemaExtractor;
    let _ = core.bind_intelligence(None, Some(Box::new(ex)), None, None, None, None);
    let v = core.ingest_turn(Some("我确认端口是8080并且已部署"), Some("好的已记录端口8080部署完成"), None, Some("sess1"), true);
    assert!(v.get("written").is_some() || v.get("raw_ids").is_some());
    // entity graph via ingest entities
    let eg = crate::intelligence::entities::EntityGraph::new(&core);
    let eid = eg.upsert_entity("Alice", "person", &[]).unwrap();
    assert!(eid.starts_with("E-"));
    let looked = eg.lookup("alice", None);
    assert_eq!(looked.len(), 1);
    // pages
    let src = src_main();
    let w1 = core.write("semantic", "页面证据甲内容确认", &src, &WriteOpts::default()).unwrap();
    let id1 = w1.id.clone().unwrap();
    let page = crate::intelligence::pages::rebuild_page(&core, "topic_summary", "端口", Some(&[id1.clone()]), None);
    assert!(page.get("id").is_some(), "page: {page}");
    // fake embedder + index
    let emb = crate::intelligence::fakes::FakeEmbedder::default();
    let vecs = emb.embed(&["hello".into()]);
    assert_eq!(vecs.len(), 1);
    assert_eq!(vecs[0].len(), 16);
}

#[test]
fn eval_benchmark_passes() {
    let v = crate::eval::run_memory_benchmark();
    assert_eq!(v.get("passed").and_then(|x| x.as_bool()), Some(true), "benchmark: {v}");
}

#[test]
fn fuse_and_ops() {
    let (core, _d) = open_tmp("fo.db");
    let src = src_main();
    let mut o = WriteOpts::default();
    o.slot = Some("bench:slot:x".into());
    let a = core.write("semantic", "值是 42 已确认", &src, &o).unwrap();
    let mut o2 = WriteOpts::default();
    o2.slot = Some("bench:slot:x".into());
    let b = core.write("semantic", "补充说明已确认", &src, &o2).unwrap();
    // apply_operations ADD/NOOP
    let ops = json!([
        {"op": "ADD", "kind": "semantic", "content": "批量写入条目", "source": {"type": "operator", "trust": 0.9}},
        {"op": "NOOP"}
    ]);
    let res = core.apply_operations(ops.as_array().unwrap(), None).unwrap();
    assert_eq!(res.get("ops").and_then(|v| v.as_i64()), Some(2));
    // drift no-raw chunk
    let d = core.drift("C-nonexist");
    assert_eq!(d.get("reason").and_then(|v| v.as_str()), Some("not-found"));
    let _ = (a, b);
}
