use ouroboros_mem::{Config, MemoryCore, QueryOpts, Source, WriteOpts};
use serde_json::json;
use std::collections::BTreeMap;

fn src() -> Source {
    Source::new("interaction", 0.9)
}

fn cfg_on(key: &str) -> Config {
    let mut m = BTreeMap::new();
    m.insert(key.to_string(), json!(true));
    Config { map: m }
}

#[test]
fn write_then_query_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("mem.db");
    let core = MemoryCore::open(&db).unwrap();
    let r = core.write("episodic", "部署窗口是周五晚上八点", &src(), &WriteOpts::default()).unwrap();
    assert!(r.id.is_some(), "{r:?}");
    assert_eq!(r.status, "accepted");
    let hits = core.query("部署窗口", 4, &QueryOpts { track: Some(false), record_event: Some(false), ..Default::default() }).unwrap();
    assert!(!hits.is_empty());
    assert!(hits.iter().any(|h| h.item.content.contains("部署窗口")));
}

#[test]
fn duplicate_merges_not_duplicates() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("mem.db");
    let core = MemoryCore::open(&db).unwrap();
    let a = core.write("semantic", "端口是 8080", &src(), &WriteOpts::default()).unwrap();
    let b = core.write("semantic", "端口是 8080", &src(), &WriteOpts::default()).unwrap();
    assert_eq!(a.id, b.id);
    assert_eq!(b.status, "merged");
    assert_eq!(core.store.count_items().unwrap(), 1);
}

#[test]
fn split_collision_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("mem.db");
    let core = MemoryCore::open(&db).unwrap();
    let mut o1 = WriteOpts::default();
    o1.split = Some("dev".to_string());
    core.write("semantic", "碰撞测试内容", &src(), &o1).unwrap();
    let mut o2 = WriteOpts::default();
    o2.split = Some("heldout".to_string());
    let err = core.write("semantic", "碰撞测试内容", &src(), &o2);
    assert!(err.is_err());
    assert!(format!("{}", err.unwrap_err()).contains("split-collision"));
}

#[test]
fn unknown_kind_and_empty_content_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("mem.db");
    let core = MemoryCore::open(&db).unwrap();
    assert!(core.write("bogus", "x", &src(), &WriteOpts::default()).is_err());
    assert!(core.write("semantic", "   ", &src(), &WriteOpts::default()).is_err());
}

#[test]
fn ledger_attribute_flow() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("mem.db");
    let core = MemoryCore::open(&db).unwrap();
    core.write("episodic", "部署窗口是周五晚上八点", &src(), &WriteOpts::default()).unwrap();
    let meta = core.query_with_meta("部署窗口", 4, &QueryOpts { track: Some(false), ..Default::default() }).unwrap();
    assert!(!meta.hits.is_empty());
    let hit_id = meta.hits[0].item.id.clone();
    let out = core.ledger_attribute(&meta.recall_id, &[hit_id]).unwrap();
    assert_eq!(out.get("ok").and_then(|v| v.as_bool()), Some(true));
    // second attribute is idempotent no-op
    let out2 = core.ledger_attribute(&meta.recall_id, &[]).unwrap();
    assert_eq!(out2.get("already").and_then(|v| v.as_bool()), Some(true));
    // unknown id rejected
    assert!(core.ledger_attribute(&meta.recall_id, &["NOPE".to_string()]).is_err());
}

#[test]
fn ledger_mark_effect_and_stats() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("mem.db");
    let core = MemoryCore::open(&db).unwrap();
    core.write("episodic", "部署窗口是周五晚上八点", &src(), &WriteOpts::default()).unwrap();
    let meta = core.query_with_meta("部署窗口", 4, &QueryOpts { track: Some(false), ..Default::default() }).unwrap();
    core.ledger_mark_effect(&meta.recall_id, Some(1.0), "helpful").unwrap();
    let stats = core.ledger_stats(None, None).unwrap();
    assert_eq!(stats.get("n_retrievals").and_then(|v| v.as_i64()), Some(1));
}

#[test]
fn replay_sweep_slot_off_and_thin() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("mem.db");
    // slot off by default
    let core = MemoryCore::open(&db).unwrap();
    let out = core.replay_sweep(None, 100).unwrap();
    assert_eq!(out.get("status").and_then(|v| v.as_str()), Some("slot_off"));

    // slot on, seed 3 rows -> thin, no top_mode
    let core2 = MemoryCore::open_with_config(&db, cfg_on("replay_sweep_enabled"), 0.5).unwrap();
    core2.write("episodic", "部署窗口是周五晚上八点", &src(), &WriteOpts::default()).unwrap();
    for i in 0..3 {
        core2.ledger_record(&ouroboros_mem::LedgerRecord {
            recall_id: format!("by_query-{i}"), ts: 1000.0 + i as f64, query: "部署窗口".into(),
            mode: "by_query".into(), scope: None, k: 4,
            selected_ids: vec!["a".into(), "b".into()], scores: vec![0.9, 0.8],
            used_ids: Some(vec!["a".into()]), zero_result: false, budget_used: None,
            dropped: 0, route_stats: None, parent_id: None, policy_id: None,
        }).unwrap();
        core2.ledger_mark_effect(&format!("by_query-{i}"), Some(1.0), "helpful").unwrap();
    }
    let out2 = core2.replay_sweep(None, 100).unwrap();
    assert_eq!(out2.get("status").and_then(|v| v.as_str()), Some("ok"));
    let by_mode = out2.get("by_mode").unwrap();
    assert_eq!(by_mode.get("by_query").and_then(|v| v.get("thin")).and_then(|v| v.as_bool()), Some(true));
    assert!(out2.get("top_mode").unwrap().is_null());
}

#[test]
fn tree_columns_written() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("mem.db");
    let core = MemoryCore::open(&db).unwrap();
    core.write("episodic", "部署窗口是周五晚上八点", &src(), &WriteOpts::default()).unwrap();
    let trec = ouroboros_mem::LedgerRecord {
        recall_id: "TREE-1".into(), ts: 1.0, query: "q".into(), mode: "by_query".into(),
        scope: None, k: 4, selected_ids: vec![], scores: vec![], used_ids: None,
        zero_result: true, budget_used: None, dropped: 0, route_stats: None,
        parent_id: Some("PLAN-1".into()), policy_id: Some("by_query|iter=8|auto=1".into()),
    };
    core.ledger_record(&trec).unwrap();
    let (parent, policy): (String, String) = core.store.with_conn(|c| {
        Ok(c.query_row("SELECT parent_id, policy_id FROM recall_events WHERE recall_id='TREE-1'", [], |r| Ok((r.get(0)?, r.get(1)?)))?)
    }).unwrap();
    assert_eq!(parent, "PLAN-1");
    assert_eq!(policy, "by_query|iter=8|auto=1");
}

#[test]
fn old_db_migration_idempotent() {
    // Create a minimal old-schema DB with rusqlite directly, then open with MemoryCore twice.
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("old.db");
    {
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute_batch(
            "CREATE TABLE items (id TEXT PRIMARY KEY, kind TEXT NOT NULL, content TEXT NOT NULL,
              source_type TEXT NOT NULL, source_trust REAL NOT NULL, tier TEXT NOT NULL,
              importance REAL NOT NULL, confidence REAL NOT NULL, created_at REAL NOT NULL,
              last_access REAL NOT NULL, decay_rate REAL NOT NULL, hash TEXT NOT NULL);
             CREATE TABLE refs (from_id TEXT NOT NULL, to_id TEXT NOT NULL, relation TEXT NOT NULL,
              PRIMARY KEY (from_id, to_id, relation));
             CREATE TABLE item_versions (id INTEGER PRIMARY KEY AUTOINCREMENT, item_id TEXT NOT NULL,
              version INTEGER NOT NULL, content TEXT, content_hash TEXT, ts REAL NOT NULL, op TEXT, parents TEXT);
             CREATE TABLE audit (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, action TEXT NOT NULL, target TEXT, detail TEXT);
             CREATE TABLE recall_events (recall_id TEXT PRIMARY KEY, ts REAL NOT NULL, query TEXT NOT NULL,
              query_hash TEXT NOT NULL, mode TEXT NOT NULL DEFAULT 'query', scope TEXT, k INTEGER NOT NULL,
              n_hits INTEGER NOT NULL, selected_ids TEXT NOT NULL DEFAULT '[]', scores TEXT NOT NULL DEFAULT '[]',
              used_ids TEXT, zero_result INTEGER NOT NULL DEFAULT 0, budget_used INTEGER,
              dropped_for_budget INTEGER NOT NULL DEFAULT 0, later_effect REAL, effect_status TEXT,
              created_at REAL NOT NULL);
             INSERT INTO recall_events (recall_id, ts, query, query_hash, k, n_hits, created_at)
              VALUES ('OLD-1', 1.0, 'q', 'h', 4, 0, 1.0);",
        ).unwrap();
    }
    for _ in 0..2 {
        let core = MemoryCore::open(&db).unwrap();
        let has_parent = core.store.with_conn(|c| {
            let mut stmt = c.prepare("PRAGMA table_info(recall_events)")?;
            let mut rows = stmt.query([])?;
            let mut found = false;
            while let Some(r) = rows.next()? {
                let name: String = r.get(1)?;
                if name == "parent_id" || name == "policy_id" { found = true; }
            }
            Ok(found)
        }).unwrap();
        assert!(has_parent);
    }
    let core = MemoryCore::open(&db).unwrap();
    let v: Option<String> = core.store.with_conn(|c| {
        Ok(c.query_row("SELECT parent_id FROM recall_events WHERE recall_id='OLD-1'", [], |r| r.get(0)).ok().flatten())
    }).unwrap();
    assert!(v.is_none());
}

#[test]
fn consumed_ids_union_over_all_rows() {
    // P1-2 补锁（2026-12-16）：同 query_id 双 consume 行（宽+窄）须并集；
    // 旧 LIMIT 1 实现让窄行盖宽行、回填永失败。
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("mem.db");
    let core = MemoryCore::open(&db).unwrap();
    core.store.with_conn(|c| {
        c.execute(
            "INSERT INTO audit (ts, action, target, detail) VALUES (1797000000.0, 'consume', NULL, ?1)",
            rusqlite::params![r#"{"query_id":"Q-U1","ids":["M-a","M-b","M-c"]}"#])?;
        c.execute(
            "INSERT INTO audit (ts, action, target, detail) VALUES (1797000060.0, 'consume', NULL, ?1)",
            rusqlite::params![r#"{"query_id":"Q-U1","ids":["M-d","M-e"]}"#])?;
        Ok(())
    }).unwrap();
    let got = core.store.with_conn(|c| Ok(ouroboros_mem::store::consumed_ids(c, "Q-U1"))).unwrap();
    assert_eq!(got.len(), 5);
    for id in ["M-a", "M-b", "M-c", "M-d", "M-e"] {
        assert!(got.contains(id), "missing {id}");
    }
}

#[test]
fn row_to_json_maps_real_columns() {
    // P2-5 补锁：row_to_json 不再恒空——schema_links 行 dict(row) 对等。
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("mem.db");
    let core = MemoryCore::open(&db).unwrap();
    core.store.with_conn(|c| {
        c.execute(
            "INSERT INTO schema_links (id, from_item_id, to_item_id, relation, confidence, created_at) VALUES ('L1','M-a','M-b','causes',0.9,1797000000.0)",
            [])?;
        Ok(())
    }).unwrap();
    let v = core.store.with_conn(|c| {
        let mut stmt = c.prepare("SELECT * FROM schema_links WHERE id='L1'")?;
        let mut rows = stmt.query([])?;
        let r = rows.next()?.unwrap();
        Ok(ouroboros_mem::store::row_to_json(r))
    }).unwrap();
    assert_eq!(v["id"], "L1");
    assert_eq!(v["from_item_id"], "M-a");
    assert_eq!(v["relation"], "causes");
    assert!((v["confidence"].as_f64().unwrap() - 0.9).abs() < 1e-9);
}
