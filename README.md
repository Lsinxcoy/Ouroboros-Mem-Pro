# Ouroboros Mem — Rust port

Rust 并行实现，目标是与 Python 版（`E:/Ouroboros Mem`）**同一 SQLite schema 互通**：
Python 写的库 Rust 能读，Rust 写的库 Python 能查（已实测双向 + 生产库副本只读打开）。

## 当前状态（第一切片）

已实现并由 `tests/test_core.rs`（9 测）+ 单元测试（2 测）验证：

- SQLite schema（items/refs/item_versions/tombstones/audit/recall_events，含 TREE 列 parent_id/policy_id）+ 幂等加列迁移（老库打开不报错、旧行新列为 NULL）
- `MemoryCore::write`：kind/split 校验、自动分边、trust 闸门（confidence/tier）、
  authority 合并只升不降、taint 传播（外部指令文本）、同 hash 去重合并、
  同 slot 冲突/取代、importance 规则分、taxonomy 解析、版本账本 + 审计行
- `MemoryCore::query`：bigram 相关度评分（与 Python `score_items` 同口径：
  relevance/recency/importance/structure + 候选集内 min-max 归一化 + violation 优先排序）、
  safe 隔离、track 时 touch、recall_events 写台账、query/consume 审计
- 召回台账：`ledger_record` / `ledger_attribute`（幂等、越界拒绝）/ `ledger_mark_effect` / `ledger_stats`
- 离线回放：`replay_sweep`（slot `replay_sweep_enabled` 默认关；双信号 reward/used_ratio 并列、thin<20 不参与最优、unparsed 披露）
- 并发：单连接 `Mutex` 串行化写路径。

## 未实现（后续切片）

embedding/BM25/扩展检索、working-state、reflection loop、轨迹蒸馏、维护 jobs、
provenance/effects 账本完整面、REST/MCP、Hermes provider、PyO3 绑定。
`normalize` 为近似实现（无真 NFKC），极少数兼容字符的 hash 可能与 Python 不同。

## 构建与测试（Windows）

需要 Rust MSVC 工具链 + Visual Studio 2022 C++ Build Tools：

```bat
cargo test
cargo run --example compat_check -- <db-path>
```

本机已验证：`cargo test` 11/11 通过；Python→Rust 与 Rust→Python 双向互读通过；
生产库副本（534 items）只读打开 + 查询命中。

## 与 Python 版的对应关系

| Python (`E:/Ouroboros Mem`) | Rust (`E:/Ouroboros Mem pro`) |
|---|---|
| `schema.py` DDL | `src/lib.rs` `schema::DDL`（子集、同结构） |
| `store.py` + `_ensure_columns` | `Store::open` 加列迁移 |
| `api.py MemoryCore.write/query` | `MemoryCore::write/query_with_meta` |
| `measure.py RecallLedger` | `ledger_*` |
| `replay.py policy_sweep` | `replay_sweep` |
