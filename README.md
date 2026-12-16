# Ouroboros Mem (Rust)

Rust 全量移植版，与 Python 版 (`E:/Ouroboros Mem`) **同一 SQLite schema 双向互通**：
Python 写的库可由 Rust 打开读写，Rust 写的库可由 Python 读取检索（已双向探针实测）。

## 状态

- 全量移植完成（第一切片 `8aae1c9` 之上的增量）：核心 schema/迁移、write/query 全参面、
  utility 账本、procedures + FGSE 验证门、maintenance/forget/consolidate、belief/identity、
  jobs、introspection、hybrid/expanded/schema 通道、recall 16 策略、reflection 四探针 +
  plan/execute、蒸馏、intelligence（contracts/entities/extractor/ingest/pages/schema/vector）、
  provider 生命周期适配、REST 分发、MCP 工具分发、eval 基准、OpenAI 兼容适配器（宿主 trait）。
- 测试：`cargo test` 共 32 通过（`test_core` 10 + `test_full` 11 + 单元 11）。
- 行数：`src/` 合计约 14,000 行（含 recall/intelligence 子包）。

## 并发模型

单连接 `Mutex` 串行化读写（与 Python 默认 `store_thread_local` 语义等价的保守模型）。
查询路径内部回调（如 FTS 命中水合）在锁外进行，避免非重入死锁。

## 已知边界（与 Python 差异，如实记录）

- `normalize` 为近似实现（无真 NFKC），中文/全半角边界存在差异。
- Vector index 为精确暴力扫描（Python IVF 近似分支未移植；搜索结果等价、延迟不同）。
- `query_hybrid_v2` 的 embed 并发与 lexical 并发在 Rust 串行执行（结果等价）。
- OpenAI 适配器默认 http 传输走 `TcpStream`；https 需宿主注入 Transport hook。
- REST 为框架无关分发器（`handle_rest`），未内置 HTTP server；宿主自行监听并转发。
- utility 侧车文件 `<db>.utility.json` 与 Python 同名同格式。

## 兼容探针

```bash
python tests/python_compat.py compat_py.db
cargo run --example compat_check -- compat_py.db
cargo run --example write_probe -- compat_rust.db
```

## 构建

需要 MSVC 链接器（VS 2022 Build Tools 的 VCTools 工作负载）；`rustc/cargo 1.96`，MSVC target。

```bash
cargo test
```
