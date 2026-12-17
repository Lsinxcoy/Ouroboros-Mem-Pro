# Ouroboros Mem (Rust)

Rust 全量移植版，与 Python 版 (`E:/Ouroboros Mem`) **同一 SQLite schema 双向互通**：
Python 写的库可由 Rust 打开读写，Rust 写的库可由 Python 读取检索（已双向探针实测）。

## 状态

- 全量移植完成（第一切片 `8aae1c9` 之上的增量）：核心 schema/迁移、write/query 全参面、
  utility 账本、procedures + FGSE 验证门、maintenance/forget/consolidate、belief/identity、
  jobs、introspection、hybrid/expanded/schema 通道、recall 16 策略、reflection 四探针 +
  plan/execute、蒸馏、intelligence（contracts/entities/extractor/ingest/pages/schema/vector）、
  provider 生命周期适配、REST 分发、MCP 工具分发、eval 基准、OpenAI 兼容适配器（宿主 trait）。
- 测试：`cargo test` 共 33 通过（`test_core` 11 + `test_full` 11 + 单元 11）。
- 行数：`src/` 合计约 15,500 行（含 recall/intelligence 子包）。

## PyO3 桥（Hermes 托管）

`src/pybridge.rs`（feature `python`）把 `MemoryCore` 暴露为 Python 扩展，Hermes 记忆插件
在进程内直调（零 IPC）。与 Python 版同 SQLite schema，双向互通。

- 桥面：**121 项属性**（120 个与 Python `MemoryCore` 同名的公开方法 + `engine` 属性）。
  仅 `wrapper`（装饰器内部 helper，非 API）未桥。`bind_intelligence`（6 个宿主组件
  走 PyO3 适配器回调 Python 对象）、`apply_schema_patches` / `link_schema_units`（dict 或
  dataclass 候选体）、`verify_procedure_with_executor`（Python executor 的
  snapshot/restore/run → Rust `ProcedureExecutor`）均已桥接。
- 契约对拍：Python 仓 `tests/parity_probe.py`（只读 24 方法）、`tests/parity_b4.py`
  （写变异 7 方法 + 审计行数增量）、`tests/parity_b5.py`（维护/作业/reflect/graph/重载配置）、
  `tests/parity_c57.py`（C 组 52 方法）、`tests/parity_d4.py`（D 组 4 方法 + 适配器真接线：
  extractor→ingest_turn、embedder→index_items + NFKC 同哈希）、`tests/parity_hard.py`
  （purge(hard=True) / forget(dry_run=False)）、`tests/parity_hybrid.py`（query_hybrid_v2
  14 变体），均在**同库双副本**上双侧同调逐项比对，全绿。
- 构建（双解释器各一份 `.pyd`）：
  ```bash
  # CPython 3.14（生产 Gateway）
  PYO3_PYTHON=<py3.14.exe> PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 cargo build --features python --release
  # CPython 3.11（venv）
  PYO3_PYTHON=<py3.11.exe> cargo build --features python --release
  ```
  产物 `ouroboros_mem.dll` 改名为 `ouroboros_mem_rust.cpXY-win_amd64.pyd`，置于插件
  `rust_engine/`；仓内 `pybridge_pkg/`（cp311）与 `pybridge_pkg314/`（cp314）留档。
- 桥层纪律：不用 `expect`/`unwrap`（`7d0b900` 起清零），json 解析失败回退 `None`/`null`。
- 部署验收：`mv` 旧件 + `cp` 新件绕 Windows 占用 → 核 `md5sum` → 进程模块表命中 →
  metrics 续行且 `errors.log` 无新增 `PanicException`。

## 并发模型

单连接 `Mutex` 串行化读写（与 Python 默认 `store_thread_local` 语义等价的保守模型）。
查询路径内部回调（如 FTS 命中水合）在锁外进行，避免非重入死锁。

## 已知边界（与 Python 差异，如实记录）

- `normalize` 为真 NFKC（`unicode-normalization` crate，2026-12-16 起；对齐 Python
  `unicodedata.normalize("NFKC", …)`，content_hash 跨版本一致）。
- Vector index 为精确暴力扫描（Python 的 IVF 近似分支未移植；`ivf_nprobe` 槽默认 0
  两侧一致，设为正值时 Python 近似、Rust 仍精确——结果不劣、延迟不同）。
- `query_hybrid_v2` 的 embed 并发与 lexical 并发在 Rust 串行执行（结果等价）。
- OpenAI 适配器默认 http 传输走 `TcpStream`；https 需宿主注入 Transport hook。
- REST 为框架无关分发器（`handle_rest`），未内置 HTTP server；宿主自行监听并转发。
- utility 侧车文件 `<db>.utility.json` 与 Python 同名同格式。
- 宿主注入的 6 件组件全部真接线（`parity_d4.py` 验证）：`embedder/extractor/schema_linker/
  schema_updater` 之外，`reranker`（`query_hybrid_v2(rerank=True)` 调 `reranker.rerank`，
  原 Rust 用 `dpp_order` 顶替、已按 Python 去掉）与 `vector_index`（`index_items` 写宿主
  `upsert`；`query_hybrid_v2` 向量道先宿主 `search`，再做 `_active` + `item_vectors`
  content_hash 过滤；未绑定时走内置 SQLite 精确索引）均已消费。
- `query_hybrid_v2` 已按 Python 逐段对齐（2026-12-16）：空通道不入列、lexical `max(k,16)`、
  vector `max(k*2,16)` + allowed_item_ids(schema_on)、structured 含 slot 文本/`[:max(k,16)]`
  截断/schema_on 跳过、graph 用 `EntityGraph.expand(lexical top5, hops=1)`、schema 道
  `use_schema` 覆盖 + `schema_retrieval_weight`、RRF 缺省权重 0.0、无通道 fallback；
  `tests/parity_hybrid.py`（14 变体：plain/k8/weights/scope/use_schema/norecord/rerank）全绿。
- SQLite 连接设 `synchronous=NORMAL`（WAL 下安全；断电可能丢最近事务、库不损坏）。
- 观测槽 `perf_timings_enabled`（默认 false）：开槽后 query/hybrid_v2/recall 的 meta 追加 `timings`（相位耗时；关槽不加键）。prefetch 短缓存（TTL 30s，插件侧）。
- `gate_score` 未建模进 `Item` 结构体；桥面 `get_item` 经直读库补齐该列（键集与
  Python `_row(SELECT *)` 对齐）。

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
