# Ouroboros Mem 全量技术债代码级修复方案（2026-12-16）

> 范围：Rust 桥仓 `E:/Ouroboros Mem pro`（34 .rs / 14,487 行）+ Python 源仓 `E:/Ouroboros Mem`（72 .py / 134 tests）+ 生产插件 `plugins/ouroboros-mem/` + 生产库。
> 审计基线（2026-12-16 08:44 实测）：items 597 / recall 353 / audit 1868 / iv 537 / helpful 106 / NULL 247；`cargo test` 31 passed；Python 567 passed / 3 skipped / 1 xpassed；TEMP-DIAG 三文件清零。
> 设计原则：每个修复项给出 **文件:行号 / 改前 / 改后 / 验收判据 / 回滚方式**；不扩大范围，不顺手优化无关代码（llm-coding-integrity 宪法 3）。

---

## P0 — 真缺陷（发布前必修，与代码行为直接相关）

### P0-1 生产插件队列回填未同步回源仓

- **现状**：生产 `plugins/ouroboros-mem/__init__.py`（819 行）含队列化 `_pending_utility`（L534-539 入队、L596-606 排空）；源仓 `integrations/hermes_memory_provider/__init__.py`（813 行）仍为单槽版（`self._pending_utility = (str(recall_id), list(_delivered))`，`_rid, _ids = _pend`）。归一化 diff 共 24 行，全部是本次队列改动；另有一处生产删除了源仓的 `logger.debug("ouroboros sync_turn write failed: %s", exc)`（写失败 DEBUG 行），源仓保留。
- **风险**：`sync_hermes_plugin.py` 同步口径失效；按源仓覆盖生产即丢队列修复（`hybrid_v2` 回填会再断）。
- **修复（单文件同步，方向：生产→源仓）**：
  - 把生产插件 L529-539、L594-606 两段与 L671 debug 行删除逐字同步到源仓对应位置（L529-534、L589-599、L665）。
  - `logger.debug` 删除是否同步：**同步删除**（与生产一致；写失败已有 `_record` metrics 行留痕）。
- **验收**：`diff -q`（归一 CRLF 后）两文件一致；源仓 `pytest tests -k provider` 全绿；提交 `e0ad634` 之后新提交信息标注 `sync(plugin): queue backfill from prod (parity)`。
- **回滚**：`git revert` 该提交即可（纯源仓文件，不触生产）。

### P0-2 仓库内 cp314 桥过期（`pybridge_pkg314/`）

- **现状**：`pybridge_pkg314/ouroboros_mem_rust.cp314-win_amd64.pyd` md5 `4355d6ca…`，对应 `fed5a06` 之前；生产为 `8d48ce78…`（`c056f53`）。cp311 侧 `pybridge_pkg/` 已同步（`131b7c7c…`，`89b3f5c`）。
- **风险**：从仓库取 cp314 部署即回退 `8dff720`（unsendable）+ `51bc6ca`（hybrid consume）+ `c056f53`（consumed 并集）三修复。
- **修复**：从生产 `rust_engine/ouroboros_mem_rust.cp314-win_amd64.pyd` 复制到 `pybridge_pkg314/`；提交 `build(pyo3): sync cp314 bridge to c056f53`。
- **验收**：三方 md5 一致（生产 = `pybridge_pkg314` = 隔离构建记录值）；`cargo build` 产物与之同源（同 commit `c056f53` 构建）。
- **回滚**：`git revert`（二进制回退，无代码影响）。

### P0-3 侧车 helpful 恒 1.0（utility 无区分度，Layer 16 常数信号）

- **现状**：生产插件 `sync_turn`（L602）无条件 `record_utility(..., helpful=True)`；侧车 40 条目 494 retrieved / 494 helpful，helpful 率恒 1.0。消费端 `query_api.rs:241-249` 的 `utility_in_ranking` 乘子（槽默认关）读 `utility_helpful_rate`，当前恒 1.0 ⇒ 开槽后是常数放大，无排序信息。
- **根因**：框架 `sync_turn` 签名（`memory_provider.py:164-170`）不传回合结局信号；`_sync_external_memory_for_turn`（`run_agent.py:932-963`）只在非 interrupted 时调 `sync_all`，被中断轮根本不进插件——插件无法区分「正常结束」与「失败/空回复」，只能全标 helpful。
- **修复（两步，先观测后开槽）**：
  1. **插件侧（本仓，`__init__.py`）**：`sync_turn` 回填前加回合质量信号计算（纯启发式，零框架改动）：
     - `assistant_content` 为空 / 仅空白 → `helpful=False`（框架门已挡空回复，此支理论不触发，防御保留）；
     - `len(assistant_content) < 20` 且无工具痕迹（`messages` 为 `None` 或末条非 tool）→ `helpful=False`；
     - 其余 → `helpful=True`。
     改动点：L602 `helpful=True` 改为 `helpful=<computed>`；计算函数 `_turn_helpful(user_content, assistant_content, messages)` 放 `sync_turn` 同文件顶部。
  2. **桥侧（Rust `utility_api.rs:46-70`）**：`record_utility` 已支持 `helpful: bool`，无需改；但 `later_effect` 列当前全 NULL（353 行）——顺带在 `record_utility` 的 `ledger_mark_effect` 调用中传入 `effect`（已有参数，插件未传）：
     - 插件 L602 补 `effect=1.0 if helpful else 0.0`，使台账 `later_effect` 落数，`replay_sweep` 可按 effect 分组。
  3. **开槽门**：`utility_in_ranking` 保持默认关，直到侧车 helpful 率落在 [0.3, 0.9] 且样本 ≥200 条目；判据写进槽注释（`query_api.rs:240` 上方加一行注释），防后人误开。
- **验收**：隔离探针：短回复轮回填后侧车出现 `helpful < retrieved` 的条目；`cargo test` 31 passed；生产自然轮 3 轮后侧车 helpful 率 < 1.0。
- **回滚**：插件单行改回 `helpful=True` 并重启（桥不变）。

---

## P1 — 数据口径缺口（影响 `replay_sweep`/A/B 决策可信度，不影响运行）

### P1-1 NULL 存量 247 条分层处置

- **现状**：`effect_status` NULL 247 = 216 无 consume 审计 + 31 有 consume 但 `used_ids` 为空。`labeled` 商（helpful 106/353 ≈ 30%）仍偏小，但已脱离「零对齐」期。
- **处置（不做批量补标，口径下沉是伪造数据）**：
  - 216 无 consume：**保持 NULL**。依据：无审计背书，`used_ids` 是台账自报非交付证据（Layer 9 假空转）。仅在 `replay_sweep` 输出里把 `labeled_n` 与 `total_n` 并排报告（`api_surface.rs` 的 `policy_sweep_pub` 已有结构，加 `unlabeled` 字段即可，1 行）。
  - 31 有 consume、`used_ids` 空：**保持 NULL**。依据：无投递即无回填对象，这是正确的空标记，不是缺陷。
- **验收**：`replay_sweep` 返回含 `unlabeled: 247`；文档 `HOSTING_VERIFY` 补一行口径（已在 2026-12-15 晚续记录「不追溯」原则，本项只补数字）。
- **回滚**：纯输出字段，无状态变更。

### P1-2 consumed 并集修复的存量验证（已做，补锁）

- **现状**：`c056f53` 已部署；存量回填 28 条已落库（helpful 77→105）。剩余 29 条有 consume 的 NULL 均经核为 `used_ids` 空或交集为空。
- **补锁建议**：给 Rust `store.rs::consumed_ids` 加单测（`#[cfg(test)]`）：构造双 consume 行（宽 32 + 窄 5）断言并集 = 37；Python `store.py` 同名单测各一份。当前两仓测试均未覆盖此函数（`grep consumed_ids tests/` 0 命中核实待执行时确认）。
- **验收**：`cargo test` ≥32 passed；`pytest -k consumed` 出现新增用例且通过。

### P1-3 `later_effect` 全 NULL（353 行）

- **现状**：`SELECT later_effect, COUNT(*) GROUP BY 1` → 仅 `(None, 354)`。`record_utility` 的 `effect` 参数在生产路径从未传值（见 P0-3 第 2 步）。
- **修复**：与 P0-3 合并实施（插件传 `effect=1.0/0.0`）。单独验收：回填后新 recall 行 `later_effect` 非 NULL 比例 ≥90%。
- **依据**：`replay_sweep` 若按 effect 分组（`api_surface.rs:764-783` 现按 helpful 计），`later_effect` 为 NULL 时分组退化为单组——与 Layer 16「常数信号」同形态。

### P1-4 mechanism_effects 仅 1 行 exception

- **现状**：`mechanism_effects` 唯一行：`intelligence.embed / exception / {"error": "SystemError: error return without exception set"}`（ts 1797042921）。该行是 embedder 构建失败期的历史痕迹；当前 `intelligence_enabled` 路径下 embed 失败走 fail-open 返回空向量，未再写 effect。
- **处置**：**删除该行不做**（审计痕迹不可删）。改为在 `effects.rs` 写路径加注释：embed 失败属预期降级，不应记 exception（噪音）——具体落点：`hybrid.rs:325-328` embed 段失败时已有空向量回退，确认该路径不调 `record_effect`（执行时 grep 核实）。
- **验收**：grep 确认 embed 失败路径零 `record_effect` 调用；文档记一行。

---

## P2 — 工程卫生（低风险，可批量执行）

### P2-1 生产 `rust_engine/` bak 堆积（5 × 6.3M）

- 文件：`cp311.bak-pre-8dff720`、`cp314.bak-pre-8dff720`、`.bak-pre-c056f53`、`.bak-pre-fed5a06`、`.bak-pre-hybridconsume`、`.old-loaded`（共 6，含 old-loaded）。
- **修复**：保留最近 2 个（`.bak-pre-c056f53` + `.old-loaded`），其余移入 `rust_engine/archive/` 子目录（不删，防误判）。
- **验收**：`rust_engine/` 根目录仅 2 个 `.pyd` + 2 个 bak；进程模块表不受影响（无需重启，文件未被占用项）。

### P2-2 插件目录 bak（2）

- 文件：`__init__.py.bak-current-0029`、`__init__.py.bak-rustbridge`。
- **修复**：与 P0-1 同步完成后，两 bak 移入 `plugins/ouroboros-mem/archive/`。
- **验收**：插件目录根仅 `__init__.py` / `openai_embedder.py` / `plugin.yaml` / `rust_engine/` / `__pycache__`。

### P2-3 Rust 仓无远程

- **现状**：`E:/Ouroboros Mem pro` 无 remote，`89b3f5c` 纯本地（与 Python 仓同为 Lsinxcoy 账号习惯）。
- **修复**：在 GitHub 建空仓 `Ouroboros-Mem-Pro`（或并入 `Ouroboros-Mem` 的 `rust/` 子目录，二选一，推荐独立仓保持构建边界）→ `git remote add origin …` → `git push -u origin main`。
- **验收**：`git ls-remote origin HEAD` 与本地 HEAD 一致。

### P2-4 README/徽章数字滞后

- **现状**：审计时实测 Python 571 收集（567 passed + 3 skipped + 1 xpassed）；README 徽章若为 568 与实测不符。
- **修复**：执行时以当日 `pytest --collect-only -q | tail -1` 为准更新数字；Rust 侧徽章数字以 `cargo test` 尾行（31 passed）为准。
- **验收**：徽章数字与当日实测一致。

### P2-5 `store.rs::row_to_json` 恒空占位

- **现状**：`src/store.rs:18-22` 返回 `json!({})`，注释自述覆盖 tombstones/versions 透传。Python 原版对应面（`store.py` 同名函数）读实现核实：若 Python 返回真实行 JSON，Rust 为未完成移植（Layer 1 空壳）；若 Python 也恒空，则为双方一致的占位契约。
- **修复（先核后改）**：执行时 grep Python `row_to_json` 定义：
  - Python 真实现 → Rust 补真实映射（读 `rusqlite::Row` 列转 JSON），加单测；
  - Python 亦恒空 → 两侧注释同步标注「透传占位，调用方不得依赖字段」，结案。
- **验收**：调用点 `grep row_to_json` 列全（预期 tombstones/versions 两处）；补实现后跑 `cargo test`。

### P2-6 Python 侧 44 处静默 `except: pass`

- **分布**：`api.py` 15、`eval.py` 14、`store.py` 4、`reflection_loop.py` 3、`provider.py` 2，其余 6 处分散。
- **处置原则（Layer 25 分级）**：
  - 记错误到字段（`self._last_*` / `error=`）的 → 有痕迹，非缺陷，不动；
  - 真静默（无 raise/log/return/记账）→ 逐个补 `logger.debug` 一行（保持 fail-open 语义，只加可观测）。
- **执行方式**：脚本逐处提取上下文 3 行人工分级（44 处，两轮内可完）；每处改动单独提交（`fix(api): log silent degrade at Lxxx`），便于回滚定位。
- **验收**：复扫 pass-only 降至 ≤10 处且每处带注释说明为何静默合法。

### P2-7 Rust `unwrap/expect` 133 处收敛（分级，不全改）

- **分布**：`recall/mod.rs` 20、`lib.rs` 17、`openai_adapter.rs` 14、`utility_api.rs` 9、`store.rs` 9、`hybrid.rs` 6、`api_surface.rs` 6 为主。
- **高优先（桥层 6 处 `expect`）**：`pybridge.rs:21-22, 298-299, 304-305` 的 `py.import("json").expect(...)` —— 与文件头注释「bridge never panics across FFI」冲突。改为 `map_err(py_err)` 或 `unwrap_or_else` 回退 `"null"`（`to_py_value` 已有此模式，统一照此）。
- **中优先（锁 `unwrap`）**：`utility_api.rs`、`store.rs` 中 `lock().unwrap()` 在锁中毒时 panic——概率低但与「永不 panic」承诺不符；改 `unwrap_or_else(|e| e.into_inner())`（中毒恢复惯例）。
- **低优先**：其余 `unwrap_or_default` 模式已是安全形态，不动。
- **验收**：`grep expect src/pybridge.rs` 0 命中；`cargo test` 全绿。

---

## 执行序与批次

| 批次 | 内容 | 预估改动 | 验证 |
|---|---|---|---|
| B1 | P0-1 源仓同步、P0-2 cp314 同步 | 2 文件（1 文本 + 1 二进制） | diff/md5 对账、provider 测试 |
| B2 | P0-3 helpful 信号 + `later_effect` 传值 | 插件 1 处（~15 行） | 隔离探针 + 自然轮 3 轮侧车率 |
| B3 | P1-2 consumed 单测补锁（Rust+Python） | 2 测试文件 | `cargo test` / `pytest -k consumed` |
| B4 | P1-1 sweep 输出加 `unlabeled`；P1-4 embed 记账核实 | `api_surface.rs` 1 行 + grep 核实 | sweep 输出核验 |
| B5 | P2-1/P2-2 bak 归档、P2-3 推远程、P2-4 徽章 | 目录/远程/文档 | ls / ls-remote / collect-only |
| B6 | P2-5 row_to_json 核+修、P2-6 静默分级、P2-7 expect 收敛 | 逐项小提交 | 复扫计数 |

**重启点**：B2 插件改动需重启网关生效；B3/B4 的 Rust 侧（sweep 输出）需重建双桥部署 + 重启；其余批次零重启。

**诚实边界**：P1-1 的 216 条 NULL 不可回填是设计口径而非未完成项——「不补」即结论；P0-3 的 helpful 信号是启发式（短回复判低质），非真实结局信号，框架签名不支持结局透传，此为当前接口上限；P2-6 的 44 处需逐处人工分级，脚本只能初筛。
