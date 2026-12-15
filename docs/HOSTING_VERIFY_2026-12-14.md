# Rust 托管切换验证（2026-12-14 起，2026-12-15 晚修订）

背景：先补 CPython 3.14 的 PyO3 桥（步骤 2），再把 Hermes 记忆切到 Rust 引擎（步骤 1）。

## 已坐实

- 桥产物：`ouroboros_mem_rust.cp311-win_amd64.pyd` 与 `cp314` 并存于插件 `rust_engine/`；生产 Gateway 跑 3.14.9，3.11 仅旧 venv 引用。进程模块表实测含 `ouroboros_mem_rust.cp314-win_amd64.pyd`。
- 开关：`config.yaml` 中 `memory.ouroboros.engine: rust`，插件按 env → config → python 解析；桥导入失败自动回退 python 并记 debug 日志。
- 切换提交：Rust 仓 `96c12b2`（pyo3 0.24 + abi3 forward-compat）、Python 源仓 `57efc04`；变量遮蔽修复 `11c873c` 已推送（`_pre_cfg` 预加载，消除 `cannot access local variable 'config'`）。
- 18:29/18:30 两次 init failed 是遮蔽 bug 的症状，非桥本身问题；修复后的进程（56612→57584）日志只剩 `registered` + `activated`，无 failed、无 bridge-unavailable。

## 20:32 进程的证据链

- `registered`（20:32:17.554）→ `activated`（20:32:22.207），其间约 4.6 秒——这正是 `index_items`（402 条向量补齐到 Ollama `all-minilm:384`）的耗时，与 metrics 尾行 `12:32:22.205 index ok indexed=402` 的毫秒级对齐。
- `_index_ids` 位于 `_metrics_path` 赋值之后、`_engine` 已选定之后；它能跑通只有两条路径：(a) Rust 桥构造成功、(b) 回退 Python 核心（但进程内无 `ouroboros_mem` 包会直接 init failed，日志却无）；且 (b) 不可能产生 402 条新索引。
- 因此 20:32 时点 Rust 引擎已在生产进程内接管，并完成了向量库对齐。

## 21:11 生产侧 prefetch 已落盘（推翻上一版「尚未坐实」）

- metrics 新增 4 行：两行是隔离探针（`bb09740c` = probe-sess3 指纹，21:10:57/58，latency 887/745ms），两行是生产会话 `e8554b40`（= `20261214_154828_5459ca` 的 sha256 指纹，21:11:41/42，latency 771/727ms），均为 `prefetch hit, mode=lexical, hits=5`。
- recall_events 新增 4 行（299→303），mode=`query`，时间戳 21:10:56–21:11:42，与 metrics 行一一对应。证明：生产网关进程里的 Rust 桥 `prefetch` 已真实执行并写台账——不是探针假象。
- 同时坐实隔离探针细节：`ENGINE: rust, use_hybrid: True, embedder: None`——即 embedder 构建失败（`No module named 'integrations'`）时走 lexical 路径，`_should_hybrid` 对两句测试问句均为 False（采样率 0.1 + 无 embedder）。这与生产日志中无 `prefetch timed out / refused` 一致：lexical 路径能正常返回 5 hits。
- 20:32–21:01 时段生产侧无 prefetch/sync 落盘的原因是本会话每条消息均为 trivial（「继续」）或整轮未收束（21:01「我该发什么消息呢」那轮持续到 API call #124+，尚未走完 finalize）。`sync_turn` 只在整轮（含全部 tool call）结束后由 `turn_finalizer._mirror_turn_to_memory` 提交，库 mtime 停在 18:27 属中途未落盘，非写失败。

## 仍待坐实（写路径，2026-12-15 00:25 更新）

- 桥侧写路径已证：隔离探针 `sync_turn`（21:24:05，`written=2`）真实落盘——items 548→551、recall_events 303→304，新增含反思条（reflect_plan_loop 在 Rust 桥下触发）。证明 Rust `write` 在 3.14 生产解释器下可用，非假设。
- 生产 finalize→sync 已证在跑：21:45:40 新会话 `91b06f06` 出现 `sync_turn skipped, reason=not_primary, written=0`——这说明 `_mirror_turn_to_memory → _sync_external_memory_for_turn → sync_all → _call_unless_stalled → provider.sync_turn` 全链已执行，插件守卫 `_primary=False` 在该会话（agent_context 非 primary）下正确短路并记账。框架侧无静默丢失：要么落盘、要么显式 skipped，均经探针与 metrics 双证。
- 21:01/21:07 两轮未落盘的原因：被网关 session hygiene 压缩接管（21:19:23–21:19:40 压缩窗口内新 agent 初始化、provider 重新 registered/activated），旧会话的 finalize→mirror 未跑完即切换；21:19:40 的「1」轮仍在进行（其后多轮工具循环至 00:01:52 才以 `text_response(finish_reason=stop)` 收束，206 次 API 调用）。
- embedder 死代码已修复（选项 2）：`_build_embedder` 原先试相对导入 `from .openai_embedder import OpenAIEmbedder`（无父包时报 `attempted relative import with no known parent package`），回退 `from integrations.embeddings import OpenAIEmbedder` 在生产进程报 `No module named 'integrations'`，两者皆失败 → 返回 None → `_index_ids` 全程短路。修复：改为按文件路径加载兄弟模块 `openai_embedder.py`（Python 源仓 `5993d10`，已同步生产插件并推送）。重启后 `_index_ids` 恢复：`index ok indexed=402` 于 18:02:06 起连续出现。
- Rust `query_hybrid_v2` 契约已修复（`fed5a06` 本地提交）：原桥恒返 list，而插件与 Python 契约要求 `return_meta=True` 时返 dict 含 `hits/recall_id/channels/weights` → 插件 `.get()` 抛 `AttributeError`、prefetch 失败返回空串。修复后 `return_meta=False` 仍返 list（兼容），`True` 返 dict 且记 `recall_id`。新桥（`ouroboros_mem.dll` md5 `a1edd0f8...`）已部署到生产 `rust_engine/`（重命名旧文件绕过 Windows 占用后放入；备份 `.bak-pre-fed5a06` 保留）；网关 pid 10064 模块表实测含新 `cp314` 路径。隔离插件探针复测：`should_hybrid=True` 时 `prefetch hit mode=hybrid_v2 hits=5`（len=1983，metrics 1017/1019 行）——hybrid 在隔离进程已通。生产自然轮次的 hybrid 落盘待下一轮核验（采样率 0.1，约 10% 命中）。
- 已排除：fork 抑制（`_agent_context` 为 primary 时不触发）、作用域门（无 refused 日志）、卡死门（stall 30s/4 次阈值，日志无 stuck 警告）、`_primary` 守卫（探针已证 True 时可写、False 时显式 skipped）、`_provider_sync_accepts`（插件签名含 messages/turn_author）、`_sync_external` 入口守卫对 00:01 收束轮的适用性（`Turn ended: text_response(finish_reason=stop)`、final_response 非空、非 interrupted、非 vetoed——四项皆不命中拦截条件）。
- 残留未坐实：主会话 00:01:52 与 00:04:26（bg-review fork）两次收束为何未产生 `sync_turn` 行。00:01 轮的 user_text 为「1」（21:19:40 插入、22 小时前）——`sync_all` 的 `_strip_skill_scaffolding` 对纯文本原样返回、「1」非 trivial（`is_trivial_prompt` 不匹配单字符数字，但 `_is_junk_turn` 在插件内对 len&lt;2 判垃圾——若 sync_turn 被调用且 written=0 应记 skipped，而 metrics 无此行）。故拦截点只可能在 `sync_all` 之前（`_sync_external` 的 `except: pass` 静默吞没、`_memory_manager` 为 None、或 `_mirror` 未被调用）。bg-review fork 的收束不写属预期（fork 抑制）。主会话收束轮这一路需在下一轮干净收束时复核（判据不变：metrics 新增 `sync_turn ok`）。
- **（2026-12-15 晚已坐实并修复，见下「2026-12-15 晚续」）** 上条「残留未坐实」的拦截点不在 `sync_all` 之前，而在桥层：`PyMemoryCore` 标 `unsendable`，`mem-sync` worker 线程首个 `core.*` 调用即 `PanicException`。
- 判据：主会话下一轮干净收束后应出现 `sync_turn ok` 且 DB/WAL mtime 推进、items 增长。embedder 修复后应出现连续 `index ok` 行（indexed>0）且 prefetch 走 hybrid（mode=hybrid_v2）。

## 回切

删除 `config.yaml` 中 `memory.ouroboros.engine` 行（或改 `python`）后重启 Gateway 即恢复 Python 引擎；原文件备份在 `config.yaml.bak-prerust`。

## 2026-12-15 晚续：写路径根因坐实与三修复

### 根因（坐实）

`PyMemoryCore` 在 `pybridge.rs` 标了 `unsendable`，PyO3 运行时断言「创建线程 == 调用线程」。Hermes 框架在 `mem-sync` 后台 worker 线程中调 `provider.sync_turn`，其首个 `core.*` 调用（`get_working_state`，插件 `__init__.py:614`）即抛 `PanicException: PyMemoryCore is unsendable, but sent to another thread`；该异常在框架 `_call_unless_stalled` 的 `finally` 中被静默吞没的外层捕获——metrics 无 `sync_turn` 行、items 不增长。隔离直调（主线程）`sync_turn ok written=2` 正常，与生产现象唯一差别就是线程。取证链（三批 TEMP-DIAG）：门闩全过 → `plugin sync_turn enter` 已打印 → 子线程直调必现 panic。TEMP-DIAG 共 34 处已全部移除，重启后日志 0 条。

### 修复

1. **桥可跨线程（`8dff720`）**：去掉 `#[pyclass(..., unsendable)]`。`inner` 是 `Arc<MemoryCore>`（内部单连接 `Mutex` 串行），本身 Send+Sync；去掉标记后 worker 线程直调可用。新 cp314 md5 `d876f1ad…` 已部署；cp311 用 3.11.16 重建同步（`e4b0323`，md5 `eb868aaf…`）。
2. **hybrid consume 审计（`51bc6ca`）**：`query_hybrid_v2_surf` 融合尾补写 `consume` 审计（`query_id=rid` 与台账同 id）；此前 hybrid 从不写 consume，`record_utility` 的 consumed 校验必然失败被吞。`cargo test` 31 passed；新 cp314 md5 `72e853cc…` 已部署（备份 `.bak-pre-hybridconsume`）。
3. **插件队列回填**：`_pending_utility` 单槽 → 队列。同轮多次 `prefetch` 不再覆盖前一份；`sync_turn` 入口排空全部回填。hybrid 与 lexical 两分支均入队（此前单槽 + hybrid 不入队双断）。

### 生产证据（2026-12-15 晚）

- 新进程 pid 51652（22:42:30）模块表命中新 cp314；重启后日志 `TEMP-DIAG` 0 条。
- 自然轮：`14:48:08.755Z prefetch hit mode=hybrid_v2` → `14:48:31.273Z sync_turn ok written=2`；`Q-1797346088-40145d19`（hybrid_v2）`effect_status` 由 NULL 变 **helpful**，`hybrid_v2 helpful` 1→2，总 helpful 59→60。任意非 trivial 的一句话即可触发本轮收束回填（trivial 短句如「继续」「1」不触发 prefetch）。
- 历史 NULL 行（279 条）不追溯回填：设计口径为「只回填本轮新投递」，consume 审计齐全但台账 effect 不补写。
- items 585，metrics 1091（22:52 口径）。

## 已修的真缺陷（本轮）

1. `initialize` 中 `config` 变量遮蔽 → UnboundLocalError，插件 init failed（fail-open 到无记忆）。
2. `pyo3 0.23` 不支持 3.14 → 升级 `0.24` 并加 `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` 编译 cp314。
3. 隔离冒烟的假失败：极简 fake config.yaml 让 `load_config()` 抛错→`{}`→回退 python——生产进程不受此影响，勿据此误判。
4. `PyMemoryCore` 标 `unsendable` → worker 线程 `sync_turn` 必 panic、被框架静默吞没（`8dff720`）。
5. `query_hybrid_v2_surf` 不写 consume 审计 → utility 回填校验永失败（`51bc6ca`）；插件 `_pending_utility` 单槽覆盖 → 同轮多份投递丢失（队列化修复）。
