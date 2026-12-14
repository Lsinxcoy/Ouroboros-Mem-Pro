# Rust 托管切换验证（2026-12-14，修订）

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

## 仍待坐实（写路径，2026-12-14 21:46 更新）

- 桥侧写路径已证：隔离探针 `sync_turn`（21:24:05，`written=2`）真实落盘——items 548→551、recall_events 303→304，新增含反思条（reflect_plan_loop 在 Rust 桥下触发）。证明 Rust `write` 在 3.14 生产解释器下可用，非假设。
- 生产 finalize→sync 已证在跑：21:45:40 新会话 `91b06f06` 出现 `sync_turn skipped, reason=not_primary, written=0`——这说明 `_mirror_turn_to_memory → _sync_external_memory_for_turn → sync_all → _call_unless_stalled → provider.sync_turn` 全链已执行，插件守卫 `_primary=False` 在该会话（agent_context 非 primary）下正确短路并记账。框架侧无静默丢失：要么落盘、要么显式 skipped，均经探针与 metrics 双证。
- 21:01/21:07 两轮未落盘的原因：被网关 session hygiene 压缩接管（21:19:23–21:19:40 压缩窗口内新 agent 初始化、provider 重新 registered/activated），旧会话的 finalize→mirror 未跑完即切换；21:19:40 的「1」轮仍在进行（API call #69+，未收束）。这是长会话压缩切换的框架行为，非 Rust 故障。
- 已排除：fork 抑制（`_agent_context` 为 primary 时不触发）、作用域门（无 refused 日志）、卡死门（stall 30s/4 次阈值，日志无 stuck 警告）、`_primary` 守卫（探针已证 True 时可写、False 时显式 skipped）、`_provider_sync_accepts`（插件签名含 messages/turn_author）。
- 判据：主会话（`20261214_154828_5459ca`）当前轮收束后应出现 `sync_turn ok`（primary 会话）且 DB/WAL mtime 推进、items 增长。若仍为 skipped，则查该会话的 `agent_context` 注入值。

## 回切

删除 `config.yaml` 中 `memory.ouroboros.engine` 行（或改 `python`）后重启 Gateway 即恢复 Python 引擎；原文件备份在 `config.yaml.bak-prerust`。

## 已修的真缺陷（本轮）

1. `initialize` 中 `config` 变量遮蔽 → UnboundLocalError，插件 init failed（fail-open 到无记忆）。
2. `pyo3 0.23` 不支持 3.14 → 升级 `0.24` 并加 `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` 编译 cp314。
3. 隔离冒烟的假失败：极简 fake config.yaml 让 `load_config()` 抛错→`{}`→回退 python——生产进程不受此影响，勿据此误判。
