# Rust 托管切换验证（2026-12-14）

背景：先补 CPython 3.14 的 PyO3 桥（步骤 2），再把 Hermes 记忆切到 Rust 引擎（步骤 1）。

## 已坐实

- 桥产物：`ouroboros_mem_rust.cp311-win_amd64.pyd` 与 `cp314` 并存于插件 `rust_engine/`；生产 Gateway 跑 3.14.9，3.11 仅旧 venv 引用。
- 开关：`config.yaml` 中 `memory.ouroboros.engine: rust`，插件按 env → config → python 解析；桥导入失败自动回退 python 并记 debug 日志。
- 切换提交：Rust 仓 `96c12b2`（pyo3 0.24 + abi3 forward-compat）、Python 源仓 `57efc04`；变量遮蔽修复 `11c873c` 已推送（`_pre_cfg` 预加载，消除 `cannot access local variable 'config'`）。
- 18:29/18:30 两次 init failed 是遮蔽 bug 的症状，非桥本身问题；修复后的进程（56612→57584）日志只剩 `registered` + `activated`，无 failed、无 bridge-unavailable。

## 20:32 进程的证据链

- `registered`（20:32:17.554）→ `activated`（20:32:22.207），其间约 4.6 秒——这正是 `index_items`（402 条向量补齐到 Ollama `all-minilm:384`）的耗时，与 metrics 尾行 `12:32:22.205 index ok indexed=402` 的毫秒级对齐。
- `_index_ids` 位于 `_metrics_path` 赋值之后、`_engine` 已选定之后；它能跑通只有两条路径：(a) Rust 桥构造成功、(b) 回退 Python 核心（但进程内无 `ouroboros_mem` 包会直接 init failed，日志却无）；且 (b) 不可能产生 402 条新索引。
- 因此 20:32 时点 Rust 引擎已在生产进程内接管，并完成了向量库对齐。

## 尚未坐实（需下一轮真实对话）

- 本会话自 20:32:22 起的每个用户轮都以「继续」开头，`_memory_turn_start_and_prefetch` 在 `is_trivial_prompt` 处短路：`prefetch` 根本不被调用，无 metrics 是框架预期行为，不是故障。
- `sync_turn` 仅在整轮（含所有 tool call）结束后由后台 worker 提交；本轮持续到 API call #45+ 时尚未收束，库 mtime 停在 18:27、utility.json 停在 18:18，属未落盘而非写失败。
- 判据：下一条非 trivial 的用户消息（如带实质查询的一句话）走完后，应出现 `prefetch` metrics 行且 recall_events 新增、延迟为 Rust 路径口径；整轮结束应出现 `sync_turn ok` 行且 DB mtime 推进。

## 回切

删除 `config.yaml` 中 `memory.ouroboros.engine` 行（或改 `python`）后重启 Gateway 即恢复 Python 引擎；原文件备份在 `config.yaml.bak-prerust`。

## 已修的真缺陷（本轮）

1. `initialize` 中 `config` 变量遮蔽 → UnboundLocalError，插件 init failed（fail-open 到无记忆）。
2. `pyo3 0.23` 不支持 3.14 → 升级 `0.24` 并加 `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` 编译 cp314。
3. 隔离冒烟的假失败：极简 fake config.yaml 让 `load_config()` 抛错→`{}`→回退 python——生产进程不受此影响，勿据此误判。
