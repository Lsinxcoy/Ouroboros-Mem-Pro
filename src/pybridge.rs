//! PyO3 bridge: MemoryCore exposed to Python with the exact call surface the
//! Hermes provider plugin uses (write/query/recall/prefetch-adjacent methods,
//! working_state, utility, reflect/plan, consolidate, stats, list, invalidate),
//! plus the PORT47 parity surface (B1+: read-only views first — val_items,
//! dev_items, heldout_items, items_by_split, config_view, decay_profiles).
//! Errors surface as Python RuntimeError; bridge never panics across FFI.

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyAny, PyDict};
#[cfg(feature = "python")]
use serde_json::{json, Map, Value};

#[cfg(feature = "python")]
fn py_err(e: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(e.to_string())
}

#[cfg(feature = "python")]
fn value_to_py(py: Python<'_>, v: &Value) -> PyObject {
    // D4：原生 PyO3 递归转换（替代 serde_json::to_string + python json.loads 往返）。
    // 类型契约：Null→None, Bool→bool, i64/u64→int, f64→float, String→str, Array→list, Object→dict。
    use pyo3::types::{PyDict, PyList};
    use pyo3::IntoPyObject;
    match v {
        Value::Null => py.None(),
        Value::Bool(b) => b.into_pyobject(py).map(|x| x.to_owned().into_any().unbind()).unwrap_or_else(|_| py.None()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.into_pyobject(py).map(|x| x.into_any().unbind()).unwrap_or_else(|_| py.None())
            } else if let Some(u) = n.as_u64() {
                u.into_pyobject(py).map(|x| x.into_any().unbind()).unwrap_or_else(|_| py.None())
            } else {
                n.as_f64().unwrap_or(0.0).into_pyobject(py).map(|x| x.into_any().unbind()).unwrap_or_else(|_| py.None())
            }
        }
        Value::String(s) => s.into_pyobject(py).map(|x| x.into_any().unbind()).unwrap_or_else(|_| py.None()),
        Value::Array(a) => PyList::new(py, a.iter().map(|x| value_to_py(py, x)))
            .map(|l| l.into_any().unbind()).unwrap_or_else(|_| py.None()),
        Value::Object(m) => {
            let d = PyDict::new(py);
            for (k, x) in m { let _ = d.set_item(k, value_to_py(py, x)); }
            d.into_any().unbind()
        }
    }
}

#[cfg(feature = "python")]
fn to_py_value(py: Python<'_>, v: &Value) -> PyObject {
    // P2-7: 桥层永不 panic。
    value_to_py(py, v)
}

#[cfg(feature = "python")]
fn item_from_dict(item: &Bound<'_, PyDict>) -> crate::Item {
    let parse = |k: &str, def: &str| -> String {
        item.get_item(k).ok().flatten()
            .and_then(|v| v.extract::<Option<String>>().ok().flatten())
            .unwrap_or_else(|| def.into())
    };
    let pf = |k: &str, def: f64| -> f64 {
        item.get_item(k).ok().flatten()
            .and_then(|v| v.extract::<Option<f64>>().ok().flatten())
            .unwrap_or(def)
    };
    let pi = |k: &str, def: i64| -> i64 {
        item.get_item(k).ok().flatten()
            .and_then(|v| v.extract::<Option<i64>>().ok().flatten())
            .unwrap_or(def)
    };
    crate::Item {
        id: parse("id", ""), kind: parse("kind", "semantic"), content: parse("content", ""),
        structured: item.get_item("structured").ok().flatten().and_then(|v| {
            let s: String = v.extract::<Option<String>>().ok().flatten()?;
            serde_json::from_str::<Value>(&s).ok()
        }),
        source_type: parse("source_type", "interaction"), source_ref: None,
        source_trust: pf("source_trust", 0.6), authority: parse("authority", "user"),
        provenance: None, tainted: pi("tainted", 0), tier: parse("tier", "short"),
        importance: pf("importance", 0.5), importance_llm: None,
        confidence: pf("confidence", 0.5), created_at: pf("created_at", 0.0),
        last_access: pf("last_access", 0.0), access_count: pi("access_count", 0),
        decay_rate: pf("decay_rate", 0.0),
        negative: parse("negative", "") == "1" || parse("negative", "") == "true",
        hash: parse("hash", ""), compiled_at: {
            let v = pf("compiled_at", 0.0); if v == 0.0 { None } else { Some(v) }
        },
        split: parse("split", ""), valid_from: None, valid_to: None, depth: None,
        slot: { let s = parse("slot", ""); if s.is_empty() { None } else { Some(s) } },
        polarity: pi("polarity", 0), scope: parse("scope", ""), support: pi("support", 0),
        version: pi("version", 0), node_type: parse("node_type", "fact"),
        memory_type: parse("memory_type", "normal"), network: parse("network", "semantic"),
        memory_tier: parse("memory_tier", "semantic"), skill_kind: None,
        content_bg: { let s = parse("content_bg", ""); if s.is_empty() { None } else { Some(s) } },
        schema_unit: None, protected: pi("protected", 0), archived_at: None,
        source_channel: None, gate_status: None, m_source: None,
    }
}

#[cfg(feature = "python")]
fn opt_str(m: &Bound<'_, PyDict>, k: &str) -> Option<String> {
    m.get_item(k).ok().flatten().and_then(|v| v.extract::<Option<String>>().ok().flatten())
}

#[cfg(feature = "python")]
fn opt_f64(m: &Bound<'_, PyDict>, k: &str) -> Option<f64> {
    m.get_item(k).ok().flatten().and_then(|v| v.extract::<Option<f64>>().ok().flatten())
}

#[cfg(feature = "python")]
fn opt_i64(m: &Bound<'_, PyDict>, k: &str) -> Option<i64> {
    m.get_item(k).ok().flatten().and_then(|v| v.extract::<Option<i64>>().ok().flatten())
}

#[cfg(feature = "python")]
fn opt_bool(m: &Bound<'_, PyDict>, k: &str) -> Option<bool> {
    m.get_item(k).ok().flatten().and_then(|v| v.extract::<Option<bool>>().ok().flatten())
}

#[cfg(feature = "python")]
fn opt_map(m: &Bound<'_, PyDict>, k: &str) -> Option<Map<String, Value>> {
    let item = m.get_item(k).ok().flatten()?;
    let txt = item.call_method0("__repr__").ok()?.extract::<String>().ok()?;
    // numbers/strings above already handled; fallback JSON round-trip via repr is unreliable,
    // so callers pass structured as dict -> serialize via json.dumps
    let _ = txt;
    let py = unsafe { Python::assume_gil_acquired() };
    let json_mod = py.import("json").ok()?;
    let dumped = json_mod.call_method1("dumps", (item,)).ok()?;
    let s = dumped.extract::<String>().ok()?;
    serde_json::from_str::<Map<String, Value>>(&s).ok()
}

#[cfg(feature = "python")]
fn opt_str_list(m: &Bound<'_, PyDict>, k: &str) -> Option<Vec<String>> {
    let item = m.get_item(k).ok().flatten()?;
    item.extract::<Option<Vec<String>>>().ok().flatten()
}

#[cfg(feature = "python")]
fn source_from_dict(m: &Bound<'_, PyDict>) -> crate::Source {
    let mut s = crate::Source::new(
        opt_str(m, "type").unwrap_or_else(|| "interaction".into()),
        opt_f64(m, "trust").unwrap_or(0.6),
    );
    s.ref_ = opt_str(m, "ref");
    s.session = opt_str(m, "session");
    s.tool = opt_str(m, "tool");
    s.scope = opt_str(m, "scope");
    s.parents = opt_str_list(m, "parents").unwrap_or_default();
    s.tainted = opt_bool(m, "tainted");
    s
}

#[cfg(feature = "python")]
fn query_opts_from_kwargs(kwargs: Option<&Bound<'_, PyDict>>) -> crate::QueryOpts {
    let mut o = crate::QueryOpts::default();
    let Some(kw) = kwargs else { return o };
    o.filters = opt_map(kw, "filters");
    o.levels = opt_str_list(kw, "levels");
    if let Some(t) = opt_bool(kw, "track") { o.track = Some(t); }
    o.as_of = opt_f64(kw, "as_of");
    if let Some(b) = opt_bool(kw, "include_invalid") { o.include_invalid = b; }
    if let Some(n) = opt_i64(kw, "expand") { o.expand = n.max(0) as usize; }
    if let Some(b) = opt_bool(kw, "safe") { o.safe = b; }
    o.scope = opt_str(kw, "scope");
    if let Some(u) = opt_str(kw, "unit") { o.unit = u; }
    o.fusion = opt_str(kw, "fusion");
    if let Some(b) = opt_bool(kw, "negative_only") { o.negative_only = b; }
    if let Some(b) = opt_bool(kw, "diversity") { o.diversity = b; }
    if let Some(b) = opt_bool(kw, "return_meta") { o.return_meta = b; }
    if let Some(n) = opt_i64(kw, "review_budget") { o.review_budget = n.max(0) as usize; }
    o
}

#[cfg(feature = "python")]
#[pyclass(name = "MemoryCore", module = "ouroboros_mem_rust")]
pub struct PyMemoryCore {
    inner: std::sync::Arc<crate::MemoryCore>,
}

#[cfg(feature = "python")]
impl PyMemoryCore {
    fn core(&self) -> &crate::MemoryCore { &self.inner }
}

#[cfg(feature = "python")]
#[pymethods]
impl PyMemoryCore {
    #[new]
    #[pyo3(signature = (db_path, config=None, embedder_config=None))]
    fn new(db_path: String, config: Option<&Bound<'_, PyDict>>, embedder_config: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut cfg = crate::Config::default();
        if let Some(c) = config {
            for (k, v) in c.iter() {
                if let Ok(key) = k.extract::<String>() {
                    let py = c.py();
                    let json_mod = py.import("json").map_err(|e| py_err(e))?;
                    let dumped = json_mod.call_method1("dumps", (v,)).map_err(|e| py_err(e))?;
                    let s: String = dumped.extract().map_err(|e| py_err(e))?;
                    if let Ok(val) = serde_json::from_str::<Value>(&s) {
                        cfg.map.insert(key, val);
                    }
                }
            }
        }
        let core = crate::MemoryCore::open_with_config(&db_path, cfg, 0.5)
            .map_err(|e| py_err(e))?;
        if let Some(ec) = embedder_config {
            let model = opt_str(ec, "model").unwrap_or_default();
            let base_url = opt_str(ec, "base_url").unwrap_or_else(|| "http://127.0.0.1:11434/v1".into());
            let dim = opt_i64(ec, "dim").unwrap_or(384).max(1) as usize;
            let api_key = opt_str(ec, "api_key").filter(|s| !s.is_empty());
            let timeout = opt_f64(ec, "timeout").unwrap_or(30.0);
            let batch_size = opt_i64(ec, "batch_size").unwrap_or(32).max(1) as usize;
            if !model.is_empty() {
                if let Ok(emb) = crate::openai_adapter::OpenAIEmbedder::new(
                    &base_url, &model, dim, api_key, timeout, batch_size, true, 2, 0.25, None,
                ) {
                    let _ = core.bind_intelligence(Some(Box::new(emb)), None, None, None, None, None);
                }
            }
        }
        Ok(Self { inner: std::sync::Arc::new(core) })
    }

    fn __repr__(&self) -> String { "MemoryCore(rust)".to_string() }

    #[getter]
    fn engine(&self) -> &'static str { "rust" }

    fn _clock(&self) -> f64 { crate::now_seconds() }

    fn _slot<'py>(&self, py: Python<'py>, key: &str, default: &Bound<'py, PyAny>) -> PyResult<PyObject> {
        let v = self.core().config.map.get(key).cloned();
        match v {
            Some(val) => Ok(to_py_value(py, &val)),
            None => Ok(default.clone().unbind()),
        }
    }

    #[pyo3(signature = (kind, content, source=None, importance=None, structured=None, split=None, slot=None, scope=None, support=None, polarity=None, node_type=None, memory_type=None, network=None, memory_tier=None))]
    #[allow(clippy::too_many_arguments)]
    fn write(
        &self, py: Python<'_>,
        kind: String, content: String,
        source: Option<&Bound<'_, PyDict>>,
        importance: Option<f64>, structured: Option<&Bound<'_, PyDict>>,
        split: Option<String>, slot: Option<String>, scope: Option<String>,
        support: Option<i64>, polarity: Option<i64>,
        node_type: Option<String>, memory_type: Option<String>,
        network: Option<String>, memory_tier: Option<String>,
    ) -> PyResult<PyObject> {
        let src = source.map(source_from_dict).unwrap_or_else(|| crate::Source::new("interaction", 0.6));
        let mut o = crate::WriteOpts::default();
        o.importance = importance;
        o.structured = structured.and_then(|_| {
            let py2 = py;
            let json_mod = py2.import("json").ok()?;
            let s = json_mod.call_method1("dumps", (structured.unwrap(),)).ok()?.extract::<String>().ok()?;
            serde_json::from_str::<Map<String, Value>>(&s).ok()
        });
        o.split = split;
        o.slot = slot;
        o.scope = scope;
        o.support = support;
        o.polarity = polarity;
        o.node_type = node_type;
        o.memory_type = memory_type;
        o.network = network;
        o.memory_tier = memory_tier;
        let r = self.core().write(&kind, &content, &src, &o).map_err(|e| py_err(e))?;
        let v = serde_json::to_value(&r).map_err(|e| py_err(e))?;
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (q, k=8, **kwargs))]
    fn query(&self, py: Python<'_>, q: String, k: usize, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyObject> {
        let o = query_opts_from_kwargs(kwargs);
        // P4 / D5.1：纯 Rust 段释放 GIL，避免一次查询把整个 gateway 的其他线程堵住。
        let res = py.allow_threads(|| self.core().query_full(&q, k, &o));
        match res {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (q="", k=8, mode=None, **kwargs))]
    fn recall(&self, py: Python<'_>, q: &str, k: usize, mode: Option<&str>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyObject> {
        // kwargs may carry goal/session/working_state/filters/scope/budget/safe/unit
        let mut o = query_opts_from_kwargs(kwargs);
        if let Some(kw) = kwargs {
            o.scope = opt_str(kw, "scope").or(o.scope);
            if let Some(u) = opt_str(kw, "unit") { o.unit = u; }
            if let Some(b) = opt_bool(kw, "safe") { o.safe = b; }
        }
        let v = py.allow_threads(|| self.core().recall(q, k, mode, &o));
        // Plugin expects object with .hits/.meta/.text (attribute access).
        let hits = v.get("hits").cloned().unwrap_or(json!([]));
        let meta = v.get("meta").cloned().unwrap_or(json!({}));
        let text = v.get("text").cloned().unwrap_or(Value::Null);
        let obj = py.import("types").map_err(|e| py_err(e))?
            .call_method0("SimpleNamespace").map_err(|e| py_err(e))?;
        obj.setattr("hits", to_py_value(py, &hits)).map_err(|e| py_err(e))?;
        obj.setattr("meta", to_py_value(py, &meta)).map_err(|e| py_err(e))?;
        obj.setattr("text", to_py_value(py, &text)).map_err(|e| py_err(e))?;
        Ok(obj.unbind())
    }

    #[pyo3(signature = (q, k=8, **kwargs))]
    fn query_hybrid_v2(&self, py: Python<'_>, q: String, k: usize, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyObject> {
        let mut o = query_opts_from_kwargs(kwargs);
        if let Some(kw) = kwargs {
            if let Some(b) = opt_bool(kw, "safe") { o.safe = b; }
            if let Some(b) = opt_bool(kw, "return_meta") { o.return_meta = b; }
            o.scope = opt_str(kw, "scope").or(o.scope);
            o.as_of = opt_f64(kw, "as_of").or(o.as_of);
        } else {
            o.safe = true;
        }
        let weights = kwargs.and_then(|kw| {
            let item = kw.get_item("weights").ok().flatten()?;
            let py2 = py;
            let json_mod = py2.import("json").ok()?;
            let s = json_mod.call_method1("dumps", (item,)).ok()?.extract::<String>().ok()?;
            serde_json::from_str::<Value>(&s).ok()
        });
        let use_schema = kwargs.and_then(|kw| opt_bool(kw, "use_schema"));
        let rerank_flag = kwargs.and_then(|kw| opt_bool(kw, "rerank")).unwrap_or(false);
        let record_event = kwargs.and_then(|kw| opt_bool(kw, "record_event")).unwrap_or(true);
        let v = py.allow_threads(|| self.core().query_hybrid_v2_surf(&q, k, &o, weights.as_ref(), use_schema, rerank_flag, record_event));
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (user_text=None, assistant_text=None, session=None, inline=false, session_id=None, source=None, extractor=None))]
    #[allow(clippy::too_many_arguments)]
    fn ingest_turn(&self, py: Python<'_>, user_text: Option<String>, assistant_text: Option<String>,
                   session: Option<String>, inline: bool, session_id: Option<String>,
                   source: Option<&Bound<'_, PyDict>>, extractor: Option<&Bound<'_, PyAny>>) -> PyResult<PyObject> {
        // PORT47 D 组：与 Python 参数面齐平（session_id/source/extractor 均可传）。
        if let Some(ex) = extractor {
            self.core().bind_intelligence(None, Some(Box::new(PyExtractorAdapter::new(ex))), None, None, None, None);
        }
        let sess = session_id.or(session);
        let src_val: Option<Value> = source.and_then(|d| py_obj_to_value(py, d.as_any()));
        let v = self.core().ingest_turn(user_text.as_deref(), assistant_text.as_deref(),
                                         src_val.as_ref(), sess.as_deref(), inline);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (item_ids=None, model_id=None))]
    fn index_items(&self, py: Python<'_>, item_ids: Option<Vec<String>>, model_id: Option<String>) -> PyResult<PyObject> {
        let ids = item_ids.unwrap_or_default();
        let ids_ref: &[String] = if ids.is_empty() { &[] } else { &ids };
        let v = self.core().index_items(ids_ref, model_id.as_deref());
        Ok(to_py_value(py, &v))
    }

    fn attribute_recall(&self, py: Python<'_>, recall_id: String, used_ids: Vec<String>) -> PyResult<PyObject> {
        match self.core().ledger_attribute(&recall_id, &used_ids) {
            Ok(m) => Ok(to_py_value(py, &Value::Object(m))),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (item_ids, helpful=true, query_id=None, effect=None, status=None))]
    fn record_utility(&self, py: Python<'_>, item_ids: Vec<String>, helpful: bool, query_id: Option<String>, effect: Option<f64>, status: Option<String>) -> PyResult<PyObject> {
        match self.core().record_utility(&item_ids, helpful, query_id.as_deref(), effect, status.as_deref()) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    fn get_working_state(&self, py: Python<'_>, session: String) -> PyResult<PyObject> {
        match self.core().get_working_state_pub(&session) {
            Some(v) => Ok(to_py_value(py, &v)),
            None => Ok(py.None()),
        }
    }

    #[pyo3(signature = (session, goal=None, state=None))]
    fn update_working_state(&self, py: Python<'_>, session: String, goal: Option<&Bound<'_, PyAny>>, state: Option<&Bound<'_, PyAny>>) -> PyResult<PyObject> {
        let goal_val: Option<Value> = goal.map(|g| {
            // P2-7: json dumps 失败回退 null（不 expect panic 跨 FFI）
            let py2 = py;
            let s = py2.import("json").ok()
                .and_then(|m| m.call_method1("dumps", (g,)).ok())
                .and_then(|o| o.extract::<String>().ok())
                .unwrap_or_else(|| "null".into());
            serde_json::from_str::<Value>(&s).unwrap_or(Value::Null)
        });
        let state_val: Option<Value> = state.map(|s| {
            let py2 = py;
            let txt = py2.import("json").ok()
                .and_then(|m| m.call_method1("dumps", (s,)).ok())
                .and_then(|o| o.extract::<String>().ok())
                .unwrap_or_else(|| "{}".into());
            serde_json::from_str::<Value>(&txt).unwrap_or(json!({}))
        });
        let goal_ref = goal_val.as_ref();
        let state_ref = state_val.as_ref();
        let v = self.core().update_working_state_pub(&session, goal_ref, state_ref);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (query, session="", num_reflections=3, top_k=8))]
    fn reflect_network(&self, py: Python<'_>, query: String, session: &str, num_reflections: usize, top_k: usize) -> PyResult<PyObject> {
        let v = crate::reflection_loop::reflect_network(self.core(), &query, session, num_reflections, top_k);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (session, goal="", num_plans=3))]
    fn plan_from_reflections(&self, py: Python<'_>, session: String, goal: &str, num_plans: usize) -> PyResult<PyObject> {
        let v = crate::reflection_loop::plan_from_reflections(self.core(), &session, goal, num_plans);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (episode_id=None))]
    fn consolidate(&self, py: Python<'_>, episode_id: Option<String>) -> PyResult<PyObject> {
        let v = self.core().consolidate_surf(episode_id.as_deref(), 20, 4);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (scope=None, limit=None, kind=None))]
    fn list_items(&self, py: Python<'_>, scope: Option<String>, limit: Option<usize>, kind: Option<String>) -> PyResult<PyObject> {
        let mut rows = self.core().list_items_surf(scope.as_deref(), limit, true);
        if let Some(k) = kind {
            rows.retain(|r| r.get("kind").and_then(|v| v.as_str()) == Some(k.as_str()));
        }
        Ok(to_py_value(py, &Value::Array(rows)))
    }

    fn stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        let v = self.core().stats_surf();
        Ok(to_py_value(py, &v))
    }

    // ---- PORT47 B1/B2 样板：只读视图六方法（与 Python 契约面对拍） ----
    fn val_items(&self, py: Python<'_>) -> PyResult<PyObject> {
        let rows = self.core().val_items_surf();
        let v = serde_json::to_value(&rows).map_err(|e| py_err(e))?;
        Ok(to_py_value(py, &v))
    }

    fn dev_items(&self, py: Python<'_>) -> PyResult<PyObject> {
        let rows = self.core().dev_items_surf();
        let v = serde_json::to_value(&rows).map_err(|e| py_err(e))?;
        Ok(to_py_value(py, &v))
    }

    fn heldout_items(&self, py: Python<'_>) -> PyResult<PyObject> {
        let rows = self.core().heldout_items_surf();
        let v = serde_json::to_value(&rows).map_err(|e| py_err(e))?;
        Ok(to_py_value(py, &v))
    }

    fn items_by_split(&self, py: Python<'_>, split: String) -> PyResult<PyObject> {
        let rows = self.core().items_by_split_surf(&split);
        let v = serde_json::to_value(&rows).map_err(|e| py_err(e))?;
        Ok(to_py_value(py, &v))
    }

    #[getter]
    fn config_view(&self, py: Python<'_>) -> PyResult<PyObject> {
        let v = serde_json::to_value(&self.core().config.map).map_err(|e| py_err(e))?;
        Ok(to_py_value(py, &v))
    }

    fn decay_profiles(&self, py: Python<'_>) -> PyResult<PyObject> {
        let rows = self.core().decay_profiles_surf();
        let v = Value::Array(rows.iter().map(|s| Value::String(s.clone())).collect());
        Ok(to_py_value(py, &v))
    }

    // ---- PORT47 B2：只读批（24 中本批 18 方法；6 样板已在上） ----
    #[pyo3(signature = (split=None, generation=None, session=None, limit=None))]
    fn traces(&self, py: Python<'_>, split: Option<String>, generation: Option<i64>,
              session: Option<String>, limit: Option<usize>) -> PyResult<PyObject> {
        let rows = self.core().store.with_conn(|c| {
            Ok(crate::store::list_traces(c, split.as_deref(), generation, session.as_deref(), limit))
        }).unwrap_or_default();
        Ok(to_py_value(py, &Value::Array(rows)))
    }

    #[pyo3(signature = (mode=None, since=None))]
    fn retrieval_stats(&self, py: Python<'_>, mode: Option<String>, since: Option<f64>) -> PyResult<PyObject> {
        let v = self.core().retrieval_stats_surf(mode.as_deref(), since);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (limit=100, mode=None))]
    fn retrieval_events(&self, py: Python<'_>, limit: usize, mode: Option<String>) -> PyResult<PyObject> {
        let rows = self.core().retrieval_events_surf(limit, mode.as_deref());
        Ok(to_py_value(py, &Value::Array(rows)))
    }

    #[pyo3(signature = (hours=24))]
    fn write_stats(&self, py: Python<'_>, hours: i64) -> PyResult<PyObject> {
        let v = self.core().write_stats_surf(hours);
        Ok(to_py_value(py, &v))
    }

    fn route_stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        let v = self.core().route_stats_value();
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (since_ts=0.0))]
    fn audit(&self, py: Python<'_>, since_ts: f64) -> PyResult<PyObject> {
        let rows = self.core().audit_surf(since_ts);
        Ok(to_py_value(py, &Value::Array(rows)))
    }

    #[pyo3(signature = (name=None, pair_id=None, limit=1000))]
    fn effects(&self, py: Python<'_>, name: Option<String>, pair_id: Option<String>, limit: usize) -> PyResult<PyObject> {
        let rows = self.core().effects_surf(name.as_deref(), pair_id.as_deref(), limit);
        Ok(to_py_value(py, &Value::Array(rows)))
    }

    #[pyo3(signature = (name=None))]
    fn effect_summary(&self, py: Python<'_>, name: Option<String>) -> PyResult<PyObject> {
        let rows = self.core().effect_summary_surf(name.as_deref());
        Ok(to_py_value(py, &Value::Array(rows)))
    }

    #[pyo3(signature = (memory_id=None, limit=1000))]
    fn provenance_chain(&self, py: Python<'_>, memory_id: Option<String>, limit: usize) -> PyResult<PyObject> {
        let rows = self.core().provenance_chain_surf(memory_id.as_deref(), limit);
        Ok(to_py_value(py, &Value::Array(rows)))
    }

    #[pyo3(signature = (memory_id=None))]
    fn verify_provenance(&self, py: Python<'_>, memory_id: Option<String>) -> PyResult<PyObject> {
        let v = self.core().verify_provenance_surf(memory_id.as_deref());
        Ok(to_py_value(py, &v))
    }

    fn schema_info(&self, py: Python<'_>) -> PyResult<PyObject> {
        let v = self.core().schema_info_surf();
        Ok(to_py_value(py, &v))
    }

    fn chunks(&self, py: Python<'_>) -> PyResult<PyObject> {
        let rows = self.core().chunks_surf();
        Ok(to_py_value(py, &Value::Array(rows)))
    }

    #[pyo3(signature = (metric, from_tick=0, to_tick=None))]
    fn series(&self, py: Python<'_>, metric: String, from_tick: usize, to_tick: Option<usize>) -> PyResult<PyObject> {
        let rows = self.core().series_surf(&metric, from_tick, to_tick);
        Ok(to_py_value(py, &Value::Array(rows)))
    }

    #[pyo3(signature = (item_id=None, direction="both"))]
    fn schema_links(&self, py: Python<'_>, item_id: Option<String>, direction: &str) -> PyResult<PyObject> {
        let rows = self.core().schema_links_surf(item_id.as_deref(), direction);
        Ok(to_py_value(py, &Value::Array(rows)))
    }

    #[pyo3(signature = (limit=100))]
    fn maintenance_receipts(&self, py: Python<'_>, limit: usize) -> PyResult<PyObject> {
        let rows = self.core().maintenance_receipts_surf(limit);
        Ok(to_py_value(py, &Value::Array(rows)))
    }

    #[pyo3(signature = (status=None, limit=100))]
    fn jobs_list(&self, py: Python<'_>, status: Option<String>, limit: usize) -> PyResult<PyObject> {
        let rows = self.core().jobs_list_surf(status.as_deref(), limit);
        Ok(to_py_value(py, &Value::Array(rows)))
    }

    fn jobs_stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        let v = self.core().jobs_stats_surf();
        Ok(to_py_value(py, &v))
    }

    #[getter]
    fn trust_threshold(&self) -> f64 {
        match self.core().config.map.get("trust_threshold") {
            Some(v) => v.as_f64().unwrap_or(0.5),
            None => 0.5,
        }
    }

    // ---- PORT47 B3：查询族（opts 解析复用 query_opts_from_kwargs） ----
    #[pyo3(signature = (q, k=8, **kwargs))]
    fn query_ex(&self, py: Python<'_>, q: String, k: usize, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyObject> {
        let mut o = query_opts_from_kwargs(kwargs);
        o.return_meta = true;
        match py.allow_threads(|| self.core().query_ex_full(&q, k, &o)) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (q, k=8, return_meta=false, fresh_quota=None, route_weights=None, **kwargs))]
    fn query_hybrid(&self, py: Python<'_>, q: String, k: usize, return_meta: bool,
                    fresh_quota: Option<i64>, route_weights: Option<&Bound<'_, PyAny>>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyObject> {
        let mut o = query_opts_from_kwargs(kwargs);
        if let Some(kw) = kwargs {
            o.relevance_mode = opt_str(kw, "relevance_mode").or(o.relevance_mode);
        }
        let rw: Option<Value> = route_weights.and_then(|item| {
            let py2 = py;
            let json_mod = py2.import("json").ok()?;
            let s = json_mod.call_method1("dumps", (item,)).ok()?.extract::<String>().ok()?;
            serde_json::from_str::<Value>(&s).ok()
        });
        let v = py.allow_threads(|| self.core().query_hybrid_surf(&q, k, &o, return_meta, fresh_quota, rw.as_ref()));
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (q, k=8, expansion_limit=3, max_df_ratio=0.05, rerank_expanded=None, stats_cache=None, parallel_fetch=None, expansion_gate=None, **kwargs))]
    fn query_expanded(&self, py: Python<'_>, q: String, k: usize, expansion_limit: usize,
                      max_df_ratio: f64, rerank_expanded: Option<bool>, stats_cache: Option<bool>,
                      parallel_fetch: Option<bool>, expansion_gate: Option<&Bound<'_, PyAny>>,
                      kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyObject> {
        let _ = (rerank_expanded, stats_cache, parallel_fetch);
        let gate: Option<Value> = expansion_gate.and_then(|item| {
            let py2 = py;
            let json_mod = py2.import("json").ok()?;
            let s = json_mod.call_method1("dumps", (item,)).ok()?.extract::<String>().ok()?;
            serde_json::from_str::<Value>(&s).ok()
        });
        let o = query_opts_from_kwargs(kwargs);
        let hits = py.allow_threads(|| self.core().query_expanded_surf(&q, k, &o, expansion_limit, max_df_ratio, gate.as_ref()));
        let v = serde_json::to_value(&hits).map_err(|e| py_err(e))?;
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (q, channels=None, k=8, **kwargs))]
    fn query_fused(&self, py: Python<'_>, q: String, channels: Option<Vec<String>>, k: usize, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyObject> {
        let o = query_opts_from_kwargs(kwargs);
        let chans: Vec<String> = channels.unwrap_or_else(|| vec!["item".into(), "chunk".into()]);
        let refs: Vec<&str> = chans.iter().map(|s| s.as_str()).collect();
        match py.allow_threads(|| self.core().query_fused_surf(&q, &refs, k, &o)) {
            Ok(hits) => {
                let v = serde_json::to_value(&hits).map_err(|e| py_err(e))?;
                Ok(to_py_value(py, &v))
            }
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (q, k=8, **kwargs))]
    fn query_diverse(&self, py: Python<'_>, q: String, k: usize, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyObject> {
        let mut o = query_opts_from_kwargs(kwargs);
        o.diversity = true;
        match self.core().query_full(&q, k, &o) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (q, k=8, **kwargs))]
    fn query_zones(&self, py: Python<'_>, q: String, k: usize, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyObject> {
        let o = query_opts_from_kwargs(kwargs);
        let v = self.core().query_zones_surf(&q, k, &o);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (q, budget_tokens=1000, attribute=true, **kwargs))]
    fn assemble_context(&self, py: Python<'_>, q: String, budget_tokens: usize, attribute: bool, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyObject> {
        let k = kwargs.and_then(|kw| opt_i64(kw, "k")).map(|n| n.max(0) as usize).unwrap_or(16);
        let mut o = query_opts_from_kwargs(kwargs);
        if o.track.is_none() { o.track = Some(false); }
        let v = self.core().assemble_context_surf(&q, budget_tokens, attribute, k, &o);
        Ok(to_py_value(py, &v))
    }

    // ---- PORT47 B4：写变异族（副本库验证；purge/forget 不可逆点见方案） ----
    #[pyo3(signature = (item_id, content, source=None, reason="update"))]
    fn update_item(&self, py: Python<'_>, item_id: String, content: String,
                   source: Option<&Bound<'_, PyDict>>, reason: &str) -> PyResult<PyObject> {
        let _ = reason;
        let src = source.map(source_from_dict).unwrap_or_else(|| crate::Source::new("interaction", 0.6));
        match self.core().update_item_surf(&item_id, &content, &src, None) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (item_id, reason="delete", by="api"))]
    fn delete_item(&self, py: Python<'_>, item_id: String, reason: &str, by: &str) -> PyResult<PyObject> {
        let _ = by;
        match self.core().delete_item_surf(&item_id, reason) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (item_id, hard=false, reason=""))]
    fn purge(&self, py: Python<'_>, item_id: String, hard: bool, reason: &str) -> PyResult<PyObject> {
        let v = self.core().purge_item_surf(&item_id, hard, reason);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (policy="retention", dry_run=true))]
    fn forget(&self, py: Python<'_>, policy: &str, dry_run: bool) -> PyResult<PyObject> {
        match self.core().forget_surf(policy, dry_run) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    fn restore(&self, py: Python<'_>, item_id: String) -> PyResult<PyObject> {
        let v = self.core().restore_item(&item_id);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (item_id, tier=None))]
    fn promote(&self, py: Python<'_>, item_id: String, tier: Option<String>) -> PyResult<PyObject> {
        match self.core().promote_item(&item_id, tier.as_deref()) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    // ---- PORT47 B5：维护/作业族 + reload_config（Config 可变槽，决策见方案） ----
    #[pyo3(signature = (dry_run=true, scope=None, purge=false))]
    fn maintain(&self, py: Python<'_>, dry_run: bool, scope: Option<String>, purge: bool) -> PyResult<PyObject> {
        let v = self.core().maintain_surf(dry_run, scope.as_deref(), purge);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (session=""))]
    fn consolidate_episodic(&self, py: Python<'_>, session: &str) -> PyResult<PyObject> {
        let v = self.core().consolidate_episodic_surf(session);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (window=200, dry_run=true, min_cluster=3))]
    fn dream(&self, py: Python<'_>, window: usize, dry_run: bool, min_cluster: usize) -> PyResult<PyObject> {
        match self.core().dream_surf(window, dry_run, min_cluster) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    fn jobs_enqueue(&self, py: Python<'_>, kind: String, payload: Option<&Bound<'_, PyAny>>) -> PyResult<PyObject> {
        let pv: Option<Value> = payload.and_then(|item| {
            let py2 = py;
            let json_mod = py2.import("json").ok()?;
            let s = json_mod.call_method1("dumps", (item,)).ok()?.extract::<String>().ok()?;
            serde_json::from_str::<Value>(&s).ok()
        });
        let v = self.core().jobs_enqueue_surf(&kind, pv.as_ref());
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (budget_ms=50, max_jobs=8))]
    fn jobs_pump(&self, py: Python<'_>, budget_ms: i64, max_jobs: usize) -> PyResult<PyObject> {
        let v = self.core().jobs_pump_surf(budget_ms, max_jobs);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (trigger, context=None, episode=None))]
    fn reflect(&self, py: Python<'_>, trigger: String, context: Option<&Bound<'_, PyAny>>, episode: Option<String>) -> PyResult<PyObject> {
        // PORT47 B5 parity：未知 trigger 在桥层直接抛 RuntimeError（对齐 Python
        // InvalidPayload 的调用方契约：reflect_network 四探针走独立方法不受影响）。
        const TRIGGERS: &[&str] = &["episode_end", "consecutive_failures", "memory_conflict", "network_synthesis"];
        if !TRIGGERS.contains(&trigger.as_str()) {
            return Err(py_err(format!("invalid payload: unknown trigger: {trigger}")));
        }
        let ctx: Value = context.and_then(|item| {
            let py2 = py;
            let json_mod = py2.import("json").ok()?;
            let s = json_mod.call_method1("dumps", (item,)).ok()?.extract::<String>().ok()?;
            serde_json::from_str::<Value>(&s).ok()
        }).unwrap_or_else(|| json!({}));
        let v = self.core().reflect_surf(&trigger, &ctx, episode.as_deref());
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (as_of=None))]
    fn graph(&self, py: Python<'_>, as_of: Option<f64>) -> PyResult<PyObject> {
        let v = self.core().graph_surf(as_of);
        Ok(to_py_value(py, &v))
    }

    fn reload_config(&self, line: String) -> bool {
        match serde_json::from_str::<Value>(&line) {
            Ok(Value::Object(_)) => self.core().reload_config_impl(&line),
            _ => false,
        }
    }

    #[pyo3(signature = (item, now=None))]
    fn retention_of(&self, py: Python<'_>, item: &Bound<'_, PyDict>, now: Option<f64>) -> PyResult<f64> {
        let parse = |k: &str, def: &str| -> String {
            item.get_item(k).ok().flatten()
                .and_then(|v| v.extract::<Option<String>>().ok().flatten())
                .unwrap_or_else(|| def.into())
        };
        let pf = |k: &str, def: f64| -> f64 {
            item.get_item(k).ok().flatten()
                .and_then(|v| v.extract::<Option<f64>>().ok().flatten())
                .unwrap_or(def)
        };
        let pi = |k: &str, def: i64| -> i64 {
            item.get_item(k).ok().flatten()
                .and_then(|v| v.extract::<Option<i64>>().ok().flatten())
                .unwrap_or(def)
        };
        let it = crate::Item {
            id: parse("id", ""),
            kind: parse("kind", "semantic"),
            content: parse("content", ""),
            structured: None,
            source_type: parse("source_type", "interaction"),
            source_ref: None,
            source_trust: pf("source_trust", 0.6),
            authority: parse("authority", "user"),
            provenance: None,
            tainted: pi("tainted", 0),
            tier: parse("tier", "short"),
            importance: pf("importance", 0.5),
            importance_llm: None,
            confidence: pf("confidence", 0.5),
            created_at: pf("created_at", 0.0),
            last_access: pf("last_access", 0.0),
            access_count: pi("access_count", 0),
            decay_rate: pf("decay_rate", 0.0),
            negative: parse("negative", "") == "1" || parse("negative", "") == "true",
            hash: parse("hash", ""),
            compiled_at: None,
            split: parse("split", ""),
            valid_from: None,
            valid_to: None,
            depth: None,
            slot: None,
            polarity: pi("polarity", 0),
            scope: parse("scope", ""),
            support: pi("support", 0),
            version: pi("version", 0),
            node_type: parse("node_type", "fact"),
            memory_type: parse("memory_type", "normal"),
            network: parse("network", "semantic"),
            memory_tier: parse("memory_tier", "semantic"),
            skill_kind: None,
            content_bg: Some(parse("content_bg", "")),
            schema_unit: None,
            protected: pi("protected", 0),
            archived_at: None,
            source_channel: None,
            gate_status: None,
            m_source: None,
        };
        Ok(self.core().retention_of_item(&it, now))
    }

    #[pyo3(signature = (item_id, reason="", by="", cascade=false))]
    fn invalidate(&self, py: Python<'_>, item_id: String, reason: &str, by: &str, cascade: bool) -> PyResult<PyObject> {
        let _ = by;
        if cascade {
            match self.core().invalidate_cascade(&item_id, reason, by) {
                Ok(v) => Ok(to_py_value(py, &v)),
                Err(e) => Err(py_err(e)),
            }
        } else {
            match self.core().invalidate(&item_id, reason) {
                Ok(ok) => Ok(to_py_value(py, &json!({"invalidated": if ok { vec![item_id] } else { vec![] }}))),
                Err(e) => Err(py_err(e)),
            }
        }
    }

    #[pyo3(signature = (content, scope=None))]
    fn find_by_content(&self, py: Python<'_>, content: String, scope: Option<String>) -> PyResult<PyObject> {
        match self.core().find_by_content(&content, scope.as_deref()) {
            Some(it) => {
                let v = serde_json::to_value(&it).map_err(|e| py_err(e))?;
                Ok(to_py_value(py, &v))
            }
            None => Ok(py.None()),
        }
    }

    // ---- PORT47 C 组：57 方法桥补齐（只读/写变异/管理面） ----
    fn get_item(&self, py: Python<'_>, item_id: String) -> PyResult<PyObject> {
        // PORT47 C 组 parity：get_item 键集须与 Python `_row(SELECT *)` 一致——
        // serde 跳过 None 的可选字段（valid_to 等）会缺键。改为显式全列映射，
        // 缺列（旧库）以 None 补齐，保证键集恒等（values 以库内实测为准）。
        match self.core().get_item(&item_id) {
            Ok(Some(it)) => {
                let mut m = serde_json::to_value(&it).map_err(|e| py_err(e))?
                    .as_object().cloned().unwrap_or_default();
                const ALL_COLS: &[&str] = &[
                    "archived_at", "gate_score", "gate_status", "m_source", "skill_kind",
                    "slot", "source_channel", "source_ref", "structured", "valid_to",
                ];
                for c in ALL_COLS {
                    m.entry((*c).to_string()).or_insert(Value::Null);
                }
                // gate_score 为 Rust Item 未建模列：从库内直读补齐（无则保持 null）。
                if m.get("gate_score") == Some(&Value::Null) {
                    let id_for_q = item_id.clone();
                    let gs = self.core().store.with_conn(|conn| {
                        Ok(conn.query_row(
                            "SELECT gate_score FROM items WHERE id=?1",
                            rusqlite::params![id_for_q], |r| r.get::<_, Option<f64>>(0))
                            .ok().flatten())
                    }).unwrap_or(None);
                    if let Some(g) = gs { m.insert("gate_score".into(), json!(g)); }
                }
                Ok(to_py_value(py, &Value::Object(m)))
            }
            Ok(None) => Ok(py.None()),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (kind, profile=None))]
    fn decay_rate_for(&self, kind: String, profile: Option<String>) -> f64 {
        self.core().decay_rate_for_surf(&kind, profile.as_deref())
    }

    fn dead_slots(&self, py: Python<'_>) -> PyResult<PyObject> {
        let v = json!(self.core().dead_slots());
        Ok(to_py_value(py, &v))
    }

    #[getter]
    fn slots_read(&self, py: Python<'_>) -> PyResult<PyObject> {
        let v = json!(self.core().slots_read());
        Ok(to_py_value(py, &v))
    }

    fn scopes(&self, py: Python<'_>) -> PyResult<PyObject> {
        let v = json!(self.core().scopes_surf());
        Ok(to_py_value(py, &v))
    }

    fn last_route_meta(&self, py: Python<'_>) -> PyResult<PyObject> {
        match self.core().last_route_meta() {
            Some(v) => Ok(to_py_value(py, &v)),
            None => Ok(py.None()),
        }
    }

    #[pyo3(signature = (item_id, score=None))]
    fn apply_label(&self, py: Python<'_>, item_id: String, score: Option<f64>) -> PyResult<PyObject> {
        match self.core().apply_label(&item_id, score) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (item_id, score=None))]
    fn set_importance_llm(&self, py: Python<'_>, item_id: String, score: Option<f64>) -> PyResult<PyObject> {
        match self.core().set_importance_llm(&item_id, score) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    fn utility_distribution(&self, py: Python<'_>) -> PyResult<PyObject> {
        let v = self.core().utility_distribution();
        Ok(to_py_value(py, &v))
    }

    fn utility_helpful_rate(&self, item_id: String) -> f64 {
        self.core().utility_helpful_rate(&item_id)
    }

    #[pyo3(signature = (item, now=None, max_age_days=90.0))]
    fn fresh(&self, item: &Bound<'_, PyDict>, now: Option<f64>, max_age_days: f64) -> bool {
        let it = item_from_dict(item);
        self.core().fresh_pub(&it, now, max_age_days)
    }

    #[pyo3(signature = (item, now=None))]
    fn retention_breakdown(&self, py: Python<'_>, item: &Bound<'_, PyDict>, now: Option<f64>) -> PyResult<PyObject> {
        let it = item_from_dict(item);
        let v = self.core().retention_breakdown_pub(&it, now);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (tier, kind, retention, age_days=None, purge_after_days=90.0))]
    fn should_archive_now(&self, tier: String, kind: String, retention: f64, age_days: Option<f64>, purge_after_days: f64) -> bool {
        let _ = purge_after_days;
        self.core().should_archive_now_pub(&tier, &kind, retention, age_days)
    }

    #[pyo3(signature = (scope=None))]
    fn scope_stats(&self, py: Python<'_>, scope: Option<String>) -> PyResult<PyObject> {
        let v = self.core().scope_stats(scope.as_deref());
        Ok(to_py_value(py, &v))
    }

    fn library_health(&self, py: Python<'_>) -> PyResult<PyObject> {
        let v = self.core().library_health();
        Ok(to_py_value(py, &v))
    }

    fn recall_mode_stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        let v = self.core().recall_mode_stats();
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (chunk_id))]
    fn drift(&self, py: Python<'_>, chunk_id: String) -> PyResult<PyObject> {
        let v = self.core().drift(&chunk_id);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (item_id))]
    fn drift_curve(&self, py: Python<'_>, item_id: String) -> PyResult<PyObject> {
        let v = self.core().drift_curve(&item_id);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (metric=None))]
    fn metric_ledger(&self, py: Python<'_>, metric: Option<String>) -> PyResult<PyObject> {
        let v = json!(self.core().metric_ledger(metric.as_deref()));
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (prefix=""))]
    fn metric_names(&self, py: Python<'_>, prefix: &str) -> PyResult<PyObject> {
        let v = json!(self.core().metric_names_surf(&prefix));
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (item_ids=None, hops=1, as_of=None))]
    fn graph_expand(&self, py: Python<'_>, item_ids: Option<Vec<String>>, hops: usize, as_of: Option<f64>) -> PyResult<PyObject> {
        let _ = as_of;
        let ids = item_ids.unwrap_or_default();
        let v = json!(self.core().graph_expand(&ids, hops));
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (name, entity_type=None, as_of=None))]
    fn entity_lookup(&self, py: Python<'_>, name: String, entity_type: Option<String>, as_of: Option<f64>) -> PyResult<PyObject> {
        let _ = as_of;
        let v = json!(self.core().entity_lookup(&name, entity_type.as_deref()));
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (from_id, to_id, max_hops=3, now=None, as_of=None))]
    fn provenance_path(&self, py: Python<'_>, from_id: String, to_id: String, max_hops: usize, now: Option<f64>, as_of: Option<f64>) -> PyResult<PyObject> {
        let ts = as_of.or(now);
        let v = json!(self.core().provenance_path_surf(&from_id, &to_id, max_hops, ts));
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (item_id))]
    fn versions(&self, py: Python<'_>, item_id: String) -> PyResult<PyObject> {
        let v = json!(self.core().versions_surf(&item_id));
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (since=None, limit=5000))]
    fn replay_sweep(&self, py: Python<'_>, since: Option<f64>, limit: usize) -> PyResult<PyObject> {
        match self.core().replay_sweep(since, limit) {
            Ok(m) => Ok(to_py_value(py, &Value::Object(m))),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (child_id, parent_id, relation="derived_from"))]
    fn link_derived(&self, py: Python<'_>, child_id: &str, parent_id: &str, relation: &str) -> PyResult<PyObject> {
        let v = self.core().link_derived(&child_id, &parent_id, &relation);
        Ok(to_py_value(py, &v))
    }

    fn fuse(&self, py: Python<'_>, target_id: String, source_id: String) -> PyResult<PyObject> {
        match self.core().fuse(&target_id, &source_id) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (item_id))]
    fn restore_retired(&self, py: Python<'_>, item_id: String) -> PyResult<PyObject> {
        let v = self.core().restore_retired(&item_id);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (epsilon_rate=0.2, min_retrieved=3))]
    fn retire_by_fitness(&self, py: Python<'_>, epsilon_rate: f64, min_retrieved: i64) -> PyResult<PyObject> {
        let v = self.core().retire_by_fitness(epsilon_rate, min_retrieved);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (mark_stale=true))]
    fn reconcile(&self, py: Python<'_>, mark_stale: bool) -> PyResult<PyObject> {
        let v = self.core().reconcile(mark_stale);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (content, source, slot="self:identity", evidence_ids=None))]
    fn write_identity(&self, py: Python<'_>, content: &str, source: &Bound<'_, PyDict>, slot: &str, evidence_ids: Option<Vec<String>>) -> PyResult<PyObject> {
        let src = source_from_dict(source);
        let ids: Vec<String> = evidence_ids.unwrap_or_default();
        match self.core().write_identity(&content, &src, &slot, &ids) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (item_id, new_stance, evidence_refs, source, confidence=0.5))]
    fn revise_belief(&self, py: Python<'_>, item_id: String, new_stance: String, evidence_refs: Vec<String>, source: &Bound<'_, PyDict>, confidence: f64) -> PyResult<PyObject> {
        let src = source_from_dict(source);
        match self.core().revise_belief(&item_id, &new_stance, &evidence_refs, &src, confidence) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (item_id, content, source))]
    fn revise_identity(&self, py: Python<'_>, item_id: String, content: String, source: &Bound<'_, PyDict>) -> PyResult<PyObject> {
        let src = source_from_dict(source);
        match self.core().revise_identity(&item_id, &content, &src) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (topic, stance, evidence_refs, source, confidence=0.5))]
    fn observe_preference(&self, py: Python<'_>, topic: String, stance: String, evidence_refs: Vec<String>, source: &Bound<'_, PyDict>, confidence: f64) -> PyResult<PyObject> {
        let src = source_from_dict(source);
        match self.core().observe_preference(&topic, &stance, &evidence_refs, &src, confidence) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (session))]
    fn distill_trajectories(&self, py: Python<'_>, session: String) -> PyResult<PyObject> {
        let v = crate::reflection_loop::distill_trajectories(self.core(), &session);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (session, plan_index=-1, max_steps=None))]
    fn execute_plan(&self, py: Python<'_>, session: String, plan_index: i64, max_steps: Option<usize>) -> PyResult<PyObject> {
        let v = crate::reflection_loop::execute_plan(self.core(), &session, plan_index, max_steps);
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (path, include_audit=true))]
    fn export_dump(&self, py: Python<'_>, path: String, include_audit: bool) -> PyResult<PyObject> {
        match self.core().export_dump(&path, include_audit) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (name, steps, source, scope="default", risk="high", pitfalls=None, checks=None, conditions="", status="draft", outcome="success", evidence_ids=None, verification=None, preconditions=None, tools=None, failure_modes=None, recovery_strategies=None, m_source=None, source_channel=None, gate_utility=None, gate_surprise=None, violation_count=0))]
    #[allow(clippy::too_many_arguments)]
    fn write_procedure(&self, py: Python<'_>, name: String, steps: Vec<String>, source: &Bound<'_, PyDict>,
                       scope: &str, risk: &str, pitfalls: Option<Vec<String>>, checks: Option<Vec<String>>,
                       conditions: &str, status: &str, outcome: &str, evidence_ids: Option<Vec<String>>,
                       verification: Option<&Bound<'_, PyAny>>, preconditions: Option<Vec<String>>,
                       tools: Option<Vec<String>>, failure_modes: Option<Vec<String>>,
                       recovery_strategies: Option<Vec<String>>, m_source: Option<String>,
                       source_channel: Option<String>, gate_utility: Option<f64>,
                       gate_surprise: Option<f64>, violation_count: i64) -> PyResult<PyObject> {
        // PORT47 C 组：Python 桥层 py_to_value 在 pymethods 内不可作关联函数调用，
        // 此处内联同一 json 往返逻辑（与 py_to_value 辅助函数等价）。
        fn conv(py: Python<'_>, o: &Bound<'_, PyAny>) -> Option<Value> {
            let json_mod = py.import("json").ok()?;
            let s = json_mod.call_method1("dumps", (o,)).ok()?.extract::<String>().ok()?;
            serde_json::from_str::<Value>(&s).ok()
        }
        let src = source_from_dict(source);
        let ver: Value = verification.and_then(|x| conv(py, x)).unwrap_or(Value::Null);
        let v = self.core().write_procedure(&name, &steps, &src, &scope, &risk,
            &pitfalls.unwrap_or_default(), &checks.unwrap_or_default(), &conditions,
            status, outcome, &evidence_ids.unwrap_or_default(), &ver,
            &preconditions.unwrap_or_default(), &tools.unwrap_or_default(),
            &failure_modes.unwrap_or_default(), &recovery_strategies.unwrap_or_default(),
            m_source.as_deref(), source_channel.as_deref(), gate_utility, gate_surprise, violation_count);
        match v {
            Ok(rv) => Ok(to_py_value(py, &rv)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (name, scope=None))]
    fn get_procedure(&self, py: Python<'_>, name: String, scope: Option<String>) -> PyResult<PyObject> {
        match self.core().get_procedure(&name, scope.as_deref()) {
            Some(v) => Ok(to_py_value(py, &v)),
            None => Ok(py.None()),
        }
    }

    #[pyo3(signature = (scope=None))]
    fn list_procedures(&self, py: Python<'_>, scope: Option<String>) -> PyResult<PyObject> {
        let v = json!(self.core().list_procedures(scope.as_deref()));
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (name, approved=false, scope=None))]
    fn apply_procedure(&self, py: Python<'_>, name: String, approved: bool, scope: Option<String>) -> PyResult<PyObject> {
        let v = self.core().apply_procedure(&name, approved, scope.as_deref());
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (name, passed=None, heldout=false, scope=None, probes=None, repeat=None, sealed=None, matched_control=None))]
    #[allow(clippy::too_many_arguments)]
    fn verify_procedure(&self, py: Python<'_>, name: String, passed: Option<bool>, heldout: bool,
                        scope: Option<String>, probes: Option<&Bound<'_, PyAny>>,
                        repeat: Option<i64>, sealed: Option<bool>,
                        matched_control: Option<bool>) -> PyResult<PyObject> {
        fn conv(py: Python<'_>, o: &Bound<'_, PyAny>) -> Option<Value> {
            let json_mod = py.import("json").ok()?;
            let s = json_mod.call_method1("dumps", (o,)).ok()?.extract::<String>().ok()?;
            serde_json::from_str::<Value>(&s).ok()
        }
        let pv: Option<Value> = probes.and_then(|x| conv(py, x));
        match self.core().verify_procedure(&name, passed, heldout, scope.as_deref(),
            pv.as_ref(), repeat, sealed, matched_control) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (name, delta=1, scope=None))]
    fn record_procedure_violation(&self, py: Python<'_>, name: String, delta: i64, scope: Option<String>) -> PyResult<PyObject> {
        match self.core().record_procedure_violation(&name, delta, scope.as_deref()) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (task, method, passed, evidence_ids=None, source=None, scope="default", gate_utility=None, gate_surprise=None))]
    #[allow(clippy::too_many_arguments)]
    fn record_task_result(&self, py: Python<'_>, task: String, method: String, passed: bool,
                          evidence_ids: Option<Vec<String>>, source: Option<&Bound<'_, PyDict>>,
                          scope: &str, gate_utility: Option<f64>,
                          gate_surprise: Option<f64>) -> PyResult<PyObject> {
        let src: Option<crate::Source> = source.map(source_from_dict);
        let ids: Vec<String> = evidence_ids.unwrap_or_default();
        match self.core().record_task_result(&task, &method, passed, &ids,
            src.as_ref(), scope, gate_utility, gate_surprise) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (name, effect=None, pair_id=None, execution_mode="regular", effect_status=None, outcome=None, detail=None))]
    #[allow(clippy::too_many_arguments)]
    fn record_effect(&self, py: Python<'_>, name: String, effect: Option<f64>, pair_id: Option<String>,
                     execution_mode: &str, effect_status: Option<String>, outcome: Option<f64>,
                     detail: Option<&Bound<'_, PyAny>>) -> PyResult<PyObject> {
        fn conv(py: Python<'_>, o: &Bound<'_, PyAny>) -> Option<Value> {
            let json_mod = py.import("json").ok()?;
            let s = json_mod.call_method1("dumps", (o,)).ok()?.extract::<String>().ok()?;
            serde_json::from_str::<Value>(&s).ok()
        }
        let dv: Option<Value> = detail.and_then(|x| conv(py, x));
        match self.core().record_effect_surf(&name, effect, pair_id.as_deref(),
            execution_mode, effect_status.as_deref(), outcome, dv.as_ref()) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (query, reason=""))]
    fn record_skip(&self, py: Python<'_>, query: &str, reason: &str) -> PyResult<PyObject> {
        let v = json!(self.core().record_skip(query, reason));
        Ok(to_py_value(py, &v))
    }

    fn record_trace(&self, py: Python<'_>, trace: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        fn conv(py: Python<'_>, o: &Bound<'_, PyAny>) -> Option<Value> {
            let json_mod = py.import("json").ok()?;
            let s = json_mod.call_method1("dumps", (o,)).ok()?.extract::<String>().ok()?;
            serde_json::from_str::<Value>(&s).ok()
        }
        let v: Value = conv(py, trace).ok_or_else(|| py_err("bad trace"))?;
        match self.core().record_trace_value(&v) {
            Ok(rv) => Ok(to_py_value(py, &rv)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (ops, source=None))]
    fn apply_operations(&self, py: Python<'_>, ops: &Bound<'_, PyAny>,
                        source: Option<&Bound<'_, PyDict>>) -> PyResult<PyObject> {
        fn conv(py: Python<'_>, o: &Bound<'_, PyAny>) -> Option<Value> {
            let json_mod = py.import("json").ok()?;
            let s = json_mod.call_method1("dumps", (o,)).ok()?.extract::<String>().ok()?;
            serde_json::from_str::<Value>(&s).ok()
        }
        let arr: Vec<Value> = conv(py, ops)
            .and_then(|v| v.as_array().cloned()).unwrap_or_default();
        let src: Option<crate::Source> = source.map(source_from_dict);
        match self.core().apply_operations(&arr, src.as_ref()) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    #[pyo3(signature = (unit_id, k=5))]
    fn schema_candidates(&self, py: Python<'_>, unit_id: String, k: usize) -> PyResult<PyObject> {
        let v = json!(self.core().schema_candidates(&unit_id, k).into_iter().map(|x| x.to_json()).collect::<Vec<_>>());
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (item_ids=None))]
    fn schema_unit_views(&self, py: Python<'_>, item_ids: Option<Vec<String>>) -> PyResult<PyObject> {
        let v = json!(self.core().schema_unit_views(item_ids.as_deref()).into_iter().map(|x| x.to_json()).collect::<Vec<_>>());
        Ok(to_py_value(py, &v))
    }

    #[pyo3(signature = (page_type, topic, evidence_ids=None, content=None))]
    fn rebuild_page(&self, py: Python<'_>, page_type: String, topic: String,
                    evidence_ids: Option<Vec<String>>, content: Option<String>) -> PyResult<PyObject> {
        let _ = content;
        let ids: Option<Vec<String>> = evidence_ids;
        let v = self.core().rebuild_page(&page_type, &topic, ids.as_deref());
        // PORT47 D 组 parity：Python rebuild_page 对未知 page_type / 空 topic /
        // 空 evidence_ids 抛 InvalidPayload；Rust 核心返回 {error, id} 字典。
        // 桥层在此转抛异常，保证调用方契约一致。
        if let Some(err_msg) = v.get("error").and_then(|e| e.as_str()) {
            return Err(py_err(err_msg));
        }
        Ok(to_py_value(py, &v))
    }


    /// PORT47 C 组结案（1/57）：与 Python MemoryCore.open 同名同义
    /// （chunk_id → {chunk, parents, items}）；内部走 open_chunk_surf。
    fn open(&self, py: Python<'_>, chunk_id: String) -> PyResult<PyObject> {
        let v = self.core().open_chunk_surf(&chunk_id);
        Ok(to_py_value(py, &v))
    }

    /// PORT47 D 组：把 Python 宿主对象（embedder/extractor/vector_index/reranker/
    /// schema_linker/schema_updater）包装成 Rust trait 适配器注入核心槽位。
    #[pyo3(signature = (embedder=None, extractor=None, vector_index=None, reranker=None, schema_linker=None, schema_updater=None))]
    #[allow(clippy::too_many_arguments)]
    fn bind_intelligence(
        &self, py: Python<'_>,
        embedder: Option<&Bound<'_, PyAny>>,
        extractor: Option<&Bound<'_, PyAny>>,
        vector_index: Option<&Bound<'_, PyAny>>,
        reranker: Option<&Bound<'_, PyAny>>,
        schema_linker: Option<&Bound<'_, PyAny>>,
        schema_updater: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        use crate::intelligence::{Embedder, Extractor, Reranker, SchemaLinker, SchemaUpdater, VectorIndex};
        let e: Option<Box<dyn Embedder + Send + Sync>> = embedder
            .map(|o| Box::new(PyEmbedderAdapter::new(o)) as Box<dyn Embedder + Send + Sync>);
        let x: Option<Box<dyn Extractor + Send + Sync>> = extractor
            .map(|o| Box::new(PyExtractorAdapter::new(o)) as Box<dyn Extractor + Send + Sync>);
        let vi: Option<Box<dyn VectorIndex + Send + Sync>> = vector_index
            .map(|o| Box::new(PyVectorIndexAdapter::new(o)) as Box<dyn VectorIndex + Send + Sync>);
        let rr: Option<Box<dyn Reranker + Send + Sync>> = reranker
            .map(|o| Box::new(PyRerankerAdapter::new(o)) as Box<dyn Reranker + Send + Sync>);
        let sl: Option<Box<dyn SchemaLinker + Send + Sync>> = schema_linker
            .map(|o| Box::new(PySchemaLinkerAdapter::new(o)) as Box<dyn SchemaLinker + Send + Sync>);
        let su: Option<Box<dyn SchemaUpdater + Send + Sync>> = schema_updater
            .map(|o| Box::new(PySchemaUpdaterAdapter::new(o)) as Box<dyn SchemaUpdater + Send + Sync>);
        let v = self.core().bind_intelligence(e, x, vi, rr, sl, su);
        Ok(to_py_value(py, &v))
    }

    /// PORT47 D 组：宿主提议的 schema 补丁 → 版本后继（dict / dataclass 属性均可）。
    #[pyo3(signature = (patches, model_id="", prompt_version="", turn_hash=None))]
    fn apply_schema_patches(&self, py: Python<'_>, patches: &Bound<'_, PyAny>,
                            model_id: &str, prompt_version: &str,
                            turn_hash: Option<&str>) -> PyResult<PyObject> {
        let items = patches.extract::<Vec<PyObject>>().map_err(py_err)?;
        let cands: Vec<crate::intelligence::SchemaPatchCandidate> = items.iter()
            .filter_map(|o| py_obj_to_value(py, o.bind(py)).map(|v| patch_candidate_from_value(&v)))
            .collect();
        let v = self.core().apply_schema_patches(&cands, model_id, prompt_version, turn_hash);
        Ok(to_py_value(py, &v))
    }

    /// PORT47 D 组：校验并落库宿主产出的 schema 链接（dict / dataclass 属性均可）。
    #[pyo3(signature = (links, model_id="", prompt_version="", turn_hash=None, safe=false))]
    fn link_schema_units(&self, py: Python<'_>, links: &Bound<'_, PyAny>,
                         model_id: &str, prompt_version: &str,
                         turn_hash: Option<&str>, safe: bool) -> PyResult<PyObject> {
        let items = links.extract::<Vec<PyObject>>().map_err(py_err)?;
        let cands: Vec<crate::intelligence::SchemaLinkCandidate> = items.iter()
            .filter_map(|o| py_obj_to_value(py, o.bind(py)).map(|v| link_candidate_from_value(&v)))
            .collect();
        let v = self.core().link_schema_units(&cands, model_id, prompt_version, turn_hash, safe);
        Ok(to_py_value(py, &v))
    }

    /// PORT47 D 组：Python 宿主执行器（snapshot/restore/run）→ Rust ProcedureExecutor。
    #[pyo3(signature = (name, executor, cases, parent=None, repeat=2, sealed=true, scope=None))]
    #[allow(clippy::too_many_arguments)]
    fn verify_procedure_with_executor(
        &self, py: Python<'_>, name: &str, executor: &Bound<'_, PyAny>,
        cases: &Bound<'_, PyAny>, parent: Option<&Bound<'_, PyAny>>,
        repeat: i64, sealed: bool, scope: Option<&str>,
    ) -> PyResult<PyObject> {
        let exec = PyExecutorAdapter::new(executor);
        let case_items = cases.extract::<Vec<PyObject>>().map_err(py_err)?;
        let case_vals: Vec<Value> = case_items.iter()
            .filter_map(|o| py_obj_to_value(py, o.bind(py))).collect();
        let parent_val: Option<Value> = parent.and_then(|p| py_obj_to_value(py, p));
        match self.core().verify_procedure_with_executor(
            name, &exec, &case_vals, parent_val.as_ref(), repeat, sealed, scope) {
            Ok(v) => Ok(to_py_value(py, &v)),
            Err(e) => Err(py_err(e)),
        }
    }

    fn close(&self) -> PyResult<()> { Ok(()) }
}

// ---------------- PORT47 D 组：宿主组件适配器（Python 对象 → Rust trait） ----------------

#[cfg(feature = "python")]
fn py_obj_to_value(py: Python<'_>, obj: &Bound<'_, PyAny>) -> Option<Value> {
    // 通用 Python 对象 → JSON Value：先直接 dumps（dict/list），再 dataclass.asdict，再 __dict__。
    let json_mod = py.import("json").ok()?;
    let dump = |o: &Bound<'_, PyAny>| -> Option<Value> {
        let s: String = json_mod.call_method1("dumps", (o,)).ok()?.extract().ok()?;
        serde_json::from_str::<Value>(&s).ok()
    };
    if let Some(v) = dump(obj) { return Some(v); }
    if let Ok(dc) = py.import("dataclasses") {
        if let Ok(asd) = dc.call_method1("asdict", (obj,)) {
            if let Some(v) = dump(&asd) { return Some(v); }
        }
    }
    if let Ok(d) = obj.getattr("__dict__") {
        if let Some(v) = dump(&d) { return Some(v); }
    }
    None
}

#[cfg(feature = "python")]
fn json_strs(v: &Value, k: &str) -> Vec<String> {
    v.get(k).and_then(|x| x.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default()
}

#[cfg(feature = "python")]
fn json_str(v: &Value, k: &str, default: &str) -> String {
    v.get(k).and_then(|x| x.as_str()).unwrap_or(default).to_string()
}

#[cfg(feature = "python")]
fn candidate_from_value(v: &Value) -> crate::intelligence::MemoryCandidate {
    use crate::intelligence::{EntityCandidate, MemoryCandidate, Proposition, RelationCandidate};
    let span = |x: &Value| -> Option<(i64, i64)> {
        let a = x.as_array()?;
        if a.len() != 2 { return None; }
        Some((a[0].as_i64()?, a[1].as_i64()?))
    };
    let entities = v.get("entities").and_then(|x| x.as_array()).map(|a| a.iter().map(|e| EntityCandidate {
        name: json_str(e, "name", ""),
        entity_type: json_str(e, "entity_type", "unknown"),
        aliases: json_strs(e, "aliases"),
        span_start: e.get("span_start").and_then(|x| x.as_i64()),
        span_end: e.get("span_end").and_then(|x| x.as_i64()),
    }).collect()).unwrap_or_default();
    let relations = v.get("relations").and_then(|x| x.as_array()).map(|a| a.iter().map(|r| RelationCandidate {
        from_name: json_str(r, "from_name", ""), to_name: json_str(r, "to_name", ""),
        relation: json_str(r, "relation", ""),
        confidence: r.get("confidence").and_then(|x| x.as_f64()).unwrap_or(0.5),
        valid_from: r.get("valid_from").and_then(|x| x.as_f64()),
        valid_to: r.get("valid_to").and_then(|x| x.as_f64()),
    }).collect()).unwrap_or_default();
    let proposition = v.get("proposition").and_then(|p| {
        if p.is_null() { return None; }
        Some(Proposition {
            content: json_str(p, "content", ""),
            keywords: json_strs(p, "keywords"), tags: json_strs(p, "tags"),
            predicate: p.get("predicate").and_then(|x| x.as_str()).map(|s| s.to_string()),
            arguments: json_strs(p, "arguments"),
            source_span: p.get("source_span").and_then(span),
        })
    });
    MemoryCandidate {
        kind: json_str(v, "kind", ""), content: json_str(v, "content", ""),
        evidence: json_str(v, "evidence", ""),
        confidence: v.get("confidence").and_then(|x| x.as_f64()).unwrap_or(0.0),
        structured: v.get("structured").and_then(|x| x.as_object()).cloned(),
        entities, relations,
        valid_from: v.get("valid_from").and_then(|x| x.as_f64()),
        valid_to: v.get("valid_to").and_then(|x| x.as_f64()),
        source_span: v.get("source_span").and_then(span),
        proposition,
    }
}

#[cfg(feature = "python")]
fn link_candidate_from_value(v: &Value) -> crate::intelligence::SchemaLinkCandidate {
    crate::intelligence::SchemaLinkCandidate {
        from_id: json_str(v, "from_id", ""), to_id: json_str(v, "to_id", ""),
        relation: json_str(v, "relation", "schema_link"),
        confidence: v.get("confidence").and_then(|x| x.as_f64()).unwrap_or(0.7),
        reason: json_str(v, "reason", ""), evidence: json_str(v, "evidence", ""),
        source_rank: v.get("source_rank").and_then(|x| x.as_i64()),
        source_score: v.get("source_score").and_then(|x| x.as_f64()),
    }
}

#[cfg(feature = "python")]
fn patch_candidate_from_value(v: &Value) -> crate::intelligence::SchemaPatchCandidate {
    crate::intelligence::SchemaPatchCandidate {
        target_id: json_str(v, "target_id", ""), content: json_str(v, "content", ""),
        keywords: json_strs(v, "keywords"), tags: json_strs(v, "tags"),
        action: json_str(v, "action", "update"),
        confidence: v.get("confidence").and_then(|x| x.as_f64()).unwrap_or(0.7),
        reason: json_str(v, "reason", ""),
        source_rank: v.get("source_rank").and_then(|x| x.as_i64()),
        source_score: v.get("source_score").and_then(|x| x.as_f64()),
    }
}

#[cfg(feature = "python")]
fn views_to_py(py: Python<'_>, views: &[crate::intelligence::SchemaUnitView]) -> Vec<PyObject> {
    let Ok(types) = py.import("types") else { return Vec::new() };
    let Ok(ns_cls) = types.getattr("SimpleNamespace") else { return Vec::new() };
    let mut out = Vec::new();
    for v in views {
        let kw = pyo3::types::PyDict::new(py);
        let _ = kw.set_item("item_id", &v.item_id);
        let _ = kw.set_item("content", &v.content);
        let _ = kw.set_item("keywords", v.keywords.clone());
        let _ = kw.set_item("tags", v.tags.clone());
        let _ = kw.set_item("predicate", v.predicate.clone());
        let _ = kw.set_item("arguments", v.arguments.clone());
        let _ = kw.set_item("source_item_ids", v.source_item_ids.clone());
        let _ = kw.set_item("scope", &v.scope);
        let _ = kw.set_item("tainted", v.tainted);
        if let Ok(o) = ns_cls.call((), Some(&kw)) { out.push(o.unbind()); }
    }
    out
}

#[cfg(feature = "python")]
struct PyEmbedderAdapter {
    obj: Py<PyAny>,
    spec: crate::intelligence::EmbeddingSpec,
}
#[cfg(feature = "python")]
impl PyEmbedderAdapter {
    fn new(obj: &Bound<'_, PyAny>) -> Self {
        let spec = obj.getattr("spec").ok();
        let model_id = spec.as_ref().and_then(|s| s.getattr("model_id").ok())
            .and_then(|v| v.extract::<String>().ok()).unwrap_or_default();
        let dim = spec.as_ref().and_then(|s| s.getattr("dim").ok())
            .and_then(|v| v.extract::<usize>().ok()).unwrap_or(0);
        let normalize = spec.as_ref().and_then(|s| s.getattr("normalize").ok())
            .and_then(|v| v.extract::<bool>().ok()).unwrap_or(true);
        Self { obj: obj.clone().unbind(), spec: crate::intelligence::EmbeddingSpec { model_id, dim, normalize } }
    }
}
#[cfg(feature = "python")]
impl crate::intelligence::Embedder for PyEmbedderAdapter {
    fn spec(&self) -> &crate::intelligence::EmbeddingSpec { &self.spec }
    fn embed(&self, texts: &[String]) -> Vec<Vec<f64>> {
        Python::with_gil(|py| {
            let obj = self.obj.bind(py);
            match obj.call_method1("embed", (texts.to_vec(),)) {
                Ok(res) => res.extract::<Vec<Vec<f64>>>().unwrap_or_default(),
                Err(_) => Vec::new(),
            }
        })
    }
}

#[cfg(feature = "python")]
struct PyExtractorAdapter { obj: Py<PyAny>, model_id: String, prompt_version: String }
#[cfg(feature = "python")]
impl PyExtractorAdapter {
    fn new(obj: &Bound<'_, PyAny>) -> Self {
        let model_id = obj.getattr("model_id").ok()
            .and_then(|v| v.extract::<String>().ok()).unwrap_or_default();
        let prompt_version = obj.getattr("prompt_version").ok()
            .and_then(|v| v.extract::<String>().ok()).unwrap_or_default();
        Self { obj: obj.clone().unbind(), model_id, prompt_version }
    }
}
#[cfg(feature = "python")]
impl crate::intelligence::Extractor for PyExtractorAdapter {
    fn model_id(&self) -> &str { &self.model_id }
    fn prompt_version(&self) -> &str { &self.prompt_version }
    fn extract(&self, turn: &crate::intelligence::IngestTurn) -> Vec<crate::intelligence::MemoryCandidate> {
        Python::with_gil(|py| {
            let Ok(types) = py.import("types") else { return Vec::new() };
            let Ok(ns_cls) = types.getattr("SimpleNamespace") else { return Vec::new() };
            let kw = pyo3::types::PyDict::new(py);
            let _ = kw.set_item("user_text", &turn.user_text);
            let _ = kw.set_item("assistant_text", &turn.assistant_text);
            let _ = kw.set_item("ts", turn.ts);
            let _ = kw.set_item("session", turn.session.clone());
            let _ = kw.set_item("source", to_py_value(py, &Value::Object(turn.source.clone())));
            let Ok(turn_obj) = ns_cls.call((), Some(&kw)) else { return Vec::new() };
            let obj = self.obj.bind(py);
            let Ok(res) = obj.call_method1("extract", (turn_obj,)) else { return Vec::new() };
            let items = res.extract::<Vec<PyObject>>().unwrap_or_default();
            items.iter().filter_map(|o| py_obj_to_value(py, o.bind(py)).map(|v| candidate_from_value(&v))).collect()
        })
    }
}

#[cfg(feature = "python")]
struct PySchemaLinkerAdapter { obj: Py<PyAny>, model_id: String, prompt_version: String }
#[cfg(feature = "python")]
impl PySchemaLinkerAdapter {
    fn new(obj: &Bound<'_, PyAny>) -> Self {
        let model_id = obj.getattr("model_id").ok()
            .and_then(|v| v.extract::<String>().ok()).unwrap_or_default();
        let prompt_version = obj.getattr("prompt_version").ok()
            .and_then(|v| v.extract::<String>().ok()).unwrap_or_default();
        Self { obj: obj.clone().unbind(), model_id, prompt_version }
    }
}
#[cfg(feature = "python")]
impl crate::intelligence::SchemaLinker for PySchemaLinkerAdapter {
    fn model_id(&self) -> &str { &self.model_id }
    fn prompt_version(&self) -> &str { &self.prompt_version }
    fn link(&self, units: &[crate::intelligence::SchemaUnitView],
            candidates: &[crate::intelligence::SchemaUnitView]) -> Vec<crate::intelligence::SchemaLinkCandidate> {
        Python::with_gil(|py| {
            let u = views_to_py(py, units);
            let c = views_to_py(py, candidates);
            let obj = self.obj.bind(py);
            let Ok(res) = obj.call_method1("link", (u, c)) else { return Vec::new() };
            let items = res.extract::<Vec<PyObject>>().unwrap_or_default();
            items.iter().filter_map(|o| py_obj_to_value(py, o.bind(py)).map(|v| link_candidate_from_value(&v))).collect()
        })
    }
}

#[cfg(feature = "python")]
struct PySchemaUpdaterAdapter { obj: Py<PyAny>, model_id: String, prompt_version: String }
#[cfg(feature = "python")]
impl PySchemaUpdaterAdapter {
    fn new(obj: &Bound<'_, PyAny>) -> Self {
        let model_id = obj.getattr("model_id").ok()
            .and_then(|v| v.extract::<String>().ok()).unwrap_or_default();
        let prompt_version = obj.getattr("prompt_version").ok()
            .and_then(|v| v.extract::<String>().ok()).unwrap_or_default();
        Self { obj: obj.clone().unbind(), model_id, prompt_version }
    }
}
#[cfg(feature = "python")]
impl crate::intelligence::SchemaUpdater for PySchemaUpdaterAdapter {
    fn model_id(&self) -> &str { &self.model_id }
    fn prompt_version(&self) -> &str { &self.prompt_version }
    fn update(&self, units: &[crate::intelligence::SchemaUnitView],
              candidates: &[crate::intelligence::SchemaUnitView]) -> Vec<crate::intelligence::SchemaPatchCandidate> {
        Python::with_gil(|py| {
            let u = views_to_py(py, units);
            let c = views_to_py(py, candidates);
            let obj = self.obj.bind(py);
            let Ok(res) = obj.call_method1("update", (u, c)) else { return Vec::new() };
            let items = res.extract::<Vec<PyObject>>().unwrap_or_default();
            items.iter().filter_map(|o| py_obj_to_value(py, o.bind(py)).map(|v| patch_candidate_from_value(&v))).collect()
        })
    }
}

#[cfg(feature = "python")]
struct PyVectorIndexAdapter { obj: Py<PyAny> }
#[cfg(feature = "python")]
impl PyVectorIndexAdapter {
    fn new(obj: &Bound<'_, PyAny>) -> Self { Self { obj: obj.clone().unbind() } }
}
#[cfg(feature = "python")]
impl crate::intelligence::VectorIndex for PyVectorIndexAdapter {
    fn upsert(&self, item_id: &str, vector: &[f64], model_id: &str, content_hash: &str, ts: f64) {
        Python::with_gil(|py| {
            let obj = self.obj.bind(py);
            let kw = pyo3::types::PyDict::new(py);
            let _ = kw.set_item("model_id", model_id);
            let _ = kw.set_item("content_hash", content_hash);
            let _ = kw.set_item("ts", ts);
            let _ = obj.call_method("upsert", (item_id, vector.to_vec()), Some(&kw));
        });
    }
    fn remove(&self, item_id: &str) {
        Python::with_gil(|py| {
            let _ = self.obj.bind(py).call_method1("remove", (item_id,));
        });
    }
    fn search(&self, vector: &[f64], k: usize, model_id: &str,
              allowed: Option<&[String]>) -> Vec<crate::intelligence::VectorHit> {
        Python::with_gil(|py| {
            let obj = self.obj.bind(py);
            let kw = pyo3::types::PyDict::new(py);
            let _ = kw.set_item("k", k);
            let _ = kw.set_item("model_id", model_id);
            let _ = kw.set_item("allowed_item_ids", allowed.map(|a| a.to_vec()));
            let Ok(res) = obj.call_method("search", (vector.to_vec(),), Some(&kw)) else { return Vec::new() };
            let items = res.extract::<Vec<PyObject>>().unwrap_or_default();
            items.iter().filter_map(|o| {
                let v = py_obj_to_value(py, o.bind(py))?;
                Some(crate::intelligence::VectorHit {
                    item_id: json_str(&v, "item_id", ""),
                    score: v.get("score").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    model_id: json_str(&v, "model_id", ""),
                })
            }).collect()
        })
    }
    fn rebuild(&self, items: &[(String, String, String)]) {
        Python::with_gil(|py| {
            let obj = self.obj.bind(py);
            let list: Vec<(String, String, String)> = items.to_vec();
            let _ = obj.call_method1("rebuild", (list,));
        });
    }
}

#[cfg(feature = "python")]
struct PyRerankerAdapter { obj: Py<PyAny> }
#[cfg(feature = "python")]
impl PyRerankerAdapter {
    fn new(obj: &Bound<'_, PyAny>) -> Self { Self { obj: obj.clone().unbind() } }
}
#[cfg(feature = "python")]
impl crate::intelligence::Reranker for PyRerankerAdapter {
    fn rerank(&self, query: &str, hits: &[crate::Hit], k: usize) -> Vec<crate::Hit> {
        Python::with_gil(|py| {
            let obj = self.obj.bind(py);
            let py_hits: Vec<PyObject> = hits.iter().map(|h| {
                let v = json!({
                    "item": serde_json::to_value(&h.item).unwrap_or_else(|_| json!({})),
                    "score": h.score,
                    "breakdown": Value::Object(h.breakdown.clone()),
                });
                to_py_value(py, &v)
            }).collect();
            let kw = pyo3::types::PyDict::new(py);
            let _ = kw.set_item("k", k);
            let Ok(res) = obj.call_method("rerank", (query, py_hits), Some(&kw)) else { return hits.to_vec() };
            let items = res.extract::<Vec<PyObject>>().unwrap_or_default();
            items.iter().filter_map(|o| {
                let v = py_obj_to_value(py, o.bind(py))?;
                let item: crate::Item = serde_json::from_value(v.get("item")?.clone()).ok()?;
                Some(crate::Hit {
                    item,
                    score: v.get("score").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    breakdown: v.get("breakdown").and_then(|b| b.as_object()).cloned().unwrap_or_default(),
                })
            }).collect()
        })
    }
}

#[cfg(feature = "python")]
struct PyExecutorAdapter { obj: Py<PyAny>, tokens: std::sync::Mutex<Vec<Py<PyAny>>> }
#[cfg(feature = "python")]
impl PyExecutorAdapter {
    fn new(obj: &Bound<'_, PyAny>) -> Self {
        Self { obj: obj.clone().unbind(), tokens: std::sync::Mutex::new(Vec::new()) }
    }
}
#[cfg(feature = "python")]
impl crate::procedure_executor::ProcedureExecutor for PyExecutorAdapter {
    fn snapshot(&self) -> String {
        Python::with_gil(|py| {
            match self.obj.bind(py).call_method0("snapshot") {
                Ok(tok) => {
                    let mut t = self.tokens.lock().unwrap();
                    t.push(tok.unbind());
                    format!("tok{}", t.len() - 1)
                }
                Err(_) => "tok-none".to_string(),
            }
        })
    }
    fn restore(&self, token: &str) {
        Python::with_gil(|py| {
            let Some(idx) = token.strip_prefix("tok").and_then(|s| s.parse::<usize>().ok()) else { return };
            let tok = { self.tokens.lock().unwrap().get(idx).map(|t| t.clone_ref(py)) };
            if let Some(tok) = tok {
                let _ = self.obj.bind(py).call_method1("restore", (tok,));
            }
        })
    }
    fn run(&self, procedure: &Value, case: &Value, apply: bool) -> Value {
        Python::with_gil(|py| {
            let p = to_py_value(py, procedure);
            let c = to_py_value(py, case);
            let kw = pyo3::types::PyDict::new(py);
            let _ = kw.set_item("apply", apply);
            let obj = self.obj.bind(py);
            match obj.call_method("run", (p, c), Some(&kw)) {
                Ok(res) => py_obj_to_value(py, &res).unwrap_or_else(|| json!({})),
                Err(_) => json!({}),
            }
        })
    }
}

#[cfg(feature = "python")]
#[pymodule]
fn ouroboros_mem_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMemoryCore>()?;
    m.add("ENGINE", "rust")?;
    m.add("VERSION", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

#[cfg(not(feature = "python"))]
pub fn register_stub() {}
