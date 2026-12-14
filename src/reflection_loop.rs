//! Reflection loop (Python reflection_loop.py): four probes + sweep probe,
//! plan propose/evaluate/select, plan execute state machine.

use crate::{MemoryCore, QueryOpts, Source, WriteOpts};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

const STOP: &[&str] = &[
    "the","a","an","is","was","were","are","be","been","being","have","has","had","do","does","did",
    "will","would","could","should","may","might","can","shall","to","of","in","for","on","with",
    "at","by","from","as","into","through","during","before","after","above","below","between",
    "about","up","out","off","over","and","but","or","nor","not","so","yet","both","either",
    "neither","this","that","these","those","very","just","too","also","only","more","most","any",
    "each","every","all","few","own","same","other","another","such","which","what","who","whom",
    "whose","it","its","i","we","you","he","she","they","me","him","her","us","them",
    "需要","进行","为了","一个","这个","那个","已经","可以","应该","我们","他们","你们","什么","怎么","然后","因为","所以","但是",
];

const NEG_MARKERS: &[&str] = &[
    "not","never","no","cannot","can't","doesn't","doesnt","isn't","isnt","won't","wont","don't","dont","didn't","didnt",
];

pub fn tokens(text: &str) -> Vec<String> {
    let low = text.to_lowercase();
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    for c in low.chars() {
        if c.is_ascii_alphabetic() || c == '\'' || c == '-' || c == '_' || c.is_ascii_digit() {
            cur.push(c);
        } else {
            if cur.chars().next().map(|f| f.is_ascii_alphabetic()).unwrap_or(false) && !cur.is_empty() {
                out.push(cur.clone());
            }
            cur.clear();
        }
    }
    if !cur.is_empty() && cur.chars().next().map(|f| f.is_ascii_alphabetic()).unwrap_or(false) { out.push(cur); }
    let chars: Vec<char> = low.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if ('\u{4e00}'..='\u{9fff}').contains(&chars[i]) {
            let mut j = i;
            while j < chars.len() && ('\u{4e00}'..='\u{9fff}').contains(&chars[j]) { j += 1; }
            if j - i == 1 { out.push(chars[i].to_string()); }
            else { for w in chars[i..j].windows(2) { out.push(w.iter().collect()); } }
            i = j;
        } else { i += 1; }
    }
    out
}

fn stop_set() -> HashSet<&'static str> { STOP.iter().copied().collect() }

pub fn extract_themes(contents: &[String], top_n: usize) -> Vec<Value> {
    let stop = stop_set();
    let mut counts: BTreeMap<String, i64> = BTreeMap::new();
    for c in contents {
        for w in tokens(c).into_iter().collect::<HashSet<_>>() {
            if !stop.contains(w.as_str()) { *counts.entry(w).or_insert(0) += 1; }
        }
    }
    if counts.is_empty() { return Vec::new(); }
    let n = (contents.len().max(1)) as i64;
    let floor = (n * 20 / 100).max(2);
    let mut ranked: Vec<(String, i64)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut out = Vec::new();
    for (word, cnt) in ranked.into_iter().take(top_n * 3) {
        if cnt >= floor {
            out.push(json!({"word": word, "count": cnt}));
            if out.len() >= top_n { break; }
        }
    }
    out
}

pub fn detect_contradictions(items: &[crate::Item]) -> Vec<Value> {
    let stop = stop_set();
    let core = |it: &crate::Item| -> HashSet<String> {
        tokens(&it.content).into_iter().filter(|w| !stop.contains(w.as_str())).collect()
    };
    let negated = |it: &crate::Item| -> bool {
        let text = it.content.to_lowercase();
        if ["不","未","无","非","没"].iter().any(|m| text.contains(m)) { return true; }
        let toks: HashSet<String> = tokens(&text).into_iter().collect();
        NEG_MARKERS.iter().any(|m| toks.contains(*m))
    };
    let mut out = Vec::new();
    for i in 0..items.len() {
        for j in (i + 1)..items.len() {
            let (a, b) = (&items[i], &items[j]);
            if negated(a) == negated(b) { continue; }
            let inter = core(a).intersection(&core(b)).count();
            if inter >= 2 {
                out.push(json!({
                    "a": a.id, "b": b.id,
                    "mem_a": a.content.chars().take(60).collect::<String>(),
                    "mem_b": b.content.chars().take(60).collect::<String>(),
                }));
                if out.len() >= 3 { return out; }
            }
        }
    }
    out
}

pub fn reflect_network(core: &MemoryCore, query: &str, session: &str, num_reflections: usize, top_k: usize) -> Value {
    if !core.slot_bool_pub("reflect_network_enabled", false) {
        return json!({"status": "disabled", "id": Value::Null, "findings": [], "evidence_n": 0});
    }
    let res = core.recall(query, top_k, None, &QueryOpts::default());
    let hits: Vec<crate::Hit> = match res.get("hits").and_then(|v| v.as_array()) {
        Some(a) => a.iter().filter_map(|h| serde_json::from_value::<crate::Hit>(h.clone()).ok()).collect(),
        None => Vec::new(),
    };
    let items: Vec<crate::Item> = hits.iter().map(|h| h.item.clone()).collect();
    let evidence_ids: Vec<String> = items.iter().map(|it| it.id.clone()).collect();
    if items.is_empty() {
        return json!({"status": "no_evidence", "id": Value::Null, "findings": [], "evidence_n": 0, "actual_source": "reflect_network"});
    }
    let mut findings: Vec<Value> = Vec::new();
    for t in extract_themes(&items.iter().map(|it| it.content.clone()).collect::<Vec<_>>(), 3) {
        let word = t.get("word").and_then(|v| v.as_str()).unwrap_or("");
        let cnt = t.get("count").and_then(|v| v.as_i64()).unwrap_or(0);
        findings.push(json!({"kind": "theme",
            "text": format!("反复出现的主题『{}』出现在 {}/{} 条与当前查询相关的记忆中。", word, cnt, items.len())}));
    }
    for c in detect_contradictions(&items) {
        findings.push(json!({"kind": "contradiction",
            "text": format!("检测到矛盾：『{}』与『{}』互相冲突。",
                c.get("mem_a").and_then(|v| v.as_str()).unwrap_or(""),
                c.get("mem_b").and_then(|v| v.as_str()).unwrap_or(""))}));
    }
    let mut nets: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for it in &items {
        nets.entry(it.network.clone()).or_default().push(crate::effective_importance(it));
    }
    if nets.len() > 1 {
        let parts: Vec<String> = nets.iter().map(|(net, v)| {
            format!("{}(avg_imp={:.2},n={})", net, v.iter().sum::<f64>() / v.len() as f64, v.len())
        }).collect();
        let top_net = nets.iter().max_by_key(|(_, v)| v.len()).map(|(k, _)| k.clone()).unwrap_or_default();
        findings.push(json!({"kind": "cross_net",
            "text": format!("跨 {} 个记忆系综合：{}。当前查询主要来自 {} 系。", nets.len(), parts.join("; "), top_net)}));
    }
    let high: Vec<&crate::Item> = items.iter().filter(|it| crate::effective_importance(it) > 0.7).collect();
    if !high.is_empty() {
        let tops: Vec<String> = high.iter().take(3).map(|it| it.content.chars().take(80).collect()).collect();
        findings.push(json!({"kind": "high_importance",
            "text": format!("{} 条高重要性记忆收敛于核心：{}", high.len(), tops.join("; "))}));
    }
    if core.slot_bool_pub("replay_sweep_enabled", false) {
        let sw = core.policy_sweep_pub(None, 5000);
        let by_mode = sw.get("by_mode").and_then(|v| v.as_object()).cloned().unwrap_or_default();
        let mut ranked: Vec<(String, Value)> = by_mode.into_iter()
            .filter(|(_, v)| !v.get("thin").and_then(|x| x.as_bool()).unwrap_or(false)
                && v.get("reward_mean").map(|x| !x.is_null()).unwrap_or(false))
            .collect();
        if ranked.len() >= 2 {
            ranked.sort_by(|a, b| {
                let ra = a.1.get("reward_mean").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let rb = b.1.get("reward_mean").and_then(|v| v.as_f64()).unwrap_or(0.0);
                rb.partial_cmp(&ra).unwrap_or(std::cmp::Ordering::Equal)
            });
            let (m1, v1) = &ranked[0]; let (m2, v2) = &ranked[1];
            let r1 = v1.get("reward_mean").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let r2 = v2.get("reward_mean").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let l1 = v1.get("labeled").and_then(|v| v.as_i64()).unwrap_or(0);
            let l2 = v2.get("labeled").and_then(|v| v.as_i64()).unwrap_or(0);
            findings.push(json!({"kind": "policy_sweep",
                "text": format!("策略面回放：{} 档 helpful 率 {:.2} (n={}) 优于 {} 的 {:.2} (n={})。",
                    m1, r1, l1, m2, r2, l2),
                "sweep_n": l1 + l2}));
        }
    }
    if findings.is_empty() {
        findings.push(json!({"kind": "single",
            "text": format!("查询『{}』相关记忆 {} 条，未检出主题/矛盾/跨网结构信号。", query, items.len())}));
    }
    let findings_text: Vec<String> = findings.iter().take(num_reflections + 2)
        .filter_map(|f| f.get("text").and_then(|v| v.as_str()).map(|s| s.to_string())).collect();
    let ep = if session.is_empty() { "default".to_string() } else { session.to_string() };
    let ctx = json!({"query": query, "findings": findings_text.join(" "),
                     "n": items.len(), "evidence_ids": evidence_ids, "episode": ep});
    let out = core.reflect_trigger("network_synthesis", &ctx, Some(&ep));
    json!({
        "status": out.get("status").cloned().unwrap_or(Value::Null),
        "id": out.get("id").cloned().unwrap_or(Value::Null),
        "findings": findings, "evidence_n": items.len(),
        "actual_source": "reflect_network",
        "parents": out.get("parents").cloned().unwrap_or(json!([])),
    })
}

const GOAL_KW: &[&str] = &["should","need","must","recommend","suggest","plan","action","应","需","必须","建议"];

pub fn extract_key_terms(texts: &[String], top_n: usize) -> Vec<String> {
    let stop = stop_set();
    let mut counts: BTreeMap<String, i64> = BTreeMap::new();
    for t in texts {
        for w in tokens(t).into_iter().collect::<HashSet<_>>() {
            if !stop.contains(w.as_str()) && w.chars().count() > 1 { *counts.entry(w).or_insert(0) += 1; }
        }
    }
    let mut ranked: Vec<(String, i64)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked.into_iter().take(top_n).map(|(w, _)| w).collect()
}

pub fn synthesize_plan(reflections: &[String], goal: &str, variant: i64, evidence_n: i64) -> Value {
    let plan_goal = if !goal.is_empty() {
        goal.to_string()
    } else {
        let mut picked = String::new();
        'outer: for r in reflections {
            for s in r.split('。') {
                let s = s.trim();
                if s.chars().count() > 10 && GOAL_KW.iter().any(|kw| s.to_lowercase().contains(kw)) {
                    picked = s.to_string();
                    break 'outer;
                }
            }
        }
        if picked.is_empty() { format!("应用 {} 条反思的结论", reflections.len()) } else { picked }
    };
    let key_terms = extract_key_terms(reflections, 5);
    let kt = |i: usize, dflt: &str| key_terms.get(i).cloned().unwrap_or_else(|| dflt.to_string());
    let base: Vec<String> = vec![
        "分析记忆系之间的模式与矛盾".into(),
        "综合跨系洞察（主题/矛盾/重要性）".into(),
        "验证矛盾记忆并记录处理决定".into(),
        format!("按证据条数（n={}）排序行动优先级", evidence_n),
        format!("执行目标导向的检索验证：{}", plan_goal.chars().take(40).collect::<String>()),
    ];
    let actions: Vec<String> = match variant {
        0 => { let mut v = vec![format!("深度反思核心词『{}』", kt(0, "主概念"))]; v.extend(base.iter().cloned()); v.push("以模拟执行评估计划有效性".into()); v }
        1 => { let mut v = base.clone(); v.push(format!("探索替代解读『{}』", kt(1, "次概念"))); v.push("与既往计划结果对照".into()); v }
        2 => { let mut v = vec![format!("交叉核验 {} 条反思假设", reflections.len())]; v.extend(base.iter().cloned()); v.push("多系视角合成复合行动".into()); v }
        _ => base.clone(),
    };
    let joined = reflections.join(" ");
    let mut prereqs: Vec<String> = Vec::new();
    if joined.contains('跨') && joined.contains('系') { prereqs.push("跨系对齐已验证".into()); }
    if joined.contains("矛盾") { prereqs.push("矛盾已处理".into()); }
    if prereqs.is_empty() { prereqs.push("记忆检索已完成".into()); }
    let mut priority: f64 = if reflections.is_empty() { 0.2 } else { 0.5 };
    if reflections.iter().any(|r| r.contains("矛盾")) { priority = 0.65; }
    json!({"goal": plan_goal, "actions": actions, "priority": (priority * 100.0).round() / 100.0,
           "prerequisites": prereqs, "variant": variant, "num_reflections": reflections.len()})
}

fn reflect_rows(core: &MemoryCore) -> Vec<(String, String)> {
    core.store.with_conn(|c| {
        let mut stmt = match c.prepare("SELECT id, content FROM items WHERE kind='reflective' ORDER BY created_at DESC LIMIT 5") {
            Ok(s) => s, Err(_) => return Ok(Vec::new()),
        };
        let mut rows = match stmt.query([]) { Ok(r) => r, Err(_) => return Ok(Vec::new()) };
        let mut out = Vec::new();
        while let Ok(Some(r)) = rows.next() {
            out.push((r.get::<_, String>(0).unwrap_or_default(), r.get::<_, String>(1).unwrap_or_default()));
        }
        Ok(out)
    }).unwrap_or_default()
}

fn reflect_version(core: &MemoryCore) -> i64 {
    core.store.with_conn(|c| {
        Ok(c.query_row("SELECT COUNT(*) FROM items WHERE kind='reflective'", [], |r| r.get::<_, i64>(0)).unwrap_or(0))
    }).unwrap_or(0)
}

pub fn plan_from_reflections(core: &MemoryCore, session: &str, goal: &str, num_plans: usize) -> Value {
    if !core.slot_bool_pub("plan_enabled", false) {
        return json!({"status": "disabled", "plan": Value::Null});
    }
    let ws = core.get_working_state_pub(session).unwrap_or(json!({}));
    let state = ws.get("state").cloned().unwrap_or(json!({}));
    let rows = reflect_rows(core);
    let reflections: Vec<String> = rows.iter().map(|(_, c)| c.clone()).collect();
    if reflections.is_empty() {
        return json!({"status": "no_reflections", "plan": Value::Null});
    }
    let mut evidence_n: i64 = 0;
    for (rid, _) in &rows {
        evidence_n += core.store.with_conn(|c| {
            Ok(c.query_row("SELECT COUNT(*) FROM refs WHERE from_id=?1 AND relation='cites'", rusqlite::params![rid], |r| r.get::<_, i64>(0)).unwrap_or(0))
        }).unwrap_or(0);
    }
    let proposals: Vec<Value> = (0..num_plans.max(1)).map(|v| synthesize_plan(&reflections, goal, v as i64, evidence_n)).collect();
    let score = |p: &Value| -> f64 {
        let prereqs = p.get("prerequisites").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let joined = prereqs.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(" ");
        let exec_ok = if prereqs.is_empty() { 1.0 } else if joined.contains("检索已完成") { 0.8 } else { 0.5 };
        let coverage = if evidence_n > 0 { (evidence_n as f64 / 10.0).min(1.0) } else { 0.2 };
        0.5 * p.get("priority").and_then(|v| v.as_f64()).unwrap_or(0.0) + 0.3 * exec_ok + 0.2 * coverage
    };
    let best = proposals.iter().max_by(|a, b| score(a).partial_cmp(&score(b)).unwrap_or(std::cmp::Ordering::Equal)).cloned().unwrap_or(json!({}));
    let mut plan = best.clone();
    if core.slot_bool_pub("replay_sweep_enabled", false) {
        let sw = core.policy_sweep_pub(None, 5000);
        let by_mode = sw.get("by_mode").and_then(|v| v.as_object()).cloned().unwrap_or_default();
        let mut ranked: Vec<(String, Value)> = by_mode.into_iter()
            .filter(|(_, v)| !v.get("thin").and_then(|x| x.as_bool()).unwrap_or(false)
                && v.get("reward_mean").map(|x| !x.is_null()).unwrap_or(false))
            .collect();
        if ranked.len() >= 2 {
            ranked.sort_by(|a, b| {
                let ra = a.1.get("reward_mean").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let rb = b.1.get("reward_mean").and_then(|v| v.as_f64()).unwrap_or(0.0);
                rb.partial_cmp(&ra).unwrap_or(std::cmp::Ordering::Equal)
            });
            let (m1, v1) = &ranked[0]; let (m2, v2) = &ranked[1];
            let r1 = v1.get("reward_mean").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let r2 = v2.get("reward_mean").and_then(|v| v.as_f64()).unwrap_or(0.0);
            if r1 - r2 >= 0.15 {
                let l1 = v1.get("labeled").and_then(|v| v.as_i64()).unwrap_or(0);
                let l2 = v2.get("labeled").and_then(|v| v.as_i64()).unwrap_or(0);
                let mut acts: Vec<Value> = vec![json!(format!(
                    "切换默认模式至 {}（依据台账回放 sweep：{} helpful 率 {:.2} n={}，优于 {} {:.2} n={}）",
                    m1, m1, r1, l1, m2, r2, l2))];
                if let Some(a) = plan.get("actions").and_then(|v| v.as_array()) { acts.extend(a.iter().cloned()); }
                if let Some(m) = plan.as_object_mut() {
                    m.insert("actions".into(), Value::Array(acts));
                    m.insert("sweep_suggestion".into(), json!({
                        "threshold_source": "engineering", "winner": m1,
                        "runner_up": m2, "delta": ((r1 - r2) * 10000.0).round() / 10000.0}));
                }
            }
        }
    }
    let from_step = ws.get("step").and_then(|v| v.as_i64()).unwrap_or(0);
    if let Some(m) = plan.as_object_mut() {
        m.insert("status".into(), json!("pending"));
        m.insert("from_step".into(), json!(from_step));
        m.insert("created_at".into(), json!(crate::now_seconds()));
        m.insert("score".into(), json!((score(&best) * 1000.0).round() / 1000.0));
    }
    let mut plans: Vec<Value> = state.get("plans").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    plans.push(plan.clone());
    let mut new_state = state.as_object().cloned().unwrap_or_default();
    new_state.insert("plans".into(), json!(plans));
    if !new_state.contains_key("reflection_ids") {
        new_state.insert("reflection_ids".into(), ws.get("state").and_then(|s| s.get("reflection_ids")).cloned().unwrap_or(json!([])));
    }
    let goal_v = if goal.is_empty() { ws.get("goal").cloned().unwrap_or(Value::Null) } else { json!(goal) };
    let _ = core.update_working_state_pub(session, Some(&goal_v), Some(&Value::Object(new_state)));
    let _ = core.store.log(crate::now_seconds(), "plan_create", Some(session), &json!({
        "goal": plan.get("goal").cloned().unwrap_or(Value::Null),
        "score": plan.get("score").cloned().unwrap_or(Value::Null),
        "variant": plan.get("variant").cloned().unwrap_or(Value::Null)}));
    json!({"status": "planned", "plan": plan})
}

pub fn execute_plan(core: &MemoryCore, session: &str, plan_index: i64, max_steps: Option<usize>) -> Value {
    if !core.slot_bool_pub("plan_execute_enabled", false) {
        return json!({"status": "disabled", "actions_taken": 0});
    }
    let ws = core.get_working_state_pub(session).unwrap_or(json!({}));
    let state = ws.get("state").cloned().unwrap_or(json!({}));
    let mut plans: Vec<Value> = state.get("plans").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    if plans.is_empty() { return json!({"status": "no_plan", "actions_taken": 0}); }
    let idx: i64 = if plan_index >= 0 { plan_index } else { plans.len() as i64 - 1 };
    if idx < 0 || idx as usize >= plans.len() { return json!({"status": "no_plan", "actions_taken": 0}); }
    let mut plan = plans[idx as usize].clone();
    let mut actions: Vec<String> = plan.get("actions").and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
    if actions.is_empty() { return json!({"status": "no_plan", "actions_taken": 0}); }
    let start = plan.get("executed_steps").and_then(|v| v.as_i64()).unwrap_or(0).max(0) as usize;
    let ver_now = reflect_version(core);
    let ver_at_plan = plan.get("reflect_version").and_then(|v| v.as_i64()).unwrap_or(0);
    if start > 0 && ver_at_plan != 0 && ver_now != ver_at_plan {
        let fresh: Vec<String> = reflect_rows(core).into_iter().map(|(_, c)| c).collect();
        let replanned = synthesize_plan(&fresh, plan.get("goal").and_then(|v| v.as_str()).unwrap_or(""),
            plan.get("variant").and_then(|v| v.as_i64()).unwrap_or(0), actions.len() as i64);
        let rem: Vec<String> = replanned.get("actions").and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
        let tail: Vec<String> = if start < rem.len() { rem[start..].to_vec() } else { Vec::new() };
        actions = actions[..start].to_vec();
        actions.extend(tail);
        if let Some(m) = plan.as_object_mut() {
            m.insert("replanned_at".into(), json!(crate::now_seconds()));
            m.insert("reflect_version".into(), json!(ver_now));
        }
    }
    let limit = match max_steps {
        None => actions.len(),
        Some(mx) => actions.len().min(start + mx),
    };
    let save = |plans: &Vec<Value>, state: &Value| {
        let mut st = state.as_object().cloned().unwrap_or_default();
        st.insert("plans".into(), json!(plans));
        let _ = core.update_working_state_pub(session, None, Some(&Value::Object(st)));
    };
    if plan.get("status").and_then(|v| v.as_str()) != Some("executing") {
        if let Some(m) = plan.as_object_mut() {
            m.insert("status".into(), json!("executing"));
            if !m.contains_key("reflect_version") { m.insert("reflect_version".into(), json!(ver_now)); }
        }
        plans[idx as usize] = plan.clone();
        save(&plans, &state);
    }
    let mut taken = 0i64;
    for i in start..limit {
        let goal: String = plan.get("goal").and_then(|v| v.as_str()).unwrap_or("").chars().take(40).collect();
        let text = format!("计划执行[{}] step{}: {}", goal, i, actions[i]);
        let mut src = Source::new("plan_execution", 0.8);
        src.session = Some(session.to_string());
        let mut o = WriteOpts::default();
        o.structured = Some({
            let mut m = Map::new();
            m.insert("plan_goal".into(), json!(plan.get("goal").cloned().unwrap_or(Value::Null)));
            m.insert("step".into(), json!(i));
            m.insert("plan_index".into(), json!(idx));
            m.insert("goal".into(), json!(plan.get("goal").cloned().unwrap_or(Value::Null)));
            m
        });
        let _ = core.write("episodic", &text, &src, &o);
        // plan lineage parent (RECURSION parity): write already recorded audit; attach parent via refs marker row is handled by write provenance parents
        let _ = core.store.log(crate::now_seconds(), "plan_execute", None, &json!({
            "session": session, "step": i, "plan_index": idx}));
        taken += 1;
    }
    let _ = taken;
    let done = limit >= actions.len();
    if let Some(m) = plan.as_object_mut() {
        m.insert("actions".into(), json!(actions.clone()));
        m.insert("executed_steps".into(), json!(limit));
        m.insert("status".into(), json!(if done { "done" } else { "executing" }));
        if done { m.insert("finished_at".into(), json!(crate::now_seconds())); }
    }
    plans[idx as usize] = plan.clone();
    save(&plans, &state);
    json!({"status": plan.get("status").cloned().unwrap_or(Value::Null),
           "actions_taken": limit, "plan_goal": plan.get("goal").cloned().unwrap_or(Value::Null),
           "plan_index": idx, "actions": actions})
}

pub fn distill_trajectories(core: &MemoryCore, session: &str) -> Value {
    if !core.slot_bool_pub("trajectory_distill", false) {
        return json!({"status": "slot_off", "written": 0, "by_kind": {}});
    }
    let cap = core.slot_i64_pub("distill_daily_cap", 20).max(0) as usize;
    let rows: Vec<(String, String)> = core.store.with_conn(|c| {
        let mut stmt = match c.prepare(
            "SELECT id, content FROM items WHERE kind='episodic' AND json_extract(provenance,'$.session')=?1 ORDER BY created_at ASC") {
            Ok(s) => s, Err(_) => return Ok(Vec::new()),
        };
        let mut q = match stmt.query(rusqlite::params![session]) { Ok(r) => r, Err(_) => return Ok(Vec::new()) };
        let mut out = Vec::new();
        while let Ok(Some(r)) = q.next() {
            out.push((r.get::<_, String>(0).unwrap_or_default(), r.get::<_, String>(1).unwrap_or_default()));
        }
        Ok(out)
    }).unwrap_or_default();
    let grams_seq = |text: &str| -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            if ('\u{4e00}'..='\u{9fff}').contains(&chars[i]) {
                let mut j = i;
                while j < chars.len() && ('\u{4e00}'..='\u{9fff}').contains(&chars[j]) { j += 1; }
                for w in chars[i..j].windows(2) { out.push(w.iter().collect()); }
                i = j;
            } else { i += 1; }
        }
        out
    };
    let grams = |text: &str| -> HashSet<String> { grams_seq(text).into_iter().collect() };
    let mut segs: Vec<Vec<(String, String)>> = Vec::new();
    let mut cur: Vec<(String, String)> = Vec::new();
    let mut core_g: HashSet<String> = HashSet::new();
    for (id, content) in &rows {
        let g = grams(content);
        if !cur.is_empty() && g.intersection(&core_g).next().is_none() {
            segs.push(std::mem::take(&mut cur));
            core_g = HashSet::new();
        }
        if cur.is_empty() { core_g = grams_seq(content).into_iter().take(2).collect(); }
        cur.push((id.clone(), content.clone()));
    }
    if !cur.is_empty() { segs.push(cur); }
    let segs: Vec<Vec<(String, String)>> = segs.into_iter().filter(|s| s.len() >= 2).collect();
    let success_words = ["通过","完成","成功","正常","验证通过"];
    let failure_words = ["报错","失败","损坏","未启动","异常","错误","回滚失败"];
    let mut written = 0usize;
    let mut by_kind: BTreeMap<String, i64> = BTreeMap::new();
    let mut src = Source::new("distiller", 0.8);
    src.session = Some(session.to_string());
    for seg in &segs {
        if written >= cap { break; }
        let tail = seg.iter().rev().take(2).map(|(_, c)| c.clone()).collect::<Vec<_>>().join(" ");
        let kind = if failure_words.iter().any(|w| tail.contains(w)) { "failure" }
            else if success_words.iter().any(|w| tail.contains(w)) { "success" } else { "unresolved" };
        let ids: Vec<String> = seg.iter().map(|(i, _)| i.clone()).collect();
        let steps: Vec<String> = seg.iter().map(|(_, c)| c.clone()).collect();
        let name = format!("轨迹蒸馏-{}-{}", session, kind);
        let r = if kind == "success" || kind == "failure" {
            core.write_procedure(&name, &steps, &src, "default", "high", &[], &[], "",
                "provisional", kind, &ids, &json!({"round": 0, "source": "distill"}),
                &[], &[], &[], &[], Some(&format!("distill:{}", kind)), None, None, None, 0)
        } else {
            let mut o = WriteOpts::default();
            o.structured = Some({
                let mut m = Map::new();
                m.insert("distill_kind".into(), json!(kind));
                m.insert("evidence_ids".into(), json!(ids));
                m.insert("steps".into(), json!(steps));
                m
            });
            let text = format!("未决轨迹[{}]：{}", name, steps.join(" -> "));
            core.write("procedural", &text, &src, &o).map(|w| serde_json::to_value(&w).unwrap_or(json!({})))
        };
        if r.is_ok() {
            written += 1;
            *by_kind.entry(kind.to_string()).or_insert(0) += 1;
        }
    }
    json!({"status": "distilled", "written": written, "by_kind": by_kind})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn themes_and_contradictions() {
        let contents = vec!["部署窗口部署窗口".to_string(), "部署窗口是周五".to_string()];
        let t = extract_themes(&contents, 3);
        assert!(!t.is_empty());
        let items = vec![
            item("a", "这个端口开放了"), item("b", "这个端口没有开放"),
        ];
        assert!(!detect_contradictions(&items).is_empty());
    }
    fn item(id: &str, content: &str) -> crate::Item {
        crate::Item {
            id: id.into(), kind: "semantic".into(), content: content.into(),
            structured: None, source_type: "interaction".into(), source_ref: None,
            source_trust: 0.9, authority: "direct".into(), provenance: None, tainted: 0,
            tier: "long".into(), importance: 0.5, importance_llm: None, confidence: 0.9,
            created_at: 1.0, last_access: 1.0, access_count: 0, decay_rate: 0.001,
            negative: false, hash: id.into(), compiled_at: None, split: "dev".into(),
            valid_from: None, valid_to: None, depth: None, slot: None, polarity: 1,
            scope: "default".into(), support: 0, version: 0, node_type: "fact".into(),
            memory_type: "core".into(), network: "semantic".into(), memory_tier: "semantic".into(),
            skill_kind: None, content_bg: None, schema_unit: Some(0), protected: 0, archived_at: None, source_channel: None, gate_status: None, m_source: None,
        }
    }
}
