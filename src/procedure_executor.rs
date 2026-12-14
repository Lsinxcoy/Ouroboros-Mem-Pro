//! Procedure replay executor protocol + probe collection (Python procedure_executor.py).
//! Host implements ProcedureExecutor; core aggregates FGSE probes.

use serde_json::{json, Value};
use std::collections::BTreeMap;

pub trait ProcedureExecutor {
    fn snapshot(&self) -> String;
    fn restore(&self, token: &str);
    fn run(&self, procedure: &Value, case: &Value, apply: bool) -> Value;
}

fn succ(rec: &Value) -> bool {
    rec.get("success").and_then(|v| v.as_bool()).unwrap_or(false)
}

fn mean(vals: &[f64]) -> f64 {
    if vals.is_empty() { 0.0 } else { vals.iter().sum::<f64>() / vals.len() as f64 }
}

pub fn collect_procedure_probes(
    executor: &dyn ProcedureExecutor,
    procedure: &Value,
    cases: &[Value],
    parent: Option<&Value>,
    repeat: i64,
    sealed: bool,
) -> Value {
    let reps = repeat.max(1);
    let valid: Vec<&Value> = cases.iter().filter(|c| c.is_object()).collect();
    if valid.is_empty() {
        return json!({
            "probes": {"repeat": reps, "sealed": false, "matched_control": false},
            "records": [],
            "environment": {"ok": false, "reasons": ["no-cases"]},
        });
    }
    #[derive(Clone)]
    struct Rec {
        rep: i64, case_id: String, kind: String,
        case: Value, candidate: Value, parent: Value,
    }
    let mut records: Vec<Rec> = Vec::new();
    for rep in 0..reps {
        for case in valid.iter() {
            let cid = case.get("case_id").and_then(|v| v.as_str())
                .or_else(|| case.get("id").and_then(|v| v.as_str()))
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("{}-{}",
                    case.get("kind").and_then(|v| v.as_str()).unwrap_or("source_replay"),
                    records.len()));
            let token = executor.snapshot();
            let cand = executor.run(procedure, case, true);
            executor.restore(&token);
            let pres = if let Some(p) = parent {
                let token2 = executor.snapshot();
                let pr = executor.run(p, case, true);
                executor.restore(&token2);
                pr
            } else { json!({}) };
            records.push(Rec {
                rep, case_id: cid,
                kind: case.get("kind").and_then(|v| v.as_str()).unwrap_or("source_replay").to_string(),
                case: (*case).clone(), candidate: cand, parent: pres,
            });
        }
    }
    let mut env_reasons: Vec<String> = Vec::new();
    let source: Vec<&Rec> = records.iter().filter(|r| r.kind == "source_replay").collect();
    for r in &source {
        let require_oracle = r.case.get("require_oracle").and_then(|v| v.as_bool()).unwrap_or(true);
        if require_oracle && r.candidate.get("oracle_success").and_then(|v| v.as_bool()) != Some(true) {
            env_reasons.push(format!("source-oracle-missing:{}", r.case_id));
        }
        let require_noop = r.case.get("require_noop").and_then(|v| v.as_bool()).unwrap_or(true);
        if require_noop && r.candidate.get("noop_success").and_then(|v| v.as_bool()) != Some(false) {
            env_reasons.push(format!("source-noop-not-failing:{}", r.case_id));
        }
    }
    for r in &records {
        if r.candidate.get("noop_success").and_then(|v| v.as_bool()) == Some(true) {
            env_reasons.push(format!("noop-succeeded:{}", r.case_id));
        }
    }
    let by_kind = |k: &str| -> Vec<&Rec> { records.iter().filter(|r| r.kind == k).collect() };
    let source_ok = !source.is_empty() && source.iter().all(|r| succ(&r.candidate));
    let near = by_kind("near_transfer");
    let near_gain = if !near.is_empty() {
        let cand_rate = mean(&near.iter().map(|r| if succ(&r.candidate) { 1.0 } else { 0.0 }).collect::<Vec<_>>());
        let base_rate = if parent.is_some() {
            mean(&near.iter().map(|r| if succ(&r.parent) { 1.0 } else { 0.0 }).collect::<Vec<_>>())
        } else {
            mean(&near.iter().map(|r| r.case.get("baseline_success").and_then(|v| v.as_f64()).unwrap_or(0.0)).collect::<Vec<_>>())
        };
        cand_rate - base_rate
    } else { 0.0 };
    let fals = by_kind("falsification");
    let failure_rate: Option<f64> = if fals.is_empty() { None } else {
        Some(mean(&fals.iter().map(|r| if succ(&r.candidate) { 1.0 } else { 0.0 }).collect::<Vec<_>>()))
    };
    let archived = by_kind("archived_regression");
    let regression_damage: Option<f64> = if archived.is_empty() { None } else {
        Some(1.0 - mean(&archived.iter().map(|r| if succ(&r.candidate) { 1.0 } else { 0.0 }).collect::<Vec<_>>()))
    };
    let boundary = by_kind("boundary_contrast");
    let boundary_ok = !boundary.is_empty() && boundary.iter().all(|r| {
        succ(&r.candidate) == r.case.get("expected_success").and_then(|v| v.as_bool()).unwrap_or(false)
    });
    let mut grouped: BTreeMap<String, Vec<&Rec>> = BTreeMap::new();
    for r in &records { grouped.entry(r.case_id.clone()).or_default().push(r); }
    let (mut repairs, mut regressions, mut no_edit_flips) = (0i64, 0i64, 0i64);
    for rows in grouped.values_mut() {
        rows.sort_by_key(|r| r.rep);
        if rows.len() < 2 { continue; }
        let first = rows[0]; let last = rows[rows.len() - 1];
        let (cf, cl) = (succ(&first.candidate), succ(&last.candidate));
        if !cf && cl { repairs += 1; } else if cf && !cl { regressions += 1; }
        if parent.is_some() {
            let (pf, pl) = (succ(&first.parent), succ(&last.parent));
            if pf != pl { no_edit_flips += 1; }
        }
    }
    let r6 = |x: f64| (x * 1000000.0).round() / 1000000.0;
    let probes = json!({
        "source_replay": {"passed": source_ok},
        "near_transfer": {"gain": r6(near_gain), "n": near.len()},
        "falsification": failure_rate.map(|v| json!({"failure_rate": r6(v)})).unwrap_or(json!({})),
        "regression": regression_damage.map(|v| json!({"damage": r6(v)})).unwrap_or(json!({})),
        "boundary_contrast": {"passed": boundary_ok},
        "paired": {"repairs": repairs, "regressions": regressions, "no_edit_flips": no_edit_flips},
        "repeat": reps, "sealed": sealed, "matched_control": parent.is_some(),
    });
    let records_json: Vec<Value> = records.iter().map(|r| json!({
        "rep": r.rep, "case_id": r.case_id, "kind": r.kind,
        "case": r.case, "candidate": r.candidate, "parent": r.parent,
    })).collect();
    json!({
        "probes": probes, "records": records_json,
        "environment": {"ok": env_reasons.is_empty(), "reasons": env_reasons},
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    struct FakeExec;
    impl ProcedureExecutor for FakeExec {
        fn snapshot(&self) -> String { "tok".into() }
        fn restore(&self, _t: &str) {}
        fn run(&self, p: &Value, _c: &Value, _a: bool) -> Value {
            let good = p.get("steps").and_then(|v| v.as_array()).map(|a| !a.is_empty()).unwrap_or(false);
            json!({"success": good, "oracle_success": true, "noop_success": false})
        }
    }
    #[test]
    fn probes_collect() {
        let cases = vec![json!({"case_id": "c1", "kind": "source_replay"})];
        let proc = json!({"steps": ["a"]});
        let out = collect_procedure_probes(&FakeExec, &proc, &cases, None, 2, true);
        assert_eq!(out["environment"]["ok"], json!(true));
        assert_eq!(out["probes"]["source_replay"]["passed"], json!(true));
        assert_eq!(out["records"].as_array().unwrap().len(), 2);
    }
}
