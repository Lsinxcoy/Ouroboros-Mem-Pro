//! MemoryCore full public surface (Python api.py parity, excluding query brain
//! in query_api.rs and utility in utility_api.rs): procedures, maintenance,
//! belief/identity, fuse/ops, forget/consolidate/reflect, jobs, introspection.

use crate::consolidate::{is_key, summarize, window_chunks};
use crate::retrieval::relevance_of;
use crate::{MemoryCore, QueryOpts, Source, WriteOpts};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashSet};

pub const PROCEDURE_FALSIFICATION_MAX: f64 = 0.05;
pub const PROCEDURE_REGRESSION_MAX: f64 = 0.02;
pub const PROCEDURE_REPEAT_MIN: i64 = 2;
pub const PROCEDURE_VIOLATION_MAX: i64 = 3;
pub const PURGE_AFTER_DAYS: f64 = 90.0;
pub const ARCHIVE_RETENTION: f64 = 0.10;
pub const LONG_TIER_RETENTION: f64 = 0.02;

fn r2(v: f64) -> f64 { (v * 100.0).round() / 100.0 }
fn r4(v: f64) -> f64 { (v * 10000.0).round() / 10000.0 }
fn r5(v: f64) -> f64 { (v * 100000.0).round() / 100000.0 }
fn r6(v: f64) -> f64 { (v * 1000000.0).round() / 1000000.0 }

fn err<T>(m: impl Into<String>) -> crate::Result<T> {
    Err(crate::OuroError::InvalidPayload(m.into()))
}

fn bail(m: impl Into<String>) -> crate::OuroError {
    crate::OuroError::InvalidPayload(m.into())
}

pub fn retention_exp(importance: f64, decay_rate: f64, age_seconds: f64) -> f64 {
    let hours = (age_seconds.max(0.0)) / 3600.0;
    importance * (-decay_rate * hours).exp()
}

pub fn half_life_hours(decay_rate: f64) -> f64 {
    if decay_rate > 0.0 { (2.0f64).ln() / decay_rate } else { f64::INFINITY }
}

pub fn retention_weibull_pub(importance: f64, decay_rate: f64, age_seconds: f64, kind: &str, access_count: i64) -> f64 {
    let beta = match kind {
        "episodic" => 1.2,
        "semantic" => 0.8,
        "procedural" => 0.8,
        "reflective" => 0.9,
        "metric" => 0.8,
        _ => 0.9,
    };
    let hours = age_seconds.max(0.0) / 3600.0;
    let hl = half_life_hours(decay_rate);
    if hours <= 0.0 || !hl.is_finite() { return importance; }
    let eta = hl / ((2.0f64).ln().powf(1.0 / beta));
    let s = (-((hours / eta).powf(beta))).exp();
    let freq = if access_count > 0 { access_count as f64 / (1.0 + access_count as f64) } else { 0.0 };
    importance * s * (1.0 + 0.15 * freq)
}

pub fn retention_for_pub(kind: &str, importance: f64, decay_rate: f64, age_seconds: f64, profile: &str, access_count: i64) -> f64 {
    if profile == "weibull" {
        retention_weibull_pub(importance, decay_rate, age_seconds, kind, access_count)
    } else {
        retention_exp(importance, decay_rate, age_seconds)
    }
}

pub fn should_archive_pub(tier: &str, kind: &str, ret: f64, age_days: Option<f64>, purge_after_days: f64) -> bool {
    if kind == "metric" { return false; }
    if let Some(a) = age_days { if a < purge_after_days { return false; } }
    if kind == "episodic" { return ret < ARCHIVE_RETENTION; }
    if tier == "long" { return ret < LONG_TIER_RETENTION; }
    ret < ARCHIVE_RETENTION
}

pub fn forgetting_score_pub(item: &crate::Item, now: f64) -> Value {
    let content = &item.content;
    let mut cqa = 0;
    if content.chars().count() >= 20 { cqa += 1; }
    if content.chars().any(|c| c.is_ascii_digit()) { cqa += 1; }
    if ["因为", "所以", "决定", "结论", "必须", "因此"].iter().any(|k| content.contains(k)) { cqa += 1; }
    let imp = item.importance;
    let bve = if imp >= 0.7 { 3 } else if imp >= 0.4 { 2 } else { 1 };
    let age = (now - item.created_at).max(0.0);
    let ret = (-0.01 * (age / 3600.0)).exp();
    let usage = 1.0 + ((item.access_count.max(0)) as f64 + 1.0).ln();
    let trs = (ret * usage).min(2.0);
    let src = if item.tainted != 0 { -10.0 } else if item.source_trust < 0.5 { -2.0 } else { 0.0 };
    let total = 0.4 * cqa as f64 + 0.3 * bve as f64 + 0.2 * trs + 0.1 * src;
    let hard = item.tainted != 0 || (cqa == 0 && bve == 1);
    json!({"cqa": cqa, "bve": bve, "trs": r4(trs), "src": src, "total": r4(total), "hard_delete": hard})
}

impl MemoryCore {
    // ------------------------------------------------------------- helpers

    fn chain_append(&self, memory_id: &str, op: &str, content_hash: Option<&str>, actor: Option<&str>, detail: Option<&Value>) {
        if !self.slot_bool("provenance_chain", false) { return; }
        let now = crate::now_seconds();
        let _ = self.store.with_conn(|c| {
            crate::provenance::ProvenanceLedger::new(c).append(memory_id, op, now, content_hash, actor, detail).map_err(|e| bail(e))?;
            Ok::<(), crate::OuroError>(())
        });
    }

    fn set_valid_to(&self, id: &str, at: f64) -> bool {
        self.store.with_conn(|c| {
            Ok(c.execute("UPDATE items SET valid_to=?1 WHERE id=?2", params![at, id]).unwrap_or(0) > 0)
        }).unwrap_or(false)
    }

    fn archive_item(&self, id: &str, now: f64) -> bool {
        self.store.with_conn(|c| {
            Ok(c.execute("UPDATE items SET tier='archived', archived_at=?1 WHERE id=?2", params![now, id]).unwrap_or(0) > 0)
        }).unwrap_or(false)
    }

    fn purge_item(&self, id: &str) -> bool {
        self.store.with_conn(|c| {
            Ok(c.execute("DELETE FROM items WHERE id=?1", params![id]).unwrap_or(0) > 0)
        }).unwrap_or(false)
    }

    fn all_items_full(&self, include_metric: bool) -> Vec<crate::Item> {
        self.store.with_conn(|c| {
            crate::store::all_items_filtered(c, include_metric, false, None, true, None)
                .map_err(|e| bail(e))
        }).unwrap_or_default()
    }

    // ------------------------------------------------------------- procedures
    #[allow(clippy::too_many_arguments)]
    pub fn write_procedure(
        &self, name: &str, steps: &[String], source: &Source,
        scope: &str, risk: &str, pitfalls: &[String], checks: &[String],
        conditions: &str, status: &str, outcome: &str,
        evidence_ids: &[String], verification: &Value,
        preconditions: &[String], tools: &[String],
        failure_modes: &[String], recovery_strategies: &[String],
        m_source: Option<&str>, source_channel: Option<&str>,
        gate_utility: Option<f64>, gate_surprise: Option<f64>,
        violation_count: i64,
    ) -> crate::Result<Value> {
        let steps: Vec<String> = steps.iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        if steps.is_empty() { return err("procedure requires steps"); }
        if !matches!(status, "draft" | "provisional" | "confirmed" | "contradicted" | "rejected") {
            return err(format!("unknown procedure status: {status}"));
        }
        if !matches!(outcome, "success" | "failure") {
            return err(format!("unknown procedure outcome: {outcome}"));
        }
        let verification = verification.clone();
        let round_no = verification.as_object().and_then(|o| o.get("round")).and_then(|v| v.as_i64()).unwrap_or(0);
        let text = format!("流程 {}({}/{}·r{})：{}", name, status, outcome, round_no, steps.join(" -> "));
        let mut st = Map::new();
        st.insert("procedure".into(), json!(name));
        st.insert("steps".into(), json!(steps));
        st.insert("pitfalls".into(), json!(pitfalls));
        st.insert("checks".into(), json!(checks));
        st.insert("conditions".into(), json!(conditions));
        st.insert("status".into(), json!(status));
        st.insert("outcome".into(), json!(outcome));
        st.insert("evidence_ids".into(), json!(evidence_ids));
        st.insert("risk".into(), json!(risk));
        st.insert("requires_approval".into(), json!(true));
        st.insert("verification".into(), verification.clone());
        st.insert("preconditions".into(), json!(preconditions));
        st.insert("tools".into(), json!(tools));
        st.insert("failure_modes".into(), json!(failure_modes));
        st.insert("recovery_strategies".into(), json!(recovery_strategies));
        st.insert("m_source".into(), json!(m_source));
        st.insert("violation_count".into(), json!(violation_count.max(0)));
        let mut o = WriteOpts::default();
        o.structured = Some(st);
        o.scope = Some(scope.to_string());
        o.source_channel = source_channel.map(|s| s.to_string());
        o.gate_utility = gate_utility;
        o.gate_surprise = gate_surprise;
        let r = self.write("procedural", &text, source, &o)?;
        let mut out = serde_json::to_value(&r).unwrap_or(json!({}));
        if let Some(m) = out.as_object_mut() {
            m.insert("procedure".into(), json!(name));
            m.insert("steps".into(), json!(steps));
            m.insert("status".into(), json!(status));
            m.insert("outcome".into(), json!(outcome));
            m.insert("requires_approval".into(), json!(true));
            m.insert("risk".into(), json!(risk));
            m.insert("verification".into(), verification);
            m.insert("violation_count".into(), json!(violation_count.max(0)));
        }
        Ok(out)
    }

    pub fn procedure_verdict(
        &self, probes: &Value,
        repeat: Option<i64>, sealed: Option<bool>, matched_control: Option<bool>,
    ) -> Value {
        let get = |k: &str| probes.get(k).cloned().unwrap_or(Value::Null);
        let val = |key: &str, field: &str| -> (f64, bool) {
            let raw = probes.get(key).and_then(|v| v.get(field)).cloned();
            match raw {
                None | Some(Value::Null) => (1.0, false),
                Some(v) => v.as_f64().map(|f| (f, true)).unwrap_or((1.0, false)),
            }
        };
        let source_ok = get("source_replay").get("passed").and_then(|v| v.as_bool()).unwrap_or(false);
        let gain = get("near_transfer").get("gain").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let (fals, fals_present) = val("falsification", "failure_rate");
        let (reg, reg_present) = val("regression", "damage");
        let boundary_ok = get("boundary_contrast").get("passed").and_then(|v| v.as_bool()).unwrap_or(false);
        let paired = get("paired");
        let repairs = paired.get("repairs").and_then(|v| v.as_i64()).unwrap_or(0);
        let regressions = paired.get("regressions").and_then(|v| v.as_i64()).unwrap_or(0);
        let flips = paired.get("no_edit_flips").and_then(|v| v.as_i64()).unwrap_or(0);
        let reps = repeat.unwrap_or_else(|| probes.get("repeat").and_then(|v| v.as_i64()).unwrap_or(PROCEDURE_REPEAT_MIN));
        let sealed_ok = sealed.unwrap_or_else(|| probes.get("sealed").and_then(|v| v.as_bool()).unwrap_or(false));
        let matched_ok = matched_control.unwrap_or_else(|| probes.get("matched_control").and_then(|v| v.as_bool()).unwrap_or(false));
        let paired_ok = (repairs - flips) > regressions;
        let hard_fail = (fals_present && fals > PROCEDURE_FALSIFICATION_MAX)
            || (reg_present && reg > PROCEDURE_REGRESSION_MAX);
        let mut reasons: Vec<Value> = Vec::new();
        if !source_ok { reasons.push(json!("source-replay-failed")); }
        if !fals_present { reasons.push(json!("missing-falsification-probe")); }
        if !reg_present { reasons.push(json!("missing-regression-probe")); }
        if hard_fail { reasons.push(json!("falsification-or-regression")); }
        if gain <= 0.0 { reasons.push(json!("no-near-transfer-gain")); }
        if !boundary_ok { reasons.push(json!("boundary-contrast-failed")); }
        if !paired_ok { reasons.push(json!("paired-repairs-not-greater")); }
        if reps < PROCEDURE_REPEAT_MIN { reasons.push(json!("repeat-too-few")); }
        if !sealed_ok { reasons.push(json!("not-sealed")); }
        if !matched_ok { reasons.push(json!("no-matched-control")); }
        let gates = json!({
            "source_replay": source_ok,
            "near_transfer_gain": gain,
            "falsification_failure_rate": fals,
            "regression_damage": reg,
            "boundary_contrast": boundary_ok,
            "paired_ok": paired_ok,
            "repeat": reps,
            "sealed": sealed_ok,
            "matched_control": matched_ok,
            "falsification_ok": fals_present && fals <= PROCEDURE_FALSIFICATION_MAX,
            "regression_ok": reg_present && reg <= PROCEDURE_REGRESSION_MAX,
        });
        let (status, verified) = if !source_ok || hard_fail {
            ("contradicted", false)
        } else if gates.get("near_transfer_gain").and_then(|v| v.as_f64()).unwrap_or(0.0) > 0.0
            && boundary_ok && paired_ok
            && gates.get("falsification_ok").and_then(|v| v.as_bool()).unwrap_or(false)
            && gates.get("regression_ok").and_then(|v| v.as_bool()).unwrap_or(false)
            && sealed_ok && matched_ok && reps >= PROCEDURE_REPEAT_MIN {
            ("confirmed", true)
        } else {
            ("provisional", true)
        };
        json!({"status": status, "verified": verified, "reasons": reasons, "gates": gates})
    }

    pub fn get_procedure(&self, name: &str, scope: Option<&str>) -> Option<Value> {
        let mut items = self.all_items_full(true);
        items.reverse();
        for it in items {
            if it.kind != "procedural" { continue; }
            let st = it.structured.clone().unwrap_or(Value::Null);
            if st.get("procedure").and_then(|v| v.as_str()) != Some(name) { continue; }
            if let Some(sc) = scope { if it.scope != sc { continue; } }
            let s = |k: &str| st.get(k).cloned().unwrap_or(Value::Null);
            let si = |k: &str| st.get(k).and_then(|v| v.as_i64()).unwrap_or(0);
            return Some(json!({
                "id": it.id, "procedure": s("procedure"),
                "steps": s("steps"), "pitfalls": s("pitfalls"), "checks": s("checks"),
                "conditions": s("conditions"),
                "status": if st.get("status").and_then(|v| v.as_str()).is_some() { s("status") } else { json!("draft") },
                "outcome": if st.get("outcome").and_then(|v| v.as_str()).is_some() { s("outcome") } else { json!("success") },
                "evidence_ids": s("evidence_ids"),
                "risk": if st.get("risk").and_then(|v| v.as_str()).is_some() { s("risk") } else { json!("high") },
                "requires_approval": st.get("requires_approval").and_then(|v| v.as_bool()).unwrap_or(true),
                "verification": s("verification"),
                "violation_count": si("violation_count"),
                "scope": it.scope, "valid_to": it.valid_to,
            }));
        }
        None
    }

    pub fn list_procedures(&self, scope: Option<&str>) -> Vec<Value> {
        let mut out = Vec::new();
        for it in self.all_items_full(true) {
            if it.kind != "procedural" || it.valid_to.is_some() { continue; }
            let st = it.structured.clone().unwrap_or(Value::Null);
            if let Some(sc) = scope { if it.scope != sc { continue; } }
            out.push(json!({
                "id": it.id, "procedure": st.get("procedure"), "steps": st.get("steps"),
                "risk": st.get("risk").and_then(|v| v.as_str()).unwrap_or("high"),
                "status": st.get("status").and_then(|v| v.as_str()).unwrap_or("draft"),
                "outcome": st.get("outcome").and_then(|v| v.as_str()).unwrap_or("success"),
                "verification": st.get("verification").cloned().unwrap_or(json!({})),
                "violation_count": st.get("violation_count").and_then(|v| v.as_i64()).unwrap_or(0),
                "requires_approval": st.get("requires_approval").and_then(|v| v.as_bool()).unwrap_or(true),
                "scope": it.scope,
            }));
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_procedure(
        &self, name: &str,
        passed: Option<bool>, heldout: bool, scope: Option<&str>,
        probes: Option<&Value>, repeat: Option<i64>,
        sealed: Option<bool>, matched_control: Option<bool>,
    ) -> crate::Result<Value> {
        let Some(proc) = self.get_procedure(name, scope) else {
            return Ok(json!({"verified": false, "reason": "not-found"}));
        };
        let status = proc.get("status").and_then(|v| v.as_str()).unwrap_or("draft").to_string();
        let mut verification = proc.get("verification").cloned().unwrap_or(json!({}));
        let verdict;
        let new_status: String;
        if probes.is_none() {
            let Some(passed) = passed else { return err("verify_procedure requires passed or probes"); };
            if !passed {
                let _ = self.store.log(crate::now_seconds(), "procedure_verify",
                    proc.get("id").and_then(|v| v.as_str()),
                    &json!({"procedure": name, "passed": false}));
                return Ok(json!({"verified": false, "status": status, "reason": "failed"}));
            }
            new_status = if heldout && (status == "provisional" || status == "confirmed") {
                "confirmed".into()
            } else { "provisional".into() };
            verdict = json!({"verified": true, "status": new_status, "reasons": [], "gates": {"heldout": heldout}});
        } else {
            let p = probes.unwrap();
            verdict = self.procedure_verdict(p, repeat, sealed, matched_control);
            new_status = verdict.get("status").and_then(|v| v.as_str()).unwrap_or("provisional").to_string();
        }
        let probes_j = probes.cloned().unwrap_or(Value::Null);
        let round = verification.as_object().and_then(|o| o.get("round")).and_then(|v| v.as_i64()).unwrap_or(0) + 1;
        if let Some(m) = verification.as_object_mut() {
            m.insert("round".into(), json!(round));
            m.insert("probes".into(), probes_j.clone());
            m.insert("verdict".into(), json!(new_status));
            m.insert("reasons".into(), verdict.get("reasons").cloned().unwrap_or(json!([])));
            m.insert("gates".into(), verdict.get("gates").cloned().unwrap_or(json!({})));
            m.insert("repeat".into(), json!(repeat.unwrap_or_else(|| probes_j.get("repeat").and_then(|v| v.as_i64()).unwrap_or(1))));
            m.insert("sealed".into(), json!(sealed.unwrap_or_else(|| probes_j.get("sealed").and_then(|v| v.as_bool()).unwrap_or(false))));
            m.insert("matched_control".into(), json!(matched_control.unwrap_or_else(|| probes_j.get("matched_control").and_then(|v| v.as_bool()).unwrap_or(false))));
        }
        let steps: Vec<String> = proc.get("steps").and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
        let arr = |k: &str| -> Vec<String> {
            proc.get(k).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default()
        };
        let src = { let mut src = Source::new("operator", 0.9); src.ref_ = Some("procedure_verify".into()); src };
        let r = self.write_procedure(
            name, &steps, &src,
            proc.get("scope").and_then(|v| v.as_str()).unwrap_or("default"),
            proc.get("risk").and_then(|v| v.as_str()).unwrap_or("high"),
            &arr("pitfalls"), &arr("checks"),
            proc.get("conditions").and_then(|v| v.as_str()).unwrap_or(""),
            &new_status,
            proc.get("outcome").and_then(|v| v.as_str()).unwrap_or("success"),
            &arr("evidence_ids"), &verification,
            &[], &[], &[], &[],
            None, None, None, None,
            proc.get("violation_count").and_then(|v| v.as_i64()).unwrap_or(0),
        )?;
        let prev_id = proc.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
        self.set_valid_to(&prev_id, crate::now_seconds());
        if let Some(rid) = r.get("id").and_then(|v| v.as_str()) {
            let rid = rid.to_string();
            let content = r.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let _ = self.store.with_conn(|c| {
                crate::store::add_version(c, &rid, 0, Some(&content), crate::now_seconds(), "verify", &[prev_id.clone()]);
                Ok::<(), crate::OuroError>(())
            });
        }
        let _ = self.store.log(crate::now_seconds(), "procedure_verify",
            proc.get("id").and_then(|v| v.as_str()),
            &json!({"procedure": name, "status": new_status,
                    "verified": verdict.get("verified").and_then(|v| v.as_bool()).unwrap_or(false),
                    "reasons": verdict.get("reasons").cloned().unwrap_or(json!([]))}));
        Ok(json!({
            "verified": verdict.get("verified").cloned().unwrap_or(json!(false)),
            "status": new_status,
            "reasons": verdict.get("reasons").cloned().unwrap_or(json!([])),
            "gates": verdict.get("gates").cloned().unwrap_or(json!({})),
            "id": r.get("id").cloned().unwrap_or(Value::Null),
            "previous": proc.get("id").cloned().unwrap_or(Value::Null),
            "verification": verification,
        }))
    }

    /// Executor replay collection (Python procedure_executor.collect_procedure_probes).
    pub fn collect_probes_for(
        executor: &dyn crate::procedure_executor::ProcedureExecutor,
        procedure: &Value, cases: &[Value],
        parent: Option<&Value>, repeat: i64, sealed: bool,
    ) -> Value {
        crate::procedure_executor::collect_procedure_probes(executor, procedure, cases, parent, repeat, sealed)
    }

    pub fn verify_procedure_with_executor(
        &self, name: &str,
        executor: &dyn crate::procedure_executor::ProcedureExecutor,
        cases: &[Value], parent: Option<&Value>,
        repeat: i64, sealed: bool, scope: Option<&str>,
    ) -> crate::Result<Value> {
        let Some(proc) = self.get_procedure(name, scope) else {
            return Ok(json!({"verified": false, "reason": "not-found"}));
        };
        let collected = Self::collect_probes_for(executor, &proc, cases, parent, repeat, sealed);
        let env = collected.get("environment").cloned().unwrap_or(json!({"ok": false, "reasons": []}));
        let env_ok = env.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        let _ = self.store.log(crate::now_seconds(), "procedure_executor",
            proc.get("id").and_then(|v| v.as_str()),
            &json!({"procedure": name, "environment_ok": env_ok,
                    "reasons": env.get("reasons").cloned().unwrap_or(json!([]))}));
        if !env_ok {
            return Ok(json!({
                "verified": false,
                "status": proc.get("status").cloned().unwrap_or(json!("draft")),
                "reason": "environment_insufficient",
                "reasons": env.get("reasons").cloned().unwrap_or(json!([])),
                "probes": collected.get("probes").cloned().unwrap_or(json!({})),
                "records": collected.get("records").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0),
            }));
        }
        let probes = collected.get("probes").cloned().unwrap_or(json!({}));
        let mut out = self.verify_procedure(
            name, None, false, scope, Some(&probes), Some(repeat), Some(sealed),
            Some(parent.is_some()),
        )?;
        if let Some(m) = out.as_object_mut() {
            m.insert("environment".into(), env.clone());
            m.insert("records".into(), json!(collected.get("records").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0)));
            m.insert("probes".into(), probes);
        }
        let verified = out.get("verified").and_then(|v| v.as_bool()).unwrap_or(false);
        let pid = proc.get("id").and_then(|v| v.as_str()).map(|s| s.to_string());
        let _ = self.record_effect("procedure.verify",
            if out.get("reason").and_then(|v| v.as_str()) == Some("environment_insufficient") { None }
            else { Some(if verified { 1.0 } else { 0.0 }) },
            pid.as_deref(), "executor",
            if out.get("reason").and_then(|v| v.as_str()) == Some("environment_insufficient") { Some("exception") } else { None },
            Some(if verified { 1.0 } else { 0.0 }),
            Some(&json!({"procedure": name, "status": out.get("status").cloned().unwrap_or(Value::Null), "reason": out.get("reason").cloned().unwrap_or(Value::Null)})));
        Ok(out)
    }

    pub fn apply_procedure(&self, name: &str, approved: bool, scope: Option<&str>) -> Value {
        let Some(proc) = self.get_procedure(name, scope) else {
            return json!({"applied": false, "reason": "not-found", "procedure": name});
        };
        let status = proc.get("status").and_then(|v| v.as_str()).unwrap_or("draft");
        if status == "contradicted" || status == "rejected" {
            return json!({"applied": false, "reason": "contradicted", "procedure": name, "status": status});
        }
        let vc = proc.get("violation_count").and_then(|v| v.as_i64()).unwrap_or(0);
        if vc >= PROCEDURE_VIOLATION_MAX {
            return json!({"applied": false, "reason": "violation_limit", "procedure": name, "violation_count": vc});
        }
        let req = proc.get("requires_approval").and_then(|v| v.as_bool()).unwrap_or(true);
        if req && !approved {
            return json!({"applied": false, "reason": "needs_approval", "procedure": name,
                          "steps": proc.get("steps").cloned().unwrap_or(json!([])),
                          "risk": proc.get("risk").cloned().unwrap_or(json!("high"))});
        }
        let _ = self.store.log(crate::now_seconds(), "procedure_apply",
            proc.get("id").and_then(|v| v.as_str()),
            &json!({"procedure": name, "approved": approved, "violation_count": vc}));
        json!({"applied": true, "procedure": name, "steps": proc.get("steps").cloned().unwrap_or(json!([]))})
    }

    pub fn record_procedure_violation(&self, name: &str, delta: i64, scope: Option<&str>) -> crate::Result<Value> {
        let Some(proc) = self.get_procedure(name, scope) else {
            return Ok(json!({"recorded": false, "reason": "not-found", "procedure": name}));
        };
        let delta = delta.max(1);
        let new_count = proc.get("violation_count").and_then(|v| v.as_i64()).unwrap_or(0) + delta;
        let mut verification = proc.get("verification").cloned().unwrap_or(json!({}));
        let round = verification.as_object().and_then(|o| o.get("round")).and_then(|v| v.as_i64()).unwrap_or(0) + 1;
        if let Some(m) = verification.as_object_mut() {
            m.insert("round".into(), json!(round));
            m.insert("violations".into(), json!(new_count));
        }
        let steps: Vec<String> = proc.get("steps").and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
        let arr = |k: &str| -> Vec<String> {
            proc.get(k).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default()
        };
        let src = { let mut src = Source::new("operator", 0.9); src.ref_ = Some("procedure_violation".into()); src };
        let r = self.write_procedure(
            name, &steps, &src,
            proc.get("scope").and_then(|v| v.as_str()).unwrap_or("default"),
            proc.get("risk").and_then(|v| v.as_str()).unwrap_or("high"),
            &arr("pitfalls"), &arr("checks"),
            proc.get("conditions").and_then(|v| v.as_str()).unwrap_or(""),
            proc.get("status").and_then(|v| v.as_str()).unwrap_or("draft"),
            proc.get("outcome").and_then(|v| v.as_str()).unwrap_or("success"),
            &arr("evidence_ids"), &verification,
            &[], &[], &[], &[],
            None, None, None, None, new_count,
        )?;
        let prev_id = proc.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
        self.set_valid_to(&prev_id, crate::now_seconds());
        if let Some(rid) = r.get("id").and_then(|v| v.as_str()) {
            let rid_s = rid.to_string();
            let content = r.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let _ = self.store.with_conn(|c| {
                crate::store::add_version(c, &rid_s, 0, Some(&content), crate::now_seconds(), "violation", &[prev_id.clone()]);
                Ok::<(), crate::OuroError>(())
            });
        }
        Ok(json!({"recorded": true, "procedure": name, "violation_count": new_count,
                  "threshold": PROCEDURE_VIOLATION_MAX,
                  "id": r.get("id").cloned().unwrap_or(Value::Null),
                  "previous": proc.get("id").cloned().unwrap_or(Value::Null)}))
    }

    pub fn record_task_result(
        &self, task: &str, method: &str, passed: bool,
        evidence_ids: &[String], source: Option<&Source>,
        scope: &str, gate_utility: Option<f64>, gate_surprise: Option<f64>,
    ) -> crate::Result<Value> {
        if !passed { return Ok(json!({"written": false, "reason": "not-verified"})); }
        let method = method.trim();
        if method.is_empty() || method.chars().count() > 2000 {
            return Ok(json!({"written": false, "reason": "invalid-method"}));
        }
        if evidence_ids.is_empty() {
            return Ok(json!({"written": false, "reason": "evidence-required"}));
        }
        let src = source.cloned().unwrap_or_else(|| Source::new("task_trajectory", 0.6));
        let mut r = self.write_procedure(
            &task.chars().take(120).collect::<String>(), &[method.to_string()], &src,
            scope, "high", &[], &[], "", "provisional", "success",
            evidence_ids, &json!({"round": 0, "source": "task_result"}),
            &[], &[], &[], &[],
            Some("llm_self_report"), Some("task_trajectory"), gate_utility, gate_surprise, 0,
        )?;
        if let Some(m) = r.as_object_mut() {
            m.insert("written".into(), json!(true));
            m.insert("method".into(), json!(method));
            m.insert("m_source".into(), json!("llm_self_report"));
        }
        Ok(r)
    }

    // ------------------------------------------------------------- ops / fuse
    pub fn apply_operations(&self, ops: &[Value], source: Option<&Source>) -> crate::Result<Value> {
        if ops.is_empty() { return err("ops must be a non-empty list"); }
        let default_src = source.cloned().unwrap_or_else(|| { let mut src = Source::new("operator", 0.9); src.ref_ = Some("apply_operations".into()); src });
        let mut results: Vec<Value> = Vec::new();
        for (idx, op) in ops.iter().enumerate() {
            if !op.is_object() { return err(format!("op#{idx} is not an object")); }
            let name = op.get("op").and_then(|v| v.as_str()).unwrap_or("").to_uppercase();
            if name == "NOOP" {
                results.push(json!({"index": idx, "op": name, "status": "noop"}));
                continue;
            }
            let src_of = |default: &Source| -> Source {
                op.get("source").and_then(|v| serde_json::from_value::<Source>(v.clone()).ok()).unwrap_or_else(|| default.clone())
            };
            let mut o = WriteOpts::default();
            o.importance = op.get("importance").and_then(|v| v.as_f64());
            o.structured = op.get("structured").and_then(|v| v.as_object()).cloned();
            o.slot = op.get("slot").and_then(|v| v.as_str()).map(|s| s.to_string());
            o.scope = op.get("scope").and_then(|v| v.as_str()).map(|s| s.to_string());
            o.support = op.get("support").and_then(|v| v.as_i64());
            o.polarity = op.get("polarity").and_then(|v| v.as_i64());
            let kind = op.get("kind").and_then(|v| v.as_str()).unwrap_or("semantic");
            let r: Value;
            if name == "ADD" {
                let w = self.write(kind, op.get("content").and_then(|v| v.as_str()).unwrap_or(""), &src_of(&default_src), &o)?;
                r = serde_json::to_value(&w).unwrap_or(json!({}));
            } else if name == "UPDATE" {
                let old_id = op.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if self.get_item(&old_id)?.is_none() {
                    return err(format!("op#{idx}: update target not found: {old_id}"));
                }
                if op.get("content").is_none() {
                    return err(format!("op#{idx}: update requires content"));
                }
                let content = op.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let _ = self.invalidate_cascade(&old_id, "deterministic-update", "apply_operations");
                let mut w = self.write(kind, &content, &src_of(&default_src), &o)?;
                r = serde_json::to_value(&w).unwrap_or(json!({}));
            } else if name == "DELETE" {
                let old_id = op.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if self.get_item(&old_id)?.is_none() {
                    return err(format!("op#{idx}: delete target not found: {old_id}"));
                }
                let mut d = self.invalidate_cascade(&old_id, "deterministic-delete", "apply_operations")?;
                if let Some(m) = d.as_object_mut() { m.insert("status".into(), json!("deleted")); }
                r = d;
            } else {
                return err(format!("op#{idx}: unknown op {name:?}"));
            }
            let mut m = r.as_object().cloned().unwrap_or_default();
            m.insert("index".into(), json!(idx));
            m.insert("op".into(), json!(name));
            results.push(Value::Object(m));
        }
        Ok(json!({"ops": results.len(), "results": results, "deterministic": true}))
    }

    pub fn fuse(&self, target_id: &str, source_id: &str) -> crate::Result<Value> {
        let Some(target) = self.get_item(target_id)? else {
            return Ok(json!({"fused": false, "reason": "not-found"}));
        };
        let Some(source) = self.get_item(source_id)? else {
            return Ok(json!({"fused": false, "reason": "not-found"}));
        };
        let slot = target.slot.clone().or_else(|| source.slot.clone());
        if let (Some(a), Some(b)) = (&target.slot, &source.slot) {
            if !a.is_empty() && !b.is_empty() && a != b { return err("cannot fuse different slots"); }
        }
        if target.split != source.split { return err("cannot fuse across splits"); }
        if target.authority != source.authority { return err("cannot fuse across authority levels"); }
        if (target.polarity == -1) != (source.polarity == -1) { return err("cannot fuse contradictory items"); }
        let vt = crate::value_of(&target.content);
        let vs = crate::value_of(&source.content);
        if vt.is_some() && vs.is_some() && vt != vs { return err("cannot fuse different slot values"); }
        let mut content = target.content.clone();
        let extra = source.content.clone();
        if !extra.is_empty() && !content.contains(&extra) {
            content = format!("{}；{}", content, extra).trim_matches('；').to_string();
        }
        let mut all_nums: Vec<String> = crate::numbers_of(&target.content);
        all_nums.extend(crate::numbers_of(&source.content));
        let missing: Vec<String> = all_nums.iter().filter(|n| !content.contains(n.as_str())).cloned().collect();
        if !missing.is_empty() { return err(format!("fuse would lose numbers: {missing:?}")); }
        let now = crate::now_seconds();
        let mut prov = target.provenance.clone().unwrap_or(json!({}));
        let mut parents: Vec<String> = prov.get("parents").and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
        parents.push(source_id.to_string());
        if let Some(s2) = source.provenance.as_ref().and_then(|v| v.get("parents")).and_then(|v| v.as_array()) {
            for x in s2 { if let Some(s) = x.as_str() { parents.push(s.to_string()); } }
        }
        let mut seen: HashSet<String> = Default::default();
        parents.retain(|p| seen.insert(p.clone()));
        if let Some(m) = prov.as_object_mut() { m.insert("parents".into(), json!(parents)); }
        let new_version = target.version + 1;
        let digest = crate::content_hash(&content);
        let imp = target.importance.max(source.importance);
        let tainted = target.tainted.max(source.tainted);
        let _ = self.store.with_conn(|c| {
            crate::store::update_content(c, target_id, &content, &digest, Some(imp), Some(tainted), Some(&prov));
            Ok::<(), crate::OuroError>(())
        });
        let _ = self.store.with_conn(|c| {
            crate::store::add_version(c, target_id, new_version, Some(&content), now, "fuse", &[source_id.to_string()]);
            Ok::<(), crate::OuroError>(())
        });
        self.set_valid_to(source_id, now);
        let _ = self.add_ref(target_id, source_id, "fused_from");
        let _ = self.add_ref(source_id, target_id, "fused_into");
        let _ = self.store.log(now, "fuse", Some(target_id), &json!({"source": source_id, "slot": slot}));
        self.chain_append(target_id, "fuse", Some(&digest), Some("memory.fuse"),
            Some(&json!({"absorbed": source_id, "slot": slot})));
        Ok(json!({"fused": true, "id": target_id, "absorbed": source_id,
                  "content": content, "version": new_version}))
    }

    pub fn metric_ledger(&self, metric: Option<&str>) -> Vec<Value> {
        let mut rows: Vec<crate::Item> = self.all_items_full(true).into_iter()
            .filter(|it| it.kind == "metric")
            .filter(|it| metric.map(|m| it.structured.as_ref().and_then(|v| v.get("metric")).and_then(|v| v.as_str()) == Some(m)).unwrap_or(true))
            .collect();
        rows.sort_by(|a, b| a.created_at.partial_cmp(&b.created_at).unwrap_or(std::cmp::Ordering::Equal));
        rows.iter().map(|it| json!({
            "id": it.id,
            "metric": it.structured.as_ref().and_then(|v| v.get("metric")).cloned().unwrap_or(Value::Null),
            "value": it.structured.as_ref().and_then(|v| v.get("value")).cloned().unwrap_or(Value::Null),
            "ts": it.created_at, "source_ref": it.source_ref,
            "valid_to": it.valid_to, "tainted": it.tainted,
        })).collect()
    }

    pub fn drift(&self, chunk_id: &str) -> Value {
        let ch = self.store.with_conn(|c| Ok(crate::store::get_chunk(c, chunk_id))).unwrap_or(None);
        let Some(ch) = ch else { return json!({"id": chunk_id, "drift": Value::Null, "reason": "not-found"}); };
        if ch.raw.is_empty() { return json!({"id": chunk_id, "drift": Value::Null, "reason": "no-raw"}); }
        json!({"id": chunk_id, "drift": r5(1.0 - relevance_of(&ch.summary, &ch.raw)),
               "summary_len": ch.summary.chars().count(), "raw_len": ch.raw.chars().count()})
    }

    pub fn drift_curve(&self, item_id: &str) -> Value {
        let vs = self.store.with_conn(|c| Ok(crate::store::versions(c, item_id))).unwrap_or_default();
        if vs.is_empty() { return json!({"id": item_id, "curve": [], "reason": "no-versions"}); }
        let base = vs[0].get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let curve: Vec<Value> = vs.iter().map(|v| {
            let text = v.get("content").and_then(|x| x.as_str()).unwrap_or("");
            json!({"version": v.get("version"), "op": v.get("op"),
                   "drift": r5(1.0 - relevance_of(text, &base)), "len": text.chars().count(),
                   "ts": v.get("ts").cloned().unwrap_or(Value::Null)})
        }).collect();
        json!({"id": item_id, "curve": curve, "versions": vs.len()})
    }

    pub fn reconcile(&self, mark_stale: bool) -> Value {
        let orphans = self.store.with_conn(|c| Ok(crate::store::orphans(c))).unwrap_or_default();
        let now = crate::now_seconds();
        let mut marked: Vec<String> = Vec::new();
        if mark_stale {
            for o in &orphans {
                if let Some(child) = o.get("child").and_then(|v| v.as_str()) {
                    if self.set_valid_to(child, now) { marked.push(child.to_string()); }
                }
            }
        }
        let _ = self.store.log(now, "reconcile", None,
            &json!({"orphans": orphans.len(), "marked": marked, "receipt": "reconcile"}));
        json!({"orphans": orphans, "marked": marked, "count": orphans.len()})
    }

    pub fn versions_surf(&self, item_id: &str) -> Vec<Value> {
        self.store.with_conn(|c| Ok(crate::store::versions(c, item_id))).unwrap_or_default()
    }

    pub fn graph_surf(&self, as_of: Option<f64>) -> Value {
        let now = as_of.unwrap_or_else(crate::now_seconds);
        let nodes = self.store.with_conn(|c| {
            crate::store::all_items_filtered(c, false, false, as_of, as_of.is_none(), None)
                .map_err(|e| bail(e))
        }).unwrap_or_default();
        let edges = self.store.with_conn(|c| Ok(crate::store::all_refs(c, as_of))).unwrap_or_default();
        json!({"as_of": now, "nodes": nodes, "edges": edges})
    }

    pub fn scopes_surf(&self) -> Vec<String> {
        self.store.with_conn(|c| Ok(crate::store::scopes(c))).unwrap_or_default()
    }

    pub fn scope_stats(&self, scope: Option<&str>) -> Value {
        let rows = self.all_items_full(false);
        let mut by: BTreeMap<String, Value> = BTreeMap::new();
        for it in &rows {
            if let Some(sc) = scope { if it.scope != sc { continue; } }
            let entry = by.entry(it.scope.clone()).or_insert_with(|| json!({"count": 0, "tainted": 0, "by_authority": {}}));
            if let Some(m) = entry.as_object_mut() {
                m.insert("count".into(), json!(m.get("count").and_then(|v| v.as_i64()).unwrap_or(0) + 1));
                m.insert("tainted".into(), json!(m.get("tainted").and_then(|v| v.as_i64()).unwrap_or(0) + it.tainted));
                let auth = m.entry::<String>("by_authority".into()).or_insert_with(|| json!({}));
                if let Some(am) = auth.as_object_mut() {
                    let v = am.get(&it.authority).and_then(|x| x.as_i64()).unwrap_or(0) + 1;
                    am.insert(it.authority.clone(), json!(v));
                }
            }
        }
        json!({"scope": scope, "scopes": by})
    }

    // ------------------------------------------------------------- maintenance
    pub fn retrieval_stats_surf(&self, mode: Option<&str>, since: Option<f64>) -> Value {
        self.ledger_stats(mode, since).map(|m| Value::Object(m)).unwrap_or(json!({}))
    }

    pub fn recall_mode_stats(&self) -> Value {
        let out = self.store.with_conn(|c| {
            let mut stmt = c.prepare(
                "SELECT mode, COUNT(*), COALESCE(SUM(CASE WHEN effect_status='helpful' THEN 1 ELSE 0 END),0) FROM recall_events GROUP BY mode",
            )?;
            let mut rows = stmt.query([])?;
            let mut map: BTreeMap<String, Value> = BTreeMap::new();
            while let Some(r) = rows.next()? {
                let m: String = r.get(0)?; let n: i64 = r.get(1)?; let h: i64 = r.get(2)?;
                let rate = if n > 0 { h as f64 / n as f64 } else { 0.0 };
                map.insert(m.clone(), json!({"n": n, "helpful_rate": r6(rate), "am": r6(rate), "hm": r6(rate)}));
            }
            drop(rows); drop(stmt);
            let mut stmt2 = c.prepare(
                "SELECT COALESCE(json_extract(route_stats,'$.actual_source'),'null'), COUNT(*), \
                 COALESCE(SUM(CASE WHEN effect_status='helpful' THEN 1 ELSE 0 END),0) FROM recall_events GROUP BY 1",
            )?;
            let mut rows2 = stmt2.query([])?;
            let mut by_actual: BTreeMap<String, Value> = BTreeMap::new();
            while let Some(r) = rows2.next()? {
                let m: String = r.get(0)?; let n: i64 = r.get(1)?; let h: i64 = r.get(2)?;
                let rate = if n > 0 { h as f64 / n as f64 } else { 0.0 };
                by_actual.insert(m, json!({"n": n, "helpful_rate": r6(rate), "am": r6(rate), "hm": r6(rate)}));
            }
            let mut out = Map::new();
            for (k, v) in &map { out.insert(k.clone(), v.clone()); }
            out.insert("by_mode".into(), Value::Object(map.into_iter().collect()));
            out.insert("by_actual_source".into(), Value::Object(by_actual.into_iter().collect()));
            Ok::<Map<String, Value>, crate::OuroError>(out)
        }).unwrap_or_default();
        Value::Object(out)
    }

    pub fn fitness_of(&self, item_id: &str, content: &str) -> Option<f64> {
        let data = self.load_utility();
        let rec = data.get(item_id)?;
        if rec.retrieved <= 0 { return None; }
        let delta = rec.helpful - (rec.retrieved - rec.helpful);
        let tokens = (content.chars().count() / 2).max(1) as f64;
        Some(delta as f64 / tokens)
    }

    pub fn retire_by_fitness(&self, epsilon_rate: f64, min_retrieved: i64) -> Value {
        let now = crate::now_seconds();
        let items: Vec<crate::Item> = self.all_items_full(false).into_iter()
            .filter(|it| it.tier != "archived").collect();
        let util = self.load_utility();
        let mut retired: Vec<String> = Vec::new();
        let mut nogoods: Vec<Value> = Vec::new();
        for it in &items {
            let Some(rec) = util.get(&it.id) else { continue };
            if rec.retrieved < min_retrieved { continue; }
            let rate = rec.helpful as f64 / rec.retrieved as f64;
            if rate >= epsilon_rate { continue; }
            let Some(fitness) = self.fitness_of(&it.id, &it.content) else { continue };
            if fitness >= 0.0 { continue; }
            let scope = format!("{}@v{}", it.kind, it.version);
            let ng = json!({"a": [it.id], "scope": scope,
                "r": "restore when helpful_rate recovers above epsilon",
                "fitness": r6(fitness), "helpful_rate": r6(rate), "retrieved": rec.retrieved});
            nogoods.push(ng.clone());
            self.archive_item(&it.id, now);
            let _ = self.store.log(now, "retire.nogood", Some(&it.id), &ng);
            retired.push(it.id.clone());
        }
        json!({"retired": retired, "nogoods": nogoods})
    }

    pub fn restore_retired(&self, item_id: &str) -> Value {
        let Some(it) = self.get_item(item_id).map_err(|e| e.to_string()).ok().flatten() else {
            return json!({"restored": false, "reason": "not_found"});
        };
        let rows = self.store.with_conn(|c| {
            let mut stmt = c.prepare("SELECT detail FROM audit WHERE action='retire.nogood' AND target=?1")?;
            let mut q = stmt.query(params![item_id])?;
            let mut out = Vec::new();
            while let Some(r) = q.next()? { out.push(r.get::<_, String>(0)?); }
            Ok::<Vec<String>, crate::OuroError>(out)
        }).unwrap_or_default();
        let scope_now = format!("{}@v{}", it.kind, it.version);
        let mut scope_expired = false;
        for d in &rows {
            if let Ok(ng) = serde_json::from_str::<Value>(d) {
                if ng.get("scope").and_then(|v| v.as_str()).unwrap_or("") != scope_now { scope_expired = true; }
            }
        }
        if it.tier != "archived" {
            return json!({"restored": false, "reason": "not_archived", "scope_expired": scope_expired});
        }
        let _ = self.store.with_conn(|c| {
            let _ = c.execute("UPDATE items SET tier='short', archived_at=NULL, valid_to=NULL WHERE id=?1", params![item_id]);
            Ok::<(), crate::OuroError>(())
        });
        json!({"restored": true, "scope_expired": scope_expired})
    }

    pub fn consolidate_episodic_surf(&self, session: &str) -> Value {
        if !self.slot_bool("episodic_consolidation_enabled", false) {
            return json!({"merged": false, "reason": "disabled"});
        }
        let rows: Vec<crate::Item> = self.all_items_full(false).into_iter()
            .filter(|it| it.kind == "episodic" && it.tier != "archived")
            .filter(|it| {
                let s = it.provenance.as_ref().and_then(|v| v.get("session")).and_then(|v| v.as_str())
                    .map(|x| x.to_string()).unwrap_or_else(|| it.scope.clone());
                s == session
            }).collect();
        if rows.len() < 2 { return json!({"merged": false, "reason": "too_few"}); }
        let antonyms = [("completes", "cancelled"), ("success", "fail"),
                        ("succeeded", "failed"), ("done", "aborted")];
        for i in 0..rows.len() {
            for j in (i + 1)..rows.len() {
                let a = rows[i].content.to_lowercase();
                let b = rows[j].content.to_lowercase();
                let jac = crate::admission::bigram_jaccard(&a, &b);
                let conflict = antonyms.iter().any(|(x, y)| (a.contains(x) && b.contains(y)) || (a.contains(y) && b.contains(x)));
                if conflict && jac >= 0.3 && jac < 0.9 {
                    return json!({"merged": false, "blocked_conflict": true, "pair": [rows[i].id.clone(), rows[j].id.clone()]});
                }
            }
        }
        json!({"merged": false, "reason": "no_safe_batch"})
    }

    pub fn library_health(&self) -> Value {
        let items = self.all_items_full(false);
        let mut by_kind: BTreeMap<String, i64> = BTreeMap::new();
        let mut by_status: BTreeMap<String, i64> = BTreeMap::new();
        for it in &items {
            *by_kind.entry(it.kind.clone()).or_insert(0) += 1;
            let st = if it.tier == "archived" { "archived" } else { "active" };
            *by_status.entry(st.to_string()).or_insert(0) += 1;
        }
        let cur = items.len() as i64;
        json!({"by_kind": by_kind, "by_status": by_status, "current": cur, "peak": cur})
    }

    pub fn export_dump(&self, path: &str, include_audit: bool) -> crate::Result<Value> {
        if !self.slot_bool("export_enabled", false) {
            return err("export disabled (slot export_enabled=False)");
        }
        let items = self.all_items_full(false);
        let n_vectors: i64 = self.store.with_conn(|c| {
            Ok(c.query_row("SELECT COUNT(*) FROM item_vectors", [], |r| r.get(0)).unwrap_or(0))
        }).unwrap_or(0);
        let mut lines = String::new();
        for it in &items {
            lines.push_str(&serde_json::to_string(&json!({
                "_table": "items", "id": it.id, "kind": it.kind, "content": it.content,
                "tier": it.tier, "importance": it.importance, "created_at": it.created_at,
                "hash": it.hash, "version": it.version,
            })).unwrap());
            lines.push('\n');
        }
        let mut n_audit = 0i64;
        if include_audit {
            let audit = self.store.with_conn(|c| {
                let mut stmt = c.prepare("SELECT ts, action, target, detail FROM audit ORDER BY ts")?;
                let mut rows = stmt.query([])?;
                let mut out = Vec::new();
                while let Some(r) = rows.next()? {
                    out.push(json!({"ts": r.get::<_, f64>(0)?, "action": r.get::<_, String>(1)?,
                        "target": r.get::<_, Option<String>>(2)?,
                        "detail": r.get::<_, Option<String>>(3)?}));
                }
                Ok::<Vec<Value>, crate::OuroError>(out)
            }).unwrap_or_default();
            for a in &audit {
                n_audit += 1;
                lines.push_str(&serde_json::to_string(&json!({
                    "_table": "audit", "ts": a.get("ts"), "action": a.get("action"),
                    "target": a.get("target"), "detail": a.get("detail"),
                })).unwrap());
                lines.push('\n');
            }
        }
        lines.push_str(&serde_json::to_string(&json!({"_table": "vectors", "count": n_vectors})).unwrap());
        lines.push('\n');
        std::fs::write(path, lines).map_err(|e| bail(e.to_string()))?;
        Ok(json!({"items": items.len(), "audit": n_audit, "vectors": n_vectors}))
    }

    pub fn retrieval_events_surf(&self, limit: usize, mode: Option<&str>) -> Vec<Value> {
        self.store.with_conn(|c| {
            let (sql, binds): (String, Vec<rusqlite::types::Value>) = match mode {
                Some(m) => (format!("SELECT recall_id, ts, query, mode, scope, k, n_hits, selected_ids, scores, used_ids, zero_result, budget_used, dropped_for_budget, skipped, route_stats, parent_id, policy_id, later_effect, effect_status FROM recall_events WHERE mode=?1 ORDER BY ts DESC LIMIT {limit}"),
                    vec![rusqlite::types::Value::Text(m.into())]),
                None => (format!("SELECT recall_id, ts, query, mode, scope, k, n_hits, selected_ids, scores, used_ids, zero_result, budget_used, dropped_for_budget, skipped, route_stats, parent_id, policy_id, later_effect, effect_status FROM recall_events ORDER BY ts DESC LIMIT {limit}"),
                    vec![]),
            };
            let mut stmt = c.prepare(&sql)?;
            let mut rows = stmt.query(rusqlite::params_from_iter(binds.iter()))?;
            let mut out = Vec::new();
            let p = |s: Option<String>| s.and_then(|x| serde_json::from_str::<Value>(&x).ok());
            while let Some(r) = rows.next()? {
                out.push(json!({
                    "recall_id": r.get::<_, String>(0)?, "ts": r.get::<_, f64>(1)?,
                    "query": r.get::<_, String>(2)?, "mode": r.get::<_, String>(3)?,
                    "scope": r.get::<_, Option<String>>(4)?, "k": r.get::<_, i64>(5)?,
                    "n_hits": r.get::<_, i64>(6)?, "selected_ids": p(r.get::<_, Option<String>>(7)?),
                    "scores": p(r.get::<_, Option<String>>(8)?),
                    "used_ids": p(r.get::<_, Option<String>>(9)?),
                    "zero_result": r.get::<_, i64>(10)? != 0, "budget_used": r.get::<_, Option<i64>>(11)?,
                    "dropped_for_budget": r.get::<_, i64>(12)?, "skipped": r.get::<_, i64>(13)? != 0,
                    "route_stats": p(r.get::<_, Option<String>>(14)?),
                    "parent_id": r.get::<_, Option<String>>(15)?, "policy_id": r.get::<_, Option<String>>(16)?,
                    "later_effect": r.get::<_, Option<f64>>(17)?,
                    "effect_status": r.get::<_, Option<String>>(18)?,
                }));
            }
            Ok::<Vec<Value>, crate::OuroError>(out)
        }).unwrap_or_default()
    }

    pub fn record_skip(&self, query: &str, reason: &str) -> String {
        let now = crate::now_seconds();
        let rid = format!("Q-{}-{}", now as i64, crate::new_public_id("x", now)[3..].to_string());
        let _ = self.ledger_record(&crate::LedgerRecord {
            recall_id: rid.clone(), ts: now, query: query.to_string(),
            mode: "prefetch.skip".into(), scope: None, k: 0,
            selected_ids: vec![], scores: vec![], used_ids: None,
            zero_result: false, budget_used: None, dropped: 0,
            route_stats: Some(json!({"reason": reason})),
            parent_id: None, policy_id: None,
        });
        rid
    }

    pub fn write_stats_surf(&self, hours: i64) -> Value {
        let rows = self.all_items_full(true);
        let raw_types: HashSet<&str> = ["interaction", "user_message", "operator", "maintainer"].into_iter().collect();
        let mut by_source: BTreeMap<String, i64> = BTreeMap::new();
        let (mut raw, mut derived) = (0i64, 0i64);
        for r in &rows {
            let st = r.source_type.clone();
            *by_source.entry(st.clone()).or_insert(0) += 1;
            if raw_types.contains(st.as_str()) { raw += 1; } else { derived += 1; }
        }
        let total = rows.len() as i64;
        let since = crate::now_seconds() - hours as f64 * 3600.0;
        let audit = self.store.with_conn(|c| Ok(crate::store::audit_since(c, since))).unwrap_or_default();
        let (mut writes, mut merges, mut gate_reject) = (0i64, 0i64, 0i64);
        for a in &audit {
            let action = a.get("action").and_then(|v| v.as_str()).unwrap_or("");
            if action == "write.gate" { gate_reject += 1; continue; }
            if action != "write" { continue; }
            writes += 1;
            if a.get("detail").and_then(|d| d.get("status")).and_then(|v| v.as_str()) == Some("merged") { merges += 1; }
        }
        let gate_accept = self.store.with_conn(|c| {
            Ok(c.query_row("SELECT COUNT(*) FROM items WHERE source_channel IS NOT NULL AND source_channel != '' AND gate_status='accepted'", [], |r| r.get::<_, i64>(0)).unwrap_or(0))
        }).unwrap_or(0);
        json!({
            "total": total, "by_source_type": by_source,
            "raw_count": raw, "derived_count": derived,
            "derived_ratio": if total > 0 { Value::from(derived as f64 / total as f64) } else { Value::Null },
            format!("writes_{hours}h"): writes,
            format!("merges_{hours}h"): merges,
            "gate_accept": gate_accept, "gate_reject": gate_reject,
        })
    }

    pub fn maintenance_plan_surf(&self, scope: Option<&str>) -> Vec<Value> {
        // PORT47 B5 parity：Python maintenance_plan 的条目源是
        // all_items(include_metric=True, exclude_archived=True, include_invalid=False)
        // —— 含 metric、排除 archived 且排除 valid_to 已过的失效条目。
        // 旧 Rust 用 all_items_full(false)（排除 metric、含失效条目），
        // 致计划条数与 Py 差 4（metric 2 + invalid 2）。
        let items: Vec<crate::Item> = self.store.with_conn(|c| {
            crate::store::all_items_filtered(c, true, true, None, false, None)
                .map_err(|e| bail(e))
        }).unwrap_or_default().into_iter()
            .filter(|it| scope.map(|s| it.scope == s).unwrap_or(true))
            .collect();
        let effects = self.store.with_conn(|c| {
            Ok(c.prepare("SELECT item_id, COUNT(*) FROM mechanism_effects GROUP BY item_id")?
                .query_row([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))))
        }).ok();
        let _ = effects;
        items.iter().map(|it| {
            let eff = self.store.with_conn(|c| {
                Ok(c.query_row("SELECT COUNT(*) FROM mechanism_effects WHERE pair_id=?1", params![it.id], |r| r.get::<_, i64>(0)).unwrap_or(0))
            }).unwrap_or(0);
            // PORT47 B5 parity: Python slot_count = len(by_slot(slot, include_invalid=True))
            // —— 空 slot 时为 0（不查库）；Rust 旧版对空 slot 查 COUNT(slot='') 会把
            // 无槽条目误算为同槽，致 unique 签名偏宽、KEEP 计数多 4。
            let slot_count = match it.slot.as_deref() {
                Some(s) if !s.trim().is_empty() => self.store.with_conn(|c| {
                    Ok(c.query_row("SELECT COUNT(*) FROM items WHERE slot=?1", params![s], |r| r.get::<_, i64>(0)).unwrap_or(0))
                }).unwrap_or(0),
                _ => 0,
            };
            let unique = crate::lifecycle::is_unique_signature(it, slot_count as usize);
            let is_self = crate::lifecycle::is_self_item(it);
            let age_days = (crate::now_seconds() - it.created_at) / 86400.0;
            let decision = crate::lifecycle::decide_action(eff, it.access_count, unique, is_self, age_days);
            let mut d = Map::new();
            d.insert("item_id".into(), json!(it.id));
            d.insert("action".into(), decision.get("action").cloned().unwrap_or(Value::Null));
            d.insert("reasons".into(), decision.get("reasons").cloned().unwrap_or(Value::Null));
            d.insert("age_days".into(), json!((age_days * 1000.0).round() / 1000.0));
            Value::Object(d)
        }).collect()
    }

    pub fn maintain_surf(&self, dry_run: bool, scope: Option<&str>, purge_flag: bool) -> Value {
        let plan = self.maintenance_plan_surf(scope);
        let mut counts: BTreeMap<String, i64> = BTreeMap::new();
        for d in &plan {
            let a = d.get("action").and_then(|v| v.as_str()).unwrap_or("KEEP").to_string();
            *counts.entry(a).or_insert(0) += 1;
        }
        if dry_run {
            return json!({"dry_run": true, "decisions": plan, "counts": counts, "purged": 0});
        }
        let now = crate::now_seconds();
        let mut purged = 0i64;
        for d in &plan {
            let iid = d.get("item_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let action = d.get("action").and_then(|v| v.as_str()).unwrap_or("KEEP").to_string();
            let reasons = d.get("reasons").cloned().unwrap_or(json!([]));
            let _ = self.store.with_conn(|c| {
                c.execute(
                    "INSERT INTO maintenance_log(ts,item_id,decision,reasons,policy,purged) VALUES(?1,?2,?3,?4,'access-effects-unique-self',?5)",
                    params![now, &iid, &action, serde_json::to_string(&reasons)?, if action == "DELETE" && purge_flag { 1 } else { 0 }],
                )?;
                Ok::<(), crate::OuroError>(())
            });
            match action.as_str() {
                "ARCHIVE" => { self.archive_item(&iid, now); }
                "DELETE" => {
                    let _ = self.store.with_conn(|c| { crate::store::tombstone(c, &iid, None, now, "maintenance", Some(&json!({"reasons": reasons}))); Ok::<(), crate::OuroError>(()) });
                    self.archive_item(&iid, now);
                    if purge_flag { self.purge_item(&iid); purged += 1; }
                }
                _ => {}
            }
        }
        json!({"dry_run": false, "decisions": plan, "counts": counts, "purged": purged})
    }

    pub fn maintenance_receipts_surf(&self, limit: usize) -> Vec<Value> {
        self.store.with_conn(|c| {
            let mut stmt = c.prepare(&format!("SELECT ts, item_id, decision, reasons, policy, purged FROM maintenance_log ORDER BY ts DESC, id DESC LIMIT {limit}"))?;
            let mut rows = stmt.query([])?;
            let mut out = Vec::new();
            while let Some(r) = rows.next()? {
                out.push(json!({
                    "ts": r.get::<_, f64>(0)?, "item_id": r.get::<_, String>(1)?,
                    "decision": r.get::<_, String>(2)?,
                    "reasons": serde_json::from_str::<Value>(&r.get::<_, String>(3)?).unwrap_or(json!([])),
                    "policy": r.get::<_, String>(4)?, "purged": r.get::<_, i64>(5)?,
                }));
            }
            Ok::<Vec<Value>, crate::OuroError>(out)
        }).unwrap_or_default()
    }

    // ------------------------------------------------------------- identity / belief
    pub fn write_identity(&self, content: &str, source: &Source, slot: &str, evidence_ids: &[String]) -> crate::Result<Value> {
        if content.trim().is_empty() { return err("identity content is empty"); }
        if !matches!(source.source_type.as_str(), "interaction" | "user_message" | "maintainer") {
            return err("SELF requires user channel");
        }
        let chan = if source.source_type == "maintainer" { "maintainer" } else { "user_message" };
        let mut o = WriteOpts::default();
        o.structured = Some({
            let mut m = Map::new();
            m.insert("self".into(), json!(true));
            m.insert("evidence_ids".into(), json!(evidence_ids));
            m
        });
        o.slot = Some(slot.to_string());
        o.node_type = Some("identity".into());
        o.memory_type = Some("critical".into());
        o.network = Some("semantic".into());
        o.memory_tier = Some("semantic".into());
        o.source_channel = Some(chan.to_string());
        let r = self.write("semantic", content, source, &o)?;
        Ok(serde_json::to_value(&r).unwrap_or(json!({})))
    }

    pub fn revise_identity(&self, item_id: &str, content: &str, source: &Source) -> crate::Result<Value> {
        let Some(item) = self.get_item(item_id)? else {
            return err("not an identity item");
        };
        if item.node_type != "identity" { return err("not an identity item"); }
        if !matches!(source.source_type.as_str(), "interaction" | "user_message" | "maintainer") {
            return err("SELF requires user channel");
        }
        if content.trim().is_empty() { return err("identity content is empty"); }
        let now = crate::now_seconds();
        let digest = crate::content_hash(content);
        let version = item.version + 1;
        let prov = json!({"session": source.session, "tool": source.tool, "ref": source.ref_, "parents": [item_id]});
        let _ = self.store.with_conn(|c| {
            crate::store::update_content(c, item_id, content, &digest, Some(item.importance), None, Some(&prov));
            Ok::<(), crate::OuroError>(())
        });
        let _ = self.store.with_conn(|c| {
            crate::store::add_version(c, item_id, version, Some(content), now, "revise_identity", &[item_id.to_string()]);
            Ok::<(), crate::OuroError>(())
        });
        let _ = self.store.log(now, "identity.revise", Some(item_id),
            &json!({"version": version, "actor": source.source_type}));
        Ok(json!({"id": item_id, "status": "revised", "version": version, "protected": 1}))
    }

    fn belief_upsert(&self, item_id: &str, topic: &str, stance: &str, confidence: f64, support: i64, contradict: i64, source_trust: f64, evidence_refs: &[String], last_confirmed: Option<f64>) {
        let now = crate::now_seconds();
        let _ = self.store.with_conn(|c| {
            c.execute(
                "INSERT INTO belief_state(item_id,topic,stance,confidence,support_count,contradict_count,source_trust,evidence_refs,last_confirmed,updated_at) \
                 VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10) \
                 ON CONFLICT(item_id) DO UPDATE SET topic=excluded.topic, stance=excluded.stance, \
                 confidence=excluded.confidence, support_count=excluded.support_count, \
                 contradict_count=excluded.contradict_count, source_trust=excluded.source_trust, \
                 evidence_refs=excluded.evidence_refs, last_confirmed=excluded.last_confirmed, updated_at=excluded.updated_at",
                params![item_id, topic, stance, confidence, support, contradict, source_trust,
                    serde_json::to_string(&evidence_refs.to_vec()).unwrap(), last_confirmed, now],
            )?;
            Ok::<(), crate::OuroError>(())
        });
    }

    fn belief_state_row(&self, item_id: &str) -> Option<Value> {
        self.store.with_conn(|c| {
            let row = c.query_row("SELECT topic, stance, confidence, support_count, contradict_count, source_trust, evidence_refs, last_confirmed FROM belief_state WHERE item_id=?1",
                params![item_id], |r| Ok(json!({
                    "topic": r.get::<_, String>(0)?, "stance": r.get::<_, String>(1)?,
                    "confidence": r.get::<_, f64>(2)?, "support_count": r.get::<_, i64>(3)?,
                    "contradict_count": r.get::<_, i64>(4)?, "source_trust": r.get::<_, f64>(5)?,
                    "evidence_refs": serde_json::from_str::<Value>(&r.get::<_, String>(6)?).unwrap_or(json!([])),
                    "last_confirmed": r.get::<_, Option<f64>>(7)?,
                }))).optional()?;
            Ok::<Option<Value>, crate::OuroError>(row)
        }).ok().flatten()
    }

    pub fn observe_preference(&self, topic: &str, stance: &str, evidence_refs: &[String], source: &Source, confidence: f64) -> crate::Result<Value> {
        if topic.trim().is_empty() || stance.trim().is_empty() { return err("preference requires topic/stance"); }
        if evidence_refs.is_empty() { return err("preference requires evidence_refs"); }
        if !matches!(source.source_type.as_str(), "interaction" | "user_message" | "maintainer") {
            return err("preference requires user channel");
        }
        let slot = format!("pref:{}", topic.trim());
        let existing: Vec<crate::Item> = self.store.with_conn(|c| {
            let mut out = crate::store::by_slot_items(c, &slot, false, None);
            out.retain(|it| it.node_type == "preference");
            Ok::<Vec<crate::Item>, crate::OuroError>(out)
        }).unwrap_or_default();
        if let Some(old) = existing.last() {
            if let Some(state) = self.belief_state_row(&old.id) {
                if state.get("stance").and_then(|v| v.as_str()) == Some(stance) {
                    let sup = state.get("support_count").and_then(|v| v.as_i64()).unwrap_or(0) + 1;
                    let con = state.get("contradict_count").and_then(|v| v.as_i64()).unwrap_or(0);
                    let evs: Vec<String> = state.get("evidence_refs").and_then(|v| v.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                        .unwrap_or_default();
                    let mut all = evs; all.extend(evidence_refs.iter().cloned());
                    self.belief_upsert(&old.id, topic, stance,
                        state.get("confidence").and_then(|v| v.as_f64()).unwrap_or(0.5),
                        sup, con, old.source_trust, &all, Some(crate::now_seconds()));
                    return Ok(json!({"written": false, "action": "supported", "item_id": old.id,
                        "support_count": sup, "contradict_count": con}));
                }
            }
            return self.revise_belief(&old.id, stance, evidence_refs, source, confidence);
        }
        let chan = if source.source_type == "maintainer" { "maintainer" } else { "user_message" };
        let mut o = WriteOpts::default();
        o.structured = Some({
            let mut m = Map::new();
            m.insert("topic".into(), json!(topic));
            m.insert("stance".into(), json!(stance));
            m.insert("evidence_refs".into(), json!(evidence_refs));
            m.insert("preference".into(), json!(true));
            m
        });
        o.slot = Some(slot);
        o.node_type = Some("preference".into());
        o.network = Some("semantic".into());
        o.memory_type = Some("core".into());
        o.source_channel = Some(chan.to_string());
        let text = format!("偏好 {}：{}", topic, stance);
        let r = self.write("semantic", &text, source, &o)?;
        let rid = r.id.clone().unwrap_or_default();
        self.belief_upsert(&rid, topic, stance, confidence, 1, 0, source.trust, evidence_refs, Some(crate::now_seconds()));
        Ok(json!({"written": true, "action": "created", "item_id": rid, "support_count": 1, "contradict_count": 0}))
    }

    pub fn revise_belief(&self, item_id: &str, new_stance: &str, evidence_refs: &[String], source: &Source, confidence: f64) -> crate::Result<Value> {
        let Some(old) = self.get_item(item_id)? else {
            return err("unknown belief item");
        };
        let state = self.belief_state_row(item_id);
        let topic = state.as_ref().and_then(|s| s.get("topic")).and_then(|v| v.as_str()).map(|s| s.to_string())
            .or_else(|| old.structured.as_ref().and_then(|v| v.get("topic")).and_then(|v| v.as_str()).map(|s| s.to_string()))
            .unwrap_or_default();
        if topic.is_empty() { return err("belief has no topic"); }
        let now = crate::now_seconds();
        let _ = self.invalidate(item_id, "belief-revised");
        let chan = if source.source_type == "maintainer" { "maintainer" } else { "user_message" };
        let mut o = WriteOpts::default();
        o.structured = Some({
            let mut m = Map::new();
            m.insert("topic".into(), json!(topic));
            m.insert("stance".into(), json!(new_stance));
            m.insert("evidence_refs".into(), json!(evidence_refs));
            m.insert("belief".into(), json!(true));
            m.insert("supersedes".into(), json!(item_id));
            m
        });
        o.slot = Some(format!("pref:{}", topic));
        o.node_type = Some("belief".into());
        o.network = Some("semantic".into());
        o.memory_type = Some("core".into());
        o.source_channel = Some(chan.to_string());
        let text = format!("偏好 {}：{}", topic, new_stance);
        let r = self.write("semantic", &text, source, &o)?;
        let rid = r.id.clone().unwrap_or_default();
        let _ = self.add_ref(&rid, item_id, "supersedes");
        let _ = self.add_ref(item_id, &rid, "superseded_by");
        let old_contradict = state.as_ref().and_then(|s| s.get("contradict_count")).and_then(|v| v.as_i64()).unwrap_or(0) + 1;
        self.belief_upsert(&rid, &topic, new_stance, confidence, 0, old_contradict, source.trust, evidence_refs, Some(now));
        if state.is_some() {
            let _ = self.store.with_conn(|c| {
                let _ = c.execute("UPDATE belief_state SET contradict_count=?1, updated_at=?2 WHERE item_id=?3", params![old_contradict, now, item_id]);
                Ok::<(), crate::OuroError>(())
            });
        }
        Ok(json!({"written": true, "action": "revised", "item_id": rid,
                  "old_id": item_id, "support_count": 0, "contradict_count": old_contradict}))
    }

    // ------------------------------------------------------------- lifecycle / forget / consolidate
    pub fn promote_item(&self, item_id: &str, tier: Option<&str>) -> crate::Result<Value> {
        let Some(item) = self.get_item(item_id)? else {
            return err("unknown item");
        };
        let target = match tier {
            Some(t) => Some(t.to_string()),
            None => crate::lifecycle::promotion_target(&item, crate::now_seconds()).map(|s| s.to_string()),
        };
        let Some(target) = target else {
            return Ok(json!({"promoted": false, "reason": "criteria-not-met"}));
        };
        if !matches!(target.as_str(), "raw" | "working" | "short_term" | "episodic" | "semantic" | "procedural" | "long_term") {
            return err(format!("unknown memory_tier: {target}"));
        }
        let prev = item.memory_tier.clone();
        if prev == target { return Ok(json!({"promoted": false, "reason": "already-at-tier"})); }
        let now = crate::now_seconds();
        let _ = self.store.with_conn(|c| {
            c.execute("UPDATE items SET memory_tier=?1 WHERE id=?2", params![target, item_id])?;
            Ok::<(), crate::OuroError>(())
        });
        let _ = self.store.log(now, "lifecycle.promote", Some(item_id), &json!({"from": prev, "to": target}));
        Ok(json!({"promoted": true, "from": prev, "to": target}))
    }

    pub fn dream_surf(&self, window: usize, dry_run: bool, min_cluster: usize) -> crate::Result<Value> {
        let items = self.all_items_full(false);
        let tail: Vec<crate::Item> = items.into_iter()
            .filter(|it| it.tier != "archived")
            .collect::<Vec<_>>().into_iter().rev().take(window).collect::<Vec<_>>().into_iter().rev().collect();
        struct Cl { items: Vec<crate::Item>, grams: HashSet<String> }
        let mut clusters: Vec<Cl> = Vec::new();
        for it in &tail {
            let bg = it.content_bg.clone().unwrap_or_else(|| crate::encode_bigrams(&it.content));
            let grams: HashSet<String> = bg.split('\u{1f}').filter(|g| !g.is_empty()).map(|g| g.to_string()).collect();
            let mut placed = false;
            for c in clusters.iter_mut() {
                let inter = grams.intersection(&c.grams).count();
                let union = if grams.union(&c.grams).count() == 0 { 1 } else { grams.union(&c.grams).count() };
                if inter as f64 / union as f64 >= 0.5 {
                    c.items.push(it.clone());
                    c.grams.extend(grams.iter().cloned());
                    placed = true;
                    break;
                }
            }
            if !placed { clusters.push(Cl { items: vec![it.clone()], grams }); }
        }
        let mut candidates: Vec<Value> = Vec::new();
        for c in &clusters {
            if c.items.len() < min_cluster { continue; }
            let pairs: Vec<(String, f64)> = c.items.iter().map(|it| (it.content.clone(), it.importance)).collect();
            let text = summarize(&pairs, 400).trim().to_string();
            if text.is_empty() { continue; }
            candidates.push(json!({
                "text": text,
                "evidence_ids": c.items.iter().map(|it| it.id.clone()).collect::<Vec<_>>(),
                "cluster_size": c.items.len(),
            }));
        }
        let n_clusters = clusters.len();
        if dry_run {
            return Ok(json!({"dry_run": true, "clusters": n_clusters, "candidates": candidates, "written": []}));
        }
        let mut written: Vec<String> = Vec::new();
        for cand in &candidates {
            let ev_ids: Vec<String> = cand.get("evidence_ids").and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
            let slot = format!("dream:{}", &crate::content_hash(&ev_ids.join(" "))[..24]);
            let exists = self.store.with_conn(|c| {
                Ok(!crate::store::by_slot_items(c, &slot, false, None).is_empty())
            }).unwrap_or(false);
            if exists { continue; }
            let mut o = WriteOpts::default();
            o.structured = Some({
                let mut m = Map::new();
                m.insert("dream".into(), json!(true));
                m.insert("evidence_ids".into(), json!(ev_ids.clone()));
                m
            });
            o.slot = Some(slot);
            o.importance = Some(0.5);
            o.node_type = Some("concept".into());
            o.network = Some("semantic".into());
            o.memory_tier = Some("semantic".into());
            let src = Source::new("consolidation", 0.5);
            let text = cand.get("text").and_then(|v| v.as_str()).unwrap_or("");
            if let Ok(r) = self.write("semantic", text, &src, &o) {
                if let Some(rid) = &r.id {
                    for pid in &ev_ids { let _ = self.link_derived(rid, pid, "consolidates_to"); }
                    written.push(rid.clone());
                }
            }
        }
        Ok(json!({"dry_run": false, "clusters": n_clusters, "candidates": candidates, "written": written}))
    }

    pub fn retention_of_item(&self, item: &crate::Item, now: Option<f64>) -> f64 {
        let current = now.unwrap_or_else(crate::now_seconds);
        let age = current - item.created_at;
        let profile = self.slot_str("retention_model", "exponential");
        retention_for_pub(&item.kind, item.importance, item.decay_rate, age, &profile, item.access_count)
    }

    pub fn retention_breakdown_pub(&self, item: &crate::Item, now: Option<f64>) -> Value {
        let current = now.unwrap_or_else(crate::now_seconds);
        let age = current - item.created_at;
        let profile = self.slot_str("retention_model", "exponential");
        let value = retention_for_pub(&item.kind, item.importance, item.decay_rate, age, &profile, item.access_count);
        let legacy = retention_exp(item.importance, item.decay_rate, age);
        let freq = item.access_count;
        let hl = half_life_hours(item.decay_rate);
        json!({
            "kind": item.kind, "profile": profile,
            "half_life_hours": r4(hl), "half_life_days": r4(hl / 24.0),
            "retention": r6(value), "legacy_exponential": r6(legacy),
            "access_saturation": if freq > 0 { r6(freq as f64 / (1.0 + freq as f64)) } else { 0.0 },
            "age_hours": ((age / 3600.0) * 1000.0).round() / 1000.0,
        })
    }

    pub fn fresh_pub(&self, item: &crate::Item, now: Option<f64>, max_age_days: f64) -> bool {
        let current = now.unwrap_or_else(crate::now_seconds);
        let compiled = item.compiled_at.or(Some(item.created_at));
        match compiled {
            None => false,
            Some(c) => current - c <= max_age_days * 86400.0,
        }
    }

    pub fn restore_item(&self, item_id: &str) -> Value {
        let Some(item) = self.get_item(item_id).map_err(|e| e.to_string()).ok().flatten() else {
            return json!({"restored": false, "reason": "not-found", "id": item_id});
        };
        let now = crate::now_seconds();
        // PORT47 B4 parity：Python restore 写 audit(action=restore)+version；
        // tier 仅 archived->short（非 archived 不强制 short）。
        let ok = self.store.with_conn(|c| {
            Ok(c.execute("UPDATE items SET tier = CASE WHEN tier='archived' THEN 'short' ELSE tier END, archived_at=NULL, valid_to=NULL WHERE id=?1", params![item_id]).unwrap_or(0) > 0)
        }).unwrap_or(false);
        if ok {
            let _ = self.store.with_conn(|c| {
                crate::store::add_version(c, item_id, item.version + 1, Some(&item.content), now, "restore", &[]);
                Ok::<(), crate::OuroError>(())
            });
            let _ = self.store.log(now, "restore", Some(item_id), &json!({"reason": "restore"}));
        }
        json!({"restored": ok, "id": item_id,
               "tier": if item.tier == "archived" { "short".to_string() } else { item.tier.clone() },
               "valid_to": Value::Null})
    }

    pub fn purge_item_surf(&self, item_id: &str, hard: bool, reason: &str) -> Value {
        let Some(item) = self.get_item(item_id).map_err(|e| e.to_string()).ok().flatten() else {
            return json!({"purged": false, "reason": "not-found", "id": item_id});
        };
        let now = crate::now_seconds();
        if !hard {
            let _ = self.store.with_conn(|c| { crate::store::tombstone(c, item_id, Some(&item.hash), now, if reason.is_empty() { "tombstone" } else { reason }, Some(&json!({"tier": item.tier}))); Ok::<(), crate::OuroError>(()) });
            return json!({"purged": false, "tombstoned": true, "id": item_id, "reason": "tombstone-only"});
        }
        if item.tier != "archived" {
            return json!({"purged": false, "reason": "not-archived", "id": item_id});
        }
        self.chain_append(item_id, "purge", Some(&item.hash), Some("memory.purge"),
            Some(&json!({"reason": if reason.is_empty() { "hard-purge" } else { reason }})));
        let _ = self.store.with_conn(|c| { crate::store::tombstone(c, item_id, Some(&item.hash), now, if reason.is_empty() { "hard-purge" } else { reason }, None); Ok::<(), crate::OuroError>(()) });
        self.purge_item(item_id);
        json!({"purged": true, "tombstoned": true, "id": item_id})
    }

    pub fn forget_surf(&self, policy: &str, dry_run: bool) -> crate::Result<Value> {
        let now = crate::now_seconds();
        let mut candidates: Vec<Value> = Vec::new();
        let mut archived: Vec<String> = Vec::new();
        let mut purged: Vec<String> = Vec::new();
        let purge_after = self.slot_f64("purge_after_days", 90.0);
        let protect_singletons = self.slot_bool("protect_singletons", true);
        match policy {
            "retention" => {
                for it in self.all_items_full(false) {
                    let prot = it.protected_pub();
                    if prot != 0 { continue; }
                    if it.tier == "archived" { continue; }
                    if protect_singletons && it.support == 1 { continue; }
                    let age = now - it.created_at;
                    let ret = self.retention_of_item(&it, Some(now));
                    if should_archive_pub(&it.tier, &it.kind, ret, Some(age / 86400.0), purge_after) {
                        candidates.push(json!({"id": it.id, "kind": it.kind, "retention": r5(ret)}));
                        if !dry_run { self.archive_item(&it.id, now); archived.push(it.id.clone()); }
                    }
                }
            }
            "selective" => {
                let cap = self.slot_f64("capacity_ratio", 0.7);
                let rows: Vec<crate::Item> = self.all_items_full(false).into_iter()
                    .filter(|it| it.tier != "archived" && it.kind != "metric" && it.protected_pub() == 0)
                    .filter(|it| !(protect_singletons && it.support == 1 && it.tainted == 0))
                    .collect();
                let scored: Vec<(crate::Item, Value)> = rows.iter().map(|it| (it.clone(), forgetting_score_pub(it, now))).collect();
                let hard_ids: HashSet<String> = scored.iter()
                    .filter(|(_, sc)| sc.get("hard_delete").and_then(|v| v.as_bool()).unwrap_or(false))
                    .map(|(it, _)| it.id.clone()).collect();
                let mut soft: Vec<(String, f64, Value, String)> = scored.iter()
                    .filter(|(_, sc)| !sc.get("hard_delete").and_then(|v| v.as_bool()).unwrap_or(false))
                    .map(|(it, sc)| (it.id.clone(), sc.get("total").and_then(|v| v.as_f64()).unwrap_or(0.0), sc.clone(), it.kind.clone()))
                    .collect();
                soft.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                let keep_n = (scored.len() as f64 * cap) as usize;
                let need = scored.len().saturating_sub(keep_n);
                for (it, sc) in &scored {
                    if hard_ids.contains(&it.id) {
                        let mut c = json!({"id": it.id, "kind": it.kind,
                            "reason": if it.tainted != 0 { "tainted" } else { "low-quality" }});
                        if let (Some(cm), Some(sm)) = (c.as_object_mut(), sc.as_object()) {
                            for (k, v) in sm { cm.insert(k.clone(), v.clone()); }
                        }
                        candidates.push(c);
                        if !dry_run { self.archive_item(&it.id, now); archived.push(it.id.clone()); }
                    }
                }
                let mut already = hard_ids.len();
                for (iid, _, sc, kind) in &soft {
                    if already >= need { break; }
                    let mut c = json!({"id": iid, "kind": kind, "reason": "capacity"});
                    if let (Some(cm), Some(sm)) = (c.as_object_mut(), sc.as_object()) {
                        for (k, v) in sm { cm.insert(k.clone(), v.clone()); }
                    }
                    candidates.push(c);
                    if !dry_run { self.archive_item(iid, now); archived.push(iid.clone()); }
                    already += 1;
                }
            }
            "purge" => {
                let cutoff = now - PURGE_AFTER_DAYS * 86400.0;
                for it in self.all_items_full(false) {
                    if it.protected_pub() != 0 { continue; }
                    if it.tier != "archived" || it.kind == "metric" { continue; }
                    let Some(at) = it.archived_at_pub() else { continue };
                    if at > cutoff { continue; }
                    if it.last_access > at { continue; }
                    candidates.push(json!({"id": it.id, "kind": it.kind,
                        "age_days": ((now - at) / 86400.0 * 10.0).round() / 10.0}));
                    if !dry_run { self.purge_item(&it.id); purged.push(it.id.clone()); }
                }
            }
            other => return err(format!("unknown policy: {other}")),
        }
        let _ = self.store.log(now, "forget", None,
            &json!({"policy": policy, "dry_run": dry_run, "candidates": candidates.len(),
                    "archived": archived, "purged": purged}));
        Ok(json!({"candidates": candidates, "archived": archived, "purged": purged}))
    }

    pub fn consolidate_surf(&self, episode_id: Option<&str>, window: usize, overlap: usize) -> Value {
        let ep = episode_id.unwrap_or("default").to_string();
        let mut items: Vec<crate::Item> = self.all_items_full(false).into_iter()
            .filter(|it| it.kind == "episodic" && it.tier != "archived" && it.protected_pub() == 0)
            .collect();
        items.sort_by(|a, b| a.created_at.partial_cmp(&b.created_at).unwrap_or(std::cmp::Ordering::Equal));
        let protect_singletons = self.slot_bool("protect_singletons", true);
        let now = crate::now_seconds();
        let (mut n_chunks, mut orig_total, mut sum_total, mut key_total, mut key_kept, mut archived) = (0i64, 0i64, 0i64, 0i64, 0i64, 0i64);
        let (mut singleton_kept, mut singleton_total) = (0i64, 0i64);
        let windows = window_chunks(&items, window, overlap, 1);
        for (idx, seg) in windows {
            let start_ts = seg[0].created_at;
            let end_ts = seg[seg.len() - 1].created_at;
            if self.store.with_conn(|c| Ok(crate::store::chunk_exists(c, &ep, start_ts))).unwrap_or(false) { continue; }
            let explicit: HashSet<String> = seg.iter()
                .filter(|it| it.structured.as_ref().and_then(|v| v.get("protected")).and_then(|v| v.as_bool()).unwrap_or(false))
                .map(|it| it.id.clone()).collect();
            let singletons: HashSet<String> = seg.iter()
                .filter(|it| protect_singletons && it.support == 1 && !explicit.contains(&it.id))
                .map(|it| it.id.clone()).collect();
            singleton_total += singletons.len() as i64;
            let summary_items: Vec<crate::Item> = seg.iter().filter(|it| !singletons.contains(&it.id)).cloned().collect();
            if summary_items.is_empty() { singleton_kept += singletons.len() as i64; continue; }
            let orig: i64 = summary_items.iter().map(|it| it.content.chars().count() as i64).sum();
            let pairs: Vec<(String, f64)> = summary_items.iter().map(|it| (it.content.clone(), it.importance)).collect();
            let mut summary = summarize(&pairs, (orig.max(1) / 3) as usize);
            if !explicit.is_empty() {
                let extra = seg.iter().filter(|it| explicit.contains(&it.id)).map(|it| it.content.clone()).collect::<Vec<_>>().join("。");
                if !extra.is_empty() && !summary.contains(&extra) {
                    summary = format!("{}。{}", summary, extra).trim_matches('。').to_string();
                }
            }
            let keys: Vec<&crate::Item> = summary_items.iter().filter(|it| is_key(&it.content)).collect();
            key_total += keys.len() as i64;
            key_kept += keys.iter().filter(|it| summary.contains(&it.content)).count() as i64;
            let imp = summary_items.iter().map(|it| it.importance).fold(0.0f64, f64::max);
            let trust = summary_items.iter().map(|it| it.source_trust).fold(0.0f64, f64::max);
            let decay = summary_items.iter().map(|it| it.decay_rate).fold(f64::INFINITY, f64::min);
            let parents: Vec<String> = seg.iter().map(|it| it.id.clone()).collect();
            let tainted = seg.iter().map(|it| it.tainted).max().unwrap_or(0);
            let min_rank = seg.iter().map(|it| crate::authority_rank(&it.authority)).min().unwrap_or(0);
            let authority = crate::authority_by_rank(min_rank);
            let mut scopes_set: HashSet<String> = seg.iter().map(|it| it.scope.clone()).collect();
            let scope = if scopes_set.len() == 1 { scopes_set.drain().next().unwrap() } else { "mixed".to_string() };
            let raw = seg.iter().map(|it| it.content.clone()).collect::<Vec<_>>().join("\n");
            let cid = format!("C-{}-{}-{}", ep, start_ts as i64, n_chunks);
            let _ = self.store.with_conn(|c| {
                let prov = json!({"kind": "consolidation", "episode": ep, "parents": parents, "singletons": singletons.iter().cloned().collect::<Vec<_>>()});
                crate::store::insert_chunk(c, &cid, &ep, start_ts, end_ts, &summary, imp, trust, decay, "long",
                    &parents, tainted, authority, Some(&prov), Some(&raw), Some(now), None, &scope, summary_items.len() as i64)
                    .map_err(|e| bail(e))?;
                Ok::<(), crate::OuroError>(())
            });
            // derived refs + version
            for pid in &parents { let _ = self.add_ref(&cid, pid, "derived_from"); }
            let _ = self.store.with_conn(|c| { crate::store::add_version(c, &cid, 1, Some(&summary), now, "consolidate", &parents); Ok::<(), crate::OuroError>(()) });
            n_chunks += 1; orig_total += orig; sum_total += summary.chars().count() as i64;
            let purge_after = self.slot_f64("purge_after_days", 90.0);
            for it in &seg {
                if singletons.contains(&it.id) { singleton_kept += 1; continue; }
                if it.tier == "archived" { continue; }
                if explicit.contains(&it.id) { continue; }
                let age = now - it.created_at;
                let ret = self.retention_of_item(it, Some(now));
                if should_archive_pub(&it.tier, &it.kind, ret, Some(age / 86400.0), purge_after) {
                    self.archive_item(&it.id, now); archived += 1;
                }
            }
            let _ = idx;
        }
        let ratio = if n_chunks > 0 { ((orig_total as f64 / sum_total.max(1) as f64) * 1000.0).round() / 1000.0 } else { 1.0 };
        let retention_rate = if key_total > 0 { ((key_kept as f64 / key_total as f64) * 1000.0).round() / 1000.0 } else { 1.0 };
        let singleton_retention = if singleton_total > 0 { ((singleton_kept as f64 / singleton_total as f64) * 1000.0).round() / 1000.0 } else { 1.0 };
        let _ = self.store.log(now, "consolidate", None, &json!({
            "episode": ep, "chunks": n_chunks, "archived": archived,
            "compression_ratio": ratio, "retention": retention_rate,
            "singleton_total": singleton_total, "singleton_kept": singleton_kept,
            "singleton_retention": singleton_retention}));
        json!({"chunks": n_chunks, "compression_ratio": ratio, "retention": retention_rate,
               "archived": archived, "dropped": 0,
               "singleton_total": singleton_total, "singleton_kept": singleton_kept,
               "singleton_retention": singleton_retention})
    }

    pub fn reflect_surf(&self, trigger: &str, context: &Value, episode: Option<&str>) -> Value {
        // PORT47 B5 parity：未知 trigger 必须明确报错（Python raise InvalidPayload），
        // 不得静默生成文本。合法 trigger 走四模板（episode_end/consecutive_failures/
        // memory_conflict/network_synthesis），缺参时模板块以字面占位（Python str.format
        // 缺参亦报错 —— 此处缺参回落字面，与下层 write 失败同口径返回 error 形状）。
        const TRIGGERS: &[&str] = &["episode_end", "consecutive_failures", "memory_conflict", "network_synthesis"];
        let ep = episode.map(|s| s.to_string()).unwrap_or_else(|| {
            context.get("episode").and_then(|v| v.as_str()).unwrap_or("default").to_string()
        });
        if !TRIGGERS.contains(&trigger) {
            return json!({"status": "error", "error": format!("invalid payload: unknown trigger: {trigger}"), "id": Value::Null, "parents": [], "episode": ep});
        }
        let findings = context.get("findings").and_then(|v| v.as_str()).unwrap_or("");
        let n = context.get("n").and_then(|v| v.as_i64()).unwrap_or(0);
        let budget = 5i64;
        let count = self.store.with_conn(|c| Ok(crate::store::reflect_count(c, &ep))).unwrap_or(0);
        if count >= budget {
            return json!({"status": "budget_exceeded", "id": Value::Null, "parents": [], "episode": ep});
        }
        let text = match trigger {
            "episode_end" => format!("第 {ep} 轮结束：完成 {}，未完成 {}", context.get("done").and_then(|v| v.as_str()).unwrap_or(""), context.get("todo").and_then(|v| v.as_str()).unwrap_or("")),
            "consecutive_failures" => format!("连续 {n} 次失败：{}，下一步应 {}", context.get("cause").and_then(|v| v.as_str()).unwrap_or(""), context.get("next").and_then(|v| v.as_str()).unwrap_or("")),
            "memory_conflict" => format!("记忆冲突：{} 与 {} 矛盾，暂按 {} 处理", context.get("a").and_then(|v| v.as_str()).unwrap_or(""), context.get("b").and_then(|v| v.as_str()).unwrap_or(""), context.get("prefer").and_then(|v| v.as_str()).unwrap_or("")),
            _ => format!("跨网反思[{}]：{}（证据 {n} 条）", context.get("query").and_then(|v| v.as_str()).unwrap_or(""), findings),
        };
        let ev: Vec<String> = context.get("evidence_ids").and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
        let mut src = Source::new("reflection", 0.8);
        src.parents = ev.clone();
        src.ref_ = Some("reflect".to_string());
        let mut o = WriteOpts::default();
        o.refs = if ev.is_empty() { None } else { Some(ev.clone()) };
        o.structured = Some({
            let mut m = Map::new();
            m.insert("episode".into(), json!(ep));
            m.insert("trigger".into(), json!(trigger));
            m.insert("evidence_ids".into(), json!(ev.clone()));
            m.insert("findings".into(), json!(findings));
            m
        });
        match self.write("reflective", &text, &src, &o) {
            Ok(r) => {
                if let Some(rid) = &r.id {
                    for pid in &ev { let _ = self.add_ref(rid, pid, "reflects_on"); }
                }
                json!({"status": r.status, "id": r.id, "parents": ev, "episode": ep})
            }
            Err(e) => json!({"status": "error", "error": e.to_string(), "id": Value::Null, "parents": [], "episode": ep}),
        }
    }

    // ------------------------------------------------------------- jobs / series / metrics
    pub fn jobs_enqueue_surf(&self, kind: &str, payload: Option<&Value>) -> Value {
        self.store.with_conn(|c| {
            let clock = || crate::now_seconds();
            crate::jobs::JobQueue::new(c, &clock).enqueue(kind, payload, None, 100, None, 3).map_err(|e| bail(e))
        }).unwrap_or(json!({"status": "error"}))
    }

    pub fn jobs_stats_surf(&self) -> Value {
        self.store.with_conn(|c| {
            let clock = || crate::now_seconds();
            Ok(crate::jobs::JobQueue::new(c, &clock).stats())
        }).unwrap_or(json!({}))
    }

    pub fn jobs_list_surf(&self, status: Option<&str>, limit: usize) -> Vec<Value> {
        self.store.with_conn(|c| {
            let clock = || crate::now_seconds();
            Ok(crate::jobs::JobQueue::new(c, &clock).list(status, limit))
        }).unwrap_or_default()
    }

    pub fn jobs_pump_surf(&self, budget_ms: i64, max_jobs: usize) -> Value {
        if !self.slot_bool("jobs_enabled", false) {
            return json!({"skipped": true, "reason": "jobs-disabled"});
        }
        let start = std::time::Instant::now();
        let (mut done, mut failed) = (0i64, 0i64);
        for _ in 0..max_jobs {
            if start.elapsed().as_millis() as i64 >= budget_ms { break; }
            let job = self.store.with_conn(|c| {
                let clock = || crate::now_seconds();
                Ok(crate::jobs::JobQueue::new(c, &clock).claim(300.0))
            }).ok().flatten();
            let Some(job) = job else { break };
            let jid: String = job.get("id").map(|v| if let Some(n) = v.as_i64() { n.to_string() } else { v.as_str().unwrap_or("").to_string() }).unwrap_or_default();
            let kind = job.get("kind").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let payload = job.get("payload").cloned().unwrap_or(json!({}));
            let res: crate::Result<Value> = (|| {
                match kind.as_str() {
                    "classify_skill" => {
                        let iid = payload.get("item_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                        let Some(it) = self.get_item(&iid)? else {
                            return Err(bail(format!("unknown item: {iid}")));
                        };
                        let st = it.structured.as_ref().and_then(|v| v.as_object()).cloned().unwrap_or_default();
                        let sk = crate::classify_skill_kind(&it.content, &st);
                        let _ = self.store.with_conn(|c| {
                            c.execute("UPDATE items SET skill_kind=?1 WHERE id=?2", params![sk, iid])?;
                            Ok::<(), crate::OuroError>(())
                        });
                        Ok(json!({"skill_kind": sk}))
                    }
                    "rebuild_fts" => {
                        let _ = self.store.with_conn(|c| { crate::fts::ensure_fts(c); Ok::<(), crate::OuroError>(()) });
                        Ok(json!({"ok": true}))
                    }
                    "consolidate" => {
                        let ep = payload.get("episode").and_then(|v| v.as_str()).unwrap_or("default").to_string();
                        let _ = self.consolidate_surf(Some(&ep), 20, 4);
                        Ok(json!({"ok": true}))
                    }
                    "dedupe" => Ok(json!({"deduped": 0})),
                    "extract_turn" => {
                        let res = crate::intelligence::ingest::run_extract_job(self, &payload);
                        if res.get("ingest_status").and_then(|v| v.as_str()) == Some("failed") {
                            return Err(bail(res.get("error").and_then(|v| v.as_str()).unwrap_or("extract-failed")));
                        }
                        Ok(res)
                    }
                    "schema_link_turn" => Ok(crate::intelligence::schema_links::run_schema_link_job(self, &payload)),
                    "schema_update_turn" => Ok(crate::intelligence::schema_update::run_schema_update_job(self, &payload)),
                    "embed_item" => {
                        let ids: Vec<String> = payload.get("item_ids").and_then(|v| v.as_array())
                            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
                        Ok(crate::intelligence::index_items(self, &ids, None))
                    }
                    "rebuild_page" => Ok(crate::intelligence::rebuild_page(self, payload.get("page_type").and_then(|v| v.as_str()).unwrap_or("topic_summary"), payload.get("topic").and_then(|v| v.as_str()).unwrap_or(""), payload.get("evidence_ids").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect::<Vec<_>>()).as_deref())),
                    _ => Err(bail(format!("unknown job kind: {kind}"))),
                }
            })();
            match res {
                Ok(v) => {
                    let _ = self.store.with_conn(|c| {
                        let clock = || crate::now_seconds();
                        Ok(crate::jobs::JobQueue::new(c, &clock).finish(&jid, Some(&v)))
                    });
                    done += 1;
                }
                Err(e) => {
                    let _ = self.store.with_conn(|c| {
                        let clock = || crate::now_seconds();
                        let _ = crate::jobs::JobQueue::new(c, &clock).fail(&jid, &e.to_string());
                        Ok::<(), crate::OuroError>(())
                    });
                    failed += 1;
                }
            }
        }
        json!({"done": done, "failed": failed})
    }

    pub fn series_surf(&self, metric: &str, from_tick: usize, to_tick: Option<usize>) -> Vec<Value> {
        let rows = self.store.with_conn(|c| Ok(crate::store::metrics(c, metric))).unwrap_or_default();
        let vals: Vec<Value> = rows.iter().map(|it| json!({
            "id": it.id, "metric": it.structured.as_ref().and_then(|v| v.get("metric")).cloned().unwrap_or(Value::Null),
            "value": it.structured.as_ref().and_then(|v| v.get("value")).cloned().unwrap_or(Value::Null),
            "ts": it.created_at,
        })).collect();
        match to_tick {
            Some(t) => vals[from_tick.min(vals.len())..t.min(vals.len())].to_vec(),
            None => vals[from_tick.min(vals.len())..].to_vec(),
        }
    }

    pub fn metric_names_surf(&self, prefix: &str) -> Vec<String> {
        self.store.with_conn(|c| Ok(crate::store::metric_names(c, prefix))).unwrap_or_default()
    }

    // ------------------------------------------------------------- introspection
    pub fn stats_surf(&self) -> Value {
        let rows = self.all_items_full(false);
        let mut by_kind: BTreeMap<String, i64> = BTreeMap::new();
        let mut by_tier: BTreeMap<String, i64> = BTreeMap::new();
        let mut by_source: BTreeMap<String, i64> = BTreeMap::new();
        let raw_types: HashSet<&str> = ["interaction", "user_message", "operator", "maintainer"].into_iter().collect();
        let (mut raw, mut derived) = (0i64, 0i64);
        for it in &rows {
            *by_kind.entry(it.kind.clone()).or_insert(0) += 1;
            *by_tier.entry(it.tier.clone()).or_insert(0) += 1;
            *by_source.entry(it.source_type.clone()).or_insert(0) += 1;
            if raw_types.contains(it.source_type.as_str()) { raw += 1; } else { derived += 1; }
        }
        let total = rows.len() as i64;
        let ws = self.write_stats_surf(24);
        json!({
            "count": total, "by_kind": by_kind, "by_tier": by_tier, "by_source_type": by_source,
            "raw_count": raw, "derived_count": derived,
            "derived_ratio": if total > 0 { Value::from(derived as f64 / total as f64) } else { Value::Null },
            "writes_24h": ws.get("writes_24h").cloned().unwrap_or(json!(0)),
            "merges_24h": ws.get("merges_24h").cloned().unwrap_or(json!(0)),
            "gate_accept": ws.get("gate_accept").cloned().unwrap_or(json!(0)),
            "gate_reject": ws.get("gate_reject").cloned().unwrap_or(json!(0)),
            "retrieval": self.retrieval_stats_surf(None, None),
        })
    }

    pub fn update_item_surf(&self, item_id: &str, content: &str, source: &Source, importance: Option<f64>) -> crate::Result<Value> {
        // PORT47 B4 parity：Python 语义 = invalidate 旧条 + write 新版（新 id）+
        // structured.supersedes + supersedes 边，返回 {updated, old_id, id, status}。
        // 旧 Rust 原地更新会破坏版本链可查询性（历史行不可见），弃之。
        let Some(old) = self.get_item(item_id)? else {
            return err("unknown item");
        };
        if old.protected != 0 {
            return err("protected item: use revise_identity()");
        }
        if content.trim().is_empty() {
            return err("content is empty");
        }
        let now = crate::now_seconds();
        let _ = self.invalidate(item_id, "update");
        let mut st: Map<String, Value> = old.structured.clone()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        st.insert("supersedes".into(), json!(item_id));
        let mut o = crate::WriteOpts::default();
        o.importance = Some(importance.unwrap_or(old.importance));
        o.structured = Some(st);
        o.slot = old.slot.clone();
        o.scope = if old.scope.is_empty() { None } else { Some(old.scope.clone()) };
        o.node_type = Some(old.node_type.clone());
        o.memory_type = Some(old.memory_type.clone());
        o.network = Some(old.network.clone());
        o.memory_tier = Some(old.memory_tier.clone());
        let kind = if old.kind.is_empty() { "semantic" } else { &old.kind };
        let r = self.write(kind, content, source, &o)?;
        let new_id = r.id.clone().unwrap_or_default();
        let _ = self.link_derived(&new_id, item_id, "supersedes");
        Ok(json!({"updated": true, "old_id": item_id, "id": new_id, "status": r.status}))
    }

    pub fn delete_item_surf(&self, item_id: &str, reason: &str) -> crate::Result<Value> {
        // PORT47 B4 parity：Python 返回形状 {deleted, id, reason}；不存在/受保护
        // 不抛错（返回 deleted=false+reason），仅真实删除才写 audit。
        let Some(old) = self.get_item(item_id)? else {
            return Ok(json!({"deleted": false, "reason": "not-found", "id": item_id}));
        };
        if old.protected != 0 {
            return Ok(json!({"deleted": false, "reason": "protected", "id": item_id}));
        }
        let now = crate::now_seconds();
        let ok = self.invalidate(item_id, reason)?;
        let _ = self.store.log(now, "item.delete", Some(item_id), &json!({"reason": reason, "by": "api"}));
        Ok(json!({"deleted": ok, "id": item_id, "reason": "soft-delete"}))
    }

    pub fn schema_info_surf(&self) -> Value {
        let tables = self.store.with_conn(|c| {
            let mut stmt = c.prepare("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")?;
            let mut rows = stmt.query([])?;
            let mut names = Vec::new();
            while let Some(r) = rows.next()? { names.push(r.get::<_, String>(0)?); }
            drop(rows); drop(stmt);
            let mut tables = Vec::new();
            for name in &names {
                let mut p = c.prepare(&format!("PRAGMA table_info({name})"))?;
                let mut pr = p.query([])?;
                let cols: Vec<Value> = {
                    let mut v = Vec::new();
                    while let Some(r) = pr.next()? {
                        v.push(json!({"cid": r.get::<_, i64>(0)?, "name": r.get::<_, String>(1)?,
                                      "type": r.get::<_, String>(2)?, "notnull": r.get::<_, i64>(3)?,
                                      "dflt_value": r.get::<_, String>(4)?, "pk": r.get::<_, i64>(5)?}));
                    }
                    v
                };
                let n: i64 = c.query_row(&format!("SELECT COUNT(*) FROM {name}"), [], |r| r.get(0)).unwrap_or(0);
                tables.push(json!({"name": name, "rows": n, "columns": cols}));
            }
            Ok::<Vec<Value>, crate::OuroError>(tables)
        }).unwrap_or_default();
        json!({"schema_version": "E5", "tables": tables, "scopes": self.scopes_surf()})
    }

    pub fn list_items_surf(&self, scope: Option<&str>, limit: Option<usize>, exclude_archived: bool) -> Vec<Value> {
        let now = crate::now_seconds();
        let mut rows: Vec<crate::Item> = self.store.with_conn(|c| {
            crate::store::all_items_filtered(c, false, exclude_archived, Some(now), false, None)
                .map_err(|e| bail(e))
        }).unwrap_or_default();
        if let Some(sc) = scope { rows.retain(|r| r.scope == sc); }
        if let Some(l) = limit { rows.truncate(l); }
        rows.iter().map(|it| serde_json::to_value(it).unwrap_or(json!({}))).collect()
    }

    pub fn find_by_content(&self, content: &str, scope: Option<&str>) -> Option<crate::Item> {
        let digest = crate::content_hash(content);
        let row = self.store.with_conn(|c| {
            let mut stmt = c.prepare("SELECT * FROM items WHERE hash=?1")?;
            let item = stmt.query_row(params![digest], |r| crate::row_to_item_pub(r).map_err(|e| rusqlite::Error::InvalidColumnIndex(0))).optional()?;
            Ok::<Option<crate::Item>, crate::OuroError>(item)
        }).ok().flatten()?;
        if let Some(sc) = scope { if row.scope != sc { return None; } }
        Some(row)
    }

    pub fn record_effect_surf(
        &self, name: &str, effect: Option<f64>, pair_id: Option<&str>,
        execution_mode: &str, effect_status: Option<&str>, outcome: Option<f64>, detail: Option<&Value>,
    ) -> crate::Result<Value> {
        self.store.with_conn(|c| {
            let clock = || crate::now_seconds();
            crate::effects::EffectLedger::new(c, &clock)
                .record(name, effect, pair_id, execution_mode, effect_status, outcome, detail)
                .map_err(|e| bail(e))
        })
    }

    pub fn record_effect(
        &self, name: &str, effect: Option<f64>, pair_id: Option<&str>,
        execution_mode: &str, effect_status: Option<&str>, outcome: Option<f64>, detail: Option<&Value>,
    ) -> crate::Result<Value> {
        self.record_effect_surf(name, effect, pair_id, execution_mode, effect_status, outcome, detail)
    }

    pub fn effects_surf(&self, name: Option<&str>, pair_id: Option<&str>, limit: usize) -> Vec<Value> {
        self.store.with_conn(|c| {
            let clock = || crate::now_seconds();
            Ok(crate::effects::EffectLedger::new(c, &clock).entries(name, pair_id, limit))
        }).unwrap_or_default()
    }

    pub fn effect_summary_surf(&self, name: Option<&str>) -> Vec<Value> {
        self.store.with_conn(|c| {
            let clock = || crate::now_seconds();
            Ok(crate::effects::EffectLedger::new(c, &clock).summary(name))
        }).unwrap_or_default()
    }

    pub fn provenance_chain_surf(&self, memory_id: Option<&str>, limit: usize) -> Vec<Value> {
        self.store.with_conn(|c| {
            Ok(crate::provenance::ProvenanceLedger::new(c).entries(memory_id, Some(limit)))
        }).unwrap_or_default()
    }

    pub fn verify_provenance_surf(&self, memory_id: Option<&str>) -> Value {
        self.store.with_conn(|c| {
            Ok(crate::provenance::ProvenanceLedger::new(c).verify(memory_id))
        }).unwrap_or(json!({"valid": false}))
    }

    pub fn audit_surf(&self, since_ts: f64) -> Vec<Value> {
        self.store.with_conn(|c| Ok(crate::store::audit_since(c, since_ts))).unwrap_or_default()
    }

    pub fn dev_items_surf(&self) -> Vec<crate::Item> {
        self.store.with_conn(|c| Ok(crate::store::by_split_items(c, "dev"))).unwrap_or_default()
    }
    pub fn heldout_items_surf(&self) -> Vec<crate::Item> {
        self.store.with_conn(|c| Ok(crate::store::by_split_items(c, "heldout"))).unwrap_or_default()
    }
    pub fn val_items_surf(&self) -> Vec<crate::Item> {
        self.store.with_conn(|c| Ok(crate::store::by_split_items(c, "val"))).unwrap_or_default()
    }
    pub fn items_by_split_surf(&self, split: &str) -> Vec<crate::Item> {
        self.store.with_conn(|c| Ok(crate::store::by_split_items(c, split))).unwrap_or_default()
    }

    pub fn decay_profiles_surf(&self) -> Vec<String> {
        vec!["kind-layered".into(), "flat".into(), "none".into()]
    }

    pub fn decay_rate_for_surf(&self, kind: &str, profile: Option<&str>) -> f64 {
        crate::decay_rate_for(kind, profile.unwrap_or("kind-layered"))
    }

    pub fn should_archive_now_pub(&self, tier: &str, kind: &str, retention: f64, age_days: Option<f64>) -> bool {
        let purge_after = self.slot_f64("purge_after_days", 90.0);
        should_archive_pub(tier, kind, retention, age_days, purge_after)
    }

    pub fn config_view_surf(&self) -> Value {
        json!({"slots": self.config.map.iter().map(|(k, v)| (k.clone(), v.clone())).collect::<Map<_, _>>()})
    }

    pub fn link_derived(&self, child_id: &str, child_parent: &str, relation: &str) -> Value {
        let _ = self.add_ref(child_id, child_parent, relation);
        let _ = self.store.log(crate::now_seconds(), "link", Some(child_id),
            &json!({"to": child_parent, "relation": relation}));
        json!({"from": child_id, "to": child_parent, "relation": relation})
    }

    pub fn chunks_surf(&self) -> Vec<Value> {
        self.store.with_conn(|c| {
            Ok(crate::store::all_chunks(c, None, true, None).into_iter().map(|it| serde_json::to_value(&it).unwrap_or(json!({}))).collect::<Vec<Value>>())
        }).unwrap_or_default()
    }

    pub fn open_chunk_surf(&self, chunk_id: &str) -> Value {
        let ch = self.store.with_conn(|c| Ok(crate::store::get_chunk(c, chunk_id))).unwrap_or(None);
        let Some(ch) = ch else {
            return json!({"chunk": Value::Null, "parents": [], "items": [], "reason": "not-found"});
        };
        let items: Vec<Value> = ch.parents.iter()
            .filter_map(|pid| self.get_item(pid).ok().flatten())
            .map(|it| serde_json::to_value(&it).unwrap_or(json!({})))
            .collect();
        json!({
            "chunk": {"id": ch.id, "summary": ch.summary, "raw": ch.raw, "parents": ch.parents,
                      "valid_from": ch.valid_from, "authority": ch.authority, "tainted": ch.tainted},
            "parents": ch.parents, "items": items, "level": "chunk",
        })
    }

    pub fn query_diverse_surf(&self, q: &str, k: usize, opts: &QueryOpts) -> crate::Result<Vec<crate::Hit>> {
        let mut o = opts.clone();
        o.diversity = true;
        Ok(self.query(q, k, &o)?)
    }

    pub fn query_zones_surf(&self, q: &str, k: usize, opts: &QueryOpts) -> Value {
        let mut o = opts.clone();
        o.return_meta = true;
        let res = match self.query_full(q, k, &o) {
            Ok(v) => v,
            Err(_) => return json!({"hits": [], "negative_evidence": [], "vetoed": [], "quarantine": [], "query_id": Value::Null, "plan": Value::Null}),
        };
        let get = |key: &str| res.get(key).cloned().unwrap_or(json!([]));
        let hits_all: Vec<Value> = res.get("hits").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let neg_ids: HashSet<String> = hits_all.iter()
            .filter(|h| h.get("item").and_then(|it| it.get("negative")).and_then(|v| v.as_i64()).unwrap_or(0) != 0
                || h.get("item").and_then(|it| it.get("polarity")).and_then(|v| v.as_i64()).unwrap_or(0) == -1)
            .filter_map(|h| h.get("item").and_then(|it| it.get("id")).and_then(|v| v.as_str()).map(|s| s.to_string()))
            .collect();
        let hits: Vec<Value> = hits_all.into_iter().filter(|h| {
            let id = h.get("item").and_then(|it| it.get("id")).and_then(|v| v.as_str()).unwrap_or("");
            !neg_ids.contains(id)
        }).collect();
        json!({
            "hits": hits, "negative_evidence": get("negative_evidence"),
            "vetoed": get("vetoed"), "quarantine": get("quarantine"),
            "query_id": res.get("query_id").cloned().unwrap_or(Value::Null),
            "plan": res.get("plan").cloned().unwrap_or(Value::Null),
        })
    }

    pub fn assemble_context_surf(&self, q: &str, budget_tokens: usize, attribute: bool, k: usize, opts: &QueryOpts) -> Value {
        let mut o = opts.clone();
        o.return_meta = true;
        if o.track.is_none() { o.track = Some(false); }
        let res = self.query_full(q, k, &o).unwrap_or(json!({}));
        let hits_all: Vec<Value> = res.get("hits").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let mut candidates = hits_all;
        candidates.sort_by(|a, b| {
            let ia = a.get("item").and_then(|it| it.get("id")).and_then(|v| v.as_str()).unwrap_or("");
            let ib = b.get("item").and_then(|it| it.get("id")).and_then(|v| v.as_str()).unwrap_or("");
            ia.cmp(ib)
        });
        let is_chunk = |h: &Value| h.get("item").and_then(|it| it.get("kind")).and_then(|v| v.as_str()) == Some("chunk");
        let mut chunks: Vec<Value> = Vec::new();
        let mut items: Vec<Value> = Vec::new();
        for h in candidates { if is_chunk(&h) { chunks.push(h); } else { items.push(h); } }
        let mut chosen: Vec<Value> = Vec::new();
        let (mut used, mut dropped) = (0i64, 0i64);
        for h in chunks.iter().chain(items.iter()) {
            let content = h.get("item").and_then(|it| it.get("content")).and_then(|v| v.as_str()).unwrap_or("");
            let cost = ((content.chars().count() / 2).max(1)) as i64;
            if (used + cost) as usize > budget_tokens { dropped += 1; continue; }
            chosen.push(h.clone());
            used += cost;
        }
        chosen.sort_by(|a, b| {
            let ga = if is_chunk(a) { 0 } else { 1 };
            let gb = if is_chunk(b) { 0 } else { 1 };
            ga.cmp(&gb).then_with(|| {
                let ia = a.get("item").and_then(|it| it.get("id")).and_then(|v| v.as_str()).unwrap_or("");
                let ib = b.get("item").and_then(|it| it.get("id")).and_then(|v| v.as_str()).unwrap_or("");
                ia.cmp(ib)
            })
        });
        let used_ids: Vec<String> = chosen.iter()
            .filter_map(|h| h.get("item").and_then(|it| it.get("id")).and_then(|v| v.as_str()).map(|s| s.to_string()))
            .collect();
        if attribute {
            if let Some(qid) = res.get("query_id").and_then(|v| v.as_str()) {
                let _ = self.ledger_attribute(qid, &used_ids);
            }
        }
        let lines: Vec<String> = chosen.iter().map(|h| {
            let kind = h.get("item").and_then(|it| it.get("kind")).and_then(|v| v.as_str()).unwrap_or("");
            let id = h.get("item").and_then(|it| it.get("id")).and_then(|v| v.as_str()).unwrap_or("");
            let content = h.get("item").and_then(|it| it.get("content")).and_then(|v| v.as_str()).unwrap_or("");
            format!("[{}:{}] {}", kind, id, content)
        }).collect();
        let text = lines.join("\n");
        let ctx_key = &crate::sha256_hex(&text)[..16.min(text.len())].to_string();
        json!({
            "text": text, "ids": used_ids, "token_estimate": used, "dropped": dropped,
            "context_key": ctx_key,
            "query_id": res.get("query_id").cloned().unwrap_or(Value::Null),
            "recall_id": res.get("recall_id").cloned().or_else(|| res.get("query_id").cloned()).unwrap_or(Value::Null),
            "used_ids": used_ids,
        })
    }

    pub fn provenance_path_surf(&self, from_id: &str, to_id: &str, max_hops: usize, ts: Option<f64>) -> Vec<Value> {
        let t = ts.unwrap_or_else(crate::now_seconds);
        let mut frontier: Vec<(String, Vec<Value>)> = vec![(from_id.to_string(), Vec::new())];
        let mut seen: HashSet<String> = HashSet::new();
        seen.insert(from_id.to_string());
        for _hop in 0..max_hops {
            let mut nxt = Vec::new();
            for (node, path) in frontier {
                for (f, tt, rel, _w) in self.refs_of(&node).unwrap_or_default() {
                    if f != node { continue; }
                    let mut step = path.clone();
                    step.push(json!({"from": f, "to": tt, "relation": rel}));
                    if tt == to_id { return step; }
                    if seen.insert(tt.clone()) { nxt.push((tt, step)); }
                }
            }
            frontier = nxt;
            if frontier.is_empty() { break; }
        }
        let _ = t;
        Vec::new()
    }

    pub fn query_fused_surf(&self, q: &str, channels: &[&str], k: usize, opts: &QueryOpts) -> crate::Result<Vec<crate::Hit>> {
        let mut rankings: Vec<Vec<String>> = Vec::new();
        let mut by_id: BTreeMap<String, crate::Hit> = BTreeMap::new();
        for level in channels {
            let mut o = opts.clone();
            o.levels = Some(vec![level.to_string()]);
            o.track = Some(false);
            o.record_event = Some(false);
            o.return_meta = false;
            let res = self.query_full(q, k.max(32), &o).map_err(|e| crate::OuroError::InvalidPayload(e))?;
            let arr = res.as_array().cloned().unwrap_or_default();
            let mut ids = Vec::new();
            for h in &arr {
                let hit: crate::Hit = serde_json::from_value(h.clone()).unwrap_or(crate::Hit { item: self.get_item("").ok().flatten().unwrap_or(crate::Item { id: String::new(), kind: String::new(), content: String::new(), structured: None, source_type: String::new(), source_ref: None, source_trust: 0.5, authority: "unknown".into(), provenance: None, tainted: 0, tier: "short".into(), importance: 0.5, importance_llm: None, confidence: 0.5, created_at: 0.0, last_access: 0.0, access_count: 0, decay_rate: 0.001, negative: false, hash: String::new(), compiled_at: None, split: "dev".into(), valid_from: None, valid_to: None, depth: None, slot: None, polarity: 0, scope: "default".into(), support: 0, version: 0, node_type: "concept".into(), memory_type: "normal".into(), network: "semantic".into(), memory_tier: "long_term".into(), skill_kind: None, content_bg: None, schema_unit: Some(0), protected: 0, archived_at: None, source_channel: None, gate_status: None, m_source: None }), score: 0.0, breakdown: Default::default() });
                ids.push(hit.item.id.clone());
                by_id.entry(hit.item.id.clone()).or_insert_with(|| {
                    let mut hh = hit.clone();
                    hh.breakdown.insert("fusion".into(), json!("rrf"));
                    hh.breakdown.insert("channels".into(), json!(channels));
                    hh
                });
            }
            rankings.push(ids);
        }
        let fused = crate::retrieval::rrf_fuse(&rankings, 60.0, None);
        let mut out: Vec<crate::Hit> = Vec::new();
        for (iid, score) in &fused {
            if let Some(h) = by_id.get(iid) {
                let mut hh = h.clone();
                hh.score = (score * 1000000.0).round() / 1000000.0;
                out.push(hh);
            }
        }
        out.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal).then(a.item.id.cmp(&b.item.id)));
        out.truncate(k);
        // record event (best-effort, Python _record_event parity)
        if self.slot_bool("recall_events", true) {
            let mut o2 = opts.clone();
            o2.return_meta = true;
            let _ = self.ledger_record(&crate::LedgerRecord {
                recall_id: crate::new_public_id("Q", crate::now_seconds()),
                ts: crate::now_seconds(), query: q.to_string(), mode: "fused".into(),
                scope: o2.scope.clone(), k: k as i64,
                selected_ids: out.iter().map(|h| h.item.id.clone()).collect(),
                scores: out.iter().map(|h| (h.score * 1e6).round() / 1e6).collect(),
                used_ids: None, zero_result: out.is_empty(), budget_used: None, dropped: 0,
                route_stats: None, parent_id: None,
                policy_id: Some(self.policy_snapshot("fused")),
            });
        }
        Ok(out)
    }
}

impl crate::Item {
    pub fn protected_pub(&self) -> i64 { self.protected }
    pub fn archived_at_pub(&self) -> Option<f64> { self.archived_at }
}
