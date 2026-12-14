//! E5: JSONL / Markdown export. Read-only (Python export.py).

use crate::Item;

fn rows(items: &[Item], scope: Option<&str>, limit: Option<usize>) -> Vec<Item> {
    let mut out: Vec<Item> = items.iter()
        .filter(|it| scope.map(|s| it.scope == s).unwrap_or(true))
        .cloned().collect();
    if let Some(l) = limit { out.truncate(l); }
    out
}

pub fn export_jsonl(items: &[Item], scope: Option<&str>, limit: Option<usize>, redact: bool) -> String {
    let mut lines = Vec::new();
    for it in rows(items, scope, limit) {
        let content = if redact { crate::redact::redact(&it.content) } else { it.content.clone() };
        let structured = it.structured.clone().unwrap_or(serde_json::Value::Object(Default::default()));
        let rec = serde_json::json!({
            "id": it.id, "kind": it.kind, "content": content,
            "scope": it.scope, "importance": it.importance,
            "created_at": it.created_at, "valid_to": it.valid_to,
            "structured": structured,
        });
        lines.push(serde_json::to_string(&rec).unwrap());
    }
    if lines.is_empty() { String::new() } else { format!("{}\n", lines.join("\n")) }
}

pub fn export_markdown(items: &[Item], scope: Option<&str>, limit: Option<usize>, redact: bool, title: &str) -> String {
    let mut lines = vec![format!("# {title}"), String::new()];
    let mut groups: std::collections::BTreeMap<String, Vec<Item>> = Default::default();
    for it in rows(items, scope, limit) {
        groups.entry(it.scope.clone()).or_default().push(it);
    }
    for (sc, mut members) in groups {
        lines.push(format!("## scope: {sc}"));
        lines.push(String::new());
        members.sort_by(|a, b| a.id.cmp(&b.id));
        for it in members {
            let content = if redact { crate::redact::redact(&it.content) } else { it.content.clone() };
            lines.push(format!("- **{}** `{}` — {}", it.kind, it.id, content));
        }
        lines.push(String::new());
    }
    let mut text = lines.join("\n");
    while text.ends_with('\n') { text.pop(); }
    text.push('\n');
    text
}

pub fn write_export(
    items: &[Item], path: &str, fmt: &str,
    scope: Option<&str>, limit: Option<usize>, redact: bool,
) -> Result<serde_json::Value, String> {
    if !matches!(fmt, "jsonl" | "markdown" | "md") {
        return Err(format!("unknown export format: {fmt}"));
    }
    let is_md = matches!(fmt, "markdown" | "md");
    let text = if is_md {
        export_markdown(items, scope, limit, redact, "Ouroboros Mem")
    } else {
        export_jsonl(items, scope, limit, redact)
    };
    std::fs::write(path, &text).map_err(|e| e.to_string())?;
    Ok(serde_json::json!({
        "path": path,
        "format": if is_md { "markdown" } else { "jsonl" },
        "bytes": text.len(),
    }))
}
