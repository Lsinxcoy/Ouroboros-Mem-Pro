//! E5: conservative secret/PII scanning and redaction. Mirrors Python redact.py
//! patterns (private keys, api keys, AWS keys, emails, CN mobile numbers).

use std::sync::OnceLock;

struct Pats {
    private_key: regex::Regex,
    api_key: regex::Regex,
    aws_key: regex::Regex,
    email: regex::Regex,
    phone: regex::Regex,
}

fn pats() -> &'static Pats {
    static P: OnceLock<Pats> = OnceLock::new();
    P.get_or_init(|| Pats {
        private_key: regex::Regex::new(
            r"(?s)-----BEGIN (?:RSA|OPENSSH|EC|DSA) PRIVATE KEY-----.*?-----END (?:RSA|OPENSSH|EC|DSA) PRIVATE KEY-----",
        ).unwrap(),
        api_key: regex::Regex::new(r"(?:sk[-_]|gh[pousr]_)[A-Za-z0-9]{16,}").unwrap(),
        aws_key: regex::Regex::new(r"AKIA[0-9A-Z]{16}").unwrap(),
        email: regex::Regex::new(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}").unwrap(),
        phone: regex::Regex::new(r"1[3-9]\d{9}").unwrap(),
    })
}

pub struct Finding {
    pub kind: String,
    pub start: usize,
    pub end: usize,
    pub preview: String,
}

/// Scan without echoing the secret; preview is masked (first 4 chars + ellipsis).
pub fn scan(text: &str) -> Vec<Finding> {
    let p = pats();
    let mut out = Vec::new();
    for (kind, rx) in [
        ("private_key", &p.private_key),
        ("api_key", &p.api_key),
        ("aws_key", &p.aws_key),
        ("email", &p.email),
        ("phone_cn", &p.phone),
    ] {
        for m in rx.find_iter(text) {
            let raw = m.as_str();
            let preview = if raw.chars().count() > 4 {
                format!("{}\u{2026}", raw.chars().take(4).collect::<String>())
            } else {
                "\u{2026}".to_string()
            };
            out.push(Finding { kind: kind.to_string(), start: m.start(), end: m.end(), preview });
        }
    }
    out.sort_by(|a, b| (a.start, a.end).cmp(&(b.start, b.end)));
    out
}

pub fn redact(text: &str) -> String {
    let p = pats();
    let mut s = p.private_key.replace_all(text, "[REDACTED:private_key]").to_string();
    s = p.api_key.replace_all(&s, "[REDACTED:api_key]").to_string();
    s = p.aws_key.replace_all(&s, "[REDACTED:aws_key]").to_string();
    s = p.email.replace_all(&s, "[REDACTED:email]").to_string();
    s = p.phone.replace_all(&s, "[REDACTED:phone_cn]").to_string();
    s
}

pub fn redact_obj(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::String(s) => serde_json::Value::String(redact(s)),
        serde_json::Value::Array(a) => serde_json::Value::Array(a.iter().map(redact_obj).collect()),
        serde_json::Value::Object(m) => serde_json::Value::Object(
            m.iter().map(|(k, v)| (k.clone(), redact_obj(v))).collect(),
        ),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scans_and_redacts() {
        let t = "key sk-abcdefghijklmnop and mail a@b.com";
        let f = scan(t);
        assert!(f.iter().any(|x| x.kind == "api_key"));
        assert!(f.iter().any(|x| x.kind == "email"));
        let r = redact(t);
        assert!(r.contains("[REDACTED:api_key]"));
        assert!(!r.contains("sk-abcdefghijklmnop"));
    }
}
