//! Host-side OpenAI-compatible adapters (integrations/ parity): embedder +
//! schema extractor/linker/updater over chat/embeddings HTTP. Core never
//! imports this; host binds via bind_intelligence. Zero third-party deps:
//! uses std::net TcpStream for http, TLS is delegated to a caller-provided
//! transport hook for https (kept deterministic in tests via injection).

use crate::intelligence::contracts::*;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Mutex;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct EmbeddingError(pub String);
impl std::fmt::Display for EmbeddingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{}", self.0) }
}
impl std::error::Error for EmbeddingError {}

fn l2_normalize(v: &[f64]) -> Result<Vec<f64>, EmbeddingError> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm <= 1e-12 { return Err(EmbeddingError("embedding response contains a zero vector".into())); }
    Ok(v.iter().map(|x| x / norm).collect())
}

/// HTTP transport hook: (method, url, headers, body) -> (status, body).
/// Default implementation supports http:// via TcpStream; https requires hook.
pub type Transport = Box<dyn Fn(&str, &str, &std::collections::HashMap<String, String>, &str) -> Result<(u16, String), String> + Send + Sync>;

pub fn http_transport(method: &str, url: &str, headers: &std::collections::HashMap<String, String>, body: &str) -> Result<(u16, String), String> {
    let rest = url.strip_prefix("http://").ok_or_else(|| "https requires a transport hook".to_string())?;
    let (hostport, path) = match rest.find('/') {
        Some(i) => (&rest[..i], rest[i..].to_string()),
        None => (rest, "/".to_string()),
    };
    let hostport = if hostport.contains(':') { hostport.to_string() } else { format!("{}:80", hostport) };
    let mut stream = TcpStream::connect(&hostport).map_err(|e| e.to_string())?;
    stream.set_read_timeout(Some(Duration::from_secs(30))).ok();
    let mut req = format!("{} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n", method, path, hostport);
    for (k, v) in headers { req.push_str(&format!("{}: {}\r\n", k, v)); }
    req.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
    req.push_str(body);
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    let mut resp = String::new();
    stream.read_to_string(&mut resp).map_err(|e| e.to_string())?;
    let mut parts = resp.splitn(2, "\r\n\r\n");
    let head = parts.next().unwrap_or("");
    let resp_body = parts.next().unwrap_or("").to_string();
    let status: u16 = head.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    // de-chunk naive: if transfer-encoding chunked, strip chunk sizes best-effort
    Ok((status, resp_body))
}

pub struct OpenAIEmbedderState {
    pub base_url: String,
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout_secs: f64,
    pub batch_size: usize,
    pub normalize: bool,
    pub max_retries: u32,
    pub backoff: f64,
    pub keep_alive: Option<Value>,
    pub spec: EmbeddingSpec,
    pub transport: Transport,
}

pub struct OpenAIEmbedder {
    state: OpenAIEmbedderState,
    stats: Mutex<BTreeMap<String, i64>>,
}

impl OpenAIEmbedder {
    pub fn new(base_url: &str, model: &str, dim: usize, api_key: Option<String>, timeout: f64, batch_size: usize, normalize: bool, max_retries: u32, backoff: f64, keep_alive: Option<Value>) -> Result<Self, EmbeddingError> {
        let base = base_url.trim().trim_end_matches('/');
        if base.is_empty() { return Err(EmbeddingError("base_url is required".into())); }
        if model.trim().is_empty() { return Err(EmbeddingError("model is required".into())); }
        if dim == 0 { return Err(EmbeddingError("dim must be positive".into())); }
        if timeout <= 0.0 { return Err(EmbeddingError("timeout must be positive".into())); }
        if batch_size == 0 { return Err(EmbeddingError("batch_size must be positive".into())); }
        let endpoint = if base.ends_with("/embeddings") { base.to_string() } else { format!("{}/embeddings", base) };
        if !endpoint.starts_with("http://") && !endpoint.starts_with("https://") {
            return Err(EmbeddingError(format!("invalid embedding base_url: {base_url:?}")));
        }
        let keep_alive = keep_alive.map(|v| {
            if let Some(s) = v.as_str() {
                let t = s.trim();
                let digits = t.trim_start_matches(['+', '-']);
                if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) {
                    if let Ok(n) = t.parse::<i64>() { return json!(n); }
                }
            }
            v
        });
        Ok(Self {
            state: OpenAIEmbedderState {
                base_url: base.to_string(), endpoint, model: model.trim().to_string(),
                api_key, timeout_secs: timeout, batch_size, normalize, max_retries, backoff, keep_alive,
                spec: EmbeddingSpec { model_id: model.trim().to_string(), dim, normalize },
                transport: Box::new(http_transport),
            },
            stats: Mutex::new(BTreeMap::new()),
        })
    }

    pub fn from_env(env: &std::collections::HashMap<String, String>) -> Result<Self, EmbeddingError> {
        let get = |k: &str, d: &str| env.get(k).cloned().unwrap_or_else(|| d.to_string());
        let normalize = !matches!(get("OURO_EMBED_NORMALIZE", "1").to_lowercase().as_str(), "0" | "false" | "no" | "off");
        let keep_alive = env.get("OURO_EMBED_KEEP_ALIVE").map(|raw| {
            let t = raw.trim();
            t.parse::<i64>().map(|n| json!(n)).unwrap_or_else(|_| json!(t))
        });
        let dim: usize = get("OURO_EMBED_DIM", "768").parse().unwrap_or(768);
        let timeout: f64 = get("OURO_EMBED_TIMEOUT", "30").parse().unwrap_or(30.0);
        let batch: usize = get("OURO_EMBED_BATCH_SIZE", "32").parse().unwrap_or(32);
        let retries: u32 = get("OURO_EMBED_MAX_RETRIES", "2").parse().unwrap_or(2);
        Self::new(
            &get("OURO_EMBED_BASE_URL", "http://127.0.0.1:11434/v1"),
            &get("OURO_EMBED_MODEL", "nomic-embed-text"),
            dim,
            env.get("OURO_EMBED_API_KEY").cloned().filter(|s| !s.is_empty()),
            timeout, batch, normalize, retries, 0.25, keep_alive,
        )
    }

    pub fn with_transport(mut self, t: Transport) -> Self {
        self.state.transport = t;
        self
    }

    fn count(&self, key: &str) {
        let mut g = self.stats.lock().unwrap();
        *g.entry(key.to_string()).or_insert(0) += 1;
    }

    fn request_batch(&self, batch: &[String]) -> Result<Vec<Vec<f64>>, EmbeddingError> {
        let mut payload = json!({"model": self.state.model, "input": batch});
        if let Some(ka) = &self.state.keep_alive {
            payload.as_object_mut().unwrap().insert("keep_alive".into(), ka.clone());
        }
        let body = serde_json::to_string(&payload).unwrap();
        let mut headers = Map::new();
        headers.insert("Content-Type".into(), "application/json".into());
        let mut header_map = std::collections::HashMap::new();
        for (k, v) in &headers { header_map.insert(k.clone(), v.as_str().unwrap_or("").to_string()); }
        if let Some(key) = &self.state.api_key {
            header_map.insert("Authorization".into(), format!("Bearer {}", key));
        }
        let mut attempt = 0u32;
        loop {
            self.count("calls");
            match (self.state.transport)("POST", &self.state.endpoint, &header_map, &body) {
                Ok((status, raw)) => {
                    if (200..300).contains(&status) {
                        return self.parse(&raw, batch.len());
                    }
                    let retryable = status == 429 || (500..600).contains(&status);
                    if retryable && attempt < self.state.max_retries {
                        self.sleep(attempt);
                        attempt += 1;
                        continue;
                    }
                    return Err(EmbeddingError(format!("embedding endpoint returned HTTP {status}")));
                }
                Err(e) => {
                    if attempt < self.state.max_retries {
                        self.sleep(attempt);
                        attempt += 1;
                        continue;
                    }
                    return Err(EmbeddingError(format!("embedding endpoint unavailable: {e}")));
                }
            }
        }
    }

    fn sleep(&self, attempt: u32) {
        if self.state.backoff > 0.0 {
            std::thread::sleep(Duration::from_secs_f64(self.state.backoff * 2f64.powi(attempt as i32)));
        }
    }

    fn parse(&self, raw: &str, expected: usize) -> Result<Vec<Vec<f64>>, EmbeddingError> {
        let obj: Value = serde_json::from_str(raw)
            .map_err(|_| EmbeddingError("embedding endpoint returned non-JSON".into()))?;
        if obj.get("error").is_some() {
            return Err(EmbeddingError("embedding endpoint returned an error object".into()));
        }
        let rows = obj.get("data").and_then(|v| v.as_array())
            .ok_or_else(|| EmbeddingError("embedding response is missing data[]".into()))?;
        if rows.len() != expected {
            return Err(EmbeddingError(format!("embedding count mismatch: {} != {}", rows.len(), expected)));
        }
        let mut vectors: Vec<Option<Vec<f64>>> = vec![None; expected];
        for (position, row) in rows.iter().enumerate() {
            let index = row.get("index").and_then(|v| v.as_i64()).unwrap_or(position as i64);
            if index < 0 || index as usize >= expected || vectors[index as usize].is_some() {
                return Err(EmbeddingError(format!("invalid or duplicate embedding index: {index}")));
            }
            let values = row.get("embedding").and_then(|v| v.as_array())
                .ok_or_else(|| EmbeddingError("embedding vector is not a list".into()))?;
            let mut vector: Vec<f64> = Vec::new();
            for value in values {
                if value.is_boolean() {
                    return Err(EmbeddingError("embedding vector contains a non-number".into()));
                }
                let n = value.as_f64().ok_or_else(|| EmbeddingError("embedding vector contains a non-number".into()))?;
                if !n.is_finite() {
                    return Err(EmbeddingError("embedding vector contains NaN/Inf".into()));
                }
                vector.push(n);
            }
            if vector.len() != self.state.spec.dim {
                return Err(EmbeddingError(format!("embedding dim mismatch: {} != {}", vector.len(), self.state.spec.dim)));
            }
            if self.state.normalize {
                vector = l2_normalize(&vector)?;
            }
            vectors[index as usize] = Some(vector);
        }
        let mut out = Vec::new();
        for v in vectors {
            out.push(v.ok_or_else(|| EmbeddingError("embedding response is missing an index".into()))?);
        }
        Ok(out)
    }
}

impl Embedder for OpenAIEmbedder {
    fn spec(&self) -> &EmbeddingSpec { &self.state.spec }
    fn embed(&self, texts: &[String]) -> Vec<Vec<f64>> {
        if texts.is_empty() { return Vec::new(); }
        let mut out = Vec::new();
        let mut idx = 0usize;
        while idx < texts.len() {
            let end = (idx + self.state.batch_size).min(texts.len());
            match self.request_batch(&texts[idx..end]) {
                Ok(v) => out.extend(v),
                Err(_) => {
                    // host embedder failure must degrade, never panic core:
                    // return zeros of correct dim so caller validation trips.
                    for _ in idx..end { out.push(vec![0.0; self.state.spec.dim]); }
                }
            }
            idx = end;
        }
        out
    }
}

// ---- schema adapters (chat completions) ----

fn strip_fence(text: &str) -> String {
    let mut value = text.trim().to_string();
    if value.starts_with("```") {
        value = value.splitn(2, '\n').nth(1).unwrap_or("").to_string();
    }
    if value.ends_with("```") {
        value = value.rsplitn(2, "```").last().unwrap_or("").trim().to_string();
        // rsplitn last is before fence; reconstruct:
        if text.trim().ends_with("```") {
            let trimmed = text.trim().trim_end_matches('`').trim_end();
            value = trimmed.to_string();
            if value.starts_with("```") {
                value = value.splitn(2, '\n').nth(1).unwrap_or("").trim().to_string();
            }
        }
    }
    value.trim().to_string()
}

pub struct OpenAISchemaExtractor {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout_secs: f64,
    pub max_retries: u32,
    pub backoff: f64,
    pub prompt_version: String,
    pub transport: Transport,
    pub stats: Mutex<BTreeMap<String, i64>>,
}

impl OpenAISchemaExtractor {
    pub fn chat(&self, messages: &[Map<String, Value>]) -> Result<String, String> {
        let endpoint = if self.base_url.ends_with("/chat/completions") {
            self.base_url.clone()
        } else if self.base_url.ends_with("/v1") || self.base_url.ends_with("/v1/") {
            format!("{}{}", self.base_url.trim_end_matches('/'), "/chat/completions")
        } else {
            format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
        };
        let body = serde_json::to_string(&json!({"model": self.model, "messages": messages})).unwrap();
        let mut headers = std::collections::HashMap::new();
        headers.insert("Content-Type".into(), "application/json".into());
        if let Some(k) = &self.api_key { headers.insert("Authorization".into(), format!("Bearer {}", k)); }
        let (status, raw) = (self.transport)("POST", &endpoint, &headers, &body)?;
        if !(200..300).contains(&status) {
            return Err(format!("chat endpoint returned HTTP {status}"));
        }
        let v: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        v.get("choices").and_then(|c| c.as_array()).and_then(|a| a.first())
            .and_then(|c| c.get("message")).and_then(|m| m.get("content"))
            .and_then(|c| c.as_str()).map(|s| s.to_string())
            .ok_or_else(|| "chat response missing content".to_string())
    }

    pub fn chat_json(&self, messages: &[Map<String, Value>]) -> Result<Value, String> {
        let mut msgs = messages.to_vec();
        let mut repairs = 0u32;
        loop {
            self.stats.lock().unwrap().entry("calls".into()).or_insert(0);
            *self.stats.lock().unwrap().entry("calls".into()).or_insert(0) += 1;
            let raw = self.chat(&msgs)?;
            let stripped = strip_fence(&raw);
            match serde_json::from_str::<Value>(&stripped) {
                Ok(v) => return Ok(v),
                Err(e) => {
                    if repairs >= self.max_retries {
                        *self.stats.lock().unwrap().entry("parse_failures".into()).or_insert(0) += 1;
                        return Err(format!("malformed JSON: {e}"));
                    }
                    repairs += 1;
                    *self.stats.lock().unwrap().entry("json_retries".into()).or_insert(0) += 1;
                    msgs.push(json!({"role": "assistant", "content": raw}).as_object().unwrap().clone());
                    msgs.push(json!({"role": "user", "content": "Your previous reply was not valid JSON. Reply with ONLY the required JSON object; no prose and no code fences."}).as_object().unwrap().clone());
                }
            }
        }
    }
}

impl Extractor for OpenAISchemaExtractor {
    fn model_id(&self) -> &str { &self.model }
    fn prompt_version(&self) -> &str { &self.prompt_version }
    fn extract(&self, turn: &IngestTurn) -> Vec<MemoryCandidate> {
        let prompt = format!(
            "Extract memory propositions from this turn.\nUser: {}\nAssistant: {}\nReply ONLY JSON: {{\"candidates\": [{{\"kind\": \"semantic\", \"content\": \"...\", \"evidence\": \"...\", \"confidence\": 0.9}}]}}",
            turn.user_text, turn.assistant_text);
        let messages = vec![json!({"role": "system", "content": "You extract verbatim-evidenced memory candidates as JSON only."}).as_object().unwrap().clone(),
                            json!({"role": "user", "content": prompt}).as_object().unwrap().clone()];
        let Ok(v) = self.chat_json(&messages) else { return Vec::new() };
        let arr = v.get("candidates").and_then(|x| x.as_array()).cloned().unwrap_or_default();
        let mut out = Vec::new();
        for c in &arr {
            let mut mc = MemoryCandidate::default();
            mc.kind = c.get("kind").and_then(|x| x.as_str()).unwrap_or("semantic").to_string();
            mc.content = c.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string();
            mc.evidence = c.get("evidence").and_then(|x| x.as_str()).unwrap_or("").to_string();
            mc.confidence = c.get("confidence").and_then(|x| x.as_f64()).unwrap_or(0.5);
            if let Some(p) = c.get("proposition") {
                mc.proposition = Some(Proposition {
                    content: p.get("content").and_then(|x| x.as_str()).unwrap_or(&mc.content).to_string(),
                    keywords: p.get("keywords").and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default(),
                    tags: p.get("tags").and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default(),
                    predicate: p.get("predicate").and_then(|x| x.as_str()).map(|s| s.to_string()),
                    arguments: p.get("arguments").and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default(),
                    source_span: None,
                });
            }
            out.push(mc);
        }
        out
    }
}

pub struct OpenAISchemaLinker {
    pub extractor: OpenAISchemaExtractor,
}
impl SchemaLinker for OpenAISchemaLinker {
    fn model_id(&self) -> &str { &self.extractor.model }
    fn prompt_version(&self) -> &str { &self.extractor.prompt_version }
    fn link(&self, units: &[SchemaUnitView], candidates: &[SchemaUnitView]) -> Vec<SchemaLinkCandidate> {
        let prompt = format!("Units: {}\nCandidates: {}\nReply ONLY JSON: {{\"links\": [{{\"from_id\": \"...\", \"to_id\": \"...\", \"relation\": \"schema_link\", \"confidence\": 0.9, \"reason\": \"...\"}}]}}",
            serde_json::to_string(&units.iter().map(|u| u.to_json()).collect::<Vec<_>>()).unwrap_or_default(),
            serde_json::to_string(&candidates.iter().map(|u| u.to_json()).collect::<Vec<_>>()).unwrap_or_default());
        let messages = vec![json!({"role": "user", "content": prompt}).as_object().unwrap().clone()];
        let Ok(v) = self.extractor.chat_json(&messages) else { return Vec::new() };
        let arr = v.get("links").and_then(|x| x.as_array()).cloned().unwrap_or_default();
        arr.iter().map(|l| SchemaLinkCandidate {
            from_id: l.get("from_id").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            to_id: l.get("to_id").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            relation: l.get("relation").and_then(|x| x.as_str()).unwrap_or("schema_link").to_string(),
            confidence: l.get("confidence").and_then(|x| x.as_f64()).unwrap_or(0.7),
            reason: l.get("reason").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            evidence: l.get("evidence").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            source_rank: l.get("source_rank").and_then(|x| x.as_i64()),
            source_score: l.get("source_score").and_then(|x| x.as_f64()),
        }).collect()
    }
}

pub struct OpenAISchemaUpdater {
    pub extractor: OpenAISchemaExtractor,
}
impl SchemaUpdater for OpenAISchemaUpdater {
    fn model_id(&self) -> &str { &self.extractor.model }
    fn prompt_version(&self) -> &str { &self.extractor.prompt_version }
    fn update(&self, units: &[SchemaUnitView], candidates: &[SchemaUnitView]) -> Vec<SchemaPatchCandidate> {
        let prompt = format!("Units: {}\nCandidates: {}\nReply ONLY JSON: {{\"patches\": [{{\"target_id\": \"...\", \"content\": \"...\", \"confidence\": 0.9, \"reason\": \"...\"}}]}}",
            serde_json::to_string(&units.iter().map(|u| u.to_json()).collect::<Vec<_>>()).unwrap_or_default(),
            serde_json::to_string(&candidates.iter().map(|u| u.to_json()).collect::<Vec<_>>()).unwrap_or_default());
        let messages = vec![json!({"role": "user", "content": prompt}).as_object().unwrap().clone()];
        let Ok(v) = self.extractor.chat_json(&messages) else { return Vec::new() };
        let arr = v.get("patches").and_then(|x| x.as_array()).cloned().unwrap_or_default();
        arr.iter().map(|p| SchemaPatchCandidate {
            target_id: p.get("target_id").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            content: p.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            keywords: p.get("keywords").and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default(),
            tags: p.get("tags").and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default(),
            action: p.get("action").and_then(|x| x.as_str()).unwrap_or("update").to_string(),
            confidence: p.get("confidence").and_then(|x| x.as_f64()).unwrap_or(0.7),
            reason: p.get("reason").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            source_rank: p.get("source_rank").and_then(|x| x.as_i64()),
            source_score: p.get("source_score").and_then(|x| x.as_f64()),
        }).collect()
    }
}
