//! Contracts (Python intelligence/contracts.py): plain structs + host traits.

use serde_json::{json, Map, Value};

pub const RELATIONS: &[&str] = &[
    "works_at", "lives_in", "part_of", "owns", "uses", "depends_on",
    "causes", "related_to", "precedes", "contradicts",
];

#[derive(Debug, Clone)]
pub struct EmbeddingSpec {
    pub model_id: String,
    pub dim: usize,
    pub normalize: bool,
}
impl Default for EmbeddingSpec {
    fn default() -> Self { Self { model_id: "fake".into(), dim: 16, normalize: true } }
}

#[derive(Debug, Clone)]
pub struct VectorHit {
    pub item_id: String,
    pub score: f64,
    pub model_id: String,
}
impl VectorHit {
    pub fn to_json(&self) -> Value { json!({"item_id": self.item_id, "score": self.score, "model_id": self.model_id}) }
}

#[derive(Debug, Clone, Default)]
pub struct EntityCandidate {
    pub name: String,
    pub entity_type: String,
    pub aliases: Vec<String>,
    pub span_start: Option<i64>,
    pub span_end: Option<i64>,
}

#[derive(Debug, Clone, Default)]
pub struct RelationCandidate {
    pub from_name: String,
    pub to_name: String,
    pub relation: String,
    pub confidence: f64,
    pub valid_from: Option<f64>,
    pub valid_to: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct Proposition {
    pub content: String,
    pub keywords: Vec<String>,
    pub tags: Vec<String>,
    pub predicate: Option<String>,
    pub arguments: Vec<String>,
    pub source_span: Option<(i64, i64)>,
}

#[derive(Debug, Clone)]
pub struct SchemaUnitView {
    pub item_id: String,
    pub content: String,
    pub keywords: Vec<String>,
    pub tags: Vec<String>,
    pub predicate: Option<String>,
    pub arguments: Vec<String>,
    pub source_item_ids: Vec<String>,
    pub scope: String,
    pub tainted: bool,
}
impl SchemaUnitView {
    pub fn to_json(&self) -> Value {
        json!({"item_id": self.item_id, "content": self.content, "keywords": self.keywords,
               "tags": self.tags, "predicate": self.predicate, "arguments": self.arguments,
               "source_item_ids": self.source_item_ids, "scope": self.scope, "tainted": self.tainted})
    }
}

#[derive(Debug, Clone)]
pub struct SchemaLinkCandidate {
    pub from_id: String,
    pub to_id: String,
    pub relation: String,
    pub confidence: f64,
    pub reason: String,
    pub evidence: String,
    pub source_rank: Option<i64>,
    pub source_score: Option<f64>,
}
impl Default for SchemaLinkCandidate {
    fn default() -> Self {
        Self { from_id: String::new(), to_id: String::new(), relation: "schema_link".into(),
               confidence: 0.7, reason: String::new(), evidence: String::new(),
               source_rank: None, source_score: None }
    }
}

#[derive(Debug, Clone)]
pub struct SchemaPatchCandidate {
    pub target_id: String,
    pub content: String,
    pub keywords: Vec<String>,
    pub tags: Vec<String>,
    pub action: String,
    pub confidence: f64,
    pub reason: String,
    pub source_rank: Option<i64>,
    pub source_score: Option<f64>,
}
impl Default for SchemaPatchCandidate {
    fn default() -> Self {
        Self { target_id: String::new(), content: String::new(), keywords: Vec::new(),
               tags: Vec::new(), action: "update".into(), confidence: 0.7,
               reason: String::new(), source_rank: None, source_score: None }
    }
}

#[derive(Debug, Clone)]
pub struct MemoryCandidate {
    pub kind: String,
    pub content: String,
    pub evidence: String,
    pub confidence: f64,
    pub structured: Option<Map<String, Value>>,
    pub entities: Vec<EntityCandidate>,
    pub relations: Vec<RelationCandidate>,
    pub valid_from: Option<f64>,
    pub valid_to: Option<f64>,
    pub source_span: Option<(i64, i64)>,
    pub proposition: Option<Proposition>,
}
impl Default for MemoryCandidate {
    fn default() -> Self {
        Self { kind: String::new(), content: String::new(), evidence: String::new(),
               confidence: 0.0, structured: None, entities: Vec::new(), relations: Vec::new(),
               valid_from: None, valid_to: None, source_span: None, proposition: None }
    }
}

#[derive(Debug, Clone, Default)]
pub struct IngestTurn {
    pub user_text: String,
    pub assistant_text: String,
    pub ts: f64,
    pub session: Option<String>,
    pub source: Map<String, Value>,
}

pub trait Embedder: Send + Sync {
    fn spec(&self) -> &EmbeddingSpec;
    fn embed(&self, texts: &[String]) -> Vec<Vec<f64>>;
}

pub trait Extractor: Send + Sync {
    fn model_id(&self) -> &str;
    fn prompt_version(&self) -> &str;
    fn extract(&self, turn: &IngestTurn) -> Vec<MemoryCandidate>;
}

pub trait SchemaLinker: Send + Sync {
    fn model_id(&self) -> &str;
    fn prompt_version(&self) -> &str;
    fn link(&self, units: &[SchemaUnitView], candidates: &[SchemaUnitView]) -> Vec<SchemaLinkCandidate>;
}

pub trait SchemaUpdater: Send + Sync {
    fn model_id(&self) -> &str;
    fn prompt_version(&self) -> &str;
    fn update(&self, units: &[SchemaUnitView], candidates: &[SchemaUnitView]) -> Vec<SchemaPatchCandidate>;
}

pub trait Reranker: Send + Sync {
    fn rerank(&self, query: &str, hits: &[crate::Hit], k: usize) -> Vec<crate::Hit>;
}

pub trait VectorIndex: Send + Sync {
    fn upsert(&self, item_id: &str, vector: &[f64], model_id: &str, content_hash: &str, ts: f64);
    fn remove(&self, item_id: &str);
    fn search(&self, vector: &[f64], k: usize, model_id: &str, allowed: Option<&[String]>) -> Vec<VectorHit>;
    fn rebuild(&self, items: &[(String, String, String)]);
}
