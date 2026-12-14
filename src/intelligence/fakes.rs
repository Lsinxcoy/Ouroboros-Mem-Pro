//! Deterministic fakes (Python fakes.py) for tests/hosts.

use super::contracts::*;
use std::collections::HashSet;

pub struct FakeEmbedder {
    pub spec: EmbeddingSpec,
}
impl FakeEmbedder {
    pub fn new(dim: usize, model_id: &str) -> Self {
        Self { spec: EmbeddingSpec { model_id: model_id.to_string(), dim, normalize: true } }
    }
}
impl Default for FakeEmbedder {
    fn default() -> Self { Self::new(16, "fake-embedder-v1") }
}
impl Embedder for FakeEmbedder {
    fn spec(&self) -> &EmbeddingSpec { &self.spec }
    fn embed(&self, texts: &[String]) -> Vec<Vec<f64>> {
        let mut out = Vec::new();
        for text in texts {
            let raw = crate::sha256_hex(text);
            let bytes: Vec<u8> = (0..raw.len()).step_by(2)
                .map(|i| u8::from_str_radix(&raw[i..i + 2], 16).unwrap_or(0)).collect();
            let mut vals = Vec::new();
            for i in 0..self.spec.dim {
                let b = bytes.get(i % bytes.len().max(1)).copied().unwrap_or(0) as f64;
                vals.push(b / 255.0 - 0.5);
            }
            let norm = vals.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
            out.push(vals.into_iter().map(|v| v / norm).collect());
        }
        out
    }
}

pub struct FakeExtractor {
    pub candidates: Vec<MemoryCandidate>,
}
impl Default for FakeExtractor {
    fn default() -> Self { Self { candidates: Vec::new() } }
}
impl Extractor for FakeExtractor {
    fn model_id(&self) -> &str { "fake-extractor-v1" }
    fn prompt_version(&self) -> &str { "p1" }
    fn extract(&self, _turn: &IngestTurn) -> Vec<MemoryCandidate> { self.candidates.clone() }
}

pub struct FakeSchemaExtractor;
impl Extractor for FakeSchemaExtractor {
    fn model_id(&self) -> &str { "fake-schema-extractor-v1" }
    fn prompt_version(&self) -> &str { "schema-p1" }
    fn extract(&self, turn: &IngestTurn) -> Vec<MemoryCandidate> {
        let content = turn.user_text.trim().to_string();
        if content.is_empty() { return Vec::new(); }
        vec![MemoryCandidate {
            kind: "semantic".into(), content: content.clone(), evidence: content.clone(),
            confidence: 0.9, structured: None, entities: Vec::new(), relations: Vec::new(),
            valid_from: None, valid_to: None, source_span: None,
            proposition: Some(Proposition {
                content, keywords: vec!["shared".into(), "test".into()],
                tags: vec!["test".into()], predicate: None, arguments: Vec::new(), source_span: None,
            }),
        }]
    }
}

pub struct FakeSchemaLinker;
impl SchemaLinker for FakeSchemaLinker {
    fn model_id(&self) -> &str { "fake-schema-linker-v1" }
    fn prompt_version(&self) -> &str { "link-p1" }
    fn link(&self, units: &[SchemaUnitView], candidates: &[SchemaUnitView]) -> Vec<SchemaLinkCandidate> {
        for unit in units {
            for cand in candidates {
                let us: HashSet<&String> = unit.keywords.iter().collect();
                if cand.keywords.iter().any(|k| us.contains(k)) {
                    return vec![SchemaLinkCandidate {
                        from_id: unit.item_id.clone(), to_id: cand.item_id.clone(),
                        relation: "schema_link".into(), confidence: 0.9,
                        reason: "shared keyword".into(), evidence: String::new(),
                        source_rank: None, source_score: None,
                    }];
                }
            }
        }
        Vec::new()
    }
}

pub struct FakeSchemaUpdater;
impl SchemaUpdater for FakeSchemaUpdater {
    fn model_id(&self) -> &str { "fake-schema-updater-v1" }
    fn prompt_version(&self) -> &str { "update-p1" }
    fn update(&self, units: &[SchemaUnitView], _candidates: &[SchemaUnitView]) -> Vec<SchemaPatchCandidate> {
        if units.is_empty() { return Vec::new(); }
        let unit = &units[0];
        vec![SchemaPatchCandidate {
            target_id: unit.item_id.clone(),
            content: format!("{} (updated)", unit.content),
            keywords: unit.keywords.clone(), tags: unit.tags.clone(),
            action: "update".into(), confidence: 0.9,
            reason: "fake update".into(), source_rank: None, source_score: None,
        }]
    }
}
