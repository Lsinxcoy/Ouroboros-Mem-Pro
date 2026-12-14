//! BM25 lexical layer (Python bm25.py): CJK char-bigrams + Latin word tokens.

use std::collections::{HashMap, HashSet};

pub const K1: f64 = 1.5;
pub const B: f64 = 0.75;

fn is_cjk(c: char) -> bool {
    ('\u{3400}'..='\u{9fff}').contains(&c) || ('\u{f900}'..='\u{faff}').contains(&c)
}

/// Tokenize: CJK runs -> char bigrams (single char kept), Latin -> [a-z0-9_]+ words.
pub fn tokenize(text: &str) -> Vec<String> {
    let low = text.to_lowercase();
    let chars: Vec<char> = low.chars().collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if is_cjk(chars[i]) {
            let mut j = i;
            while j < chars.len() && is_cjk(chars[j]) { j += 1; }
            if j - i == 1 {
                out.push(chars[i].to_string());
            } else {
                for w in chars[i..j].windows(2) { out.push(w.iter().collect()); }
            }
            i = j;
        } else if chars[i].is_ascii_alphanumeric() || chars[i] == '_' {
            let mut j = i;
            while j < chars.len() && (chars[j].is_ascii_alphanumeric() || chars[j] == '_') { j += 1; }
            out.push(chars[i..j].iter().collect());
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

#[derive(Debug, Default)]
pub struct CorpusStats {
    pub n: usize,
    pub df: HashMap<String, usize>,
    pub avgdl: f64,
}

impl CorpusStats {
    pub fn new(docs: &[String]) -> Self {
        let n = docs.len();
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut total = 0usize;
        for d in docs {
            let toks = tokenize(d);
            total += toks.len();
            for t in toks.into_iter().collect::<HashSet<_>>() {
                *df.entry(t).or_insert(0) += 1;
            }
        }
        Self { n, df, avgdl: if n > 0 { total as f64 / n as f64 } else { 0.0 } }
    }

    pub fn idf(&self, term: &str) -> f64 {
        let df = self.df.get(term).copied().unwrap_or(0) as f64;
        let n = self.n as f64;
        (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
    }

    pub fn n_docs(&self) -> usize { self.n }
    pub fn df_of(&self, term: &str) -> usize { self.df.get(term).copied().unwrap_or(0) }

    pub fn score(&self, query_tokens: &[String], doc_text: &str) -> f64 {
        self.score_with(query_tokens, doc_text, K1, B)
    }

    pub fn score_with(&self, query_tokens: &[String], doc_text: &str, k1: f64, b: f64) -> f64 {
        if query_tokens.is_empty() || self.n == 0 { return 0.0; }
        let toks = tokenize(doc_text);
        if toks.is_empty() { return 0.0; }
        let dl = toks.len() as f64;
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for t in &toks { *tf.entry(t.as_str()).or_insert(0) += 1; }
        let avgdl = if self.avgdl > 0.0 { self.avgdl } else { 1.0 };
        let mut s = 0.0;
        for t in query_tokens.iter().collect::<HashSet<_>>() {
            let f = tf.get(t.as_str()).copied().unwrap_or(0) as f64;
            if f <= 0.0 { continue; }
            let denom = f + k1 * (1.0 - b + b * dl / avgdl);
            s += self.idf(t) * f * (k1 + 1.0) / denom;
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tokenize_and_score() {
        let docs = vec!["部署端口是八零八零".to_string(), "完全不相关的另一条".to_string()];
        let st = CorpusStats::new(&docs);
        assert_eq!(st.n, 2);
        let q = tokenize("部署端口");
        assert!(st.score(&q, &docs[0]) > 0.0);
        assert!(st.score(&q, &docs[1]) == 0.0);
    }
}
