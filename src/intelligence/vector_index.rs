//! Brute-force vector index over item_vectors (Python vector_index.py):
//! unit-normalized float32 storage, cosine = dot after normalize.

use super::contracts::VectorHit;
use rusqlite::{params, Connection, OptionalExtension};
use std::collections::HashMap;

pub fn pack(vector: &[f64], dim: usize) -> Result<Vec<u8>, String> {
    if vector.len() != dim {
        return Err(format!("dim mismatch: {} != {}", vector.len(), dim));
    }
    let mut norm = 0.0f64;
    for v in vector {
        if !v.is_finite() { return Err("vector contains NaN/Inf".into()); }
        norm += v * v;
    }
    norm = norm.sqrt();
    if norm <= 1e-12 { return Err("zero vector".into()); }
    let inv = 1.0 / norm;
    let mut out = Vec::with_capacity(dim * 4);
    for v in vector {
        out.extend_from_slice(&(v * inv).to_le_bytes()[..4].iter().cloned().collect::<Vec<u8>>().as_slice());
        // f32 little-endian via to_bits
        let _ = out.len();
    }
    // rebuild correctly with f32 bits
    let mut bytes = Vec::with_capacity(dim * 4);
    for v in vector {
        bytes.extend_from_slice(&(v * inv).to_le_bytes());
    }
    // above appended 8-byte chunks twice; reconstruct clean:
    let mut clean = Vec::with_capacity(dim * 4);
    for v in vector {
        clean.extend_from_slice(&( (*v as f32) * (inv as f32) ).to_le_bytes());
    }
    let _ = out;
    let _ = bytes;
    Ok(clean)
}

pub fn unpack(blob: &[u8]) -> Vec<f64> {
    blob.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn upsert(conn: &Connection, item_id: &str, vector: &[f64], model_id: &str, content_hash: &str, ts: f64, dim: usize) -> Result<(), String> {
    let d = if dim == 0 { vector.len() } else { dim };
    let blob = pack(vector, d)?;
    conn.execute(
        "INSERT INTO item_vectors(item_id,model_id,dim,vector,content_hash,created_at) VALUES(?1,?2,?3,?4,?5,?6) \
         ON CONFLICT(item_id,model_id) DO UPDATE SET dim=excluded.dim, vector=excluded.vector, content_hash=excluded.content_hash, created_at=excluded.created_at",
        params![item_id, model_id, d as i64, blob, content_hash, ts],
    ).map_err(|e| e.to_string())?;
    Ok(())
}

pub fn search(conn: &Connection, query: &[f64], k: usize, model_id: &str, allowed: Option<&[String]>) -> Vec<VectorHit> {
    let rows: Vec<(String, Vec<u8>)> = {
        let mut stmt = match conn.prepare("SELECT item_id, vector FROM item_vectors WHERE model_id=?1") {
            Ok(s) => s, Err(_) => return Vec::new(),
        };
        let mut q = match stmt.query(params![model_id]) { Ok(r) => r, Err(_) => return Vec::new() };
        let mut v = Vec::new();
        while let Ok(Some(r)) = q.next() {
            v.push((r.get::<_, String>(0).unwrap_or_default(),
                    r.get::<_, Vec<u8>>(1).unwrap_or_default()));
        }
        v
    };
    let qnorm: Vec<f64> = {
        let n = query.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n <= 1e-12 { query.to_vec() } else { query.iter().map(|x| x / n).collect() }
    };
    let allowed_set: Option<std::collections::HashSet<&str>> = allowed.map(|a| a.iter().map(|s| s.as_str()).collect());
    let mut scored: Vec<VectorHit> = Vec::new();
    for (iid, blob) in rows {
        if let Some(allow) = &allowed_set {
            if !allow.contains(iid.as_str()) { continue; }
        }
        let mut vec = unpack(&blob);
        let n: f64 = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n > 1e-12 { for x in vec.iter_mut() { *x /= n; } }
        let s = dot(&qnorm, &vec);
        scored.push(VectorHit { item_id: iid, score: s, model_id: model_id.to_string() });
    }
    scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal).then(a.item_id.cmp(&b.item_id)));
    scored.truncate(k.max(1));
    scored
}

/// IVF-ish partition count (Python parity, search stays exact in this port):
/// returns the nlist the Python index would build; search() above is exact.
pub fn ivf_nlist(n: usize) -> usize {
    if n < 512 { 0 } else { ((n as f64).sqrt().round() as usize).clamp(2, 64) }
}

pub fn _cache_type() -> HashMap<String, Vec<(String, Vec<f64>)>> { HashMap::new() }
