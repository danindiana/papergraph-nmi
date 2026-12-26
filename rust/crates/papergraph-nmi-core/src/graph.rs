//! Scientific mechanism graph analytics: citation-hop distance, novel cross-domain
//! analogy mining over float16 slabs, and upstream/downstream composition scoring.
//!
//! Direct Rust migration of `scripts/pgis_nmi/neural_tools.py` graph & discovery routines.

use crate::f16_simd::dot_f16_f32;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HopDistance {
    pub label: &'static str,
    pub novelty_bonus: f64,
}

/// Compute citation/relationship hop distance between two mechanisms (matches
/// `_citation_hop_distance()` in `scripts/pgis_nmi/neural_tools.py`).
pub fn citation_hop_distance(
    src_id: &str,
    dst_id: &str,
    adjacency: &HashMap<String, HashSet<String>>,
    mech_papers: &HashMap<String, HashSet<String>>,
) -> HopDistance {
    if src_id.is_empty() || dst_id.is_empty() || src_id == dst_id {
        return HopDistance {
            label: "0",
            novelty_bonus: 0.0,
        };
    }
    if let (Some(ps), Some(pd)) = (mech_papers.get(src_id), mech_papers.get(dst_id)) {
        if ps.iter().any(|p| pd.contains(p)) {
            return HopDistance {
                label: "0",
                novelty_bonus: 0.0,
            };
        }
    }
    if let Some(nbrs_s) = adjacency.get(src_id) {
        if nbrs_s.contains(dst_id) {
            return HopDistance {
                label: "1",
                novelty_bonus: 0.0,
            };
        }
        if let Some(nbrs_d) = adjacency.get(dst_id) {
            if nbrs_s.iter().any(|n| nbrs_d.contains(n)) {
                return HopDistance {
                    label: "2",
                    novelty_bonus: 0.02,
                };
            }
        }
    }
    HopDistance {
        label: "3+",
        novelty_bonus: 0.05,
    }
}

#[derive(Debug, Clone)]
pub struct NovelAnalogyPair {
    pub src_idx: usize,
    pub dst_idx: usize,
    pub cosine: f32,
    pub hop_label: &'static str,
    pub combined_score: f64,
}

/// Mine top-`limit` novel cross-domain analogy pairs directly across an `f16` NMI slab
/// (`[n, dim]`), requiring disjoint disciplines and adding hop-distance novelty bonuses.
#[allow(clippy::too_many_arguments)]
pub fn mine_novel_analogies_f16(
    slab_f16: &[u16],
    n_rows: usize,
    dim: usize,
    ids: &[String],
    disciplines: &[String],
    adjacency: &HashMap<String, HashSet<String>>,
    mech_papers: &HashMap<String, HashSet<String>>,
    min_cosine: f32,
    limit: usize,
) -> Vec<NovelAnalogyPair> {
    if n_rows < 2
        || dim == 0
        || limit == 0
        || slab_f16.len() < n_rows * dim
        || ids.len() < n_rows
        || disciplines.len() < n_rows
    {
        return Vec::new();
    }

    let disc_norm: Vec<String> = disciplines
        .iter()
        .take(n_rows)
        .map(|d| d.trim().to_ascii_lowercase())
        .collect();

    // Decode rows once into f32 for fast upper-triangle AVX2/F16C dot products
    let mut pairs: Vec<NovelAnalogyPair> = Vec::new();
    let mut row_i_f32 = vec![0.0f32; dim];
    for i in 0..n_rows {
        let row_i = &slab_f16[i * dim..(i + 1) * dim];
        for (dst, &h) in row_i_f32.iter_mut().zip(row_i.iter()) {
            *dst = crate::f16_simd::f16_to_f32(h);
        }
        for j in (i + 1)..n_rows {
            if !disc_norm[i].is_empty() && disc_norm[i] == disc_norm[j] {
                continue;
            }
            let row_j = &slab_f16[j * dim..(j + 1) * dim];
            let cos = dot_f16_f32(row_j, &row_i_f32);
            if !cos.is_finite() || cos < min_cosine {
                continue;
            }
            let hop = citation_hop_distance(&ids[i], &ids[j], adjacency, mech_papers);
            if hop.label == "0" || hop.label == "1" {
                continue;
            }
            pairs.push(NovelAnalogyPair {
                src_idx: i,
                dst_idx: j,
                cosine: cos,
                hop_label: hop.label,
                combined_score: (cos as f64) + hop.novelty_bonus,
            });
        }
    }

    pairs.sort_by(|a, b| {
        b.combined_score
            .total_cmp(&a.combined_score)
            .then_with(|| a.src_idx.cmp(&b.src_idx))
            .then_with(|| a.dst_idx.cmp(&b.dst_idx))
    });
    pairs.truncate(limit);
    pairs
}

/// Token Jaccard similarity over >=3-character alphanumeric tokens (migrated from `neural_tools.py`).
pub fn token_jaccard(a: &str, b: &str) -> f64 {
    let tokenize = |s: &str| -> HashSet<String> {
        let mut set = HashSet::new();
        let mut cur = String::new();
        for ch in s.chars() {
            if ch.is_alphanumeric() {
                for lc in ch.to_lowercase() {
                    cur.push(lc);
                }
            } else if cur.chars().count() >= 3 {
                set.insert(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
        if cur.chars().count() >= 3 {
            set.insert(cur);
        }
        set
    };
    let ta = tokenize(a);
    let tb = tokenize(b);
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    let inter = ta.intersection(&tb).count() as f64;
    let union = ta.union(&tb).count() as f64;
    inter / union
}
