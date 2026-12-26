//! Hybrid neural-symbolic retrieval scoring: Reciprocal Rank Fusion (RRF),
//! mechanism structural similarity, cross-domain diversity selection, and
//! exact Mann-Whitney / Wilcoxon ROC-AUC discovery evaluation.
//!
//! Migrates core ranking & evaluation algorithms from `scripts/pgis_nmi/neural_tools.py`
//! and `scripts/eval_phase6_discovery.py`.

use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, PartialEq)]
pub struct RrfScore {
    pub id: String,
    pub score: f64,
}

/// Exact Reciprocal Rank Fusion: `score(d) = sum_r 1 / (k + rank_r(d))`.
pub fn rrf_fuse<S: AsRef<str>>(ranked_lists: &[Vec<S>], k_const: f64) -> Vec<RrfScore> {
    let mut totals: HashMap<String, f64> = HashMap::new();
    for list in ranked_lists {
        let mut seen_in_list: HashSet<&str> = HashSet::with_capacity(list.len());
        for (idx, item) in list.iter().enumerate() {
            let key = item.as_ref();
            if seen_in_list.insert(key) {
                *totals.entry(key.to_string()).or_insert(0.0) += 1.0 / (k_const + (idx + 1) as f64);
            }
        }
    }
    let mut out: Vec<RrfScore> = totals
        .into_iter()
        .map(|(id, score)| RrfScore { id, score })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    out
}

/// Hybrid NMI mechanism similarity combining ABTT structural score (60%),
/// mechanism semantic score (40%), and optional symbolic invariant Jaccard bonus.
pub fn mechanism_hybrid_score(
    nmi_cosine: f64,
    mech_cosine: f64,
    invariants_a: &[&str],
    invariants_b: &[&str],
) -> f64 {
    let base = 0.60 * nmi_cosine + 0.40 * mech_cosine;
    if invariants_a.is_empty() || invariants_b.is_empty() {
        return base;
    }
    let set_a: HashSet<&str> = invariants_a.iter().copied().collect();
    let set_b: HashSet<&str> = invariants_b.iter().copied().collect();
    let inter = set_a.intersection(&set_b).count() as f64;
    let union = set_a.union(&set_b).count() as f64;
    let jaccard = if union > 0.0 { inter / union } else { 0.0 };
    (base + 0.10 * jaccard).min(1.0)
}

#[derive(Debug, Clone)]
pub struct CrossDomainCandidate {
    pub id: String,
    pub discipline: String,
    pub score: f64,
}

/// Select top cross-domain analogies enforcing target-discipline disjointness from `source_discipline`
/// and a per-discipline diversity cap (`max_per_discipline`).
pub fn select_cross_domain_diverse(
    candidates: &[CrossDomainCandidate],
    source_discipline: &str,
    limit: usize,
    max_per_discipline: usize,
) -> Vec<CrossDomainCandidate> {
    let src_norm = source_discipline.trim().to_ascii_lowercase();
    let mut sorted = candidates.to_vec();
    sorted.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));

    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut out = Vec::with_capacity(limit);
    let cap = max_per_discipline.max(1);
    for cand in sorted {
        if out.len() >= limit {
            break;
        }
        let d_norm = cand.discipline.trim().to_ascii_lowercase();
        if !src_norm.is_empty() && d_norm == src_norm {
            continue;
        }
        let c = counts.entry(d_norm).or_insert(0);
        if *c >= cap {
            continue;
        }
        *c += 1;
        out.push(cand);
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RocAucReport {
    pub auroc: f64,
    pub mean_pos: f64,
    pub mean_neg: f64,
    pub separation: f64,
    pub n_pos: usize,
    pub n_neg: usize,
}

/// Exact Mann-Whitney U ROC-AUC and positive-vs-negative cosine separation.
pub fn eval_roc_auc(pos_scores: &[f64], neg_scores: &[f64]) -> RocAucReport {
    let n_pos = pos_scores.len();
    let n_neg = neg_scores.len();
    if n_pos == 0 || n_neg == 0 {
        return RocAucReport {
            auroc: 0.0,
            mean_pos: 0.0,
            mean_neg: 0.0,
            separation: 0.0,
            n_pos,
            n_neg,
        };
    }
    let mean_pos = pos_scores.iter().sum::<f64>() / (n_pos as f64);
    let mean_neg = neg_scores.iter().sum::<f64>() / (n_neg as f64);
    let mut wins = 0.0f64;
    for &p in pos_scores {
        for &n in neg_scores {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() <= f64::EPSILON {
                wins += 0.5;
            }
        }
    }
    RocAucReport {
        auroc: wins / ((n_pos * n_neg) as f64),
        mean_pos,
        mean_neg,
        separation: mean_pos - mean_neg,
        n_pos,
        n_neg,
    }
}
