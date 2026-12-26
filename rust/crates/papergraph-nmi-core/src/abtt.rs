//! All-but-the-Top (ABTT) isotropic cone debiasing, domain-jargon stripping, and
//! multi-threaded orthogonal projection (`P_nmi = I - alpha * Q Q^T`).
//!
//! Migrates the NMI geometry builder from `scripts/pgis_nmi/nmi_indexer.py`.

use crate::f16_simd::l2_normalize;

#[derive(Debug, Clone)]
pub struct AbttModel {
    pub dim: usize,
    pub n_pcs: usize,
    pub strength: f32,
    pub mean: Vec<f32>,
    /// Row-major `[dim, dim]` projection matrix `I - strength * Q Q^T`.
    pub proj_mat: Vec<f32>,
}

/// Fit corpus mean + top-`n_pcs` principal components via deflated power iteration,
/// assembling `P_nmi = I - strength * sum_k (q_k q_k^T)`.
pub fn fit_abtt(
    vectors: &[f32],
    n_rows: usize,
    dim: usize,
    n_pcs: usize,
    strength: f32,
    power_iters: usize,
) -> AbttModel {
    assert_eq!(vectors.len(), n_rows * dim);
    let k_eff = n_pcs.min(dim);
    let mut mean = vec![0.0f32; dim];
    let mut proj_mat = vec![0.0f32; dim * dim];
    for i in 0..dim {
        proj_mat[i * dim + i] = 1.0;
    }
    if n_rows == 0 || dim == 0 {
        return AbttModel {
            dim,
            n_pcs: k_eff,
            strength,
            mean,
            proj_mat,
        };
    }

    // 1. FP64 corpus mean
    let mut mean64 = vec![0.0f64; dim];
    for r in 0..n_rows {
        let row = &vectors[r * dim..(r + 1) * dim];
        for c in 0..dim {
            mean64[c] += row[c] as f64;
        }
    }
    let inv_n = 1.0 / (n_rows as f64);
    for c in 0..dim {
        mean[c] = (mean64[c] * inv_n) as f32;
    }

    // 2. Centered matrix X_c
    let mut xc = vec![0.0f32; n_rows * dim];
    for r in 0..n_rows {
        let src = &vectors[r * dim..(r + 1) * dim];
        let dst = &mut xc[r * dim..(r + 1) * dim];
        for c in 0..dim {
            dst[c] = src[c] - mean[c];
        }
    }

    // 3. Deflated power iteration for top-k PCs
    let mut pcs: Vec<Vec<f64>> = Vec::with_capacity(k_eff);
    for k in 0..k_eff {
        let mut v: Vec<f64> = (0..dim)
            .map(|c| (((k + 1) * 131 + c * 17) as f64).sin())
            .collect();
        ortho_normalize(&mut v, &pcs);

        let mut next_v = vec![0.0f64; dim];
        for _ in 0..power_iters.max(1) {
            next_v.fill(0.0);
            for r in 0..n_rows {
                let row = &xc[r * dim..(r + 1) * dim];
                let mut dot = 0.0f64;
                for c in 0..dim {
                    dot += (row[c] as f64) * v[c];
                }
                for c in 0..dim {
                    next_v[c] += dot * (row[c] as f64);
                }
            }
            ortho_normalize(&mut next_v, &pcs);
            std::mem::swap(&mut v, &mut next_v);
        }
        pcs.push(v);
    }

    // 4. Assemble P_nmi = I - alpha * sum_k (q_k q_k^T)
    for r in 0..dim {
        for c in 0..dim {
            let mut sub = 0.0f64;
            for q in &pcs {
                sub += q[r] * q[c];
            }
            let ident = if r == c { 1.0 } else { 0.0 };
            proj_mat[r * dim + c] = (ident - (strength as f64) * sub) as f32;
        }
    }

    AbttModel {
        dim,
        n_pcs: k_eff,
        strength,
        mean,
        proj_mat,
    }
}

fn ortho_normalize(v: &mut [f64], prev_pcs: &[Vec<f64>]) {
    for prev in prev_pcs {
        let mut dot = 0.0f64;
        for (a, b) in v.iter().zip(prev.iter()) {
            dot += a * b;
        }
        for (a, b) in v.iter_mut().zip(prev.iter()) {
            *a -= dot * b;
        }
    }
    let n2: f64 = v.iter().map(|x| x * x).sum();
    if n2 > 1e-24 {
        let inv = 1.0 / n2.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Apply `(X - mean) @ P_nmi` + L2 unit normalization across `num_threads` threads.
pub fn apply_abtt_l2norm(
    vectors: &[f32],
    n_rows: usize,
    model: &AbttModel,
    num_threads: usize,
) -> Vec<f32> {
    let dim = model.dim;
    assert_eq!(vectors.len(), n_rows * dim);
    if n_rows == 0 || dim == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0f32; n_rows * dim];
    let threads = num_threads.max(1).min(n_rows.div_ceil(128).max(1));
    let chunk_rows = n_rows.div_ceil(threads);
    let mean = &model.mean;
    let proj = &model.proj_mat;

    std::thread::scope(|scope| {
        for (t_idx, out_chunk) in out.chunks_mut(chunk_rows * dim).enumerate() {
            let start_row = t_idx * chunk_rows;
            let rows_here = out_chunk.len() / dim;
            let in_chunk = &vectors[start_row * dim..(start_row + rows_here) * dim];
            scope.spawn(move || {
                let mut centered = vec![0.0f32; dim];
                for r in 0..rows_here {
                    let src = &in_chunk[r * dim..(r + 1) * dim];
                    for c in 0..dim {
                        centered[c] = src[c] - mean[c];
                    }
                    let dst = &mut out_chunk[r * dim..(r + 1) * dim];
                    for j in 0..dim {
                        let mut acc = 0.0f64;
                        for i in 0..dim {
                            acc += (centered[i] as f64) * (proj[i * dim + j] as f64);
                        }
                        dst[j] = acc as f32;
                    }
                    l2_normalize(dst);
                }
            });
        }
    });
    out
}

/// Strip surface discipline jargon from mechanism cards prior to NMI encoding.
pub fn strip_domain_jargon(card: &str) -> String {
    const STOP_TERMS: [&str; 16] = [
        "biology",
        "biological",
        "clinical",
        "patient",
        "neuroscience",
        "cortical",
        "physics",
        "quantum",
        "financial",
        "economics",
        "chemical",
        "molecular",
        "astronomy",
        "cosmology",
        "genomic",
        "medical",
    ];
    let mut out = String::with_capacity(card.len());
    for tok in card.split_whitespace() {
        let lower = tok
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        if STOP_TERMS.contains(&lower.as_str()) {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(tok);
    }
    out
}
