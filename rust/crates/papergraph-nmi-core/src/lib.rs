//! PaperGraph Neural Mechanism Index (NMI) — High-Performance Rust Core Engine.
//!
//! Migrates core vector storage, AVX2/F16C SIMD search, ABTT isotropic cone debiasing,
//! hybrid RRF/cross-domain discovery ranking, Grayskull HTTP coprocessor client, and
//! hardware watchdog logic from Python into a zero-dependency Rust library + C-ABI FFI.

pub mod abtt;
pub mod coprocessor;
pub mod f16_simd;
pub mod ffi;
pub mod fusion;
pub mod store;
pub mod watchdog;

#[cfg(test)]
mod tests {
    use crate::abtt::{apply_abtt_l2norm, fit_abtt, strip_domain_jargon};
    use crate::coprocessor::{base64_decode, base64_encode};
    use crate::f16_simd::{dot_f16_f32, dot_f16_f32_scalar, f16_to_f32, f32_to_f16, l2_normalize};
    use crate::fusion::{
        eval_roc_auc, mechanism_hybrid_score, rrf_fuse, select_cross_domain_diverse,
        CrossDomainCandidate,
    };
    use crate::store::{F16Slab, SearchHit};
    use crate::watchdog::{evaluate_watchdog, HardwareSnapshot, Severity};

    #[test]
    fn f16_roundtrip_and_avx2_parity() {
        let dim = 384;
        let mut q: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.031).sin()).collect();
        assert!(l2_normalize(&mut q));
        let row_f16: Vec<u16> = q.iter().map(|&v| f32_to_f16(v)).collect();

        for &sample in &[0.0f32, -1.0, 1.0, 0.125, -0.00390625, 42.5] {
            let rt = f16_to_f32(f32_to_f16(sample));
            assert!((rt - sample).abs() < 1e-2, "f16 roundtrip drift for {sample}: {rt}");
        }

        let s_simd = dot_f16_f32(&row_f16, &q);
        let s_scal = dot_f16_f32_scalar(&row_f16, &q);
        assert!((s_simd - s_scal).abs() < 1e-4);
        assert!((s_simd - 1.0).abs() < 2e-3);
    }

    #[test]
    fn slab_topk_atomic_io_and_nan_sanitization() {
        let dim = 384;
        let n_rows = 2048;
        let mut q: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.07).cos()).collect();
        assert!(l2_normalize(&mut q));

        let mut rows = vec![0.0f32; n_rows * dim];
        for r in 0..n_rows {
            let dst = &mut rows[r * dim..(r + 1) * dim];
            if r == 1337 {
                dst.copy_from_slice(&q);
            } else {
                for (c, v) in dst.iter_mut().enumerate() {
                    *v = (((r * 13 + c * 7) % 101) as f32 - 50.0) * 0.001;
                }
            }
        }
        let mut slab = F16Slab::from_f32_rows(&rows, dim).unwrap();
        // Inject NaN poison row at index 42
        for c in 0..dim {
            slab.data[42 * dim + c] = 0x7e00;
        }

        // Verify atomic write & reload
        let tmp = std::env::temp_dir().join(format!("pgnmi_test_{}.f16", std::process::id()));
        slab.write_atomic(&tmp).unwrap();
        let reloaded = F16Slab::load_file(&tmp, dim).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let hits: Vec<SearchHit> = reloaded.search_topk(&q, 10, -1.0, 4);
        assert_eq!(hits.len(), 10);
        assert_eq!(hits[0].row_idx, 1337);
        assert!(hits[0].score > 0.998);
        assert!(hits.iter().all(|h| h.row_idx != 42));
    }

    #[test]
    fn abtt_removes_anisotropic_cone_and_normalizes() {
        let n = 128;
        let d = 64;
        let mut x = vec![0.0f32; n * d];
        for r in 0..n {
            for c in 0..d {
                let cone = if c % 2 == 0 { 3.0 } else { -2.0 };
                let signal = (((r * 17 + c * 29) as f32) * 0.13).sin() * 0.4;
                x[r * d + c] = cone + signal;
            }
        }
        let model = fit_abtt(&x, n, d, 2, 0.70, 20);
        let y = apply_abtt_l2norm(&x, n, &model, 2);
        // Check unit norms
        for r in 0..n {
            let n2: f32 = y[r * d..(r + 1) * d].iter().map(|v| v * v).sum();
            assert!((n2.sqrt() - 1.0).abs() < 1e-4);
        }
        // Check domain jargon stripping
        let stripped = strip_domain_jargon("Biological cortical Boltzmann equilibrium normalization");
        assert!(!stripped.to_ascii_lowercase().contains("biological"));
        assert!(stripped.contains("Boltzmann"));
    }

    #[test]
    fn rrf_cross_domain_and_roc_auc() {
        let fused = rrf_fuse(&[vec!["a", "b", "c"], vec!["b", "d", "a"]], 60.0);
        assert_eq!(fused.len(), 4);
        assert!(fused[0].id == "a" || fused[0].id == "b");

        let h = mechanism_hybrid_score(0.90, 0.80, &["unit_sum", "shift_inv"], &["unit_sum"]);
        assert!(h > 0.90);

        let cands = vec![
            CrossDomainCandidate { id: "m1".into(), discipline: "physics".into(), score: 0.95 },
            CrossDomainCandidate { id: "m2".into(), discipline: "ml".into(), score: 0.92 },
            CrossDomainCandidate { id: "m3".into(), discipline: "ml".into(), score: 0.91 },
            CrossDomainCandidate { id: "m4".into(), discipline: "economics".into(), score: 0.88 },
        ];
        let sel = select_cross_domain_diverse(&cands, "physics", 3, 1);
        assert_eq!(sel.len(), 2);
        assert_eq!(sel[0].id, "m2");
        assert_eq!(sel[1].id, "m4");

        let auc = eval_roc_auc(&[0.91, 0.85, 0.80], &[0.40, 0.55, 0.62]);
        assert!((auc.auroc - 1.0).abs() < 1e-9);
        assert!(auc.separation > 0.30);
    }

    #[test]
    fn base64_and_watchdog_alerts() {
        let msg = b"Tenstorrent Grayskull e150 + e75 NMI";
        let enc = base64_encode(msg);
        let dec = base64_decode(&enc).unwrap();
        assert_eq!(dec, msg);

        let ok = evaluate_watchdog(&HardwareSnapshot {
            coproc_reachable: true,
            max_temp_c: 54.0,
            total_aer_errors: 0,
            combined_power_w: 96.0,
            unindexed_papers: 5,
            missing_spaces: 0,
            drift_threshold: 25,
        });
        assert_eq!(ok.overall, Severity::Ok);
        assert!(!ok.should_sync);
        assert_eq!(ok.exit_code, 0);

        let crit = evaluate_watchdog(&HardwareSnapshot {
            coproc_reachable: true,
            max_temp_c: 54.0,
            total_aer_errors: 1,
            combined_power_w: 96.0,
            unindexed_papers: 100,
            missing_spaces: 0,
            drift_threshold: 25,
        });
        assert_eq!(crit.overall, Severity::Critical);
        assert!(!crit.should_sync);
        assert_eq!(crit.exit_code, 1);
    }
}
