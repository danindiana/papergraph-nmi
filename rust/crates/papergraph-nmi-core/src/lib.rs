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
pub mod graph;
pub mod indexer;
pub mod mcp;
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

    #[test]
    fn adversarial_crlf_injection_and_malformed_base64_rejected() {
        use crate::coprocessor::CoprocessorClient;
        assert!(CoprocessorClient::new("http://127.0.0.1:8889\r\nX-Evil: 1", "", 5).is_err());
        assert!(CoprocessorClient::new("http://127.0.0.1:8889", "tok\r\nX-Inject: 1", 5).is_err());
        assert!(CoprocessorClient::new("http://127.0.0.1/evil:8889", "", 5).is_err());
        // Non-trailing padding and invalid chars must be rejected
        assert!(base64_decode("YQ==YQ==").is_err());
        assert!(base64_decode("YQ=A").is_err());
        assert!(base64_decode("!!!!").is_err());
    }

    #[test]
    fn adversarial_f16_rounding_carry_and_concurrent_atomic_write() {
        // 1.999999f rounds up to exact 2.0f (carry into exponent, not bitwise-OR corruption to 1.0f!)
        let two = f16_to_f32(f32_to_f16(1.999999f32));
        assert!((two - 2.0).abs() < 1e-4, "expected 2.0, got {two}");
        let one = f16_to_f32(f32_to_f16(0.999999f32));
        assert!((one - 1.0).abs() < 1e-4, "expected 1.0, got {one}");
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());

        // Concurrent atomic writes from 8 threads targeting the same slab path must never collide
        let target = std::env::temp_dir().join(format!("pgnmi_conc_{}.f16", std::process::id()));
        let slab = F16Slab::from_f32_rows(&vec![0.25f32; 64 * 16], 16).unwrap();
        std::thread::scope(|s| {
            for _ in 0..8 {
                let sc = slab.clone();
                let tp = target.clone();
                s.spawn(move || {
                    for _ in 0..4 {
                        sc.write_atomic(&tp).unwrap();
                    }
                });
            }
        });
        let loaded = F16Slab::load_file(&target, 16).unwrap();
        assert_eq!(loaded.count, 64);

        // Symlink rejection check on Unix
        #[cfg(unix)]
        {
            let link = std::env::temp_dir().join(format!("pgnmi_sym_{}.f16", std::process::id()));
            let _ = std::fs::remove_file(&link);
            std::os::unix::fs::symlink(&target, &link).unwrap();
            assert!(F16Slab::load_file(&link, 16).is_err());
            let _ = std::fs::remove_file(&link);
        }
        let _ = std::fs::remove_file(&target);
    }

    #[test]
    fn migrated_indexer_and_graph_novel_analogy_mining() {
        use crate::graph::{citation_hop_distance, mine_novel_analogies_f16, token_jaccard};
        use crate::indexer::{
            build_domain_stripped_mechanism_card, chunk_paper_sections, clean_md_snippet,
            compute_incremental_delta, strip_domain_jargon_full, MechanismCardInput,
        };
        use std::collections::{HashMap, HashSet};

        // Multi-word discipline stripping + word-boundary preservation
        let stripped = strip_domain_jargon_full(
            "Statistical Physics Boltzmann distribution vs Machine Learning Softmax in NLP",
        );
        assert!(!stripped.to_ascii_lowercase().contains("statistical physics"));
        assert!(!stripped.to_ascii_lowercase().contains("machine learning"));
        assert!(!stripped.to_ascii_lowercase().contains("nlp"));
        assert!(stripped.contains("Boltzmann") && stripped.contains("Softmax"));

        // UTF-8 safe markdown cleaning & chunking
        let md = "# Summary\nOkay, here is the summary.\n## Core Mechanism\nThe partition function Z = Σ exp(-β E_i) normalizes microstate probabilities over finite energy spectra cleanly and deterministically.\n### Invariants\nEnergy zero-point shift invariance leaves equilibrium probabilities strictly unchanged across arbitrary additive constants.";
        let cleaned = clean_md_snippet(md, 140);
        assert!(!cleaned.starts_with("Okay"));
        let chunks = chunk_paper_sections(md, "", 4);
        assert!(!chunks.is_empty());

        let card = build_domain_stripped_mechanism_card(&MechanismCardInput {
            name: "Statistical Physics Boltzmann Normalization",
            description: "Maps energy spectrum to simplex via partition function Z",
            equations: &["P_i = exp(-E_i/kT)/Z"],
            invariants: &["unit_sum", "shift_invariance"],
            computational_ops: &["negate", "exp", "normalize"],
            input_types: &["energy_vector"],
            output_types: &["probability_simplex"],
            assumptions: &["T > 0"],
        });
        assert!(card.contains("P_i = exp(-E_i/kT)/Z"));
        assert!(!card.to_ascii_lowercase().contains("statistical physics"));

        // Incremental delta diff
        let (add, rem) = compute_incremental_delta(&["p1", "p2", "p3"], &["p1", "p0"]);
        assert_eq!(add, vec!["p2", "p3"]);
        assert_eq!(rem, vec!["p0"]);

        // Citation-hop & novel cross-domain analogy mining
        let mut adj: HashMap<String, HashSet<String>> = HashMap::new();
        adj.entry("m0".into()).or_default().insert("m1".into());
        adj.entry("m1".into()).or_default().insert("m0".into());
        let papers: HashMap<String, HashSet<String>> = HashMap::new();
        assert_eq!(citation_hop_distance("m0", "m1", &adj, &papers).label, "1");
        assert_eq!(citation_hop_distance("m0", "m2", &adj, &papers).label, "3+");

        // 3 mechanisms: m0 (physics) and m2 (ml) share identical vector & hop 3+ -> mined as novel!
        let mut v = vec![0.0f32; 16];
        v[0] = 1.0;
        let mut rows = vec![0.0f32; 3 * 16];
        rows[0..16].copy_from_slice(&v);
        rows[16..32].copy_from_slice(&v); // m1 same paper/edge hop 1 -> excluded
        rows[32..48].copy_from_slice(&v); // m2 cross-domain hop 3+ -> mined!
        let slab = F16Slab::from_f32_rows(&rows, 16).unwrap();
        let ids = vec!["m0".into(), "m1".into(), "m2".into()];
        let discs = vec!["physics".into(), "ml".into(), "ml".into()];
        let mined = mine_novel_analogies_f16(&slab.data, 3, 16, &ids, &discs, &adj, &papers, 0.8, 5);
        assert_eq!(mined.len(), 1);
        assert_eq!((mined[0].src_idx, mined[0].dst_idx), (0, 2));
        assert!(mined[0].combined_score > 1.0);
        assert!(token_jaccard("softmax exponential norm", "boltzmann exponential norm") > 0.4);
    }

    #[test]
    fn zero_copy_mmap_slab_and_native_mcp_server() {
        use crate::mcp::handle_mcp_line;
        use crate::store::MmapF16Slab;

        // 1. Write & zero-copy POSIX mmap search over float16 slab
        let dim = 384;
        let n_rows = 512;
        let mut q: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.05).sin()).collect();
        assert!(l2_normalize(&mut q));
        let mut rows = vec![0.0f32; n_rows * dim];
        rows[250 * dim..251 * dim].copy_from_slice(&q);
        let slab = F16Slab::from_f32_rows(&rows, dim).unwrap();
        let path = std::env::temp_dir().join(format!("pgnmi_mmap_{}.f16", std::process::id()));
        slab.write_atomic(&path).unwrap();

        let mm = MmapF16Slab::open(&path, dim).unwrap();
        assert_eq!(mm.count, n_rows);
        let hits = mm.search_topk(&q, 5, -1.0, 4);
        assert_eq!(hits[0].row_idx, 250);
        assert!(hits[0].score > 0.998);
        drop(mm);
        let _ = std::fs::remove_file(&path);

        // 2. Native Rust MCP JSON-RPC 2.0 protocol + adversarial DoS guard
        let r_init = handle_mcp_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#, "http://127.0.0.1:8889", "").unwrap();
        assert!(r_init.contains("papergraph-nmi-rs"));
        let r_list = handle_mcp_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#, "http://127.0.0.1:8889", "").unwrap();
        assert!(r_list.contains("nmi_eval_roc_auc") && r_list.contains("nmi_strip_domain_jargon"));
        assert!(!r_list.contains('\n'), "NDJSON MCP responses must not contain embedded newlines");
        // Adversarial spoofed key embedded inside user string value must not hijack JSON-RPC method!
        let r_spoof = handle_mcp_line(
            r#"{"jsonrpc":"2.0","id":6,"params":{"name":"nmi_strip_domain_jargon","arguments":{"text":"\"method\":\"evil\" Statistical Physics Boltzmann"}},"method":"tools/call"}"#,
            "http://127.0.0.1:8889",
            "",
        ).unwrap();
        assert!(r_spoof.contains("Boltzmann") && !r_spoof.contains("-32601"));
        let r_strip = handle_mcp_line(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"nmi_strip_domain_jargon","arguments":{"text":"Statistical Physics Boltzmann vs Machine Learning Softmax"}}}"#,
            "http://127.0.0.1:8889",
            "",
        ).unwrap();
        assert!(r_strip.contains("Boltzmann") && !r_strip.to_ascii_lowercase().contains("statistical physics"));
        let r_auc = handle_mcp_line(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"nmi_eval_roc_auc","arguments":{"pos":[0.9,0.85],"neg":[0.4,0.5]}}}"#,
            "http://127.0.0.1:8889",
            "",
        ).unwrap();
        assert!(r_auc.contains("1.000000"));
        let r_res = handle_mcp_line(
            r#"{"jsonrpc":"2.0","id":5,"method":"resources/read","params":{"uri":"nmi://benchmarks/pareto"}}"#,
            "http://127.0.0.1:8889",
            "",
        ).unwrap();
        assert!(r_res.contains("0.9147"));
        // Notification has no id -> returns None
        assert!(handle_mcp_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#, "http://127.0.0.1:8889", "").is_none());
        // Oversized > 1 MiB frame cleanly rejected with -32600
        let huge = format!("{{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"{}\"}}", "a".repeat(1_100_000));
        let r_dos = handle_mcp_line(&huge, "http://127.0.0.1:8889", "").unwrap();
        assert!(r_dos.contains("-32600"));
    }
}
