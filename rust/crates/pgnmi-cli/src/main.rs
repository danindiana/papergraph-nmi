//! `pgnmi` — High-performance native Rust CLI for PaperGraph NMI.
//!
//! Replaces Python operational scripts (`nmi_coprocessor.py`, `nmi_sync_watchdog.py`,
//! and slab inspection/benchmarking) with a single zero-dependency binary.

use papergraph_nmi::abtt::{apply_abtt_l2norm, fit_abtt};
use papergraph_nmi::coprocessor::CoprocessorClient;
use papergraph_nmi::f16_simd::{f32_to_f16, has_avx2_f16c_fma, l2_normalize};
use papergraph_nmi::fusion::{eval_phase6_pairs_json, eval_roc_auc};
use papergraph_nmi::indexer::{chunk_paper_sections, strip_domain_jargon_full};
use papergraph_nmi::mcp::serve_stdio;
use papergraph_nmi::store::{inspect_index_dir, search_f16_slice_topk, F16Slab, MmapF16Slab};
use papergraph_nmi::watchdog::{evaluate_watchdog, HardwareSnapshot, Severity};
use std::env;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "pgnmi v2.2.0 — PaperGraph NMI Native Rust CLI & MCP Server (Dual Tenstorrent Grayskull)\n\
         \n\
         USAGE:\n\
         \x20 pgnmi health [--url http://127.0.0.1:8889]\n\
         \x20 pgnmi telemetry [--url http://127.0.0.1:8889] [--token TOKEN]\n\
         \x20 pgnmi embed --text \"...\" [--url http://127.0.0.1:8889] [--token TOKEN]\n\
         \x20 pgnmi mcp [--url http://127.0.0.1:8889] [--token TOKEN]\n\
         \x20 pgnmi bench-simd [--rows 100000] [--dim 384] [--threads 8]\n\
         \x20 pgnmi bench-mmap [--rows 100000] [--dim 384] [--threads 8]\n\
         \x20 pgnmi bench-abtt [--rows 4096] [--dim 384] [--threads 8]\n\
         \x20 pgnmi eval-pairs <benchmarks/phase6_discovery_eval.json>\n\
         \x20 pgnmi eval-auc --pos 0.91,0.85,0.80 --neg 0.42,0.55,0.61\n\
         \x20 pgnmi store-info <INDEX_DIR>\n\
         \x20 pgnmi strip-jargon <TEXT>\n\
         \x20 pgnmi chunk-md <MARKDOWN_FILE> [--max-chunks 6]\n\
         \x20 pgnmi watchdog-eval --temp 54.0 --aer 0 --unindexed 5 --threshold 25"
    );
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn resolve_token(args: &[String]) -> String {
    arg_val(args, "--token")
        .or_else(|| env::var("PGIS_NMI_COPROCESSOR_TOKEN").ok())
        .or_else(|| env::var("PGNMI_COPROCESSOR_TOKEN").ok())
        .unwrap_or_default()
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "health" => {
            let url = arg_val(&args, "--url")
                .unwrap_or_else(|| "http://127.0.0.1:8889".to_string());
            let token = resolve_token(&args);
            match CoprocessorClient::new(&url, token, 5).and_then(|c| c.health()) {
                Ok((status, body)) => {
                    println!("HTTP {status}: {body}");
                    if status == 200 { ExitCode::SUCCESS } else { ExitCode::from(1) }
                }
                Err(e) => {
                    eprintln!("Health check failed ({url}): {e}");
                    ExitCode::from(2)
                }
            }
        }
        "telemetry" => {
            let url = arg_val(&args, "--url")
                .unwrap_or_else(|| "http://127.0.0.1:8889".to_string());
            let token = resolve_token(&args);
            match CoprocessorClient::new(&url, token, 5).and_then(|c| c.telemetry()) {
                Ok((status, body)) => {
                    println!("HTTP {status}: {body}");
                    if status == 200 { ExitCode::SUCCESS } else { ExitCode::from(1) }
                }
                Err(e) => {
                    eprintln!("Telemetry check failed ({url}): {e}");
                    ExitCode::from(2)
                }
            }
        }
        "embed" => {
            let url = arg_val(&args, "--url")
                .unwrap_or_else(|| "http://127.0.0.1:8889".to_string());
            let token = arg_val(&args, "--token")
                .or_else(|| env::var("PGIS_NMI_COPROCESSOR_TOKEN").ok())
                .or_else(|| env::var("PGNMI_COPROCESSOR_TOKEN").ok())
                .unwrap_or_default();
            let text = arg_val(&args, "--text")
                .unwrap_or_else(|| "Softmax exponential-family normalization maps logits onto the simplex.".to_string());
            match CoprocessorClient::new(&url, token, 15)
                .and_then(|c| c.embed_texts_json(&[text.as_str()], 128, "", "f16_b64"))
            {
                Ok((status, body)) => {
                    println!("HTTP {status}: {}", body.chars().take(240).collect::<String>());
                    if status == 200 { ExitCode::SUCCESS } else { ExitCode::from(1) }
                }
                Err(e) => {
                    eprintln!("Embed call failed ({url}): {e}");
                    ExitCode::from(2)
                }
            }
        }
        "mcp" => {
            let url = arg_val(&args, "--url")
                .unwrap_or_else(|| "http://127.0.0.1:8889".to_string());
            let token = arg_val(&args, "--token")
                .or_else(|| env::var("PGIS_NMI_COPROCESSOR_TOKEN").ok())
                .or_else(|| env::var("PGNMI_COPROCESSOR_TOKEN").ok())
                .unwrap_or_default();
            match serve_stdio(&url, &token) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("MCP stdio error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "bench-mmap" => {
            let rows: usize = arg_val(&args, "--rows").and_then(|v| v.parse().ok()).unwrap_or(100_000);
            let dim: usize = arg_val(&args, "--dim").and_then(|v| v.parse().ok()).unwrap_or(384);
            let threads: usize = arg_val(&args, "--threads").and_then(|v| v.parse().ok()).unwrap_or(8);
            let mut q: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.043).sin()).collect();
            l2_normalize(&mut q);
            let mut data = vec![0u16; rows * dim];
            let target = rows / 2;
            for (c, &qv) in q.iter().enumerate() {
                data[target * dim + c] = f32_to_f16(qv);
            }
            let slab = F16Slab { count: rows, dim, data };
            let tmp = env::temp_dir().join(format!("pgnmi_bench_mmap_{}.f16", std::process::id()));
            if let Err(e) = slab.write_atomic(&tmp) {
                eprintln!("Failed to write temp slab: {e}");
                return ExitCode::from(1);
            }
            drop(slab);
            let mm = match MmapF16Slab::open(&tmp, dim) {
                Ok(m) => m,
                Err(e) => {
                    let _ = std::fs::remove_file(&tmp);
                    eprintln!("Mmap open failed: {e}");
                    return ExitCode::from(1);
                }
            };
            let _ = mm.search_topk(&q, 10, -1.0, threads);
            let iters = 20;
            let t0 = Instant::now();
            let mut hits = Vec::new();
            for _ in 0..iters {
                hits = mm.search_topk(&q, 10, -1.0, threads);
            }
            let avg_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64);
            let gbps = (((rows * dim * 2) as f64) / (avg_ms * 1e-3)) / 1e9;
            println!(
                "Zero-Copy POSIX Mmap Top-K ({rows} x {dim} f16, threads={threads}, avx2_f16c={}): \
                 {avg_ms:.3} ms/query ({gbps:.2} GB/s) | top1=row #{} score={:.4}",
                has_avx2_f16c_fma(),
                hits[0].row_idx,
                hits[0].score
            );
            drop(mm);
            let _ = std::fs::remove_file(&tmp);
            ExitCode::SUCCESS
        }
        "eval-pairs" => {
            let path = args
                .get(1)
                .map(|s| s.as_str())
                .unwrap_or("benchmarks/phase6_discovery_eval.json");
            match std::fs::read_to_string(path) {
                Ok(raw) => match eval_phase6_pairs_json(&raw) {
                    Some(s) => {
                        println!(
                            "Phase VI 46-Pair Evaluation ({path}):\n\
                             \x20 All pairs (n={}):      NMI AUROC={:.4} (pos={:.4}, neg={:.4}, sep={:+.4})\n\
                             \x20 Distinct pairs (n={}): NMI AUROC={:.4} | Mech AUROC={:.4} | Lexical AUROC={:.4}",
                            s.total_pairs,
                            s.all_nmi.auroc, s.all_nmi.mean_pos, s.all_nmi.mean_neg, s.all_nmi.separation,
                            s.distinct_pairs,
                            s.distinct_nmi.auroc, s.distinct_mech.auroc, s.distinct_lexical.auroc
                        );
                        ExitCode::SUCCESS
                    }
                    None => {
                        eprintln!("Could not parse pair_details from {path}");
                        ExitCode::from(1)
                    }
                },
                Err(e) => {
                    eprintln!("Cannot read {path}: {e}");
                    ExitCode::from(2)
                }
            }
        }
        "bench-simd" => {
            let rows: usize = arg_val(&args, "--rows")
                .and_then(|v| v.parse().ok())
                .unwrap_or(100_000);
            let dim: usize = arg_val(&args, "--dim")
                .and_then(|v| v.parse().ok())
                .unwrap_or(384);
            let threads: usize = arg_val(&args, "--threads")
                .and_then(|v| v.parse().ok())
                .unwrap_or(8);

            let mut q: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.043).sin()).collect();
            l2_normalize(&mut q);
            let mut slab = vec![0u16; rows * dim];
            let target = rows / 2;
            for r in 0..rows {
                let dst = &mut slab[r * dim..(r + 1) * dim];
                if r == target {
                    for c in 0..dim {
                        dst[c] = f32_to_f16(q[c]);
                    }
                } else {
                    let phase = (((r % 97) as f32) - 48.0) * 0.004;
                    for (c, slot) in dst.iter_mut().enumerate().take(dim) {
                        let sign = if (c & 1) == 0 { 1.0 } else { -1.0 };
                        *slot = f32_to_f16(phase * sign);
                    }
                }
            }

            // Warmup
            let _ = search_f16_slice_topk(&slab, rows, dim, &q, 10, -1.0, threads);
            let iters = 20;
            let t0 = Instant::now();
            let mut hits = Vec::new();
            for _ in 0..iters {
                hits = search_f16_slice_topk(&slab, rows, dim, &q, 10, -1.0, threads);
            }
            let avg_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64);
            let slab_bytes = (rows * dim * 2) as f64;
            let gbps = (slab_bytes / (avg_ms * 1e-3)) / 1e9;
            println!(
                "Rust SIMD Top-K ({rows} x {dim} f16, threads={threads}, avx2_f16c={}): \
                 {avg_ms:.3} ms/query ({gbps:.2} GB/s) | top1=row #{} score={:.4}",
                has_avx2_f16c_fma(),
                hits[0].row_idx,
                hits[0].score
            );
            ExitCode::SUCCESS
        }
        "bench-abtt" => {
            let rows: usize = arg_val(&args, "--rows")
                .and_then(|v| v.parse().ok())
                .unwrap_or(4_096);
            let dim: usize = arg_val(&args, "--dim")
                .and_then(|v| v.parse().ok())
                .unwrap_or(384);
            let threads: usize = arg_val(&args, "--threads")
                .and_then(|v| v.parse().ok())
                .unwrap_or(8);

            let mut x = vec![0.0f32; rows * dim];
            for r in 0..rows {
                for c in 0..dim {
                    let cone = if (c & 1) == 0 { 2.0 } else { -1.5 };
                    x[r * dim + c] = cone + (((r * 13 + c * 7) as f32) * 0.05).sin() * 0.35;
                }
            }
            let t_fit = Instant::now();
            let model = fit_abtt(&x, rows, dim, 2, 0.70, 20);
            let fit_ms = t_fit.elapsed().as_secs_f64() * 1000.0;
            let t_proj = Instant::now();
            let y = apply_abtt_l2norm(&x, rows, &model, threads);
            let proj_ms = t_proj.elapsed().as_secs_f64() * 1000.0;
            let n0: f32 = y[0..dim].iter().map(|v| v * v).sum::<f32>().sqrt();
            println!(
                "Rust ABTT ({rows} x {dim}, pcs=2, alpha=0.70, threads={threads}): \
                 fit={fit_ms:.2} ms | proj+L2={proj_ms:.2} ms | row0_norm={n0:.5}"
            );
            ExitCode::SUCCESS
        }
        "eval-auc" => {
            let parse_list = |flag: &str| -> Vec<f64> {
                arg_val(&args, flag)
                    .unwrap_or_default()
                    .split(',')
                    .filter_map(|s| s.trim().parse::<f64>().ok())
                    .collect()
            };
            let pos = parse_list("--pos");
            let neg = parse_list("--neg");
            let r = eval_roc_auc(&pos, &neg);
            println!(
                "AUROC={:.4} | mean_pos={:.4} (n={}) | mean_neg={:.4} (n={}) | separation={:+.4}",
                r.auroc, r.mean_pos, r.n_pos, r.mean_neg, r.n_neg, r.separation
            );
            ExitCode::SUCCESS
        }
        "store-info" => {
            let dir = args.get(1).map(|s| s.as_str()).unwrap_or(".");
            let summary = inspect_index_dir(Path::new(dir));
            if summary.is_empty() {
                println!("No NMI float16 slabs found in {dir}");
            } else {
                let mut total_rows = 0u64;
                let mut total_mb = 0.0f64;
                for s in &summary {
                    let mb = ((s.vec_bytes + s.meta_bytes) as f64) / (1024.0 * 1024.0);
                    total_rows += s.est_rows_384d;
                    total_mb += mb;
                    println!(
                        "{:<18} rows_384d={:>8}  vec_mb={:>7.2}  meta_mb={:>6.2}",
                        s.space,
                        s.est_rows_384d,
                        (s.vec_bytes as f64) / (1024.0 * 1024.0),
                        (s.meta_bytes as f64) / (1024.0 * 1024.0),
                    );
                }
                println!("TOTAL: {total_rows} vectors ({total_mb:.2} MiB)");
            }
            ExitCode::SUCCESS
        }
        "strip-jargon" => {
            let text = args[1..].join(" ");
            println!("{}", strip_domain_jargon_full(&text));
            ExitCode::SUCCESS
        }
        "chunk-md" => {
            let path = match args.get(1) {
                Some(p) => p,
                None => {
                    eprintln!("Usage: pgnmi chunk-md <MARKDOWN_FILE> [--max-chunks 6]");
                    return ExitCode::from(2);
                }
            };
            let max_c: usize = arg_val(&args, "--max-chunks")
                .and_then(|v| v.parse().ok())
                .unwrap_or(6);
            match std::fs::read_to_string(path) {
                Ok(md) => {
                    let chunks = chunk_paper_sections(&md, "", max_c);
                    for (i, (sec, body)) in chunks.iter().enumerate() {
                        let preview: String = body.chars().take(120).collect();
                        println!("[{i}] {sec}: {preview}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Failed to read {path}: {e}");
                    ExitCode::from(2)
                }
            }
        }
        "watchdog-eval" => {
            let temp: f32 = arg_val(&args, "--temp").and_then(|v| v.parse().ok()).unwrap_or(52.0);
            let aer: u64 = arg_val(&args, "--aer").and_then(|v| v.parse().ok()).unwrap_or(0);
            let unindexed: u64 = arg_val(&args, "--unindexed").and_then(|v| v.parse().ok()).unwrap_or(0);
            let threshold: u64 = arg_val(&args, "--threshold").and_then(|v| v.parse().ok()).unwrap_or(25);
            let verdict = evaluate_watchdog(&HardwareSnapshot {
                coproc_reachable: true,
                max_temp_c: temp,
                total_aer_errors: aer,
                combined_power_w: 98.0,
                unindexed_papers: unindexed,
                missing_spaces: 0,
                drift_threshold: threshold,
            });
            println!(
                "overall={:?} should_sync={} alerts={} exit_code={}",
                verdict.overall,
                verdict.should_sync,
                verdict.alerts.len(),
                verdict.exit_code
            );
            for a in &verdict.alerts {
                println!("  [{:?}] {}: {}", a.severity, a.code, a.message);
            }
            if verdict.overall == Severity::Critical {
                ExitCode::from(1)
            } else {
                ExitCode::SUCCESS
            }
        }
        other => {
            eprintln!("Unknown subcommand: {other}");
            print_usage();
            ExitCode::from(2)
        }
    }
}
