#!/usr/bin/env python3
"""Phase VI Quantitative Evaluation: PaperGraph Neural Mechanism Index (NMI) vs Previous PGIS Discovery Sessions.

Evaluates:
  1. All 46 ground-truth mechanism pairs across the 4 PGIS discovery benchmark tiers:
       - D_REGRESSION_V1_SUITE (8 cases)
       - D_REGRESSION_V2_SUITE (12 cases)
       - D_WAVE3_KNOWLEDGE_WIRING_SUITE (10 cases)
       - D_UNSEEN_V3_SUITE (16 cases)
     Measures AUROC, AP, mean NMI cosine by disposition class, lexical-trap rejection,
     and Recall@K / MRR when retrieving mechanism B from mechanism A.
  2. Cross-Domain Analogy Discovery (NMI domain-debiased vs raw semantic):
     Measures cross-domain discipline diversity and novel unlinked analogy candidates.
  3. Counterevidence & Failure-Condition Retrieval (hybrid neural-symbolic vs symbolic-only)
     on 12 scientific hypotheses including semantic paraphrases.
  4. Mechanism Composition Candidate Discovery (output->input neural+symbolic alignment).
  5. Live MCP Streamable HTTP JSON-RPC latency (p50/p95 ms) for all 7 new tools + PGIS RSS.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/home/jeb/programs/python_programs/paper_processor")

from pgis.config import PGISConfig
from pgis.processor_benchmark import (
    D_REGRESSION_V1_SUITE,
    D_REGRESSION_V2_SUITE,
    D_WAVE3_KNOWLEDGE_WIRING_SUITE,
)
from pgis.retrieval import RetrievalService
from pgis.wave4_generalization_v3 import D_UNSEEN_V3_SUITE


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def token_jaccard(a: str, b: str) -> float:
    ta = {w for w in a.lower().replace("-", " ").split() if len(w) >= 3}
    tb = {w for w in b.lower().replace("-", " ").split() if len(w) >= 3}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/phase6_eval_results.json")
    cfg = PGISConfig.from_env(require_neo4j_password=False)
    retrieval = RetrievalService(cfg)
    tok = cfg.api_token
    mcp_url = f"http://127.0.0.1:{cfg.port}/mcp"
    hdr = {
        "Authorization": f"Bearer {tok}",
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }

    def call_mcp_live(tool: str, args: dict[str, Any], rid: int = 1) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        req = urllib.request.Request(
            mcp_url,
            data=json.dumps(
                {"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": tool, "arguments": args}}
            ).encode(),
            headers=hdr,
        )
        raw = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert not raw["result"].get("isError"), f"{tool} failed: {raw}"
        return json.loads(raw["result"]["content"][0]["text"]), dt_ms

    # ── 1. Live MCP Tools/List & All 7 Tools Smoke Verification ──────────────
    req_list = urllib.request.Request(
        mcp_url,
        data=json.dumps({"jsonrpc": "2.0", "id": 100, "method": "tools/list", "params": {}}).encode(),
        headers=hdr,
    )
    tools_list = json.loads(urllib.request.urlopen(req_list, timeout=15).read().decode())["result"]["tools"]
    tool_names = [t["name"] for t in tools_list]
    print(f"=== LIVE PGIS MCP Server: {len(tool_names)} tools active ===")

    status_res, status_ms = call_mcp_live("neural_index_status", {"include_telemetry": True}, 101)
    print(
        f"  neural_index_status: {status_res['total_vectors']:,} vectors, "
        f"{status_res['total_disk_mb']} MB, coverage={status_res['abstract_coverage_pct']}%, "
        f"cards={status_res['coprocessor_telemetry'].get('combined_card_power_w')} W ({status_ms:.1f} ms)"
    )

    # ── 2. Benchmark 1: 46 Ground-Truth PGIS Discovery Mechanism Pairs ─────
    print("\n=== Benchmark 1: 46 Previous PGIS Discovery Session Mechanism Pairs ===")
    tiers = [
        ("D_regression_v1", D_REGRESSION_V1_SUITE),
        ("D_regression_v2", D_REGRESSION_V2_SUITE),
        ("D_wave3_knowledge_wiring", D_WAVE3_KNOWLEDGE_WIRING_SUITE),
        ("D_unseen_v3_frozen", D_UNSEEN_V3_SUITE),
    ]
    positive_disps = {"symbolically_equivalent", "conditionally_equivalent", "structurally_analogous"}
    all_labels: list[int] = []
    nmi_scores: list[float] = []
    mech_scores: list[float] = []
    lex_scores: list[float] = []
    by_disp: dict[str, list[float]] = {}
    pair_details: list[dict[str, Any]] = []
    recall5_hits = 0
    recall10_hits = 0
    mrr_sum = 0.0
    pos_total = 0

    for tname, suite in tiers:
        for case in suite:
            ma = retrieval._resolve_seed_mechanism(case.mechanism_a)
            mb = retrieval._resolve_seed_mechanism(case.mechanism_b)
            # Get NMI & mechanism vectors (from store if resolved, else live Grayskull embed)
            def _get_vecs(label: str, resolved: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray]:
                mid = (resolved or {}).get("mechanism_id") or ""
                nv = retrieval.nmi_store.get_vector_for_mechanism("nmi_analogies", mid) if mid else None
                mv = retrieval.nmi_store.get_vector_for_mechanism("mechanisms", mid) if mid else None
                if nv is not None:
                    v_nmi = nv[0]
                else:
                    v_nmi, _ = retrieval._embed_query_vec(label, is_bge_query=False, debias_nmi=True)
                if mv is not None:
                    v_mech = mv[0]
                else:
                    v_mech, _ = retrieval._embed_query_vec(label, is_bge_query=True, debias_nmi=False)
                return v_nmi, v_mech

            va_nmi, va_mech = _get_vecs(case.mechanism_a, ma)
            vb_nmi, vb_mech = _get_vecs(case.mechanism_b, mb)
            s_nmi = float(np.dot(va_nmi, vb_nmi) / max(1e-9, np.linalg.norm(va_nmi) * np.linalg.norm(vb_nmi)))
            s_mech = float(np.dot(va_mech, vb_mech) / max(1e-9, np.linalg.norm(va_mech) * np.linalg.norm(vb_mech)))
            s_lex = token_jaccard(case.mechanism_a, case.mechanism_b)
            is_pos = 1 if case.expected_disposition in positive_disps else 0

            all_labels.append(is_pos)
            nmi_scores.append(s_nmi)
            mech_scores.append(s_mech)
            lex_scores.append(s_lex)
            by_disp.setdefault(case.expected_disposition, []).append(s_nmi)

            rank_in_nmi = None
            if is_pos and mb and mb.get("mechanism_id"):
                pos_total += 1
                sim_res, _ = retrieval.mechanism_similarity(case.mechanism_a, limit=25, use_nmi_space=True)
                target_mid = mb["mechanism_id"]
                for r_idx, item in enumerate(sim_res.get("analogous_mechanisms") or [], start=1):
                    if item["mechanism_id"] == target_mid:
                        rank_in_nmi = r_idx
                        break
                if rank_in_nmi is not None:
                    if rank_in_nmi <= 5:
                        recall5_hits += 1
                    if rank_in_nmi <= 10:
                        recall10_hits += 1
                    mrr_sum += 1.0 / rank_in_nmi

            pair_details.append(
                {
                    "tier": tname,
                    "case_id": case.case_id,
                    "mechanism_a": case.mechanism_a,
                    "mechanism_b": case.mechanism_b,
                    "expected_disposition": case.expected_disposition,
                    "is_positive_analogy": bool(is_pos),
                    "nmi_cosine": round(s_nmi, 4),
                    "mech_cosine": round(s_mech, 4),
                    "lexical_jaccard": round(s_lex, 4),
                    "retrieval_rank": rank_in_nmi,
                }
            )

    auroc_nmi = compute_auroc(all_labels, nmi_scores)
    auroc_mech = compute_auroc(all_labels, mech_scores)
    auroc_lex = compute_auroc(all_labels, lex_scores)
    # Distinct-mechanism AUROC (excludes exact self-alias guard tests like MCTS<->MCTS / DPO<->DPO / IMC<->In-memory Computing)
    dm_labels, dm_nmi, dm_mech, dm_lex = [], [], [], []
    for c in pair_details:
        if "self_match" in c["case_id"] or (not c["is_positive_analogy"] and c["mech_cosine"] >= 0.999):
            continue
        dm_labels.append(1 if c["is_positive_analogy"] else 0)
        dm_nmi.append(c["nmi_cosine"])
        dm_mech.append(c["mech_cosine"])
        dm_lex.append(c["lexical_jaccard"])
    auroc_dm_nmi = compute_auroc(dm_labels, dm_nmi)
    auroc_dm_mech = compute_auroc(dm_labels, dm_mech)
    auroc_dm_lex = compute_auroc(dm_labels, dm_lex)
    print(f"  46-case All AUROC: NMI={auroc_nmi:.4f} | Mechanism-Emb={auroc_mech:.4f} | Lexical={auroc_lex:.4f}")
    print(f"  Distinct-Pair AUROC (n={len(dm_labels)}): NMI={auroc_dm_nmi:.4f} | Mechanism-Emb={auroc_dm_mech:.4f} | Lexical={auroc_dm_lex:.4f}")
    for disp, vals in sorted(by_disp.items()):
        print(f"    {disp:28s}: n={len(vals):2d}, mean_nmi_cos={np.mean(vals):.4f}")
    if pos_total > 0:
        print(
            f"  Positive-pair NMI retrieval (n={pos_total}): "
            f"Recall@5={recall5_hits}/{pos_total} ({100*recall5_hits/pos_total:.1f}%), "
            f"Recall@10={recall10_hits}/{pos_total} ({100*recall10_hits/pos_total:.1f}%), "
            f"MRR={mrr_sum/pos_total:.4f}"
        )

    # ── 3. Benchmark 2: Cross-Domain Analogy Discovery ─────────────────────
    print("\n=== Benchmark 2: Cross-Domain Mathematical Analogy Discovery ===")
    xdom_seeds = [
        ("Softmax", "machine_learning"),
        ("Boltzmann distribution", "statistical_physics"),
        ("Drift-Diffusion Model", "cognitive_neuroscience"),
        ("Score-Based Generative Diffusion", "machine_learning"),
        ("Kalman Filter", "control_theory"),
        ("Variational Free Energy", "statistical_physics"),
        ("Replicator Dynamics", "evolutionary_biology"),
        ("Graph Laplacian", "graph_theory"),
    ]
    xdom_reports = []
    for seed_name, src_dom in xdom_seeds:
        res, dt = call_mcp_live(
            "cross_domain_search",
            {"query_or_mechanism": seed_name, "source_domain": src_dom, "limit": 10},
            200,
        )
        analogies = res.get("cross_domain_analogies") or []
        strict_cnt = sum(1 for a in analogies if a.get("strictly_disjoint_domain"))
        novel_cnt = sum(1 for a in analogies if a.get("novel_unlinked_analogy"))
        top3 = [(a["name"][:40], a["primary_discipline"], a["nmi_analogy_score"]) for a in analogies[:3]]
        print(
            f"  {seed_name:34s} (excl {src_dom:20s}): "
            f"{res['distinct_target_domains_reached']:2d} domains, strict={strict_cnt}/10, novel={novel_cnt}, {dt:.1f} ms | top1={top3[0] if top3 else None}"
        )
        xdom_reports.append(
            {
                "seed": seed_name,
                "source_domain": src_dom,
                "distinct_target_domains": res["distinct_target_domains_reached"],
                "strict_cross_domain_count": strict_cnt,
                "novel_unlinked_count": novel_cnt,
                "latency_ms": round(dt, 2),
                "top3": top3,
            }
        )

    # ── 4. Benchmark 3: Counterevidence Recall (Hybrid Neural-Symbolic vs Symbolic) ─
    print("\n=== Benchmark 3: Counterevidence & Failure-Condition Retrieval ===")
    ce_queries = [
        "gradient descent fails to converge on non-convex saddle landscapes",
        "softmax translation invariance violates divisive normalization",
        "overparameterized neural networks fail to generalize under distribution shift",
        "linear Gaussian Kalman filter breaks down under heavy-tailed non-Gaussian noise",
        "mean-field variational inference underestimates posterior variance",
        "transformer self-attention quadratic memory scaling bottleneck on long sequences",
        "stochastic approximation diverges without gradient clipping",
        "drift-diffusion model fails for multi-alternative choice tasks",
        "experimental replication fails when linear response assumptions break down",
        "quantum error correction threshold violated by correlated noise",
        "reinforcement learning off-policy bootstrapping deadly triad divergence",
        "graph neural network oversmoothing degrades deep node classification",
    ]
    ce_sym_nonempty = 0
    ce_hyb_nonempty = 0
    ce_sym_total = 0
    ce_hyb_total = 0
    ce_lats = []
    ce_samples = []
    for qi, q in enumerate(ce_queries):
        sym_r, _ = call_mcp_live("find_counterevidence", {"claim_or_topic": q, "limit": 10}, 300 + qi)
        sym_cnt = len(sym_r.get("limitations_and_failure_modes") or []) + len(sym_r.get("critiques_and_open_questions") or [])
        hyb_r, dt = call_mcp_live("counterevidence_search", {"claim_or_topic": q, "limit": 10, "hybrid": True}, 400 + qi)
        hyb_cnt = int(hyb_r.get("count", 0))
        if sym_cnt > 0:
            ce_sym_nonempty += 1
        if hyb_cnt > 0:
            ce_hyb_nonempty += 1
        ce_sym_total += sym_cnt
        ce_hyb_total += hyb_cnt
        ce_lats.append(dt)
        ce_samples.append(
            {
                "query": q,
                "symbolic_hits": sym_cnt,
                "hybrid_neural_hits": hyb_cnt,
                "predicates": hyb_r.get("predicate_breakdown", {}),
                "latency_ms": round(dt, 2),
                "top1_subject": (hyb_r.get("counterevidence") or [{}])[0].get("subject", "")[:80],
            }
        )
    print(
        f"  12 failure-condition queries: Symbolic non-empty={ce_sym_nonempty}/12 (avg {ce_sym_total/12:.1f} hits) | "
        f"Grayskull Hybrid non-empty={ce_hyb_nonempty}/12 (avg {ce_hyb_total/12:.1f} hits, p50={np.percentile(ce_lats, 50):.1f} ms)"
    )

    # ── 5. Benchmark 4: Composition Candidates ─────────────────────────────
    print("\n=== Benchmark 4: Mechanism Composition Candidates ===")
    comp_seeds = ["Softmax", "Boltzmann distribution", "Drift-Diffusion Model", "Variational Free Energy", "Kalman Filter"]
    comp_reports = []
    for ci, cname in enumerate(comp_seeds):
        cr, dt = call_mcp_live(
            "composition_candidates", {"mechanism_or_goal": cname, "direction": "both", "limit": 8}, 500 + ci
        )
        cands = cr.get("composition_candidates") or []
        top3 = [(c["composition_direction"], c["name"][:40], c["composition_score"]) for c in cands[:3]]
        print(f"  {cname:26s}: {len(cands)} candidates ({dt:.1f} ms) | top1={top3[0] if top3 else None}")
        comp_reports.append({"seed": cname, "count": len(cands), "latency_ms": round(dt, 2), "top3": top3})

    # ── 6. Benchmark 5: Live MCP Tool Latency & PGIS RSS Audit ─────────────
    print("\n=== Benchmark 5: Live End-to-End MCP JSON-RPC Latency & RSS Audit ===")
    lat_bench_specs = [
        ("neural_search_hybrid", "neural_search", {"query": "free energy minimization exponential family", "space": "all", "limit": 10, "hybrid": True}),
        ("neural_search_passages", "neural_search", {"query": "renormalization group critical exponents scaling", "space": "passages", "limit": 10, "hybrid": False}),
        ("neural_search_equations", "neural_search", {"query": "exp(-E_i / (k_B T)) partition function", "space": "equations", "limit": 10, "hybrid": False}),
        ("mechanism_similarity", "mechanism_similarity", {"mechanism_or_query": "Softmax", "limit": 10}),
        ("cross_domain_search", "cross_domain_search", {"query_or_mechanism": "Drift-Diffusion Model", "source_domain": "cognitive_neuroscience", "limit": 10}),
        ("counterevidence_search", "counterevidence_search", {"claim_or_topic": "gradient descent convergence failure", "limit": 10, "hybrid": True}),
        ("composition_candidates", "composition_candidates", {"mechanism_or_goal": "Softmax", "direction": "both", "limit": 10}),
        ("neural_index_status", "neural_index_status", {"include_telemetry": True}),
    ]
    lat_summary = {}
    for label, tname, args in lat_bench_specs:
        # Cold (uncached unique query suffix where applicable) + 5 warm repeats
        cold_args = dict(args)
        for k in ("query", "claim_or_topic"):
            if k in cold_args:
                cold_args[k] = cold_args[k] + f" bench_{int(time.time())}"
        _, cold_ms = call_mcp_live(tname, cold_args, 600)
        warm_lats = []
        for r in range(5):
            _, wms = call_mcp_live(tname, args, 610 + r)
            warm_lats.append(wms)
        lat_summary[label] = {
            "cold_ms": round(cold_ms, 2),
            "warm_p50_ms": round(float(np.percentile(warm_lats, 50)), 2),
            "warm_p95_ms": round(float(np.percentile(warm_lats, 95)), 2),
        }
        print(f"  {label:26s}: cold={cold_ms:6.2f} ms | warm p50={lat_summary[label]['warm_p50_ms']:5.2f} ms | p95={lat_summary[label]['warm_p95_ms']:5.2f} ms")

    # Measure live pgis.service RSS
    rss_mb = None
    try:
        pid = subprocess.check_output(["systemctl", "show", "-p", "MainPID", "--value", "pgis.service"]).decode().strip()
        if pid and pid != "0":
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss_mb = round(int(line.split()[1]) / 1024.0, 1)
                        break
    except Exception:
        pass
    print(f"  Live pgis.service RSS after full 439K-vector NMI evaluation: {rss_mb} MiB (limit: 8,192 MiB)")

    report = {
        "live_mcp_tool_count": len(tool_names),
        "live_mcp_tools": tool_names,
        "index_status": status_res,
        "pgis_service_rss_mb": rss_mb,
        "benchmark1_46_discovery_pairs": {
            "total_cases": len(all_labels),
            "positive_cases": sum(all_labels),
            "negative_cases": len(all_labels) - sum(all_labels),
            "auroc_nmi": round(auroc_nmi, 4),
            "auroc_mech_semantic": round(auroc_mech, 4),
            "auroc_lexical_baseline": round(auroc_lex, 4),
            "distinct_pair_count": len(dm_labels),
            "distinct_pair_auroc_nmi": round(auroc_dm_nmi, 4),
            "distinct_pair_auroc_mech_semantic": round(auroc_dm_mech, 4),
            "distinct_pair_auroc_lexical_baseline": round(auroc_dm_lex, 4),
            "mean_nmi_by_disposition": {k: round(float(np.mean(v)), 4) for k, v in by_disp.items()},
            "positive_retrieval_recall_at_5": round(recall5_hits / max(1, pos_total), 4),
            "positive_retrieval_recall_at_10": round(recall10_hits / max(1, pos_total), 4),
            "positive_retrieval_mrr": round(mrr_sum / max(1, pos_total), 4),
            "cases": pair_details,
        },
        "benchmark2_cross_domain": xdom_reports,
        "benchmark3_counterevidence": {
            "queries": len(ce_queries),
            "symbolic_nonempty": ce_sym_nonempty,
            "hybrid_neural_nonempty": ce_hyb_nonempty,
            "symbolic_avg_hits": round(ce_sym_total / len(ce_queries), 2),
            "hybrid_neural_avg_hits": round(ce_hyb_total / len(ce_queries), 2),
            "hybrid_p50_ms": round(float(np.percentile(ce_lats, 50)), 2),
            "samples": ce_samples,
        },
        "benchmark4_composition": comp_reports,
        "benchmark5_live_mcp_latency": lat_summary,
    }

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved Phase VI evaluation report -> {out_path}")
    retrieval.shutdown()


if __name__ == "__main__":
    main()
