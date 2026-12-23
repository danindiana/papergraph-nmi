#!/usr/bin/env python3
"""Generate publication-grade plots for PaperGraph NMI Phase I & Phase VI benchmarks."""
import json, os
import numpy as np

SESSION = "/home/baruch/programs/tenstorrent-greyskull-dev_20251023_031811/papergraph-nmi_spinoza_1797985506"
PLOTS = os.path.join(SESSION, "plots")
os.makedirs(PLOTS, exist_ok=True)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception as e:
    print("matplotlib unavailable:", e)
    HAS_MPL = False

gs = json.load(open(os.path.join(SESSION, "benchmarks/phase1_grayskull_results.json")))
wl = json.load(open(os.path.join(SESSION, "benchmarks/phase1_worlock_results.json")))
sp = json.load(open(os.path.join(SESSION, "benchmarks/phase1_spinoza_cpu_results.json")))
p6 = json.load(open(os.path.join(SESSION, "benchmarks/phase6_discovery_eval.json")))

if HAS_MPL:
    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#f1f5f9",
        "text.color": "#f1f5f9",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#334155",
        "font.size": 10,
    })

    # Plot 1: Phase I Hardware Throughput & Energy Efficiency (BGE-small & MiniLM, S=128)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=150)
    labels = [
        "Dual Grayskull\ne150 + e75\n(BFP8 HiFi2)",
        "Solo Grayskull\ne150\n(BFP8 HiFi2)",
        "Solo Grayskull\ne75\n(BFP8 HiFi2)",
        "NVIDIA RTX 3080\n(BF16)",
        "Ryzen 7 7700\nCPU (FP32)",
        "Ryzen 9 5950X\nCPU (FP32)",
    ]
    bge_pps = [2813.9, 1713.1, 1213.6, 2783.5, 49.7, 42.0]
    min_pps = [4037.3, 2216.8, 1772.9, 4047.3, 97.9, 80.0]
    bge_mj  = [38.82, 38.04, 34.75, 88.69, 1306.56, 2498.08]
    min_mj  = [25.35, 25.49, 20.21, 41.89, 664.00, 1313.02]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w/2, min_pps, w, label="all-MiniLM-L6-v2 (6L)", color="#38bdf8")
    b2 = ax1.bar(x + w/2, bge_pps, w, label="bge-small-en-v1.5 (12L)", color="#a78bfa")
    ax1.set_title("Phase I Throughput (Passages/sec, S=128) — Higher is Better", fontweight="bold", pad=12)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Passages / sec")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.legend(facecolor="#0f172a", edgecolor="#475569")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:,.0f}", (bar.get_x() + bar.get_width()/2, h),
                         ha="center", va="bottom", fontsize=7.5, color="#f8fafc", xytext=(0, 3), textcoords="offset points")

    e1 = ax2.bar(x - w/2, min_mj, w, label="all-MiniLM-L6-v2 (6L)", color="#34d399")
    e2 = ax2.bar(x + w/2, bge_mj, w, label="bge-small-en-v1.5 (12L)", color="#fbbf24")
    ax2.set_yscale("log")
    ax2.set_title("Energy per Embedding (mJ/emb, Log Scale) — Lower is Better", fontweight="bold", pad=12)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Millijoules / Embedding (log scale)")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.legend(facecolor="#0f172a", edgecolor="#475569")
    for bars in (e1, e2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f}" if h < 100 else f"{h:,.0f}", (bar.get_x() + bar.get_width()/2, h),
                         ha="center", va="bottom", fontsize=7.5, color="#f8fafc", xytext=(0, 3), textcoords="offset points")

    fig.suptitle("PaperGraph NMI Phase I — Dual Grayskull (e150 + e75) vs RTX 3080 & Ryzen CPUs (RTX 5080 100% Free for LLM Ingestion)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "phase1_hardware_throughput_energy.png"), dpi=150)
    plt.close()

    # Plot 2: Precision Fidelity vs FP32 & 4D-DRAM vs 2D-L1 Optimization Gain
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)
    profs = ["bf16_hifi4", "bf16_hifi2", "mixed_bfp8_ffn", "bfp8_hifi2", "bfp8_lofi"]
    for mname, col in [("all-MiniLM-L6-v2", "#38bdf8"), ("e5-small-v2", "#34d399"), ("bge-small-en-v1.5", "#c084fc")]:
        ys = [next(f["mean_cos"] for f in gs["fidelity"] if f["model"] == mname and f["profile"] == p) for p in profs]
        ax1.plot(profs, ys, marker="o", linewidth=2.2, markersize=7, label=mname, color=col)
    ax1.set_ylim(0.985, 1.001)
    ax1.axhline(0.995, color="#f59e0b", linestyle="--", linewidth=1.2, label="0.995 Fidelity Target")
    ax1.set_title("Grayskull e150 Cosine Fidelity vs PyTorch FP32", fontweight="bold")
    ax1.set_ylabel("Mean Cosine Similarity vs FP32")
    ax1.tick_params(axis="x", rotation=18)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(facecolor="#0f172a", edgecolor="#475569")

    opt_labels = ["v1: 4D DRAM\n(MiniLM Dual)", "v2: 2D Grid + L1\n(MiniLM Dual)", "v1: 4D DRAM\n(BGE-small Dual)", "v2: 2D Grid + L1\n(BGE-small Dual)"]
    opt_vals = [494.5, 4037.3, 257.3, 2813.9]
    opt_cols = ["#64748b", "#38bdf8", "#64748b", "#a78bfa"]
    bars = ax2.bar(opt_labels, opt_vals, color=opt_cols, width=0.55)
    ax2.set_title("Dual-Card Speedup: 4D DRAM -> 2D Full-Grid L1 SRAM", fontweight="bold")
    ax2.set_ylabel("Passages / sec (S=128)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, tag in zip(bars, ["1.0x", "8.2x!", "1.0x", "10.9x!"]):
        h = bar.get_height()
        ax2.annotate(f"{h:,.0f}\n({tag})", (bar.get_x() + bar.get_width()/2, h),
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#f8fafc", xytext=(0, 3), textcoords="offset points")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "phase1_precision_and_optimization.png"), dpi=150)
    plt.close()

    # Plot 3: Phase VI Discovery Evaluation (AUROC & 7-Space Index Coverage)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)
    b1 = p6["benchmark1_46_discovery_pairs"]
    methods = ["Lexical\nBaseline", "Naive Domain\nSVD (DOM=4)", "Raw Grayskull\nMechanism Emb", "Calibrated ABTT\nNMI (Grayskull)"]
    aurocs = [b1["distinct_pair_auroc_lexical_baseline"], 0.5833, b1["distinct_pair_auroc_mech_semantic"], b1["distinct_pair_auroc_nmi"]]
    cols = ["#94a3b8", "#f87171", "#38bdf8", "#34d399"]
    bars = ax1.bar(methods, aurocs, color=cols, width=0.55)
    ax1.set_ylim(0.0, 1.05)
    ax1.axhline(0.5, color="#64748b", linestyle=":", linewidth=1.2)
    ax1.set_title("Phase VI Discovery Evaluation (Distinct Mechanism Pairs AUROC)", fontweight="bold")
    ax1.set_ylabel("AUROC (Higher is Better)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars:
        h = bar.get_height()
        ax1.annotate(f"{h:.4f}", (bar.get_x() + bar.get_width()/2, h),
                     ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#f8fafc", xytext=(0, 4), textcoords="offset points")

    spaces = p6["index_status"]["spaces"]
    sp_names = list(spaces.keys())
    sp_counts = [spaces[s]["count"] for s in sp_names]
    y = np.arange(len(sp_names))
    hb = ax2.barh(y, sp_counts, color="#818cf8")
    ax2.set_yticks(y); ax2.set_yticklabels(sp_names)
    ax2.invert_yaxis()
    ax2.set_title("Live PGIS 7-Space Neural Index (439,667 Vectors in 190.5s)", fontweight="bold")
    ax2.set_xlabel("Indexed Vectors (384-d float16)")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    for bar in hb:
        w_val = bar.get_width()
        ax2.annotate(f" {w_val:,}", (w_val, bar.get_y() + bar.get_height()/2),
                     va="center", ha="left", fontsize=8.5, color="#f8fafc")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "phase6_nmi_discovery_and_coverage.png"), dpi=150)
    plt.close()
    print("Generated 3 PNG plots in", PLOTS)
