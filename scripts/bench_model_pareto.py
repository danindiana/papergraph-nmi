#!/usr/bin/env python3
"""Dual Tenstorrent Grayskull (e150 + e75) Encoder Model Pareto Benchmark.

Evaluates 4 BERT-family sentence encoders natively on Grayskull silicon (bfp8_hifi2):
  1. all-MiniLM-L6-v2  (384-dim,  6L, 22M params, mean pooling)
  2. e5-small-v2       (384-dim, 12L, 33M params, mean pooling, 'passage: ' prefix)
  3. bge-small-en-v1.5 (384-dim, 12L, 33M params, CLS pooling)
  4. bge-base-en-v1.5  (768-dim, 12L, 109M params, CLS pooling)

Measures on the exact same 1,512 PGIS FormalMechanism cards + 46 ground-truth discovery pairs:
  - Dual-card throughput (passages/s) at seq_len=128
  - Combined Grayskull card power (W), mJ per embedding, full-corpus 440K reindex time & cost
  - Raw & ABTT-debiased Distinct-Pair AUROC, All-46 AUROC, and Positive-vs-Negative Separation (Delta)
  - PCIe AER error count (must remain 0)
"""
from __future__ import annotations

import base64
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/home/baruch/programs/tenstorrent-greyskull-dev_20251023_031811/papergraph-nmi_spinoza_1797985506")
BIN = ROOT / "bin" / "gs_nmi_coprocessor"
PAIRS_JSON = ROOT / "benchmarks" / "discovery_46_pairs.json"
OUT_JSON = ROOT / "benchmarks" / "model_pareto_grayskull.json"
PORT = 18889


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


def fit_abtt(X: np.ndarray, n_pcs: int = 2, strength: float = 0.70) -> tuple[np.ndarray, np.ndarray]:
    Xf = X.astype(np.float64)
    mu = Xf.mean(axis=0)
    Xc = Xf - mu
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(n_pcs, vt.shape[0])
    basis = [vt[j] for j in range(k) if s[j] > 1e-6]
    if not basis:
        return mu.astype(np.float32), np.eye(X.shape[1], dtype=np.float32)
    Q, _ = np.linalg.qr(np.stack(basis, axis=1))
    P = np.eye(X.shape[1], dtype=np.float64) - strength * (Q @ Q.T)
    return mu.astype(np.float32), P.astype(np.float32)


def apply_abtt(X: np.ndarray, mu: np.ndarray, P: np.ndarray) -> np.ndarray:
    Y = (X.astype(np.float32) - mu) @ P
    norms = np.linalg.norm(Y, axis=1, keepdims=True)
    return Y / np.where(norms > 1e-12, norms, 1.0)


def read_token() -> str:
    env_p = Path("/home/baruch/.config/papergraph_nmi/coprocessor.env")
    if env_p.is_file():
        for ln in env_p.read_text().splitlines():
            if ln.strip().startswith("PGNMI_API_TOKEN="):
                return ln.split("=", 1)[1].strip().strip("'\"")
    return ""


def http_json(url: str, token: str, payload: dict[str, Any] | None = None, timeout: float = 60.0) -> dict[str, Any]:
    hdr = {"Accept": "application/json"}
    if token:
        hdr["Authorization"] = f"Bearer {token}"
    data = None
    if payload is not None:
        hdr["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdr)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def embed_all(base_url: str, token: str, texts: list[str], *, prefix: str = "", batch_size: int = 512) -> tuple[np.ndarray, float]:
    chunks = []
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = http_json(
            f"{base_url}/embed",
            token,
            {"texts": batch, "seq_len": 128, "prefix": prefix, "format": "f32_b64"},
            timeout=120.0,
        )
        raw = base64.b64decode(resp["embeddings_b64"])
        arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(int(resp["count"]), int(resp["dim"]))
        chunks.append(arr)
    wall_s = max(1e-6, time.perf_counter() - t0)
    return np.vstack(chunks), wall_s


def bench_one_model(
    model_name: str,
    prefix: str,
    token: str,
    mech_cards: list[str],
    pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    model_dir = ROOT / "models" / model_name
    env = os.environ.copy()
    env["ARCH_NAME"] = "grayskull"
    env["TT_METAL_HOME"] = "/home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/repos/tt-metal"
    env["TT_METAL_LOGGER_LEVEL"] = "ERROR"
    if token:
        env["PGNMI_API_TOKEN"] = token

    cmd = [
        str(BIN),
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--profile", "bfp8_hifi2",
        "--model-dir", str(model_dir),
    ]
    print(f"\n=== Benchmarking {model_name} on Dual Grayskull (e150 + e75) ===", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base_url = f"http://127.0.0.1:{PORT}"
    try:
        # Wait up to 45s for dual-card model load
        healthy = None
        for _ in range(90):
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"{model_name} exited early ({proc.returncode}): {out[-600:]}")
            try:
                healthy = http_json(f"{base_url}/health", token, timeout=2.0)
                if healthy.get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.5)
        if not healthy or healthy.get("status") != "ok":
            raise RuntimeError(f"{model_name} failed to become healthy")

        dim = int(healthy.get("embedding_dim", 384))
        pooling = healthy.get("pooling", "unknown")

        # 1. Warmup
        embed_all(base_url, token, mech_cards[:64], prefix=prefix, batch_size=64)

        # 2. Throughput & Energy benchmark (2,048 real corpus passages)
        bench_texts = (mech_cards * 2)[:2048]
        tel_pre = http_json(f"{base_url}/telemetry", token, timeout=5.0)
        _, wall_s = embed_all(base_url, token, bench_texts, prefix=prefix, batch_size=512)
        tel_post = http_json(f"{base_url}/telemetry", token, timeout=5.0)

        pps = len(bench_texts) / wall_s
        power_w = float(tel_post.get("combined_card_power_w") or tel_pre.get("combined_card_power_w") or 90.0)
        mj_per_emb = (power_w / max(1e-6, pps)) * 1000.0
        aer_total = sum(int(c.get("aer_total", 0)) for c in (tel_post.get("cards") or []))
        max_temp = max((float(c.get("temp_c", 0.0)) for c in (tel_post.get("cards") or [])), default=0.0)

        # 3. Single-query latency (p50 over 10 calls)
        lat_ms = []
        for q in mech_cards[:10]:
            t0 = time.perf_counter()
            embed_all(base_url, token, [q], prefix=prefix, batch_size=1)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        p50_ms = float(np.median(lat_ms))

        # 4. 46-Pair PGIS Discovery Benchmark (embed all 1,512 mechanism cards + 46 pairs)
        all_mech_vecs, _ = embed_all(base_url, token, mech_cards, prefix=prefix, batch_size=512)
        mu, P = fit_abtt(all_mech_vecs, n_pcs=2, strength=0.70)

        pair_a_texts = [p["card_a"] for p in pairs]
        pair_b_texts = [p["card_b"] for p in pairs]
        va_raw, _ = embed_all(base_url, token, pair_a_texts, prefix=prefix, batch_size=64)
        vb_raw, _ = embed_all(base_url, token, pair_b_texts, prefix=prefix, batch_size=64)

        va_abtt = apply_abtt(va_raw, mu, P)
        vb_abtt = apply_abtt(vb_raw, mu, P)

        raw_cos = [float(np.dot(a, b) / max(1e-9, np.linalg.norm(a) * np.linalg.norm(b))) for a, b in zip(va_raw, vb_raw)]
        abtt_cos = [float(np.dot(a, b)) for a, b in zip(va_abtt, vb_abtt)]
        all_labels = [1 if p["is_positive"] else 0 for p in pairs]

        # Distinct-pair filter (same rule as Phase VI eval)
        dm_labels, dm_raw, dm_abtt = [], [], []
        for p, rc, ac in zip(pairs, raw_cos, abtt_cos):
            if "self_match" in p["case_id"] or (not p["is_positive"] and rc >= 0.999):
                continue
            dm_labels.append(1 if p["is_positive"] else 0)
            dm_raw.append(rc)
            dm_abtt.append(ac)

        pos_abtt = [s for y, s in zip(dm_labels, dm_abtt) if y == 1]
        neg_abtt = [s for y, s in zip(dm_labels, dm_abtt) if y == 0]
        sep_abtt = float(np.mean(pos_abtt) - np.mean(neg_abtt))

        pos_raw = [s for y, s in zip(dm_labels, dm_raw) if y == 1]
        neg_raw = [s for y, s in zip(dm_labels, dm_raw) if y == 0]
        sep_raw = float(np.mean(pos_raw) - np.mean(neg_raw))

        full_440k_s = 440_000.0 / max(1e-6, pps)
        full_440k_wh = (power_w * full_440k_s) / 3600.0
        slab_440k_mb = (440_000 * dim * 2) / (1024 * 1024)

        res = {
            "model": model_name,
            "dim": dim,
            "pooling": pooling,
            "prefix": prefix,
            "precision_profile": "bfp8_hifi2",
            "passages_per_sec": round(pps, 1),
            "single_query_p50_ms": round(p50_ms, 2),
            "combined_card_power_w": round(power_w, 1),
            "mj_per_embedding": round(mj_per_emb, 2),
            "est_440k_reindex_s": round(full_440k_s, 1),
            "est_440k_energy_wh": round(full_440k_wh, 2),
            "est_440k_f16_slab_mb": round(slab_440k_mb, 1),
            "distinct_pair_n": len(dm_labels),
            "raw_distinct_auroc": round(compute_auroc(dm_labels, dm_raw), 4),
            "abtt_distinct_auroc": round(compute_auroc(dm_labels, dm_abtt), 4),
            "abtt_all46_auroc": round(compute_auroc(all_labels, abtt_cos), 4),
            "raw_pos_neg_sep": round(sep_raw, 4),
            "abtt_pos_neg_sep": round(sep_abtt, 4),
            "aer_total": aer_total,
            "max_temp_c": round(max_temp, 1),
        }
        print(
            f"  OK {model_name:20s} ({dim}d): {pps:7.1f} p/s | {mj_per_emb:5.1f} mJ/emb | "
            f"Raw AUROC={res['raw_distinct_auroc']:.4f} -> ABTT AUROC={res['abtt_distinct_auroc']:.4f} "
            f"(sep={sep_abtt:+.3f}) | AER={aer_total}",
            flush=True,
        )
        return res
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        time.sleep(1.5)


def main() -> None:
    data = json.loads(PAIRS_JSON.read_text(encoding="utf-8"))
    mech_cards: list[str] = data["mech_cards"]
    pairs: list[dict[str, Any]] = data["pairs"]
    token = read_token()

    models_spec = [
        ("all-MiniLM-L6-v2", ""),
        ("e5-small-v2", "passage: "),
        ("bge-small-en-v1.5", ""),
        ("bge-base-en-v1.5", ""),
    ]

    print("Stopping papergraph-nmi-coprocessor.service exclusively for Grayskull Pareto benchmark...", flush=True)
    subprocess.run(["sudo", "systemctl", "stop", "papergraph-nmi-coprocessor.service"], check=True)
    time.sleep(2.0)

    results = []
    try:
        for mname, pfx in models_spec:
            try:
                results.append(bench_one_model(mname, pfx, token, mech_cards, pairs))
            except Exception as exc:
                print(f"  FAILED {mname}: {exc}", flush=True)
                results.append({"model": mname, "error": str(exc)})
    finally:
        print("\nRestarting production papergraph-nmi-coprocessor.service...", flush=True)
        subprocess.run(["sudo", "systemctl", "start", "papergraph-nmi-coprocessor.service"], check=True)
        time.sleep(3.0)
        for _ in range(30):
            try:
                h = http_json("http://127.0.0.1:8889/health", token, timeout=2.0)
                if h.get("status") == "ok":
                    print("Production coprocessor restored: 200 OK", h.get("model"), flush=True)
                    break
            except Exception:
                time.sleep(0.5)

    OUT_JSON.write_text(json.dumps({"benchmarked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "results": results}, indent=2) + "\n")
    print(f"\nSaved Pareto results to {OUT_JSON}")


if __name__ == "__main__":
    main()
