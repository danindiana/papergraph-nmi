#!/usr/bin/env python3
"""Precision Ablation (bge-base-en-v1.5 BF16-HiFi2 & Mixed-BFP8-FFN) + MiniLM+BGE-small Ensemble Benchmark
on Dual Tenstorrent Grayskull (e150 + e75).

Answers two key scientific questions from the 4-model Pareto benchmark:
  1. Does running 768-dim `bge-base-en-v1.5` at `bf16_hifi2` or `mixed_bfp8_ffn` recover its
     representation cone vs `bfp8_hifi2` (which dropped ABTT AUROC to 0.6511)?
  2. Does a late-fusion ensemble of `bge-small-en-v1.5` (384d, 0.9147) + `all-MiniLM-L6-v2`
     (384d, 0.8533) push Distinct-Pair AUROC even higher (e.g., > 0.92-0.93)?

Safely stops `papergraph-nmi-coprocessor.service` for exclusive Grayskull access and ALWAYS
restarts it in `finally`.
"""
from __future__ import annotations

import base64
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/home/baruch/programs/tenstorrent-greyskull-dev_20251023_031811/papergraph-nmi_spinoza_1797985506")
BIN = ROOT / "bin" / "gs_nmi_coprocessor"
PAIRS_JSON = ROOT / "benchmarks" / "discovery_46_pairs.json"
OUT_JSON = ROOT / "benchmarks" / "precision_ensemble_ablation.json"
PORT = 18890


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


def embed_all(base_url: str, token: str, texts: list[str], *, batch_size: int = 256) -> tuple[np.ndarray, float]:
    chunks = []
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = http_json(
            f"{base_url}/embed",
            token,
            {"texts": batch, "seq_len": 128, "prefix": "", "format": "f32_b64"},
            timeout=120.0,
        )
        raw = base64.b64decode(resp["embeddings_b64"])
        arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(int(resp["count"]), int(resp["dim"]))
        chunks.append(arr)
    wall_s = max(1e-6, time.perf_counter() - t0)
    return np.vstack(chunks), wall_s


def run_config(
    model_name: str,
    profile: str,
    token: str,
    mech_cards: list[str],
    pairs: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[float], list[float]]:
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
        "--profile", profile,
        "--model-dir", str(model_dir),
    ]
    print(f"\n=== Ablation: {model_name} @ {profile} ===", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base_url = f"http://127.0.0.1:{PORT}"
    try:
        healthy = None
        for _ in range(90):
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"{model_name}@{profile} exited early: {out[-500:]}")
            try:
                healthy = http_json(f"{base_url}/health", token, timeout=2.0)
                if healthy.get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.5)
        if not healthy or healthy.get("status") != "ok":
            raise RuntimeError("Coprocessor did not become healthy")

        dim = int(healthy.get("embedding_dim", 384))
        embed_all(base_url, token, mech_cards[:64], batch_size=64)

        bench_texts = (mech_cards * 2)[:1024]
        _, wall_s = embed_all(base_url, token, bench_texts, batch_size=256)
        tel = http_json(f"{base_url}/telemetry", token, timeout=5.0)
        pps = len(bench_texts) / wall_s
        power_w = float(tel.get("combined_card_power_w") or 100.0)
        aer = sum(int(c.get("aer_total", 0)) for c in (tel.get("cards") or []))

        all_mech_vecs, _ = embed_all(base_url, token, mech_cards, batch_size=256)
        mu, P = fit_abtt(all_mech_vecs, n_pcs=2, strength=0.70)

        va_raw, _ = embed_all(base_url, token, [p["card_a"] for p in pairs], batch_size=64)
        vb_raw, _ = embed_all(base_url, token, [p["card_b"] for p in pairs], batch_size=64)
        va_abtt = apply_abtt(va_raw, mu, P)
        vb_abtt = apply_abtt(vb_raw, mu, P)

        raw_cos = [float(np.dot(a, b) / max(1e-9, np.linalg.norm(a) * np.linalg.norm(b))) for a, b in zip(va_raw, vb_raw)]
        abtt_cos = [float(np.dot(a, b)) for a, b in zip(va_abtt, vb_abtt)]

        dm_labels, dm_raw, dm_abtt = [], [], []
        for p, rc, ac in zip(pairs, raw_cos, abtt_cos):
            if "self_match" in p["case_id"] or (not p["is_positive"] and rc >= 0.999):
                continue
            dm_labels.append(1 if p["is_positive"] else 0)
            dm_raw.append(rc)
            dm_abtt.append(ac)

        pos_a = [s for y, s in zip(dm_labels, dm_abtt) if y == 1]
        neg_a = [s for y, s in zip(dm_labels, dm_abtt) if y == 0]
        rec = {
            "model": model_name,
            "profile": profile,
            "dim": dim,
            "passages_per_sec": round(pps, 1),
            "combined_card_power_w": round(power_w, 1),
            "mj_per_embedding": round((power_w / max(1e-6, pps)) * 1000.0, 2),
            "distinct_pair_n": len(dm_labels),
            "raw_distinct_auroc": round(compute_auroc(dm_labels, dm_raw), 4),
            "abtt_distinct_auroc": round(compute_auroc(dm_labels, dm_abtt), 4),
            "abtt_pos_neg_sep": round(float(np.mean(pos_a) - np.mean(neg_a)), 4),
            "aer_total": aer,
        }
        print(
            f"  OK {model_name:18s}@{profile:14s}: {pps:6.1f} p/s | Raw={rec['raw_distinct_auroc']:.4f} -> "
            f"ABTT={rec['abtt_distinct_auroc']:.4f} (sep={rec['abtt_pos_neg_sep']:+.3f}) | AER={aer}",
            flush=True,
        )
        return rec, raw_cos, abtt_cos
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
    mech_cards = data["mech_cards"]
    pairs = data["pairs"]
    token = read_token()

    print("Stopping papergraph-nmi-coprocessor.service for Grayskull precision/ensemble ablation...", flush=True)
    subprocess.run(["sudo", "systemctl", "stop", "papergraph-nmi-coprocessor.service"], check=True)
    time.sleep(2.0)

    runs = []
    score_map: dict[str, tuple[list[float], list[float]]] = {}
    try:
        for mname, prof in [
            ("bge-base-en-v1.5", "mixed_bfp8_ffn"),
            ("bge-base-en-v1.5", "bf16_hifi2"),
            ("bge-small-en-v1.5", "bfp8_hifi2"),
            ("all-MiniLM-L6-v2", "bfp8_hifi2"),
        ]:
            rec, rcos, acos = run_config(mname, prof, token, mech_cards, pairs)
            runs.append(rec)
            score_map[f"{mname}@{prof}"] = (rcos, acos)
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

    # Evaluate late-fusion ensembles across distinct pairs
    bge_s_raw, bge_s_abtt = score_map["bge-small-en-v1.5@bfp8_hifi2"]
    mini_raw, mini_abtt = score_map["all-MiniLM-L6-v2@bfp8_hifi2"]
    bge_b_raw, bge_b_abtt = score_map["bge-base-en-v1.5@bf16_hifi2"]

    dm_idx = [
        i for i, p in enumerate(pairs)
        if not ("self_match" in p["case_id"] or (not p["is_positive"] and bge_s_raw[i] >= 0.999))
    ]
    dm_labels = [1 if pairs[i]["is_positive"] else 0 for i in dm_idx]

    ensembles = []
    for name, w_a, arr_a, arr_b in [
        ("0.70 bge-small + 0.30 MiniLM (ABTT)", 0.70, bge_s_abtt, mini_abtt),
        ("0.50 bge-small + 0.50 MiniLM (ABTT)", 0.50, bge_s_abtt, mini_abtt),
        ("0.60 bge-small + 0.40 bge-base-bf16 (ABTT)", 0.60, bge_s_abtt, bge_b_abtt),
        ("0.50 bge-small + 0.50 bge-base-bf16 (ABTT)", 0.50, bge_s_abtt, bge_b_abtt),
    ]:
        fused = [w_a * arr_a[i] + (1.0 - w_a) * arr_b[i] for i in dm_idx]
        pos = [s for y, s in zip(dm_labels, fused) if y == 1]
        neg = [s for y, s in zip(dm_labels, fused) if y == 0]
        auroc = compute_auroc(dm_labels, fused)
        sep = float(np.mean(pos) - np.mean(neg))
        ensembles.append({"ensemble": name, "distinct_auroc": round(auroc, 4), "pos_neg_sep": round(sep, 4)})
        print(f"  Ensemble {name:44s}: AUROC={auroc:.4f} (sep={sep:+.3f})", flush=True)

    OUT_JSON.write_text(
        json.dumps(
            {
                "benchmarked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "runs": runs,
                "ensembles": ensembles,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nSaved precision & ensemble ablation to {OUT_JSON}")


if __name__ == "__main__":
    main()
