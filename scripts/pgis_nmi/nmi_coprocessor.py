"""Authenticated client for the Tenstorrent Grayskull (e150 + e75) Neural Indexing Coprocessor."""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("pgis.nmi.coprocessor")

DEFAULT_NMI_COPROCESSOR_URL = "http://192.168.1.204:8889"
DEFAULT_NMI_TOKEN_PATH = Path.home() / ".config" / "paper_processor" / "nmi_coprocessor.token"


def load_nmi_token(token_path: Path | None = None) -> str:
    env_tok = os.environ.get("PGIS_NMI_COPROCESSOR_TOKEN", "").strip()
    if env_tok:
        return env_tok
    p = (token_path or DEFAULT_NMI_TOKEN_PATH).expanduser()
    try:
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return ""


class NMICoprocessorClient:
    """Thread-safe HTTP client for spinoza's dual-card Tenstorrent Grayskull coprocessor.

    Provides graceful degradation with a short backoff circuit breaker so PGIS remains
    healthy even if the remote accelerator host is temporarily unreachable.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_NMI_COPROCESSOR_URL,
        token: str = "",
        timeout_s: float = 15.0,
    ) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.token = token or load_nmi_token()
        self.timeout_s = max(1.0, float(timeout_s))
        self._lock = threading.Lock()
        self._unhealthy_until: float = 0.0
        self._last_error: str = ""

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _mark_error(self, msg: str, cooldown_s: float = 5.0) -> None:
        with self._lock:
            self._last_error = msg
            self._unhealthy_until = time.monotonic() + cooldown_s

    def _mark_ok(self) -> None:
        with self._lock:
            self._last_error = ""
            self._unhealthy_until = 0.0

    def is_configured(self) -> bool:
        return bool(self.base_url)

    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    def _get_json(self, path: str, *, timeout: float | None = None) -> dict[str, Any]:
        if not self.base_url:
            raise RuntimeError("NMI coprocessor URL is not configured.")
        req = urllib.request.Request(
            f"{self.base_url}{path}", headers=self._headers(), method="GET"
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        self._mark_ok()
        return data

    def _post_json(
        self, path: str, payload: dict[str, Any], *, timeout: float | None = None
    ) -> dict[str, Any]:
        if not self.base_url:
            raise RuntimeError("NMI coprocessor URL is not configured.")
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        self._mark_ok()
        return data

    def health(self, *, timeout: float = 3.0) -> dict[str, Any]:
        try:
            res = self._get_json("/health", timeout=timeout)
            res["reachable"] = True
            res["url"] = self.base_url
            return res
        except Exception as exc:
            self._mark_error(str(exc), cooldown_s=3.0)
            return {
                "reachable": False,
                "status": "unreachable",
                "url": self.base_url,
                "error": str(exc),
            }

    def telemetry(self, *, timeout: float = 4.0) -> dict[str, Any]:
        try:
            res = self._get_json("/telemetry", timeout=timeout)
            res["reachable"] = True
            res["url"] = self.base_url
            return res
        except Exception as exc:
            self._mark_error(str(exc), cooldown_s=3.0)
            return {
                "reachable": False,
                "status": "unreachable",
                "url": self.base_url,
                "error": str(exc),
            }

    def embed(
        self,
        texts: list[str],
        *,
        seq_len: int = 128,
        prefix: str = "",
        dtype: str = "f32",
        timeout: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Embed texts on the dual-card Grayskull coprocessor.

        Returns `(embeddings_f32_or_f16, metadata_dict)`.
        """
        if not texts:
            return np.zeros((0, 384), dtype=np.float32), {"count": 0, "dim": 384}

        with self._lock:
            if time.monotonic() < self._unhealthy_until:
                raise RuntimeError(
                    f"Tenstorrent Grayskull coprocessor temporarily in backoff: {self._last_error}"
                )

        fmt = "f16_b64" if dtype == "f16" else "f32_b64"
        try:
            resp = self._post_json(
                "/embed",
                {
                    "texts": texts,
                    "seq_len": int(seq_len),
                    "prefix": prefix,
                    "format": fmt,
                },
                timeout=timeout or self.timeout_s,
            )
        except Exception as exc:
            self._mark_error(str(exc), cooldown_s=5.0)
            raise RuntimeError(f"Grayskull /embed failed: {exc}") from exc

        raw = base64.b64decode(resp["embeddings_b64"])
        np_dt = np.float16 if fmt == "f16_b64" else np.float32
        arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(int(resp["count"]), int(resp["dim"]))
        meta = {
            "model": resp.get("model", ""),
            "precision_profile": resp.get("precision_profile", ""),
            "count": int(resp.get("count", len(texts))),
            "dim": int(resp.get("dim", 384)),
            "seq_len": int(resp.get("seq_len", seq_len)),
            "wall_ms": float(resp.get("wall_ms", 0.0)),
            "tok_ms": float(resp.get("tok_ms", 0.0)),
            "passages_per_sec": float(resp.get("passages_per_sec", 0.0)),
            "e150_chunks": int(resp.get("e150_chunks", 0)),
            "e75_chunks": int(resp.get("e75_chunks", 0)),
        }
        return arr, meta

    def embed_query(self, query: str, *, seq_len: int = 128, is_bge_query: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
        """Embed a single retrieval query (applies BGE instruction prefix when appropriate)."""
        prefix = (
            "Represent this sentence for searching relevant passages: "
            if is_bge_query
            else ""
        )
        arr, meta = self.embed([query], seq_len=seq_len, prefix=prefix, dtype="f32", timeout=min(self.timeout_s, 10.0))
        return arr[0], meta

    def similarity(
        self,
        queries: np.ndarray,
        keys: np.ndarray,
        *,
        top_k: int = 20,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Run batched dense cosine similarity Q @ K^T directly on Grayskull silicon."""
        q32 = np.ascontiguousarray(queries, dtype=np.float32)
        k32 = np.ascontiguousarray(keys, dtype=np.float32)
        if q32.ndim == 1:
            q32 = q32.reshape(1, -1)
        return self._post_json(
            "/similarity",
            {
                "q_rows": int(q32.shape[0]),
                "k_rows": int(k32.shape[0]),
                "dim": int(q32.shape[1]),
                "top_k": int(min(top_k, k32.shape[0])),
                "queries_f32_b64": base64.b64encode(q32.tobytes()).decode("ascii"),
                "keys_f32_b64": base64.b64encode(k32.tobytes()).decode("ascii"),
            },
            timeout=timeout or self.timeout_s,
        )

    def project(
        self,
        vectors: np.ndarray,
        proj_matrix: np.ndarray,
        *,
        l2_normalize: bool = True,
        timeout: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Run dimensionality reduction or domain-debiasing projection X @ P on Grayskull silicon."""
        x32 = np.ascontiguousarray(vectors, dtype=np.float32)
        p32 = np.ascontiguousarray(proj_matrix, dtype=np.float32)
        resp = self._post_json(
            "/project",
            {
                "rows": int(x32.shape[0]),
                "d_in": int(x32.shape[1]),
                "d_out": int(p32.shape[1]),
                "l2_normalize": bool(l2_normalize),
                "vectors_f32_b64": base64.b64encode(x32.tobytes()).decode("ascii"),
                "proj_f32_b64": base64.b64encode(p32.tobytes()).decode("ascii"),
            },
            timeout=timeout or max(self.timeout_s, 30.0),
        )
        raw = base64.b64decode(resp["embeddings_b64"])
        out = np.frombuffer(raw, dtype=np.float32).copy().reshape(int(resp["rows"]), int(resp["d_out"]))
        return out, float(resp.get("device_ms", 0.0))
