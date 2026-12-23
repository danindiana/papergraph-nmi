"""Persistent memory-mapped multi-space vector store for the PaperGraph Neural Mechanism Index (NMI).

Stores 7 primary neural spaces (+ auxiliary mechanism input/output signature slabs for composition):
  1. abstracts       - Paper abstract / summary semantic embeddings
  2. passages        - Section/chunk-level passage embeddings across the corpus
  3. mechanisms      - Mechanism-level embeddings (formal mechanisms + primitives)
  4. equations       - Structural SymPy/alpha-signature/LaTeX equation embeddings
  5. graph_relations - Citation & scientific relationship graph embeddings
  6. counterevidence - Negative results, failure modes, counterexamples, replication failures
  7. nmi_analogies   - Domain-stripped & domain-subspace-debiased Neural Mechanism Index (NMI)

Auxiliary slabs:
  - mech_inputs      - FormalMechanism input-type signature embeddings (for composition_candidates)
  - mech_outputs     - FormalMechanism output-type signature embeddings (for composition_candidates)
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import stat
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("pgis.nmi.store")

DEFAULT_NMI_INDEX_DIR = Path("/mnt/nvme_staging/paper_processor_data/nmi_index")

# Synchronized with `rust_accel/src/nmi_store.rs`
MAX_MMAP_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB hard safety cap
MAX_DIM = 16_384
MAX_K_CAND = 50_000


def _safe_regular_lstat(path: Path) -> os.stat_result | None:
    """Stat `path` without following symlinks; returns None if missing, symlink, non-regular, or unreadable."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return None
    if not os.access(path, os.R_OK):
        return None
    return st


def _ro_sqlite_uri(path: Path) -> str:
    """Build a percent-encoded read-only SQLite URI safe for paths containing '#', '?', or spaces."""
    return f"{path.resolve().as_uri()}?mode=ro"


def _parse_extra_dict(raw_extra: Any) -> dict[str, Any]:
    if not raw_extra:
        return {}
    try:
        parsed = json.loads(raw_extra)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write `data` to `target` using an exclusive CSPRNG temp file + fsync + atomic replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

ALL_NMI_SPACES: tuple[str, ...] = (
    "abstracts",
    "passages",
    "mechanisms",
    "equations",
    "graph_relations",
    "counterevidence",
    "nmi_analogies",
)

AUX_NMI_SPACES: tuple[str, ...] = (
    "mech_inputs",
    "mech_outputs",
)

ALL_SLAB_NAMES: tuple[str, ...] = ALL_NMI_SPACES + AUX_NMI_SPACES


class _SpaceHandle:
    """Memory-mapped float16 vector slab + read-only metadata lookup for one index space."""

    def __init__(self, space: str, vec_path: Path, meta_path: Path, dim: int, count: int, mtime_ns: int) -> None:
        self.space = space
        self.vec_path = vec_path
        self.meta_path = meta_path
        self.dim = dim
        self.count = count
        self.mtime_ns = mtime_ns
        st = _safe_regular_lstat(vec_path)
        if count > 0 and dim > 0 and st is not None and st.st_size <= MAX_MMAP_BYTES:
            self.mmap = np.memmap(vec_path, dtype=np.float16, mode="r", shape=(count, dim))
        else:
            self.mmap = np.zeros((0, max(1, dim)), dtype=np.float16)

    def fetch_rows_by_indices(self, indices: list[int]) -> dict[int, dict[str, Any]]:
        if not indices or _safe_regular_lstat(self.meta_path) is None:
            return {}
        conn = sqlite3.connect(_ro_sqlite_uri(self.meta_path), uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            out: dict[int, dict[str, Any]] = {}
            for off in range(0, len(indices), 500):
                batch = indices[off : off + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT row_idx, item_id, paper_hash, mechanism_id, discipline, title, snippet, extra_json "
                    f"FROM items WHERE row_idx IN ({placeholders})",
                    batch,
                ).fetchall()
                for r in rows:
                    out[int(r["row_idx"])] = {
                        "row_idx": int(r["row_idx"]),
                        "item_id": r["item_id"],
                        "paper_hash": r["paper_hash"] or "",
                        "mechanism_id": r["mechanism_id"] or "",
                        "discipline": r["discipline"] or "",
                        "title": r["title"] or "",
                        "snippet": r["snippet"] or "",
                        "extra": _parse_extra_dict(r["extra_json"]),
                    }
            return out
        finally:
            conn.close()

    def find_row_by_mechanism_id(self, mechanism_id: str) -> tuple[int, dict[str, Any]] | None:
        if not mechanism_id or _safe_regular_lstat(self.meta_path) is None:
            return None
        conn = sqlite3.connect(_ro_sqlite_uri(self.meta_path), uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            r = conn.execute(
                "SELECT row_idx, item_id, paper_hash, mechanism_id, discipline, title, snippet, extra_json "
                "FROM items WHERE mechanism_id = ? OR item_id = ? LIMIT 1",
                (mechanism_id, mechanism_id),
            ).fetchone()
            if r is None:
                return None
            return int(r["row_idx"]), {
                "row_idx": int(r["row_idx"]),
                "item_id": r["item_id"],
                "paper_hash": r["paper_hash"] or "",
                "mechanism_id": r["mechanism_id"] or "",
                "discipline": r["discipline"] or "",
                "title": r["title"] or "",
                "snippet": r["snippet"] or "",
                "extra": _parse_extra_dict(r["extra_json"]),
            }
        finally:
            conn.close()


class NMIStore:
    """Thread-safe reader & atomic writer for persistent multi-space NMI vector slabs."""

    def __init__(self, index_dir: str | Path = DEFAULT_NMI_INDEX_DIR) -> None:
        self.index_dir = Path(index_dir).expanduser()
        self._lock = threading.RLock()
        self._handles: dict[str, _SpaceHandle] = {}
        self._manifest_cache: dict[str, Any] | None = None
        self._manifest_mtime_ns: int = 0
        self._debias_proj: np.ndarray | None = None
        self._debias_mtime_ns: int = 0

    def manifest_path(self) -> Path:
        return self.index_dir / "manifest.json"

    def manifest_prev_path(self) -> Path:
        return self.index_dir / "manifest_prev.json"

    def job_status_path(self) -> Path:
        return self.index_dir / "job_status.json"

    def novel_analogies_path(self) -> Path:
        return self.index_dir / "novel_analogies.json"

    def discovery_dossier_path(self) -> Path:
        return self.index_dir / "discovery_dossier.json"

    def mathematical_atlas_path(self) -> Path:
        return self.index_dir / "mathematical_atlas.json"

    def mathematical_atlas_html_path(self) -> Path:
        return self.index_dir / "mathematical_atlas.html"

    def debias_proj_path(self) -> Path:
        return self.index_dir / "proj_nmi_debias.npy"

    def vec_path(self, space: str) -> Path:
        return self.index_dir / f"vectors_{space}.f16"

    def meta_path(self, space: str) -> Path:
        return self.index_dir / f"meta_{space}.sqlite"

    def read_manifest(self) -> dict[str, Any]:
        mp = self.manifest_path()
        with self._lock:
            st = _safe_regular_lstat(mp)
            if st is None:
                return {"available": False, "spaces": {}, "dim": 384}
            if self._manifest_cache is not None and st.st_mtime_ns == self._manifest_mtime_ns:
                return self._manifest_cache
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise TypeError("manifest root must be a JSON object")
                data["available"] = True
                self._manifest_cache = data
                self._manifest_mtime_ns = st.st_mtime_ns
                return data
            except Exception as exc:
                logger.warning("Failed to read NMI manifest %s: %s", mp, exc)
                return {"available": False, "spaces": {}, "dim": 384, "error": str(exc)}

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        mp = self.manifest_path()
        if _safe_regular_lstat(mp) is not None:
            try:
                _atomic_write_bytes(self.manifest_prev_path(), mp.read_bytes())
            except OSError as exc:
                logger.debug("Could not snapshot manifest_prev.json: %s", exc)
        payload = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        _atomic_write_bytes(mp, payload)
        with self._lock:
            self._manifest_cache = None
            self._manifest_mtime_ns = 0
            self._handles.clear()

    def read_novel_analogies(self) -> dict[str, Any] | None:
        np_path = self.novel_analogies_path()
        if _safe_regular_lstat(np_path) is None:
            return None
        try:
            data = json.loads(np_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning("Failed to read novel_analogies.json: %s", exc)
            return None

    def write_novel_analogies_atomic(self, report: dict[str, Any]) -> None:
        payload = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        _atomic_write_bytes(self.novel_analogies_path(), payload)

    def read_discovery_dossier(self) -> dict[str, Any] | None:
        p = self.discovery_dossier_path()
        if _safe_regular_lstat(p) is None:
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning("Failed to read discovery_dossier.json: %s", exc)
            return None

    def write_discovery_dossier_atomic(self, dossier: dict[str, Any]) -> None:
        payload = (json.dumps(dossier, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        _atomic_write_bytes(self.discovery_dossier_path(), payload)

    def read_mathematical_atlas(self) -> dict[str, Any] | None:
        p = self.mathematical_atlas_path()
        if _safe_regular_lstat(p) is None:
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning("Failed to read mathematical_atlas.json: %s", exc)
            return None

    def write_mathematical_atlas_atomic(self, atlas: dict[str, Any]) -> None:
        payload = (json.dumps(atlas, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        _atomic_write_bytes(self.mathematical_atlas_path(), payload)

    def write_atlas_html_atomic(self, html_text: str) -> Path:
        target = self.mathematical_atlas_html_path()
        _atomic_write_bytes(target, html_text.encode("utf-8"))
        return target

    def read_job_status(self) -> dict[str, Any]:
        jp = self.job_status_path()
        if _safe_regular_lstat(jp) is None:
            return {"state": "idle", "active_space": None}
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {"state": "unknown", "active_space": None}
        except Exception:
            return {"state": "unknown", "active_space": None}

    def write_job_status(self, status: dict[str, Any]) -> None:
        payload = (json.dumps(status, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        _atomic_write_bytes(self.job_status_path(), payload)

    def load_debias_projection(self) -> np.ndarray | None:
        pp = self.debias_proj_path()
        with self._lock:
            st = _safe_regular_lstat(pp)
            if st is None:
                return None
            if self._debias_proj is not None and st.st_mtime_ns == self._debias_mtime_ns:
                return self._debias_proj
            try:
                arr = np.load(pp, allow_pickle=False).astype(np.float32, copy=False)
            except Exception as exc:
                logger.warning("Failed to load debias projection %s: %s", pp, exc)
                return None
            self._debias_proj = arr
            self._debias_mtime_ns = st.st_mtime_ns
            return arr

    def debias_mean_path(self) -> Path:
        return self.index_dir / "proj_nmi_mean.npy"

    def load_debias_mean(self) -> np.ndarray | None:
        mp = self.debias_mean_path()
        if _safe_regular_lstat(mp) is None:
            return None
        try:
            return np.load(mp, allow_pickle=False).astype(np.float32, copy=False)
        except Exception:
            return None

    def save_debias_projection(self, proj: np.ndarray, mean_vec: np.ndarray | None = None) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        for target, arr in (
            (self.debias_proj_path(), proj),
            *([(self.debias_mean_path(), mean_vec)] if mean_vec is not None else []),
        ):
            fd, tmp_name = tempfile.mkstemp(
                dir=str(self.index_dir), prefix=f".{target.name}.", suffix=".tmp"
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as fh:
                    np.save(fh, np.ascontiguousarray(arr, dtype=np.float32), allow_pickle=False)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.chmod(tmp_path, 0o644)
                os.replace(tmp_path, target)
            except Exception:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
        with self._lock:
            self._debias_proj = None
            self._debias_mtime_ns = 0

    def _resolve_space_spec(self, space: str) -> tuple[Path, Path, int, int, int] | None:
        """Validate space name and file invariants (no symlinks, regular readable files, valid dim/size)."""
        if space not in ALL_SLAB_NAMES:
            return None
        vp = self.vec_path(space)
        mp = self.meta_path(space)
        v_st = _safe_regular_lstat(vp)
        m_st = _safe_regular_lstat(mp)
        if v_st is None or m_st is None:
            return None
        if v_st.st_size > MAX_MMAP_BYTES:
            logger.warning(
                "NMI space '%s' vector slab exceeds %d byte safety cap (%d bytes); refusing",
                space, MAX_MMAP_BYTES, v_st.st_size,
            )
            return None
        manifest = self.read_manifest()
        sinfo = (manifest.get("spaces") or {}).get(space) or {}
        raw_dim = sinfo.get("dim")
        if raw_dim is None:
            raw_dim = manifest.get("dim", 384)
        try:
            dim = int(raw_dim)
        except (TypeError, ValueError):
            return None
        if dim <= 0 or dim > MAX_DIM:
            logger.warning("NMI space '%s' has invalid dim=%r; refusing", space, raw_dim)
            return None
        max_rows = int(v_st.st_size // (dim * 2))
        raw_cnt = sinfo.get("count")
        if raw_cnt is None:
            req_count = max_rows
        else:
            try:
                req_count = int(raw_cnt)
            except (TypeError, ValueError):
                req_count = max_rows
        if req_count > max_rows:
            logger.warning(
                "NMI space '%s' vector slab truncated (%d bytes < expected %d rows * %d * 2); clamping to %d rows",
                space, v_st.st_size, req_count, dim, max_rows,
            )
            req_count = max_rows
        count = max(0, req_count)
        return vp, mp, dim, count, v_st.st_mtime_ns

    def get_space(self, space: str) -> _SpaceHandle | None:
        spec = self._resolve_space_spec(space)
        if spec is None:
            return None
        vp, mp, dim, count, mtime_ns = spec
        with self._lock:
            h = self._handles.get(space)
            if h is not None and h.mtime_ns == mtime_ns and h.count == count and h.dim == dim:
                return h
            h = _SpaceHandle(space, vp, mp, dim, count, mtime_ns)
            self._handles[space] = h
            return h

    def available_spaces(self) -> list[str]:
        return [s for s in ALL_NMI_SPACES if self._resolve_space_spec(s) is not None]

    def get_vector_for_mechanism(self, space: str, mechanism_id: str) -> tuple[np.ndarray, dict[str, Any]] | None:
        if not mechanism_id:
            return None
        spec = self._resolve_space_spec(space)
        if spec is None:
            return None
        vp, mp, dim, count, _mtime_ns = spec
        if count == 0:
            return None

        from paper_core.rust_accel import nmi_get_vector_for_mechanism_fast

        try:
            used_rust, fast = nmi_get_vector_for_mechanism_fast(
                str(vp), str(mp), dim, count, str(mechanism_id)
            )
        except Exception as exc:
            # Never bypass Rust security/validation rejections by falling back to unhardened Python
            logger.warning("NMIStore.get_vector_for_mechanism Rust error: %s", exc)
            return None
        if used_rust:
            if fast is None:
                return None
            vec_list, meta = fast
            return np.asarray(vec_list, dtype=np.float32), meta

        h = self.get_space(space)
        if h is None or h.count == 0:
            return None
        found = h.find_row_by_mechanism_id(mechanism_id)
        if found is None:
            return None
        idx, meta = found
        if idx < 0 or idx >= h.count:
            return None
        vec = np.array(h.mmap[idx], dtype=np.float32)
        return vec, meta

    def search_space(
        self,
        space: str,
        query_vec: np.ndarray,
        *,
        limit: int = 10,
        min_score: float = -1.0,
        oversample: int = 4,
        chunk_rows: int = 32768,
    ) -> list[dict[str, Any]]:
        """Exact cosine top-k search over a float16 mmap vector slab (Rust SIMD/Rayon fast path)."""
        spec = self._resolve_space_spec(space)
        if spec is None:
            return []
        vp, mp, dim, count, _mtime_ns = spec
        min_s = float(min_score)
        if count == 0 or int(limit) <= 0 or math.isnan(min_s):
            return []
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.size != dim or not bool(np.all(np.isfinite(q))):
            return []

        from paper_core.rust_accel import nmi_search_space_fast

        try:
            fast = nmi_search_space_fast(
                str(vp),
                str(mp),
                space,
                dim,
                count,
                q.tolist(),
                limit=int(limit),
                min_score=min_s,
                oversample=int(oversample),
            )
        except Exception as exc:
            # Never bypass Rust security/validation rejections by falling back to unhardened Python
            logger.warning("NMIStore.search_space Rust error: %s", exc)
            return []
        if fast is not None:
            return fast

        h = self.get_space(space)
        if h is None or h.count == 0:
            return []
        norm = float(np.linalg.norm(q.astype(np.float64)))
        if not math.isfinite(norm) or norm <= 1e-12:
            return []
        q = (q / norm).astype(np.float32)

        k_cand = min(
            h.count,
            MAX_K_CAND,
            max(int(limit) * max(1, int(oversample)), int(limit) + 20),
        )
        top_scores: np.ndarray | None = None
        top_indices: np.ndarray | None = None

        # Stream in 32K-row chunks (~24 MB fp32 temp buffer) to keep PGIS RSS tiny!
        for start in range(0, h.count, chunk_rows):
            end = min(h.count, start + chunk_rows)
            block = np.asarray(h.mmap[start:end], dtype=np.float32)
            with np.errstate(invalid="ignore", over="ignore"):
                scores = block @ q
            # Sanitize NaN/+Inf rows before argpartition so non-finite rows never evict valid hits
            scores = np.where(np.isfinite(scores), scores, -np.inf)
            n_blk = scores.shape[0]
            k_blk = min(k_cand, n_blk)
            if k_blk < n_blk:
                part = np.argpartition(scores, -k_blk)[-k_blk:]
            else:
                part = np.arange(n_blk, dtype=np.int64)
            blk_s = scores[part]
            blk_i = part + start

            if top_scores is None:
                top_scores = blk_s
                top_indices = blk_i
            else:
                comb_s = np.concatenate([top_scores, blk_s])
                comb_i = np.concatenate([top_indices, blk_i])
                if comb_s.shape[0] > k_cand:
                    keep = np.argpartition(comb_s, -k_cand)[-k_cand:]
                    top_scores = comb_s[keep]
                    top_indices = comb_i[keep]
                else:
                    top_scores = comb_s
                    top_indices = comb_i

        if top_scores is None or top_indices is None or top_scores.size == 0:
            return []

        # Deterministic descending score, ascending row_idx on exact ties
        finite_pairs = [
            (float(top_scores[i]), int(top_indices[i]))
            for i in range(top_scores.size)
            if math.isfinite(float(top_scores[i])) and float(top_scores[i]) >= min_s
        ]
        if not finite_pairs:
            return []
        finite_pairs.sort(key=lambda pair: (-pair[0], pair[1]))
        cand_indices = [idx for _, idx in finite_pairs]
        cand_scores = {idx: sc for sc, idx in finite_pairs}

        meta_map = h.fetch_rows_by_indices(cand_indices)
        results: list[dict[str, Any]] = []
        for idx in cand_indices:
            m = meta_map.get(idx)
            if m is None:
                continue
            item = dict(m)
            item["space"] = space
            sc = round(cand_scores[idx], 5)
            item["neural_score"] = 0.0 if sc == 0.0 else sc
            results.append(item)
        return results

    def write_space_atomic(
        self,
        space: str,
        vectors_f16: np.ndarray,
        rows: list[tuple[str, str, str, str, str, str, str]],
    ) -> dict[str, Any]:
        """Atomically persist float16 vectors and SQLite metadata for one space.

        `rows` elements: `(item_id, paper_hash, mechanism_id, discipline, title, snippet, extra_json)`.
        """
        if space not in ALL_SLAB_NAMES:
            raise ValueError(f"Invalid NMI slab space name: {space!r}")
        arr = np.ascontiguousarray(vectors_f16, dtype=np.float16)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D vector array for space {space}, got shape {arr.shape}")
        count, dim = int(arr.shape[0]), int(arr.shape[1])
        if dim <= 0 or dim > MAX_DIM:
            raise ValueError(f"Invalid NMI vector dimension {dim} for space {space}")
        if count != len(rows):
            raise ValueError(f"Vector count {count} != metadata rows {len(rows)} for space {space}")
        if count * dim * 2 > MAX_MMAP_BYTES:
            raise ValueError(f"Vector slab exceeds {MAX_MMAP_BYTES} byte safety cap for space {space}")

        from paper_core.rust_accel import nmi_write_space_atomic_fast

        with self._lock:
            fast = nmi_write_space_atomic_fast(
                str(self.index_dir), space, dim, arr.tobytes(), rows
            )
            if fast is not None:
                self._handles.pop(space, None)
                return fast

            self.index_dir.mkdir(parents=True, exist_ok=True)
            vp = self.vec_path(space)
            mp = self.meta_path(space)
            v_fd, vp_tmp_name = tempfile.mkstemp(
                dir=str(self.index_dir), prefix=f".vectors_{space}.f16.", suffix=".tmp"
            )
            m_fd, mp_tmp_name = tempfile.mkstemp(
                dir=str(self.index_dir), prefix=f".meta_{space}.sqlite.", suffix=".tmp"
            )
            os.close(m_fd)
            vp_tmp = Path(vp_tmp_name)
            mp_tmp = Path(mp_tmp_name)
            try:
                with os.fdopen(v_fd, "wb") as fh:
                    arr.tofile(fh)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.chmod(vp_tmp, 0o644)

                conn = sqlite3.connect(str(mp_tmp))
                try:
                    conn.execute("PRAGMA journal_mode=OFF")
                    conn.execute("PRAGMA synchronous=OFF")
                    conn.execute(
                        """
                        CREATE TABLE items (
                            row_idx INTEGER PRIMARY KEY,
                            item_id TEXT NOT NULL,
                            paper_hash TEXT,
                            mechanism_id TEXT,
                            discipline TEXT,
                            title TEXT,
                            snippet TEXT,
                            extra_json TEXT
                        )
                        """
                    )
                    conn.executemany(
                        "INSERT INTO items (row_idx, item_id, paper_hash, mechanism_id, discipline, title, snippet, extra_json) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        ((i, r[0], r[1], r[2], r[3], r[4], r[5], r[6]) for i, r in enumerate(rows)),
                    )
                    conn.execute("CREATE INDEX idx_items_item_id ON items(item_id)")
                    conn.execute("CREATE INDEX idx_items_mech_id ON items(mechanism_id)")
                    conn.execute("CREATE INDEX idx_items_paper_hash ON items(paper_hash)")
                    conn.execute("CREATE INDEX idx_items_discipline ON items(discipline)")
                    conn.commit()
                finally:
                    conn.close()
                os.chmod(mp_tmp, 0o644)

                os.replace(vp_tmp, vp)
                os.replace(mp_tmp, mp)
            except Exception:
                vp_tmp.unlink(missing_ok=True)
                mp_tmp.unlink(missing_ok=True)
                raise

            self._handles.pop(space, None)
            try:
                from paper_core.rust_accel import nmi_evict_slab_prefix_fast

                nmi_evict_slab_prefix_fast(str(self.index_dir))
            except Exception:
                pass

            return {
                "space": space,
                "count": count,
                "dim": dim,
                "vector_bytes": int(vp.stat().st_size),
                "meta_bytes": int(mp.stat().st_size),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }

    def existing_item_ids(self, space: str) -> set[str]:
        """Return the set of currently indexed item_ids for `space` (for delta/incremental sync)."""
        if space not in ALL_SLAB_NAMES:
            return set()
        mp = self.meta_path(space)
        if _safe_regular_lstat(mp) is None:
            return set()
        conn = sqlite3.connect(_ro_sqlite_uri(mp), uri=True, timeout=10.0)
        try:
            return {str(r[0]) for r in conn.execute("SELECT item_id FROM items")}
        except Exception as exc:
            logger.warning("Failed to read existing item_ids for space '%s': %s", space, exc)
            return set()
        finally:
            conn.close()

    def load_all_vectors_and_rows(
        self, space: str, *, only_formal_mechanisms: bool = False
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Load float32 vectors and metadata rows for batch all-pairs analysis (e.g., novel analogy mining)."""
        h = self.get_space(space)
        if h is None or h.count == 0 or _safe_regular_lstat(h.meta_path) is None:
            return np.zeros((0, 384), dtype=np.float32), []
        conn = sqlite3.connect(_ro_sqlite_uri(h.meta_path), uri=True, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            sql = (
                "SELECT row_idx, item_id, paper_hash, mechanism_id, discipline, title, snippet, extra_json "
                "FROM items"
            )
            if only_formal_mechanisms:
                sql += " WHERE mechanism_id IS NOT NULL AND mechanism_id != ''"
            sql += " ORDER BY row_idx ASC"
            db_rows = conn.execute(sql).fetchall()
        finally:
            conn.close()

        indices: list[int] = []
        meta_rows: list[dict[str, Any]] = []
        for r in db_rows:
            ridx = int(r["row_idx"])
            if ridx < 0 or ridx >= h.count:
                continue
            indices.append(ridx)
            meta_rows.append(
                {
                    "row_idx": ridx,
                    "item_id": r["item_id"],
                    "paper_hash": r["paper_hash"] or "",
                    "mechanism_id": r["mechanism_id"] or "",
                    "discipline": r["discipline"] or "",
                    "title": r["title"] or "",
                    "snippet": r["snippet"] or "",
                    "extra": _parse_extra_dict(r["extra_json"]),
                }
            )
        if not indices:
            return np.zeros((0, h.dim), dtype=np.float32), []
        vecs = np.asarray(h.mmap[indices], dtype=np.float32)
        return vecs, meta_rows

    def append_space_atomic(
        self,
        space: str,
        new_vectors_f16: np.ndarray,
        new_rows: list[tuple[str, str, str, str, str, str, str]],
    ) -> dict[str, Any]:
        """Atomically append delta vectors & metadata to an existing space without mutating live slabs."""
        if space not in ALL_SLAB_NAMES:
            raise ValueError(f"Unknown NMI space: {space}")
        with self._lock:
            h = self.get_space(space)
            if h is None or h.count == 0:
                return self.write_space_atomic(space, new_vectors_f16, new_rows)

            new_arr = np.ascontiguousarray(new_vectors_f16, dtype=np.float16)
            if new_arr.ndim != 2 or int(new_arr.shape[0]) != len(new_rows):
                raise ValueError(
                    f"Delta vector shape {new_arr.shape} does not match {len(new_rows)} rows for {space}"
                )
            if int(new_arr.shape[1]) != h.dim:
                raise ValueError(
                    f"Delta vector dim {new_arr.shape[1]} != existing slab dim {h.dim} for {space}"
                )
            if new_arr.size > 0 and not bool(np.all(np.isfinite(new_arr))):
                raise ValueError(f"Non-finite (NaN/Inf) delta vectors rejected for space {space}")

            conn_ro = sqlite3.connect(_ro_sqlite_uri(h.meta_path), uri=True, timeout=15.0)
            try:
                existing_rows = conn_ro.execute(
                    "SELECT item_id, paper_hash, mechanism_id, discipline, title, snippet, extra_json "
                    "FROM items ORDER BY row_idx ASC"
                ).fetchall()
            finally:
                conn_ro.close()

            existing_count = min(len(existing_rows), h.count)
            existing_rows = existing_rows[:existing_count]
            existing_ids = {str(r[0]) for r in existing_rows}

            keep_idx: list[int] = []
            dedup_new_rows: list[tuple[str, str, str, str, str, str, str]] = []
            for i, row in enumerate(new_rows):
                iid = str(row[0])
                if iid not in existing_ids:
                    existing_ids.add(iid)
                    keep_idx.append(i)
                    dedup_new_rows.append(row)

            if not dedup_new_rows:
                return {
                    "space": space,
                    "count": existing_count,
                    "dim": h.dim,
                    "vector_bytes": int(h.vec_path.stat().st_size),
                    "meta_bytes": int(h.meta_path.stat().st_size),
                    "delta_added": 0,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }

            total_bytes = (existing_count + len(dedup_new_rows)) * h.dim * 2
            if total_bytes > MAX_MMAP_BYTES:
                raise ValueError(
                    f"Appended slab size {total_bytes} exceeds {MAX_MMAP_BYTES} byte safety cap for {space}"
                )

            delta_arr = np.ascontiguousarray(new_arr[keep_idx], dtype=np.float16)
            vp = self.vec_path(space)
            mp = self.meta_path(space)
            v_fd, vp_tmp_name = tempfile.mkstemp(
                dir=str(self.index_dir), prefix=f".vectors_{space}.f16.", suffix=".tmp"
            )
            m_fd, mp_tmp_name = tempfile.mkstemp(
                dir=str(self.index_dir), prefix=f".meta_{space}.sqlite.", suffix=".tmp"
            )
            os.close(m_fd)
            vp_tmp = Path(vp_tmp_name)
            mp_tmp = Path(mp_tmp_name)
            try:
                existing_bytes = existing_count * h.dim * 2
                with open(vp, "rb") as src, os.fdopen(v_fd, "wb") as dst:
                    remaining = existing_bytes
                    while remaining > 0:
                        chunk = src.read(min(8 * 1024 * 1024, remaining))
                        if not chunk:
                            break
                        dst.write(chunk)
                        remaining -= len(chunk)
                    delta_arr.tofile(dst)
                    dst.flush()
                    os.fsync(dst.fileno())
                os.chmod(vp_tmp, 0o644)

                conn = sqlite3.connect(str(mp_tmp))
                try:
                    conn.execute("PRAGMA journal_mode=OFF")
                    conn.execute("PRAGMA synchronous=OFF")
                    conn.execute(
                        """
                        CREATE TABLE items (
                            row_idx INTEGER PRIMARY KEY,
                            item_id TEXT NOT NULL,
                            paper_hash TEXT,
                            mechanism_id TEXT,
                            discipline TEXT,
                            title TEXT,
                            snippet TEXT,
                            extra_json TEXT
                        )
                        """
                    )
                    all_rows_iter = (
                        (i, r[0], r[1], r[2], r[3], r[4], r[5], r[6])
                        for i, r in enumerate((*existing_rows, *dedup_new_rows))
                    )
                    conn.executemany(
                        "INSERT INTO items (row_idx, item_id, paper_hash, mechanism_id, discipline, title, snippet, extra_json) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        all_rows_iter,
                    )
                    conn.execute("CREATE INDEX idx_items_item_id ON items(item_id)")
                    conn.execute("CREATE INDEX idx_items_mech_id ON items(mechanism_id)")
                    conn.execute("CREATE INDEX idx_items_paper_hash ON items(paper_hash)")
                    conn.execute("CREATE INDEX idx_items_discipline ON items(discipline)")
                    conn.commit()
                finally:
                    conn.close()
                os.chmod(mp_tmp, 0o644)

                os.replace(vp_tmp, vp)
                os.replace(mp_tmp, mp)
            except Exception:
                vp_tmp.unlink(missing_ok=True)
                mp_tmp.unlink(missing_ok=True)
                raise

            self._handles.pop(space, None)
            try:
                from paper_core.rust_accel import nmi_evict_slab_prefix_fast

                nmi_evict_slab_prefix_fast(str(self.index_dir))
            except Exception:
                pass

            return {
                "space": space,
                "count": existing_count + len(dedup_new_rows),
                "dim": h.dim,
                "vector_bytes": int(vp.stat().st_size),
                "meta_bytes": int(mp.stat().st_size),
                "delta_added": len(dedup_new_rows),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }

    def close(self) -> None:
        with self._lock:
            self._handles.clear()
            self._debias_proj = None
        try:
            from paper_core.rust_accel import nmi_evict_slab_prefix_fast

            nmi_evict_slab_prefix_fast(str(self.index_dir))
        except Exception:
            pass
