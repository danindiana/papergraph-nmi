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
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("pgis.nmi.store")

DEFAULT_NMI_INDEX_DIR = Path("/mnt/nvme_staging/paper_processor_data/nmi_index")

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
        if count > 0 and vec_path.exists():
            self.mmap = np.memmap(vec_path, dtype=np.float16, mode="r", shape=(count, dim))
        else:
            self.mmap = np.zeros((0, dim), dtype=np.float16)

    def fetch_rows_by_indices(self, indices: list[int]) -> dict[int, dict[str, Any]]:
        if not indices or not self.meta_path.exists():
            return {}
        conn = sqlite3.connect(f"file:{self.meta_path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            placeholders = ",".join("?" for _ in indices)
            rows = conn.execute(
                f"SELECT row_idx, item_id, paper_hash, mechanism_id, discipline, title, snippet, extra_json "
                f"FROM items WHERE row_idx IN ({placeholders})",
                indices,
            ).fetchall()
            out: dict[int, dict[str, Any]] = {}
            for r in rows:
                extra: dict[str, Any] = {}
                raw_extra = r["extra_json"]
                if raw_extra:
                    try:
                        extra = json.loads(raw_extra)
                    except Exception:
                        extra = {}
                out[int(r["row_idx"])] = {
                    "row_idx": int(r["row_idx"]),
                    "item_id": r["item_id"],
                    "paper_hash": r["paper_hash"] or "",
                    "mechanism_id": r["mechanism_id"] or "",
                    "discipline": r["discipline"] or "",
                    "title": r["title"] or "",
                    "snippet": r["snippet"] or "",
                    "extra": extra,
                }
            return out
        finally:
            conn.close()

    def find_row_by_mechanism_id(self, mechanism_id: str) -> tuple[int, dict[str, Any]] | None:
        if not self.meta_path.exists():
            return None
        conn = sqlite3.connect(f"file:{self.meta_path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            r = conn.execute(
                "SELECT row_idx, item_id, paper_hash, mechanism_id, discipline, title, snippet, extra_json "
                "FROM items WHERE mechanism_id = ? OR item_id = ? LIMIT 1",
                (mechanism_id, mechanism_id),
            ).fetchone()
            if r is None:
                return None
            extra = {}
            if r["extra_json"]:
                try:
                    extra = json.loads(r["extra_json"])
                except Exception:
                    pass
            return int(r["row_idx"]), {
                "row_idx": int(r["row_idx"]),
                "item_id": r["item_id"],
                "paper_hash": r["paper_hash"] or "",
                "mechanism_id": r["mechanism_id"] or "",
                "discipline": r["discipline"] or "",
                "title": r["title"] or "",
                "snippet": r["snippet"] or "",
                "extra": extra,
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

    def debias_proj_path(self) -> Path:
        return self.index_dir / "proj_nmi_debias.npy"

    def vec_path(self, space: str) -> Path:
        return self.index_dir / f"vectors_{space}.f16"

    def meta_path(self, space: str) -> Path:
        return self.index_dir / f"meta_{space}.sqlite"

    def read_manifest(self) -> dict[str, Any]:
        mp = self.manifest_path()
        with self._lock:
            if not mp.exists():
                return {"available": False, "spaces": {}, "dim": 384}
            st = mp.stat()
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
        if mp.exists():
            try:
                prev_tmp = self.manifest_prev_path().with_suffix(".json.tmp")
                prev_tmp.write_bytes(mp.read_bytes())
                os.replace(prev_tmp, self.manifest_prev_path())
            except OSError as exc:
                logger.debug("Could not snapshot manifest_prev.json: %s", exc)
        tmp = mp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, mp)
        with self._lock:
            self._manifest_cache = None
            self._manifest_mtime_ns = 0
            self._handles.clear()

    def read_novel_analogies(self) -> dict[str, Any] | None:
        np_path = self.novel_analogies_path()
        if not np_path.exists():
            return None
        try:
            data = json.loads(np_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning("Failed to read novel_analogies.json: %s", exc)
            return None

    def write_novel_analogies_atomic(self, report: dict[str, Any]) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        np_path = self.novel_analogies_path()
        tmp = np_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, np_path)

    def read_job_status(self) -> dict[str, Any]:
        jp = self.job_status_path()
        if not jp.exists():
            return {"state": "idle", "active_space": None}
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {"state": "unknown", "active_space": None}
        except Exception:
            return {"state": "unknown", "active_space": None}

    def write_job_status(self, status: dict[str, Any]) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        jp = self.job_status_path()
        tmp = jp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, jp)

    def load_debias_projection(self) -> np.ndarray | None:
        pp = self.debias_proj_path()
        with self._lock:
            if not pp.exists():
                return None
            st = pp.stat()
            if self._debias_proj is not None and st.st_mtime_ns == self._debias_mtime_ns:
                return self._debias_proj
            arr = np.load(pp).astype(np.float32, copy=False)
            self._debias_proj = arr
            self._debias_mtime_ns = st.st_mtime_ns
            return arr

    def debias_mean_path(self) -> Path:
        return self.index_dir / "proj_nmi_mean.npy"

    def load_debias_mean(self) -> np.ndarray | None:
        mp = self.debias_mean_path()
        if not mp.exists():
            return None
        try:
            return np.load(mp).astype(np.float32, copy=False)
        except Exception:
            return None

    def save_debias_projection(self, proj: np.ndarray, mean_vec: np.ndarray | None = None) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        pp = self.debias_proj_path()
        tmp = self.index_dir / "proj_nmi_debias.tmp.npy"
        np.save(tmp, np.ascontiguousarray(proj, dtype=np.float32))
        os.replace(tmp, pp)
        if mean_vec is not None:
            mp = self.debias_mean_path()
            mtmp = self.index_dir / "proj_nmi_mean.tmp.npy"
            np.save(mtmp, np.ascontiguousarray(mean_vec, dtype=np.float32))
            os.replace(mtmp, mp)
        with self._lock:
            self._debias_proj = None
            self._debias_mtime_ns = 0

    def get_space(self, space: str) -> _SpaceHandle | None:
        if space not in ALL_SLAB_NAMES:
            return None
        vp = self.vec_path(space)
        mp = self.meta_path(space)
        if not vp.exists() or not mp.exists():
            return None
        manifest = self.read_manifest()
        sinfo = (manifest.get("spaces") or {}).get(space) or {}
        dim = int(sinfo.get("dim") or manifest.get("dim") or 384)
        st = vp.stat()
        max_rows = int(st.st_size // (dim * 2)) if dim > 0 else 0
        req_count = int(sinfo.get("count") or max_rows)
        if req_count > max_rows:
            logger.warning(
                "NMI space '%s' vector slab truncated (%d bytes < expected %d rows * %d * 2); clamping to %d rows",
                space, st.st_size, req_count, dim, max_rows,
            )
            req_count = max_rows
        count = max(0, req_count)
        with self._lock:
            h = self._handles.get(space)
            if h is not None and h.mtime_ns == st.st_mtime_ns and h.count == count:
                return h
            h = _SpaceHandle(space, vp, mp, dim, count, st.st_mtime_ns)
            self._handles[space] = h
            return h

    def available_spaces(self) -> list[str]:
        return [s for s in ALL_NMI_SPACES if self.get_space(s) is not None]

    def get_vector_for_mechanism(self, space: str, mechanism_id: str) -> tuple[np.ndarray, dict[str, Any]] | None:
        h = self.get_space(space)
        if h is None or h.count == 0:
            return None
        found = h.find_row_by_mechanism_id(mechanism_id)
        if found is None:
            return None
        idx, meta = found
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
        """Exact chunked cosine top-k search over a float16 mmap vector slab."""
        h = self.get_space(space)
        if h is None or h.count == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.size != h.dim or not bool(np.all(np.isfinite(q))):
            return []
        norm = float(np.linalg.norm(q))
        if not np.isfinite(norm) or norm <= 1e-12:
            return []
        q = q / norm

        k_cand = min(h.count, max(int(limit) * max(1, int(oversample)), int(limit) + 20))
        top_scores: np.ndarray | None = None
        top_indices: np.ndarray | None = None

        # Stream in 32K-row chunks (~24 MB fp32 temp buffer) to keep PGIS RSS tiny!
        for start in range(0, h.count, chunk_rows):
            end = min(h.count, start + chunk_rows)
            block = np.asarray(h.mmap[start:end], dtype=np.float32)
            scores = block @ q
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

        order = np.argsort(top_scores)[::-1]
        cand_indices = [
            int(top_indices[o]) for o in order if float(top_scores[o]) >= min_score
        ]
        cand_scores = {
            int(top_indices[o]): float(top_scores[o])
            for o in order
            if float(top_scores[o]) >= min_score
        }
        if not cand_indices:
            return []

        meta_map = h.fetch_rows_by_indices(cand_indices)
        results: list[dict[str, Any]] = []
        for idx in cand_indices:
            m = meta_map.get(idx)
            if m is None:
                continue
            item = dict(m)
            item["space"] = space
            item["neural_score"] = round(cand_scores[idx], 5)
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
        self.index_dir.mkdir(parents=True, exist_ok=True)
        arr = np.ascontiguousarray(vectors_f16, dtype=np.float16)
        count, dim = int(arr.shape[0]), int(arr.shape[1])
        if count != len(rows):
            raise ValueError(f"Vector count {count} != metadata rows {len(rows)} for space {space}")

        vp = self.vec_path(space)
        vp_tmp = self.index_dir / f"vectors_{space}.f16.tmp"
        with open(vp_tmp, "wb") as fh:
            arr.tofile(fh)

        mp = self.meta_path(space)
        mp_tmp = self.index_dir / f"meta_{space}.sqlite.tmp"
        if mp_tmp.exists():
            mp_tmp.unlink()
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

        os.replace(vp_tmp, vp)
        os.replace(mp_tmp, mp)
        with self._lock:
            self._handles.pop(space, None)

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
        if not mp.exists():
            return set()
        conn = sqlite3.connect(f"file:{mp}?mode=ro", uri=True, timeout=10.0)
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
        if h is None or h.count == 0 or not h.meta_path.exists():
            return np.zeros((0, 384), dtype=np.float32), []
        conn = sqlite3.connect(f"file:{h.meta_path}?mode=ro", uri=True, timeout=10.0)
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
            extra: dict[str, Any] = {}
            if r["extra_json"]:
                try:
                    extra = json.loads(r["extra_json"])
                except Exception:
                    extra = {}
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
                    "extra": extra,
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

        # Read existing rows & deduplicate against existing item_ids defensively
        conn_ro = sqlite3.connect(f"file:{h.meta_path}?mode=ro", uri=True, timeout=15.0)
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

        delta_arr = np.ascontiguousarray(new_arr[keep_idx], dtype=np.float16)
        vp = self.vec_path(space)
        vp_tmp = self.index_dir / f"vectors_{space}.f16.tmp"
        mp = self.meta_path(space)
        mp_tmp = self.index_dir / f"meta_{space}.sqlite.tmp"
        try:
            existing_bytes = existing_count * h.dim * 2
            with open(vp, "rb") as src, open(vp_tmp, "wb") as dst:
                remaining = existing_bytes
                while remaining > 0:
                    chunk = src.read(min(8 * 1024 * 1024, remaining))
                    if not chunk:
                        break
                    dst.write(chunk)
                    remaining -= len(chunk)
                delta_arr.tofile(dst)

            if mp_tmp.exists():
                mp_tmp.unlink()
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

            os.replace(vp_tmp, vp)
            os.replace(mp_tmp, mp)
        except Exception:
            for tmp_p in (vp_tmp, mp_tmp):
                try:
                    if tmp_p.exists():
                        tmp_p.unlink()
                except OSError:
                    pass
            raise
        with self._lock:
            self._handles.pop(space, None)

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
