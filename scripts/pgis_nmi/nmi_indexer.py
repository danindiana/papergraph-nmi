"""Full-corpus & incremental 7-space Neural Mechanism Index (NMI) builder using Tenstorrent Grayskull.

Extracts all 7 semantic spaces from PGIS's SQLite stores (`papers.db`, `consolidation.db`):
  1. abstracts       - Paper abstract/motivation summaries (~46.7K papers)
  2. passages        - Section/chunk-level passages across papers (~200K–450K passages)
  3. mechanisms      - FormalMechanism canonical representations (~1.5K mechanisms)
  4. equations       - Structural math expressions (SymPy + alpha signature + LaTeX, ~50K+)
  5. graph_relations - Scientific relationship edges & neighborhoods (~58.8K edges)
  6. counterevidence - Negative findings, failure modes, counterexamples, replication failures (~55K)
  7. nmi_analogies   - Domain-stripped structural mathematical transformation cards +
                       orthogonal domain-subspace debiasing projection P_nmi applied on Grayskull!

Plus auxiliary `mech_inputs` and `mech_outputs` slabs powering `composition_candidates`.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from pgis.nmi_coprocessor import NMICoprocessorClient
from pgis.nmi_store import ALL_NMI_SPACES, NMIStore

logger = logging.getLogger("pgis.nmi.indexer")

# Domain/discipline vocabulary stripped when constructing domain-independent NMI transformation cards
_DOMAIN_STRIP_RE = re.compile(
    r"\b("
    r"machine learning|deep learning|neural network|neural networks|statistical physics|"
    r"quantum mechanics|cognitive neuroscience|neuroscience|biology|biological|economics|"
    r"econometrics|finance|financial|computer vision|natural language processing|nlp|"
    r"epidemiology|ecology|chemistry|chemical|astronomy|astrophysics|robotics|control theory|"
    r"medicine|clinical|biomedical|materials science|geophysics|sociology|psychology|"
    r"thermodynamics|electromagnetism|fluid mechanics|aerodynamics|bioinformatics|genomics|"
    r"reinforcement learning|decision theory|evolutionary game theory|game theory|"
    r"information theory|energy[- ]based models|signal processing|telecommunications"
    r")\b",
    re.IGNORECASE,
)

_MD_HEADING_RE = re.compile(r"^#{1,4}\s+(.+)$", re.MULTILINE)
_BOILERPLATE_RE = re.compile(
    r"^(okay|here is|sure|below is|this document|the provided text)[^.\n]*[.\n]",
    re.IGNORECASE,
)


def _safe_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        v = json.loads(raw)
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        if isinstance(v, dict):
            return [f"{k}: {val}" for k, val in v.items()]
    except Exception:
        pass
    return []


def _clean_md_snippet(text: str, max_chars: int = 600) -> str:
    if not text:
        return ""
    s = text.replace("\r\n", "\n").strip()
    # Remove leading "# Summary" and LLM preamble
    s = re.sub(r"^#\s*Summary\s*\n+", "", s, flags=re.IGNORECASE).strip()
    s = _BOILERPLATE_RE.sub("", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s[:max_chars]


def _chunk_paper_sections(summary_md: str, symbolic_md: str, max_chunks: int = 6) -> list[tuple[str, str]]:
    """Split a paper's summary & symbolic logic into clean section-labeled chunks (~450 chars each)."""
    chunks: list[tuple[str, str]] = []
    if summary_md:
        parts = re.split(r"\n(?=#{2,3}\s+)", summary_md)
        for idx, part in enumerate(parts):
            p = part.strip()
            if len(p) < 80:
                continue
            lines = p.split("\n", 1)
            sec = lines[0].lstrip("#").strip()[:80]
            body = _clean_md_snippet(lines[1] if len(lines) > 1 else p, max_chars=520)
            if len(body) >= 60:
                chunks.append((sec or f"section_{idx}", body))
            if len(chunks) >= max_chunks - 1:
                break
    if symbolic_md and len(symbolic_md) >= 80 and len(chunks) < max_chunks:
        body = _clean_md_snippet(symbolic_md, max_chars=520)
        if len(body) >= 60:
            chunks.append(("symbolic_formalism", body))
    return chunks[:max_chunks]


def _strip_domain_jargon(text: str) -> str:
    s = _DOMAIN_STRIP_RE.sub(" ", text or "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _safe_field_list(m: dict[str, Any], parsed_key: str, json_key: str) -> list[str]:
    """Read a mechanism list field from either parsed Python lists (get_mechanism) or raw SQLite *_json."""
    val = m.get(parsed_key)
    if isinstance(val, list) and val:
        return [str(x).strip() for x in val if str(x).strip()]
    return _safe_json_list(m.get(json_key))


def _build_domain_stripped_mechanism_card(m: dict[str, Any]) -> str:
    """Construct a concise, boilerplate-free domain-independent transformation card for NMI."""
    inputs = _safe_field_list(m, "input_types", "input_types_json")
    outputs = _safe_field_list(m, "output_types", "output_types_json")
    eqs = _safe_field_list(m, "equations", "equations_json")
    invs = _safe_field_list(m, "invariants", "invariants_json")
    ops = _safe_field_list(m, "computational_ops", "computational_ops_json")
    assump = _safe_field_list(m, "assumptions", "assumptions_json")
    name = _strip_domain_jargon(m.get("name") or "")
    desc = _strip_domain_jargon(m.get("description") or "")

    parts = [
        name,
        desc[:300],
        "; ".join(eqs[:3]) if eqs else "",
        "; ".join(invs[:5]) if invs else "",
        "; ".join(ops[:5]) if ops else "",
        "; ".join(inputs[:4]) if inputs else "",
        "; ".join(outputs[:4]) if outputs else "",
        "; ".join(assump[:2]) if assump else "",
    ]
    return " ; ".join(p for p in parts if p)


def _compute_orthogonal_domain_debias_matrix(
    vectors_f32: np.ndarray,
    disciplines: list[str],
    *,
    n_abtt_pcs: int = 2,
    n_domain_components: int = 0,
    strength: float = 0.70,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute All-but-the-Top (ABTT) isotropic centering + optional orthogonal subspace projection.

    Empirical Phase VI ablation across 37 distinct PGIS discovery pairs proved that:
      - Mean-centering + ABTT (n_abtt_pcs=2, strength=0.70, n_domain_components=0)
        boosts AUROC from 0.7600 -> 0.8933, Recall@10 from 48% -> 64%, and widens
        positive-vs-negative separation from 0.083 -> 0.297 (3.7x SNR).
      - Subtracting discipline-centroid SVD components (n_domain_components >= 2)
        erases mathematical structure collinear with discipline (dropping AUROC to 0.583).
    Therefore NMI achieves cross-domain mathematical analogy via:
      (1) text-level domain jargon stripping on transformation cards,
      (2) isotropic ABTT projection P_nmi executed on Grayskull silicon, and
      (3) explicit target-discipline disjointness & diversity enforcement at query time.
    """
    dim = int(vectors_f32.shape[1]) if vectors_f32.ndim == 2 and vectors_f32.shape[1] > 0 else 384
    if vectors_f32.ndim != 2 or vectors_f32.shape[0] == 0:
        return np.zeros(dim, dtype=np.float32), np.eye(dim, dtype=np.float32)
    X = vectors_f32.astype(np.float64)
    mean_vec = X.mean(axis=0)
    Xc = X - mean_vec

    # 1. All-but-the-Top: remove top `n_abtt_pcs` global anisotropy components
    basis_cols: list[np.ndarray] = []
    if Xc.shape[0] >= 16 and n_abtt_pcs > 0:
        sample = Xc if Xc.shape[0] <= 4096 else Xc[np.linspace(0, Xc.shape[0] - 1, 4096, dtype=int)]
        _, s_all, vt_all = np.linalg.svd(sample, full_matrices=False)
        k_a = min(int(n_abtt_pcs), int(vt_all.shape[0]))
        for j in range(k_a):
            if s_all[j] > 1e-6:
                basis_cols.append(vt_all[j])

    # 2. Discipline centroid subspace on centered vectors
    groups: dict[str, list[int]] = {}
    for idx, disc in enumerate(disciplines):
        d = (disc or "").strip().lower()
        if d and d not in ("unknown", "general", "multidisciplinary"):
            groups.setdefault(d, []).append(idx)

    centroids = [Xc[idxs].mean(axis=0) for idxs in groups.values() if len(idxs) >= 3]
    if len(centroids) >= 3 and n_domain_components > 0:
        C = np.stack(centroids, axis=0)
        C = C - C.mean(axis=0, keepdims=True)
        _, s_d, vt_d = np.linalg.svd(C, full_matrices=False)
        k_d = min(int(n_domain_components), int(vt_d.shape[0]))
        for j in range(k_d):
            if s_d[j] > 1e-6:
                basis_cols.append(vt_d[j])

    if not basis_cols:
        return mean_vec.astype(np.float32), np.eye(dim, dtype=np.float32)

    # Orthonormalize combined removal subspace via QR
    Q, _ = np.linalg.qr(np.stack(basis_cols, axis=1))
    P = np.eye(dim, dtype=np.float64) - float(strength) * (Q @ Q.T)
    return mean_vec.astype(np.float32), P.astype(np.float32)


def _embed_batched_pipelined(
    coproc: NMICoprocessorClient,
    texts: list[str],
    *,
    batch_size: int = 512,
    seq_len: int = 128,
    progress_cb: Any = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stream texts to spinoza's dual Grayskull coprocessor using double-buffered HTTP concurrency."""
    total = len(texts)
    if total == 0:
        return np.zeros((0, 384), dtype=np.float16), {
            "passages": 0, "wall_s": 0.0, "passages_per_sec": 0.0, "e150_chunks": 0, "e75_chunks": 0
        }

    out: np.ndarray | None = None
    e150_c = 0
    e75_c = 0
    done = 0
    t0 = time.perf_counter()

    # 2 concurrent pipelined batches overlap JSON/LAN serialization with dual-card execution
    batches = [(s, min(total, s + batch_size)) for s in range(0, total, batch_size)]

    def _run_one(bounds: tuple[int, int]) -> tuple[int, int, np.ndarray, dict[str, Any]]:
        s, e = bounds
        arr, meta = coproc.embed(
            texts[s:e], seq_len=seq_len, dtype="f16", timeout=120.0
        )
        return s, e, arr, meta

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="nmi-embed") as pool:
        for s, e, arr, meta in pool.map(_run_one, batches):
            if out is None:
                dim = int(arr.shape[1]) if arr.ndim == 2 and arr.shape[1] > 0 else 384
                out = np.empty((total, dim), dtype=np.float16)
            out[s:e] = arr
            e150_c += meta.get("e150_chunks", 0)
            e75_c += meta.get("e75_chunks", 0)
            done += (e - s)
            if progress_cb is not None:
                elapsed = max(1e-3, time.perf_counter() - t0)
                progress_cb(done, total, done / elapsed)

    if out is None:
        out = np.zeros((0, 384), dtype=np.float16)

    wall_s = max(1e-6, time.perf_counter() - t0)
    return out, {
        "passages": total,
        "wall_s": round(wall_s, 3),
        "passages_per_sec": round(total / wall_s, 1),
        "e150_chunks": e150_c,
        "e75_chunks": e75_c,
    }


class NMIIndexer:
    """Coordinates full or partial 7-space indexing on the Tenstorrent Grayskull coprocessor."""

    def __init__(
        self,
        *,
        papers_db: Path,
        consolidation_db: Path,
        store: NMIStore,
        coprocessor: NMICoprocessorClient,
    ) -> None:
        self.papers_db = Path(papers_db)
        self.consolidation_db = Path(consolidation_db)
        self.store = store
        self.coproc = coprocessor
        self._job_lock = threading.Lock()
        self._active_thread: threading.Thread | None = None
        self._cancel_event = threading.Event()

    def is_running(self) -> bool:
        with self._job_lock:
            return self._active_thread is not None and self._active_thread.is_alive()

    def cancel(self) -> bool:
        if not self.is_running():
            return False
        self._cancel_event.set()
        return True

    def start_async_reindex(
        self,
        *,
        spaces: list[str] | None = None,
        max_passages_per_paper: int = 5,
        max_equations: int = 60000,
        incremental: bool = False,
    ) -> dict[str, Any]:
        selected = list(dict.fromkeys(s for s in (spaces or list(ALL_NMI_SPACES)) if s in ALL_NMI_SPACES))
        if not selected:
            raise ValueError(f"No valid NMI spaces requested. Valid: {list(ALL_NMI_SPACES)}")

        with self._job_lock:
            if self._active_thread is not None and self._active_thread.is_alive():
                return {
                    "accepted": False,
                    "reason": "reindex_already_running",
                    "job_status": self.store.read_job_status(),
                }
            self._cancel_event.clear()
            mode_tag = "delta" if incremental else "reindex"
            job_id = f"nmi_{mode_tag}_{int(time.time())}"
            init_status = {
                "job_id": job_id,
                "mode": "incremental" if incremental else "full",
                "state": "running",
                "requested_spaces": selected,
                "spaces_completed": [],
                "active_space": selected[0],
                "active_done": 0,
                "active_total": 0,
                "active_passages_per_sec": 0.0,
                "total_vectors_indexed": 0,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "finished_at": None,
                "error": None,
            }
            self.store.write_job_status(init_status)
            th = threading.Thread(
                target=self._run_job_thread,
                args=(job_id, selected, max_passages_per_paper, max_equations, incremental),
                name="pgis-nmi-reindex",
                daemon=True,
            )
            self._active_thread = th
            th.start()
            return {"accepted": True, "job_id": job_id, "mode": init_status["mode"], "job_status": init_status}

    def _run_job_thread(
        self,
        job_id: str,
        spaces: list[str],
        max_passages_per_paper: int,
        max_equations: int,
        incremental: bool = False,
    ) -> None:
        try:
            self.run_reindex_sync(
                spaces=spaces,
                max_passages_per_paper=max_passages_per_paper,
                max_equations=max_equations,
                incremental=incremental,
                job_id=job_id,
            )
        except Exception as exc:
            logger.exception("NMI async reindex %s failed", job_id)
            st = self.store.read_job_status()
            st["state"] = "failed"
            st["error"] = str(exc)
            st["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self.store.write_job_status(st)

    def _ro_conn(self, path: Path) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    # ── Space Extractors ─────────────────────────────────────────────────────

    def _extract_abstracts(self) -> tuple[list[str], list[tuple[str, str, str, str, str, str, str]]]:
        titles: dict[str, tuple[str, str, str]] = {}
        if self.consolidation_db.exists():
            c = self._ro_conn(self.consolidation_db)
            try:
                for r in c.execute(
                    "SELECT paper_hash, canonical_title, document_type, arxiv_id FROM provenance_records"
                ):
                    titles[r["paper_hash"]] = (
                        r["canonical_title"] or "",
                        r["document_type"] or "",
                        r["arxiv_id"] or "",
                    )
            finally:
                c.close()

        texts: list[str] = []
        rows: list[tuple[str, str, str, str, str, str, str]] = []
        c = self._ro_conn(self.papers_db)
        try:
            for r in c.execute(
                "SELECT paper_hash, paper_name, summary_md, processed_at FROM papers "
                "WHERE summary_md IS NOT NULL AND length(summary_md) >= 80"
            ):
                ph = r["paper_hash"]
                canon_title, doc_type, arxiv_id = titles.get(ph, ("", "", ""))
                title = canon_title or r["paper_name"] or ph
                snip = _clean_md_snippet(r["summary_md"], max_chars=520)
                if len(snip) < 40:
                    continue
                texts.append(f"{title}. {snip}")
                extra = json.dumps(
                    {"paper_name": r["paper_name"], "document_type": doc_type, "arxiv_id": arxiv_id},
                    ensure_ascii=False,
                )
                rows.append((f"abs:{ph}", ph, "", doc_type, title[:200], snip[:400], extra))
        finally:
            c.close()
        return texts, rows

    def _extract_passages(self, max_per_paper: int = 5) -> tuple[list[str], list[tuple[str, str, str, str, str, str, str]]]:
        titles: dict[str, str] = {}
        if self.consolidation_db.exists():
            c = self._ro_conn(self.consolidation_db)
            try:
                for r in c.execute("SELECT paper_hash, canonical_title FROM provenance_records"):
                    if r["canonical_title"]:
                        titles[r["paper_hash"]] = r["canonical_title"]
            finally:
                c.close()

        texts: list[str] = []
        rows: list[tuple[str, str, str, str, str, str, str]] = []
        c = self._ro_conn(self.papers_db)
        try:
            for r in c.execute(
                "SELECT paper_hash, paper_name, summary_md, symbolic_logic_md FROM papers "
                "WHERE summary_md IS NOT NULL AND length(summary_md) >= 120"
            ):
                ph = r["paper_hash"]
                title = titles.get(ph) or r["paper_name"] or ph
                chunks = _chunk_paper_sections(r["summary_md"] or "", r["symbolic_logic_md"] or "", max_chunks=max_per_paper)
                for cidx, (sec, body) in enumerate(chunks):
                    texts.append(f"{title} [{sec}]: {body}")
                    extra = json.dumps({"section": sec, "chunk_idx": cidx, "paper_name": r["paper_name"]}, ensure_ascii=False)
                    rows.append((f"pas:{ph}:{cidx}", ph, "", sec[:64], title[:180], body[:380], extra))
        finally:
            c.close()
        return texts, rows

    def _extract_mechanisms(
        self,
    ) -> tuple[
        list[str], list[tuple[str, str, str, str, str, str, str]],
        list[str], list[tuple[str, str, str, str, str, str, str]],
        list[str], list[tuple[str, str, str, str, str, str, str]],
    ]:
        """Extract mechanism-level embeddings plus dedicated input-type & output-type slabs."""
        texts, rows = [], []
        in_texts, in_rows = [], []
        out_texts, out_rows = [], []
        c = self._ro_conn(self.consolidation_db)
        try:
            for r in c.execute(
                """
                SELECT mechanism_id, name, aliases_json, description, input_types_json, output_types_json,
                       parameters_json, equations_json, assumptions_json, constraints_json, invariants_json,
                       computational_ops_json, applicable_domains_json, verification_status, lifecycle_state,
                       fundamentality_score
                FROM formal_mechanisms
                WHERE COALESCE(lifecycle_state, 'current') NOT IN ('rejected', 'superseded')
                """
            ):
                mid = r["mechanism_id"]
                name = r["name"] or mid
                domains = _safe_json_list(r["applicable_domains_json"])
                primary_disc = domains[0] if domains else "general"
                inputs = _safe_json_list(r["input_types_json"])
                outputs = _safe_json_list(r["output_types_json"])
                eqs = _safe_json_list(r["equations_json"])
                invs = _safe_json_list(r["invariants_json"])
                ops = _safe_json_list(r["computational_ops_json"])
                assump = _safe_json_list(r["assumptions_json"])

                full_text = (
                    f"{name}. {r['description'] or ''} "
                    f"Domains: {', '.join(domains[:5])}. "
                    f"Inputs: {'; '.join(inputs[:4])}. Outputs: {'; '.join(outputs[:4])}. "
                    f"Equations: {'; '.join(eqs[:3])}. Invariants: {'; '.join(invs[:4])}. "
                    f"Operations: {'; '.join(ops[:4])}."
                )
                extra = json.dumps(
                    {
                        "domains": domains,
                        "inputs": inputs,
                        "outputs": outputs,
                        "equations": eqs[:4],
                        "invariants": invs[:5],
                        "assumptions": assump[:4],
                        "verification_status": r["verification_status"] or "",
                        "lifecycle_state": r["lifecycle_state"] or "",
                        "fundamentality_score": float(r["fundamentality_score"] or 0.0),
                    },
                    ensure_ascii=False,
                )
                snip = (r["description"] or "")[:400]
                texts.append(full_text[:1000])
                rows.append((mid, "", mid, primary_disc, name[:200], snip, extra))

                # Input signature embedding (what this mechanism consumes!)
                in_txt = (
                    f"Mechanism input interface for {name}: "
                    f"Inputs: {'; '.join(inputs) if inputs else (r['description'] or name)[:240]}. "
                    f"Preconditions and assumptions: {'; '.join(assump[:3])}. "
                    f"Equations: {'; '.join(eqs[:2])}."
                )
                in_texts.append(in_txt[:800])
                in_rows.append((f"in:{mid}", "", mid, primary_disc, name[:200], "; ".join(inputs)[:300], extra))

                # Output signature embedding (what this mechanism produces!)
                out_txt = (
                    f"Mechanism output interface for {name}: "
                    f"Outputs: {'; '.join(outputs) if outputs else (r['description'] or name)[:240]}. "
                    f"Preserved invariants: {'; '.join(invs[:4])}. "
                    f"Equations: {'; '.join(eqs[:2])}."
                )
                out_texts.append(out_txt[:800])
                out_rows.append((f"out:{mid}", "", mid, primary_disc, name[:200], "; ".join(outputs)[:300], extra))
        finally:
            c.close()
        return texts, rows, in_texts, in_rows, out_texts, out_rows

    def _extract_equations(self, max_equations: int = 60000) -> tuple[list[str], list[tuple[str, str, str, str, str, str, str]]]:
        texts: list[str] = []
        rows: list[tuple[str, str, str, str, str, str, str]] = []
        seen_norm: set[str] = set()
        c = self._ro_conn(self.consolidation_db)
        try:
            # Prioritize parsed & mechanism-linked equations first, then distinct structural expressions
            query = """
                SELECT e.expr_id, e.mechanism_id, e.source_paper_hash, e.raw_latex,
                       e.normalized_expr, e.canonical_sympy, e.free_variables_json,
                       e.alpha_signature, e.domain_assumptions_json,
                       COALESCE(m.name, '') AS mech_name
                FROM math_expressions e
                LEFT JOIN formal_mechanisms m ON m.mechanism_id = e.mechanism_id
                WHERE length(COALESCE(e.raw_latex, '')) >= 6
                ORDER BY (CASE WHEN e.mechanism_id IS NOT NULL AND e.mechanism_id != '' THEN 0 ELSE 1 END),
                         (CASE WHEN e.canonical_sympy IS NOT NULL AND length(e.canonical_sympy) > 3 THEN 0 ELSE 1 END),
                         length(COALESCE(e.canonical_sympy, e.normalized_expr, e.raw_latex)) DESC
                LIMIT ?
            """
            for r in c.execute(query, (max_equations * 2,)):
                norm_k = (r["canonical_sympy"] or r["normalized_expr"] or r["raw_latex"] or "").strip()
                if not norm_k or len(norm_k) < 4:
                    continue
                if norm_k in seen_norm and not r["mechanism_id"]:
                    continue
                seen_norm.add(norm_k)
                fvars = _safe_json_list(r["free_variables_json"])
                dass = _safe_json_list(r["domain_assumptions_json"])
                txt = (
                    f"Mathematical equation: {r['raw_latex'][:240]} | "
                    f"Canonical symbolic form: {(r['canonical_sympy'] or r['normalized_expr'] or '')[:200]} | "
                    f"Variables: {', '.join(fvars[:10])} | "
                    f"Mechanism: {r['mech_name']} | "
                    f"Domain assumptions: {'; '.join(dass[:3])}"
                )
                extra = json.dumps(
                    {
                        "raw_latex": r["raw_latex"][:300],
                        "canonical_sympy": (r["canonical_sympy"] or "")[:300],
                        "alpha_signature": r["alpha_signature"] or "",
                        "free_variables": fvars[:12],
                    },
                    ensure_ascii=False,
                )
                texts.append(txt[:700])
                rows.append(
                    (
                        r["expr_id"],
                        r["source_paper_hash"] or "",
                        r["mechanism_id"] or "",
                        "mathematics",
                        (r["mech_name"] or r["raw_latex"][:80])[:180],
                        (r["canonical_sympy"] or r["raw_latex"])[:350],
                        extra,
                    )
                )
                if len(texts) >= max_equations:
                    break
        finally:
            c.close()
        return texts, rows

    def _extract_graph_relations(self) -> tuple[list[str], list[tuple[str, str, str, str, str, str, str]]]:
        texts: list[str] = []
        rows: list[tuple[str, str, str, str, str, str, str]] = []
        c = self._ro_conn(self.consolidation_db)
        try:
            # Resolve mechanism and concept names for readable graph edge embeddings
            mech_names = {
                r["mechanism_id"]: r["name"]
                for r in c.execute("SELECT mechanism_id, name FROM formal_mechanisms")
            }
            concept_names = {
                r["canonical_id"]: r["preferred_name"]
                for r in c.execute("SELECT canonical_id, preferred_name FROM canonical_concepts")
            }
            for r in c.execute(
                """
                SELECT rel_id, rel_type, source_type, source_id, target_type, target_id,
                       supporting_papers_json, supporting_passages_json, conditions_json,
                       preserved_invariants_json
                FROM scientific_relationships
                """
            ):
                src_label = mech_names.get(r["source_id"]) or concept_names.get(r["source_id"]) or r["source_id"]
                tgt_label = mech_names.get(r["target_id"]) or concept_names.get(r["target_id"]) or r["target_id"]
                conds = _safe_json_list(r["conditions_json"])
                invs = _safe_json_list(r["preserved_invariants_json"])
                passages = _safe_json_list(r["supporting_passages_json"])
                papers = _safe_json_list(r["supporting_papers_json"])
                ph = papers[0] if papers else ""
                mid = (
                    r["source_id"]
                    if r["source_type"] == "FormalMechanism"
                    else (r["target_id"] if r["target_type"] == "FormalMechanism" else "")
                )
                txt = (
                    f"{src_label} --[{r['rel_type']}]--> {tgt_label}. "
                    f"Conditions: {'; '.join(conds[:3])}. "
                    f"Invariants: {'; '.join(invs[:3])}. "
                    f"Evidence: {passages[0][:240] if passages else ''}"
                )
                extra = json.dumps(
                    {
                        "rel_type": r["rel_type"],
                        "source_type": r["source_type"],
                        "source_id": r["source_id"],
                        "source_label": src_label,
                        "target_type": r["target_type"],
                        "target_id": r["target_id"],
                        "target_label": tgt_label,
                        "supporting_papers": papers[:5],
                    },
                    ensure_ascii=False,
                )
                texts.append(txt[:700])
                rows.append(
                    (
                        r["rel_id"],
                        ph,
                        mid,
                        r["rel_type"],
                        f"{src_label} {r['rel_type']} {tgt_label}"[:200],
                        (passages[0] if passages else "; ".join(conds))[:360],
                        extra,
                    )
                )
        finally:
            c.close()
        return texts, rows

    def _extract_counterevidence(self) -> tuple[list[str], list[tuple[str, str, str, str, str, str, str]]]:
        texts: list[str] = []
        rows: list[tuple[str, str, str, str, str, str, str]] = []
        c = self._ro_conn(self.consolidation_db)
        try:
            for r in c.execute(
                """
                SELECT claim_id, paper_hash, paper_name, subject, predicate, object_outcome,
                       quantitative_value, units, environment_or_population,
                       assumptions_json, applicability_conditions, comparator,
                       source_passage, epistemic_class, verification_status
                FROM scientific_claims
                WHERE predicate IN (
                    'limitation_or_failure_mode',
                    'negative_empirical_finding',
                    'counterexample_or_impossibility',
                    'replication_failure',
                    'conditional_tradeoff_finding'
                )
                AND COALESCE(lifecycle_state, 'current') != 'rejected'
                """
            ):
                subj = (r["subject"] or "").strip()
                outc = (r["object_outcome"] or "").strip()
                cond = (r["applicability_conditions"] or "").strip()
                env = (r["environment_or_population"] or "").strip()
                src_p = (r["source_passage"] or "").strip()
                txt = (
                    f"[{r['predicate']}] {subj}: {outc}. "
                    f"Failure/applicability condition: {cond} {env}. "
                    f"Passage: {src_p[:260]}"
                )
                extra = json.dumps(
                    {
                        "predicate": r["predicate"],
                        "subject": subj[:200],
                        "object_outcome": outc[:300],
                        "applicability_conditions": cond[:200],
                        "environment": env[:160],
                        "quantitative_value": r["quantitative_value"] or "",
                        "epistemic_class": r["epistemic_class"] or "",
                        "paper_name": r["paper_name"] or "",
                    },
                    ensure_ascii=False,
                )
                texts.append(txt[:700])
                rows.append(
                    (
                        r["claim_id"],
                        r["paper_hash"] or "",
                        "",
                        r["predicate"],
                        f"{subj} ({r['predicate']})"[:200],
                        (outc or src_p)[:380],
                        extra,
                    )
                )
        finally:
            c.close()
        return texts, rows

    def _extract_nmi_analogies(self) -> tuple[list[str], list[tuple[str, str, str, str, str, str, str]], list[str]]:
        """Extract domain-stripped mathematical transformation cards for mechanisms AND discipline-scoped concept senses."""
        texts: list[str] = []
        rows: list[tuple[str, str, str, str, str, str, str]] = []
        disciplines: list[str] = []
        c = self._ro_conn(self.consolidation_db)
        try:
            # 1. All active FormalMechanisms (highest-value NMI nodes)
            for r in c.execute(
                """
                SELECT mechanism_id, name, description, input_types_json, output_types_json,
                       equations_json, assumptions_json, invariants_json, computational_ops_json,
                       applicable_domains_json, verification_status, fundamentality_score
                FROM formal_mechanisms
                WHERE COALESCE(lifecycle_state, 'current') NOT IN ('rejected', 'superseded')
                """
            ):
                d_row = dict(r)
                domains = _safe_json_list(r["applicable_domains_json"])
                primary_disc = domains[0] if domains else "general"
                card = _build_domain_stripped_mechanism_card(d_row)
                extra = json.dumps(
                    {
                        "node_kind": "FormalMechanism",
                        "domains": domains,
                        "equations": _safe_json_list(r["equations_json"])[:4],
                        "invariants": _safe_json_list(r["invariants_json"])[:5],
                        "inputs": _safe_json_list(r["input_types_json"])[:4],
                        "outputs": _safe_json_list(r["output_types_json"])[:4],
                        "verification_status": r["verification_status"] or "",
                        "fundamentality_score": float(r["fundamentality_score"] or 0.0),
                    },
                    ensure_ascii=False,
                )
                texts.append(card[:900])
                rows.append((r["mechanism_id"], "", r["mechanism_id"], primary_disc, r["name"][:200], card[:380], extra))
                disciplines.append(primary_disc)

            # 2. Discipline-scoped ConceptSenses that carry mechanism_summary / inputs_outputs
            for r in c.execute(
                """
                SELECT sense_id, term, canonical_id, discipline, mechanism_summary,
                       inputs_outputs, governing_assumptions, supporting_papers_json
                FROM concept_senses
                WHERE length(COALESCE(mechanism_summary, '')) >= 30
                """
            ):
                disc = (r["discipline"] or "general").strip()
                msum = _strip_domain_jargon(r["mechanism_summary"] or "")
                io_txt = _strip_domain_jargon(r["inputs_outputs"] or "")
                assump = _strip_domain_jargon(r["governing_assumptions"] or "")
                card = (
                    f"Mathematical transformation: {msum[:320]} | "
                    f"IO signature: {io_txt[:200]} | "
                    f"Assumptions: {assump[:180]}"
                )
                papers = _safe_json_list(r["supporting_papers_json"])
                extra = json.dumps(
                    {
                        "node_kind": "ConceptSense",
                        "domains": [disc],
                        "canonical_id": r["canonical_id"] or "",
                        "supporting_papers": papers[:5],
                    },
                    ensure_ascii=False,
                )
                texts.append(card[:800])
                rows.append((r["sense_id"], papers[0] if papers else "", "", disc, f"{r['term']} ({disc})"[:200], card[:380], extra))
                disciplines.append(disc)
        finally:
            c.close()
        return texts, rows, disciplines

    # ── Main Indexing Runner ─────────────────────────────────────────────────

    def run_reindex_sync(
        self,
        *,
        spaces: list[str] | None = None,
        max_passages_per_paper: int = 5,
        max_equations: int = 60000,
        incremental: bool = False,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        selected = list(dict.fromkeys(s for s in (spaces or list(ALL_NMI_SPACES)) if s in ALL_NMI_SPACES))
        mode = "incremental" if incremental else "full"
        job_id = job_id or f"nmi_{mode}_{int(time.time())}"
        t_job = time.perf_counter()

        health = self.coproc.health(timeout=5.0)
        if not health.get("reachable"):
            raise RuntimeError(f"Tenstorrent Grayskull coprocessor unreachable at {self.coproc.base_url}: {health.get('error')}")

        tel_start = self.coproc.telemetry(timeout=5.0)
        manifest = self.store.read_manifest()
        if "spaces" not in manifest or not isinstance(manifest["spaces"], dict):
            manifest["spaces"] = {}

        job_st = {
            "job_id": job_id,
            "mode": mode,
            "state": "running",
            "requested_spaces": selected,
            "spaces_completed": [],
            "active_space": None,
            "active_done": 0,
            "active_total": 0,
            "active_passages_per_sec": 0.0,
            "total_vectors_indexed": 0,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "finished_at": None,
            "error": None,
        }
        self.store.write_job_status(job_st)

        total_vecs = 0
        per_space_perf: dict[str, Any] = {}

        def _update_prog(sp: str) -> Any:
            last_t = [0.0]
            def _cb(done: int, total: int, pps: float) -> None:
                now = time.monotonic()
                if now - last_t[0] >= 1.0 or done == total:
                    last_t[0] = now
                    job_st["active_space"] = sp
                    job_st["active_done"] = done
                    job_st["active_total"] = total
                    job_st["active_passages_per_sec"] = round(pps, 1)
                    self.store.write_job_status(job_st)
            return _cb

        def _index_appendable_space(
            sp_name: str,
            texts: list[str],
            rows: list[tuple[str, str, str, str, str, str, str]],
        ) -> tuple[int, dict[str, Any]]:
            existing_h = self.store.get_space(sp_name) if incremental else None
            if incremental and existing_h is not None and existing_h.count > 0:
                existing_ids = self.store.existing_item_ids(sp_name)
                d_texts: list[str] = []
                d_rows: list[tuple[str, str, str, str, str, str, str]] = []
                for t_val, r_val in zip(texts, rows):
                    if str(r_val[0]) not in existing_ids:
                        d_texts.append(t_val)
                        d_rows.append(r_val)
                if not d_rows:
                    perf_skip = {"passages": 0, "delta_added": 0, "skipped_up_to_date": True, "wall_s": 0.0, "passages_per_sec": 0.0}
                    return 0, perf_skip
                vecs, perf = _embed_batched_pipelined(
                    self.coproc, d_texts, batch_size=512, seq_len=128, progress_cb=_update_prog(sp_name)
                )
                smeta = self.store.append_space_atomic(sp_name, vecs, d_rows)
                perf["delta_added"] = int(smeta.get("delta_added", len(d_rows)))
                perf["mode"] = "incremental"
                smeta["perf"] = perf
                manifest["spaces"][sp_name] = smeta
                return perf["delta_added"], perf

            vecs, perf = _embed_batched_pipelined(
                self.coproc, texts, batch_size=512, seq_len=128, progress_cb=_update_prog(sp_name)
            )
            smeta = self.store.write_space_atomic(sp_name, vecs, rows)
            perf["mode"] = "full"
            smeta["perf"] = perf
            manifest["spaces"][sp_name] = smeta
            return len(rows), perf

        for sp in selected:
            if self._cancel_event.is_set():
                job_st["state"] = "cancelled"
                job_st["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                self.store.write_job_status(job_st)
                return job_st

            logger.info("NMI indexing space=%s mode=%s ...", sp, mode)
            job_st["active_space"] = sp
            job_st["active_done"] = 0
            self.store.write_job_status(job_st)

            if sp == "abstracts":
                texts, rows = self._extract_abstracts()
                added, perf = _index_appendable_space(sp, texts, rows)
                total_vecs += added
                per_space_perf[sp] = perf

            elif sp == "passages":
                texts, rows = self._extract_passages(max_per_paper=max_passages_per_paper)
                added, perf = _index_appendable_space(sp, texts, rows)
                total_vecs += added
                per_space_perf[sp] = perf

            elif sp == "mechanisms":
                texts, rows, in_t, in_r, out_t, out_r = self._extract_mechanisms()
                existing_ids = self.store.existing_item_ids("mechanisms") if incremental else set()
                new_count = sum(1 for r in rows if str(r[0]) not in existing_ids)
                if incremental and existing_ids and new_count == 0 and self.store.get_space("mech_inputs") is not None:
                    per_space_perf[sp] = {"passages": 0, "delta_added": 0, "skipped_up_to_date": True, "wall_s": 0.0, "passages_per_sec": 0.0}
                else:
                    vecs, perf = _embed_batched_pipelined(self.coproc, texts, batch_size=256, seq_len=128, progress_cb=_update_prog(sp))
                    smeta = self.store.write_space_atomic("mechanisms", vecs, rows)
                    perf["delta_added"] = new_count if incremental else len(rows)
                    perf["mode"] = "incremental_recalibrate" if incremental else "full"
                    smeta["perf"] = perf
                    manifest["spaces"]["mechanisms"] = smeta

                    in_vecs, _in_perf = _embed_batched_pipelined(self.coproc, in_t, batch_size=256, seq_len=128)
                    out_vecs, _out_perf = _embed_batched_pipelined(self.coproc, out_t, batch_size=256, seq_len=128)
                    manifest["spaces"]["mech_inputs"] = self.store.write_space_atomic("mech_inputs", in_vecs, in_r)
                    manifest["spaces"]["mech_outputs"] = self.store.write_space_atomic("mech_outputs", out_vecs, out_r)
                    total_vecs += len(rows) + len(in_r) + len(out_r)
                    per_space_perf[sp] = perf

            elif sp == "equations":
                texts, rows = self._extract_equations(max_equations=max_equations)
                added, perf = _index_appendable_space(sp, texts, rows)
                total_vecs += added
                per_space_perf[sp] = perf

            elif sp == "graph_relations":
                texts, rows = self._extract_graph_relations()
                added, perf = _index_appendable_space(sp, texts, rows)
                total_vecs += added
                per_space_perf[sp] = perf

            elif sp == "counterevidence":
                texts, rows = self._extract_counterevidence()
                added, perf = _index_appendable_space(sp, texts, rows)
                total_vecs += added
                per_space_perf[sp] = perf

            elif sp == "nmi_analogies":
                texts, rows, disciplines = self._extract_nmi_analogies()
                existing_ids = self.store.existing_item_ids("nmi_analogies") if incremental else set()
                new_count = sum(1 for r in rows if str(r[0]) not in existing_ids)
                if incremental and existing_ids and new_count == 0 and self.store.load_debias_projection() is not None:
                    per_space_perf[sp] = {"passages": 0, "delta_added": 0, "skipped_up_to_date": True, "wall_s": 0.0, "passages_per_sec": 0.0}
                else:
                    vecs_raw, perf = _embed_batched_pipelined(self.coproc, texts, batch_size=512, seq_len=128, progress_cb=_update_prog(sp))
                    # Fit ABTT isotropic centering on FormalMechanism nodes (rows with non-empty mechanism_id)
                    vecs_f32 = vecs_raw.astype(np.float32)
                    mech_idx = [i for i, r in enumerate(rows) if r[2]]
                    fit_vecs = vecs_f32[mech_idx] if len(mech_idx) >= 32 else vecs_f32
                    fit_discs = [disciplines[i] for i in mech_idx] if len(mech_idx) >= 32 else disciplines
                    mean_vec, P_nmi = _compute_orthogonal_domain_debias_matrix(
                        fit_vecs, fit_discs, n_abtt_pcs=2, n_domain_components=0, strength=0.70
                    )
                    self.store.save_debias_projection(P_nmi, mean_vec=mean_vec)
                    vecs_centered = vecs_f32 - mean_vec

                    proj_out = np.empty_like(vecs_f32)
                    proj_dev_ms = 0.0
                    for s in range(0, vecs_centered.shape[0], 2048):
                        e = min(vecs_centered.shape[0], s + 2048)
                        chunk_p, dms = self.coproc.project(vecs_centered[s:e], P_nmi, l2_normalize=True)
                        proj_out[s:e] = chunk_p
                        proj_dev_ms += dms
                    smeta = self.store.write_space_atomic(sp, proj_out.astype(np.float16), rows)
                    perf["debias_proj_device_ms"] = round(proj_dev_ms, 2)
                    perf["abtt_pcs"] = 2
                    perf["abtt_strength"] = 0.70
                    perf["delta_added"] = new_count if incremental else len(rows)
                    perf["mode"] = "incremental_recalibrate" if incremental else "full"
                    smeta["perf"] = perf
                    manifest["spaces"][sp] = smeta
                    total_vecs += len(rows)
                    per_space_perf[sp] = perf

            job_st["spaces_completed"].append(sp)
            job_st["total_vectors_indexed"] = total_vecs
            self.store.write_job_status(job_st)

        wall_total = max(1e-6, time.perf_counter() - t_job)
        tel_end = self.coproc.telemetry(timeout=5.0)
        combined_w = float(tel_end.get("combined_card_power_w") or tel_start.get("combined_card_power_w") or 100.0)
        energy_wh = (combined_w * wall_total) / 3600.0

        manifest["model"] = health.get("model", "bge-small-en-v1.5")
        manifest["precision_profile"] = health.get("precision_profile", "bfp8_hifi2")
        manifest["dim"] = int(health.get("embedding_dim", 384))
        manifest["coprocessor_url"] = self.coproc.base_url
        manifest["cards"] = health.get("cards", ["Grayskull e150 (dev0)", "Grayskull e75 (dev1)"])
        manifest["last_indexed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        manifest["last_run_stats"] = {
            "job_id": job_id,
            "mode": mode,
            "spaces_rebuilt": selected,
            "total_vectors_this_run": total_vecs,
            "wall_s": round(wall_total, 2),
            "overall_passages_per_sec": round(total_vecs / wall_total, 1),
            "estimated_card_power_w": round(combined_w, 1),
            "estimated_card_energy_wh": round(energy_wh, 4),
            "per_space": per_space_perf,
        }
        self.store.write_manifest(manifest)

        job_st["state"] = "completed"
        job_st["active_space"] = None
        job_st["total_vectors_indexed"] = total_vecs
        job_st["wall_s"] = round(wall_total, 2)
        job_st["overall_passages_per_sec"] = round(total_vecs / wall_total, 1)
        job_st["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.store.write_job_status(job_st)
        return job_st
