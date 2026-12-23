"""Hybrid Neural-Symbolic Retrieval & Neural Mechanism Index (NMI) tools for PGIS.

Implements the 10 Tenstorrent Grayskull-backed MCP tools complementing the existing 18 PGIS tools:
  19. neural_search
  20. mechanism_similarity
  21. cross_domain_search
  22. counterevidence_search
  23. composition_candidates
  24. neural_index_status
  25. reindex_corpus
  26. mine_novel_analogies
  27. verify_novel_bridges
  28. mathematical_atlas
"""

from __future__ import annotations

import html
import json
import logging
import math
import sqlite3
import threading
import time
from typing import Any

import numpy as np

from pgis.nmi_indexer import _build_domain_stripped_mechanism_card, _strip_domain_jargon
from pgis.nmi_store import ALL_NMI_SPACES

logger = logging.getLogger("pgis.retrieval.neural")


def _norm_domains(raw: Any) -> set[str]:
    if not raw:
        return set()
    if isinstance(raw, str):
        return {raw.strip().lower()} if raw.strip() else set()
    if isinstance(raw, (list, tuple, set)):
        return {str(x).strip().lower() for x in raw if str(x).strip()}
    return set()


def _token_set(text: str) -> set[str]:
    out = set()
    buf = []
    for ch in (text or "").lower():
        if ch.isalnum():
            buf.append(ch)
        else:
            if len(buf) >= 3:
                out.add("".join(buf))
            buf = []
    if len(buf) >= 3:
        out.add("".join(buf))
    return out


def _rrf_fuse(
    ranked_lists: list[tuple[str, list[tuple[str, float, dict[str, Any]]]]],
    *,
    k: float = 60.0,
) -> list[dict[str, Any]]:
    """Reciprocal Rank Fusion over named ranked candidate lists `(source, [(key, raw_score, payload)])`."""
    fused_scores: dict[str, float] = {}
    payloads: dict[str, dict[str, Any]] = {}
    sources: dict[str, dict[str, Any]] = {}

    for src_name, items in ranked_lists:
        for rank, (key, raw_score, payload) in enumerate(items, start=1):
            if not key:
                continue
            fused_scores[key] = fused_scores.get(key, 0.0) + (1.0 / (k + rank))
            if key not in payloads:
                payloads[key] = dict(payload)
            else:
                for pk, pv in payload.items():
                    if pv and not payloads[key].get(pk):
                        payloads[key][pk] = pv
            sources.setdefault(key, {})[src_name] = {
                "rank": rank,
                "score": round(float(raw_score), 5),
            }

    ranked = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)
    out: list[dict[str, Any]] = []
    for key, rrf_s in ranked:
        item = payloads[key]
        item["hybrid_rrf_score"] = round(rrf_s, 6)
        item["retrieval_signals"] = sources[key]
        out.append(item)
    return out


class _NeuralToolsMixin:
    """Mixin adding the 7 Tenstorrent Grayskull Neural Mechanism Index tools to RetrievalService."""

    def _embed_query_vec(
        self, query: str, *, is_bge_query: bool = True, debias_nmi: bool = False
    ) -> tuple[np.ndarray, dict[str, Any]]:
        vec, meta = self.nmi_coprocessor.embed_query(query, seq_len=128, is_bge_query=is_bge_query)
        if debias_nmi:
            proj = self.nmi_store.load_debias_projection()
            mean_v = self.nmi_store.load_debias_mean()
            if proj is not None and proj.shape[0] == vec.shape[0]:
                v = vec.astype(np.float32)
                if mean_v is not None and mean_v.shape[0] == v.shape[0]:
                    v = v - mean_v
                v = v @ proj
                n = float(np.linalg.norm(v))
                if n > 1e-12:
                    vec = (v / n).astype(np.float32)
                meta["domain_debiased"] = True
        return vec, meta

    def _resolve_seed_mechanism(self, identifier: str) -> dict[str, Any] | None:
        ident = (identifier or "").strip()
        if not ident:
            return None
        try:
            m = self.consolidation.get_mechanism(ident)
            if m:
                return m
        except Exception:
            pass
        try:
            hits = self.consolidation.search_mechanisms(ident, limit=3)
            if hits:
                # Prefer exact/case-insensitive name match or top hit if strongly overlapping
                low = ident.lower()
                for h in hits:
                    if (h.get("name") or "").strip().lower() == low or (h.get("mechanism_id") or "").lower() == low:
                        return self.consolidation.get_mechanism(h["mechanism_id"]) or h
                top = hits[0]
                return self.consolidation.get_mechanism(top["mechanism_id"]) or top
        except Exception:
            pass
        return None

    def _fetch_mech_relationships_map(self, mechanism_id: str) -> dict[str, list[dict[str, Any]]]:
        """Return `{other_id: [rel_dict, ...]}` for all symbolic edges touching `mechanism_id`."""
        rel_map: dict[str, list[dict[str, Any]]] = {}
        if not mechanism_id:
            return rel_map
        try:
            m = self.consolidation.get_mechanism(mechanism_id)
            if not m:
                return rel_map
            for r in (m.get("relationships") or []):
                src = r.get("source_id") or ""
                tgt = r.get("target_id") or ""
                other = tgt if src == mechanism_id else src
                if other:
                    rel_map.setdefault(other, []).append(
                        {
                            "rel_type": r.get("rel_type"),
                            "direction": "outgoing" if src == mechanism_id else "incoming",
                            "conditions": r.get("conditions") or [],
                            "preserved_invariants": r.get("preserved_invariants") or [],
                        }
                    )
        except Exception:
            pass
        return rel_map

    def _load_mech_graph_context(self) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
        """Load lightweight mechanism relationship adjacency + paper-hash sets from consolidation.db (TTL 60s)."""
        now = time.monotonic()
        cache = getattr(self, "_nmi_graph_ctx_cache", None)
        if cache is not None and (now - cache[0]) < 60.0:
            return cache[1], cache[2]

        adj: dict[str, set[str]] = {}
        mech_papers: dict[str, set[str]] = {}
        cdb = (
            getattr(self.config, "consolidation_db_path", None)
            or getattr(self.config, "consolidation_db", None)
        )
        if cdb is None:
            return adj, mech_papers
        try:
            conn = sqlite3.connect(f"file:{cdb}?mode=ro", uri=True, timeout=5.0)
            try:
                for src, tgt in conn.execute(
                    "SELECT source_id, target_id FROM scientific_relationships "
                    "WHERE COALESCE(lifecycle_state, 'current') != 'rejected' "
                    "AND source_id IS NOT NULL AND target_id IS NOT NULL"
                ):
                    s_id = str(src).strip()
                    t_id = str(tgt).strip()
                    if s_id and t_id and s_id != t_id:
                        adj.setdefault(s_id, set()).add(t_id)
                        adj.setdefault(t_id, set()).add(s_id)

                for mid, raw_ents, raw_pass in conn.execute(
                    "SELECT mechanism_id, source_entities_json, source_passages_json "
                    "FROM formal_mechanisms "
                    "WHERE COALESCE(lifecycle_state, 'current') NOT IN ('rejected', 'superseded')"
                ):
                    mid_s = str(mid).strip()
                    if not mid_s:
                        continue
                    papers: set[str] = set()
                    for raw_col in (raw_ents, raw_pass):
                        if not raw_col:
                            continue
                        try:
                            parsed = json.loads(raw_col)
                        except (TypeError, ValueError):
                            parsed = None
                        if isinstance(parsed, list):
                            for item in parsed:
                                if isinstance(item, dict):
                                    ph = item.get("paper_hash") or item.get("paper_name") or item.get("paper_id")
                                    if ph:
                                        papers.add(str(ph).strip())
                                elif isinstance(item, str) and item.strip():
                                    papers.add(item.strip()[:80])
                    if papers:
                        mech_papers[mid_s] = papers
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("Could not load mechanism graph context: %s", exc)

        self._nmi_graph_ctx_cache = (now, adj, mech_papers)
        return adj, mech_papers

    @staticmethod
    def _citation_hop_distance(
        src_id: str,
        dst_id: str,
        adj: dict[str, set[str]],
        mech_papers: dict[str, set[str]],
    ) -> tuple[str, float]:
        """Estimate citation/graph hop distance between two mechanisms & return `(hops_label, novelty_bonus)`."""
        if not src_id or not dst_id or src_id == dst_id:
            return ("0", 0.0)
        p_src = mech_papers.get(src_id)
        p_dst = mech_papers.get(dst_id)
        if p_src and p_dst and (p_src & p_dst):
            return ("0", 0.0)
        nbrs_src = adj.get(src_id)
        if nbrs_src:
            if dst_id in nbrs_src:
                return ("1", 0.0)
            nbrs_dst = adj.get(dst_id)
            if nbrs_dst and (nbrs_src & nbrs_dst):
                return ("2", 0.02)
        return ("3+", 0.05)

    # ── Tool 19: neural_search ───────────────────────────────────────────────

    def neural_search(
        self,
        query: str,
        *,
        space: str = "all",
        limit: int = 10,
        hybrid: bool = True,
        include_partial: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        limit = max(1, min(self.config.max_results, int(limit)))
        space_norm = (space or "all").strip().lower()
        valid_spaces = set(ALL_NMI_SPACES) | {"all"}
        if space_norm not in valid_spaces:
            raise ValueError(
                f"Invalid space '{space}'. Must be one of: all, {', '.join(ALL_NMI_SPACES)}."
            )

        def _compute() -> dict[str, Any]:
            t0 = time.perf_counter()
            manifest = self.nmi_store.read_manifest()
            avail = self.nmi_store.available_spaces()
            if not avail:
                return {
                    "available": False,
                    "query": query,
                    "space": space_norm,
                    "results": [],
                    "count": 0,
                    "error": "Neural index is not built yet. Run reindex_corpus first.",
                }

            try:
                q_vec, emb_meta = self._embed_query_vec(
                    query, is_bge_query=True, debias_nmi=(space_norm == "nmi_analogies")
                )
            except Exception as exc:
                logger.warning("neural_search coprocessor unavailable: %s", exc)
                return {
                    "available": False,
                    "degraded": True,
                    "query": query,
                    "space": space_norm,
                    "results": [],
                    "count": 0,
                    "error": f"Tenstorrent Grayskull coprocessor unavailable: {exc}",
                }
            target_spaces = (
                [s for s in ("abstracts", "passages", "mechanisms", "equations") if s in avail]
                if space_norm == "all"
                else ([space_norm] if space_norm in avail else [])
            )

            ineligible = (
                frozenset()
                if include_partial
                else self.consolidation.get_ineligible_paper_hashes(
                    dimension="mechanism_support_accounting"
                )
            )

            # Query target neural spaces in parallel via _io_pool
            futs = {
                sp: self._io_pool.submit(
                    self.nmi_store.search_space, sp, q_vec, limit=limit * 2, oversample=4
                )
                for sp in target_spaces
            }
            neural_ranked: list[tuple[str, float, dict[str, Any]]] = []
            per_space_counts: dict[str, int] = {}
            for sp, fut in futs.items():
                hits = fut.result()
                kept = 0
                for h in hits:
                    ph = h.get("paper_hash") or ""
                    if ph and ph in ineligible:
                        continue
                    key = h.get("mechanism_id") or (f"paper:{ph}" if ph and sp in ("abstracts", "passages") else h["item_id"])
                    neural_ranked.append((key, float(h["neural_score"]), h))
                    kept += 1
                per_space_counts[sp] = kept

            # Sort combined neural hits by raw cosine score
            neural_ranked.sort(key=lambda x: x[1], reverse=True)
            # Deduplicate keeping highest-scoring entry per key
            dedup_neural: list[tuple[str, float, dict[str, Any]]] = []
            seen_k: set[str] = set()
            for k, sc, h in neural_ranked:
                if k in seen_k:
                    continue
                seen_k.add(k)
                dedup_neural.append((k, sc, h))

            ranked_lists: list[tuple[str, list[tuple[str, float, dict[str, Any]]]]] = [
                ("grayskull_neural", dedup_neural[: limit * 3])
            ]

            # Hybrid Neural-Symbolic Fusion (Phase V): fuse with Neo4j/FTS symbolic PGIS search!
            if hybrid:
                sym_items: list[tuple[str, float, dict[str, Any]]] = []
                if space_norm in ("all", "abstracts", "passages"):
                    try:
                        p_res, _ = self.search_papers(query, limit=limit, include_partial=include_partial)
                        for p in (p_res.get("papers") or []):
                            ph = p.get("paper_hash") or ""
                            if not ph:
                                continue
                            sym_items.append(
                                (
                                    f"paper:{ph}",
                                    float(p.get("relevance_score") or p.get("score") or 0.5),
                                    {
                                        "item_id": f"paper:{ph}",
                                        "paper_hash": ph,
                                        "mechanism_id": "",
                                        "space": "symbolic_papers",
                                        "title": p.get("title") or p.get("paper_name") or ph,
                                        "snippet": p.get("summary_preview") or "",
                                        "extra": {
                                            "arxiv_id": p.get("arxiv_id"),
                                            "doi": p.get("doi"),
                                            "document_category": p.get("document_category"),
                                        },
                                    },
                                )
                            )
                    except Exception as exc:
                        logger.debug("Hybrid symbolic search_papers skipped: %s", exc)
                if space_norm in ("all", "mechanisms", "nmi_analogies"):
                    try:
                        m_hits = self.consolidation.search_mechanisms(query, limit=limit)
                        for m in m_hits:
                            mid = m.get("mechanism_id") or ""
                            if not mid:
                                continue
                            sym_items.append(
                                (
                                    mid,
                                    float(m.get("fundamentality_score") or 0.5),
                                    {
                                        "item_id": mid,
                                        "paper_hash": "",
                                        "mechanism_id": mid,
                                        "space": "symbolic_mechanisms",
                                        "title": m.get("name") or mid,
                                        "snippet": (m.get("description") or "")[:360],
                                        "extra": {
                                            "domains": m.get("applicable_domains") or [],
                                            "verification_status": m.get("verification_status") or "",
                                        },
                                    },
                                )
                            )
                    except Exception as exc:
                        logger.debug("Hybrid symbolic search_mechanisms skipped: %s", exc)
                if sym_items:
                    ranked_lists.append(("symbolic_pgis", sym_items))

            fused = _rrf_fuse(ranked_lists)[:limit] if hybrid and len(ranked_lists) > 1 else [
                dict(h, retrieval_signals={"grayskull_neural": {"rank": idx + 1, "score": round(sc, 5)}})
                for idx, (_, sc, h) in enumerate(dedup_neural[:limit])
            ]

            # Enrich paper results with provenance/canonical titles
            paper_hashes = [r["paper_hash"] for r in fused if r.get("paper_hash")]
            prov_map = self.consolidation.get_provenance_by_hashes(paper_hashes) if paper_hashes else {}
            for r in fused:
                ph = r.get("paper_hash") or ""
                if ph and ph in prov_map:
                    pr = prov_map[ph]
                    if pr.get("canonical_title"):
                        r["canonical_title"] = pr["canonical_title"]
                    if pr.get("arxiv_id"):
                        r["arxiv_id"] = pr["arxiv_id"]
                    if pr.get("doi"):
                        r["doi"] = pr["doi"]

            return {
                "available": True,
                "query": query,
                "space": space_norm,
                "hybrid_fusion": hybrid,
                "searched_spaces": target_spaces,
                "per_space_candidates": per_space_counts,
                "model": manifest.get("model", emb_meta.get("model", "")),
                "precision_profile": manifest.get("precision_profile", emb_meta.get("precision_profile", "")),
                "coprocessor_embed_ms": round(float(emb_meta.get("wall_ms", 0.0)), 2),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "count": len(fused),
                "results": fused,
            }

        return self._cached(
            "neural_search",
            {
                "query": query.strip().lower(),
                "space": space_norm,
                "limit": limit,
                "hybrid": hybrid,
                "include_partial": include_partial,
            },
            _compute,
        )

    # ── Tool 20: mechanism_similarity ────────────────────────────────────────

    def mechanism_similarity(
        self,
        mechanism_or_query: str,
        *,
        limit: int = 10,
        use_nmi_space: bool = True,
        include_symbolic_edges: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        limit = max(1, min(self.config.max_results, int(limit)))

        def _compute() -> dict[str, Any]:
            t0 = time.perf_counter()
            seed = self._resolve_seed_mechanism(mechanism_or_query)
            seed_id = (seed or {}).get("mechanism_id") or ""
            emb_meta: dict[str, Any] = {}

            # Retrieve stored vectors if seed mechanism exists, else embed query on Grayskull
            mech_vec: np.ndarray | None = None
            nmi_vec: np.ndarray | None = None
            if seed_id:
                mv = self.nmi_store.get_vector_for_mechanism("mechanisms", seed_id)
                if mv is not None:
                    mech_vec = mv[0]
                nv = self.nmi_store.get_vector_for_mechanism("nmi_analogies", seed_id)
                if nv is not None:
                    nmi_vec = nv[0]

            try:
                if mech_vec is None:
                    mech_vec, emb_meta = self._embed_query_vec(mechanism_or_query, is_bge_query=True, debias_nmi=False)
                if use_nmi_space and nmi_vec is None:
                    card = _build_domain_stripped_mechanism_card(seed) if seed else _strip_domain_jargon(mechanism_or_query)
                    nmi_vec, emb_meta = self._embed_query_vec(card, is_bge_query=False, debias_nmi=True)
            except Exception as exc:
                logger.warning("mechanism_similarity coprocessor unavailable: %s", exc)
                return {
                    "available": False,
                    "degraded": True,
                    "query": mechanism_or_query,
                    "count": 0,
                    "analogous_mechanisms": [],
                    "error": f"Tenstorrent Grayskull coprocessor unavailable: {exc}",
                }

            mech_hits = self.nmi_store.search_space("mechanisms", mech_vec, limit=max(limit * 8, 150), oversample=4)
            # Search broadly across nmi_analogies so all top FormalMechanisms are captured alongside ConceptSenses
            nmi_hits = (
                self.nmi_store.search_space("nmi_analogies", nmi_vec, limit=max(limit * 50, 1200), oversample=1)
                if (use_nmi_space and nmi_vec is not None)
                else []
            )

            # Combine scores per mechanism_id (60% NMI structural + 40% full mechanism semantic)
            by_mid: dict[str, dict[str, Any]] = {}
            for h in mech_hits:
                mid = h.get("mechanism_id") or ""
                if not mid or mid == seed_id:
                    continue
                by_mid[mid] = {
                    "mechanism_id": mid,
                    "name": h.get("title") or mid,
                    "discipline": h.get("discipline") or "",
                    "domains": (h.get("extra") or {}).get("domains") or [],
                    "snippet": h.get("snippet") or "",
                    "equations": (h.get("extra") or {}).get("equations") or [],
                    "invariants": (h.get("extra") or {}).get("invariants") or [],
                    "verification_status": (h.get("extra") or {}).get("verification_status") or "",
                    "mechanism_semantic_score": float(h["neural_score"]),
                    "nmi_structural_score": 0.0,
                }
            for h in nmi_hits:
                mid = h.get("mechanism_id") or ""
                if not mid or mid == seed_id:
                    continue
                if mid not in by_mid:
                    by_mid[mid] = {
                        "mechanism_id": mid,
                        "name": h.get("title") or mid,
                        "discipline": h.get("discipline") or "",
                        "domains": (h.get("extra") or {}).get("domains") or [],
                        "snippet": h.get("snippet") or "",
                        "equations": (h.get("extra") or {}).get("equations") or [],
                        "invariants": (h.get("extra") or {}).get("invariants") or [],
                        "verification_status": (h.get("extra") or {}).get("verification_status") or "",
                        "mechanism_semantic_score": 0.0,
                        "nmi_structural_score": float(h["neural_score"]),
                    }
                else:
                    by_mid[mid]["nmi_structural_score"] = float(h["neural_score"])

            rel_map = self._fetch_mech_relationships_map(seed_id) if (include_symbolic_edges and seed_id) else {}
            seed_inv_toks = _token_set(" ".join((seed or {}).get("invariants") or [])) if seed else set()
            seed_domains = _norm_domains((seed or {}).get("applicable_domains")) if seed else set()

            scored: list[dict[str, Any]] = []
            for mid, rec in by_mid.items():
                if use_nmi_space:
                    comb = 0.60 * rec["nmi_structural_score"] + 0.40 * rec["mechanism_semantic_score"]
                else:
                    comb = rec["mechanism_semantic_score"]
                cand_inv_toks = _token_set(" ".join(rec.get("invariants") or []))
                inv_overlap = (
                    len(seed_inv_toks & cand_inv_toks) / max(1, len(seed_inv_toks | cand_inv_toks))
                    if (seed_inv_toks and cand_inv_toks)
                    else 0.0
                )
                # Slight symbolic invariant boost when invariants overlap genuinely
                rec["invariant_jaccard"] = round(inv_overlap, 4)
                rec["combined_similarity"] = round(comb + 0.08 * inv_overlap, 5)
                cand_domains = _norm_domains(rec.get("domains") or rec.get("discipline"))
                rec["cross_domain"] = bool(seed_domains and cand_domains and not (seed_domains & cand_domains))
                if mid in rel_map:
                    rec["existing_symbolic_edges"] = rel_map[mid]
                scored.append(rec)

            scored.sort(key=lambda x: x["combined_similarity"], reverse=True)
            top = scored[:limit]
            return {
                "available": True,
                "query": mechanism_or_query,
                "resolved_seed_mechanism": (
                    {
                        "mechanism_id": seed_id,
                        "name": seed.get("name"),
                        "domains": seed.get("applicable_domains") or [],
                        "equations": (seed.get("equations") or [])[:3],
                        "verification_status": seed.get("verification_status"),
                    }
                    if seed
                    else None
                ),
                "use_nmi_space": use_nmi_space,
                "coprocessor_embed_ms": round(float(emb_meta.get("wall_ms", 0.0)), 2),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "count": len(top),
                "analogous_mechanisms": top,
            }

        return self._cached(
            "mechanism_similarity",
            {
                "mechanism_or_query": mechanism_or_query.strip().lower(),
                "limit": limit,
                "use_nmi_space": use_nmi_space,
                "include_symbolic_edges": include_symbolic_edges,
            },
            _compute,
        )

    # ── Tool 21: cross_domain_search ─────────────────────────────────────────

    def cross_domain_search(
        self,
        query_or_mechanism: str,
        *,
        source_domain: str = "",
        limit: int = 10,
        min_score: float = 0.25,
        include_senses: bool = True,
        boost_citation_distance: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        limit = max(1, min(self.config.max_results, int(limit)))

        def _compute() -> dict[str, Any]:
            t0 = time.perf_counter()
            seed = self._resolve_seed_mechanism(query_or_mechanism)
            seed_id = (seed or {}).get("mechanism_id") or ""
            excluded_domains = _norm_domains(source_domain)
            if seed:
                excluded_domains |= _norm_domains(seed.get("applicable_domains"))

            emb_meta: dict[str, Any] = {}
            q_vec: np.ndarray | None = None
            if seed_id:
                nv = self.nmi_store.get_vector_for_mechanism("nmi_analogies", seed_id)
                if nv is not None:
                    q_vec = nv[0]
            if q_vec is None:
                stripped = (
                    _build_domain_stripped_mechanism_card(seed)
                    if seed
                    else _strip_domain_jargon(query_or_mechanism)
                )
                try:
                    q_vec, emb_meta = self._embed_query_vec(
                        stripped or query_or_mechanism, is_bge_query=False, debias_nmi=True
                    )
                except Exception as exc:
                    logger.warning("cross_domain_search coprocessor unavailable: %s", exc)
                    return {
                        "available": False,
                        "degraded": True,
                        "query": query_or_mechanism,
                        "count": 0,
                        "cross_domain_analogies": [],
                        "error": f"Tenstorrent Grayskull coprocessor unavailable: {exc}",
                    }

            raw_hits = self.nmi_store.search_space(
                "nmi_analogies", q_vec, limit=limit * 8, min_score=min_score, oversample=6
            )
            rel_map = self._fetch_mech_relationships_map(seed_id) if seed_id else {}
            adj, mech_papers = (
                self._load_mech_graph_context() if (boost_citation_distance and seed_id) else ({}, {})
            )

            # Enforce genuine cross-domain separation & discipline diversity!
            cross_hits: list[dict[str, Any]] = []
            same_domain_fallback: list[dict[str, Any]] = []
            disc_counts: dict[str, int] = {}
            max_per_disc = max(2, math.ceil(limit / 3))

            for h in raw_hits:
                extra = h.get("extra") or {}
                node_kind = extra.get("node_kind", "FormalMechanism")
                if not include_senses and node_kind != "FormalMechanism":
                    continue
                mid = h.get("mechanism_id") or ""
                if seed_id and mid == seed_id:
                    continue

                cand_domains = _norm_domains(extra.get("domains") or h.get("discipline"))
                primary_d = (h.get("discipline") or "general").strip().lower()
                is_strictly_cross = bool(
                    not excluded_domains or (cand_domains and not (cand_domains & excluded_domains))
                )
                # Also admit multi-domain mechanisms that bring at least one genuinely distinct new domain
                novel_domains = sorted(cand_domains - excluded_domains)
                base_score = float(h["neural_score"])
                if boost_citation_distance and seed_id and mid:
                    cit_hops, cit_bonus = self._citation_hop_distance(seed_id, mid, adj, mech_papers)
                else:
                    cit_hops, cit_bonus = ("unknown", 0.0)
                final_score = round(base_score + cit_bonus, 5)
                entry = {
                    "item_id": h["item_id"],
                    "node_kind": node_kind,
                    "mechanism_id": mid,
                    "name": h.get("title") or h["item_id"],
                    "primary_discipline": primary_d,
                    "domains": sorted(cand_domains),
                    "novel_target_domains": novel_domains,
                    "strictly_disjoint_domain": is_strictly_cross,
                    "nmi_analogy_score": base_score,
                    "citation_hops": cit_hops,
                    "citation_distance_bonus": round(cit_bonus, 4),
                    "final_analogy_score": final_score,
                    "equations": extra.get("equations") or [],
                    "invariants": extra.get("invariants") or [],
                    "structural_card": h.get("snippet") or "",
                    "verification_status": extra.get("verification_status") or "",
                    "existing_symbolic_edges": rel_map.get(mid, []) if mid else [],
                    "novel_unlinked_analogy": bool(mid and mid not in rel_map),
                }
                if is_strictly_cross or novel_domains:
                    if disc_counts.get(primary_d, 0) < max_per_disc:
                        disc_counts[primary_d] = disc_counts.get(primary_d, 0) + 1
                        cross_hits.append(entry)
                else:
                    same_domain_fallback.append(entry)
                if len(cross_hits) >= limit:
                    break

            # Sort strictly disjoint cross-domain analogies first, then by boosted final score
            cross_hits.sort(
                key=lambda x: (1 if x["strictly_disjoint_domain"] else 0, x["final_analogy_score"]),
                reverse=True,
            )
            final = cross_hits[:limit]
            unique_target_domains = sorted({d for x in final for d in x["novel_target_domains"]})

            return {
                "available": True,
                "query": query_or_mechanism,
                "source_domains_excluded": sorted(excluded_domains),
                "resolved_seed_mechanism": (
                    {"mechanism_id": seed_id, "name": seed.get("name")} if seed else None
                ),
                "domain_debiasing_active": self.nmi_store.load_debias_projection() is not None,
                "citation_distance_boost_active": bool(boost_citation_distance),
                "distinct_target_domains_reached": len(unique_target_domains),
                "target_domains": unique_target_domains,
                "coprocessor_embed_ms": round(float(emb_meta.get("wall_ms", 0.0)), 2),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "count": len(final),
                "cross_domain_analogies": final,
            }

        return self._cached(
            "cross_domain_search",
            {
                "query_or_mechanism": query_or_mechanism.strip().lower(),
                "source_domain": source_domain.strip().lower(),
                "limit": limit,
                "min_score": round(min_score, 3),
                "include_senses": include_senses,
                "boost_citation_distance": boost_citation_distance,
            },
            _compute,
        )

    # ── Tool 22: counterevidence_search ──────────────────────────────────────

    def counterevidence_search(
        self,
        claim_or_topic: str,
        *,
        limit: int = 10,
        predicate_filter: str = "",
        hybrid: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        limit = max(1, min(self.config.max_results, int(limit)))
        pred_f = (predicate_filter or "").strip().lower()

        def _compute() -> dict[str, Any]:
            t0 = time.perf_counter()
            try:
                q_vec, emb_meta = self._embed_query_vec(claim_or_topic, is_bge_query=True, debias_nmi=False)
            except Exception as exc:
                logger.warning("counterevidence_search coprocessor unavailable: %s", exc)
                return {
                    "available": False,
                    "degraded": True,
                    "claim_or_topic": claim_or_topic,
                    "count": 0,
                    "counterevidence": [],
                    "error": f"Tenstorrent Grayskull coprocessor unavailable: {exc}",
                }
            raw_hits = self.nmi_store.search_space(
                "counterevidence", q_vec, limit=limit * 4, oversample=6
            )
            neural_items: list[tuple[str, float, dict[str, Any]]] = []
            for h in raw_hits:
                extra = h.get("extra") or {}
                pred = (extra.get("predicate") or h.get("discipline") or "").lower()
                if pred_f and pred != pred_f:
                    continue
                neural_items.append(
                    (
                        h["item_id"],
                        float(h["neural_score"]),
                        {
                            "claim_id": h["item_id"],
                            "paper_hash": h.get("paper_hash") or "",
                            "paper_name": extra.get("paper_name") or "",
                            "predicate": pred,
                            "subject": extra.get("subject") or h.get("title") or "",
                            "failure_or_negative_outcome": extra.get("object_outcome") or h.get("snippet") or "",
                            "applicability_conditions": extra.get("applicability_conditions") or "",
                            "environment": extra.get("environment") or "",
                            "quantitative_value": extra.get("quantitative_value") or "",
                            "epistemic_class": extra.get("epistemic_class") or "",
                            "neural_score": float(h["neural_score"]),
                        },
                    )
                )

            ranked_lists: list[tuple[str, list[tuple[str, float, dict[str, Any]]]]] = [
                ("grayskull_counterevidence", neural_items[: limit * 3])
            ]

            symbolic_summary: dict[str, Any] = {}
            if hybrid:
                try:
                    sym_res, _ = self.find_counterevidence(claim_or_topic, limit=limit)
                    sym_items: list[tuple[str, float, dict[str, Any]]] = []
                    for idx, item in enumerate(sym_res.get("limitations_and_failure_modes") or []):
                        cid = item.get("claim_id") or f"sym_lim_{idx}"
                        sym_items.append(
                            (
                                cid,
                                float(item.get("relevance_score") or 0.7),
                                {
                                    "claim_id": cid,
                                    "paper_hash": item.get("paper_hash") or "",
                                    "paper_name": item.get("paper_name") or "",
                                    "predicate": item.get("predicate") or "limitation_or_failure_mode",
                                    "subject": item.get("subject") or item.get("title") or "",
                                    "failure_or_negative_outcome": item.get("object_outcome") or item.get("text") or "",
                                    "applicability_conditions": item.get("applicability_conditions") or "",
                                },
                            )
                        )
                    if sym_items:
                        ranked_lists.append(("symbolic_counterevidence", sym_items))
                    symbolic_summary = {
                        "symbolic_limitations": len(sym_res.get("limitations_and_failure_modes") or []),
                        "symbolic_critiques": len(sym_res.get("critiques_and_open_questions") or []),
                    }
                except Exception as exc:
                    logger.debug("Hybrid symbolic find_counterevidence skipped: %s", exc)

            final = _rrf_fuse(ranked_lists)[:limit] if (hybrid and len(ranked_lists) > 1) else [
                dict(it[2], retrieval_signals={"grayskull_counterevidence": {"rank": i + 1, "score": round(it[1], 5)}})
                for i, it in enumerate(neural_items[:limit])
            ]

            pred_breakdown: dict[str, int] = {}
            for x in final:
                p = x.get("predicate") or "unknown"
                pred_breakdown[p] = pred_breakdown.get(p, 0) + 1

            return {
                "available": True,
                "claim_or_topic": claim_or_topic,
                "predicate_filter": pred_f or "all",
                "hybrid_fusion": hybrid,
                "predicate_breakdown": pred_breakdown,
                "symbolic_context": symbolic_summary,
                "coprocessor_embed_ms": round(float(emb_meta.get("wall_ms", 0.0)), 2),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "count": len(final),
                "counterevidence": final,
            }

        return self._cached(
            "counterevidence_search",
            {
                "claim_or_topic": claim_or_topic.strip().lower(),
                "predicate_filter": pred_f,
                "limit": limit,
                "hybrid": hybrid,
            },
            _compute,
        )

    # ── Tool 23: composition_candidates ──────────────────────────────────────

    def composition_candidates(
        self,
        mechanism_or_goal: str,
        *,
        direction: str = "both",
        limit: int = 10,
        check_incompatibilities: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        limit = max(1, min(self.config.max_results, int(limit)))
        dir_norm = (direction or "both").strip().lower()
        if dir_norm not in ("downstream", "upstream", "both"):
            raise ValueError("direction must be one of: downstream, upstream, both.")

        def _compute() -> dict[str, Any]:
            t0 = time.perf_counter()
            seed = self._resolve_seed_mechanism(mechanism_or_goal)
            seed_id = (seed or {}).get("mechanism_id") or ""
            emb_meta: dict[str, Any] = {}

            out_vec: np.ndarray | None = None
            in_vec: np.ndarray | None = None
            if seed_id:
                ov = self.nmi_store.get_vector_for_mechanism("mech_outputs", seed_id)
                iv = self.nmi_store.get_vector_for_mechanism("mech_inputs", seed_id)
                if ov is not None:
                    out_vec = ov[0]
                if iv is not None:
                    in_vec = iv[0]

            if out_vec is None or in_vec is None:
                try:
                    q_vec, emb_meta = self._embed_query_vec(mechanism_or_goal, is_bge_query=True, debias_nmi=False)
                except Exception as exc:
                    logger.warning("composition_candidates coprocessor unavailable: %s", exc)
                    return {
                        "available": False,
                        "degraded": True,
                        "query": mechanism_or_goal,
                        "count": 0,
                        "composition_candidates": [],
                        "error": f"Tenstorrent Grayskull coprocessor unavailable: {exc}",
                    }
                if out_vec is None:
                    out_vec = q_vec
                if in_vec is None:
                    in_vec = q_vec

            rel_map = self._fetch_mech_relationships_map(seed_id) if (check_incompatibilities and seed_id) else {}
            seed_outputs_toks = _token_set(" ".join((seed or {}).get("output_types") or [])) if seed else set()
            seed_inputs_toks = _token_set(" ".join((seed or {}).get("input_types") or [])) if seed else set()

            candidates: list[dict[str, Any]] = []

            def _score_dir(hits: list[dict[str, Any]], comp_dir: str, ref_toks: set[str], target_field: str) -> None:
                for h in hits:
                    mid = h.get("mechanism_id") or ""
                    if not mid or mid == seed_id:
                        continue
                    extra = h.get("extra") or {}
                    tgt_vals = extra.get(target_field) or []
                    tgt_toks = _token_set(" ".join(tgt_vals))
                    type_overlap = (
                        len(ref_toks & tgt_toks) / max(1, len(ref_toks | tgt_toks))
                        if (ref_toks and tgt_toks)
                        else 0.0
                    )
                    edges = rel_map.get(mid, [])
                    edge_types = {e.get("rel_type") for e in edges}
                    has_incompat = "INCOMPATIBLE_ASSUMPTIONS" in edge_types
                    has_formal_comp = "COMPOSES_WITH" in edge_types
                    has_limit = "LIMITS_APPLICABILITY_OF" in edge_types
                    score = float(h["neural_score"]) + 0.12 * type_overlap + (0.15 if has_formal_comp else 0.0)
                    if has_incompat:
                        score -= 0.35

                    candidates.append(
                        {
                            "mechanism_id": mid,
                            "name": h.get("title") or mid,
                            "composition_direction": comp_dir,
                            "pipeline_sketch": (
                                f"{(seed or {}).get('name', mechanism_or_goal)} -> {h.get('title') or mid}"
                                if comp_dir == "downstream"
                                else f"{h.get('title') or mid} -> {(seed or {}).get('name', mechanism_or_goal)}"
                            ),
                            "domains": extra.get("domains") or [],
                            "candidate_inputs": extra.get("inputs") or [],
                            "candidate_outputs": extra.get("outputs") or [],
                            "invariants": extra.get("invariants") or [],
                            "interface_neural_score": round(float(h["neural_score"]), 5),
                            "symbolic_type_overlap": round(type_overlap, 4),
                            "composition_score": round(score, 5),
                            "formal_composes_edge": has_formal_comp,
                            "incompatibility_warning": has_incompat,
                            "applicability_limit_warning": has_limit,
                            "existing_symbolic_edges": edges,
                            "verification_status": extra.get("verification_status") or "",
                        }
                    )

            if dir_norm in ("downstream", "both"):
                # Match seed's OUTPUTS against candidate INPUTS!
                ds_hits = self.nmi_store.search_space("mech_inputs", out_vec, limit=limit * 2, oversample=4)
                _score_dir(ds_hits, "downstream", seed_outputs_toks, "inputs")

            if dir_norm in ("upstream", "both"):
                # Match seed's INPUTS against candidate OUTPUTS!
                us_hits = self.nmi_store.search_space("mech_outputs", in_vec, limit=limit * 2, oversample=4)
                _score_dir(us_hits, "upstream", seed_inputs_toks, "outputs")

            # Deduplicate by (mechanism_id, direction), sort by composition_score
            candidates.sort(key=lambda x: x["composition_score"], reverse=True)
            seen_pairs: set[tuple[str, str]] = set()
            final: list[dict[str, Any]] = []
            for c in candidates:
                pk = (c["mechanism_id"], c["composition_direction"])
                if pk in seen_pairs:
                    continue
                seen_pairs.add(pk)
                final.append(c)
                if len(final) >= limit:
                    break

            return {
                "available": True,
                "query": mechanism_or_goal,
                "direction": dir_norm,
                "resolved_seed_mechanism": (
                    {
                        "mechanism_id": seed_id,
                        "name": seed.get("name"),
                        "inputs": seed.get("input_types") or [],
                        "outputs": seed.get("output_types") or [],
                        "domains": seed.get("applicable_domains") or [],
                    }
                    if seed
                    else None
                ),
                "coprocessor_embed_ms": round(float(emb_meta.get("wall_ms", 0.0)), 2),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "count": len(final),
                "composition_candidates": final,
            }

        return self._cached(
            "composition_candidates",
            {
                "mechanism_or_goal": mechanism_or_goal.strip().lower(),
                "direction": dir_norm,
                "limit": limit,
                "check_incompatibilities": check_incompatibilities,
            },
            _compute,
        )

    # ── Tool 24: neural_index_status ─────────────────────────────────────────

    def neural_index_status(
        self, *, include_telemetry: bool = True
    ) -> tuple[dict[str, Any], bool]:
        manifest = self.nmi_store.read_manifest()
        job_status = dict(self.nmi_store.read_job_status())
        reindex_active = self.nmi_indexer.is_running()
        if job_status.get("state") == "running" and not reindex_active:
            job_status["state"] = "interrupted"
            job_status["stale_job_recovered"] = True
        spaces_raw = manifest.get("spaces") or {}

        total_vectors = 0
        total_disk_bytes = 0
        spaces_summary: dict[str, Any] = {}
        for sp in ALL_NMI_SPACES:
            si = spaces_raw.get(sp)
            if si:
                cnt = int(si.get("count", 0))
                vb = int(si.get("vector_bytes", 0))
                mb = int(si.get("meta_bytes", 0))
                total_vectors += cnt
                total_disk_bytes += vb + mb
                spaces_summary[sp] = {
                    "indexed": True,
                    "count": cnt,
                    "dim": int(si.get("dim", manifest.get("dim", 384))),
                    "disk_mb": round((vb + mb) / (1024 * 1024), 2),
                    "updated_at": si.get("updated_at"),
                    "perf": si.get("perf"),
                }
            else:
                spaces_summary[sp] = {"indexed": False, "count": 0}

        # Include auxiliary composition slabs in totals
        aux_summary: dict[str, Any] = {}
        for asp in ("mech_inputs", "mech_outputs"):
            si = spaces_raw.get(asp)
            if si:
                cnt = int(si.get("count", 0))
                vb = int(si.get("vector_bytes", 0))
                mb = int(si.get("meta_bytes", 0))
                total_vectors += cnt
                total_disk_bytes += vb + mb
                aux_summary[asp] = {"indexed": True, "count": cnt}

        # Compute corpus coverage % against live DocStore total papers
        corpus_papers = 0
        try:
            dstats = self.docs.get_freshness_stats()
            corpus_papers = int(dstats.get("total_papers") or 0)
        except Exception:
            pass
        abs_count = int((spaces_summary.get("abstracts") or {}).get("count", 0))
        coverage_pct = round(100.0 * abs_count / corpus_papers, 2) if corpus_papers > 0 else 0.0

        out: dict[str, Any] = {
            "available": bool(manifest.get("available")),
            "index_dir": str(self.nmi_store.index_dir),
            "model": manifest.get("model", "bge-small-en-v1.5"),
            "precision_profile": manifest.get("precision_profile", "bfp8_hifi2"),
            "embedding_dim": int(manifest.get("dim", 384)),
            "domain_debiasing_ready": self.nmi_store.load_debias_projection() is not None,
            "total_vectors": total_vectors,
            "total_disk_mb": round(total_disk_bytes / (1024 * 1024), 2),
            "corpus_papers_total": corpus_papers,
            "abstract_coverage_pct": coverage_pct,
            "last_indexed_at": manifest.get("last_indexed_at"),
            "last_run_stats": manifest.get("last_run_stats"),
            "spaces": spaces_summary,
            "auxiliary_slabs": aux_summary,
            "reindex_job": job_status,
            "reindex_active": reindex_active,
        }
        tel: dict[str, Any] | None = None
        if include_telemetry:
            tel = self.nmi_coprocessor.telemetry(timeout=4.0)
            out["coprocessor_telemetry"] = tel
        out["watchdog"] = self._evaluate_nmi_watchdog(
            spaces_summary=spaces_summary,
            corpus_papers=corpus_papers,
            indexed_abstracts=abs_count,
            coverage_pct=coverage_pct,
            job_status=job_status,
            telemetry=tel,
        )
        return out, False

    @staticmethod
    def _evaluate_nmi_watchdog(
        *,
        spaces_summary: dict[str, Any],
        corpus_papers: int,
        indexed_abstracts: int,
        coverage_pct: float,
        job_status: dict[str, Any],
        telemetry: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Compute hardware watchdog & index drift alerts (PCIe AER, thermals, reachability, drift)."""
        alerts: list[dict[str, str]] = []
        missing_spaces = [sp for sp, info in spaces_summary.items() if not info.get("indexed")]
        if missing_spaces:
            alerts.append(
                {
                    "severity": "warning",
                    "code": "SPACES_MISSING",
                    "message": f"Unindexed NMI spaces: {', '.join(missing_spaces)}",
                }
            )
        if job_status.get("stale_job_recovered"):
            alerts.append(
                {
                    "severity": "warning",
                    "code": "REINDEX_STALE_INTERRUPTED",
                    "message": "Previous reindex job was interrupted before completion; run incremental sync.",
                }
            )

        unindexed_papers = max(0, corpus_papers - indexed_abstracts) if corpus_papers > 0 else 0
        # Papers without summaries (~4-5%) are normal, so warn if coverage drops below 90% or unindexed > 3000
        drift_warning = bool(
            corpus_papers > 0 and (coverage_pct < 90.0 or unindexed_papers > 3000)
        )
        if drift_warning:
            alerts.append(
                {
                    "severity": "warning",
                    "code": "INDEX_DRIFT",
                    "message": (
                        f"Corpus drift detected: {unindexed_papers:,} unindexed papers "
                        f"({coverage_pct:.1f}% abstract coverage)."
                    ),
                }
            )

        cards_ok = True
        max_temp_c = 0.0
        total_aer = 0
        combined_w = 0.0
        coproc_reachable = True
        if telemetry is not None:
            coproc_reachable = bool(telemetry.get("reachable"))
            combined_w = float(telemetry.get("combined_card_power_w") or 0.0)
            if not coproc_reachable:
                cards_ok = False
                alerts.append(
                    {
                        "severity": "critical",
                        "code": "COPROCESSOR_UNREACHABLE",
                        "message": f"Grayskull coprocessor unreachable: {telemetry.get('error') or 'timeout'}",
                    }
                )
            else:
                for card in telemetry.get("cards") or []:
                    temp = float(card.get("temp_c") or 0.0)
                    aer = int(card.get("aer_total") or 0)
                    board = str(card.get("board") or f"dev{card.get('device_id', '?')}")
                    max_temp_c = max(max_temp_c, temp)
                    total_aer += aer
                    if aer > 0:
                        cards_ok = False
                        alerts.append(
                            {
                                "severity": "critical",
                                "code": "PCIE_AER_NONZERO",
                                "message": f"{board} reported {aer} PCIe AER error(s).",
                            }
                        )
                    if temp >= 85.0:
                        cards_ok = False
                        alerts.append(
                            {
                                "severity": "critical",
                                "code": "CARD_TEMP_CRITICAL",
                                "message": f"{board} temperature critical: {temp:.1f}C (>= 85C).",
                            }
                        )
                    elif temp >= 75.0:
                        alerts.append(
                            {
                                "severity": "warning",
                                "code": "CARD_TEMP_HIGH",
                                "message": f"{board} temperature elevated: {temp:.1f}C (>= 75C).",
                            }
                        )

        overall = "ok"
        if any(a["severity"] == "critical" for a in alerts):
            overall = "critical"
        elif any(a["severity"] == "warning" for a in alerts):
            overall = "warning"

        return {
            "overall_status": overall,
            "alert_count": len(alerts),
            "alerts": alerts,
            "drift": {
                "corpus_papers_total": corpus_papers,
                "indexed_abstracts": indexed_abstracts,
                "unindexed_papers": unindexed_papers,
                "coverage_pct": coverage_pct,
                "drift_warning": drift_warning,
            },
            "hardware": {
                "coproc_reachable": coproc_reachable,
                "cards_ok": cards_ok,
                "max_temp_c": round(max_temp_c, 1),
                "total_aer_errors": total_aer,
                "combined_power_w": round(combined_w, 1),
            },
        }

    # ── Tool 25: reindex_corpus ──────────────────────────────────────────────

    def reindex_corpus(
        self,
        *,
        spaces: list[str] | None = None,
        max_passages_per_paper: int = 5,
        max_equations: int = 60000,
        incremental: bool = False,
        cancel_running: bool = False,
    ) -> dict[str, Any]:
        if cancel_running:
            cancelled = self.nmi_indexer.cancel()
            return {
                "action": "cancel",
                "cancelled": cancelled,
                "reindex_job": self.nmi_store.read_job_status(),
            }
        health = self.nmi_coprocessor.health(timeout=4.0)
        if not health.get("reachable"):
            return {
                "accepted": False,
                "reason": "coprocessor_unreachable",
                "coprocessor_health": health,
            }
        res = self.nmi_indexer.start_async_reindex(
            spaces=spaces,
            max_passages_per_paper=max(1, min(12, int(max_passages_per_paper))),
            max_equations=max(1000, min(150000, int(max_equations))),
            incremental=bool(incremental),
        )
        res["coprocessor_health"] = health
        return res

    # ── Tool 26: mine_novel_analogies ────────────────────────────────────────

    def mine_novel_analogies(
        self,
        *,
        limit: int = 20,
        min_score: float = 0.50,
        domain_filter: str = "",
        refresh: bool = False,
        max_per_domain_pair: int = 3,
    ) -> tuple[dict[str, Any], bool]:
        """All-pairs Grayskull similarity sweep over domain-debiased NMI FormalMechanisms.

        Discovers highest-scoring cross-discipline mechanism pairs that share strictly
        disjoint disciplines AND zero existing symbolic relationships in PGIS/Neo4j.
        """
        limit = max(1, min(self.config.max_results, int(limit)))
        if not math.isfinite(min_score):
            min_score = 0.50
        min_score = max(-1.0, min(1.0, float(min_score)))
        dom_f = (domain_filter or "").strip().lower()
        max_per_pair = max(1, min(10, int(max_per_domain_pair)))

        manifest = self.nmi_store.read_manifest()
        nmi_updated_at = ((manifest.get("spaces") or {}).get("nmi_analogies") or {}).get("updated_at") or ""

        mine_lock = getattr(self, "_nmi_mine_lock", None)
        if mine_lock is None:
            mine_lock = threading.Lock()
            self._nmi_mine_lock = mine_lock

        with mine_lock:
            now_mono = time.monotonic()
            last_refresh = float(getattr(self, "_nmi_last_mine_mono", 0.0))
            cached_report = self.nmi_store.read_novel_analogies()
            # Prevent LAN/client refresh storms (10s minimum refresh cooldown when a fresh cache exists)
            effective_refresh = bool(refresh and (cached_report is None or (now_mono - last_refresh) >= 10.0))
            if (
                not effective_refresh
                and cached_report is not None
                and cached_report.get("nmi_space_updated_at") == nmi_updated_at
                and isinstance(cached_report.get("all_bridges"), list)
            ):
                bridges = self._filter_mined_bridges(
                    cached_report["all_bridges"],
                    min_score=min_score,
                    domain_filter=dom_f,
                    max_per_domain_pair=max_per_pair,
                    limit=limit,
                )
                return {
                    "available": True,
                    "cached_mining_queue": True,
                    "refresh_throttled": bool(refresh and not effective_refresh),
                    "mined_at": cached_report.get("mined_at"),
                    "computed_on": cached_report.get("computed_on"),
                    "mechanisms_swept": cached_report.get("mechanisms_swept", 0),
                    "candidate_pairs_evaluated": cached_report.get("candidate_pairs_evaluated", 0),
                    "grayskull_device_ms": cached_report.get("grayskull_device_ms", 0.0),
                    "total_ms": 0.5,
                    "domain_filter": dom_f or "all",
                    "count": len(bridges),
                    "novel_bridges": bridges,
                }, True

            self._nmi_last_mine_mono = now_mono
            return self._compute_novel_analogies_unlocked(
                nmi_updated_at=nmi_updated_at,
                min_score=min_score,
                dom_f=dom_f,
                max_per_pair=max_per_pair,
                limit=limit,
            )

    def _compute_novel_analogies_unlocked(
        self,
        *,
        nmi_updated_at: str,
        min_score: float,
        dom_f: str,
        max_per_pair: int,
        limit: int,
    ) -> tuple[dict[str, Any], bool]:
        t0 = time.perf_counter()
        vecs, meta_rows = self.nmi_store.load_all_vectors_and_rows(
            "nmi_analogies", only_formal_mechanisms=True
        )
        n = int(vecs.shape[0])
        if n < 2:
            return {
                "available": False,
                "error": "Not enough indexed FormalMechanisms in nmi_analogies space (need >= 2).",
                "count": 0,
                "novel_bridges": [],
            }, False

        # Normalize rows defensively
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        vecs_u = np.ascontiguousarray(vecs / norms, dtype=np.float32)

        adj, mech_papers = self._load_mech_graph_context()
        k_neighbors = min(24, n)
        computed_on = "grayskull_silicon"
        dev_ms_total = 0.0
        top_indices_all: list[list[int]] = []
        top_scores_all: list[list[float]] = []

        # Block size 512 keeps Grayskull /similarity payload small and latency sub-second
        block_size = 512
        try:
            for start in range(0, n, block_size):
                end = min(n, start + block_size)
                resp = self.nmi_coprocessor.similarity(
                    vecs_u[start:end], vecs_u, top_k=k_neighbors, timeout=30.0
                )
                dev_ms_total += float(resp.get("device_ms") or resp.get("wall_ms") or 0.0)
                if isinstance(resp.get("results"), list) and len(resp["results"]) == (end - start):
                    for row_hits in resp["results"]:
                        top_indices_all.append([int(item["index"]) for item in row_hits])
                        top_scores_all.append([float(item["score"]) for item in row_hits])
                else:
                    idx_blk = resp.get("indices") or []
                    scr_blk = resp.get("scores") or []
                    if len(idx_blk) != (end - start) or len(scr_blk) != (end - start):
                        raise RuntimeError("Unexpected /similarity response shape")
                    top_indices_all.extend(idx_blk)
                    top_scores_all.extend(scr_blk)
        except Exception as exc:
            logger.warning("Grayskull /similarity unavailable during mining (%s); using NumPy fallback", exc)
            computed_on = "cpu_fallback"
            dev_ms_total = 0.0
            top_indices_all.clear()
            top_scores_all.clear()
            for start in range(0, n, block_size):
                end = min(n, start + block_size)
                sim = vecs_u[start:end] @ vecs_u.T
                for r in range(sim.shape[0]):
                    row_s = sim[r]
                    if k_neighbors < n:
                        part = np.argpartition(row_s, -k_neighbors)[-k_neighbors:]
                        order = part[np.argsort(row_s[part])[::-1]]
                    else:
                        order = np.argsort(row_s)[::-1]
                    top_indices_all.append([int(j) for j in order])
                    top_scores_all.append([float(row_s[j]) for j in order])

        # Pre-extract mechanism attributes
        mids = [r["mechanism_id"] for r in meta_rows]
        titles_norm = [
            " ".join(sorted(_token_set(r.get("title") or "")))
            for r in meta_rows
        ]
        title_toks = [_token_set(r.get("title") or "") for r in meta_rows]
        dom_sets = [
            _norm_domains((r.get("extra") or {}).get("domains") or r.get("discipline"))
            for r in meta_rows
        ]
        inv_toks = [
            _token_set(" ".join((r.get("extra") or {}).get("invariants") or []))
            for r in meta_rows
        ]

        seen_pairs: set[tuple[str, str]] = set()
        raw_bridges: list[dict[str, Any]] = []
        floor_store = 0.35

        for i in range(n):
            mid_a = mids[i]
            da = dom_sets[i]
            if not mid_a or not da:
                continue
            nbrs_a = adj.get(mid_a) or set()
            for j_raw, sc_raw in zip(top_indices_all[i], top_scores_all[i]):
                j = int(j_raw)
                sc = float(sc_raw)
                if j == i or j < 0 or j >= n or sc < floor_store:
                    continue
                mid_b = mids[j]
                db = dom_sets[j]
                if not mid_b or not db:
                    continue
                # Strictly disjoint disciplines!
                if da & db:
                    continue
                # Zero existing symbolic edges!
                if mid_b in nbrs_a:
                    continue
                # Exclude trivial duplicate/acronym-alias entries of the exact same concept
                ta, tb = title_toks[i], title_toks[j]
                if titles_norm[i] and titles_norm[i] == titles_norm[j]:
                    continue
                if ta and tb:
                    name_jacc = len(ta & tb) / max(1, len(ta | tb))
                    if name_jacc >= 0.65:
                        continue
                pk = (mid_a, mid_b) if mid_a < mid_b else (mid_b, mid_a)
                if pk in seen_pairs:
                    continue
                seen_pairs.add(pk)

                # Invariant overlap & citation distance novelty bonus
                ia, ib = inv_toks[i], inv_toks[j]
                inv_jacc = (len(ia & ib) / max(1, len(ia | ib))) if (ia and ib) else 0.0
                cit_hops, cit_bonus = self._citation_hop_distance(mid_a, mid_b, adj, mech_papers)
                if cit_hops == "0":
                    continue  # skip mechanisms from the same paper

                bridge_score = round(sc + 0.08 * inv_jacc + cit_bonus, 5)
                ra, rb = meta_rows[i], meta_rows[j]
                ea, eb = ra.get("extra") or {}, rb.get("extra") or {}
                pa = (ra.get("discipline") or min(da)).strip().lower()
                pb = (rb.get("discipline") or min(db)).strip().lower()
                dom_pair = " <-> ".join(sorted([pa, pb]))

                raw_bridges.append(
                    {
                        "bridge_id": f"{pk[0]}::{pk[1]}",
                        "bridge_score": bridge_score,
                        "nmi_cosine": round(sc, 5),
                        "invariant_jaccard": round(inv_jacc, 4),
                        "citation_hops": cit_hops,
                        "citation_distance_bonus": round(cit_bonus, 4),
                        "domain_pair": dom_pair,
                        "mechanism_a": {
                            "mechanism_id": mid_a,
                            "name": ra.get("title") or mid_a,
                            "discipline": pa,
                            "domains": sorted(da),
                            "equations": (ea.get("equations") or [])[:3],
                            "invariants": (ea.get("invariants") or [])[:4],
                            "structural_card": ra.get("snippet") or "",
                        },
                        "mechanism_b": {
                            "mechanism_id": mid_b,
                            "name": rb.get("title") or mid_b,
                            "discipline": pb,
                            "domains": sorted(db),
                            "equations": (eb.get("equations") or [])[:3],
                            "invariants": (eb.get("invariants") or [])[:4],
                            "structural_card": rb.get("snippet") or "",
                        },
                    }
                )

        raw_bridges.sort(key=lambda x: x["bridge_score"], reverse=True)
        persisted_top = raw_bridges[:200]
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        report_blob = {
            "mined_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "nmi_space_updated_at": nmi_updated_at,
            "computed_on": computed_on,
            "mechanisms_swept": n,
            "candidate_pairs_evaluated": n * (n - 1) // 2,
            "grayskull_device_ms": round(dev_ms_total, 2),
            "mining_wall_ms": total_ms,
            "total_novel_bridges_found": len(raw_bridges),
            "all_bridges": persisted_top,
        }
        try:
            self.nmi_store.write_novel_analogies_atomic(report_blob)
        except Exception as exc:
            logger.warning("Could not persist novel_analogies.json: %s", exc)

        filtered = self._filter_mined_bridges(
            persisted_top,
            min_score=min_score,
            domain_filter=dom_f,
            max_per_domain_pair=max_per_pair,
            limit=limit,
        )
        return {
            "available": True,
            "cached_mining_queue": False,
            "mined_at": report_blob["mined_at"],
            "computed_on": computed_on,
            "mechanisms_swept": n,
            "candidate_pairs_evaluated": report_blob["candidate_pairs_evaluated"],
            "grayskull_device_ms": report_blob["grayskull_device_ms"],
            "total_ms": total_ms,
            "domain_filter": dom_f or "all",
            "count": len(filtered),
            "novel_bridges": filtered,
        }, False

    @staticmethod
    def _filter_mined_bridges(
        bridges: list[dict[str, Any]],
        *,
        min_score: float,
        domain_filter: str,
        max_per_domain_pair: int,
        limit: int,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        pair_counts: dict[str, int] = {}
        for b in bridges:
            if float(b.get("nmi_cosine", 0.0)) < min_score:
                continue
            if domain_filter:
                doms_a = {d.lower() for d in (b.get("mechanism_a") or {}).get("domains") or []}
                doms_b = {d.lower() for d in (b.get("mechanism_b") or {}).get("domains") or []}
                dp = str(b.get("domain_pair") or "").lower()
                if domain_filter not in dp and not any(domain_filter in d for d in (doms_a | doms_b)):
                    continue
            dp_key = str(b.get("domain_pair") or "unknown")
            if pair_counts.get(dp_key, 0) >= max_per_domain_pair:
                continue
            pair_counts[dp_key] = pair_counts.get(dp_key, 0) + 1
            out.append(b)
            if len(out) >= limit:
                break
        return out

    # ── Tool 27: verify_novel_bridges (Autonomous Discovery Dossier) ─────────

    def verify_novel_bridges(
        self,
        *,
        limit: int = 6,
        min_score: float = 0.45,
        domain_filter: str = "",
        refresh: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """Autonomous symbolic + counterevidence triage of top Grayskull-mined novel bridges.

        Runs each candidate pair through PGIS's symbolic `evaluate_mechanism_pair`,
        `counterevidence_search`, and `composition_candidates` to produce a ranked,
        falsifiable Discovery Dossier persisted atomically in `discovery_dossier.json`.
        """
        limit = max(1, min(15, int(limit)))
        if not math.isfinite(min_score):
            min_score = 0.45
        min_score = max(-1.0, min(1.0, float(min_score)))
        dom_f = (domain_filter or "").strip().lower()

        manifest = self.nmi_store.read_manifest()
        nmi_updated_at = ((manifest.get("spaces") or {}).get("nmi_analogies") or {}).get("updated_at") or ""

        dossier_lock = getattr(self, "_nmi_dossier_lock", None)
        if dossier_lock is None:
            dossier_lock = threading.Lock()
            self._nmi_dossier_lock = dossier_lock

        with dossier_lock:
            now_mono = time.monotonic()
            last_run = float(getattr(self, "_nmi_last_dossier_mono", 0.0))
            cached = self.nmi_store.read_discovery_dossier()
            effective_refresh = bool(refresh and (cached is None or (now_mono - last_run) >= 15.0))
            if (
                not effective_refresh
                and cached is not None
                and cached.get("nmi_space_updated_at") == nmi_updated_at
                and isinstance(cached.get("dossier_entries"), list)
            ):
                entries = [
                    e for e in cached["dossier_entries"]
                    if float(e.get("nmi_cosine", 0.0)) >= min_score
                    and (
                        not dom_f
                        or dom_f in str(e.get("domain_pair") or "").lower()
                    )
                ][:limit]
                if len(entries) >= limit or not dom_f:
                    return {
                        "available": True,
                        "cached_dossier": True,
                        "refresh_throttled": bool(refresh and not effective_refresh),
                        "generated_at": cached.get("generated_at"),
                        "domain_filter": dom_f or "all",
                        "total_ms": 0.5,
                        "count": len(entries),
                        "dossier_entries": entries,
                    }, True

            self._nmi_last_dossier_mono = now_mono
            t0 = time.perf_counter()

            mined, _ = self.mine_novel_analogies(
                limit=min(20, max(limit * 2, 10)),
                min_score=min_score,
                domain_filter=dom_f,
                refresh=False,
                max_per_domain_pair=2,
            )
            if not mined.get("available"):
                return {
                    "available": False,
                    "error": mined.get("error") or "Novel analogy queue unavailable.",
                    "count": 0,
                    "dossier_entries": [],
                }, False

            candidates = (mined.get("novel_bridges") or [])[:limit]
            disp_bonus = {
                "symbolically_equivalent": 0.20,
                "conditionally_equivalent": 0.15,
                "structurally_analogous": 0.10,
                "insufficient_evidence": 0.0,
                "demonstrably_incompatible": -0.30,
            }

            entries: list[dict[str, Any]] = []
            for b in candidates:
                ma = b.get("mechanism_a") or {}
                mb = b.get("mechanism_b") or {}
                mid_a = str(ma.get("mechanism_id") or "")
                mid_b = str(mb.get("mechanism_id") or "")
                name_a = str(ma.get("name") or mid_a)
                name_b = str(mb.get("name") or mid_b)
                disc_a = str(ma.get("discipline") or "unknown")
                disc_b = str(mb.get("discipline") or "unknown")

                # 1. Symbolic pair evaluation (G1..G4 + SymPy)
                sym_disp = "insufficient_evidence"
                assumptions: list[str] = []
                failure_conds: list[str] = []
                verif_cov = ""
                try:
                    ev_res, _ = self.evaluate_mechanism_pair(
                        mid_a or name_a,
                        mid_b or name_b,
                        research_question=f"Are {name_a} ({disc_a}) and {name_b} ({disc_b}) mathematically analogous or composable?",
                    )
                    sym_disp = str(ev_res.get("disposition") or "insufficient_evidence")
                    assumptions = [str(x)[:160] for x in (ev_res.get("assumptions") or [])[:4]]
                    failure_conds = [str(x)[:160] for x in (ev_res.get("failure_conditions") or [])[:4]]
                    verif_cov = str(ev_res.get("verification_coverage") or "")
                except Exception as exc:
                    logger.debug("evaluate_mechanism_pair skipped for %s<->%s: %s", mid_a, mid_b, exc)

                # 2. Neural counterevidence caveats (gracefully degrades if coprocessor offline)
                caveats: list[dict[str, str]] = []
                try:
                    ce_res, _ = self.counterevidence_search(
                        f"{name_a} {name_b} failure limitation breakdown",
                        limit=3,
                        hybrid=False,
                    )
                    if ce_res.get("available"):
                        for c_item in (ce_res.get("counterevidence") or [])[:2]:
                            caveats.append(
                                {
                                    "predicate": str(c_item.get("predicate") or ""),
                                    "subject": str(c_item.get("subject") or "")[:100],
                                    "outcome": str(c_item.get("failure_or_negative_outcome") or "")[:180],
                                }
                            )
                except Exception as exc:
                    logger.debug("counterevidence_search skipped for dossier: %s", exc)

                # 3. Composition compatibility check
                comp_sketch = ""
                try:
                    cc_res, _ = self.composition_candidates(
                        mid_a or name_a, direction="both", limit=3, check_incompatibilities=True
                    )
                    if cc_res.get("available"):
                        cands_cc = cc_res.get("composition_candidates") or []
                        direct = [x for x in cands_cc if x.get("mechanism_id") == mid_b]
                        pick = direct[0] if direct else (cands_cc[0] if cands_cc else None)
                        if pick:
                            comp_sketch = str(pick.get("pipeline_sketch") or "")[:140]
                except Exception as exc:
                    logger.debug("composition_candidates skipped for dossier: %s", exc)

                base_bridge = float(b.get("bridge_score") or 0.0)
                hop_bonus = 0.05 if b.get("citation_hops") == "3+" else 0.0
                falsif_bonus = 0.03 if caveats else 0.0
                priority = round(
                    base_bridge + disp_bonus.get(sym_disp, 0.0) + hop_bonus + falsif_bonus, 5
                )

                eq_a = (ma.get("equations") or [""])[0]
                eq_b = (mb.get("equations") or [""])[0]
                hyp = (
                    f"Test whether {name_a} [{disc_a}] and {name_b} [{disc_b}] admit a structure-preserving "
                    f"mapping across their governing invariants"
                    + (f" ({eq_a[:55]} vs {eq_b[:55]})" if (eq_a and eq_b) else "")
                    + (f", subject to caveat: {caveats[0]['outcome'][:90]}." if caveats else ".")
                )

                entries.append(
                    {
                        "bridge_id": b.get("bridge_id"),
                        "dossier_priority_score": priority,
                        "symbolic_disposition": sym_disp,
                        "verification_coverage": verif_cov,
                        "nmi_cosine": b.get("nmi_cosine"),
                        "bridge_score": base_bridge,
                        "citation_hops": b.get("citation_hops"),
                        "domain_pair": b.get("domain_pair"),
                        "mechanism_a": ma,
                        "mechanism_b": mb,
                        "assumptions": assumptions,
                        "failure_conditions": failure_conds,
                        "counterevidence_caveats": caveats,
                        "composition_sketch": comp_sketch,
                        "falsifiable_hypothesis": hyp,
                    }
                )

            entries.sort(key=lambda x: x["dossier_priority_score"], reverse=True)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            dossier_blob = {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "nmi_space_updated_at": nmi_updated_at,
                "domain_filter": dom_f or "all",
                "triage_wall_ms": total_ms,
                "dossier_entries": entries,
            }
            # Only overwrite the persistent global cache for unfiltered runs (prevents filtered-query thrashing)
            if not dom_f and not getattr(self.config, "readonly", False):
                try:
                    self.nmi_store.write_discovery_dossier_atomic(dossier_blob)
                except Exception as exc:
                    logger.warning("Could not persist discovery_dossier.json: %s", exc)

            return {
                "available": True,
                "cached_dossier": False,
                "generated_at": dossier_blob["generated_at"],
                "domain_filter": dom_f or "all",
                "total_ms": total_ms,
                "count": len(entries),
                "dossier_entries": entries,
            }, False

    # ── Tool 28: mathematical_atlas (Isomorphism Families & 2D NMI Atlas) ────

    def mathematical_atlas(
        self,
        *,
        num_clusters: int = 14,
        min_disciplines: int = 2,
        domain_filter: str = "",
        refresh: bool = False,
        export_html: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """Cluster all domain-debiased FormalMechanisms into cross-discipline isomorphism families
        and compute a 2D NMI Mathematical Atlas projection (accelerated via Grayskull /project).
        """
        k_req = max(4, min(40, int(num_clusters)))
        min_disc = max(1, min(8, int(min_disciplines)))
        dom_f = (domain_filter or "").strip().lower()

        manifest = self.nmi_store.read_manifest()
        nmi_updated_at = ((manifest.get("spaces") or {}).get("nmi_analogies") or {}).get("updated_at") or ""

        atlas_lock = getattr(self, "_nmi_atlas_lock", None)
        if atlas_lock is None:
            atlas_lock = threading.Lock()
            self._nmi_atlas_lock = atlas_lock

        with atlas_lock:
            now_mono = time.monotonic()
            last_run = float(getattr(self, "_nmi_last_atlas_mono", 0.0))
            cached = self.nmi_store.read_mathematical_atlas()
            effective_refresh = bool(refresh and (cached is None or (now_mono - last_run) >= 15.0))
            if (
                not effective_refresh
                and not export_html
                and cached is not None
                and cached.get("nmi_space_updated_at") == nmi_updated_at
                and int(cached.get("num_clusters", 0)) == k_req
                and isinstance(cached.get("families"), list)
            ):
                fams = self._filter_atlas_families(
                    cached["families"], min_disciplines=min_disc, domain_filter=dom_f
                )
                return {
                    "available": True,
                    "cached_atlas": True,
                    "refresh_throttled": bool(refresh and not effective_refresh),
                    "generated_at": cached.get("generated_at"),
                    "computed_on": cached.get("computed_on"),
                    "mechanisms_mapped": cached.get("mechanisms_mapped", 0),
                    "num_clusters": k_req,
                    "explained_variance_2d": cached.get("explained_variance_2d", []),
                    "html_exported": bool(cached.get("html_exported", False)),
                    "html_filename": cached.get("html_filename"),
                    "total_ms": 0.5,
                    "count": len(fams),
                    "families": fams,
                }, True

            self._nmi_last_atlas_mono = now_mono
            t0 = time.perf_counter()

            vecs, meta_rows = self.nmi_store.load_all_vectors_and_rows(
                "nmi_analogies", only_formal_mechanisms=True
            )
            n = int(vecs.shape[0])
            if n < 4:
                return {
                    "available": False,
                    "error": "Not enough indexed FormalMechanisms for Mathematical Atlas (need >= 4).",
                    "count": 0,
                    "families": [],
                }, False

            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            X = np.ascontiguousarray(vecs / norms, dtype=np.float32)

            # 1. 2D SVD/PCA projection (executed on Grayskull /project when reachable)
            mu = X.mean(axis=0, dtype=np.float64)
            Xc = (X - mu).astype(np.float32)
            _, sv, vt = np.linalg.svd(Xc, full_matrices=False)
            total_var = float(np.sum(sv ** 2)) or 1.0
            ev_ratio = [round(float((sv[0] ** 2) / total_var), 4), round(float((sv[1] ** 2) / total_var), 4)]
            proj_2d = np.ascontiguousarray(vt[:2].T, dtype=np.float32)  # [D, 2]

            computed_on = "grayskull_silicon"
            proj_dev_ms = 0.0
            try:
                coords_2d, proj_dev_ms = self.nmi_coprocessor.project(
                    Xc, proj_2d, l2_normalize=False, timeout=20.0
                )
                if coords_2d.shape != (n, 2) or not bool(np.all(np.isfinite(coords_2d))):
                    raise RuntimeError("Invalid Grayskull 2D projection shape")
            except Exception as exc:
                logger.debug("Atlas 2D /project fallback to NumPy: %s", exc)
                computed_on = "cpu_fallback"
                coords_2d = (Xc @ proj_2d).astype(np.float32)

            # 2. Deterministic Spherical K-Means++ clustering (cosine geometry, fixed seed=42)
            k = min(k_req, n)
            rng = np.random.default_rng(42)
            centroids = np.empty((k, X.shape[1]), dtype=np.float32)
            centroids[0] = X[int(rng.integers(0, n))]
            min_dist_sq = np.maximum(0.0, 2.0 - 2.0 * (X @ centroids[0]))
            for ci in range(1, k):
                tot = float(min_dist_sq.sum())
                if tot <= 1e-12 or not math.isfinite(tot):
                    idx_next = ci % n
                else:
                    probs = min_dist_sq / tot
                    idx_next = int(rng.choice(n, p=probs))
                centroids[ci] = X[idx_next]
                d_new = np.maximum(0.0, 2.0 - 2.0 * (X @ centroids[ci]))
                min_dist_sq = np.minimum(min_dist_sq, d_new)

            labels = np.zeros(n, dtype=np.int32)
            for _ in range(20):
                sims = X @ centroids.T
                new_labels = np.argmax(sims, axis=1).astype(np.int32)
                if np.array_equal(new_labels, labels):
                    break
                labels = new_labels
                for ci in range(k):
                    mask = labels == ci
                    if np.any(mask):
                        c_vec = X[mask].mean(axis=0)
                        cn = float(np.linalg.norm(c_vec))
                        if cn > 1e-12:
                            centroids[ci] = c_vec / cn

            # 3. Build Cross-Discipline Isomorphism Families
            families: list[dict[str, Any]] = []
            points_summary: list[dict[str, Any]] = []
            for ci in range(k):
                idxs = np.where(labels == ci)[0]
                if idxs.size == 0:
                    continue
                c_sims = X[idxs] @ centroids[ci]
                order = np.argsort(c_sims)[::-1]
                mean_cos = float(np.mean(c_sims))

                disc_counts: dict[str, int] = {}
                eq_pool: list[str] = []
                inv_pool: dict[str, int] = {}
                for pos in order:
                    row = meta_rows[int(idxs[pos])]
                    ex = row.get("extra") or {}
                    d_name = (row.get("discipline") or "general").strip().lower()
                    disc_counts[d_name] = disc_counts.get(d_name, 0) + 1
                    for eq in (ex.get("equations") or [])[:1]:
                        if eq and eq not in eq_pool and len(eq_pool) < 4:
                            eq_pool.append(str(eq)[:120])
                    for iv in (ex.get("invariants") or [])[:3]:
                        if iv:
                            inv_pool[str(iv)[:60]] = inv_pool.get(str(iv)[:60], 0) + 1

                # Shannon entropy over discipline distribution
                total_c = float(idxs.size)
                entropy = -sum((cnt / total_c) * math.log2(cnt / total_c) for cnt in disc_counts.values() if cnt > 0)
                top_invs = [kv[0] for kv in sorted(inv_pool.items(), key=lambda x: x[1], reverse=True)[:5]]

                top_mechs: list[dict[str, Any]] = []
                for pos in order[:6]:
                    gi = int(idxs[pos])
                    row = meta_rows[gi]
                    top_mechs.append(
                        {
                            "mechanism_id": row["mechanism_id"],
                            "name": row["title"] or row["mechanism_id"],
                            "discipline": (row.get("discipline") or "general").strip().lower(),
                            "centroid_cosine": round(float(c_sims[pos]), 4),
                            "x": round(float(coords_2d[gi, 0]), 4),
                            "y": round(float(coords_2d[gi, 1]), 4),
                        }
                    )

                lead_names = [m["name"][:32] for m in top_mechs[:2]]
                family_label = " / ".join(lead_names) if lead_names else f"Family {ci}"
                cross_score = round(entropy * max(0.0, mean_cos), 4)

                families.append(
                    {
                        "family_id": f"atlas_fam_{ci:02d}",
                        "cluster_idx": ci,
                        "label": family_label,
                        "size": int(idxs.size),
                        "distinct_disciplines": len(disc_counts),
                        "discipline_entropy": round(entropy, 4),
                        "mean_intra_cosine": round(mean_cos, 4),
                        "cross_domain_family_score": cross_score,
                        "discipline_counts": dict(sorted(disc_counts.items(), key=lambda x: x[1], reverse=True)[:8]),
                        "representative_equations": eq_pool,
                        "representative_invariants": top_invs,
                        "top_mechanisms": top_mechs,
                    }
                )

                for gi in idxs:
                    row = meta_rows[int(gi)]
                    points_summary.append(
                        {
                            "id": row["mechanism_id"],
                            "name": (row["title"] or row["mechanism_id"])[:70],
                            "disc": (row.get("discipline") or "general").strip().lower(),
                            "fam": ci,
                            "x": round(float(coords_2d[int(gi), 0]), 4),
                            "y": round(float(coords_2d[int(gi), 1]), 4),
                        }
                    )

            families.sort(key=lambda f: f["cross_domain_family_score"], reverse=True)
            is_readonly = bool(getattr(self.config, "readonly", False))
            html_exported = False
            html_filename: str | None = None
            if export_html and not is_readonly:
                html_str = self._render_atlas_html(families, points_summary, ev_ratio)
                try:
                    written_p = self.nmi_store.write_atlas_html_atomic(html_str)
                    html_exported = True
                    html_filename = written_p.name
                except Exception as exc:
                    logger.warning("Could not write mathematical_atlas.html: %s", exc)

            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            atlas_blob = {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "nmi_space_updated_at": nmi_updated_at,
                "computed_on": computed_on,
                "grayskull_device_ms": round(proj_dev_ms, 2),
                "mechanisms_mapped": n,
                "num_clusters": k,
                "explained_variance_2d": ev_ratio,
                "html_exported": html_exported,
                "html_filename": html_filename,
                "families": families,
            }
            if not is_readonly:
                try:
                    self.nmi_store.write_mathematical_atlas_atomic(atlas_blob)
                except Exception as exc:
                    logger.warning("Could not persist mathematical_atlas.json: %s", exc)

            filtered = self._filter_atlas_families(
                families, min_disciplines=min_disc, domain_filter=dom_f
            )
            return {
                "available": True,
                "cached_atlas": False,
                "generated_at": atlas_blob["generated_at"],
                "computed_on": computed_on,
                "grayskull_device_ms": atlas_blob["grayskull_device_ms"],
                "mechanisms_mapped": n,
                "num_clusters": k,
                "explained_variance_2d": ev_ratio,
                "html_exported": html_exported,
                "html_filename": html_filename,
                "html_export_skipped_readonly": bool(export_html and is_readonly),
                "total_ms": total_ms,
                "count": len(filtered),
                "families": filtered,
            }, False

    @staticmethod
    def _filter_atlas_families(
        families: list[dict[str, Any]], *, min_disciplines: int, domain_filter: str
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for f in families:
            if int(f.get("distinct_disciplines", 0)) < min_disciplines:
                continue
            if domain_filter:
                discs = [d.lower() for d in (f.get("discipline_counts") or {})]
                if not any(domain_filter in d for d in discs):
                    continue
            out.append(f)
        return out

    @staticmethod
    def _render_atlas_html(
        families: list[dict[str, Any]],
        points: list[dict[str, Any]],
        ev_ratio: list[float],
    ) -> str:
        """Render a self-contained, zero-CDN, XSS-safe interactive SVG/Canvas Mathematical Atlas."""
        # Safely escape JSON for inline <script> (prevent </script> breakout)
        safe_pts = json.dumps(points, ensure_ascii=True).replace("</", "<\\/")
        rows_html = []
        for f in families[:20]:
            lbl = html.escape(str(f.get("label") or ""))
            discs = html.escape(", ".join(f"{k}({v})" for k, v in list((f.get("discipline_counts") or {}).items())[:4]))
            eqs = html.escape(" ; ".join((f.get("representative_equations") or [])[:2]))
            rows_html.append(
                f"<tr><td>{html.escape(str(f.get('family_id')))}</td>"
                f"<td><b>{lbl}</b></td>"
                f"<td>{int(f.get('size', 0))}</td>"
                f"<td>{int(f.get('distinct_disciplines', 0))} ({float(f.get('discipline_entropy', 0.0)):.2f} bits)</td>"
                f"<td>{float(f.get('mean_intra_cosine', 0.0)):.3f}</td>"
                f"<td>{discs}</td><td><code>{eqs}</code></td></tr>"
            )
        ev0 = float(ev_ratio[0]) * 100.0 if len(ev_ratio) > 0 else 0.0
        ev1 = float(ev_ratio[1]) * 100.0 if len(ev_ratio) > 1 else 0.0
        return (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline';\">"
            "<title>PaperGraph NMI Mathematical Atlas</title>"
            "<style>body{background:#0b1020;color:#e6edf3;font-family:system-ui,sans-serif;margin:20px}"
            "canvas{background:#11182b;border:1px solid #2b3b5c;border-radius:8px;display:block;margin:12px 0}"
            "table{border-collapse:collapse;width:100%;font-size:13px}th,td{border:1px solid #253350;padding:6px 8px;text-align:left}"
            "th{background:#152038;color:#7ee787}code{color:#a5d6ff}#tip{color:#79c0ff;min-height:20px;font-size:13px}</style></head>"
            f"<body><h1>PaperGraph Neural Mechanism Index — Mathematical Atlas ({len(points)} Mechanisms)</h1>"
            f"<p>2D ABTT-Debiased NMI Projection (PC1={ev0:.1f}%, PC2={ev1:.1f}%) — colored by scientific discipline.</p>"
            "<div id='tip'>Hover a point to inspect mechanism &amp; discipline.</div>"
            "<canvas id='c' width='1100' height='560'></canvas>"
            "<table><thead><tr><th>Family</th><th>Label</th><th>Size</th><th>Disciplines (Entropy)</th>"
            "<th>Cohesion</th><th>Top Disciplines</th><th>Equations</th></tr></thead><tbody>"
            + "".join(rows_html)
            + "</tbody></table>"
            f"<script>const PTS={safe_pts};"
            "const cv=document.getElementById('c'),ctx=cv.getContext('2d'),tip=document.getElementById('tip');"
            "if(PTS.length>0){"
            "const pal=['#58a6ff','#7ee787','#f78166','#d2a8ff','#ffa657','#ff7b72','#79c0ff','#56d364','#e3b341','#a5d6ff'];"
            "const dmap={};let di=0;for(const p of PTS){if(!(p.disc in dmap))dmap[p.disc]=pal[(di++)%pal.length];}"
            "let xs=PTS.map(p=>p.x),ys=PTS.map(p=>p.y);const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);"
            "const sx=x=>30+(x-minX)/(maxX-minX||1)*(cv.width-60),sy=y=>cv.height-30-(y-minY)/(maxY-minY||1)*(cv.height-60);"
            "for(const p of PTS){p.px=sx(p.x);p.py=sy(p.y);ctx.fillStyle=dmap[p.disc];ctx.globalAlpha=0.78;ctx.beginPath();ctx.arc(p.px,p.py,3.2,0,6.283);ctx.fill();}"
            "cv.addEventListener('mousemove',e=>{const r=cv.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top;"
            "let best=null,bd=100;for(const p of PTS){const d=(p.px-mx)**2+(p.py-my)**2;if(d<bd){bd=d;best=p;}}"
            "tip.textContent=best?`${best.name} [${best.disc}] (family #${best.fam}, x=${best.x}, y=${best.y})`:'Hover a point to inspect mechanism & discipline.';});"
            "}</script></body></html>"
        )
