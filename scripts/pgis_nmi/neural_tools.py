"""Hybrid Neural-Symbolic Retrieval & Neural Mechanism Index (NMI) tools for PGIS.

Implements the 7 Tenstorrent Grayskull-backed MCP tools complementing the existing 18 PGIS tools:
  19. neural_search
  20. mechanism_similarity
  21. cross_domain_search
  22. counterevidence_search
  23. composition_candidates
  24. neural_index_status
  25. reindex_corpus
"""

from __future__ import annotations

import logging
import math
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
                entry = {
                    "item_id": h["item_id"],
                    "node_kind": node_kind,
                    "mechanism_id": mid,
                    "name": h.get("title") or h["item_id"],
                    "primary_discipline": primary_d,
                    "domains": sorted(cand_domains),
                    "novel_target_domains": novel_domains,
                    "strictly_disjoint_domain": is_strictly_cross,
                    "nmi_analogy_score": float(h["neural_score"]),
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

            # Sort strictly disjoint cross-domain analogies first, then by NMI score
            cross_hits.sort(
                key=lambda x: (1 if x["strictly_disjoint_domain"] else 0, x["nmi_analogy_score"]),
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
        if include_telemetry:
            out["coprocessor_telemetry"] = self.nmi_coprocessor.telemetry(timeout=4.0)
        return out, False

    # ── Tool 25: reindex_corpus ──────────────────────────────────────────────

    def reindex_corpus(
        self,
        *,
        spaces: list[str] | None = None,
        max_passages_per_paper: int = 5,
        max_equations: int = 60000,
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
        )
        res["coprocessor_health"] = health
        return res
