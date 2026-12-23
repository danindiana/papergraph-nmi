#!/usr/bin/env python3
"""Idempotent surgical patcher wiring PGIS NMI v3 upgrades on worlock:
  1. MCP Tool #27 `verify_novel_bridges` (Autonomous Discovery Dossier)
  2. MCP Tool #28 `mathematical_atlas` (Cross-Discipline Isomorphism Families & 2D Atlas)
  3. Authenticated REST endpoints: POST /api/neural/discovery-dossier & POST /api/neural/atlas
  4. Upgraded `antigravity-MCP/papergraph` plugin (v0.4.0), `AGENTS.md`, and `SKILL.md` (both canonical & plugin)
  5. Updated tool-count assertions (28 total / 26 read-only) in test suites
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path("/home/jeb/programs/python_programs/paper_processor")


def patch_file(rel: str, old: str, new: str, marker: str) -> None:
    p = REPO / rel
    txt = p.read_text(encoding="utf-8")
    if marker in txt:
        print(f"  [ok] {rel} already has {marker}")
        return
    if old not in txt:
        raise RuntimeError(f"Anchor not found in {rel} for {marker}")
    p.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"  [patched] {rel} ({marker})")


NMI_SKILL_SECTION = """
## 2b. Tenstorrent Grayskull Neural Mechanism Index (NMI) Workflow (`v0.4.0`, 10 Neural Tools)

PGIS includes a Dual Tenstorrent Grayskull (`e150` + `e75`) neural indexing coprocessor paired with a native Rust AVX2+F16C SIMD mmap store (`440K+` vectors across 7 semantic spaces, `< 6 ms` search). Combine these 10 tools with symbolic `G_1..G_4` verification:

| Tool | Role |
|---|---|
| `neural_search` | Hybrid RRF search across `abstracts`, `passages`, `mechanisms`, `equations`, `graph_relations`, `counterevidence`, `nmi_analogies` (or `space="all"`). |
| `mechanism_similarity` | Retrieve structurally analogous mechanisms (60% ABTT-debiased NMI + 40% mechanism semantic + invariant overlap). |
| `cross_domain_search` | Discover mathematical analogies in **strictly disjoint scientific disciplines** using ABTT domain debiasing + citation-hop novelty boost (`0`/`1`/`2`/`3+` hops). |
| `counterevidence_search` | Challenge a hypothesis against `55K+` failure modes, negative empirical findings, counterexamples, and replication failures. |
| `composition_candidates` | Match output-type vs. input-type embeddings across mechanisms (`downstream`/`upstream`/`both`), flagging `COMPOSES_WITH` and `INCOMPATIBLE_ASSUMPTIONS`. |
| `mine_novel_analogies` | Grayskull all-pairs sweep across all `1,512` `FormalMechanisms` surfacing top unlinked cross-discipline analogies. |
| `verify_novel_bridges` | **Autonomous Discovery Dossier:** triages top mined bridges through symbolic `evaluate_mechanism_pair` + `counterevidence_search` + `composition_candidates`, returning ranked falsifiable hypotheses. |
| `mathematical_atlas` | Clusters all domain-debiased `FormalMechanisms` into cross-discipline isomorphism families with 2D PCA coordinates and discipline entropy. |
| `neural_index_status` | Live index coverage, Grayskull hwmon telemetry (`°C`, `W`, `AER`), and hardware watchdog / drift alerts. |
| `reindex_corpus` | *(Control-plane / write only)* Trigger full or fast atomic delta (`incremental=true`) async reindexing on Grayskull. |

**Recommended Multi-Step Discovery Playbook:**
1. **Explore & Mine:** Call `cross_domain_search(query_or_mechanism, source_domain)` or `mine_novel_analogies(domain_filter)` / `mathematical_atlas(min_disciplines=2)`.
2. **Triage & Verify Symbolically:** Call `verify_novel_bridges(domain_filter)` or `evaluate_mechanism_pair(mech_a, mech_b)` — never promote a high NMI cosine score (`>= 0.70`) to mathematical equivalence without symbolic verification.
3. **Stress-Test:** Always run `counterevidence_search(claim_or_topic)` and `get_source_passage` to surface failure regimes, boundary conditions, and applicability limits.
4. **Synthesize Pipelines:** Call `composition_candidates(mechanism, direction="both")` and explicitly carry forward any `incompatibility_warning` or `applicability_limit_warning`.
"""


def main() -> None:
    # 1. pgis/mcp_schemas.py — add Tools #27 & #28
    patch_file(
        "pgis/mcp_schemas.py",
        '''                "max_per_domain_pair": {
                    "type": "integer",
                    "description": "Cap results per discipline pair to maximize cross-field diversity (1-10, default 3).",
                    "default": 3,
                },
            },
            "required": [],
        },
    },
]''',
        '''                "max_per_domain_pair": {
                    "type": "integer",
                    "description": "Cap results per discipline pair to maximize cross-field diversity (1-10, default 3).",
                    "default": 3,
                },
            },
            "required": [],
        },
    },
    {
        "name": "verify_novel_bridges",
        "description": (
            "Autonomous Discovery Dossier: takes the top Grayskull-mined unlinked cross-discipline "
            "mechanism bridges and automatically triages each pair through symbolic evaluate_mechanism_pair, "
            "counterevidence_search, and composition_candidates to produce ranked, falsifiable research dossiers."
        ),
        "annotations": _READONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Number of novel bridges to triage into the dossier (1-15, default 6).",
                    "default": 6,
                },
                "min_score": {
                    "type": "number",
                    "description": "Minimum NMI cosine score for candidate bridges (-1.0 to 1.0, default 0.45).",
                    "default": 0.45,
                },
                "domain_filter": {
                    "type": "string",
                    "description": "Optional scientific discipline filter.",
                    "default": "",
                },
                "refresh": {
                    "type": "boolean",
                    "description": "Force fresh symbolic+counterevidence triage instead of reading cached dossier.",
                    "default": False,
                },
            },
            "required": [],
        },
    },
    {
        "name": "mathematical_atlas",
        "description": (
            "Cluster all domain-debiased FormalMechanisms into cross-discipline isomorphism families "
            "via spherical K-means++ and compute a 2D NMI Mathematical Atlas projection (accelerated on "
            "Grayskull /project), ranking families by discipline Shannon entropy and structural cohesion."
        ),
        "annotations": _READONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "num_clusters": {
                    "type": "integer",
                    "description": "Number of isomorphism families to cluster (4-40, default 14).",
                    "default": 14,
                },
                "min_disciplines": {
                    "type": "integer",
                    "description": "Minimum distinct disciplines required per returned family (1-8, default 2).",
                    "default": 2,
                },
                "domain_filter": {
                    "type": "string",
                    "description": "Optional discipline filter matching any member discipline in a family.",
                    "default": "",
                },
                "refresh": {
                    "type": "boolean",
                    "description": "Force fresh Grayskull projection & clustering instead of cached atlas.",
                    "default": False,
                },
                "export_html": {
                    "type": "boolean",
                    "description": "Also persist a self-contained XSS-safe interactive HTML atlas to index_dir.",
                    "default": False,
                },
            },
            "required": [],
        },
    },
]''',
        '"name": "verify_novel_bridges"',
    )

    patch_file(
        "pgis/mcp_schemas.py",
        '''        "mine_novel_analogies",
    }
)''',
        '''        "mine_novel_analogies",
        "verify_novel_bridges",
        "mathematical_atlas",
    }
)''',
        '"mathematical_atlas",\n    }',
    )

    # 2. pgis/_mcp_dispatch.py — wire verify_novel_bridges & mathematical_atlas
    patch_file(
        "pgis/_mcp_dispatch.py",
        '''        res, cache_hit = retrieval.mine_novel_analogies(
            limit=opt_int(args, "limit", 20, min_val=1, max_val=50),
            min_score=min_s,
            domain_filter=opt_str(args, "domain_filter", "", max_len=120),
            refresh=opt_bool(args, "refresh", False),
            max_per_domain_pair=opt_int(args, "max_per_domain_pair", 3, min_val=1, max_val=10),
        )
        return res, cache_hit, int(res.get("count", 0))

    raise unknown_tool_cls(f"Unknown tool: {tool_name}")''',
        '''        res, cache_hit = retrieval.mine_novel_analogies(
            limit=opt_int(args, "limit", 20, min_val=1, max_val=50),
            min_score=min_s,
            domain_filter=opt_str(args, "domain_filter", "", max_len=120),
            refresh=opt_bool(args, "refresh", False),
            max_per_domain_pair=opt_int(args, "max_per_domain_pair", 3, min_val=1, max_val=10),
        )
        return res, cache_hit, int(res.get("count", 0))

    if tool_name == "verify_novel_bridges":
        try:
            min_s = float(args.get("min_score", 0.45))
        except (TypeError, ValueError):
            raise invalid_params_cls("min_score must be a finite number.") from None
        if not math.isfinite(min_s) or min_s < -1.0 or min_s > 1.0:
            raise invalid_params_cls("min_score must be a finite number between -1.0 and 1.0.")
        res, cache_hit = retrieval.verify_novel_bridges(
            limit=opt_int(args, "limit", 6, min_val=1, max_val=15),
            min_score=min_s,
            domain_filter=opt_str(args, "domain_filter", "", max_len=120),
            refresh=opt_bool(args, "refresh", False),
        )
        return res, cache_hit, int(res.get("count", 0))

    if tool_name == "mathematical_atlas":
        res, cache_hit = retrieval.mathematical_atlas(
            num_clusters=opt_int(args, "num_clusters", 14, min_val=4, max_val=40),
            min_disciplines=opt_int(args, "min_disciplines", 2, min_val=1, max_val=8),
            domain_filter=opt_str(args, "domain_filter", "", max_len=120),
            refresh=opt_bool(args, "refresh", False),
            export_html=opt_bool(args, "export_html", False),
        )
        return res, cache_hit, int(res.get("count", 0))

    raise unknown_tool_cls(f"Unknown tool: {tool_name}")''',
        'if tool_name == "verify_novel_bridges":',
    )

    # 3. pgis/_rest_routes.py — add /api/neural/discovery-dossier & /api/neural/atlas
    patch_file(
        "pgis/_rest_routes.py",
        '''        except Exception as exc:
            logger.exception("REST /api/neural/novel-analogies failed")
            raise HTTPException(
                status_code=500,
                detail=str(exc) if diag_auth else "Internal server error",
            ) from None''',
        '''        except Exception as exc:
            logger.exception("REST /api/neural/novel-analogies failed")
            raise HTTPException(
                status_code=500,
                detail=str(exc) if diag_auth else "Internal server error",
            ) from None

    @app.post("/api/neural/discovery-dossier")
    async def api_neural_discovery_dossier(request: Request) -> dict[str, Any]:
        """Authenticated Autonomous Discovery Dossier (symbolic + counterevidence triage of novel bridges)."""
        verify_auth(request, config)
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(
                status_code=400, detail="Invalid JSON request body."
            ) from None
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Request body must be a JSON object."
            )
        ip = client_ip_fn(request)
        diag_auth = is_diagnostic_authorized(request, config)
        try:
            return await asyncio.wait_for(
                anyio.to_thread.run_sync(
                    lambda: mcp.dispatch_tool(
                        "verify_novel_bridges",
                        body,
                        client_ip=ip,
                        diagnostic_authorized=diag_auth,
                    )
                ),
                timeout=60.0,
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504, detail="Discovery dossier generation timed out."
            ) from None
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except Exception as exc:
            logger.exception("REST /api/neural/discovery-dossier failed")
            raise HTTPException(
                status_code=500,
                detail=str(exc) if diag_auth else "Internal server error",
            ) from None

    @app.post("/api/neural/atlas")
    async def api_neural_atlas(request: Request) -> dict[str, Any]:
        """Authenticated Mathematical Atlas (cross-discipline isomorphism families & 2D NMI projection)."""
        verify_auth(request, config)
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(
                status_code=400, detail="Invalid JSON request body."
            ) from None
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Request body must be a JSON object."
            )
        ip = client_ip_fn(request)
        diag_auth = is_diagnostic_authorized(request, config)
        try:
            return await asyncio.wait_for(
                anyio.to_thread.run_sync(
                    lambda: mcp.dispatch_tool(
                        "mathematical_atlas",
                        body,
                        client_ip=ip,
                        diagnostic_authorized=diag_auth,
                    )
                ),
                timeout=45.0,
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504, detail="Mathematical atlas computation timed out."
            ) from None
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except Exception as exc:
            logger.exception("REST /api/neural/atlas failed")
            raise HTTPException(
                status_code=500,
                detail=str(exc) if diag_auth else "Internal server error",
            ) from None''',
        '/api/neural/discovery-dossier',
    )

    # 4. Upgrade antigravity-MCP/papergraph plugin & canonical SKILL.md to v0.4.0 (28 tools + NMI playbooks)
    pj = REPO / "antigravity-MCP/papergraph/plugin.json"
    pjson = json.loads(pj.read_text(encoding="utf-8"))
    pjson["version"] = "0.4.0"
    pjson["description"] = (
        "Connect Antigravity to the live PaperGraph Intelligence Service (PGIS) scientific knowledge graph "
        "& Dual Tenstorrent Grayskull Neural Mechanism Index (28 MCP tools) with strict epistemic guardrails."
    )
    pjson["suggestedPrompts"] = [
        "Build a PaperGraph scientific context packet on score-based diffusion models and reverse SDEs",
        "Run cross_domain_search and verify_novel_bridges to discover unlinked mathematical analogies across disciplines",
        "Inspect the PaperGraph Mathematical Atlas of cross-discipline isomorphism families and find counterevidence for top hypotheses",
        "Resolve the scientific senses of Diffusion and check composition_candidates for variational free energy minimization",
    ]
    for kw in ("neural-mechanism-index", "tenstorrent", "cross-domain-analogies"):
        if kw not in pjson.get("keywords", []):
            pjson.setdefault("keywords", []).append(kw)
    pj.write_text(json.dumps(pjson, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("  [patched] antigravity-MCP/papergraph/plugin.json (v0.4.0)")

    patch_file(
        "antigravity-MCP/papergraph/rules/AGENTS.md",
        "- External agents remain strictly read-only with respect to canonical scientific knowledge (`report_anomaly` only queues an untrusted audit lead).",
        "- External agents remain strictly read-only with respect to canonical scientific knowledge (`report_anomaly` only queues an untrusted audit lead; `reindex_corpus` is control-plane only).\n"
        "4. **Neural Mechanism Index (NMI) discipline:** For cross-disciplinary discovery, use the Grayskull-backed NMI tools (`cross_domain_search`, `mechanism_similarity`, `counterevidence_search`, `composition_candidates`, `mine_novel_analogies`, `verify_novel_bridges`, `mathematical_atlas`, `neural_search`), but **never** equate a high neural cosine score with formal mathematical equivalence without symbolic verification (`evaluate_mechanism_pair` / `find_equivalences`).",
        "Neural Mechanism Index (NMI) discipline:",
    )

    for skill_rel in (
        "antigravity-MCP/papergraph/skills/papergraph-research/SKILL.md",
        "skills/papergraph-research/SKILL.md",
    ):
        sp = REPO / skill_rel
        if sp.is_file():
            txt = sp.read_text(encoding="utf-8")
            if "Tenstorrent Grayskull Neural Mechanism Index (NMI)" not in txt:
                txt = txt.replace("`v0.3.2`", "`v0.4.0`")
                anchor = "## 3. Non-Negotiable Epistemic Rules"
                if anchor in txt:
                    txt = txt.replace(anchor, NMI_SKILL_SECTION.lstrip("\n") + "\n" + anchor, 1)
                else:
                    txt = txt + "\n" + NMI_SKILL_SECTION
                sp.write_text(txt, encoding="utf-8")
                print(f"  [patched] {skill_rel} (v0.4.0 NMI playbook)")
            else:
                print(f"  [ok] {skill_rel} already has NMI playbook")

    for rrel in ("antigravity-MCP/README.md", "antigravity-MCP/papergraph/README.md"):
        rp = REPO / rrel
        if rp.is_file():
            rtxt = rp.read_text(encoding="utf-8")
            if "v0.3.2" in rtxt:
                rp.write_text(rtxt.replace("v0.3.2", "v0.4.0"), encoding="utf-8")
                print(f"  [patched] {rrel} (v0.4.0)")

    # 5. Update tool count assertions (26 -> 28 total, 24 -> 26 readonly)
    for trel, pairs in [
        (
            "tests/test_pgis_security_hardening.py",
            [
                ("assert len(TOOL_DEFINITIONS) == 26", "assert len(TOOL_DEFINITIONS) == 28"),
                ("assert len(READONLY_TOOL_NAMES) == 24", "assert len(READONLY_TOOL_NAMES) == 26"),
                ('assert r_caps.json()["tool_count"] == 26', 'assert r_caps.json()["tool_count"] == 28'),
                ('assert ro_caps["tool_count"] == 24', 'assert ro_caps["tool_count"] == 26'),
            ],
        ),
        (
            "tests/test_consolidation_upgrade.py",
            [
                ("assert len(TOOL_DEFINITIONS) == 26", "assert len(TOOL_DEFINITIONS) == 28"),
                ('assert sinfo["tool_count"] == 26', 'assert sinfo["tool_count"] == 28'),
                ('assert len(list_resp["result"]["tools"]) == 26', 'assert len(list_resp["result"]["tools"]) == 28'),
                ('assert len(list_r.json()["result"]["tools"]) == 26', 'assert len(list_r.json()["result"]["tools"]) == 28'),
            ],
        ),
        (
            "tests/test_phase2_semantic_integrity.py",
            [
                ("assert len(ALL_TOOL_NAMES) == 26", "assert len(ALL_TOOL_NAMES) == 28"),
            ],
        ),
    ]:
        tp = REPO / trel
        ttxt = tp.read_text(encoding="utf-8")
        changed = False
        for old, new in pairs:
            if old in ttxt:
                ttxt = ttxt.replace(old, new)
                changed = True
        if changed:
            tp.write_text(ttxt, encoding="utf-8")
            print(f"  [patched] {trel} (28 tools / 26 readonly)")

    print("All PGIS NMI v3 patches applied successfully!")


if __name__ == "__main__":
    main()
