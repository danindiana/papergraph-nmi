#!/usr/bin/env python3
"""Idempotent surgical patcher wiring PGIS NMI v2 upgrades on worlock:
  1. `cross_domain_search`: citation-distance novelty boost (`boost_citation_distance`)
  2. `reindex_corpus`: atomic incremental delta mode (`incremental`)
  3. Tool #26 `mine_novel_analogies`: Grayskull all-pairs cross-domain breakthrough mining
  4. Authenticated REST routes: GET /api/neural/watchdog and GET/POST /api/neural/novel-analogies
"""
from __future__ import annotations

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


def main() -> None:
    # 1. pgis/mcp_schemas.py — boost_citation_distance, incremental, mine_novel_analogies
    patch_file(
        "pgis/mcp_schemas.py",
        '''                "include_senses": {
                    "type": "boolean",
                    "description": "Include discipline-scoped ConceptSenses alongside FormalMechanisms (default true).",
                    "default": True,
                },
            },
            "required": ["query_or_mechanism"],''',
        '''                "include_senses": {
                    "type": "boolean",
                    "description": "Include discipline-scoped ConceptSenses alongside FormalMechanisms (default true).",
                    "default": True,
                },
                "boost_citation_distance": {
                    "type": "boolean",
                    "description": "Boost structurally analogous pairs that are >=2-3+ citation/graph hops apart (default true).",
                    "default": True,
                },
            },
            "required": ["query_or_mechanism"],''',
        "boost_citation_distance",
    )

    patch_file(
        "pgis/mcp_schemas.py",
        '''                "cancel_running": {
                    "type": "boolean",
                    "description": "Cancel an in-flight asynchronous reindex job instead of starting a new one (default false).",
                    "default": False,
                },
            },
            "required": [],
        },
    },
]''',
        '''                "incremental": {
                    "type": "boolean",
                    "description": "If true, perform fast atomic delta indexing for newly ingested items only (default false).",
                    "default": False,
                },
                "cancel_running": {
                    "type": "boolean",
                    "description": "Cancel an in-flight asynchronous reindex job instead of starting a new one (default false).",
                    "default": False,
                },
            },
            "required": [],
        },
    },
    {
        "name": "mine_novel_analogies",
        "description": (
            "Run a Dual Tenstorrent Grayskull all-pairs similarity sweep over domain-debiased NMI "
            "FormalMechanisms to discover the highest-scoring cross-discipline mathematical analogies "
            "that share strictly disjoint disciplines and zero existing symbolic edges."
        ),
        "annotations": _READONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Maximum novel cross-domain bridges to return (1-50, default 20).",
                    "default": 20,
                },
                "min_score": {
                    "type": "number",
                    "description": "Minimum NMI cosine similarity threshold (-1.0 to 1.0, default 0.50).",
                    "default": 0.50,
                },
                "domain_filter": {
                    "type": "string",
                    "description": "Optional scientific discipline filter (matches either side of the bridge).",
                    "default": "",
                },
                "refresh": {
                    "type": "boolean",
                    "description": "Force a fresh Grayskull all-pairs sweep instead of reading the cached discovery queue.",
                    "default": False,
                },
                "max_per_domain_pair": {
                    "type": "integer",
                    "description": "Cap results per discipline pair to maximize cross-field diversity (1-10, default 3).",
                    "default": 3,
                },
            },
            "required": [],
        },
    },
]''',
        '"name": "mine_novel_analogies"',
    )

    patch_file(
        "pgis/mcp_schemas.py",
        '''        "neural_index_status",
    }
)''',
        '''        "neural_index_status",
        "mine_novel_analogies",
    }
)''',
        '"mine_novel_analogies",\n    }',
    )

    # 2. pgis/_mcp_dispatch.py — wire boost_citation_distance, incremental, mine_novel_analogies
    patch_file(
        "pgis/_mcp_dispatch.py",
        '''        res, cache_hit = retrieval.cross_domain_search(
            query_or_mechanism=req_str(args, "query_or_mechanism", max_len=1000),
            source_domain=opt_str(args, "source_domain", "", max_len=128) or "",
            limit=opt_int(args, "limit", 10, min_val=1, max_val=50),
            min_score=min_s,
            include_senses=opt_bool(args, "include_senses", True),
        )''',
        '''        res, cache_hit = retrieval.cross_domain_search(
            query_or_mechanism=req_str(args, "query_or_mechanism", max_len=1000),
            source_domain=opt_str(args, "source_domain", "", max_len=128) or "",
            limit=opt_int(args, "limit", 10, min_val=1, max_val=50),
            min_score=min_s,
            include_senses=opt_bool(args, "include_senses", True),
            boost_citation_distance=opt_bool(args, "boost_citation_distance", True),
        )''',
        "boost_citation_distance=opt_bool",
    )

    patch_file(
        "pgis/_mcp_dispatch.py",
        '''            res = retrieval.reindex_corpus(
                spaces=spaces_val,
                max_passages_per_paper=opt_int(args, "max_passages_per_paper", 5, min_val=1, max_val=12),
                max_equations=opt_int(args, "max_equations", 60000, min_val=1000, max_val=150000),
                cancel_running=opt_bool(args, "cancel_running", False),
            )
        except ValueError as exc:
            raise invalid_params_cls(str(exc)) from None
        return res, False, (1 if res.get("accepted") or res.get("cancelled") else 0)

    raise unknown_tool_cls(f"Unknown tool: {tool_name}")''',
        '''            res = retrieval.reindex_corpus(
                spaces=spaces_val,
                max_passages_per_paper=opt_int(args, "max_passages_per_paper", 5, min_val=1, max_val=12),
                max_equations=opt_int(args, "max_equations", 60000, min_val=1000, max_val=150000),
                incremental=opt_bool(args, "incremental", False),
                cancel_running=opt_bool(args, "cancel_running", False),
            )
        except ValueError as exc:
            raise invalid_params_cls(str(exc)) from None
        return res, False, (1 if res.get("accepted") or res.get("cancelled") else 0)

    if tool_name == "mine_novel_analogies":
        try:
            min_s = float(args.get("min_score", 0.50))
        except (TypeError, ValueError):
            raise invalid_params_cls("min_score must be a finite number.") from None
        if not math.isfinite(min_s) or min_s < -1.0 or min_s > 1.0:
            raise invalid_params_cls("min_score must be a finite number between -1.0 and 1.0.")
        res, cache_hit = retrieval.mine_novel_analogies(
            limit=opt_int(args, "limit", 20, min_val=1, max_val=50),
            min_score=min_s,
            domain_filter=opt_str(args, "domain_filter", "", max_len=120),
            refresh=opt_bool(args, "refresh", False),
            max_per_domain_pair=opt_int(args, "max_per_domain_pair", 3, min_val=1, max_val=10),
        )
        return res, cache_hit, int(res.get("count", 0))

    raise unknown_tool_cls(f"Unknown tool: {tool_name}")''',
        'if tool_name == "mine_novel_analogies":',
    )

    # 3. pgis/_rest_routes.py — add /api/neural/watchdog and /api/neural/novel-analogies
    patch_file(
        "pgis/_rest_routes.py",
        '''        except Exception as exc:
            logger.exception("REST /api/neural/reindex failed")
            raise HTTPException(
                status_code=500,
                detail=str(exc) if diag_auth else "Internal server error",
            ) from None''',
        '''        except Exception as exc:
            logger.exception("REST /api/neural/reindex failed")
            raise HTTPException(
                status_code=500,
                detail=str(exc) if diag_auth else "Internal server error",
            ) from None

    @app.get("/api/neural/watchdog")
    async def api_neural_watchdog(request: Request) -> dict[str, Any]:
        """Authenticated hardware watchdog (PCIe AER, card thermals) & index drift health check."""
        verify_auth(request, config)
        ip = client_ip_fn(request)
        diag_auth = is_diagnostic_authorized(request, config)
        try:
            st = await asyncio.wait_for(
                anyio.to_thread.run_sync(
                    lambda: mcp.dispatch_tool(
                        "neural_index_status",
                        {"include_telemetry": True},
                        client_ip=ip,
                        diagnostic_authorized=diag_auth,
                    )
                ),
                timeout=15.0,
            )
            return {
                "service": "pgis-nmi-watchdog",
                "available": st.get("available", False),
                "total_vectors": st.get("total_vectors", 0),
                "reindex_active": st.get("reindex_active", False),
                "watchdog": st.get("watchdog") or {},
                "service_versions": st.get("service_versions"),
            }
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504, detail="Neural watchdog check timed out."
            ) from None
        except Exception as exc:
            logger.exception("REST /api/neural/watchdog failed")
            raise HTTPException(
                status_code=500,
                detail=str(exc) if diag_auth else "Internal server error",
            ) from None

    @app.post("/api/neural/novel-analogies")
    async def api_neural_novel_analogies(request: Request) -> dict[str, Any]:
        """Authenticated Grayskull all-pairs novel cross-domain analogy mining endpoint."""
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
                        "mine_novel_analogies",
                        body,
                        client_ip=ip,
                        diagnostic_authorized=diag_auth,
                    )
                ),
                timeout=45.0,
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504, detail="Novel analogy mining timed out."
            ) from None
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except Exception as exc:
            logger.exception("REST /api/neural/novel-analogies failed")
            raise HTTPException(
                status_code=500,
                detail=str(exc) if diag_auth else "Internal server error",
            ) from None''',
        '/api/neural/watchdog',
    )

    print("All PGIS NMI v2 patches applied successfully!")


if __name__ == "__main__":
    main()
