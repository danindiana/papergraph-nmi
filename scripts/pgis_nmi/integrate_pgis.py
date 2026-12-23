#!/usr/bin/env python3
"""Clean, idempotent integration of the 7 Tenstorrent Grayskull NMI MCP tools into PGIS."""
from __future__ import annotations

from pathlib import Path

ROOT = Path("/home/jeb/programs/python_programs/paper_processor")


def patch_file(rel: str, old: str, new: str, sentinel: str) -> None:
    p = ROOT / rel
    txt = p.read_text(encoding="utf-8")
    if sentinel in txt:
        print(f"  [already patched] {rel}")
        return
    if old not in txt:
        raise RuntimeError(f"Patch anchor not found in {rel}:\n{old[:200]}")
    p.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"  [patched] {rel}")


def main() -> None:
    # 1. pgis/config.py
    patch_file(
        "pgis/config.py",
        '''DEFAULT_CONSOLIDATION_DB_PATH = Path(
    "/mnt/nvme_staging/paper_processor_data/consolidation.db"
)''',
        '''DEFAULT_CONSOLIDATION_DB_PATH = Path(
    "/mnt/nvme_staging/paper_processor_data/consolidation.db"
)
DEFAULT_NMI_INDEX_DIR = Path(
    "/mnt/nvme_staging/paper_processor_data/nmi_index"
)
DEFAULT_NMI_COPROCESSOR_URL = "http://192.168.1.204:8889"
DEFAULT_NMI_TOKEN_PATH = Path.home() / ".config" / "paper_processor" / "nmi_coprocessor.token"''',
        "DEFAULT_NMI_INDEX_DIR",
    )

    patch_file(
        "pgis/config.py",
        '''    neo4j_transport: str = "auto"
    neo4j_http_url: str = ""''',
        '''    neo4j_transport: str = "auto"
    neo4j_http_url: str = ""
    nmi_index_dir: Path = DEFAULT_NMI_INDEX_DIR
    nmi_coprocessor_url: str = DEFAULT_NMI_COPROCESSOR_URL
    nmi_coprocessor_token: str = ""
    nmi_timeout_s: float = 15.0''',
        "nmi_coprocessor_url: str",
    )

    patch_file(
        "pgis/config.py",
        '''            neo4j_http_url=(
                os.environ.get("PGIS_NEO4J_HTTP_URL")
                or os.environ.get("NEO4J_HTTP_URL")
                or ""
            ).strip(),
        )''',
        '''            neo4j_http_url=(
                os.environ.get("PGIS_NEO4J_HTTP_URL")
                or os.environ.get("NEO4J_HTTP_URL")
                or ""
            ).strip(),
            nmi_index_dir=Path(
                os.environ.get("PGIS_NMI_INDEX_DIR", str(DEFAULT_NMI_INDEX_DIR))
            ).expanduser(),
            nmi_coprocessor_url=(
                os.environ.get("PGIS_NMI_COPROCESSOR_URL", DEFAULT_NMI_COPROCESSOR_URL)
            ).strip(),
            nmi_coprocessor_token=(
                os.environ.get("PGIS_NMI_COPROCESSOR_TOKEN", "").strip()
                or (
                    DEFAULT_NMI_TOKEN_PATH.read_text(encoding="utf-8").strip()
                    if DEFAULT_NMI_TOKEN_PATH.exists()
                    else ""
                )
            ),
            nmi_timeout_s=max(2.0, _float_env("PGIS_NMI_TIMEOUT", 15.0)),
        )''',
        "PGIS_NMI_INDEX_DIR",
    )

    # 2. pgis/retrieval/base.py
    patch_file(
        "pgis/retrieval/base.py",
        '''from pgis.doc_store import DocStore
from pgis.graph_store import GraphStore''',
        '''from pgis.doc_store import DocStore
from pgis.graph_store import GraphStore
from pgis.nmi_coprocessor import NMICoprocessorClient
from pgis.nmi_indexer import NMIIndexer
from pgis.nmi_store import NMIStore''',
        "from pgis.nmi_store import NMIStore",
    )

    patch_file(
        "pgis/retrieval/base.py",
        '''        self.docs = DocStore(config.db_path)
        self.consolidation = ConsolidationReader(config.consolidation_db_path)''',
        '''        self.docs = DocStore(config.db_path)
        self.consolidation = ConsolidationReader(config.consolidation_db_path)
        self.nmi_store = NMIStore(config.nmi_index_dir)
        self.nmi_coprocessor = NMICoprocessorClient(
            base_url=config.nmi_coprocessor_url,
            token=config.nmi_coprocessor_token,
            timeout_s=config.nmi_timeout_s,
        )
        self.nmi_indexer = NMIIndexer(
            papers_db=config.db_path,
            consolidation_db=config.consolidation_db_path,
            store=self.nmi_store,
            coprocessor=self.nmi_coprocessor,
        )''',
        "self.nmi_store = NMIStore",
    )

    patch_file(
        "pgis/retrieval/base.py",
        '''        self.consolidation.close()
        self.docs.close()
        self.graph.close()''',
        '''        self.nmi_store.close()
        self.consolidation.close()
        self.docs.close()
        self.graph.close()''',
        "self.nmi_store.close()",
    )

    # 3. pgis/retrieval/__init__.py
    patch_file(
        "pgis/retrieval/__init__.py",
        '''from pgis.retrieval.provenance_tools import _ProvenanceToolsMixin
from pgis.retrieval.search_tools import _SearchToolsMixin


class RetrievalService(
    _ProvenanceToolsMixin,
    _ConsolidationToolsMixin,
    _ContextPacketMixin,
    _SearchToolsMixin,
    _RetrievalBase,
):''',
        '''from pgis.retrieval.neural_tools import _NeuralToolsMixin
from pgis.retrieval.provenance_tools import _ProvenanceToolsMixin
from pgis.retrieval.search_tools import _SearchToolsMixin


class RetrievalService(
    _NeuralToolsMixin,
    _ProvenanceToolsMixin,
    _ConsolidationToolsMixin,
    _ContextPacketMixin,
    _SearchToolsMixin,
    _RetrievalBase,
):''',
        "_NeuralToolsMixin",
    )

    # 4. pgis/mcp_schemas.py
    new_schemas = '''    {
        "name": "neural_search",
        "description": (
            "Semantic corpus retrieval powered by the Tenstorrent Grayskull (e150 + e75) "
            "neural indexing coprocessor across 7 persistent vector spaces (abstracts, passages, "
            "mechanisms, equations, graph_relations, counterevidence, nmi_analogies), with optional "
            "hybrid Reciprocal Rank Fusion (RRF) against PGIS symbolic/Neo4j search and epistemic filtering."
        ),
        "annotations": _READONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language, mathematical, or conceptual search query.",
                },
                "space": {
                    "type": "string",
                    "enum": [
                        "all",
                        "abstracts",
                        "passages",
                        "mechanisms",
                        "equations",
                        "graph_relations",
                        "counterevidence",
                        "nmi_analogies",
                    ],
                    "description": "Index space to search (default 'all' spans abstracts, passages, mechanisms, and equations).",
                    "default": "all",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum results to return (1-50, default 10).",
                    "default": 10,
                },
                "hybrid": {
                    "type": "boolean",
                    "description": "Fuse Grayskull neural scores with symbolic PGIS/Neo4j retrieval via RRF (default true).",
                    "default": True,
                },
                "include_partial": {
                    "type": "boolean",
                    "description": "Include partially processed or support-ineligible papers (default false).",
                    "default": False,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "mechanism_similarity",
        "description": (
            "Find mathematically analogous mechanisms in the Neural Mechanism Index (NMI) by combining "
            "domain-debiased structural embeddings, mechanism-level semantic embeddings, symbolic "
            "invariant overlap, and existing Neo4j/consolidation relationship edges."
        ),
        "annotations": _READONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "mechanism_or_query": {
                    "type": "string",
                    "description": "FormalMechanism ID/name (e.g. 'Softmax', 'Drift-Diffusion Model') or mathematical transformation description.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum analogous mechanisms to return (1-50, default 10).",
                    "default": 10,
                },
                "use_nmi_space": {
                    "type": "boolean",
                    "description": "Weight domain-debiased NMI structural similarity at 60% alongside mechanism semantics (default true).",
                    "default": True,
                },
                "include_symbolic_edges": {
                    "type": "boolean",
                    "description": "Attach any existing symbolic equivalence/analogy/limit edges from consolidation.db (default true).",
                    "default": True,
                },
            },
            "required": ["mechanism_or_query"],
        },
    },
    {
        "name": "cross_domain_search",
        "description": (
            "Discover mathematical analogies across unrelated scientific disciplines using the "
            "Neural Mechanism Index (NMI). Strips surface domain jargon and applies an orthogonal "
            "domain-subspace debiasing projection (computed on Grayskull) to retrieve mechanisms "
            "performing analogous mathematical transformations in distinct target fields."
        ),
        "annotations": _READONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "query_or_mechanism": {
                    "type": "string",
                    "description": "Seed mechanism name/ID or mathematical transformation description.",
                },
                "source_domain": {
                    "type": "string",
                    "description": "Optional source scientific discipline to exclude so results come from distinct disciplines.",
                    "default": "",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum cross-domain analogies to return (1-50, default 10).",
                    "default": 10,
                },
                "min_score": {
                    "type": "number",
                    "description": "Minimum NMI analogy cosine score threshold (default 0.25).",
                    "default": 0.25,
                },
                "include_senses": {
                    "type": "boolean",
                    "description": "Include discipline-scoped ConceptSenses alongside FormalMechanisms (default true).",
                    "default": True,
                },
            },
            "required": ["query_or_mechanism"],
        },
    },
    {
        "name": "counterevidence_search",
        "description": (
            "Retrieve relevant negative experimental results, failure conditions, applicability limits, "
            "counterexamples, and replication failures from the 54,980-vector Grayskull failure-condition "
            "index, optionally fused via RRF with PGIS symbolic counterevidence."
        ),
        "annotations": _READONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "claim_or_topic": {
                    "type": "string",
                    "description": "Hypothesis, mechanism, method, or empirical claim to challenge.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum counterevidence items to return (1-50, default 10).",
                    "default": 10,
                },
                "predicate_filter": {
                    "type": "string",
                    "enum": [
                        "",
                        "limitation_or_failure_mode",
                        "negative_empirical_finding",
                        "counterexample_or_impossibility",
                        "replication_failure",
                        "conditional_tradeoff_finding",
                    ],
                    "description": "Optional filter restricting to a specific failure/negative predicate.",
                    "default": "",
                },
                "hybrid": {
                    "type": "boolean",
                    "description": "Fuse neural failure-condition hits with symbolic find_counterevidence (default true).",
                    "default": True,
                },
            },
            "required": ["claim_or_topic"],
        },
    },
    {
        "name": "composition_candidates",
        "description": (
            "Identify potentially complementary mechanisms for mathematical composition by matching "
            "output-type embeddings of the seed mechanism against input-type embeddings of downstream "
            "mechanisms (and upstream outputs against seed inputs), cross-checked against symbolic "
            "COMPOSES_WITH and INCOMPATIBLE_ASSUMPTIONS edges."
        ),
        "annotations": _READONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "mechanism_or_goal": {
                    "type": "string",
                    "description": "Seed FormalMechanism name/ID or mathematical synthesis goal.",
                },
                "direction": {
                    "type": "string",
                    "enum": ["both", "downstream", "upstream"],
                    "description": "Composition direction: downstream (A->B), upstream (U->A), or both (default 'both').",
                    "default": "both",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum composition candidates to return (1-50, default 10).",
                    "default": 10,
                },
                "check_incompatibilities": {
                    "type": "boolean",
                    "description": "Flag INCOMPATIBLE_ASSUMPTIONS and LIMITS_APPLICABILITY_OF edges (default true).",
                    "default": True,
                },
            },
            "required": ["mechanism_or_goal"],
        },
    },
    {
        "name": "neural_index_status",
        "description": (
            "Monitor PaperGraph Neural Mechanism Index (NMI) coverage across all 7 vector spaces, "
            "disk footprint, active or completed reindex jobs, model/precision metadata, and live "
            "Tenstorrent Grayskull (e150 + e75) coprocessor hardware telemetry (power, temp, clock, throughput)."
        ),
        "annotations": _READONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_telemetry": {
                    "type": "boolean",
                    "description": "Query live e150/e75 hwmon telemetry from the Grayskull coprocessor (default true).",
                    "default": True,
                },
            },
            "required": [],
        },
    },
    {
        "name": "reindex_corpus",
        "description": (
            "Initiate an asynchronous non-blocking rebuild of all 7 (or selected) neural vector spaces "
            "on the dual-card Tenstorrent Grayskull (e150 + e75) coprocessor. Returns immediately with a "
            "job_id whose live progress can be monitored via neural_index_status. Disabled in PGIS_READONLY mode."
        ),
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "spaces": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "abstracts",
                            "passages",
                            "mechanisms",
                            "equations",
                            "graph_relations",
                            "counterevidence",
                            "nmi_analogies",
                        ],
                    },
                    "description": "Subset of spaces to rebuild (default: all 7 spaces).",
                },
                "max_passages_per_paper": {
                    "type": "integer",
                    "description": "Maximum section chunks extracted per paper for the passages space (1-12, default 5).",
                    "default": 5,
                },
                "max_equations": {
                    "type": "integer",
                    "description": "Maximum distinct equations to index in the equations space (1000-150000, default 60000).",
                    "default": 60000,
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
]'''

    patch_file(
        "pgis/mcp_schemas.py",
        '''                "include_breakdowns": {
                    "type": "boolean",
                    "description": "Include detailed verification/lifecycle/origin/conflict/provenance breakdowns (default true).",
                    "default": True,
                },
            },
            "required": [],
        },
    },
]''',
        '''                "include_breakdowns": {
                    "type": "boolean",
                    "description": "Include detailed verification/lifecycle/origin/conflict/provenance breakdowns (default true).",
                    "default": True,
                },
            },
            "required": [],
        },
    },
''' + new_schemas,
        '"name": "neural_search"',
    )

    patch_file(
        "pgis/mcp_schemas.py",
        '''        "find_compositions",
        "get_corpus_stats",
    }
)''',
        '''        "find_compositions",
        "get_corpus_stats",
        "neural_search",
        "mechanism_similarity",
        "cross_domain_search",
        "counterevidence_search",
        "composition_candidates",
        "neural_index_status",
    }
)''',
        '"composition_candidates",\n        "neural_index_status",',
    )

    # 5. pgis/_mcp_dispatch.py
    new_dispatch = '''    if tool_name == "neural_search":
        space_val = (opt_str(args, "space", "all", max_len=32) or "all").lower()
        try:
            res, cache_hit = retrieval.neural_search(
                query=req_str(args, "query", max_len=2000),
                space=space_val,
                limit=opt_int(args, "limit", 10, min_val=1, max_val=50),
                hybrid=opt_bool(args, "hybrid", True),
                include_partial=opt_bool(args, "include_partial", False),
            )
        except ValueError as exc:
            raise invalid_params_cls(str(exc)) from None
        return res, cache_hit, int(res.get("count", 0))

    if tool_name == "mechanism_similarity":
        res, cache_hit = retrieval.mechanism_similarity(
            mechanism_or_query=req_str(args, "mechanism_or_query", max_len=1000),
            limit=opt_int(args, "limit", 10, min_val=1, max_val=50),
            use_nmi_space=opt_bool(args, "use_nmi_space", True),
            include_symbolic_edges=opt_bool(args, "include_symbolic_edges", True),
        )
        return res, cache_hit, int(res.get("count", 0))

    if tool_name == "cross_domain_search":
        raw_min = args.get("min_score", 0.25)
        try:
            min_s = max(-1.0, min(1.0, float(raw_min)))
        except (TypeError, ValueError):
            raise invalid_params_cls("Parameter 'min_score' must be a number in [-1, 1].") from None
        res, cache_hit = retrieval.cross_domain_search(
            query_or_mechanism=req_str(args, "query_or_mechanism", max_len=1000),
            source_domain=opt_str(args, "source_domain", "", max_len=128) or "",
            limit=opt_int(args, "limit", 10, min_val=1, max_val=50),
            min_score=min_s,
            include_senses=opt_bool(args, "include_senses", True),
        )
        return res, cache_hit, int(res.get("count", 0))

    if tool_name == "counterevidence_search":
        res, cache_hit = retrieval.counterevidence_search(
            claim_or_topic=req_str(args, "claim_or_topic", max_len=1000),
            limit=opt_int(args, "limit", 10, min_val=1, max_val=50),
            predicate_filter=opt_str(args, "predicate_filter", "", max_len=64) or "",
            hybrid=opt_bool(args, "hybrid", True),
        )
        return res, cache_hit, int(res.get("count", 0))

    if tool_name == "composition_candidates":
        dir_val = (opt_str(args, "direction", "both", max_len=32) or "both").lower()
        if dir_val not in ("both", "downstream", "upstream"):
            raise invalid_params_cls(
                f"Invalid direction '{dir_val}'. Must be one of: both, downstream, upstream."
            )
        res, cache_hit = retrieval.composition_candidates(
            mechanism_or_goal=req_str(args, "mechanism_or_goal", max_len=1000),
            direction=dir_val,
            limit=opt_int(args, "limit", 10, min_val=1, max_val=50),
            check_incompatibilities=opt_bool(args, "check_incompatibilities", True),
        )
        return res, cache_hit, int(res.get("count", 0))

    if tool_name == "neural_index_status":
        res, cache_hit = retrieval.neural_index_status(
            include_telemetry=opt_bool(args, "include_telemetry", True),
        )
        return res, cache_hit, int(res.get("total_vectors", 0))

    if tool_name == "reindex_corpus":
        if handler.readonly:
            raise PermissionError(
                "reindex_corpus is disabled because PGIS is running in read-only mode (PGIS_READONLY=1)."
            )
        spaces_val = opt_str_list(args, "spaces", max_items=10, max_item_len=64)
        try:
            res = retrieval.reindex_corpus(
                spaces=spaces_val,
                max_passages_per_paper=opt_int(args, "max_passages_per_paper", 5, min_val=1, max_val=12),
                max_equations=opt_int(args, "max_equations", 60000, min_val=1000, max_val=150000),
                cancel_running=opt_bool(args, "cancel_running", False),
            )
        except ValueError as exc:
            raise invalid_params_cls(str(exc)) from None
        return res, False, (1 if res.get("accepted") or res.get("cancelled") else 0)

    raise unknown_tool_cls(f"Unknown tool: {tool_name}")'''

    patch_file(
        "pgis/_mcp_dispatch.py",
        '    raise unknown_tool_cls(f"Unknown tool: {tool_name}")',
        new_dispatch,
        'if tool_name == "neural_search":',
    )

    # 6. pgis/_rest_routes.py — add matching /api/neural/* endpoints
    rest_routes_add = '''
    @app.get("/api/neural/status")
    async def api_neural_status(request: Request, include_telemetry: bool = True) -> dict[str, Any]:
        verify_auth(request, config)
        ip = client_ip_fn(request)
        diag_auth = is_diagnostic_authorized(request, config)
        return await asyncio.wait_for(
            anyio.to_thread.run_sync(
                lambda: mcp.dispatch_tool(
                    "neural_index_status",
                    {"include_telemetry": include_telemetry},
                    client_ip=ip,
                    diagnostic_authorized=diag_auth,
                )
            ),
            timeout=15.0,
        )

    @app.post("/api/neural/search")
    async def api_neural_search(request: Request) -> dict[str, Any]:
        verify_auth(request, config)
        body = await request.json()
        ip = client_ip_fn(request)
        diag_auth = is_diagnostic_authorized(request, config)
        return await asyncio.wait_for(
            anyio.to_thread.run_sync(
                lambda: mcp.dispatch_tool(
                    "neural_search",
                    body if isinstance(body, dict) else {},
                    client_ip=ip,
                    diagnostic_authorized=diag_auth,
                )
            ),
            timeout=30.0,
        )

    @app.post("/api/neural/cross-domain")
    async def api_neural_cross_domain(request: Request) -> dict[str, Any]:
        verify_auth(request, config)
        body = await request.json()
        ip = client_ip_fn(request)
        diag_auth = is_diagnostic_authorized(request, config)
        return await asyncio.wait_for(
            anyio.to_thread.run_sync(
                lambda: mcp.dispatch_tool(
                    "cross_domain_search",
                    body if isinstance(body, dict) else {},
                    client_ip=ip,
                    diagnostic_authorized=diag_auth,
                )
            ),
            timeout=30.0,
        )

    @app.post("/api/neural/reindex")
    async def api_neural_reindex(request: Request) -> dict[str, Any]:
        verify_auth(request, config)
        body = await request.json()
        ip = client_ip_fn(request)
        diag_auth = is_diagnostic_authorized(request, config)
        try:
            return await asyncio.wait_for(
                anyio.to_thread.run_sync(
                    lambda: mcp.dispatch_tool(
                        "reindex_corpus",
                        body if isinstance(body, dict) else {},
                        client_ip=ip,
                        diagnostic_authorized=diag_auth,
                    )
                ),
                timeout=15.0,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
'''
    p_rest = ROOT / "pgis/_rest_routes.py"
    rtxt = p_rest.read_text(encoding="utf-8")
    if "/api/neural/status" not in rtxt:
        p_rest.write_text(rtxt.rstrip() + "\n" + rest_routes_add, encoding="utf-8")
        print("  [patched] pgis/_rest_routes.py")
    else:
        print("  [already patched] pgis/_rest_routes.py")

    # 7. Update hardcoded tool count assertions (18 -> 25, 17 -> 23) in existing test files
    patch_file(
        "tests/test_phase2_semantic_integrity.py",
        "assert len(ALL_TOOL_NAMES) == 18",
        "assert len(ALL_TOOL_NAMES) == 25",
        "assert len(ALL_TOOL_NAMES) == 25",
    )
    patch_file(
        "tests/test_pgis_security_hardening.py",
        """    assert len(TOOL_DEFINITIONS) == 18
    for d in TOOL_DEFINITIONS:
        ann = d.get("annotations") or {}
        assert "readOnlyHint" in ann, f"{d['name']} missing explicit readOnlyHint"
    assert len(READONLY_TOOL_NAMES) == 17
    assert "report_anomaly" not in READONLY_TOOL_NAMES""",
        """    assert len(TOOL_DEFINITIONS) == 25
    for d in TOOL_DEFINITIONS:
        ann = d.get("annotations") or {}
        assert "readOnlyHint" in ann, f"{d['name']} missing explicit readOnlyHint"
    assert len(READONLY_TOOL_NAMES) == 23
    assert "report_anomaly" not in READONLY_TOOL_NAMES
    assert "reindex_corpus" not in READONLY_TOOL_NAMES""",
        "assert len(TOOL_DEFINITIONS) == 25",
    )
    patch_file(
        "tests/test_pgis_security_hardening.py",
        '    assert r_caps.json()["tool_count"] == 18',
        '    assert r_caps.json()["tool_count"] == 25',
        'r_caps.json()["tool_count"] == 25',
    )
    patch_file(
        "tests/test_pgis_security_hardening.py",
        '    assert ro_caps["tool_count"] == 17',
        '    assert ro_caps["tool_count"] == 23',
        'ro_caps["tool_count"] == 23',
    )
    # test_consolidation_upgrade.py has 4 occurrences of == 18 for tool count
    p_cu = ROOT / "tests/test_consolidation_upgrade.py"
    cu_txt = p_cu.read_text(encoding="utf-8")
    cu_new = (
        cu_txt.replace("assert len(TOOL_DEFINITIONS) == 18", "assert len(TOOL_DEFINITIONS) == 25")
        .replace('assert sinfo["tool_count"] == 18', 'assert sinfo["tool_count"] == 25')
        .replace('assert len(list_resp["result"]["tools"]) == 18', 'assert len(list_resp["result"]["tools"]) == 25')
        .replace('assert len(list_r.json()["result"]["tools"]) == 18', 'assert len(list_r.json()["result"]["tools"]) == 25')
    )
    if cu_new != cu_txt:
        p_cu.write_text(cu_new, encoding="utf-8")
        print("  [patched] tests/test_consolidation_upgrade.py")
    else:
        print("  [already patched] tests/test_consolidation_upgrade.py")

    print("PGIS NMI integration complete!")


if __name__ == "__main__":
    main()
