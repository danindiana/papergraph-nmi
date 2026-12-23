"""Comprehensive unit & integration tests for the 7 Tenstorrent Grayskull NMI MCP tools."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pgis.config import PGISConfig
from pgis.mcp_schemas import (
    ALL_TOOL_NAMES,
    READONLY_TOOL_NAMES,
    TOOL_DEFINITIONS,
)
from pgis.mcp_server import MCPHandler
from pgis.nmi_store import ALL_NMI_SPACES, NMIStore
from pgis.retrieval import RetrievalService
from pgis.telemetry import TelemetryStore


class _FakeCoprocessor:
    """Deterministic unit-test coprocessor double returning unit-normalized semantic vectors."""

    base_url = "http://mock-grayskull:8889"

    def _vec(self, text: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(text.lower().strip())) % (2**32))
        v = rng.standard_normal(384).astype(np.float32)
        # Inject semantic anchor components so related queries align deterministically
        low = text.lower()
        if any(k in low for k in ("softmax", "boltzmann", "simplex", "partition", "entropy")):
            v[:8] += 6.0
        if any(k in low for k in ("fail", "diverge", "limit", "counterexample", "saddle")):
            v[8:16] += 6.0
        if any(k in low for k in ("probability_distribution", "simplex", "kl", "cross-entropy")):
            v[16:24] += 6.0
        v /= max(1e-9, float(np.linalg.norm(v)))
        return v

    def health(self, *, timeout: float = 3.0) -> dict[str, Any]:
        return {
            "reachable": True,
            "status": "ok",
            "model": "bge-small-en-v1.5",
            "precision_profile": "bfp8_hifi2",
            "embedding_dim": 384,
            "cards": ["Grayskull e150 (dev0)", "Grayskull e75 (dev1)"],
        }

    def telemetry(self, *, timeout: float = 4.0) -> dict[str, Any]:
        return {
            "reachable": True,
            "status": "ok",
            "model": "bge-small-en-v1.5",
            "combined_card_power_w": 92.5,
            "cards": [
                {"device_id": 0, "board": "Grayskull e150", "power_w": 56.5, "temp_c": 34.0},
                {"device_id": 1, "board": "Grayskull e75", "power_w": 36.0, "temp_c": 46.0},
            ],
        }

    def embed(self, texts: list[str], *, seq_len: int = 128, prefix: str = "", dtype: str = "f32", timeout: float | None = None):
        mat = np.stack([self._vec(t) for t in texts], axis=0)
        if dtype == "f16":
            mat = mat.astype(np.float16)
        return mat, {"model": "bge-small-en-v1.5", "precision_profile": "bfp8_hifi2", "wall_ms": 3.5, "e150_chunks": 1, "e75_chunks": 1}

    def embed_query(self, query: str, *, seq_len: int = 128, is_bge_query: bool = True):
        return self._vec(query), {"model": "bge-small-en-v1.5", "precision_profile": "bfp8_hifi2", "wall_ms": 3.2}

    def project(self, vectors: np.ndarray, proj_matrix: np.ndarray, *, l2_normalize: bool = True, timeout: float | None = None):
        out = vectors.astype(np.float32) @ proj_matrix.astype(np.float32)
        if l2_normalize:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.maximum(norms, 1e-9)
        return out, 0.8


def _populate_synthetic_nmi(index_dir: Path, coproc: _FakeCoprocessor) -> NMIStore:
    store = NMIStore(index_dir)
    manifest: dict[str, Any] = {
        "model": "bge-small-en-v1.5",
        "precision_profile": "bfp8_hifi2",
        "dim": 384,
        "spaces": {},
    }

    # Populate all 7 spaces + aux slabs
    abs_rows = [
        ("abs:p1", "p1", "", "research_article", "Softmax & Boltzmann Duality", "Partition-sum normalization links logits to statistical mechanics.", json.dumps({"arxiv_id": "2501.0001"})),
        ("abs:p2", "p2", "", "research_article", "Saddle Point Divergence", "Gradient descent fails to converge on sharp non-convex saddles.", json.dumps({})),
    ]
    abs_v, _ = coproc.embed(["softmax boltzmann partition simplex", "gradient descent fail diverge saddle"], dtype="f16")
    manifest["spaces"]["abstracts"] = store.write_space_atomic("abstracts", abs_v, abs_rows)

    pas_rows = [
        ("pas:p1:0", "p1", "", "theory", "Softmax & Boltzmann Duality", "Exponential family simplex mapping preserves translation invariance.", json.dumps({"section": "theory"})),
    ]
    pas_v, _ = coproc.embed(["softmax exponential simplex partition"], dtype="f16")
    manifest["spaces"]["passages"] = store.write_space_atomic("passages", pas_v, pas_rows)

    mech_rows = [
        ("mech_softmax", "", "mech_softmax", "machine_learning", "Softmax Normalization", "Maps logits onto probability simplex.", json.dumps({"domains": ["machine_learning"], "inputs": ["real_vector z"], "outputs": ["probability_distribution simplex"], "invariants": ["unit sum", "translation invariance"], "equations": ["p_i = exp(z_i/T)/sum_j exp(z_j/T)"]})),
        ("mech_boltzmann", "", "mech_boltzmann", "statistical_physics", "Boltzmann Equilibrium", "Weights microstates by exp(-E/kT)/Z.", json.dumps({"domains": ["statistical_physics"], "inputs": ["energy_spectrum E"], "outputs": ["probability_distribution simplex"], "invariants": ["unit sum", "energy shift invariance"], "equations": ["P_i = exp(-E_i/kT)/Z"]})),
        ("mech_kl", "", "mech_kl", "information_theory", "KL Divergence Loss", "Measures divergence between probability distributions on simplex.", json.dumps({"domains": ["information_theory"], "inputs": ["probability_distribution simplex"], "outputs": ["nonnegative_scalar"], "invariants": ["Gibbs inequality"], "equations": ["D_KL(p||q) = sum p_i log(p_i/q_i)"]})),
    ]
    mv, _ = coproc.embed([
        "softmax normalization simplex partition",
        "boltzmann equilibrium partition entropy simplex",
        "kl divergence probability_distribution simplex cross-entropy",
    ], dtype="f16")
    manifest["spaces"]["mechanisms"] = store.write_space_atomic("mechanisms", mv, mech_rows)
    manifest["spaces"]["nmi_analogies"] = store.write_space_atomic("nmi_analogies", mv, [
        (r[0], r[1], r[2], r[3], r[4], r[5], json.dumps({**json.loads(r[6]), "node_kind": "FormalMechanism"}))
        for r in mech_rows
    ])

    in_v, _ = coproc.embed(["real vector logits", "energy spectrum", "probability_distribution simplex kl"], dtype="f16")
    out_v, _ = coproc.embed(["probability_distribution simplex", "probability_distribution simplex", "scalar divergence"], dtype="f16")
    manifest["spaces"]["mech_inputs"] = store.write_space_atomic("mech_inputs", in_v, mech_rows)
    manifest["spaces"]["mech_outputs"] = store.write_space_atomic("mech_outputs", out_v, mech_rows)

    eq_v, _ = coproc.embed(["exp(z_i/T)/sum exp(z_j/T) softmax partition"], dtype="f16")
    manifest["spaces"]["equations"] = store.write_space_atomic("equations", eq_v, [
        ("eq1", "p1", "mech_softmax", "mathematics", "Softmax Eq", "exp(z_i/T)/SUM_j", json.dumps({"raw_latex": "p_i = \\exp(z_i/T)/Z"})),
    ])

    gr_v, _ = coproc.embed(["softmax MATHEMATICALLY_EQUIVALENT_TO boltzmann"], dtype="f16")
    manifest["spaces"]["graph_relations"] = store.write_space_atomic("graph_relations", gr_v, [
        ("rel1", "p1", "mech_softmax", "MATHEMATICALLY_EQUIVALENT_TO", "Softmax equiv Boltzmann", "z_i = -E_i", json.dumps({"rel_type": "MATHEMATICALLY_EQUIVALENT_TO"})),
    ])

    ce_v, _ = coproc.embed(["gradient descent fails to converge saddle limit", "counterexample heavy tailed noise diverge"], dtype="f16")
    manifest["spaces"]["counterevidence"] = store.write_space_atomic("counterevidence", ce_v, [
        ("ce1", "p2", "", "limitation_or_failure_mode", "Gradient Descent (limitation_or_failure_mode)", "Fails to converge when lr > 2/L.", json.dumps({"predicate": "limitation_or_failure_mode", "subject": "Gradient Descent", "object_outcome": "Fails to converge when lr > 2/L"})),
        ("ce2", "p2", "", "counterexample_or_impossibility", "SGD (counterexample_or_impossibility)", "Diverges under heavy-tailed noise.", json.dumps({"predicate": "counterexample_or_impossibility", "subject": "SGD", "object_outcome": "Diverges under heavy-tailed noise"})),
    ])

    store.save_debias_projection(np.eye(384, dtype=np.float32))
    store.write_manifest(manifest)
    return store


def test_nmi_schema_registration_and_readonly_gating() -> None:
    expected_new = {
        "neural_search",
        "mechanism_similarity",
        "cross_domain_search",
        "counterevidence_search",
        "composition_candidates",
        "neural_index_status",
        "reindex_corpus",
        "mine_novel_analogies",
        "verify_novel_bridges",
        "mathematical_atlas",
    }
    assert expected_new.issubset(set(ALL_TOOL_NAMES))
    assert len(TOOL_DEFINITIONS) == 28
    assert len(READONLY_TOOL_NAMES) == 26
    assert "reindex_corpus" not in READONLY_TOOL_NAMES
    for ro_tool in expected_new - {"reindex_corpus"}:
        assert ro_tool in READONLY_TOOL_NAMES


def test_all_seven_nmi_tools_end_to_end(tmp_path: Path) -> None:
    # Minimal empty papers.db and consolidation.db
    pdb = tmp_path / "papers.db"
    cdb = tmp_path / "consolidation.db"
    sqlite3.connect(pdb).close()
    sqlite3.connect(cdb).close()

    idx_dir = tmp_path / "nmi_index"
    coproc = _FakeCoprocessor()
    _populate_synthetic_nmi(idx_dir, coproc)

    cfg = PGISConfig(
        api_token="test_token_123456789012345678901234",
        db_path=pdb,
        consolidation_db_path=cdb,
        nmi_index_dir=idx_dir,
        nmi_coprocessor_url="http://mock-grayskull:8889",
    )
    retrieval = RetrievalService(cfg)
    retrieval.nmi_coprocessor = coproc  # type: ignore[assignment]
    retrieval.nmi_indexer.coproc = coproc  # type: ignore[assignment]
    telemetry = TelemetryStore()
    handler = MCPHandler(retrieval, telemetry, readonly=False)

    # 1. neural_index_status
    st = handler.dispatch_tool("neural_index_status", {"include_telemetry": True})
    assert st["available"] is True
    assert st["total_vectors"] > 0
    for sp in ALL_NMI_SPACES:
        assert st["spaces"][sp]["indexed"] is True
    assert st["coprocessor_telemetry"]["combined_card_power_w"] == 92.5

    # 2. neural_search
    ns = handler.dispatch_tool("neural_search", {"query": "softmax boltzmann partition", "space": "all", "limit": 5, "hybrid": False})
    assert ns["available"] is True
    assert ns["count"] >= 1

    # 3. mechanism_similarity
    ms = handler.dispatch_tool("mechanism_similarity", {"mechanism_or_query": "softmax simplex partition", "limit": 5})
    assert ms["available"] is True
    assert ms["count"] >= 1
    assert any(m["mechanism_id"] == "mech_boltzmann" for m in ms["analogous_mechanisms"])

    # 4. cross_domain_search (exclude machine_learning -> must surface statistical_physics!)
    xd = handler.dispatch_tool("cross_domain_search", {"query_or_mechanism": "softmax simplex partition", "source_domain": "machine_learning", "limit": 5})
    assert xd["available"] is True
    assert xd["count"] >= 1
    assert any(a["primary_discipline"] == "statistical_physics" for a in xd["cross_domain_analogies"])
    assert all("machine_learning" not in a["novel_target_domains"] for a in xd["cross_domain_analogies"])

    # 5. counterevidence_search
    ce = handler.dispatch_tool("counterevidence_search", {"claim_or_topic": "gradient descent convergence failure saddle", "limit": 5, "hybrid": False})
    assert ce["available"] is True
    assert ce["count"] >= 1
    assert ce["counterevidence"][0]["predicate"] in ("limitation_or_failure_mode", "counterexample_or_impossibility")

    # 6. composition_candidates
    cc = handler.dispatch_tool("composition_candidates", {"mechanism_or_goal": "probability_distribution simplex", "direction": "downstream", "limit": 5})
    assert cc["available"] is True
    assert cc["count"] >= 1

    # 7. reindex_corpus readonly enforcement
    ro_handler = MCPHandler(retrieval, telemetry, readonly=True)
    with pytest.raises(PermissionError):
        ro_handler.dispatch_tool("reindex_corpus", {})

    # 8. JSON-RPC tools/list exposes all 28 tools (26 readonly)
    rpc_list, _ = handler.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        session_id=None,
        client_ip="127.0.0.1",
    )
    assert len(rpc_list["result"]["tools"]) == 28
    ro_list, _ = ro_handler.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        session_id=None,
        client_ip="127.0.0.1",
    )
    assert len(ro_list["result"]["tools"]) == 26

    # 9. mine_novel_analogies (all-pairs cross-domain discovery + caching)
    mined = handler.dispatch_tool("mine_novel_analogies", {"limit": 10, "min_score": -1.0, "refresh": True})
    assert mined["available"] is True
    assert mined["mechanisms_swept"] >= 2
    assert mined["count"] >= 1
    assert any(
        {b["mechanism_a"]["mechanism_id"], b["mechanism_b"]["mechanism_id"]} == {"mech_softmax", "mech_boltzmann"}
        for b in mined["novel_bridges"]
    )
    # Second call hits persistent novel_analogies.json cache
    mined_cached = handler.dispatch_tool("mine_novel_analogies", {"limit": 10, "min_score": -1.0, "refresh": False})
    assert mined_cached["cached_mining_queue"] is True
    assert mined_cached["count"] == mined["count"]

    # 10. verify_novel_bridges (Autonomous Discovery Dossier)
    dossier = handler.dispatch_tool("verify_novel_bridges", {"limit": 5, "min_score": -1.0, "refresh": True})
    assert dossier["available"] is True
    assert dossier["count"] >= 1
    e0 = dossier["dossier_entries"][0]
    assert "symbolic_disposition" in e0 and "falsifiable_hypothesis" in e0
    assert (idx_dir / "discovery_dossier.json").is_file()

    # 11. mathematical_atlas (returns graceful unavailable on <4 mechs; tested with >=4 mechs below)
    atlas_small = handler.dispatch_tool("mathematical_atlas", {"num_clusters": 4, "min_disciplines": 1})
    assert atlas_small["available"] is False

    retrieval.shutdown()


def test_mathematical_atlas_clustering_and_xss_safe_html(tmp_path: Path) -> None:
    """Verify deterministic spherical K-means++ atlas, 2D projection, and XSS-safe HTML export."""
    pdb = tmp_path / "p_atlas.db"
    cdb = tmp_path / "c_atlas.db"
    sqlite3.connect(pdb).close()
    sqlite3.connect(cdb).close()

    idx_dir = tmp_path / "nmi_atlas"
    coproc = _FakeCoprocessor()
    store = _populate_synthetic_nmi(idx_dir, coproc)

    # Populate 6 FormalMechanisms across 4 disciplines including an XSS payload in a title!
    cards = [
        ("m1", "machine_learning", "Softmax </script><script>alert(1)</script>", "exponential simplex normalization"),
        ("m2", "statistical_physics", "Boltzmann Distribution", "exponential partition function simplex"),
        ("m3", "control_theory", "Kalman Filter", "linear gaussian state estimation covariance"),
        ("m4", "cognitive_neuroscience", "Bayesian Predictive Coding", "gaussian state estimation precision"),
        ("m5", "graph_theory", "Graph Laplacian Diffusion", "spectral heat flow eigenvectors"),
        ("m6", "fluid_mechanics", "Heat Equation Advection", "spectral diffusion laplacian operator"),
    ]
    vecs, _ = coproc.embed([c[3] for c in cards], dtype="f16")
    rows = [
        (mid, "", mid, disc, title, snip, json.dumps({"node_kind": "FormalMechanism", "domains": [disc], "equations": ["y = f(x)"], "invariants": ["conservation"]}))
        for mid, disc, title, snip in cards
    ]
    meta = store.write_space_atomic("nmi_analogies", vecs, rows)
    man = store.read_manifest()
    man["spaces"]["nmi_analogies"] = meta
    store.write_manifest(man)

    cfg = PGISConfig(
        api_token="test_token_123456789012345678901234",
        db_path=pdb,
        consolidation_db_path=cdb,
        nmi_index_dir=idx_dir,
        nmi_coprocessor_url="http://mock-grayskull:8889",
    )
    ret = RetrievalService(cfg)
    ret.nmi_coprocessor = coproc  # type: ignore[assignment]
    handler = MCPHandler(ret, TelemetryStore(), readonly=False)

    atlas = handler.dispatch_tool(
        "mathematical_atlas",
        {"num_clusters": 4, "min_disciplines": 1, "refresh": True, "export_html": True},
    )
    assert atlas["available"] is True
    assert atlas["mechanisms_mapped"] == 6
    assert atlas["count"] >= 1
    assert atlas["html_exported"] is True
    assert atlas["html_filename"] == "mathematical_atlas.html"
    assert "html_export_path" not in atlas  # G5: never disclose server mount paths
    html_p = idx_dir / "mathematical_atlas.html"
    assert html_p.is_file()
    html_txt = html_p.read_text(encoding="utf-8")
    assert "Content-Security-Policy" in html_txt
    assert "<script>alert(1)</script>" not in html_txt
    assert "&lt;/script&gt;" in html_txt

    # PGIS_READONLY=1 must skip writing HTML/JSON artifacts on disk
    ro_cfg = PGISConfig(
        api_token="test_token_123456789012345678901234",
        db_path=pdb,
        consolidation_db_path=cdb,
        nmi_index_dir=idx_dir,
        nmi_coprocessor_url="http://mock-grayskull:8889",
        readonly=True,
    )
    ro_ret = RetrievalService(ro_cfg)
    ro_ret.nmi_coprocessor = coproc  # type: ignore[assignment]
    ro_atlas, _ = ro_ret.mathematical_atlas(num_clusters=4, min_disciplines=1, refresh=True, export_html=True)
    assert ro_atlas["html_exported"] is False
    assert ro_atlas["html_export_skipped_readonly"] is True
    ro_ret.shutdown()

    ret.shutdown()


def test_nmi_adversarial_edge_cases_and_degradation(tmp_path: Path) -> None:
    """Adversarial tests: NaN query, truncated mmap, offline coprocessor, stale job, parsed-list cards."""
    from pgis.nmi_indexer import (
        _build_domain_stripped_mechanism_card,
        _compute_orthogonal_domain_debias_matrix,
    )

    # 1. Parsed lists vs *_json in _build_domain_stripped_mechanism_card
    card_parsed = _build_domain_stripped_mechanism_card(
        {
            "name": "Softmax Normalization",
            "description": "Maps logits onto simplex in machine learning",
            "input_types": ["real_vector z"],
            "output_types": ["probability_distribution p"],
            "equations": ["p_i = exp(z_i/T)/sum_j exp(z_j/T)"],
            "invariants": ["unit sum"],
        }
    )
    assert "real_vector z" in card_parsed
    assert "unit sum" in card_parsed
    assert "machine learning" not in card_parsed.lower()

    # 2. Empty/tiny matrix in _compute_orthogonal_domain_debias_matrix
    mu, P = _compute_orthogonal_domain_debias_matrix(np.zeros((0, 384), dtype=np.float32), [])
    assert mu.shape == (384,) and P.shape == (384, 384)

    # 3. NaN query vector & truncated mmap slab in NMIStore
    idx_dir = tmp_path / "nmi_idx"
    coproc = _FakeCoprocessor()
    store = _populate_synthetic_nmi(idx_dir, coproc)
    nan_q = np.full(384, np.nan, dtype=np.float32)
    assert store.search_space("abstracts", nan_q, limit=5) == []
    # Path traversal space rejected
    assert store.get_space("../../etc/passwd") is None
    assert store.search_space("../../etc/passwd", np.ones(384, dtype=np.float32)) == []

    # Truncate abstracts vector slab to 1 row (< manifest count=2) -> must clamp safely without raising
    vp = store.vec_path("abstracts")
    vp.write_bytes(vp.read_bytes()[: 384 * 2])
    store._handles.clear()
    h = store.get_space("abstracts")
    assert h is not None and h.count == 1
    assert len(store.search_space("abstracts", np.ones(384, dtype=np.float32), limit=5)) == 1

    # 4. Offline coprocessor graceful degradation + stale running job recovery
    pdb = tmp_path / "papers.db"
    cdb = tmp_path / "consolidation.db"
    sqlite3.connect(pdb).close()
    sqlite3.connect(cdb).close()

    class _DeadCoproc:
        base_url = "http://127.0.0.1:1"
        def health(self, *, timeout: float = 3.0):
            return {"reachable": False, "status": "unreachable", "error": "connection refused"}
        def telemetry(self, *, timeout: float = 4.0):
            return {"reachable": False, "status": "unreachable", "error": "connection refused"}
        def embed_query(self, *a, **kw):
            raise RuntimeError("connection refused")

    store.write_job_status({"job_id": "stale_1", "state": "running"})
    cfg = PGISConfig(
        api_token="test_token_123456789012345678901234",
        db_path=pdb,
        consolidation_db_path=cdb,
        nmi_index_dir=idx_dir,
        nmi_coprocessor_url="http://127.0.0.1:1",
    )
    ret = RetrievalService(cfg)
    ret.nmi_coprocessor = _DeadCoproc()  # type: ignore[assignment]
    ret.nmi_indexer.coproc = _DeadCoproc()  # type: ignore[assignment]
    handler = MCPHandler(ret, TelemetryStore(), readonly=False)

    st = handler.dispatch_tool("neural_index_status", {"include_telemetry": True})
    assert st["reindex_job"]["state"] == "interrupted"
    assert st["reindex_job"]["stale_job_recovered"] is True
    assert st["coprocessor_telemetry"]["reachable"] is False

    for tool, args in [
        ("neural_search", {"query": "softmax", "space": "abstracts"}),
        ("mechanism_similarity", {"mechanism_or_query": "unindexed_query_xyz"}),
        ("cross_domain_search", {"query_or_mechanism": "unindexed_query_xyz"}),
        ("counterevidence_search", {"claim_or_topic": "gradient descent"}),
        ("composition_candidates", {"mechanism_or_goal": "unindexed_query_xyz"}),
    ]:
        res = handler.dispatch_tool(tool, args)
        assert res["available"] is False and res["degraded"] is True

    # Watchdog must flag critical coprocessor outage + stale job warning
    wd = st["watchdog"]
    assert wd["overall_status"] == "critical"
    codes = {a["code"] for a in wd["alerts"]}
    assert "COPROCESSOR_UNREACHABLE" in codes
    assert "REINDEX_STALE_INTERRUPTED" in codes

    ret.shutdown()


def test_nmi_atomic_delta_append_and_watchdog_alerts(tmp_path: Path) -> None:
    """Verify atomic delta append deduplication, manifest backup, and PCIe AER / thermal watchdog alerts."""
    idx_dir = tmp_path / "nmi_delta"
    coproc = _FakeCoprocessor()
    store = _populate_synthetic_nmi(idx_dir, coproc)
    assert len(store.existing_item_ids("abstracts")) == 2

    # Append 1 duplicate + 1 genuinely new abstract atomically
    new_vecs, _ = coproc.embed(["dup", "quantum entanglement entropy"], dtype="f16")
    new_rows = [
        ("abs:p1", "p1", "", "research_article", "Duplicate Title", "Should be deduplicated.", "{}"),
        ("abs:p3", "p3", "", "research_article", "Quantum Entanglement Entropy", "Area law entanglement scaling.", "{}"),
    ]
    res = store.append_space_atomic("abstracts", new_vecs, new_rows)
    assert res["count"] == 3
    assert res["delta_added"] == 1
    assert "abs:p3" in store.existing_item_ids("abstracts")

    # Manifest snapshot written on update
    manifest = store.read_manifest()
    manifest["spaces"]["abstracts"] = res
    store.write_manifest(manifest)
    assert store.manifest_prev_path().exists()

    # Dim mismatch & non-finite delta vectors must fail loudly without corrupting existing slab
    with pytest.raises(ValueError):
        store.append_space_atomic("abstracts", np.zeros((1, 768), dtype=np.float16), [("abs:bad", "bad", "", "", "", "", "{}")])
    with pytest.raises(ValueError):
        store.append_space_atomic("abstracts", np.full((1, 384), np.nan, dtype=np.float16), [("abs:nan", "nan", "", "", "", "", "{}")])
    assert store.get_space("abstracts").count == 3  # type: ignore[union-attr]

    # Malformed non-dict novel_analogies.json handled cleanly
    store.novel_analogies_path().write_text("[1, 2, 3]", encoding="utf-8")
    assert store.read_novel_analogies() is None

    # Symbolic edge exclusion & refresh throttle in mine_novel_analogies
    pdb = tmp_path / "p_edge.db"
    cdb = tmp_path / "c_edge.db"
    sqlite3.connect(pdb).close()
    conn = sqlite3.connect(cdb)
    conn.execute(
        "CREATE TABLE scientific_relationships (source_id TEXT, target_id TEXT, lifecycle_state TEXT)"
    )
    conn.execute(
        "CREATE TABLE formal_mechanisms (mechanism_id TEXT, source_entities_json TEXT, source_passages_json TEXT, lifecycle_state TEXT)"
    )
    # Link mech_softmax <-> mech_boltzmann symbolically -> must be excluded from novel bridges!
    conn.execute(
        "INSERT INTO scientific_relationships VALUES ('mech_softmax', 'mech_boltzmann', 'current')"
    )
    conn.commit()
    conn.close()

    cfg = PGISConfig(
        api_token="test_token_123456789012345678901234",
        db_path=pdb,
        consolidation_db_path=cdb,
        nmi_index_dir=idx_dir,
        nmi_coprocessor_url="http://mock-grayskull:8889",
    )
    ret = RetrievalService(cfg)
    ret.nmi_coprocessor = coproc  # type: ignore[assignment]
    res1, _ = ret.mine_novel_analogies(limit=10, min_score=-1.0, refresh=True)
    assert res1["available"] is True
    assert not any(
        {b["mechanism_a"]["mechanism_id"], b["mechanism_b"]["mechanism_id"]} == {"mech_softmax", "mech_boltzmann"}
        for b in res1["novel_bridges"]
    )
    # Immediate second refresh=True must be throttled by 10s cooldown
    res2, cached2 = ret.mine_novel_analogies(limit=10, min_score=-1.0, refresh=True)
    assert cached2 is True and res2["refresh_throttled"] is True
    ret.shutdown()

    # Watchdog PCIe AER + thermal critical alert checks
    wd = RetrievalService._evaluate_nmi_watchdog(
        spaces_summary={sp: {"indexed": sp != "equations"} for sp in ALL_NMI_SPACES},
        corpus_papers=10000,
        indexed_abstracts=6000,
        coverage_pct=60.0,
        job_status={"state": "completed"},
        telemetry={
            "reachable": True,
            "combined_card_power_w": 115.0,
            "cards": [
                {"device_id": 0, "board": "Grayskull e150", "temp_c": 88.2, "aer_total": 2},
                {"device_id": 1, "board": "Grayskull e75", "temp_c": 77.5, "aer_total": 0},
            ],
        },
    )
    assert wd["overall_status"] == "critical"
    codes = {a["code"] for a in wd["alerts"]}
    assert {"SPACES_MISSING", "INDEX_DRIFT", "PCIE_AER_NONZERO", "CARD_TEMP_CRITICAL", "CARD_TEMP_HIGH"} <= codes
