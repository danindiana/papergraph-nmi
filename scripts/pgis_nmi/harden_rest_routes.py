#!/usr/bin/env python3
"""Harden /api/neural/* REST routes in pgis/_rest_routes.py with control-plane auth & G5 error sanitization."""
from pathlib import Path

p = Path("/home/jeb/programs/python_programs/paper_processor/pgis/_rest_routes.py")
txt = p.read_text(encoding="utf-8")
marker = '    @app.get("/api/neural/status")'
idx = txt.find(marker)
assert idx > 0, "marker not found"

hardened = '''    @app.get("/api/neural/status")
    async def api_neural_status(
        request: Request, include_telemetry: bool = True
    ) -> dict[str, Any]:
        verify_auth(request, config)
        ip = client_ip_fn(request)
        diag_auth = is_diagnostic_authorized(request, config)
        try:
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
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504, detail="Neural index status request timed out."
            ) from None
        except Exception as exc:
            logger.exception("REST /api/neural/status failed")
            raise HTTPException(
                status_code=500,
                detail=str(exc) if diag_auth else "Internal server error",
            ) from None

    @app.post("/api/neural/search")
    async def api_neural_search(request: Request) -> dict[str, Any]:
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
                        "neural_search",
                        body,
                        client_ip=ip,
                        diagnostic_authorized=diag_auth,
                    )
                ),
                timeout=30.0,
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504, detail="Neural search timed out."
            ) from None
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except Exception as exc:
            logger.exception("REST /api/neural/search failed")
            raise HTTPException(
                status_code=500,
                detail=str(exc) if diag_auth else "Internal server error",
            ) from None

    @app.post("/api/neural/cross-domain")
    async def api_neural_cross_domain(request: Request) -> dict[str, Any]:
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
                        "cross_domain_search",
                        body,
                        client_ip=ip,
                        diagnostic_authorized=diag_auth,
                    )
                ),
                timeout=30.0,
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504, detail="Cross-domain search timed out."
            ) from None
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except Exception as exc:
            logger.exception("REST /api/neural/cross-domain failed")
            raise HTTPException(
                status_code=500,
                detail=str(exc) if diag_auth else "Internal server error",
            ) from None

    @app.post("/api/neural/reindex")
    async def api_neural_reindex(request: Request) -> dict[str, Any]:
        """Control-plane authenticated asynchronous NMI corpus reindex trigger."""
        verify_control_auth(request, config)
        if config.readonly:
            raise HTTPException(
                status_code=403,
                detail="reindex_corpus is disabled because PGIS is running in read-only mode (PGIS_READONLY=1).",
            )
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
                        "reindex_corpus",
                        body,
                        client_ip=ip,
                        diagnostic_authorized=diag_auth,
                    )
                ),
                timeout=15.0,
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504, detail="Reindex request timed out."
            ) from None
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except Exception as exc:
            logger.exception("REST /api/neural/reindex failed")
            raise HTTPException(
                status_code=500,
                detail=str(exc) if diag_auth else "Internal server error",
            ) from None
'''
p.write_text(txt[:idx] + hardened, encoding="utf-8")
print("Hardened pgis/_rest_routes.py successfully!")
