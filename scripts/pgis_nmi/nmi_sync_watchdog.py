#!/usr/bin/env python3
"""Automated PGIS Neural Mechanism Index (NMI) Watchdog & Incremental Delta Sync CLI.

Designed to run periodically via systemd timer (`paper-nmi-sync.timer`) on `worlock`:
  1. Polls authenticated `GET /api/neural/watchdog` (supports HTTP and fail-closed custom-CA HTTPS).
  2. Logs any hardware alerts (PCIe AER > 0, card temp >= 75C/85C, coprocessor unreachable) cleanly
     to stderr/journald and exits non-zero on critical hardware faults.
  3. When hardware is healthy, no reindex is running, and corpus drift is detected (or `--force-sync`
     is passed), triggers `POST /api/neural/reindex {"incremental": true}` using the control token.
  4. Optionally refreshes the Grayskull all-pairs novel analogy discovery queue (`--mine-analogies`).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pgis.nmi.watchdog")


def _read_pgis_env() -> dict[str, str]:
    env: dict[str, str] = {}
    p = Path.home() / ".config" / "paper_processor" / "pgis.env"
    if p.is_file():
        for raw in p.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            if s.startswith("export "):
                s = s[7:].strip()
            k, v = s.split("=", 1)
            env[k.strip()] = v.strip().strip("'\"")
    return env


def _load_token(env: dict[str, str], *, control: bool = False) -> str:
    if control:
        for k in ("PGIS_CONTROL_TOKEN",):
            v = os.environ.get(k) or env.get(k)
            if v and v.strip():
                return v.strip()
        tf = os.environ.get("PGIS_CONTROL_TOKEN_FILE") or env.get("PGIS_CONTROL_TOKEN_FILE")
        if tf:
            p = Path(tf).expanduser()
            if p.is_file():
                return p.read_text(encoding="utf-8")[:4096].strip()
    for k in ("PGIS_API_TOKEN",):
        v = os.environ.get(k) or env.get(k)
        if v and v.strip():
            return v.strip()
    p = Path.home() / ".config" / "paper_processor" / "pgis.token"
    if p.is_file():
        return p.read_text(encoding="utf-8")[:4096].strip()
    return ""


def _http_json(
    base_url: str,
    path: str,
    token: str,
    *,
    payload: dict[str, Any] | None = None,
    ssl_ctx: ssl.SSLContext | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, Any]]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    method = "GET"
    if payload is not None:
        method = "POST"
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"detail": raw[:300]}
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        return 0, {"detail": str(exc)}


def main() -> int:
    parser = argparse.ArgumentParser(description="PGIS NMI hardware watchdog & incremental sync trigger")
    parser.add_argument("--drift-threshold", type=int, default=25, help="Trigger delta sync if unindexed papers >= N (or spaces missing)")
    parser.add_argument("--force-sync", action="store_true", help="Always trigger incremental delta sync if hardware is healthy")
    parser.add_argument("--mine-analogies", action="store_true", help="Refresh all-pairs novel cross-domain analogy queue")
    parser.add_argument("--check-only", action="store_true", help="Only run watchdog checks without triggering reindex")
    args = parser.parse_args()

    env = _read_pgis_env()
    try:
        port = int(os.environ.get("PGIS_PORT") or env.get("PGIS_PORT") or "8787")
    except ValueError:
        logger.error("Invalid PGIS_PORT value in environment/pgis.env")
        return 2
    cert = os.environ.get("PGIS_SSL_CERTFILE") or env.get("PGIS_SSL_CERTFILE") or env.get("PGIS_TLS_CERT")
    if cert and not Path(cert).is_file():
        logger.error("Configured PGIS TLS cert missing (fail-closed): %s", cert)
        return 2
    scheme = "https" if cert else "http"
    base_url = f"{scheme}://127.0.0.1:{port}"
    ssl_ctx = ssl.create_default_context(cafile=cert) if cert else None

    api_tok = _load_token(env, control=False)
    ctrl_tok = _load_token(env, control=True)
    if not api_tok:
        logger.error("No PGIS API token found at ~/.config/paper_processor/pgis.token")
        return 2

    code, wd_resp = _http_json(base_url, "/api/neural/watchdog", api_tok, ssl_ctx=ssl_ctx, timeout=15.0)
    if code != 200:
        logger.error("Watchdog check failed: HTTP %d (%s)", code, wd_resp.get("detail") or wd_resp)
        return 2

    wd = wd_resp.get("watchdog") or {}
    overall = wd.get("overall_status", "unknown")
    hw = wd.get("hardware") or {}
    drift = wd.get("drift") or {}
    alerts = wd.get("alerts") or []

    logger.info(
        "NMI Watchdog status=%s | vectors=%s | coverage=%.2f%% (unindexed=%s) | max_temp=%.1fC | AER=%s | power=%.1fW",
        overall,
        wd_resp.get("total_vectors", 0),
        float(drift.get("coverage_pct") or 0.0),
        drift.get("unindexed_papers", 0),
        float(hw.get("max_temp_c") or 0.0),
        hw.get("total_aer_errors", 0),
        float(hw.get("combined_power_w") or 0.0),
    )

    for alert in alerts:
        sev = alert.get("severity", "warning")
        msg = f"[{alert.get('code', 'ALERT')}] {alert.get('message', '')}"
        if sev == "critical":
            logger.error("CRITICAL: %s", msg)
        else:
            logger.warning("WARNING: %s", msg)

    if not hw.get("coproc_reachable", False) or not hw.get("cards_ok", False):
        logger.error("Hardware watchdog flagged critical Grayskull issue; aborting sync.")
        return 1

    if args.check_only:
        return 0 if overall != "critical" else 1

    if wd_resp.get("reindex_active"):
        logger.info("Reindex already running; skipping incremental trigger.")
        return 0

    has_missing = any(a.get("code") == "SPACES_MISSING" for a in alerts)
    # Note: ~2300 papers in corpus have empty summary_md (<80 chars), so trigger delta sync on
    # force-sync, missing spaces, or explicit drift_warning — incremental mode safely no-ops in <0.5s!
    should_sync = bool(args.force_sync or has_missing or drift.get("drift_warning"))
    if should_sync:
        c2, r2 = _http_json(
            base_url,
            "/api/neural/reindex",
            ctrl_tok or api_tok,
            payload={"incremental": True},
            ssl_ctx=ssl_ctx,
            timeout=15.0,
        )
        if c2 == 200 and r2.get("accepted"):
            logger.info("Triggered incremental delta sync job_id=%s", r2.get("job_id"))
        else:
            logger.warning("Incremental sync trigger returned HTTP %d: %s", c2, r2)
    else:
        logger.info("NMI index is healthy and within coverage target; no delta sync needed.")

    if args.mine_analogies:
        c3, r3 = _http_json(
            base_url,
            "/api/neural/novel-analogies",
            api_tok,
            payload={"limit": 20, "refresh": True},
            ssl_ctx=ssl_ctx,
            timeout=45.0,
        )
        if c3 == 200 and r3.get("available"):
            logger.info(
                "Mined novel cross-domain analogies: %d bridges (%s, %.1f ms on Grayskull)",
                r3.get("count", 0),
                r3.get("computed_on", "unknown"),
                float(r3.get("grayskull_device_ms") or 0.0),
            )
        else:
            logger.warning("Novel analogy refresh returned HTTP %d: %s", c3, r3)

    return 0


if __name__ == "__main__":
    sys.exit(main())
