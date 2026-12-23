//! Neural NMI tab — Tenstorrent Grayskull (e150 + e75) Coprocessor telemetry,
//! 7-space persistent index monitor, live MCP neural discovery bench, and
//! asynchronous corpus reindex control.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::time::Instant;

use crate::intelligence::load_pgis_token;
use crate::App;

#[derive(Clone, Debug, Default)]
pub struct GrayskullCardInfo {
    pub device_id: u64,
    pub board: String,
    pub grid: String,
    pub temp_c: f64,
    pub power_w: f64,
    pub aiclk_mhz: f64,
    pub aer_total: u64,
}

#[derive(Clone, Debug, Default)]
pub struct SpaceIndexInfo {
    pub name: String,
    pub indexed: bool,
    pub count: u64,
    pub disk_mb: f64,
    pub pass_per_sec: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NmiQueryMode {
    NeuralSearch,
    MechanismSimilarity,
    CrossDomain,
    Counterevidence,
    Composition,
    Equations,
}

impl NmiQueryMode {
    pub const ALL: [NmiQueryMode; 6] = [
        NmiQueryMode::NeuralSearch,
        NmiQueryMode::MechanismSimilarity,
        NmiQueryMode::CrossDomain,
        NmiQueryMode::Counterevidence,
        NmiQueryMode::Composition,
        NmiQueryMode::Equations,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::NeuralSearch => "neural_search",
            Self::MechanismSimilarity => "mechanism_similarity",
            Self::CrossDomain => "cross_domain_search",
            Self::Counterevidence => "counterevidence_search",
            Self::Composition => "composition_candidates",
            Self::Equations => "equations",
        }
    }

    pub fn default_query(self) -> &'static str {
        match self {
            Self::NeuralSearch => "exponential family partition function free energy",
            Self::MechanismSimilarity => "Softmax",
            Self::CrossDomain => "Variational Free Energy",
            Self::Counterevidence => "gradient descent fails to converge on non-convex saddles",
            Self::Composition => "Softmax",
            Self::Equations => "exp(-E_i / (k_B T)) partition function",
        }
    }

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|&m| m == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }
}

pub struct NeuralNmiState {
    pub available: bool,
    pub coproc_reachable: bool,
    pub coproc_url: String,
    pub model: String,
    pub precision_profile: String,
    pub embedding_dim: u64,
    pub domain_debiasing_ready: bool,
    pub total_vectors: u64,
    pub total_disk_mb: f64,
    pub corpus_papers_total: u64,
    pub abstract_coverage_pct: f64,
    pub last_indexed_at: String,
    pub last_run_wall_s: f64,
    pub last_run_pps: f64,
    pub last_run_energy_wh: f64,
    pub combined_card_power_w: f64,
    pub queue_depth: u64,
    pub total_embedded_passages: u64,
    pub e150_passages: u64,
    pub e75_passages: u64,
    pub cards: Vec<GrayskullCardInfo>,
    pub spaces: Vec<SpaceIndexInfo>,
    pub reindex_active: bool,
    pub reindex_state: String,
    pub reindex_job_id: String,
    pub reindex_active_space: String,
    pub reindex_done: u64,
    pub reindex_total: u64,
    pub reindex_pps: f64,
    pub reindex_error: Option<String>,
    pub mode: NmiQueryMode,
    pub query_input: String,
    pub source_domain_input: String,
    pub editing_query: bool,
    pub query_result_lines: Vec<String>,
    pub query_latency_note: String,
    pub result_scroll: usize,
    pub probe_error: Option<String>,
    pub last_checked: Option<Instant>,
}

impl Default for NeuralNmiState {
    fn default() -> Self {
        Self {
            available: false,
            coproc_reachable: false,
            coproc_url: "http://192.168.1.204:8889".into(),
            model: "bge-small-en-v1.5".into(),
            precision_profile: "bfp8_hifi2".into(),
            embedding_dim: 384,
            domain_debiasing_ready: false,
            total_vectors: 0,
            total_disk_mb: 0.0,
            corpus_papers_total: 0,
            abstract_coverage_pct: 0.0,
            last_indexed_at: String::new(),
            last_run_wall_s: 0.0,
            last_run_pps: 0.0,
            last_run_energy_wh: 0.0,
            combined_card_power_w: 0.0,
            queue_depth: 0,
            total_embedded_passages: 0,
            e150_passages: 0,
            e75_passages: 0,
            cards: Vec::new(),
            spaces: Vec::new(),
            reindex_active: false,
            reindex_state: "idle".into(),
            reindex_job_id: String::new(),
            reindex_active_space: String::new(),
            reindex_done: 0,
            reindex_total: 0,
            reindex_pps: 0.0,
            reindex_error: None,
            mode: NmiQueryMode::CrossDomain,
            query_input: NmiQueryMode::CrossDomain.default_query().into(),
            source_domain_input: String::new(),
            editing_query: false,
            query_result_lines: Vec::new(),
            query_latency_note: String::new(),
            result_scroll: 0,
            probe_error: None,
            last_checked: None,
        }
    }
}

pub fn load_pgis_control_token() -> Option<String> {
    if let Some(tok) = crate::env::read_pgis_env_var("PGIS_CONTROL_TOKEN") {
        if !tok.is_empty() {
            return Some(tok);
        }
    }
    if let Some(path) = crate::env::read_pgis_env_var("PGIS_CONTROL_TOKEN_FILE") {
        if let Ok(raw) = std::fs::read_to_string(path) {
            let trimmed = raw.trim().to_string();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    load_pgis_token()
}

pub fn apply_neural_status_json(nmi: &mut NeuralNmiState, v: &serde_json::Value) {
    nmi.available = v["available"].as_bool().unwrap_or(false);
    nmi.model = v["model"].as_str().unwrap_or("bge-small-en-v1.5").to_string();
    nmi.precision_profile = v["precision_profile"].as_str().unwrap_or("bfp8_hifi2").to_string();
    nmi.embedding_dim = v["embedding_dim"].as_u64().unwrap_or(384);
    nmi.domain_debiasing_ready = v["domain_debiasing_ready"].as_bool().unwrap_or(false);
    nmi.total_vectors = v["total_vectors"].as_u64().unwrap_or(0);
    nmi.total_disk_mb = v["total_disk_mb"].as_f64().unwrap_or(0.0);
    nmi.corpus_papers_total = v["corpus_papers_total"].as_u64().unwrap_or(0);
    nmi.abstract_coverage_pct = v["abstract_coverage_pct"].as_f64().unwrap_or(0.0);
    nmi.last_indexed_at = v["last_indexed_at"].as_str().unwrap_or("").to_string();

    let lrs = &v["last_run_stats"];
    nmi.last_run_wall_s = lrs["wall_s"].as_f64().unwrap_or(0.0);
    nmi.last_run_pps = lrs["overall_passages_per_sec"].as_f64().unwrap_or(0.0);
    nmi.last_run_energy_wh = lrs["estimated_card_energy_wh"].as_f64().unwrap_or(0.0);

    let space_order = [
        "abstracts",
        "passages",
        "mechanisms",
        "equations",
        "graph_relations",
        "counterevidence",
        "nmi_analogies",
    ];
    let mut spaces = Vec::with_capacity(space_order.len());
    for sp in space_order {
        let s = &v["spaces"][sp];
        spaces.push(SpaceIndexInfo {
            name: sp.to_string(),
            indexed: s["indexed"].as_bool().unwrap_or(false),
            count: s["count"].as_u64().unwrap_or(0),
            disk_mb: s["disk_mb"].as_f64().unwrap_or(0.0),
            pass_per_sec: s["perf"]["passages_per_sec"].as_f64().unwrap_or(0.0),
        });
    }
    nmi.spaces = spaces;

    nmi.reindex_active = v["reindex_active"].as_bool().unwrap_or(false);
    let rj = &v["reindex_job"];
    nmi.reindex_state = rj["state"].as_str().unwrap_or("idle").to_string();
    nmi.reindex_job_id = rj["job_id"].as_str().unwrap_or("").to_string();
    nmi.reindex_active_space = rj["active_space"].as_str().unwrap_or("").to_string();
    nmi.reindex_done = rj["active_done"].as_u64().unwrap_or(0);
    nmi.reindex_total = rj["active_total"].as_u64().unwrap_or(0);
    nmi.reindex_pps = rj["active_passages_per_sec"].as_f64().unwrap_or(0.0);
    nmi.reindex_error = rj["error"].as_str().filter(|s| !s.is_empty()).map(|s| s.to_string());

    let tel = &v["coprocessor_telemetry"];
    nmi.coproc_reachable = tel["reachable"].as_bool().unwrap_or(false);
    if let Some(u) = tel["url"].as_str() {
        if !u.is_empty() {
            nmi.coproc_url = u.to_string();
        }
    }
    nmi.combined_card_power_w = tel["combined_card_power_w"].as_f64().unwrap_or(0.0);
    nmi.queue_depth = tel["queue_depth"].as_u64().unwrap_or(0);
    nmi.total_embedded_passages = tel["totals"]["passages_embedded"].as_u64().unwrap_or(0);
    nmi.e150_passages = tel["totals"]["e150_passages"].as_u64().unwrap_or(0);
    nmi.e75_passages = tel["totals"]["e75_passages"].as_u64().unwrap_or(0);

    nmi.cards = tel["cards"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|c| GrayskullCardInfo {
                    device_id: c["device_id"].as_u64().unwrap_or(0),
                    board: c["board"].as_str().unwrap_or("Grayskull").to_string(),
                    grid: c["grid"].as_str().unwrap_or("").to_string(),
                    temp_c: c["temp_c"].as_f64().unwrap_or(0.0),
                    power_w: c["power_w"].as_f64().unwrap_or(0.0),
                    aiclk_mhz: c["aiclk_mhz"].as_f64().unwrap_or(0.0),
                    aer_total: c["aer_total"].as_u64().unwrap_or(0),
                })
                .collect()
        })
        .unwrap_or_default();
}

pub fn probe_neural_nmi(nmi: &mut NeuralNmiState) {
    nmi.last_checked = Some(Instant::now());
    nmi.probe_error = None;

    let Some(token) = load_pgis_token() else {
        nmi.probe_error = Some("No PGIS API token found (~/.config/paper_processor/pgis.token).".into());
        return;
    };

    match crate::env::pgis_get_json("/api/neural/status?include_telemetry=true", Some(&token), 6) {
        Ok(v) => apply_neural_status_json(nmi, &v),
        Err(e) => {
            nmi.coproc_reachable = false;
            nmi.probe_error = Some(format!("GET /api/neural/status failed: {}", e));
        }
    }
}

pub fn trigger_neural_reindex(app: &mut App, spaces: Option<Vec<&str>>, cancel: bool) {
    let Some(token) = load_pgis_control_token() else {
        app.status_msg = "Missing PGIS control/API token for /api/neural/reindex.".into();
        return;
    };
    let payload = if cancel {
        serde_json::json!({ "cancel_running": true })
    } else if let Some(sp) = spaces {
        serde_json::json!({ "spaces": sp })
    } else {
        serde_json::json!({})
    };
    match crate::env::pgis_post_json("/api/neural/reindex", &token, &payload, 10) {
        Ok(v) => {
            if cancel {
                let ok = v["cancelled"].as_bool().unwrap_or(false);
                app.status_msg = if ok {
                    "Cancellation requested for active NMI reindex job.".into()
                } else {
                    "No active NMI reindex job to cancel.".into()
                };
            } else if v["accepted"].as_bool().unwrap_or(false) {
                let jid = v["job_id"].as_str().unwrap_or("nmi_reindex");
                app.status_msg = format!("Async Grayskull reindex started ({}).", jid);
            } else {
                let reason = v["reason"].as_str().unwrap_or("rejected");
                app.status_msg = format!("Reindex not started: {}", reason);
            }
            probe_neural_nmi(&mut app.neural_nmi);
        }
        Err(e) => {
            app.status_msg = format!("Reindex request failed: {}", e);
        }
    }
}

pub fn format_nmi_tool_response(mode: NmiQueryMode, v: &serde_json::Value) -> (Vec<String>, String) {
    let mut lines: Vec<String> = Vec::new();
    if v["available"].as_bool() == Some(false) {
        let err = v["error"].as_str().unwrap_or("Unavailable or degraded");
        lines.push(format!("⚠ Degraded / unavailable: {}", err));
        return (lines, "degraded".into());
    }
    let embed_ms = v["coprocessor_embed_ms"].as_f64().unwrap_or(0.0);
    let total_ms = v["total_ms"].as_f64().unwrap_or(0.0);
    let count = v["count"].as_u64().unwrap_or(0);
    let note = format!(
        "{} · {} hits · Grayskull embed {:.1} ms · total {:.1} ms",
        mode.label(),
        count,
        embed_ms,
        total_ms
    );

    match mode {
        NmiQueryMode::NeuralSearch | NmiQueryMode::Equations => {
            if let Some(arr) = v["results"].as_array() {
                for (i, item) in arr.iter().take(12).enumerate() {
                    let sp = item["space"].as_str().unwrap_or("");
                    let title = item["canonical_title"]
                        .as_str()
                        .or_else(|| item["title"].as_str())
                        .unwrap_or("(untitled)");
                    let score = item["hybrid_rrf_score"]
                        .as_f64()
                        .or_else(|| item["neural_score"].as_f64())
                        .unwrap_or(0.0);
                    let snip = item["snippet"].as_str().unwrap_or("");
                    lines.push(format!("{:>2}. [{}] {:.4}  {}", i + 1, sp, score, title));
                    if !snip.is_empty() {
                        let s: String = snip.chars().take(120).collect();
                        lines.push(format!("      {}", s));
                    }
                }
            }
        }
        NmiQueryMode::MechanismSimilarity => {
            if let Some(seed) = v["resolved_seed_mechanism"].as_object() {
                lines.push(format!(
                    "Seed: {} ({})",
                    seed.get("name").and_then(|x| x.as_str()).unwrap_or(""),
                    seed.get("mechanism_id").and_then(|x| x.as_str()).unwrap_or("")
                ));
            }
            if let Some(arr) = v["analogous_mechanisms"].as_array() {
                for (i, m) in arr.iter().take(12).enumerate() {
                    let name = m["name"].as_str().unwrap_or("");
                    let disc = m["discipline"].as_str().unwrap_or("");
                    let comb = m["combined_similarity"].as_f64().unwrap_or(0.0);
                    let nmi_s = m["nmi_structural_score"].as_f64().unwrap_or(0.0);
                    let xdom = if m["cross_domain"].as_bool().unwrap_or(false) { " [CROSS-DOMAIN]" } else { "" };
                    lines.push(format!(
                        "{:>2}. {:.4} (nmi={:.3})  {}  [{}]{}",
                        i + 1, comb, nmi_s, name, disc, xdom
                    ));
                    if let Some(eqs) = m["equations"].as_array() {
                        if let Some(eq0) = eqs.first().and_then(|x| x.as_str()) {
                            let eq_s: String = eq0.chars().take(100).collect();
                            lines.push(format!("      eq: {}", eq_s));
                        }
                    }
                }
            }
        }
        NmiQueryMode::CrossDomain => {
            let td = v["distinct_target_domains_reached"].as_u64().unwrap_or(0);
            let debias = if v["domain_debiasing_ready"].as_bool().unwrap_or(true) {
                "ABTT ON"
            } else {
                "raw"
            };
            lines.push(format!("Target disciplines reached: {} ({})", td, debias));
            if let Some(arr) = v["cross_domain_analogies"].as_array() {
                for (i, a) in arr.iter().take(12).enumerate() {
                    let name = a["name"].as_str().unwrap_or("");
                    let disc = a["primary_discipline"].as_str().unwrap_or("");
                    let score = a["nmi_analogy_score"].as_f64().unwrap_or(0.0);
                    let kind = a["node_kind"].as_str().unwrap_or("");
                    let novel = if a["novel_unlinked_analogy"].as_bool().unwrap_or(false) {
                        " ★NOVEL"
                    } else {
                        ""
                    };
                    lines.push(format!(
                        "{:>2}. {:.4}  {}  [{} · {}]{}",
                        i + 1, score, name, disc, kind, novel
                    ));
                    if let Some(eqs) = a["equations"].as_array() {
                        if let Some(eq0) = eqs.first().and_then(|x| x.as_str()) {
                            let eq_s: String = eq0.chars().take(100).collect();
                            lines.push(format!("      eq: {}", eq_s));
                        }
                    }
                }
            }
        }
        NmiQueryMode::Counterevidence => {
            if let Some(arr) = v["counterevidence"].as_array() {
                for (i, c) in arr.iter().take(12).enumerate() {
                    let pred = c["predicate"].as_str().unwrap_or("");
                    let subj = c["subject"].as_str().unwrap_or("");
                    let outc = c["failure_or_negative_outcome"].as_str().unwrap_or("");
                    let sc = c["hybrid_rrf_score"]
                        .as_f64()
                        .or_else(|| c["neural_score"].as_f64())
                        .unwrap_or(0.0);
                    lines.push(format!("{:>2}. [{}] {:.4}  {}", i + 1, pred, sc, subj));
                    if !outc.is_empty() {
                        let s: String = outc.chars().take(120).collect();
                        lines.push(format!("      -> {}", s));
                    }
                }
            }
        }
        NmiQueryMode::Composition => {
            if let Some(arr) = v["composition_candidates"].as_array() {
                for (i, c) in arr.iter().take(12).enumerate() {
                    let dir = c["composition_direction"].as_str().unwrap_or("");
                    let pipe = c["pipeline_sketch"].as_str().unwrap_or("");
                    let sc = c["composition_score"].as_f64().unwrap_or(0.0);
                    let warn = if c["incompatibility_warning"].as_bool().unwrap_or(false) {
                        " ⚠INCOMPAT"
                    } else if c["formal_composes_edge"].as_bool().unwrap_or(false) {
                        " ✓FORMAL"
                    } else {
                        ""
                    };
                    lines.push(format!("{:>2}. [{}] {:.4}  {}{}", i + 1, dir, sc, pipe, warn));
                }
            }
        }
    }

    if lines.is_empty() {
        lines.push("No hits returned.".into());
    }
    (lines, note)
}

pub fn run_nmi_live_query(app: &mut App) {
    let q = app.neural_nmi.query_input.trim().to_string();
    if q.is_empty() {
        app.status_msg = "NMI query is empty.".into();
        return;
    }
    let Some(token) = load_pgis_token() else {
        app.neural_nmi.query_result_lines = vec!["Error: missing PGIS token file.".into()];
        return;
    };
    let mode = app.neural_nmi.mode;
    let (tool_name, args) = match mode {
        NmiQueryMode::NeuralSearch => (
            "neural_search",
            serde_json::json!({ "query": q, "space": "all", "limit": 10, "hybrid": true }),
        ),
        NmiQueryMode::Equations => (
            "neural_search",
            serde_json::json!({ "query": q, "space": "equations", "limit": 10, "hybrid": false }),
        ),
        NmiQueryMode::MechanismSimilarity => (
            "mechanism_similarity",
            serde_json::json!({ "mechanism_or_query": q, "limit": 10, "use_nmi_space": true }),
        ),
        NmiQueryMode::CrossDomain => (
            "cross_domain_search",
            serde_json::json!({
                "query_or_mechanism": q,
                "source_domain": app.neural_nmi.source_domain_input,
                "limit": 10
            }),
        ),
        NmiQueryMode::Counterevidence => (
            "counterevidence_search",
            serde_json::json!({ "claim_or_topic": q, "limit": 10, "hybrid": true }),
        ),
        NmiQueryMode::Composition => (
            "composition_candidates",
            serde_json::json!({ "mechanism_or_goal": q, "direction": "both", "limit": 10 }),
        ),
    };

    let rpc = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": { "name": tool_name, "arguments": args }
    });
    match crate::env::pgis_post_json("/mcp", &token, &rpc, 25) {
        Ok(resp) => {
            if let Some(err) = resp.get("error") {
                app.neural_nmi.query_result_lines = vec![format!("MCP error: {}", err)];
                app.status_msg = format!("NMI {} error.", tool_name);
                return;
            }
            let text = resp["result"]["content"][0]["text"].as_str().unwrap_or("{}");
            match serde_json::from_str::<serde_json::Value>(text) {
                Ok(parsed) => {
                    let (lines, note) = format_nmi_tool_response(mode, &parsed);
                    app.neural_nmi.query_result_lines = lines;
                    app.neural_nmi.query_latency_note = note.clone();
                    app.neural_nmi.result_scroll = 0;
                    app.status_msg = format!("NMI query OK: {}", note);
                }
                Err(_) => {
                    app.neural_nmi.query_result_lines = text.lines().map(|l| l.to_string()).collect();
                    app.neural_nmi.result_scroll = 0;
                }
            }
        }
        Err(e) => {
            app.neural_nmi.query_result_lines = vec![format!("Query failed: {}", e)];
            app.status_msg = "NMI query failed (is PGIS running?).".into();
        }
    }
}

pub fn handle_neural_nmi_query_input(app: &mut App, k: KeyEvent) {
    match k.code {
        KeyCode::Esc => {
            app.neural_nmi.editing_query = false;
            app.status_msg = "NMI query editing cancelled.".into();
        }
        KeyCode::Enter => {
            app.neural_nmi.editing_query = false;
            run_nmi_live_query(app);
        }
        KeyCode::Backspace => {
            app.neural_nmi.query_input.pop();
        }
        KeyCode::Char(c) if !k.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) => {
            app.neural_nmi.query_input.push(c);
        }
        _ => {}
    }
}

fn select_mode(app: &mut App, mode: NmiQueryMode) {
    let prev_default = app.neural_nmi.mode.default_query();
    app.neural_nmi.mode = mode;
    if app.neural_nmi.query_input.trim().is_empty() || app.neural_nmi.query_input == prev_default {
        app.neural_nmi.query_input = mode.default_query().into();
    }
    app.status_msg = format!(
        "NMI mode -> {} (press Enter to run or '/' to edit query).",
        mode.label()
    );
}

pub fn handle_neural_nmi_key(app: &mut App, k: KeyEvent) {
    match k.code {
        KeyCode::Char('m') => {
            let next = app.neural_nmi.mode.next();
            select_mode(app, next);
        }
        KeyCode::Char('1') => select_mode(app, NmiQueryMode::NeuralSearch),
        KeyCode::Char('2') => select_mode(app, NmiQueryMode::MechanismSimilarity),
        KeyCode::Char('3') => select_mode(app, NmiQueryMode::CrossDomain),
        KeyCode::Char('4') => select_mode(app, NmiQueryMode::Counterevidence),
        KeyCode::Char('5') => select_mode(app, NmiQueryMode::Composition),
        KeyCode::Char('6') => select_mode(app, NmiQueryMode::Equations),
        KeyCode::Char('/') => {
            app.neural_nmi.editing_query = true;
            app.status_msg = "Type NMI query/mechanism, Enter to run on Grayskull, Esc to cancel.".into();
        }
        KeyCode::Enter => run_nmi_live_query(app),
        KeyCode::Char('R') => trigger_neural_reindex(app, None, false),
        KeyCode::Char('N') => trigger_neural_reindex(app, Some(vec!["nmi_analogies"]), false),
        KeyCode::Char('X') => trigger_neural_reindex(app, None, true),
        KeyCode::Down | KeyCode::Char('j') => {
            let max_s = app.neural_nmi.query_result_lines.len().saturating_sub(1);
            app.neural_nmi.result_scroll = (app.neural_nmi.result_scroll + 1).min(max_s);
        }
        KeyCode::Up | KeyCode::Char('k') => {
            app.neural_nmi.result_scroll = app.neural_nmi.result_scroll.saturating_sub(1);
        }
        KeyCode::PageDown => {
            let max_s = app.neural_nmi.query_result_lines.len().saturating_sub(1);
            app.neural_nmi.result_scroll = (app.neural_nmi.result_scroll + 10).min(max_s);
        }
        KeyCode::PageUp => {
            app.neural_nmi.result_scroll = app.neural_nmi.result_scroll.saturating_sub(10);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_apply_neural_status_json_parses_cards_and_spaces() {
        let sample = serde_json::json!({
            "available": true,
            "model": "bge-small-en-v1.5",
            "precision_profile": "bfp8_hifi2",
            "embedding_dim": 384,
            "domain_debiasing_ready": true,
            "total_vectors": 439667,
            "total_disk_mb": 622.48,
            "corpus_papers_total": 49146,
            "abstract_coverage_pct": 95.3,
            "last_indexed_at": "2026-12-23T00:48:45Z",
            "last_run_stats": {
                "wall_s": 190.46,
                "overall_passages_per_sec": 2308.4,
                "estimated_card_energy_wh": 4.8145
            },
            "spaces": {
                "abstracts": { "indexed": true, "count": 46840, "disk_mb": 54.0, "perf": { "passages_per_sec": 2749.3 } },
                "nmi_analogies": { "indexed": true, "count": 10750, "disk_mb": 18.9, "perf": { "passages_per_sec": 2743.4 } }
            },
            "reindex_active": false,
            "reindex_job": { "state": "completed", "job_id": "nmi_sync_1" },
            "coprocessor_telemetry": {
                "reachable": true,
                "url": "http://192.168.1.204:8889",
                "combined_card_power_w": 87.0,
                "queue_depth": 0,
                "totals": { "passages_embedded": 450000, "e150_passages": 261000, "e75_passages": 189000 },
                "cards": [
                    { "device_id": 0, "board": "Grayskull e150", "grid": "12x9 (108 cores)", "temp_c": 34.5, "power_w": 52.0, "aiclk_mhz": 1202.0, "aer_total": 0 },
                    { "device_id": 1, "board": "Grayskull e75", "grid": "11x8 (88 cores)", "temp_c": 45.2, "power_w": 35.0, "aiclk_mhz": 1000.0, "aer_total": 0 }
                ]
            }
        });
        let mut st = NeuralNmiState::default();
        apply_neural_status_json(&mut st, &sample);
        assert!(st.available);
        assert!(st.coproc_reachable);
        assert_eq!(st.total_vectors, 439667);
        assert_eq!(st.cards.len(), 2);
        assert_eq!(st.cards[0].board, "Grayskull e150");
        assert_eq!(st.cards[1].aer_total, 0);
        assert_eq!(st.spaces.len(), 7);
        assert_eq!(st.spaces[0].count, 46840);
        assert_eq!(st.spaces[6].name, "nmi_analogies");
        assert_eq!(st.spaces[6].count, 10750);
    }

    #[test]
    fn test_format_nmi_tool_response_cross_domain() {
        let resp = serde_json::json!({
            "available": true,
            "count": 1,
            "distinct_target_domains_reached": 5,
            "coprocessor_embed_ms": 3.8,
            "total_ms": 20.3,
            "cross_domain_analogies": [{
                "name": "Variational Autoencoder (VAE)",
                "primary_discipline": "machine_learning",
                "node_kind": "FormalMechanism",
                "nmi_analogy_score": 0.3101,
                "novel_unlinked_analogy": true,
                "equations": ["ELBO = E[log p(x|z)] - KL(q||p)"]
            }]
        });
        let (lines, note) = format_nmi_tool_response(NmiQueryMode::CrossDomain, &resp);
        assert!(note.contains("cross_domain_search"));
        assert!(lines.iter().any(|l| l.contains("Variational Autoencoder")));
        assert!(lines.iter().any(|l| l.contains("NOVEL")));
    }

    #[test]
    fn test_draw_neural_nmi_headless_renders_cleanly() {
        use ratatui::{backend::TestBackend, Terminal};
        let mut app = App::new();
        app.tab = 12;
        app.neural_nmi.coproc_reachable = true;
        app.neural_nmi.total_vectors = 439667;
        app.neural_nmi.cards.push(GrayskullCardInfo {
            device_id: 0,
            board: "Grayskull e150".into(),
            grid: "12x9 (108 cores)".into(),
            temp_c: 34.5,
            power_w: 52.0,
            aiclk_mhz: 1202.0,
            aer_total: 0,
        });
        for (w, h) in [(120, 36), (80, 24)] {
            let backend = TestBackend::new(w, h);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| crate::ui::draw(f, &app)).unwrap();
            let buf = term.backend().buffer();
            let rendered: String = buf.content().iter().map(|c| c.symbol()).collect();
            assert!(rendered.contains("Neural NMI"));
            assert!(rendered.contains("Grayskull"));
        }
    }
}
