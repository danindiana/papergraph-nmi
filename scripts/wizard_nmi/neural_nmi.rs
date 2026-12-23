//! Neural NMI Interactive Discovery Workbench — Tenstorrent Grayskull (e150 + e75)
//! Coprocessor telemetry, hardware watchdog & drift monitor, 7-space persistent index,
//! 7-mode live MCP discovery bench (including all-pairs `mine_novel_analogies`),
//! selectable hit inspection modal, one-key pivots (`[c]`/`[v]`/`[p]`), domain filter (`[D]`),
//! Markdown session export (`[E]`), and incremental/full async reindex control (`[I]`/`[R]`).

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::{
    fs::OpenOptions,
    io::{Read, Write},
    path::PathBuf,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use crate::intelligence::load_pgis_token;
use crate::state::PendingConfirm;
use crate::App;

const MAX_QUERY_INPUT_CHARS: usize = 512;
const MAX_DOMAIN_INPUT_CHARS: usize = 96;
const MAX_TOKEN_FILE_BYTES: u64 = 4096;

/// Strip ANSI CSI/OSC escape sequences and ASCII/Unicode control characters from
/// untrusted external strings (paper titles, OCR snippets, equations, errors)
/// before rendering into Ratatui so PDFs cannot corrupt terminal state.
pub fn sanitize_tui_text(input: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(input.len().min(max_chars));
    let mut chars = input.chars().peekable();
    let mut prev_space = false;

    while let Some(c) = chars.next() {
        if c == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for nc in chars.by_ref() {
                        if ('@'..='~').contains(&nc) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    let mut prev_esc = false;
                    for nc in chars.by_ref() {
                        if nc == '\x07' || (prev_esc && nc == '\\') {
                            break;
                        }
                        prev_esc = nc == '\x1b';
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            }
            continue;
        }
        let mapped = if c.is_control() || c == '\u{2028}' || c == '\u{2029}' {
            ' '
        } else {
            c
        };
        if mapped.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(mapped);
            prev_space = false;
        }
        if out.chars().count() >= max_chars {
            break;
        }
    }
    out.trim_end().to_string()
}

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

#[derive(Clone, Debug, Default)]
pub struct NmiResultItem {
    pub title: String,
    pub pivot_query: String,
    pub pivot_domain: String,
    pub mechanism_id: String,
    pub discipline: String,
    pub score_badge: String,
    pub headline: String,
    pub subline: String,
    pub equations: Vec<String>,
    pub invariants: Vec<String>,
    pub snippet: String,
    pub citation_hops: String,
    pub highlight_novel: bool,
    pub highlight_warn: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NmiQueryMode {
    NeuralSearch,
    MechanismSimilarity,
    CrossDomain,
    Counterevidence,
    Composition,
    Equations,
    NovelBridges,
    DiscoveryDossier,
    MathAtlas,
}

impl NmiQueryMode {
    pub const ALL: [NmiQueryMode; 9] = [
        NmiQueryMode::NeuralSearch,
        NmiQueryMode::MechanismSimilarity,
        NmiQueryMode::CrossDomain,
        NmiQueryMode::Counterevidence,
        NmiQueryMode::Composition,
        NmiQueryMode::Equations,
        NmiQueryMode::NovelBridges,
        NmiQueryMode::DiscoveryDossier,
        NmiQueryMode::MathAtlas,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::NeuralSearch => "neural",
            Self::MechanismSimilarity => "mech",
            Self::CrossDomain => "xdom",
            Self::Counterevidence => "cntrev",
            Self::Composition => "comp",
            Self::Equations => "eqs",
            Self::NovelBridges => "bridge",
            Self::DiscoveryDossier => "dossier",
            Self::MathAtlas => "atlas",
        }
    }

    pub fn tool_name(self) -> &'static str {
        match self {
            Self::NeuralSearch | Self::Equations => "neural_search",
            Self::MechanismSimilarity => "mechanism_similarity",
            Self::CrossDomain => "cross_domain_search",
            Self::Counterevidence => "counterevidence_search",
            Self::Composition => "composition_candidates",
            Self::NovelBridges => "mine_novel_analogies",
            Self::DiscoveryDossier => "verify_novel_bridges",
            Self::MathAtlas => "mathematical_atlas",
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
            Self::NovelBridges | Self::DiscoveryDossier | Self::MathAtlas => "all",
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
    pub unindexed_papers: u64,
    pub watchdog_status: String,
    pub watchdog_alerts: Vec<String>,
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
    pub editing_domain: bool,
    pub detail_open: bool,
    pub result_header: String,
    pub result_items: Vec<NmiResultItem>,
    pub selected_idx: usize,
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
            unindexed_papers: 0,
            watchdog_status: "unknown".into(),
            watchdog_alerts: Vec::new(),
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
            editing_domain: false,
            detail_open: false,
            result_header: String::new(),
            result_items: Vec::new(),
            selected_idx: 0,
            query_result_lines: Vec::new(),
            query_latency_note: String::new(),
            result_scroll: 0,
            probe_error: None,
            last_checked: None,
        }
    }
}

impl NeuralNmiState {
    pub fn is_editing_text(&self) -> bool {
        self.editing_query || self.editing_domain
    }

    pub fn selected_item(&self) -> Option<&NmiResultItem> {
        self.result_items.get(self.selected_idx)
    }
}

fn expand_tilde_path(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(raw)
}

fn read_bounded_token_file(path: &PathBuf) -> Option<String> {
    let f = std::fs::File::open(path).ok()?;
    let mut buf = String::new();
    f.take(MAX_TOKEN_FILE_BYTES).read_to_string(&mut buf).ok()?;
    let trimmed = buf.trim().to_string();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

pub fn load_pgis_control_token() -> Option<String> {
    if let Some(tok) = crate::env::read_pgis_env_var("PGIS_CONTROL_TOKEN") {
        if !tok.is_empty() {
            return Some(tok);
        }
    }
    if let Some(path_str) = crate::env::read_pgis_env_var("PGIS_CONTROL_TOKEN_FILE") {
        let p = expand_tilde_path(&path_str);
        if let Some(tok) = read_bounded_token_file(&p) {
            return Some(tok);
        }
    }
    load_pgis_token()
}

pub fn apply_neural_status_json(nmi: &mut NeuralNmiState, v: &serde_json::Value) {
    nmi.available = v["available"].as_bool().unwrap_or(false);
    nmi.model = sanitize_tui_text(v["model"].as_str().unwrap_or("bge-small-en-v1.5"), 64);
    nmi.precision_profile =
        sanitize_tui_text(v["precision_profile"].as_str().unwrap_or("bfp8_hifi2"), 32);
    nmi.embedding_dim = v["embedding_dim"].as_u64().unwrap_or(384);
    nmi.domain_debiasing_ready = v["domain_debiasing_ready"].as_bool().unwrap_or(false);
    nmi.total_vectors = v["total_vectors"].as_u64().unwrap_or(0);
    nmi.total_disk_mb = v["total_disk_mb"].as_f64().unwrap_or(0.0);
    nmi.corpus_papers_total = v["corpus_papers_total"].as_u64().unwrap_or(0);
    nmi.abstract_coverage_pct = v["abstract_coverage_pct"].as_f64().unwrap_or(0.0);
    nmi.last_indexed_at = sanitize_tui_text(v["last_indexed_at"].as_str().unwrap_or(""), 40);

    let wd = &v["watchdog"];
    nmi.watchdog_status = sanitize_tui_text(wd["overall_status"].as_str().unwrap_or("ok"), 16);
    nmi.unindexed_papers = wd["drift"]["unindexed_papers"].as_u64().unwrap_or(0);
    nmi.watchdog_alerts = wd["alerts"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .take(4)
                .map(|a| {
                    let code = sanitize_tui_text(a["code"].as_str().unwrap_or("ALERT"), 32);
                    let msg = sanitize_tui_text(a["message"].as_str().unwrap_or(""), 100);
                    format!("[{}] {}", code, msg)
                })
                .collect()
        })
        .unwrap_or_default();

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
    nmi.reindex_state = sanitize_tui_text(rj["state"].as_str().unwrap_or("idle"), 32);
    nmi.reindex_job_id = sanitize_tui_text(rj["job_id"].as_str().unwrap_or(""), 64);
    nmi.reindex_active_space = sanitize_tui_text(rj["active_space"].as_str().unwrap_or(""), 32);
    nmi.reindex_done = rj["active_done"].as_u64().unwrap_or(0);
    nmi.reindex_total = rj["active_total"].as_u64().unwrap_or(0);
    nmi.reindex_pps = rj["active_passages_per_sec"].as_f64().unwrap_or(0.0);
    nmi.reindex_error = rj["error"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(|s| sanitize_tui_text(s, 140));

    let tel = &v["coprocessor_telemetry"];
    nmi.coproc_reachable = tel["reachable"].as_bool().unwrap_or(false);
    if let Some(u) = tel["url"].as_str() {
        let cu = sanitize_tui_text(u, 96);
        if !cu.is_empty() {
            nmi.coproc_url = cu;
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
                .take(8)
                .map(|c| GrayskullCardInfo {
                    device_id: c["device_id"].as_u64().unwrap_or(0),
                    board: sanitize_tui_text(c["board"].as_str().unwrap_or("Grayskull"), 32),
                    grid: sanitize_tui_text(c["grid"].as_str().unwrap_or(""), 32),
                    temp_c: c["temp_c"].as_f64().unwrap_or(0.0),
                    power_w: c["power_w"].as_f64().unwrap_or(0.0),
                    aiclk_mhz: c["aiclk_mhz"].as_f64().unwrap_or(0.0),
                    aer_total: c["aer_total"].as_u64().unwrap_or(0),
                })
                .collect()
        })
        .unwrap_or_default();
}

pub fn probe_neural_nmi_with_timeout(nmi: &mut NeuralNmiState, timeout_secs: u64) {
    nmi.last_checked = Some(Instant::now());
    nmi.probe_error = None;

    let Some(token) = load_pgis_token() else {
        nmi.probe_error =
            Some("No PGIS API token found (~/.config/paper_processor/pgis.token).".into());
        return;
    };

    match crate::env::pgis_get_json(
        "/api/neural/status?include_telemetry=true",
        Some(&token),
        timeout_secs,
    ) {
        Ok(v) => apply_neural_status_json(nmi, &v),
        Err(e) => {
            nmi.coproc_reachable = false;
            nmi.watchdog_status = "critical".into();
            nmi.probe_error = Some(format!(
                "GET /api/neural/status failed: {}",
                sanitize_tui_text(&e, 140)
            ));
        }
    }
}

pub fn probe_neural_nmi(nmi: &mut NeuralNmiState) {
    probe_neural_nmi_with_timeout(nmi, 5);
}

pub fn trigger_neural_reindex(
    app: &mut App,
    spaces: Option<Vec<String>>,
    incremental: bool,
    cancel: bool,
) {
    let Some(token) = load_pgis_control_token() else {
        app.status_msg = "Missing PGIS control/API token for /api/neural/reindex.".into();
        return;
    };
    let payload = if cancel {
        serde_json::json!({ "cancel_running": true })
    } else if let Some(sp) = spaces {
        serde_json::json!({ "spaces": sp, "incremental": incremental })
    } else {
        serde_json::json!({ "incremental": incremental })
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
                let jid = sanitize_tui_text(v["job_id"].as_str().unwrap_or("nmi_reindex"), 48);
                let kind = if incremental { "Incremental delta" } else { "Full" };
                app.status_msg = format!("{} Grayskull reindex started ({}).", kind, jid);
            } else {
                let reason = sanitize_tui_text(v["reason"].as_str().unwrap_or("rejected"), 80);
                app.status_msg = format!("Reindex not started: {}", reason);
            }
            probe_neural_nmi_with_timeout(&mut app.neural_nmi, 4);
        }
        Err(e) => {
            app.status_msg = format!("Reindex request failed: {}", sanitize_tui_text(&e, 120));
        }
    }
}

fn json_str_list(v: &serde_json::Value, max_items: usize, max_chars: usize) -> Vec<String> {
    v.as_array()
        .map(|arr| {
            arr.iter()
                .take(max_items)
                .filter_map(|x| x.as_str())
                .map(|s| sanitize_tui_text(s, max_chars))
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

pub fn parse_nmi_tool_response(
    mode: NmiQueryMode,
    v: &serde_json::Value,
) -> (String, Vec<NmiResultItem>, Vec<String>, String) {
    let mut items: Vec<NmiResultItem> = Vec::new();
    let mut header = String::new();

    if v["available"].as_bool() == Some(false) {
        let err = sanitize_tui_text(v["error"].as_str().unwrap_or("Unavailable or degraded"), 160);
        let lines = vec![format!("⚠ Degraded / unavailable: {}", err)];
        return (String::new(), Vec::new(), lines, "degraded".into());
    }

    let embed_ms = v["coprocessor_embed_ms"]
        .as_f64()
        .or_else(|| v["grayskull_device_ms"].as_f64())
        .unwrap_or(0.0);
    let total_ms = v["total_ms"].as_f64().unwrap_or(0.0);
    let count = v["count"].as_u64().unwrap_or(0);
    let note = format!(
        "{} · {} hits · Grayskull {:.1} ms · total {:.1} ms",
        mode.tool_name(),
        count,
        embed_ms,
        total_ms
    );

    match mode {
        NmiQueryMode::NeuralSearch | NmiQueryMode::Equations => {
            if let Some(arr) = v["results"].as_array() {
                for (i, item) in arr.iter().take(15).enumerate() {
                    let sp = sanitize_tui_text(item["space"].as_str().unwrap_or(""), 24);
                    let title = sanitize_tui_text(
                        item["canonical_title"]
                            .as_str()
                            .or_else(|| item["title"].as_str())
                            .unwrap_or("(untitled)"),
                        110,
                    );
                    let score = item["hybrid_rrf_score"]
                        .as_f64()
                        .or_else(|| item["neural_score"].as_f64())
                        .unwrap_or(0.0);
                    let snip = sanitize_tui_text(item["snippet"].as_str().unwrap_or(""), 240);
                    let mid = sanitize_tui_text(item["mechanism_id"].as_str().unwrap_or(""), 64);
                    let disc = sanitize_tui_text(item["discipline"].as_str().unwrap_or(""), 36);
                    items.push(NmiResultItem {
                        title: title.clone(),
                        pivot_query: title.clone(),
                        pivot_domain: disc.clone(),
                        mechanism_id: mid,
                        discipline: disc,
                        score_badge: format!("[{}] {:.4}", sp, score),
                        headline: format!("{:>2}. [{}] {:.4}  {}", i + 1, sp, score, title),
                        subline: sanitize_tui_text(&snip, 115),
                        equations: Vec::new(),
                        invariants: Vec::new(),
                        snippet: snip,
                        citation_hops: String::new(),
                        highlight_novel: false,
                        highlight_warn: false,
                    });
                }
            }
        }
        NmiQueryMode::MechanismSimilarity => {
            if let Some(seed) = v["resolved_seed_mechanism"].as_object() {
                let sname =
                    sanitize_tui_text(seed.get("name").and_then(|x| x.as_str()).unwrap_or(""), 80);
                let sid = sanitize_tui_text(
                    seed.get("mechanism_id")
                        .and_then(|x| x.as_str())
                        .unwrap_or(""),
                    64,
                );
                header = format!("Seed: {} ({})", sname, sid);
            }
            if let Some(arr) = v["analogous_mechanisms"].as_array() {
                for (i, m) in arr.iter().take(15).enumerate() {
                    let name = sanitize_tui_text(m["name"].as_str().unwrap_or(""), 80);
                    let mid = sanitize_tui_text(m["mechanism_id"].as_str().unwrap_or(""), 64);
                    let disc = sanitize_tui_text(m["discipline"].as_str().unwrap_or(""), 36);
                    let comb = m["combined_similarity"].as_f64().unwrap_or(0.0);
                    let nmi_s = m["nmi_structural_score"].as_f64().unwrap_or(0.0);
                    let xdom = m["cross_domain"].as_bool().unwrap_or(false);
                    let eqs = json_str_list(&m["equations"], 4, 120);
                    let invs = json_str_list(&m["invariants"], 5, 90);
                    let snip = sanitize_tui_text(m["snippet"].as_str().unwrap_or(""), 240);
                    let tag = if xdom { " [CROSS-DOMAIN]" } else { "" };
                    items.push(NmiResultItem {
                        title: name.clone(),
                        pivot_query: name.clone(),
                        pivot_domain: disc.clone(),
                        mechanism_id: mid,
                        discipline: disc.clone(),
                        score_badge: format!("{:.4} (nmi={:.3})", comb, nmi_s),
                        headline: format!(
                            "{:>2}. {:.4} (nmi={:.3})  {}  [{}]{}",
                            i + 1,
                            comb,
                            nmi_s,
                            name,
                            disc,
                            tag
                        ),
                        subline: eqs
                            .first()
                            .map(|e| format!("eq: {}", e))
                            .unwrap_or_else(|| sanitize_tui_text(&snip, 110)),
                        equations: eqs,
                        invariants: invs,
                        snippet: snip,
                        citation_hops: String::new(),
                        highlight_novel: xdom,
                        highlight_warn: false,
                    });
                }
            }
        }
        NmiQueryMode::CrossDomain => {
            let td = v["distinct_target_domains_reached"].as_u64().unwrap_or(0);
            let debias = if v["domain_debiasing_active"].as_bool().unwrap_or(true) {
                "ABTT ON"
            } else {
                "raw"
            };
            let cit = if v["citation_distance_boost_active"].as_bool().unwrap_or(false) {
                " · CitHop+"
            } else {
                ""
            };
            header = format!("Target disciplines reached: {} ({}{})", td, debias, cit);
            if let Some(arr) = v["cross_domain_analogies"].as_array() {
                for (i, a) in arr.iter().take(15).enumerate() {
                    let name = sanitize_tui_text(a["name"].as_str().unwrap_or(""), 80);
                    let mid = sanitize_tui_text(a["mechanism_id"].as_str().unwrap_or(""), 64);
                    let disc = sanitize_tui_text(a["primary_discipline"].as_str().unwrap_or(""), 36);
                    let score = a["final_analogy_score"]
                        .as_f64()
                        .or_else(|| a["nmi_analogy_score"].as_f64())
                        .unwrap_or(0.0);
                    let kind = sanitize_tui_text(a["node_kind"].as_str().unwrap_or(""), 24);
                    let hops = sanitize_tui_text(a["citation_hops"].as_str().unwrap_or(""), 12);
                    let novel = a["novel_unlinked_analogy"].as_bool().unwrap_or(false);
                    let eqs = json_str_list(&a["equations"], 4, 120);
                    let invs = json_str_list(&a["invariants"], 5, 90);
                    let snip = sanitize_tui_text(a["structural_card"].as_str().unwrap_or(""), 240);
                    let hop_tag = if !hops.is_empty() && hops != "unknown" {
                        format!(" hops:{}", hops)
                    } else {
                        String::new()
                    };
                    let novel_tag = if novel { " ★NOVEL" } else { "" };
                    items.push(NmiResultItem {
                        title: name.clone(),
                        pivot_query: name.clone(),
                        pivot_domain: disc.clone(),
                        mechanism_id: mid,
                        discipline: disc.clone(),
                        score_badge: format!("{:.4}{}", score, hop_tag),
                        headline: format!(
                            "{:>2}. {:.4}  {}  [{} · {}]{}{}",
                            i + 1,
                            score,
                            name,
                            disc,
                            kind,
                            hop_tag,
                            novel_tag
                        ),
                        subline: eqs
                            .first()
                            .map(|e| format!("eq: {}", e))
                            .unwrap_or_else(|| sanitize_tui_text(&snip, 110)),
                        equations: eqs,
                        invariants: invs,
                        snippet: snip,
                        citation_hops: hops,
                        highlight_novel: novel,
                        highlight_warn: false,
                    });
                }
            }
        }
        NmiQueryMode::Counterevidence => {
            if let Some(arr) = v["counterevidence"].as_array() {
                for (i, c) in arr.iter().take(15).enumerate() {
                    let pred = sanitize_tui_text(c["predicate"].as_str().unwrap_or(""), 36);
                    let subj = sanitize_tui_text(c["subject"].as_str().unwrap_or(""), 90);
                    let outc = sanitize_tui_text(
                        c["failure_or_negative_outcome"].as_str().unwrap_or(""),
                        220,
                    );
                    let cond = sanitize_tui_text(
                        c["applicability_conditions"].as_str().unwrap_or(""),
                        120,
                    );
                    let sc = c["hybrid_rrf_score"]
                        .as_f64()
                        .or_else(|| c["neural_score"].as_f64())
                        .unwrap_or(0.0);
                    items.push(NmiResultItem {
                        title: subj.clone(),
                        pivot_query: subj.clone(),
                        pivot_domain: String::new(),
                        mechanism_id: sanitize_tui_text(c["claim_id"].as_str().unwrap_or(""), 64),
                        discipline: pred.clone(),
                        score_badge: format!("[{}] {:.4}", pred, sc),
                        headline: format!("{:>2}. [{}] {:.4}  {}", i + 1, pred, sc, subj),
                        subline: format!("-> {}", sanitize_tui_text(&outc, 115)),
                        equations: Vec::new(),
                        invariants: if cond.is_empty() {
                            Vec::new()
                        } else {
                            vec![format!("Condition: {}", cond)]
                        },
                        snippet: outc,
                        citation_hops: String::new(),
                        highlight_novel: false,
                        highlight_warn: true,
                    });
                }
            }
        }
        NmiQueryMode::Composition => {
            if let Some(arr) = v["composition_candidates"].as_array() {
                for (i, c) in arr.iter().take(15).enumerate() {
                    let name = sanitize_tui_text(c["name"].as_str().unwrap_or(""), 80);
                    let mid = sanitize_tui_text(c["mechanism_id"].as_str().unwrap_or(""), 64);
                    let dir = sanitize_tui_text(
                        c["composition_direction"].as_str().unwrap_or(""),
                        16,
                    );
                    let pipe = sanitize_tui_text(c["pipeline_sketch"].as_str().unwrap_or(""), 100);
                    let sc = c["composition_score"].as_f64().unwrap_or(0.0);
                    let incompat = c["incompatibility_warning"].as_bool().unwrap_or(false);
                    let formal = c["formal_composes_edge"].as_bool().unwrap_or(false);
                    let warn = if incompat {
                        " ⚠INCOMPAT"
                    } else if formal {
                        " ✓FORMAL"
                    } else {
                        ""
                    };
                    let invs = json_str_list(&c["invariants"], 5, 90);
                    let ins = json_str_list(&c["candidate_inputs"], 4, 60);
                    let outs = json_str_list(&c["candidate_outputs"], 4, 60);
                    let io_str = format!("in=[{}] -> out=[{}]", ins.join(", "), outs.join(", "));
                    items.push(NmiResultItem {
                        title: if name.is_empty() { pipe.clone() } else { name.clone() },
                        pivot_query: if name.is_empty() { pipe.clone() } else { name },
                        pivot_domain: String::new(),
                        mechanism_id: mid,
                        discipline: dir.clone(),
                        score_badge: format!("[{}] {:.4}", dir, sc),
                        headline: format!("{:>2}. [{}] {:.4}  {}{}", i + 1, dir, sc, pipe, warn),
                        subline: sanitize_tui_text(&io_str, 115),
                        equations: Vec::new(),
                        invariants: invs,
                        snippet: io_str,
                        citation_hops: String::new(),
                        highlight_novel: formal,
                        highlight_warn: incompat,
                    });
                }
            }
        }
        NmiQueryMode::NovelBridges => {
            let swept = v["mechanisms_swept"].as_u64().unwrap_or(0);
            let pairs = v["candidate_pairs_evaluated"].as_u64().unwrap_or(0);
            let comp_on = sanitize_tui_text(v["computed_on"].as_str().unwrap_or("grayskull"), 24);
            let cached = if v["cached_mining_queue"].as_bool().unwrap_or(false) {
                "cached queue"
            } else {
                "fresh sweep"
            };
            header = format!(
                "All-Pairs Novel Bridges: {} mechs ({} pairs) on {} ({})",
                swept, pairs, comp_on, cached
            );
            if let Some(arr) = v["novel_bridges"].as_array() {
                for (i, b) in arr.iter().take(20).enumerate() {
                    let ma = &b["mechanism_a"];
                    let mb = &b["mechanism_b"];
                    let name_a = sanitize_tui_text(ma["name"].as_str().unwrap_or(""), 50);
                    let name_b = sanitize_tui_text(mb["name"].as_str().unwrap_or(""), 50);
                    let disc_a = sanitize_tui_text(ma["discipline"].as_str().unwrap_or(""), 28);
                    let disc_b = sanitize_tui_text(mb["discipline"].as_str().unwrap_or(""), 28);
                    let mid_a = sanitize_tui_text(ma["mechanism_id"].as_str().unwrap_or(""), 64);
                    let sc = b["bridge_score"].as_f64().unwrap_or(0.0);
                    let nmi_c = b["nmi_cosine"].as_f64().unwrap_or(0.0);
                    let hops = sanitize_tui_text(b["citation_hops"].as_str().unwrap_or("3+"), 12);
                    let mut eqs = json_str_list(&ma["equations"], 2, 110);
                    eqs.extend(json_str_list(&mb["equations"], 2, 110));
                    let mut invs = json_str_list(&ma["invariants"], 3, 80);
                    invs.extend(json_str_list(&mb["invariants"], 3, 80));
                    let card_a = sanitize_tui_text(ma["structural_card"].as_str().unwrap_or(""), 120);
                    let card_b = sanitize_tui_text(mb["structural_card"].as_str().unwrap_or(""), 120);
                    items.push(NmiResultItem {
                        title: format!("{} <-> {}", name_a, name_b),
                        pivot_query: name_a.clone(),
                        pivot_domain: disc_a.clone(),
                        mechanism_id: mid_a,
                        discipline: disc_a.clone(),
                        score_badge: format!("{:.4} (nmi={:.3}, hops={})", sc, nmi_c, hops),
                        headline: format!(
                            "{:>2}. {:.4} (hops:{})  {} [{}] <-> {} [{}] ★NOVEL",
                            i + 1,
                            sc,
                            hops,
                            name_a,
                            disc_a,
                            name_b,
                            disc_b
                        ),
                        subline: format!("A: {} | B: {}", sanitize_tui_text(&card_a, 54), sanitize_tui_text(&card_b, 54)),
                        equations: eqs,
                        invariants: invs,
                        snippet: format!("A [{}]: {}  ||  B [{}]: {}", disc_a, card_a, disc_b, card_b),
                        citation_hops: hops,
                        highlight_novel: true,
                        highlight_warn: false,
                    });
                }
            }
        }
        NmiQueryMode::DiscoveryDossier => {
            let cached = if v["cached_dossier"].as_bool().unwrap_or(false) {
                "cached dossier"
            } else {
                "fresh triage"
            };
            header = format!("Autonomous Discovery Dossier ({})", cached);
            if let Some(arr) = v["dossier_entries"].as_array() {
                for (i, e) in arr.iter().take(15).enumerate() {
                    let ma = &e["mechanism_a"];
                    let mb = &e["mechanism_b"];
                    let name_a = sanitize_tui_text(ma["name"].as_str().unwrap_or(""), 46);
                    let name_b = sanitize_tui_text(mb["name"].as_str().unwrap_or(""), 46);
                    let disc_a = sanitize_tui_text(ma["discipline"].as_str().unwrap_or(""), 24);
                    let disc_b = sanitize_tui_text(mb["discipline"].as_str().unwrap_or(""), 24);
                    let mid_a = sanitize_tui_text(ma["mechanism_id"].as_str().unwrap_or(""), 64);
                    let prio = e["dossier_priority_score"].as_f64().unwrap_or(0.0);
                    let disp = sanitize_tui_text(
                        e["symbolic_disposition"].as_str().unwrap_or("insufficient_evidence"),
                        28,
                    );
                    let hops = sanitize_tui_text(e["citation_hops"].as_str().unwrap_or("3+"), 12);
                    let hyp = sanitize_tui_text(e["falsifiable_hypothesis"].as_str().unwrap_or(""), 220);
                    let mut eqs = json_str_list(&ma["equations"], 2, 100);
                    eqs.extend(json_str_list(&mb["equations"], 2, 100));
                    let mut invs = json_str_list(&e["assumptions"], 3, 90);
                    if let Some(cavs) = e["counterevidence_caveats"].as_array() {
                        if let Some(c0) = cavs.first() {
                            let outc = sanitize_tui_text(c0["outcome"].as_str().unwrap_or(""), 90);
                            if !outc.is_empty() {
                                invs.push(format!("Caveat: {}", outc));
                            }
                        }
                    }
                    let is_incompat = disp == "demonstrably_incompatible";
                    items.push(NmiResultItem {
                        title: format!("{} <-> {}", name_a, name_b),
                        pivot_query: name_a.clone(),
                        pivot_domain: disc_a.clone(),
                        mechanism_id: mid_a,
                        discipline: disc_a.clone(),
                        score_badge: format!("prio={:.4} [{}]", prio, disp),
                        headline: format!(
                            "{:>2}. {:.4} [{}]  {} [{}] <-> {} [{}]",
                            i + 1,
                            prio,
                            disp,
                            name_a,
                            disc_a,
                            name_b,
                            disc_b
                        ),
                        subline: sanitize_tui_text(&hyp, 115),
                        equations: eqs,
                        invariants: invs,
                        snippet: hyp,
                        citation_hops: hops,
                        highlight_novel: !is_incompat,
                        highlight_warn: is_incompat,
                    });
                }
            }
        }
        NmiQueryMode::MathAtlas => {
            let mapped = v["mechanisms_mapped"].as_u64().unwrap_or(0);
            let k_cl = v["num_clusters"].as_u64().unwrap_or(0);
            let comp_on = sanitize_tui_text(v["computed_on"].as_str().unwrap_or("grayskull"), 24);
            header = format!(
                "Mathematical Atlas: {} mechs · {} isomorphism families ({})",
                mapped, k_cl, comp_on
            );
            if let Some(arr) = v["families"].as_array() {
                for (i, fam) in arr.iter().take(20).enumerate() {
                    let lbl = sanitize_tui_text(fam["label"].as_str().unwrap_or(""), 72);
                    let fid = sanitize_tui_text(fam["family_id"].as_str().unwrap_or(""), 24);
                    let sz = fam["size"].as_u64().unwrap_or(0);
                    let nd = fam["distinct_disciplines"].as_u64().unwrap_or(0);
                    let ent = fam["discipline_entropy"].as_f64().unwrap_or(0.0);
                    let coh = fam["mean_intra_cosine"].as_f64().unwrap_or(0.0);
                    let eqs = json_str_list(&fam["representative_equations"], 3, 100);
                    let invs = json_str_list(&fam["representative_invariants"], 5, 80);
                    let members: Vec<String> = fam["top_mechanisms"]
                        .as_array()
                        .map(|m_arr| {
                            m_arr
                                .iter()
                                .take(5)
                                .map(|m| {
                                    format!(
                                        "{} [{}]",
                                        sanitize_tui_text(m["name"].as_str().unwrap_or(""), 30),
                                        sanitize_tui_text(m["discipline"].as_str().unwrap_or(""), 18)
                                    )
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    let lead_pivot = fam["top_mechanisms"][0]["name"]
                        .as_str()
                        .map(|s| sanitize_tui_text(s, 80))
                        .unwrap_or_else(|| lbl.clone());
                    let lead_disc = fam["top_mechanisms"][0]["discipline"]
                        .as_str()
                        .map(|s| sanitize_tui_text(s, 32))
                        .unwrap_or_default();
                    items.push(NmiResultItem {
                        title: format!("{} ({})", lbl, fid),
                        pivot_query: lead_pivot,
                        pivot_domain: lead_disc.clone(),
                        mechanism_id: fid,
                        discipline: format!("{} disciplines", nd),
                        score_badge: format!("H={:.2}b · cos={:.3} · n={}", ent, coh, sz),
                        headline: format!(
                            "{:>2}. H={:.2}b ({} discs, n={:>3}, cos={:.3})  {}",
                            i + 1,
                            ent,
                            nd,
                            sz,
                            coh,
                            lbl
                        ),
                        subline: sanitize_tui_text(&members.join(" · "), 115),
                        equations: eqs,
                        invariants: invs,
                        snippet: members.join(" · "),
                        citation_hops: String::new(),
                        highlight_novel: nd >= 3,
                        highlight_warn: false,
                    });
                }
            }
        }
    }

    let mut flat_lines: Vec<String> = Vec::new();
    if !header.is_empty() {
        flat_lines.push(header.clone());
    }
    for it in &items {
        flat_lines.push(it.headline.clone());
        if !it.subline.is_empty() {
            flat_lines.push(format!("      {}", it.subline));
        }
    }
    if flat_lines.is_empty() {
        flat_lines.push("No hits returned.".into());
    }
    (header, items, flat_lines, note)
}

pub fn run_nmi_live_query(app: &mut App) {
    let mode = app.neural_nmi.mode;
    let q = sanitize_tui_text(app.neural_nmi.query_input.trim(), MAX_QUERY_INPUT_CHARS);
    let no_query_needed = matches!(
        mode,
        NmiQueryMode::NovelBridges | NmiQueryMode::DiscoveryDossier | NmiQueryMode::MathAtlas
    );
    if q.is_empty() && !no_query_needed {
        app.status_msg = "NMI query is empty.".into();
        return;
    }
    app.neural_nmi.result_scroll = 0;
    app.neural_nmi.selected_idx = 0;
    app.neural_nmi.detail_open = false;

    let Some(token) = load_pgis_token() else {
        app.neural_nmi.result_items.clear();
        app.neural_nmi.result_header.clear();
        app.neural_nmi.query_result_lines = vec!["Error: missing PGIS token file.".into()];
        app.neural_nmi.query_latency_note.clear();
        return;
    };

    let dom_filter = sanitize_tui_text(
        app.neural_nmi.source_domain_input.trim(),
        MAX_DOMAIN_INPUT_CHARS,
    );
    let (tool_name, args) = match mode {
        NmiQueryMode::NeuralSearch => (
            "neural_search",
            serde_json::json!({ "query": q, "space": "all", "limit": 12, "hybrid": true }),
        ),
        NmiQueryMode::Equations => (
            "neural_search",
            serde_json::json!({ "query": q, "space": "equations", "limit": 12, "hybrid": false }),
        ),
        NmiQueryMode::MechanismSimilarity => (
            "mechanism_similarity",
            serde_json::json!({ "mechanism_or_query": q, "limit": 12, "use_nmi_space": true }),
        ),
        NmiQueryMode::CrossDomain => (
            "cross_domain_search",
            serde_json::json!({
                "query_or_mechanism": q,
                "source_domain": dom_filter,
                "limit": 12,
                "boost_citation_distance": true
            }),
        ),
        NmiQueryMode::Counterevidence => (
            "counterevidence_search",
            serde_json::json!({ "claim_or_topic": q, "limit": 12, "hybrid": true }),
        ),
        NmiQueryMode::Composition => (
            "composition_candidates",
            serde_json::json!({ "mechanism_or_goal": q, "direction": "both", "limit": 12 }),
        ),
        NmiQueryMode::NovelBridges => {
            let eff_dom = if !dom_filter.is_empty() {
                dom_filter
            } else if q != "all" {
                q.clone()
            } else {
                String::new()
            };
            (
                "mine_novel_analogies",
                serde_json::json!({
                    "limit": 20,
                    "min_score": 0.45,
                    "domain_filter": eff_dom,
                    "refresh": false
                }),
            )
        }
        NmiQueryMode::DiscoveryDossier => {
            let eff_dom = if !dom_filter.is_empty() {
                dom_filter
            } else if q != "all" {
                q.clone()
            } else {
                String::new()
            };
            (
                "verify_novel_bridges",
                serde_json::json!({
                    "limit": 8,
                    "min_score": 0.45,
                    "domain_filter": eff_dom,
                    "refresh": false
                }),
            )
        }
        NmiQueryMode::MathAtlas => {
            let eff_dom = if !dom_filter.is_empty() {
                dom_filter
            } else if q != "all" {
                q.clone()
            } else {
                String::new()
            };
            (
                "mathematical_atlas",
                serde_json::json!({
                    "num_clusters": 14,
                    "min_disciplines": 2,
                    "domain_filter": eff_dom,
                    "refresh": false
                }),
            )
        }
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
                app.neural_nmi.result_items.clear();
                app.neural_nmi.result_header.clear();
                app.neural_nmi.query_result_lines =
                    vec![format!("MCP error: {}", sanitize_tui_text(&err.to_string(), 160))];
                app.neural_nmi.query_latency_note.clear();
                app.status_msg = format!("NMI {} error.", tool_name);
                return;
            }
            if resp["result"]["isError"].as_bool().unwrap_or(false) {
                let err_txt = resp["result"]["content"][0]["text"]
                    .as_str()
                    .unwrap_or("Tool error");
                app.neural_nmi.result_items.clear();
                app.neural_nmi.result_header.clear();
                app.neural_nmi.query_result_lines =
                    vec![format!("⚠ {}", sanitize_tui_text(err_txt, 160))];
                app.neural_nmi.query_latency_note = "error".into();
                app.status_msg = format!("NMI {} returned error.", tool_name);
                return;
            }
            let text = resp["result"]["content"][0]["text"].as_str().unwrap_or("{}");
            match serde_json::from_str::<serde_json::Value>(text) {
                Ok(parsed) => {
                    let (hdr, items, lines, note) = parse_nmi_tool_response(mode, &parsed);
                    app.neural_nmi.result_header = hdr;
                    app.neural_nmi.result_items = items;
                    app.neural_nmi.query_result_lines = lines;
                    app.neural_nmi.query_latency_note = note.clone();
                    app.neural_nmi.selected_idx = 0;
                    app.neural_nmi.result_scroll = 0;
                    app.status_msg = format!("NMI query OK: {}", note);
                }
                Err(_) => {
                    app.neural_nmi.result_items.clear();
                    app.neural_nmi.result_header.clear();
                    app.neural_nmi.query_result_lines = text
                        .lines()
                        .take(40)
                        .map(|l| sanitize_tui_text(l, 140))
                        .collect();
                    app.neural_nmi.result_scroll = 0;
                }
            }
        }
        Err(e) => {
            app.neural_nmi.result_items.clear();
            app.neural_nmi.result_header.clear();
            app.neural_nmi.query_result_lines =
                vec![format!("⚠ Query failed: {}", sanitize_tui_text(&e, 160))];
            app.neural_nmi.query_latency_note.clear();
            app.status_msg = "NMI query failed (is PGIS running?).".into();
        }
    }
}

/// Export current NMI session results to a safe timestamped Markdown file under
/// `~/.local/share/papergraph/exports/` (using `create_new` so symlinks are never clobbered).
pub fn export_nmi_results_markdown(nmi: &NeuralNmiState) -> Result<PathBuf, String> {
    if nmi.result_items.is_empty() && nmi.query_result_lines.is_empty() {
        return Err("No NMI results to export yet.".into());
    }
    let home = std::env::var("HOME").map_err(|_| "HOME not set".to_string())?;
    let export_dir = PathBuf::from(home).join(".local/share/papergraph/exports");
    std::fs::create_dir_all(&export_dir).map_err(|e| format!("mkdir failed: {}", e))?;

    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let fname = format!("nmi_{}_{}.md", nmi.mode.label(), ts_ms);
    let out_path = export_dir.join(fname);

    let mut md = String::new();
    md.push_str(&format!("# PaperGraph NMI Discovery Export ({})\n\n", nmi.mode.tool_name()));
    md.push_str(&format!("- **Query:** `{}`\n", sanitize_tui_text(&nmi.query_input, 200)));
    if !nmi.source_domain_input.is_empty() {
        md.push_str(&format!(
            "- **Domain Filter:** `{}`\n",
            sanitize_tui_text(&nmi.source_domain_input, 80)
        ));
    }
    if !nmi.query_latency_note.is_empty() {
        md.push_str(&format!("- **Stats:** {}\n", nmi.query_latency_note));
    }
    if !nmi.result_header.is_empty() {
        md.push_str(&format!("- **Summary:** {}\n", nmi.result_header));
    }
    md.push_str("\n---\n\n");

    if !nmi.result_items.is_empty() {
        for (i, it) in nmi.result_items.iter().enumerate() {
            md.push_str(&format!("## {}. {}\n\n", i + 1, it.title));
            md.push_str(&format!("- **Score:** `{}`", it.score_badge));
            if !it.discipline.is_empty() {
                md.push_str(&format!(" | **Discipline:** `{}`", it.discipline));
            }
            if !it.mechanism_id.is_empty() {
                md.push_str(&format!(" | **ID:** `{}`", it.mechanism_id));
            }
            if !it.citation_hops.is_empty() {
                md.push_str(&format!(" | **Citation Hops:** `{}`", it.citation_hops));
            }
            md.push('\n');
            if !it.equations.is_empty() {
                md.push_str(&format!("- **Equations:** `{}`\n", it.equations.join(" ; ")));
            }
            if !it.invariants.is_empty() {
                md.push_str(&format!("- **Invariants:** {}\n", it.invariants.join(", ")));
            }
            if !it.snippet.is_empty() {
                md.push_str(&format!("\n> {}\n", it.snippet));
            }
            md.push('\n');
        }
    } else {
        for line in &nmi.query_result_lines {
            md.push_str(line);
            md.push('\n');
        }
    }

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let mut f = opts
        .open(&out_path)
        .map_err(|e| format!("Write failed: {}", e))?;
    f.write_all(md.as_bytes())
        .map_err(|e| format!("Write failed: {}", e))?;
    Ok(out_path)
}

fn pivot_selected(app: &mut App, target_mode: NmiQueryMode) {
    let Some(item) = app.neural_nmi.selected_item().cloned() else {
        app.status_msg = "Select a hit first (run a query with Enter, navigate with ↑/↓).".into();
        return;
    };
    app.neural_nmi.detail_open = false;
    app.neural_nmi.mode = target_mode;
    app.neural_nmi.query_input = sanitize_tui_text(&item.pivot_query, MAX_QUERY_INPUT_CHARS);
    if target_mode == NmiQueryMode::CrossDomain {
        app.neural_nmi.source_domain_input = if item.pivot_domain.is_empty() {
            String::new()
        } else {
            sanitize_tui_text(&item.pivot_domain, MAX_DOMAIN_INPUT_CHARS)
        };
    }
    app.status_msg = format!(
        "Pivoting -> {}(\"{}\") on Grayskull...",
        target_mode.label(),
        app.neural_nmi.query_input
    );
    run_nmi_live_query(app);
}

pub fn handle_neural_nmi_query_input(app: &mut App, k: KeyEvent) {
    let editing_domain = app.neural_nmi.editing_domain;
    match k.code {
        KeyCode::Esc => {
            app.neural_nmi.editing_query = false;
            app.neural_nmi.editing_domain = false;
            app.status_msg = "NMI input editing cancelled.".into();
        }
        KeyCode::Enter => {
            app.neural_nmi.editing_query = false;
            app.neural_nmi.editing_domain = false;
            run_nmi_live_query(app);
        }
        KeyCode::Backspace => {
            if editing_domain {
                app.neural_nmi.source_domain_input.pop();
            } else {
                app.neural_nmi.query_input.pop();
            }
        }
        KeyCode::Char('u') if k.modifiers.contains(KeyModifiers::CONTROL) => {
            if editing_domain {
                app.neural_nmi.source_domain_input.clear();
            } else {
                app.neural_nmi.query_input.clear();
            }
        }
        KeyCode::Char(c)
            if !c.is_control()
                && !k.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
        {
            if editing_domain {
                if app.neural_nmi.source_domain_input.chars().count() < MAX_DOMAIN_INPUT_CHARS {
                    app.neural_nmi.source_domain_input.push(c);
                }
            } else if app.neural_nmi.query_input.chars().count() < MAX_QUERY_INPUT_CHARS {
                app.neural_nmi.query_input.push(c);
            }
        }
        _ => {}
    }
}

fn select_mode(app: &mut App, mode: NmiQueryMode) {
    let prev_default = app.neural_nmi.mode.default_query();
    app.neural_nmi.mode = mode;
    app.neural_nmi.detail_open = false;
    if app.neural_nmi.query_input.trim().is_empty() || app.neural_nmi.query_input == prev_default {
        app.neural_nmi.query_input = mode.default_query().into();
    }
    app.status_msg = format!(
        "NMI mode -> {} (Enter to run, '/' edit query, 'D' domain filter).",
        mode.tool_name()
    );
}

pub fn handle_neural_nmi_key(app: &mut App, k: KeyEvent) {
    // If Detail Modal is open, handle modal navigation + one-key pivots first
    if app.neural_nmi.detail_open {
        match k.code {
            KeyCode::Esc | KeyCode::Char('o') | KeyCode::Char(' ') => {
                app.neural_nmi.detail_open = false;
                app.status_msg = "Closed NMI hit inspector.".into();
            }
            KeyCode::Char('c') => pivot_selected(app, NmiQueryMode::CrossDomain),
            KeyCode::Char('v') => pivot_selected(app, NmiQueryMode::Counterevidence),
            KeyCode::Char('p') => pivot_selected(app, NmiQueryMode::Composition),
            KeyCode::Down | KeyCode::Char('j') => {
                let max_i = app.neural_nmi.result_items.len().saturating_sub(1);
                app.neural_nmi.selected_idx = (app.neural_nmi.selected_idx + 1).min(max_i);
            }
            KeyCode::Up | KeyCode::Char('k') => {
                app.neural_nmi.selected_idx = app.neural_nmi.selected_idx.saturating_sub(1);
            }
            _ => {}
        }
        return;
    }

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
        KeyCode::Char('7') => select_mode(app, NmiQueryMode::NovelBridges),
        KeyCode::Char('8') => select_mode(app, NmiQueryMode::DiscoveryDossier),
        KeyCode::Char('9') => select_mode(app, NmiQueryMode::MathAtlas),
        KeyCode::Char('/') => {
            app.neural_nmi.editing_query = true;
            app.neural_nmi.editing_domain = false;
            app.status_msg =
                "Type NMI query/mechanism (Ctrl+U clear), Enter to run, Esc to cancel.".into();
        }
        KeyCode::Char('D') => {
            app.neural_nmi.editing_domain = true;
            app.neural_nmi.editing_query = false;
            app.status_msg =
                "Type source_domain filter (blank=all, Ctrl+U clear), Enter to run, Esc to cancel."
                    .into();
        }
        KeyCode::Enter => run_nmi_live_query(app),
        KeyCode::Char('o') | KeyCode::Char(' ') => {
            if !app.neural_nmi.result_items.is_empty() {
                app.neural_nmi.detail_open = true;
                app.status_msg =
                    "Inspecting hit: [c] Cross-Domain  [v] Counterevidence  [p] Compose  [Esc] Close"
                        .into();
            } else {
                app.status_msg = "Press Enter first to fetch results to inspect.".into();
            }
        }
        KeyCode::Char('c') => pivot_selected(app, NmiQueryMode::CrossDomain),
        KeyCode::Char('v') => pivot_selected(app, NmiQueryMode::Counterevidence),
        KeyCode::Char('p') => pivot_selected(app, NmiQueryMode::Composition),
        KeyCode::Char('E') => match export_nmi_results_markdown(&app.neural_nmi) {
            Ok(path) => {
                app.status_msg = format!("Exported NMI session to {}", path.display());
            }
            Err(e) => {
                app.status_msg = format!("Export failed: {}", sanitize_tui_text(&e, 100));
            }
        },
        KeyCode::Char('I') => {
            app.pending_confirm = Some(PendingConfirm::NeuralReindex {
                spaces: None,
                incremental: true,
            });
            app.status_msg = "Confirm fast incremental Grayskull delta sync? [Y/n]".into();
        }
        KeyCode::Char('R') => {
            app.pending_confirm = Some(PendingConfirm::NeuralReindex {
                spaces: None,
                incremental: false,
            });
            app.status_msg = "Confirm full 7-space Grayskull reindex? [Y/n]".into();
        }
        KeyCode::Char('N') => {
            app.pending_confirm = Some(PendingConfirm::NeuralReindex {
                spaces: Some(vec!["nmi_analogies".to_string()]),
                incremental: false,
            });
            app.status_msg = "Confirm rebuild of nmi_analogies space on Grayskull? [Y/n]".into();
        }
        KeyCode::Char('X') => trigger_neural_reindex(app, None, false, true),
        KeyCode::Down | KeyCode::Char('j') => {
            if !app.neural_nmi.result_items.is_empty() {
                let max_i = app.neural_nmi.result_items.len().saturating_sub(1);
                app.neural_nmi.selected_idx = (app.neural_nmi.selected_idx + 1).min(max_i);
            } else {
                let max_s = app.neural_nmi.query_result_lines.len().saturating_sub(1);
                app.neural_nmi.result_scroll = (app.neural_nmi.result_scroll + 1).min(max_s);
            }
        }
        KeyCode::Up | KeyCode::Char('k') => {
            if !app.neural_nmi.result_items.is_empty() {
                app.neural_nmi.selected_idx = app.neural_nmi.selected_idx.saturating_sub(1);
            } else {
                app.neural_nmi.result_scroll = app.neural_nmi.result_scroll.saturating_sub(1);
            }
        }
        KeyCode::PageDown => {
            if !app.neural_nmi.result_items.is_empty() {
                let max_i = app.neural_nmi.result_items.len().saturating_sub(1);
                app.neural_nmi.selected_idx = (app.neural_nmi.selected_idx + 5).min(max_i);
            } else {
                let max_s = app.neural_nmi.query_result_lines.len().saturating_sub(1);
                app.neural_nmi.result_scroll = (app.neural_nmi.result_scroll + 10).min(max_s);
            }
        }
        KeyCode::PageUp => {
            if !app.neural_nmi.result_items.is_empty() {
                app.neural_nmi.selected_idx = app.neural_nmi.selected_idx.saturating_sub(5);
            } else {
                app.neural_nmi.result_scroll = app.neural_nmi.result_scroll.saturating_sub(10);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sanitize_tui_text_strips_ansi_osc_and_controls() {
        let evil = "\x1b[31mRED\x1b[0m \x1b]52;c;cHduZWQ=\x07Title\r\n\twith\x00null";
        let clean = sanitize_tui_text(evil, 200);
        assert!(!clean.contains('\x1b'));
        assert!(!clean.contains('\x07'));
        assert!(!clean.contains('\r'));
        assert!(!clean.contains('\n'));
        assert!(!clean.contains('\0'));
        assert_eq!(clean, "RED Title with null");
    }

    #[test]
    fn test_query_and_domain_input_caps_and_control_rejection() {
        let mut app = App::new();
        app.neural_nmi.query_input.clear();
        app.neural_nmi.editing_query = true;
        handle_neural_nmi_query_input(&mut app, KeyEvent::from(KeyCode::Char('\x1b')));
        assert!(app.neural_nmi.query_input.is_empty());
        for _ in 0..(MAX_QUERY_INPUT_CHARS + 50) {
            handle_neural_nmi_query_input(&mut app, KeyEvent::from(KeyCode::Char('a')));
        }
        assert_eq!(
            app.neural_nmi.query_input.chars().count(),
            MAX_QUERY_INPUT_CHARS
        );

        // Domain filter cap
        app.neural_nmi.editing_query = false;
        app.neural_nmi.editing_domain = true;
        for _ in 0..(MAX_DOMAIN_INPUT_CHARS + 30) {
            handle_neural_nmi_query_input(&mut app, KeyEvent::from(KeyCode::Char('z')));
        }
        assert_eq!(
            app.neural_nmi.source_domain_input.chars().count(),
            MAX_DOMAIN_INPUT_CHARS
        );
    }

    #[test]
    fn test_shift_r_and_i_require_confirmation_modals() {
        let mut app = App::new();
        app.tab = 12;
        handle_neural_nmi_key(&mut app, KeyEvent::from(KeyCode::Char('R')));
        assert!(matches!(
            app.pending_confirm,
            Some(PendingConfirm::NeuralReindex {
                spaces: None,
                incremental: false
            })
        ));
        app.pending_confirm = None;
        handle_neural_nmi_key(&mut app, KeyEvent::from(KeyCode::Char('I')));
        assert!(matches!(
            app.pending_confirm,
            Some(PendingConfirm::NeuralReindex {
                spaces: None,
                incremental: true
            })
        ));
    }

    #[test]
    fn test_apply_neural_status_json_parses_cards_spaces_and_watchdog() {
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
            "watchdog": {
                "overall_status": "warning",
                "drift": { "unindexed_papers": 2300 },
                "alerts": [{ "severity": "warning", "code": "CARD_TEMP_HIGH", "message": "e75 at 76C" }]
            },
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
        assert_eq!(st.watchdog_status, "warning");
        assert_eq!(st.unindexed_papers, 2300);
        assert_eq!(st.watchdog_alerts.len(), 1);
        assert_eq!(st.cards.len(), 2);
        assert_eq!(st.spaces.len(), 7);
    }

    #[test]
    fn test_parse_cross_domain_and_novel_bridges_with_sanitization() {
        let resp = serde_json::json!({
            "available": true,
            "count": 1,
            "mechanisms_swept": 1512,
            "candidate_pairs_evaluated": 1142316,
            "computed_on": "grayskull_silicon",
            "grayskull_device_ms": 2.01,
            "total_ms": 393.0,
            "novel_bridges": [{
                "bridge_score": 0.7453,
                "nmi_cosine": 0.6953,
                "citation_hops": "3+",
                "mechanism_a": {
                    "mechanism_id": "m_a",
                    "name": "\x1b[31mBoltzmann Distribution\x1b[0m",
                    "discipline": "statistical_physics",
                    "equations": ["p_i = exp(-E_i/kT)/Z\r\n"],
                    "invariants": ["unit sum"],
                    "structural_card": "Exponential family partition"
                },
                "mechanism_b": {
                    "mechanism_id": "m_b",
                    "name": "Softmax Layer",
                    "discipline": "machine_learning",
                    "equations": ["p_i = exp(z_i)/sum exp(z_j)"],
                    "invariants": ["simplex"],
                    "structural_card": "Logit simplex normalization"
                }
            }]
        });
        let (hdr, items, lines, note) = parse_nmi_tool_response(NmiQueryMode::NovelBridges, &resp);
        assert!(hdr.contains("1512 mechs"));
        assert!(note.contains("mine_novel_analogies"));
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].pivot_query, "Boltzmann Distribution");
        assert_eq!(items[0].citation_hops, "3+");
        assert!(lines.iter().all(|l| !l.contains('\x1b') && !l.contains('\r')));

        // Also test DiscoveryDossier & MathAtlas parsing + ANSI sanitization
        let dos_resp = serde_json::json!({
            "available": true,
            "count": 1,
            "total_ms": 12.0,
            "dossier_entries": [{
                "dossier_priority_score": 0.85,
                "symbolic_disposition": "structurally_analogous",
                "citation_hops": "3+",
                "falsifiable_hypothesis": "Test \x1b[31mduality\x1b[0m",
                "mechanism_a": { "mechanism_id": "m1", "name": "Softmax", "discipline": "machine_learning" },
                "mechanism_b": { "mechanism_id": "m2", "name": "Boltzmann", "discipline": "statistical_physics" }
            }]
        });
        let (_dh, d_items, d_lines, _dn) = parse_nmi_tool_response(NmiQueryMode::DiscoveryDossier, &dos_resp);
        assert_eq!(d_items.len(), 1);
        assert!(d_lines.iter().all(|l| !l.contains('\x1b')));

        let atl_resp = serde_json::json!({
            "available": true,
            "count": 1,
            "mechanisms_mapped": 1512,
            "num_clusters": 14,
            "computed_on": "grayskull_silicon",
            "total_ms": 40.0,
            "families": [{
                "family_id": "atlas_fam_01",
                "label": "\x1b]0;pwn\x07Shannon Entropy / Entropy Rate",
                "size": 111,
                "distinct_disciplines": 9,
                "discipline_entropy": 2.37,
                "mean_intra_cosine": 0.34,
                "top_mechanisms": [{ "name": "Shannon Entropy", "discipline": "information_theory" }]
            }]
        });
        let (_ah, a_items, a_lines, _an) = parse_nmi_tool_response(NmiQueryMode::MathAtlas, &atl_resp);
        assert_eq!(a_items.len(), 1);
        assert_eq!(a_items[0].pivot_query, "Shannon Entropy");
        assert!(a_lines.iter().all(|l| !l.contains('\x1b') && !l.contains('\x07')));
    }

    #[test]
    fn test_draw_neural_nmi_headless_matrix_and_detail_modal() {
        use ratatui::{backend::TestBackend, Terminal};
        let mut app = App::new();
        app.tab = 12;
        app.neural_nmi.coproc_reachable = true;
        app.neural_nmi.watchdog_status = "ok".into();
        app.neural_nmi.total_vectors = 439667;
        app.neural_nmi.result_items.push(NmiResultItem {
            title: "Boltzmann Distribution <-> Softmax".into(),
            pivot_query: "Boltzmann Distribution".into(),
            pivot_domain: "statistical_physics".into(),
            mechanism_id: "mech_boltzmann".into(),
            discipline: "statistical_physics".into(),
            score_badge: "0.7453 (hops=3+)".into(),
            headline: " 1. 0.7453 Boltzmann <-> Softmax ★NOVEL".into(),
            subline: "eq: p_i = exp(-E_i/kT)/Z".into(),
            equations: vec!["p_i = exp(-E_i/kT)/Z".into()],
            invariants: vec!["unit sum".into()],
            snippet: "Exponential family partition normalization".into(),
            citation_hops: "3+".into(),
            highlight_novel: true,
            highlight_warn: false,
        });
        app.neural_nmi.cards.push(GrayskullCardInfo {
            device_id: 0,
            board: "Grayskull e150".into(),
            grid: "12x9 (108 cores)".into(),
            temp_c: 34.5,
            power_w: 52.0,
            aiclk_mhz: 1202.0,
            aer_total: 0,
        });

        for (w, h) in [(40, 12), (60, 18), (80, 24), (120, 36), (200, 50)] {
            let backend = TestBackend::new(w, h);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| crate::ui::draw(f, &app)).unwrap();
            let buf = term.backend().buffer();
            let rendered: String = buf.content().iter().map(|c| c.symbol()).collect();
            if w >= 80 && h >= 24 {
                assert!(rendered.contains("Neural NMI"));
                assert!(rendered.contains("Grayskull"));
            }
        }

        // Verify Hit Detail Modal renders cleanly
        app.neural_nmi.detail_open = true;
        let backend = TestBackend::new(100, 30);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| crate::ui::draw(f, &app)).unwrap();
        let rendered: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(rendered.contains("Inspect NMI Hit"));
        assert!(rendered.contains("Boltzmann"));

        // Verify Incremental Confirmation Modal renders cleanly
        app.neural_nmi.detail_open = false;
        app.pending_confirm = Some(PendingConfirm::NeuralReindex {
            spaces: None,
            incremental: true,
        });
        term.draw(|f| crate::ui::draw(f, &app)).unwrap();
        let rendered2: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(rendered2.contains("Confirm Grayskull"));
    }
}
