//! Zero-dependency native Rust Model Context Protocol (MCP) JSON-RPC 2.0 `stdio` server.
//!
//! Exposes 7 live tools and 2 resources directly from the `pgnmi` native binary:
//!   Tools:
//!     1. nmi_coprocessor_health
//!     2. nmi_coprocessor_telemetry
//!     3. nmi_embed_texts
//!     4. nmi_strip_domain_jargon
//!     5. nmi_token_jaccard
//!     6. nmi_eval_roc_auc
//!     7. nmi_watchdog_eval
//!   Resources:
//!     1. nmi://architecture/overview
//!     2. nmi://benchmarks/pareto

use crate::coprocessor::CoprocessorClient;
use crate::fusion::eval_roc_auc;
use crate::graph::token_jaccard;
use crate::indexer::strip_domain_jargon_full;
use crate::watchdog::{evaluate_watchdog, HardwareSnapshot};
use std::io::{self, BufRead, Write};

const MAX_RPC_LINE_BYTES: usize = 1024 * 1024; // 1 MiB DoS cap per JSON-RPC frame

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Extract the raw JSON value token for `"id"` (string, number, or null) from a JSON-RPC request.
fn extract_id_raw(line: &str) -> Option<String> {
    let key = "\"id\"";
    let pos = line.find(key)?;
    let rest = line[pos + key.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    if rest.starts_with('"') {
        let mut end = 1usize;
        let bytes = rest.as_bytes();
        while end < bytes.len() {
            if bytes[end] == b'\\' {
                end += 2;
                continue;
            }
            if bytes[end] == b'"' {
                return Some(rest[..=end].to_string());
            }
            end += 1;
        }
        None
    } else {
        let end = rest
            .find(|c: char| [',', '}', ']', ' ', '\t', '\r', '\n'].contains(&c))
            .unwrap_or(rest.len());
        let tok = &rest[..end];
        if tok.is_empty() {
            None
        } else {
            Some(tok.to_string())
        }
    }
}

/// Scan a JSON object string safely outside string literals and extract the string value for `key`.
/// Immune to spoofed key patterns embedded inside user string values (e.g. `{"text":"\"method\":\"evil\""}`).
pub fn extract_json_string(json: &str, key: &str) -> Option<String> {
    let bytes = json.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            // Parse a JSON string token
            let mut token = String::new();
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    let esc = bytes[i + 1] as char;
                    token.push(match esc {
                        '"' => '"',
                        '\\' => '\\',
                        'n' => '\n',
                        'r' => '\r',
                        't' => '\t',
                        other => other,
                    });
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    let ch = json[i..].chars().next()?;
                    token.push(ch);
                    i += ch.len_utf8();
                }
            }
            // Check if this string token is a JSON object key followed by ':'
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b':' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if token == key && j < bytes.len() && bytes[j] == b'"' {
                    let mut val = String::new();
                    j += 1;
                    while j < bytes.len() {
                        if bytes[j] == b'\\' && j + 1 < bytes.len() {
                            let esc = bytes[j + 1] as char;
                            val.push(match esc {
                                '"' => '"',
                                '\\' => '\\',
                                'n' => '\n',
                                'r' => '\r',
                                't' => '\t',
                                other => other,
                            });
                            j += 2;
                        } else if bytes[j] == b'"' {
                            return Some(val);
                        } else {
                            let ch = json[j..].chars().next()?;
                            val.push(ch);
                            j += ch.len_utf8();
                        }
                    }
                    return None;
                }
            }
        } else {
            i += 1;
        }
    }
    None
}

fn extract_json_number(json: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)? + needle.len();
    let after = json[pos..].trim_start().strip_prefix(':')?.trim_start();
    let end = after
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(after.len());
    after[..end].parse::<f64>().ok()
}

fn extract_json_f64_array(json: &str, key: &str) -> Vec<f64> {
    let needle = format!("\"{key}\"");
    let Some(pos) = json.find(&needle) else {
        return Vec::new();
    };
    let rest = &json[pos + needle.len()..];
    let Some(lb) = rest.find('[') else {
        return Vec::new();
    };
    let Some(rb) = rest[lb..].find(']') else {
        return Vec::new();
    };
    rest[lb + 1..lb + rb]
        .split(',')
        .filter_map(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .collect()
}

fn extract_json_string_array(json: &str, key: &str) -> Vec<String> {
    let needle = format!("\"{key}\"");
    let Some(pos) = json.find(&needle) else {
        return Vec::new();
    };
    let rest = &json[pos + needle.len()..];
    let Some(lb) = rest.find('[') else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut chars = rest[lb + 1..].chars().peekable();
    while let Some(c) = chars.next() {
        if c == ']' {
            break;
        }
        if c == '"' {
            let mut s = String::new();
            while let Some(sc) = chars.next() {
                if sc == '\\' {
                    if let Some(esc) = chars.next() {
                        s.push(match esc {
                            'n' => '\n',
                            'r' => '\r',
                            't' => '\t',
                            o => o,
                        });
                    }
                } else if sc == '"' {
                    break;
                } else {
                    s.push(sc);
                }
            }
            out.push(s);
        }
    }
    out
}

fn rpc_ok(id_raw: &str, result_json: &str) -> String {
    format!("{{\"jsonrpc\":\"2.0\",\"id\":{id_raw},\"result\":{result_json}}}")
}

fn rpc_err(id_raw: &str, code: i32, msg: &str) -> String {
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{id_raw},\"error\":{{\"code\":{code},\"message\":{}}}}}",
        json_escape(msg)
    )
}

fn tool_text_result(text: &str, is_error: bool) -> String {
    format!(
        "{{\"content\":[{{\"type\":\"text\",\"text\":{}}}],\"isError\":{is_error}}}",
        json_escape(text)
    )
}

// Strict single-line JSON (zero embedded newlines) for NDJSON MCP stdio transport compliance
const TOOLS_LIST_JSON: &str = concat!(
    r#"{"tools":["#,
    r#"{"name":"nmi_coprocessor_health","description":"Query live Dual Tenstorrent Grayskull (e150+e75) coprocessor /health.","inputSchema":{"type":"object","properties":{"url":{"type":"string"}}}},"#,
    r#"{"name":"nmi_coprocessor_telemetry","description":"Query live Dual Grayskull hwmon power, temperature, AICLK, and PCIe AER telemetry.","inputSchema":{"type":"object","properties":{"url":{"type":"string"}}}},"#,
    r#"{"name":"nmi_embed_texts","description":"Embed text passages directly on Dual Grayskull (e150+e75) via POST /embed.","inputSchema":{"type":"object","properties":{"texts":{"type":"array","items":{"type":"string"}},"seq_len":{"type":"integer"},"url":{"type":"string"}},"required":["texts"]}},"#,
    r#"{"name":"nmi_strip_domain_jargon","description":"Strip 46+ scientific discipline phrases prior to NMI isotropic analogy encoding.","inputSchema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}},"#,
    r#"{"name":"nmi_token_jaccard","description":"Compute >=3-char alphanumeric token Jaccard similarity between two scientific descriptions.","inputSchema":{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"string"}},"required":["a","b"]}},"#,
    r#"{"name":"nmi_eval_roc_auc","description":"Compute exact Mann-Whitney U ROC-AUC and positive-vs-negative separation.","inputSchema":{"type":"object","properties":{"pos":{"type":"array","items":{"type":"number"}},"neg":{"type":"array","items":{"type":"number"}}},"required":["pos","neg"]}},"#,
    r#"{"name":"nmi_watchdog_eval","description":"Evaluate Grayskull hardware health (PCIe AER, thermal 75C/85C, corpus drift) and sync trigger.","inputSchema":{"type":"object","properties":{"temp_c":{"type":"number"},"aer_errors":{"type":"integer"},"unindexed_papers":{"type":"integer"},"drift_threshold":{"type":"integer"}}}}"#,
    r#"]}"#
);

const RESOURCES_LIST_JSON: &str = concat!(
    r#"{"resources":["#,
    r#"{"uri":"nmi://architecture/overview","name":"PaperGraph NMI Architecture Overview","mimeType":"text/plain","description":"Dual Grayskull e150+e75 (196 Tensix cores), 6 custom RISC-V kernels, zero-dep Rust AVX2/F16C mmap engine."},"#,
    r#"{"uri":"nmi://benchmarks/pareto","name":"Dual Grayskull 4-Model Pareto & Ablation Summary","mimeType":"text/plain","description":"Verified throughput, energy (mJ/emb), and 46-pair ABTT AUROC (0.9147 bge-small-en-v1.5 winner)."}"#,
    r#"]}"#
);

/// Handle a single JSON-RPC 2.0 MCP request line and return `Some(response_json)` (or `None` for notifications).
pub fn handle_mcp_line(line: &str, default_url: &str, default_token: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() > MAX_RPC_LINE_BYTES {
        return Some(rpc_err("null", -32600, "JSON-RPC frame exceeds 1 MiB limit"));
    }
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Some(rpc_err("null", -32700, "Malformed JSON object"));
    }

    let method = match extract_json_string(trimmed, "method") {
        Some(m) => m,
        None => return Some(rpc_err("null", -32600, "Missing JSON-RPC method")),
    };
    let id_raw = extract_id_raw(trimmed)?; // JSON-RPC notification has no id -> no response

    match method.as_str() {
        "initialize" => Some(rpc_ok(
            &id_raw,
            r#"{"protocolVersion":"2025-03-26","capabilities":{"tools":{},"resources":{}},"serverInfo":{"name":"papergraph-nmi-rs","version":"2.2.0"}}"#,
        )),
        "ping" => Some(rpc_ok(&id_raw, "{}")),
        "tools/list" => Some(rpc_ok(&id_raw, TOOLS_LIST_JSON)),
        "resources/list" => Some(rpc_ok(&id_raw, RESOURCES_LIST_JSON)),
        "resources/read" => {
            let uri = extract_json_string(trimmed, "uri").unwrap_or_default();
            let text = match uri.as_str() {
                "nmi://architecture/overview" => {
                    "PaperGraph NMI v2.2.0: Dual Tenstorrent Grayskull e150 (108 cores, 108 MiB L1) + e75 (88 cores, 88 MiB L1) coprocessor, 6 custom RISC-V Tensix kernels (ABTT+L2norm, Cosine+SFPU-ReLU, Fused Mean/CLS Pool+L2norm), zero-copy POSIX mmap AVX2/F16C Rust store (30.4x faster than NumPy), 439,667 indexed vectors across 7 spaces (4.81 Wh / $0.00058), 25 live PGIS MCP tools, 10/10 adversarial audit fixes."
                }
                "nmi://benchmarks/pareto" => {
                    "Dual Grayskull Pareto (seq_len=128, 0 AER): bge-small-en-v1.5 (bfp8_hifi2) = 2,631-2,814 pass/s, 38.8 mJ/emb, 0.9147 ABTT AUROC (winner); all-MiniLM-L6-v2 = 3,720-4,130 pass/s, 23.1 mJ/emb, 0.8533 AUROC; e5-small-v2 = 2,558 pass/s, 0.8427 AUROC; bge-base-en-v1.5 bf16_hifi2 = 1,055 pass/s, 0.7765 AUROC (+12.5 pts over bfp8_hifi2)."
                }
                _ => return Some(rpc_err(&id_raw, -32002, &format!("Unknown resource URI: {uri}"))),
            };
            let res = format!(
                "{{\"contents\":[{{\"uri\":{},\"mimeType\":\"text/plain\",\"text\":{}}}]}}",
                json_escape(&uri),
                json_escape(text)
            );
            Some(rpc_ok(&id_raw, &res))
        }
        "tools/call" => {
            let name = match extract_json_string(trimmed, "name") {
                Some(n) => n,
                None => return Some(rpc_err(&id_raw, -32602, "Missing tool name")),
            };
            let url = extract_json_string(trimmed, "url")
                .filter(|u| !u.is_empty())
                .unwrap_or_else(|| default_url.to_string());
            let result = match name.as_str() {
                "nmi_coprocessor_health" => {
                    match CoprocessorClient::new(&url, default_token, 5).and_then(|c| c.health()) {
                        Ok((code, body)) => tool_text_result(&format!("HTTP {code}: {body}"), code != 200),
                        Err(e) => tool_text_result(&format!("Health error: {e}"), true),
                    }
                }
                "nmi_coprocessor_telemetry" => {
                    match CoprocessorClient::new(&url, default_token, 5).and_then(|c| c.telemetry()) {
                        Ok((code, body)) => tool_text_result(&format!("HTTP {code}: {body}"), code != 200),
                        Err(e) => tool_text_result(&format!("Telemetry error: {e}"), true),
                    }
                }
                "nmi_embed_texts" => {
                    let texts = extract_json_string_array(trimmed, "texts");
                    if texts.is_empty() || texts.len() > 256 {
                        tool_text_result("Provide 1..=256 texts", true)
                    } else {
                        let seq_len = extract_json_number(trimmed, "seq_len")
                            .map(|v| (v as u32).clamp(32, 256))
                            .unwrap_or(128);
                        let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
                        match CoprocessorClient::new(&url, default_token, 15)
                            .and_then(|c| c.embed_texts_json(&refs, seq_len, "", "f16_b64"))
                        {
                            Ok((code, body)) => tool_text_result(&format!("HTTP {code}: {body}"), code != 200),
                            Err(e) => tool_text_result(&format!("Embed error: {e}"), true),
                        }
                    }
                }
                "nmi_strip_domain_jargon" => {
                    let text = extract_json_string(trimmed, "text").unwrap_or_default();
                    tool_text_result(&strip_domain_jargon_full(&text), false)
                }
                "nmi_token_jaccard" => {
                    let a = extract_json_string(trimmed, "a").unwrap_or_default();
                    let b = extract_json_string(trimmed, "b").unwrap_or_default();
                    let jac = token_jaccard(&a, &b);
                    tool_text_result(&format!("{{\"token_jaccard\":{jac:.6}}}"), false)
                }
                "nmi_eval_roc_auc" => {
                    let pos = extract_json_f64_array(trimmed, "pos");
                    let neg = extract_json_f64_array(trimmed, "neg");
                    if pos.is_empty() || neg.is_empty() {
                        tool_text_result("Both 'pos' and 'neg' numeric arrays are required", true)
                    } else {
                        let r = eval_roc_auc(&pos, &neg);
                        tool_text_result(
                            &format!(
                                "{{\"auroc\":{:.6},\"mean_pos\":{:.6},\"mean_neg\":{:.6},\"separation\":{:.6},\"n_pos\":{},\"n_neg\":{}}}",
                                r.auroc, r.mean_pos, r.mean_neg, r.separation, r.n_pos, r.n_neg
                            ),
                            false,
                        )
                    }
                }
                "nmi_watchdog_eval" => {
                    let temp_c = extract_json_number(trimmed, "temp_c").unwrap_or(52.0) as f32;
                    let aer = extract_json_number(trimmed, "aer_errors").unwrap_or(0.0).max(0.0) as u64;
                    let unidx = extract_json_number(trimmed, "unindexed_papers").unwrap_or(0.0).max(0.0) as u64;
                    let thresh = extract_json_number(trimmed, "drift_threshold").unwrap_or(25.0).max(0.0) as u64;
                    let v = evaluate_watchdog(&HardwareSnapshot {
                        coproc_reachable: true,
                        max_temp_c: temp_c,
                        total_aer_errors: aer,
                        combined_power_w: 98.0,
                        unindexed_papers: unidx,
                        missing_spaces: 0,
                        drift_threshold: thresh,
                    });
                    tool_text_result(
                        &format!(
                            "{{\"overall\":\"{:?}\",\"should_sync\":{},\"alerts\":{},\"exit_code\":{}}}",
                            v.overall,
                            v.should_sync,
                            v.alerts.len(),
                            v.exit_code
                        ),
                        false,
                    )
                }
                _ => return Some(rpc_err(&id_raw, -32601, &format!("Unknown tool: {name}"))),
            };
            Some(rpc_ok(&id_raw, &result))
        }
        _ => Some(rpc_err(&id_raw, -32601, &format!("Method not found: {method}"))),
    }
}

/// Run the blocking line-delimited JSON-RPC 2.0 MCP `stdio` server loop.
pub fn serve_stdio(default_url: &str, default_token: &str) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    for line_res in stdin.lock().lines() {
        let line = line_res?;
        if let Some(resp) = handle_mcp_line(&line, default_url, default_token) {
            writeln!(out, "{resp}")?;
            out.flush()?;
        }
    }
    Ok(())
}
