//! Ratatui rendering for the Neural NMI Interactive Discovery Workbench
//! (Tenstorrent Grayskull Telemetry + Watchdog + 7-Space Index + Selectable Hit Bench & Modal).

use ratatui::{
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Clear, Paragraph, Wrap},
    Frame,
};

use crate::neural_nmi::NmiQueryMode;
use crate::state::App;
use crate::theme::{
    fancy_block, DIM_GREY, NEON_CYAN, NEON_GREEN, NEON_MAGENTA, NEON_ORANGE, NEON_YELLOW,
};

pub(crate) fn draw_neural_nmi(f: &mut Frame, app: &App, area: Rect) {
    let nmi = &app.neural_nmi;
    let top_h = if area.height < 24 { 10 } else { 13 };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(top_h), // Top: Grayskull Telemetry + 7-Space Index Coverage
            Constraint::Min(4),        // Mid: Live NMI Discovery Workbench
            Constraint::Length(3),     // Bottom: Interactive Controls / Query Bar
        ])
        .split(area);

    let top_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(chunks[0]);

    // ── Top Left: Tenstorrent Grayskull Dual-Card Coprocessor Telemetry + Watchdog ──
    let coproc_badge = if nmi.coproc_reachable {
        Span::styled(
            "● ONLINE",
            Style::default().fg(NEON_GREEN).add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(
            "○ OFFLINE",
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        )
    };
    let wd_badge = match nmi.watchdog_status.as_str() {
        "ok" => Span::styled("  [WD: OK]", Style::default().fg(NEON_GREEN)),
        "warning" => Span::styled(
            "  [WD: WARN]",
            Style::default().fg(NEON_ORANGE).add_modifier(Modifier::BOLD),
        ),
        "critical" => Span::styled(
            "  [WD: CRIT]",
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        ),
        _ => Span::styled("  [WD: --]", Style::default().fg(DIM_GREY)),
    };
    let debias_badge = if nmi.domain_debiasing_ready {
        Span::styled("ABTT ✓", Style::default().fg(NEON_GREEN))
    } else {
        Span::styled("no ABTT", Style::default().fg(DIM_GREY))
    };

    let mut left_lines = vec![
        Line::from(vec![
            Span::styled("  Coprocessor: ", Style::default().fg(NEON_YELLOW)),
            coproc_badge,
            wd_badge,
        ]),
        Line::from(vec![
            Span::styled("  LAN Endpoint:", Style::default().fg(NEON_YELLOW)),
            Span::styled(format!(" {}", nmi.coproc_url), Style::default().fg(NEON_CYAN)),
        ]),
        Line::from(vec![
            Span::styled("  Encoder:     ", Style::default().fg(NEON_YELLOW)),
            Span::raw(format!(
                " {} ({} · {}-d)  ",
                nmi.model, nmi.precision_profile, nmi.embedding_dim
            )),
            debias_badge,
        ]),
    ];

    if nmi.cards.is_empty() {
        left_lines.push(Line::from(Span::styled(
            "  Cards:        (press F5 to probe spinoza hwmon telemetry)",
            Style::default().fg(DIM_GREY),
        )));
    } else {
        for c in &nmi.cards {
            let aer_style = if c.aer_total == 0 {
                Style::default().fg(NEON_GREEN)
            } else {
                Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)
            };
            let grid_short = c.grid.split_whitespace().next().unwrap_or("");
            left_lines.push(Line::from(vec![
                Span::styled(
                    format!("  dev{} {} [{}]: ", c.device_id, c.board, grid_short),
                    Style::default().fg(NEON_CYAN),
                ),
                Span::raw(format!(
                    "{:.1}°C · {:.1}W · {:.0}MHz · ",
                    c.temp_c, c.power_w, c.aiclk_mhz
                )),
                Span::styled(format!("AER={}", c.aer_total), aer_style),
            ]));
        }
    }

    left_lines.push(Line::from(vec![
        Span::styled("  Combined:    ", Style::default().fg(NEON_YELLOW)),
        Span::raw(format!(
            " {:.1} W · q={} · emb={} (e150:{} / e75:{})",
            nmi.combined_card_power_w,
            nmi.queue_depth,
            nmi.total_embedded_passages,
            nmi.e150_passages,
            nmi.e75_passages
        )),
    ]));
    left_lines.push(Line::from(vec![
        Span::styled("  Last Sync:   ", Style::default().fg(NEON_YELLOW)),
        Span::raw(format!(
            " {:.1}s · {:.0} vec/s · {:.3} Wh (NVIDIA GPUs free)",
            nmi.last_run_wall_s, nmi.last_run_pps, nmi.last_run_energy_wh
        )),
    ]));
    if let Some(alert0) = nmi.watchdog_alerts.first() {
        left_lines.push(Line::from(Span::styled(
            format!("  ⚠ {}", alert0),
            Style::default().fg(NEON_ORANGE),
        )));
    } else if let Some(err) = &nmi.probe_error {
        left_lines.push(Line::from(Span::styled(
            format!("  ⚠ {}", err),
            Style::default().fg(NEON_ORANGE),
        )));
    }

    let left_border = match nmi.watchdog_status.as_str() {
        "critical" => Color::Red,
        "warning" => NEON_ORANGE,
        _ => NEON_GREEN,
    };
    let left_p = Paragraph::new(left_lines)
        .wrap(Wrap { trim: false })
        .block(fancy_block(" Tenstorrent Grayskull Coprocessor (spinoza) ", left_border));
    f.render_widget(left_p, top_cols[0]);

    // ── Top Right: 7-Space Persistent NMI Vector Store & Reindex Job ──
    let job_span = if nmi.reindex_active {
        Span::styled(
            format!(
                "● RUNNING {} ({}/{} · {:.0} pass/s)",
                nmi.reindex_active_space, nmi.reindex_done, nmi.reindex_total, nmi.reindex_pps
            ),
            Style::default().fg(NEON_MAGENTA).add_modifier(Modifier::BOLD),
        )
    } else if nmi.reindex_state == "completed" {
        Span::styled("● READY (auto-sync 30m)", Style::default().fg(NEON_GREEN))
    } else if nmi.reindex_state == "failed" || nmi.reindex_state == "interrupted" {
        Span::styled(
            format!("⚠ {}", nmi.reindex_state.to_uppercase()),
            Style::default().fg(NEON_ORANGE),
        )
    } else {
        Span::styled(nmi.reindex_state.clone(), Style::default().fg(DIM_GREY))
    };

    let mut right_lines = vec![
        Line::from(vec![
            Span::styled("  Coverage: ", Style::default().fg(NEON_YELLOW)),
            Span::styled(
                format!(
                    "{} vecs · {:.1} MB · {:.1}% of {} papers",
                    nmi.total_vectors,
                    nmi.total_disk_mb,
                    nmi.abstract_coverage_pct,
                    nmi.corpus_papers_total
                ),
                Style::default().fg(NEON_CYAN),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Job:      ", Style::default().fg(NEON_YELLOW)),
            job_span,
        ]),
    ];

    for sp in &nmi.spaces {
        let mark = if sp.indexed { "●" } else { "○" };
        let mark_style = if sp.indexed {
            Style::default().fg(NEON_GREEN)
        } else {
            Style::default().fg(DIM_GREY)
        };
        right_lines.push(Line::from(vec![
            Span::styled(format!("  {} ", mark), mark_style),
            Span::styled(format!("{:<16}", sp.name), Style::default().fg(Color::White)),
            Span::styled(format!("{:>8} vecs", sp.count), Style::default().fg(NEON_CYAN)),
            Span::raw(format!("  {:>6.1} MB", sp.disk_mb)),
            Span::styled(
                if sp.pass_per_sec > 0.0 {
                    format!("  ({:.0}/s)", sp.pass_per_sec)
                } else {
                    String::new()
                },
                Style::default().fg(DIM_GREY),
            ),
        ]));
    }
    if let Some(err) = &nmi.reindex_error {
        right_lines.push(Line::from(Span::styled(
            format!("  ⚠ Job error: {}", err),
            Style::default().fg(Color::Red),
        )));
    }

    let right_p = Paragraph::new(right_lines)
        .wrap(Wrap { trim: false })
        .block(fancy_block(" 7-Space Neural Mechanism Index (NMI) ", NEON_CYAN));
    f.render_widget(right_p, top_cols[1]);

    // ── Middle: Live NMI Discovery Workbench (Selectable Hits + Pivots) ──
    let mut mode_spans = vec![Span::styled(" Modes: ", Style::default().fg(NEON_YELLOW))];
    for (idx, m) in NmiQueryMode::ALL.iter().enumerate() {
        let active = *m == nmi.mode;
        let style = if active {
            Style::default()
                .fg(Color::Black)
                .bg(NEON_CYAN)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(DIM_GREY)
        };
        mode_spans.push(Span::styled(format!("[{}]{}", idx + 1, m.label()), style));
        mode_spans.push(Span::raw(" "));
    }
    if !nmi.source_domain_input.is_empty() {
        mode_spans.push(Span::styled(
            format!(" dom={}", nmi.source_domain_input),
            Style::default().fg(NEON_YELLOW),
        ));
    }

    let mut mid_lines = vec![Line::from(mode_spans)];
    if !nmi.query_latency_note.is_empty() {
        let mut info = format!("  ▸ {}", nmi.query_latency_note);
        if !nmi.result_header.is_empty() {
            info.push_str(&format!("  |  {}", nmi.result_header));
        }
        mid_lines.push(Line::from(Span::styled(info, Style::default().fg(NEON_GREEN))));
    }

    if !nmi.result_items.is_empty() {
        let sel = nmi.selected_idx.min(nmi.result_items.len().saturating_sub(1));
        let visible_items = ((chunks[1].height.saturating_sub(5)) / 2).max(1) as usize;
        let start_idx = if sel >= visible_items {
            sel + 1 - visible_items
        } else {
            0
        };
        for (idx, item) in nmi.result_items.iter().enumerate().skip(start_idx).take(visible_items + 1) {
            let is_sel = idx == sel;
            let prefix = if is_sel { "▸ " } else { "  " };
            let head_style = if is_sel {
                Style::default()
                    .fg(Color::Black)
                    .bg(NEON_CYAN)
                    .add_modifier(Modifier::BOLD)
            } else if item.highlight_warn {
                Style::default().fg(NEON_ORANGE)
            } else if item.highlight_novel {
                Style::default().fg(NEON_GREEN)
            } else {
                Style::default().fg(Color::White)
            };
            mid_lines.push(Line::from(Span::styled(
                format!("{}{}", prefix, item.headline),
                head_style,
            )));
            if !item.subline.is_empty() {
                mid_lines.push(Line::from(Span::styled(
                    format!("      {}", item.subline),
                    Style::default().fg(DIM_GREY),
                )));
            }
        }
    } else if !nmi.query_result_lines.is_empty() {
        let clamped_scroll = nmi
            .result_scroll
            .min(nmi.query_result_lines.len().saturating_sub(1));
        for line in nmi.query_result_lines.iter().skip(clamped_scroll) {
            let style = if line.starts_with("⚠") || line.starts_with("MCP error") {
                Style::default().fg(NEON_ORANGE)
            } else {
                Style::default().fg(Color::White)
            };
            mid_lines.push(Line::from(Span::styled(format!("  {}", line), style)));
        }
    } else {
        mid_lines.push(Line::from(""));
        mid_lines.push(Line::from(Span::styled(
            format!(
                "  Press Enter to run {}(\"{}\"), or [7] Bridges · [8] Discovery Dossier · [9] Mathematical Atlas!",
                nmi.mode.tool_name(),
                nmi.query_input
            ),
            Style::default().fg(DIM_GREY),
        )));
        mid_lines.push(Line::from(Span::styled(
            "  Workbench: ↑/↓ Select · [o/Space] Inspect Modal · [c] Cross-Domain · [v] Counterev · [p] Compose · [E] Export MD",
            Style::default().fg(DIM_GREY),
        )));
    }

    let mid_p = Paragraph::new(mid_lines)
        .wrap(Wrap { trim: false })
        .block(fancy_block(
            " Live NMI Discovery Workbench (↑/↓ select · o inspect · c/v/p pivot · E export) ",
            NEON_MAGENTA,
        ));
    f.render_widget(mid_p, chunks[1]);

    // ── Bottom: Interactive Controls / Query / Domain Filter Bar ──
    let bar_text = if nmi.editing_query {
        Line::from(vec![
            Span::styled(
                format!(" {}> ", nmi.mode.label()),
                Style::default().fg(NEON_MAGENTA).add_modifier(Modifier::BOLD),
            ),
            Span::styled(nmi.query_input.clone(), Style::default().fg(Color::White)),
            Span::styled("▌  (Enter: run · Ctrl+U: clear · Esc: cancel)", Style::default().fg(DIM_GREY)),
        ])
    } else if nmi.editing_domain {
        Line::from(vec![
            Span::styled(
                " domain_filter> ",
                Style::default().fg(NEON_YELLOW).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                nmi.source_domain_input.clone(),
                Style::default().fg(Color::White),
            ),
            Span::styled("▌  (Enter: apply & run · Ctrl+U: clear · Esc: cancel)", Style::default().fg(DIM_GREY)),
        ])
    } else {
        Line::from(vec![
            Span::styled(" [1-9]", Style::default().fg(NEON_CYAN)),
            Span::raw("Mode "),
            Span::styled("[/]", Style::default().fg(NEON_MAGENTA)),
            Span::raw("Query "),
            Span::styled("[D]", Style::default().fg(NEON_YELLOW)),
            Span::raw("Dom "),
            Span::styled("[Enter]", Style::default().fg(NEON_GREEN)),
            Span::raw("Run "),
            Span::styled("[o]", Style::default().fg(NEON_CYAN)),
            Span::raw("Inspect "),
            Span::styled("[c/v/p]", Style::default().fg(NEON_GREEN)),
            Span::raw("Pivot "),
            Span::styled("[E]", Style::default().fg(NEON_CYAN)),
            Span::raw("Export "),
            Span::styled("[I]", Style::default().fg(NEON_YELLOW)),
            Span::raw("Delta "),
            Span::styled("[R]", Style::default().fg(NEON_ORANGE)),
            Span::raw("Full "),
            Span::styled("[X]", Style::default().fg(Color::Red)),
            Span::raw("Stop "),
            Span::styled("[F5]", Style::default().fg(NEON_CYAN)),
            Span::raw("Probe"),
        ])
    };
    let bar_border = if nmi.editing_query {
        NEON_MAGENTA
    } else if nmi.editing_domain {
        NEON_YELLOW
    } else {
        NEON_GREEN
    };
    let bar = Paragraph::new(bar_text).block(fancy_block(" Neural NMI Controls ", bar_border));
    f.render_widget(bar, chunks[2]);

    // ── Optional Hit Detail Inspector Modal ──
    if nmi.detail_open {
        if let Some(item) = nmi.selected_item() {
            draw_nmi_detail_modal(f, item, area);
        }
    }
}

fn draw_nmi_detail_modal(f: &mut Frame, item: &crate::neural_nmi::NmiResultItem, area: Rect) {
    let w = 86.min(area.width.saturating_sub(4));
    let h = 18.min(area.height.saturating_sub(4));
    if w < 24 || h < 8 {
        return;
    }
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    let popup = Rect::new(x, y, w, h);

    let mut lines = vec![
        Line::from(Span::styled(
            item.title.clone(),
            Style::default().fg(NEON_CYAN).add_modifier(Modifier::BOLD),
        )),
        Line::from(vec![
            Span::styled("Score: ", Style::default().fg(NEON_YELLOW)),
            Span::raw(item.score_badge.clone()),
            Span::styled("   Discipline: ", Style::default().fg(NEON_YELLOW)),
            Span::raw(if item.discipline.is_empty() {
                "-".to_string()
            } else {
                item.discipline.clone()
            }),
            Span::styled("   ID: ", Style::default().fg(NEON_YELLOW)),
            Span::raw(if item.mechanism_id.is_empty() {
                "-".to_string()
            } else {
                item.mechanism_id.clone()
            }),
        ]),
    ];
    if !item.citation_hops.is_empty() {
        lines.push(Line::from(vec![
            Span::styled("Citation Hops: ", Style::default().fg(NEON_YELLOW)),
            Span::styled(item.citation_hops.clone(), Style::default().fg(NEON_GREEN)),
        ]));
    }
    if !item.equations.is_empty() {
        lines.push(Line::from(vec![
            Span::styled("Equations: ", Style::default().fg(NEON_MAGENTA)),
            Span::raw(item.equations.join("  ;  ")),
        ]));
    }
    if !item.invariants.is_empty() {
        lines.push(Line::from(vec![
            Span::styled("Invariants: ", Style::default().fg(NEON_GREEN)),
            Span::raw(item.invariants.join(", ")),
        ]));
    }
    lines.push(Line::from(""));
    if !item.snippet.is_empty() {
        lines.push(Line::from(Span::styled(
            item.snippet.clone(),
            Style::default().fg(Color::White),
        )));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(vec![
        Span::styled("[c]", Style::default().fg(NEON_GREEN).add_modifier(Modifier::BOLD)),
        Span::raw(" Cross-Domain  "),
        Span::styled("[v]", Style::default().fg(NEON_ORANGE).add_modifier(Modifier::BOLD)),
        Span::raw(" Counterevidence  "),
        Span::styled("[p]", Style::default().fg(NEON_CYAN).add_modifier(Modifier::BOLD)),
        Span::raw(" Compose  "),
        Span::styled("[↑/↓]", Style::default().fg(NEON_YELLOW)),
        Span::raw(" Prev/Next  "),
        Span::styled("[Esc]", Style::default().fg(Color::Red)),
        Span::raw(" Close"),
    ]));

    f.render_widget(Clear, popup);
    let modal = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .block(fancy_block(" Inspect NMI Hit (Interactive Pivot) ", NEON_CYAN));
    f.render_widget(modal, popup);
}
