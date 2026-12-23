//! Ratatui rendering for the Neural NMI tab (Tenstorrent Grayskull Coprocessor + 7-Space Index).

use ratatui::{
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Wrap},
    Frame,
};

use crate::neural_nmi::NmiQueryMode;
use crate::state::App;
use crate::theme::{fancy_block, DIM_GREY, NEON_CYAN, NEON_GREEN, NEON_MAGENTA, NEON_ORANGE, NEON_YELLOW};

pub(crate) fn draw_neural_nmi(f: &mut Frame, app: &App, area: Rect) {
    let nmi = &app.neural_nmi;
    let top_h = if area.height < 24 { 10 } else { 13 };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(top_h), // Top: Grayskull Telemetry + 7-Space Index Coverage
            Constraint::Min(4),        // Mid: Live NMI Discovery Bench
            Constraint::Length(3),     // Bottom: Interactive Controls / Query Bar
        ])
        .split(area);

    let top_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(chunks[0]);

    // ── Top Left: Tenstorrent Grayskull Dual-Card Coprocessor Telemetry ──
    let coproc_badge = if nmi.coproc_reachable {
        Span::styled(
            "● ONLINE (Dual Grayskull)",
            Style::default().fg(NEON_GREEN).add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(
            "○ UNREACHABLE",
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        )
    };
    let debias_badge = if nmi.domain_debiasing_ready {
        Span::styled("ABTT ACTIVE ✓", Style::default().fg(NEON_GREEN))
    } else {
        Span::styled("not built", Style::default().fg(DIM_GREY))
    };

    let mut left_lines = vec![
        Line::from(vec![
            Span::styled("  Coprocessor: ", Style::default().fg(NEON_YELLOW)),
            coproc_badge,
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
                Style::default().fg(Color::Red)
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
            " {:.1} W cards · queue={} · embedded={} (e150:{} / e75:{})",
            nmi.combined_card_power_w,
            nmi.queue_depth,
            nmi.total_embedded_passages,
            nmi.e150_passages,
            nmi.e75_passages
        )),
    ]));
    left_lines.push(Line::from(vec![
        Span::styled("  Last Build:  ", Style::default().fg(NEON_YELLOW)),
        Span::raw(format!(
            " {:.1}s · {:.0} vec/s · {:.2} Wh (NVIDIA GPUs 100% free!)",
            nmi.last_run_wall_s, nmi.last_run_pps, nmi.last_run_energy_wh
        )),
    ]));
    if let Some(err) = &nmi.probe_error {
        left_lines.push(Line::from(Span::styled(
            format!("  ⚠ {}", err),
            Style::default().fg(NEON_ORANGE),
        )));
    }

    let left_p = Paragraph::new(left_lines)
        .wrap(Wrap { trim: false })
        .block(fancy_block(" Tenstorrent Grayskull Coprocessor (spinoza) ", NEON_GREEN));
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
        Span::styled("● READY (completed)", Style::default().fg(NEON_GREEN))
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

    // ── Middle: Live NMI Discovery Bench ──
    let mut mode_spans = vec![Span::styled("  Modes: ", Style::default().fg(NEON_YELLOW))];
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
        mode_spans.push(Span::styled(format!(" [{}]{} ", idx + 1, m.label()), style));
        mode_spans.push(Span::raw(" "));
    }

    let mut mid_lines = vec![Line::from(mode_spans)];
    if !nmi.query_latency_note.is_empty() {
        mid_lines.push(Line::from(Span::styled(
            format!("  ▸ {}", nmi.query_latency_note),
            Style::default().fg(NEON_GREEN),
        )));
    }
    mid_lines.push(Line::from(""));

    if nmi.query_result_lines.is_empty() {
        mid_lines.push(Line::from(Span::styled(
            format!(
                "  Press Enter to run {}(\"{}\") live on Dual Grayskull, or '/' to type a custom query.",
                nmi.mode.label(),
                nmi.query_input
            ),
            Style::default().fg(DIM_GREY),
        )));
        mid_lines.push(Line::from(Span::styled(
            "  Keys [1]-[6] or [m] switch between neural_search, mechanism_similarity, cross_domain_search,",
            Style::default().fg(DIM_GREY),
        )));
        mid_lines.push(Line::from(Span::styled(
            "  counterevidence_search, composition_candidates, and equations.",
            Style::default().fg(DIM_GREY),
        )));
    } else {
        let clamped_scroll = nmi
            .result_scroll
            .min(nmi.query_result_lines.len().saturating_sub(1));
        for line in nmi.query_result_lines.iter().skip(clamped_scroll) {
            let style = if line.starts_with("⚠") || line.starts_with("MCP error") {
                Style::default().fg(NEON_ORANGE)
            } else if line.contains("★NOVEL") || line.contains("[CROSS-DOMAIN]") || line.contains("✓FORMAL") {
                Style::default().fg(NEON_GREEN)
            } else if line.starts_with("      ") {
                Style::default().fg(DIM_GREY)
            } else {
                Style::default().fg(Color::White)
            };
            mid_lines.push(Line::from(Span::styled(format!("  {}", line), style)));
        }
    }

    let mid_p = Paragraph::new(mid_lines)
        .wrap(Wrap { trim: false })
        .block(fancy_block(
            " Live Neural Mechanism Index Discovery Bench (↑/↓ scroll) ",
            NEON_MAGENTA,
        ));
    f.render_widget(mid_p, chunks[1]);

    // ── Bottom: Interactive Controls / Query Bar ──
    let bar_text = if nmi.editing_query {
        Line::from(vec![
            Span::styled(
                format!(" {}> ", nmi.mode.label()),
                Style::default().fg(NEON_MAGENTA).add_modifier(Modifier::BOLD),
            ),
            Span::styled(nmi.query_input.clone(), Style::default().fg(Color::White)),
            Span::styled("▌  (Enter: run on Grayskull · Esc: cancel)", Style::default().fg(DIM_GREY)),
        ])
    } else {
        Line::from(vec![
            Span::styled(" [1-6/m]", Style::default().fg(NEON_CYAN)),
            Span::raw("Mode "),
            Span::styled("[/]", Style::default().fg(NEON_MAGENTA)),
            Span::raw(format!("Query(\"{}\") ", nmi.query_input)),
            Span::styled("[Enter]", Style::default().fg(NEON_GREEN)),
            Span::raw("Run "),
            Span::styled("[R]", Style::default().fg(NEON_ORANGE)),
            Span::raw("Reindex-All "),
            Span::styled("[N]", Style::default().fg(NEON_YELLOW)),
            Span::raw("Rebuild-NMI "),
            Span::styled("[X]", Style::default().fg(Color::Red)),
            Span::raw("Cancel "),
            Span::styled("[F5]", Style::default().fg(NEON_CYAN)),
            Span::raw("Refresh"),
        ])
    };
    let bar_border = if nmi.editing_query { NEON_MAGENTA } else { NEON_GREEN };
    let bar = Paragraph::new(bar_text).block(fancy_block(" Neural NMI Controls ", bar_border));
    f.render_widget(bar, chunks[2]);
}
