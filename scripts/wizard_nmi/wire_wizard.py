#!/usr/bin/env python3
"""Clean, idempotent wiring of the Neural NMI tab into the Rust Ratatui paper-wizard."""
from pathlib import Path

WIZ = Path("/home/jeb/programs/python_programs/paper_processor/wizard")


def patch(rel: str, old: str, new: str, sentinel: str) -> None:
    p = WIZ / rel
    txt = p.read_text(encoding="utf-8")
    if sentinel in txt:
        print(f"  [already patched] {rel}")
        return
    if old not in txt:
        raise RuntimeError(f"Anchor not found in {rel}:\n{old[:200]}")
    p.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"  [patched] {rel}")


def main() -> None:
    # 1. src/env.rs — add Accept header so pgis_post_json also works seamlessly with MCP Streamable HTTP (/mcp)
    patch(
        "src/env.rs",
        '''            "-H",
            "Content-Type: application/json",
            "-K",''',
        '''            "-H",
            "Content-Type: application/json",
            "-H",
            "Accept: application/json, text/event-stream",
            "-K",''',
        "Accept: application/json, text/event-stream",
    )
    patch(
        "src/env.rs",
        '''    let resp = agent
        .post(&url)
        .set("Authorization", &format!("Bearer {}", token))
        .send_json(payload.clone())''',
        '''    let resp = agent
        .post(&url)
        .set("Authorization", &format!("Bearer {}", token))
        .set("Accept", "application/json, text/event-stream")
        .send_json(payload.clone())''',
        '.set("Accept", "application/json, text/event-stream")',
    )

    # 2. src/state.rs — add Neural NMI tab (index 12, before Help at 13) & neural_nmi state field
    patch(
        "src/state.rs",
        '''use crate::intelligence::IntelligenceState;
use crate::performance::PerformanceState;''',
        '''use crate::intelligence::IntelligenceState;
use crate::neural_nmi::NeuralNmiState;
use crate::performance::PerformanceState;''',
        "use crate::neural_nmi::NeuralNmiState;",
    )
    patch(
        "src/state.rs",
        '''    "Codebase",
    "Help",
];''',
        '''    "Codebase",
    "Neural NMI",
    "Help",
];''',
        '"Neural NMI",',
    )
    patch(
        "src/state.rs",
        '''    pub(crate) intelligence: IntelligenceState,
    pub(crate) consolidation: ConsolidationState,''',
        '''    pub(crate) intelligence: IntelligenceState,
    pub(crate) neural_nmi: NeuralNmiState,
    pub(crate) consolidation: ConsolidationState,''',
        "pub(crate) neural_nmi: NeuralNmiState,",
    )
    patch(
        "src/state.rs",
        '''            intelligence: IntelligenceState::default(),
            consolidation: ConsolidationState::default(),''',
        '''            intelligence: IntelligenceState::default(),
            neural_nmi: NeuralNmiState::default(),
            consolidation: ConsolidationState::default(),''',
        "neural_nmi: NeuralNmiState::default(),",
    )

    # 3. src/main.rs — declare mod neural_nmi and auto-poll active NMI reindex on tick
    patch(
        "src/main.rs",
        '''mod intelligence;
mod performance;''',
        '''mod intelligence;
mod neural_nmi;
mod performance;''',
        "mod neural_nmi;",
    )
    patch(
        "src/main.rs",
        '''    poll_backup_job(app);
    poll_performance_tasks(app);''',
        '''    poll_backup_job(app);
    poll_performance_tasks(app);
    if app.tab == 12 && app.neural_nmi.reindex_active {
        let should_poll = app
            .neural_nmi
            .last_checked
            .map(|t| t.elapsed() >= Duration::from_secs(2))
            .unwrap_or(true);
        if should_poll {
            crate::neural_nmi::probe_neural_nmi(&mut app.neural_nmi);
        }
    }''',
        "crate::neural_nmi::probe_neural_nmi",
    )

    # 4. src/input/mod.rs — route keys, query input, lazy first-visit probe, and F5 refresh for tab 12
    patch(
        "src/input/mod.rs",
        '''use crate::intelligence::{handle_intelligence_key, handle_intelligence_query_input, probe_intelligence};
use crate::performance::{handle_performance_key, probe_performance};''',
        '''use crate::intelligence::{handle_intelligence_key, handle_intelligence_query_input, probe_intelligence};
use crate::neural_nmi::{handle_neural_nmi_key, handle_neural_nmi_query_input, probe_neural_nmi};
use crate::performance::{handle_performance_key, probe_performance};''',
        "handle_neural_nmi_key",
    )
    patch(
        "src/input/mod.rs",
        '''    if app.tab == 11 && app.codebase.editing_filter {
        handle_codebase_filter_input(app, k);
        return Ok(());
    }''',
        '''    if app.tab == 11 && app.codebase.editing_filter {
        handle_codebase_filter_input(app, k);
        return Ok(());
    }

    if app.tab == 12 && app.neural_nmi.editing_query {
        handle_neural_nmi_query_input(app, k);
        return Ok(());
    }''',
        "app.neural_nmi.editing_query",
    )
    patch(
        "src/input/mod.rs",
        '''        10 => handle_performance_key(app, k),
        11 => handle_codebase_key(app, k),
        _ => {}''',
        '''        10 => handle_performance_key(app, k),
        11 => handle_codebase_key(app, k),
        12 => handle_neural_nmi_key(app, k),
        _ => {}''',
        "12 => handle_neural_nmi_key(app, k),",
    )
    patch(
        "src/input/mod.rs",
        '''        10 if app.performance.last_checked.is_none() => probe_performance(&mut app.performance),
        11 if app.codebase.last_checked.is_none() => probe_codebase(&mut app.codebase),
        _ => {}''',
        '''        10 if app.performance.last_checked.is_none() => probe_performance(&mut app.performance),
        11 if app.codebase.last_checked.is_none() => probe_codebase(&mut app.codebase),
        12 if app.neural_nmi.last_checked.is_none() => probe_neural_nmi(&mut app.neural_nmi),
        _ => {}''',
        "12 if app.neural_nmi.last_checked.is_none()",
    )
    patch(
        "src/input/mod.rs",
        '''        11 => {
            probe_codebase(&mut app.codebase);
            app.status_msg = format!(
                "Codebase re-indexed: {} files · {} LOC.",
                app.codebase.index.total_files, app.codebase.index.total_loc
            );
        }''',
        '''        11 => {
            probe_codebase(&mut app.codebase);
            app.status_msg = format!(
                "Codebase re-indexed: {} files · {} LOC.",
                app.codebase.index.total_files, app.codebase.index.total_loc
            );
        }
        12 => {
            probe_neural_nmi(&mut app.neural_nmi);
            app.status_msg = format!(
                "Neural NMI re-probed: {} vectors ({} Grayskull).",
                app.neural_nmi.total_vectors,
                if app.neural_nmi.coproc_reachable { "ONLINE" } else { "offline" }
            );
        }''',
        "Neural NMI re-probed:",
    )

    # 5. src/ui/mod.rs — wire draw_neural_nmi on tab 12, shift Help to tab 13
    patch(
        "src/ui/mod.rs",
        '''mod intelligence;
mod overlays;''',
        '''mod intelligence;
mod neural_nmi;
mod overlays;''',
        "mod neural_nmi;",
    )
    patch(
        "src/ui/mod.rs",
        '''use intelligence::draw_intelligence;
use overlays::''',
        '''use intelligence::draw_intelligence;
use neural_nmi::draw_neural_nmi;
use overlays::''',
        "use neural_nmi::draw_neural_nmi;",
    )
    patch(
        "src/ui/mod.rs",
        '''        11 => draw_codebase(f, app, vchunks[1]),
        12 => draw_help(f, app, vchunks[1]),''',
        '''        11 => draw_codebase(f, app, vchunks[1]),
        12 => draw_neural_nmi(f, app, vchunks[1]),
        13 => draw_help(f, app, vchunks[1]),''',
        "12 => draw_neural_nmi(f, app, vchunks[1]),",
    )

    # 6. src/ui/intelligence.rs — show compact Neural NMI summary hint inside Intelligence tab too
    patch(
        "src/ui/intelligence.rs",
        '''        Line::from(vec![
            Span::styled("  Capabilities: ", Style::default().fg(NEON_YELLOW)),
            Span::styled(
                if intel.capabilities.is_empty() {
                    "—".into()
                } else {
                    intel.capabilities.join(", ")
                },
                Style::default().fg(DIM_GREY),
            ),
        ]),''',
        '''        Line::from(vec![
            Span::styled("  Capabilities: ", Style::default().fg(NEON_YELLOW)),
            Span::styled(
                if intel.capabilities.is_empty() {
                    "—".into()
                } else {
                    format!("{} tools ({})", intel.capabilities.len(), intel.capabilities.join(", "))
                },
                Style::default().fg(DIM_GREY),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Neural NMI:   ", Style::default().fg(NEON_YELLOW)),
            Span::styled(
                if app.neural_nmi.total_vectors > 0 {
                    format!(
                        "{} vecs · Grayskull {:.0}W (see Neural NMI tab)",
                        app.neural_nmi.total_vectors, app.neural_nmi.combined_card_power_w
                    )
                } else {
                    "Dual Grayskull e150+e75 · open Neural NMI tab".into()
                },
                Style::default().fg(NEON_CYAN),
            ),
        ]),''',
        "  Neural NMI:   ",
    )

    # 7. src/ui/overlays.rs — update Help tab & ? popup overlay for 14 tabs including Neural NMI
    patch(
        "src/ui/overlays.rs",
        '''            "paper-wizard — 12-Tab Keybindings Reference",''',
        '''            "paper-wizard — 14-Tab Keybindings Reference",''',
        "14-Tab Keybindings Reference",
    )
    patch(
        "src/ui/overlays.rs",
        '''        kv("   Tab / Shift-Tab", "switch panels (12 tabs)"),''',
        '''        kv("   Tab / Shift-Tab", "switch panels (14 tabs)"),''',
        "switch panels (14 tabs)",
    )
    patch(
        "src/ui/overlays.rs",
        '''        Line::from(" Codebase panel (Interactive 3-Pane Architecture & Symbol Scope Explorer)"),
        kv("   ←/→ · h/l      ", "switch pane: Subsystems ↔ Modules/Files ↔ Function Scope / Source"),
        kv("   ↑/↓ · j/k      ", "traverse subsystems, files, symbols, or scroll source preview"),
        kv("   Enter · v      ", "drill in / jump to symbol line in source · toggle symbols ↔ source"),
        kv("   / · Esc · F5   ", "live search files & features · clear/step back · rescan repo"),''',
        '''        Line::from(" Codebase panel (Interactive 3-Pane Architecture & Symbol Scope Explorer)"),
        kv("   ←/→ · h/l      ", "switch pane: Subsystems ↔ Modules/Files ↔ Function Scope / Source"),
        kv("   ↑/↓ · j/k      ", "traverse subsystems, files, symbols, or scroll source preview"),
        kv("   Enter · v      ", "drill in / jump to symbol line in source · toggle symbols ↔ source"),
        kv("   / · Esc · F5   ", "live search files & features · clear/step back · rescan repo"),
        Line::from(""),
        Line::from(" Neural NMI panel (Dual Tenstorrent Grayskull e150 + e75 Coprocessor)"),
        kv("   1-6 / m        ", "switch mode (neural/mech/cross-domain/counterev/composition/eq)"),
        kv("   / · Enter · ↑/↓", "edit query · execute live on Grayskull · scroll results"),
        kv("   R · N · X · F5 ", "reindex all 7 spaces · rebuild NMI · cancel job · live hwmon"),''',
        "Neural NMI panel (Dual Tenstorrent Grayskull",
    )
    patch(
        "src/ui/overlays.rs",
        '''    let h = 21.min(area.height.saturating_sub(4));''',
        '''    let h = 22.min(area.height.saturating_sub(4));''',
        "let h = 22.min(",
    )
    patch(
        "src/ui/overlays.rs",
        '''            "paper-wizard — 13-tab quick keys",''',
        '''            "paper-wizard — 14-tab quick keys",''',
        "14-tab quick keys",
    )
    patch(
        "src/ui/overlays.rs",
        '''        kv("  Tab / Shift-Tab", "switch panels (13 tabs)"),''',
        '''        kv("  Tab / Shift-Tab", "switch panels (14 tabs)"),''',
        "switch panels (14 tabs)",
    )
    patch(
        "src/ui/overlays.rs",
        '''        kv("  Codebase:      ", "←/→ pane · ↑/↓ traverse · Enter peek · v source · / search"),''',
        '''        kv("  Codebase:      ", "←/→ pane · ↑/↓ traverse · Enter peek · v source · / search"),
        kv("  Neural NMI:    ", "1-6/m mode · / query · Enter run · R/N/X Grayskull reindex"),''',
        'kv("  Neural NMI:    "',
    )

    print("All paper-wizard Neural NMI hooks wired cleanly!")


if __name__ == "__main__":
    main()
