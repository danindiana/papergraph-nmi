#!/usr/bin/env python3
"""Idempotent patcher upgrading paper-wizard on worlock to the NMI v2 Discovery Workbench:
  1. state.rs: add `incremental: bool` to `PendingConfirm::NeuralReindex`
  2. input/mod.rs: route `app.neural_nmi.is_editing_text()` and pass `incremental` in PendingConfirm
  3. ui/overlays.rs: display incremental vs full confirmation wording cleanly
"""
from __future__ import annotations

from pathlib import Path

WIZ = Path("/home/jeb/programs/python_programs/paper_processor/wizard")


def patch_file(rel: str, old: str, new: str, marker: str) -> None:
    p = WIZ / rel
    txt = p.read_text(encoding="utf-8")
    if marker in txt:
        print(f"  [ok] {rel} already has {marker}")
        return
    if old not in txt:
        raise RuntimeError(f"Anchor not found in {rel} for {marker}")
    p.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"  [patched] {rel} ({marker})")


def main() -> None:
    patch_file(
        "src/state.rs",
        '''    NeuralReindex {
        spaces: Option<Vec<String>>,
    },''',
        '''    NeuralReindex {
        spaces: Option<Vec<String>>,
        incremental: bool,
    },''',
        "incremental: bool,",
    )

    patch_file(
        "src/input/mod.rs",
        '''                PendingConfirm::NeuralReindex { spaces } => {
                    trigger_neural_reindex(app, spaces, false);
                }''',
        '''                PendingConfirm::NeuralReindex {
                    spaces,
                    incremental,
                } => {
                    trigger_neural_reindex(app, spaces, incremental, false);
                }''',
        "trigger_neural_reindex(app, spaces, incremental, false);",
    )

    patch_file(
        "src/input/mod.rs",
        '''    if app.tab == 12 && app.neural_nmi.editing_query {''',
        '''    if app.tab == 12 && app.neural_nmi.is_editing_text() {''',
        "app.neural_nmi.is_editing_text()",
    )

    patch_file(
        "src/input/mod.rs",
        '''    if app.tab == 12 && app.neural_nmi.is_editing_text() {
        handle_neural_nmi_query_input(app, k);
        return Ok(());
    }''',
        '''    if app.tab == 12 && app.neural_nmi.is_editing_text() {
        handle_neural_nmi_query_input(app, k);
        return Ok(());
    }

    if app.tab == 12 && app.neural_nmi.detail_open {
        handle_neural_nmi_key(app, k);
        return Ok(());
    }''',
        "app.neural_nmi.detail_open",
    )

    patch_file(
        "src/ui/overlays.rs",
        '''        PendingConfirm::NeuralReindex { spaces } => (
            " Confirm Grayskull Reindex ",
            NEON_YELLOW,
            vec![
                Line::from(Span::styled(
                    match spaces {
                        Some(sp) => format!("Rebuild NMI space(s): {}?", sp.join(", ")),
                        None => "Rebuild ALL 7 Neural Mechanism Index spaces?".to_string(),
                    },
                    Style::default().add_modifier(Modifier::BOLD),
                )),
                Line::from(""),
                Line::from("Runs asynchronously on Dual Grayskull (e150 + e75)"),
                Line::from("~3 min full corpus (439K vecs); NVIDIA GPUs stay free."),
                Line::from("Press [X] anytime to cancel an in-flight rebuild."),''',
        '''        PendingConfirm::NeuralReindex {
            spaces,
            incremental,
        } => (
            if *incremental {
                " Confirm Grayskull Delta Sync "
            } else {
                " Confirm Grayskull Full Reindex "
            },
            NEON_YELLOW,
            vec![
                Line::from(Span::styled(
                    match (spaces, *incremental) {
                        (Some(sp), true) => format!("Delta-sync NMI space(s): {}?", sp.join(", ")),
                        (Some(sp), false) => format!("Rebuild NMI space(s): {}?", sp.join(", ")),
                        (None, true) => "Run fast atomic incremental delta sync?".to_string(),
                        (None, false) => "Rebuild ALL 7 Neural Mechanism Index spaces?".to_string(),
                    },
                    Style::default().add_modifier(Modifier::BOLD),
                )),
                Line::from(""),
                Line::from("Runs asynchronously on Dual Grayskull (e150 + e75)"),
                Line::from(if *incremental {
                    "Embeds ONLY new papers/mechanisms (~seconds); atomic swap."
                } else {
                    "~3 min full corpus (439K vecs); NVIDIA GPUs stay free."
                }),
                Line::from("Press [X] anytime to cancel an in-flight job."),''',
        "Confirm Grayskull Delta Sync",
    )

    print("paper-wizard v2 workbench patches applied successfully!")


if __name__ == "__main__":
    main()
