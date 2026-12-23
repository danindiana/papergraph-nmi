#!/usr/bin/env python3
"""Apply adversarial hardening patches to paper-wizard (PendingConfirm::NeuralReindex, backoff polling, HTTP detail errors)."""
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
    # 1. src/state.rs — add PendingConfirm::NeuralReindex
    patch(
        "src/state.rs",
        '''    Restore {
        container: String,
        image: String,
        data_path: PathBuf,
        dump_path: PathBuf,
    },
}''',
        '''    Restore {
        container: String,
        image: String,
        data_path: PathBuf,
        dump_path: PathBuf,
    },
    NeuralReindex {
        spaces: Option<Vec<String>>,
    },
}''',
        "NeuralReindex {",
    )

    # 2. src/input/mod.rs — handle PendingConfirm::NeuralReindex
    patch(
        "src/input/mod.rs",
        '''use crate::neural_nmi::{handle_neural_nmi_key, handle_neural_nmi_query_input, probe_neural_nmi};''',
        '''use crate::neural_nmi::{handle_neural_nmi_key, handle_neural_nmi_query_input, probe_neural_nmi, trigger_neural_reindex};''',
        "trigger_neural_reindex",
    )
    patch(
        "src/input/mod.rs",
        '''                PendingConfirm::Restore {
                    container,
                    image,
                    data_path,
                    dump_path,
                } => start_restore_job(app, container, image, data_path, dump_path),
            },''',
        '''                PendingConfirm::Restore {
                    container,
                    image,
                    data_path,
                    dump_path,
                } => start_restore_job(app, container, image, data_path, dump_path),
                PendingConfirm::NeuralReindex { spaces } => {
                    trigger_neural_reindex(app, spaces, false);
                }
            },''',
        "PendingConfirm::NeuralReindex { spaces }",
    )

    # 3. src/ui/overlays.rs — render confirmation overlay for NeuralReindex
    patch(
        "src/ui/overlays.rs",
        '''                    "[Y] confirm      [any other key] cancel",
                    Style::default().add_modifier(Modifier::BOLD),
                )),
            ],
        ),
    };

    let w = 56.min(area.width.saturating_sub(4));''',
        '''                    "[Y] confirm      [any other key] cancel",
                    Style::default().add_modifier(Modifier::BOLD),
                )),
            ],
        ),
        PendingConfirm::NeuralReindex { spaces } => (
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
                Line::from("Press [X] anytime to cancel an in-flight rebuild."),
                Line::from(""),
                Line::from(Span::styled(
                    "[Y] confirm      [any other key] cancel",
                    Style::default().add_modifier(Modifier::BOLD),
                )),
            ],
        ),
    };

    let w = 58.min(area.width.saturating_sub(4));''',
        "Confirm Grayskull Reindex",
    )

    # 4. src/main.rs — short timeout + error backoff on on_tick auto-poll so UI never freezes
    patch(
        "src/main.rs",
        '''    if app.tab == 12 && app.neural_nmi.reindex_active {
        let should_poll = app
            .neural_nmi
            .last_checked
            .map(|t| t.elapsed() >= Duration::from_secs(2))
            .unwrap_or(true);
        if should_poll {
            crate::neural_nmi::probe_neural_nmi(&mut app.neural_nmi);
        }
    }''',
        '''    if app.tab == 12 && app.neural_nmi.reindex_active {
        let interval = if app.neural_nmi.probe_error.is_some() {
            Duration::from_secs(10)
        } else {
            Duration::from_secs(2)
        };
        let should_poll = app
            .neural_nmi
            .last_checked
            .map(|t| t.elapsed() >= interval)
            .unwrap_or(true);
        if should_poll {
            crate::neural_nmi::probe_neural_nmi_with_timeout(&mut app.neural_nmi, 2);
        }
    }''',
        "probe_neural_nmi_with_timeout(&mut app.neural_nmi, 2)",
    )

    # 5. src/env.rs — surface HTTP JSON detail on ureq 4xx/5xx errors
    patch(
        "src/env.rs",
        '''    let resp = agent
        .post(&url)
        .set("Authorization", &format!("Bearer {}", token))
        .set("Accept", "application/json, text/event-stream")
        .send_json(payload.clone())
        .map_err(|e| e.to_string())?;''',
        '''    let resp = agent
        .post(&url)
        .set("Authorization", &format!("Bearer {}", token))
        .set("Accept", "application/json, text/event-stream")
        .send_json(payload.clone())
        .map_err(|e| match e {
            ureq::Error::Status(code, r) => {
                let detail = r
                    .into_string()
                    .ok()
                    .and_then(|b| {
                        serde_json::from_str::<serde_json::Value>(&b)
                            .ok()
                            .and_then(|j| j["detail"].as_str().map(|s| s.to_string()))
                            .or_else(|| if b.trim().is_empty() { None } else { Some(b) })
                    })
                    .unwrap_or_default();
                if detail.is_empty() {
                    format!("HTTP {}", code)
                } else {
                    format!("HTTP {}: {}", code, detail)
                }
            }
            other => other.to_string(),
        })?;''',
        "ureq::Error::Status(code, r)",
    )

    print("Adversarial hardening patches applied to paper-wizard!")


if __name__ == "__main__":
    main()
