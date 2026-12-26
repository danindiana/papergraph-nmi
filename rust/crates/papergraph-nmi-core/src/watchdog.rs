//! Hardware watchdog & corpus drift evaluator for Dual Tenstorrent Grayskull cards.
//!
//! Direct Rust migration of `scripts/pgis_nmi/nmi_sync_watchdog.py` alerting rules:
//! - PCIe AER > 0 -> Critical hardware fault (exit code 1)
//! - Card temperature >= 85C -> Critical, >= 75C -> Warning
//! - Coprocessor unreachable -> Critical
//! - Unindexed corpus papers >= drift_threshold -> Sync trigger recommended

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Ok,
    Warning,
    Critical,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WatchdogAlert {
    pub severity: Severity,
    pub code: &'static str,
    pub message: String,
}

#[derive(Debug, Clone)]
pub struct HardwareSnapshot {
    pub coproc_reachable: bool,
    pub max_temp_c: f32,
    pub total_aer_errors: u64,
    pub combined_power_w: f32,
    pub unindexed_papers: u64,
    pub missing_spaces: usize,
    pub drift_threshold: u64,
}

#[derive(Debug, Clone)]
pub struct WatchdogVerdict {
    pub overall: Severity,
    pub should_sync: bool,
    pub exit_code: i32,
    pub alerts: Vec<WatchdogAlert>,
}

pub fn evaluate_watchdog(snap: &HardwareSnapshot) -> WatchdogVerdict {
    let mut alerts = Vec::new();
    let mut overall = Severity::Ok;

    let bump = |cur: &mut Severity, next: Severity| {
        if (*cur == Severity::Ok && next != Severity::Ok)
            || (*cur == Severity::Warning && next == Severity::Critical)
        {
            *cur = next;
        }
    };

    if !snap.coproc_reachable {
        bump(&mut overall, Severity::Critical);
        alerts.push(WatchdogAlert {
            severity: Severity::Critical,
            code: "COPROC_UNREACHABLE",
            message: "Dual Grayskull coprocessor endpoint is unreachable.".to_string(),
        });
    }

    if snap.total_aer_errors > 0 {
        bump(&mut overall, Severity::Critical);
        alerts.push(WatchdogAlert {
            severity: Severity::Critical,
            code: "PCIE_AER_NONZERO",
            message: format!(
                "Non-zero PCIe AER counter detected ({}); halting incremental sync.",
                snap.total_aer_errors
            ),
        });
    }

    if snap.max_temp_c >= 85.0 {
        bump(&mut overall, Severity::Critical);
        alerts.push(WatchdogAlert {
            severity: Severity::Critical,
            code: "THERMAL_CRITICAL",
            message: format!("Grayskull ASIC temperature critical: {:.1} C >= 85.0 C.", snap.max_temp_c),
        });
    } else if snap.max_temp_c >= 75.0 {
        bump(&mut overall, Severity::Warning);
        alerts.push(WatchdogAlert {
            severity: Severity::Warning,
            code: "THERMAL_WARNING",
            message: format!("Grayskull ASIC temperature elevated: {:.1} C >= 75.0 C.", snap.max_temp_c),
        });
    }

    if snap.missing_spaces > 0 {
        bump(&mut overall, Severity::Warning);
        alerts.push(WatchdogAlert {
            severity: Severity::Warning,
            code: "SPACES_MISSING",
            message: format!("{} of 7 NMI vector spaces missing; rebuild required.", snap.missing_spaces),
        });
    }

    if snap.unindexed_papers >= snap.drift_threshold && snap.drift_threshold > 0 {
        bump(&mut overall, Severity::Warning);
        alerts.push(WatchdogAlert {
            severity: Severity::Warning,
            code: "CORPUS_DRIFT",
            message: format!(
                "{} unindexed papers >= drift threshold ({}).",
                snap.unindexed_papers, snap.drift_threshold
            ),
        });
    }

    let hw_ok = snap.coproc_reachable && snap.total_aer_errors == 0 && snap.max_temp_c < 85.0;
    let should_sync = hw_ok
        && (snap.missing_spaces > 0
            || (snap.drift_threshold > 0 && snap.unindexed_papers >= snap.drift_threshold));
    let exit_code = if overall == Severity::Critical { 1 } else { 0 };

    WatchdogVerdict {
        overall,
        should_sync,
        exit_code,
        alerts,
    }
}
