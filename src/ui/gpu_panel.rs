//! GPU status / telemetry panel.
//!
//! A compact read-out of the optional compute accelerator: which adapter and
//! backend were found, whether the GPU kernel is actually enabled, the largest
//! batch the bounded buffers accept, and the wall-clock time of the most recent
//! successful dispatch. The toggle calls [`Simulation::set_gpu_enabled`] and is
//! disabled when no adapter is available, in which case the blocker is shown
//! instead of a dead control.
//!
//! All formatting lives in pure helpers at the top of this module so the panel
//! text can be unit-tested without an egui context.

use super::*;
use crate::sim::gpu::GpuInfo;

/// Visual state of the accelerator, independent of theme colours so the
/// mapping stays testable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuTone {
    /// Kernel initialized and routing work to the GPU.
    Active,
    /// An adapter is usable but the player has it switched off.
    Ready,
    /// No usable adapter (or the feature is not compiled).
    Fallback,
}

/// One-line chip label for the current state.
pub fn status_chip_label(info: &GpuInfo) -> &'static str {
    match status_tone(info) {
        GpuTone::Active => "GPU ACTIVE",
        GpuTone::Ready => "GPU READY",
        GpuTone::Fallback => {
            if info.feature_compiled {
                "CPU FALLBACK"
            } else {
                "CPU ONLY"
            }
        }
    }
}

pub fn status_tone(info: &GpuInfo) -> GpuTone {
    if info.enabled && info.available {
        GpuTone::Active
    } else if info.available {
        GpuTone::Ready
    } else {
        GpuTone::Fallback
    }
}

pub fn tone_color(tone: GpuTone) -> Color32 {
    match tone {
        GpuTone::Active => theme::GREEN,
        GpuTone::Ready => theme::AMBER,
        GpuTone::Fallback => theme::TEXT_FAINT,
    }
}

/// `(checked, interactive)` for the compute toggle. The control is only live
/// when the binary was built with the feature *and* an adapter was detected;
/// otherwise it shows the current (off) state and must not be clickable.
pub fn toggle_state(info: &GpuInfo) -> (bool, bool) {
    (
        info.enabled && info.available,
        info.feature_compiled && info.available,
    )
}

/// Whether the toggle can be interacted with.
pub fn can_toggle(info: &GpuInfo) -> bool {
    toggle_state(info).1
}
/// Adapter name shortened for the narrow rail. Both ends are kept so the
/// vendor prefix and the model suffix survive.
pub fn adapter_text(info: &GpuInfo, max_chars: usize) -> String {
    match info.adapter.as_deref().map(str::trim) {
        Some(name) if !name.is_empty() => theme::truncate_middle(name, max_chars),
        _ => "none detected".to_string(),
    }
}

/// Backend plus device class, e.g. `Vulkan / DiscreteGpu`, shortened to fit.
pub fn backend_text(info: &GpuInfo, max_chars: usize) -> String {
    let Some(backend) = info.backend.as_deref().map(str::trim) else {
        return "not probed".to_string();
    };
    if backend.is_empty() {
        return "not probed".to_string();
    }
    let text = match info.device_type.as_deref().map(str::trim) {
        Some(device) if !device.is_empty() => format!("{backend} / {device}"),
        _ => backend.to_string(),
    };
    theme::truncate_middle(&text, max_chars)
}

/// Capacity of the bounded GPU buffers as `queries / entries`.
pub fn batch_text(info: &GpuInfo) -> String {
    format!(
        "{} q / {} e",
        theme::thousands(info.max_queries as u64),
        theme::thousands(info.max_entries as u64)
    )
}

/// Last successful kernel time, or a clearly-labelled idle placeholder.
pub fn kernel_time_text(ms: Option<f64>) -> String {
    match ms {
        Some(ms) if ms.is_finite() && ms >= 0.0 => format!("{ms:.2} ms"),
        _ => "n/a - no dispatch yet".to_string(),
    }
}

/// Why the GPU path cannot run, if it cannot. Prefers the driver's explanation
/// and falls back to a short generic message.
pub fn blocker_text(info: &GpuInfo) -> Option<String> {
    if info.available {
        return None;
    }
    Some(match info.reason.as_deref().map(str::trim) {
        Some(reason) if !reason.is_empty() => reason.to_string(),
        _ => "no suitable GPU adapter found".to_string(),
    })
}

/// Collapsible GPU block, rendered at the bottom of the left rail's
/// PERFORMANCE section.
pub(super) fn section(ui: &mut egui::Ui, app: &mut GenesisApp) {
    ui.add_space(4.0);
    egui::CollapsingHeader::new(
        RichText::new("GPU TELEMETRY")
            .font(theme::pixel_soft_font(8.5))
            .color(theme::TEXT_DIM),
    )
    .id_salt("left_panel_gpu_section")
    .default_open(true)
    .show_background(false)
    .show(ui, |ui| body(ui, app));
}

fn body(ui: &mut egui::Ui, app: &mut GenesisApp) {
    let info = app.sim.gpu_info();
    let tone = status_tone(&info);
    let color = tone_color(tone);

    ui.horizontal_wrapped(|ui| {
        theme::chip(ui, status_chip_label(&info), color);
    });

    let (checked, interactive) = toggle_state(&info);
    let mut enabled = checked;
    let toggle = ui.add_enabled(
        interactive,
        egui::Checkbox::new(
            &mut enabled,
            RichText::new("Compute enabled")
                .size(11.2)
                .color(if interactive {
                    theme::TEXT
                } else {
                    theme::TEXT_FAINT
                }),
        ),
    );
    if toggle.changed() {
        app.sim.set_gpu_enabled(enabled);
    }
    if !can_toggle(&info) {
        toggle.on_hover_text("No GPU adapter is available; compute stays on the CPU.");
    }

    theme::stat_row(ui, "Adapter", &adapter_text(&info, 28), theme::TEAL);
    theme::stat_row(
        ui,
        "Backend / device",
        &backend_text(&info, 26),
        theme::BLUE,
    );
    theme::stat_row(ui, "Max batch q / e", &batch_text(&info), theme::TEXT);
    let kernel_ms = app.sim.beings.gpu.last_kernel_ms;
    theme::stat_row(
        ui,
        "Last kernel",
        &kernel_time_text(kernel_ms),
        if kernel_ms.is_some() {
            theme::TEAL
        } else {
            theme::TEXT_FAINT
        },
    );

    if let Some(blocker) = blocker_text(&info) {
        ui.add_space(2.0);
        theme::stat_row_wide(ui, "Unavailable", &blocker, theme::AMBER);
    } else if info.enabled {
        theme::caption(
            ui,
            "Dispatches only batches large enough to beat the CPU kernel.",
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(feature_compiled: bool, available: bool, enabled: bool) -> GpuInfo {
        GpuInfo {
            feature_compiled,
            available,
            enabled,
            adapter: None,
            backend: None,
            device_type: None,
            max_queries: 65_536,
            max_entries: 262_144,
            reason: None,
        }
    }

    #[test]
    fn status_text_covers_enabled_available_and_absent() {
        assert_eq!(status_chip_label(&info(true, true, true)), "GPU ACTIVE");
        assert_eq!(status_chip_label(&info(true, true, false)), "GPU READY");
        assert_eq!(status_chip_label(&info(true, false, false)), "CPU FALLBACK");
        assert_eq!(status_chip_label(&info(false, false, false)), "CPU ONLY");
        // A stale `enabled` flag without an adapter must never read as active.
        assert_eq!(status_chip_label(&info(false, false, true)), "CPU ONLY");
    }

    #[test]
    fn tone_matches_state() {
        assert_eq!(status_tone(&info(true, true, true)), GpuTone::Active);
        assert_eq!(tone_color(GpuTone::Active), theme::GREEN);
        assert_eq!(status_tone(&info(true, true, false)), GpuTone::Ready);
        assert_eq!(tone_color(GpuTone::Ready), theme::AMBER);
        assert_eq!(status_tone(&info(false, false, false)), GpuTone::Fallback);
        assert_eq!(tone_color(GpuTone::Fallback), theme::TEXT_FAINT);
    }

    #[test]
    fn toggle_mapping_requires_feature_and_adapter() {
        assert_eq!(toggle_state(&info(true, true, true)), (true, true));
        assert_eq!(toggle_state(&info(true, true, false)), (false, true));
        assert_eq!(toggle_state(&info(true, false, false)), (false, false));
        assert_eq!(toggle_state(&info(false, false, false)), (false, false));
        assert!(!can_toggle(&info(true, false, false)));
        assert!(!can_toggle(&info(false, true, false)));
    }

    #[test]
    fn adapter_and_backend_are_truncated() {
        let mut i = info(true, true, true);
        i.adapter = Some("NVIDIA GeForce RTX 4090 Laptop GPU".to_string());
        let adapter = adapter_text(&i, 20);
        assert!(adapter.chars().count() <= 20, "adapter too long: {adapter}");
        assert!(adapter.starts_with("NVIDIA"));
        assert!(adapter.ends_with("GPU"));

        i.backend = Some("Vulkan".to_string());
        i.device_type = Some("DiscreteGpu".to_string());
        let backend = backend_text(&i, 30);
        assert_eq!(backend, "Vulkan / DiscreteGpu");
        assert!(backend_text(&i, 12).chars().count() <= 12);

        let empty = info(true, false, false);
        assert_eq!(adapter_text(&empty, 20), "none detected");
        assert_eq!(backend_text(&empty, 20), "not probed");
    }

    #[test]
    fn batch_and_kernel_labels() {
        let i = info(true, true, true);
        assert_eq!(batch_text(&i), "65,536 q / 262,144 e");
        assert_eq!(kernel_time_text(Some(0.423)), "0.42 ms");
        assert!(kernel_time_text(None).contains("no dispatch"));
        assert_eq!(kernel_time_text(Some(f64::NAN)), "n/a - no dispatch yet");
    }

    #[test]
    fn blocker_prefers_reason_and_vanishes_when_available() {
        assert_eq!(blocker_text(&info(true, true, false)), None);
        let mut i = info(true, false, false);
        assert_eq!(
            blocker_text(&i).as_deref(),
            Some("no suitable GPU adapter found")
        );
        i.reason = Some("no suitable GPU adapter found".to_string());
        assert_eq!(
            blocker_text(&i).as_deref(),
            Some("no suitable GPU adapter found")
        );
    }
}
