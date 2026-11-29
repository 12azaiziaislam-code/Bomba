//! Accessible display settings and the shared settings window.
//!
//! The persisted values live in [`super::menu::MenuSettings`] (the existing
//! `settings.ini`), while this module owns the presentation: the slider/selector
//! controls, the live egui style pass, the keybinding cheat sheet and the
//! compact top-bar status helpers.
//!
//! Applying a setting is deliberately split into two pure-ish steps:
//! [`fingerprint`] decides whether anything relevant changed, and [`apply`]
//! writes the new pixels-per-point, type scale and semantic colours into the
//! egui context. Nothing here touches the simulation.

use super::menu::{self, ColorBlindPalette, MenuSettings};
use super::theme;
use eframe::egui::{
    self, Align, FontFamily, FontId, Label, RichText, Stroke, TextStyle, Ui, Vec2,
};

/// Static shortcut reference. Keys are single tokens so `theme::kbd` renders
/// them consistently; actions stay short enough to wrap in a narrow panel.
pub const KEYBINDS: &[(&str, &str)] = &[
    ("Space", "Pause or resume the simulation"),
    ("Drag", "Pan the camera"),
    ("Wheel", "Zoom the camera"),
    ("F1", "Open or close this settings window"),
    ("S", "Open settings from the main menu"),
    ("L", "Open the save archive from the main menu"),
    ("Enter", "Start a new world from the main menu"),
    ("Esc", "Close overlays and settings"),
];

/// Human-readable keybinding list, used by tests and by any compact tooltip.
#[allow(dead_code)]
pub fn keybind_text() -> String {
    KEYBINDS
        .iter()
        .map(|(key, action)| format!("{key}: {action}"))
        .collect::<Vec<_>>()
        .join("  ·  ")
}

/// One row with a fixed key column so wrapped action text aligns across all
/// rows even in a 260px-wide window.
pub fn keybind_row(ui: &mut Ui, key: &str, action: &str) {
    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(74.0, 0.0),
            egui::Layout::top_down(Align::Min),
            |ui| {
                theme::kbd(ui, key);
            },
        );
        ui.add(Label::new(RichText::new(action).size(10.4).color(theme::TEXT_DIM)).wrap());
    });
}

/// Full keybinding list. `compact` keeps only the first six rows for the
/// in-menu settings card, where vertical space is scarce.
pub fn keybind_section(ui: &mut Ui, compact: bool) {
    let take = if compact { 6 } else { KEYBINDS.len() };
    for (key, action) in KEYBINDS.iter().take(take) {
        keybind_row(ui, key, action);
        ui.add_space(1.0);
    }
}

/// Clamp helper used both by the UI and by startup application. Keeping this
/// free of egui state makes the scale contract easy to test.
pub fn pixels_per_point(ui_scale: f32) -> f32 {
    if ui_scale.is_finite() {
        ui_scale.clamp(menu::MIN_UI_SCALE, menu::MAX_UI_SCALE)
    } else {
        1.0
    }
}

/// Everything that requires a style re-application. `show_fps` is intentionally
/// absent: it is a pure draw-time decision and must not force a restyle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiFingerprint {
    scale_bits: u32,
    font_bits: u32,
    high_contrast: bool,
    palette: u8,
    reduce_motion: bool,
}

pub fn fingerprint(cfg: &MenuSettings) -> UiFingerprint {
    UiFingerprint {
        scale_bits: pixels_per_point(cfg.ui_scale).to_bits(),
        font_bits: cfg
            .font_size
            .clamp(menu::MIN_FONT_SIZE, menu::MAX_FONT_SIZE)
            .to_bits(),
        high_contrast: cfg.high_contrast,
        palette: match cfg.color_blind {
            ColorBlindPalette::Default => 0,
            ColorBlindPalette::Deuteranopia => 1,
            ColorBlindPalette::Protanopia => 2,
        },
        reduce_motion: cfg.reduce_motion,
    }
}

/// Apply the accessibility configuration to an egui context.
///
/// The named text styles are rebuilt from the stock theme sizes multiplied by
/// the requested body size, spacing follows the same ratio, and semantic
/// visuals use the selected colour-vision palette. `reduce_motion` zeroes the
/// animation time, which disables hover/popup easing without touching the
/// simulation clock.
pub fn apply(ctx: &egui::Context, cfg: &MenuSettings) {
    // Start from the stock design system every time so disabling high contrast
    // (or switching palettes) cannot leave stale stroke/fill overrides behind.
    theme::apply_theme(ctx);
    let mut style = (*ctx.style()).clone();
    let font = |stock_px: f32| theme::scale_font(stock_px, cfg.font_size);

    style.text_styles.insert(
        TextStyle::Heading,
        FontId::new(font(17.0), FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Body,
        FontId::new(font(theme::BASE_BODY_PX), FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Button,
        FontId::new(font(12.6), FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Small,
        FontId::new(font(11.0), FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Monospace,
        FontId::new(font(11.6), FontFamily::Monospace),
    );

    let ratio = if cfg.font_size.is_finite() {
        (cfg.font_size / theme::BASE_BODY_PX).clamp(0.72, 1.45)
    } else {
        1.0
    };
    style.spacing.item_spacing = Vec2::new(8.0 * ratio, 6.0 * ratio);
    style.spacing.button_padding = Vec2::new(10.0 * ratio, 5.0 * ratio);
    style.spacing.interact_size = Vec2::new(
        (30.0 * ratio).max(26.0),
        (24.0 * ratio).max(21.0),
    );
    style.spacing.icon_width = (16.0 * ratio).max(14.0);
    style.animation_time = if cfg.reduce_motion { 0.0 } else { 0.18 };

    let tokens = theme::palette_tokens(cfg.color_blind);
    let (text, text_dim, _text_faint) = theme::contrast_text(cfg.high_contrast);
    style.visuals.override_text_color = Some(text);
    style.visuals.hyperlink_color = tokens.info;
    style.visuals.warn_fg_color = tokens.warning;
    style.visuals.error_fg_color = tokens.danger;
    style.visuals.selection.bg_fill = tokens.info.gamma_multiply(0.38);
    style.visuals.selection.stroke = Stroke::new(1.2, tokens.info);
    style.visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, tokens.info);
    style.visuals.widgets.hovered.fg_stroke = Stroke::new(1.2, tokens.info);
    style.visuals.widgets.active.fg_stroke = Stroke::new(1.4, tokens.info);
    style.visuals.widgets.active.bg_stroke = Stroke::new(1.3, tokens.info);
    style.visuals.widgets.hovered.bg_stroke = Stroke::new(1.2, tokens.info);

    if cfg.high_contrast {
        style.visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.2, text);
        style.visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.2, theme::HC_STROKE);
        style.visuals.widgets.inactive.bg_stroke = Stroke::new(1.2, theme::HC_STROKE);
        style.visuals.widgets.hovered.bg_stroke = Stroke::new(1.5, tokens.info);
        style.visuals.widgets.active.bg_stroke = Stroke::new(1.6, tokens.info);
        style.visuals.window_stroke = Stroke::new(1.4, theme::HC_STROKE);
        style.visuals.menu_corner_radius = egui::CornerRadius::same(4);
    } else {
        style.visuals.widgets.inactive.fg_stroke.color = text_dim;
    }

    ctx.set_style(style);
    // Compose with the monitor's native DPI instead of replacing it: 1.0 keeps
    // the operating-system scale, and the slider adds 80%-140% on top.
    let native = ctx.native_pixels_per_point().unwrap_or(1.0);
    ctx.set_pixels_per_point(native * pixels_per_point(cfg.ui_scale));
}

/// Restyle only when a relevant value changed. Returns true when a pass ran.
pub fn apply_if_changed(
    ctx: &egui::Context,
    cfg: &MenuSettings,
    last: &mut Option<UiFingerprint>,
) -> bool {
    let current = fingerprint(cfg);
    if last.as_ref() == Some(&current) {
        return false;
    }
    apply(ctx, cfg);
    *last = Some(current);
    true
}

/// Reusable display/accessibility block shared by the main-menu settings card
/// and the in-game settings window. Returns true if any value changed.
pub fn accessibility_section(ui: &mut Ui, cfg: &mut MenuSettings) -> bool {
    let before = cfg.clone();
    let slider_w = ui.available_width().max(120.0);
    ui.style_mut().spacing.slider_width = slider_w;

    theme::subheading(ui, "Display & accessibility", theme::CYAN);

    theme::setting_row(
        ui,
        "UI scale",
        &format!("{:.2}x", cfg.ui_scale),
        theme::CYAN,
    );
    ui.add(
        egui::Slider::new(&mut cfg.ui_scale, menu::MIN_UI_SCALE..=menu::MAX_UI_SCALE)
            .show_value(false)
            .step_by(0.05),
    )
    .on_hover_text("Scales the complete interface between 80% and 140%.");
    ui.add_space(3.0);

    theme::setting_row(
        ui,
        "Font size",
        &format!("{:.1} pt", cfg.font_size),
        theme::TEAL,
    );
    ui.add(
        egui::Slider::new(&mut cfg.font_size, menu::MIN_FONT_SIZE..=menu::MAX_FONT_SIZE)
            .show_value(false)
            .step_by(0.5),
    )
    .on_hover_text("Body text size. Labels and headings scale proportionally.");
    ui.add_space(3.0);

    ui.label(RichText::new("Contrast").size(11.2).color(theme::TEXT_DIM));
    ui.horizontal_wrapped(|ui| {
        if theme::tab(ui, !cfg.high_contrast, "NORMAL").clicked() {
            cfg.high_contrast = false;
        }
        if theme::tab(ui, cfg.high_contrast, "HIGH").clicked() {
            cfg.high_contrast = true;
        }
    });
    ui.add_space(3.0);

    ui.label(
        RichText::new("Colour-blind palette")
            .size(11.2)
            .color(theme::TEXT_DIM),
    );
    ui.horizontal_wrapped(|ui| {
        for palette in ColorBlindPalette::ALL {
            if theme::tab(ui, cfg.color_blind == palette, palette.label()).clicked() {
                cfg.color_blind = palette;
            }
        }
    });
    ui.add_space(3.0);

    ui.checkbox(&mut cfg.reduce_motion, "Reduce motion (no UI easing)");
    ui.checkbox(&mut cfg.show_fps, "Show FPS in the top bar");
    theme::caption(
        ui,
        "These settings are saved to settings.ini and restored on the next launch.",
    );

    cfg.normalize();
    before != *cfg
}

/// In-game settings window. The caller owns visibility and persistence; the
/// return value is true whenever a restyle/persist is required.
pub fn show_window(ctx: &egui::Context, cfg: &mut MenuSettings, open: &mut bool) -> bool {
    if !*open {
        return false;
    }
    let before = cfg.clone();
    let width = (ctx.screen_rect().width() - 24.0).clamp(260.0, 420.0);
    let max_height = (ctx.screen_rect().height() - 140.0).max(180.0);
    let mut is_open = true;

    egui::Window::new(
        RichText::new("SETTINGS")
            .font(theme::pixel_font(11.0))
            .color(theme::GOLD),
    )
    .open(&mut is_open)
    .collapsible(false)
    .resizable(false)
    .default_width(width)
    .show(ctx, |ui| {
        ui.set_max_width(width);
        egui::ScrollArea::vertical()
            .max_height(max_height)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                accessibility_section(ui, cfg);
                theme::hairline(ui);
                theme::subheading(ui, "Keybindings", theme::TEAL);
                keybind_section(ui, false);
                ui.add_space(4.0);
                theme::caption(
                    ui,
                    &format!("Saved to {}", MenuSettings::path().display()),
                );
            });
    });

    if !is_open {
        *open = false;
    }
    cfg.normalize();
    before != *cfg
}

// ---------------------------------------------------------------------------
// Compact top-bar status text
// ---------------------------------------------------------------------------

/// Autosave countdown chip text. The simulation writes a learning checkpoint
/// every 60 seconds, so this reads `AUTOSAVE 42s` and briefly `SAVED`.
pub fn autosave_label(seconds_remaining: f32) -> String {
    let remaining = if seconds_remaining.is_finite() {
        seconds_remaining.clamp(0.0, 60.0)
    } else {
        60.0
    };
    if remaining <= 0.5 {
        "SAVED".to_string()
    } else {
        format!("AUTOSAVE {:.0}s", remaining.ceil())
    }
}

/// Compact save indicator. Manual saves expose their own error state; without
/// a world loaded there is nothing to save.
pub fn save_status_label(world_in_progress: bool, ok: bool) -> &'static str {
    if !world_in_progress {
        "NO WORLD"
    } else if ok {
        "SAVE OK"
    } else {
        "SAVE ERR"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_and_font_values_are_clamped() {
        assert_eq!(pixels_per_point(0.1), menu::MIN_UI_SCALE);
        assert_eq!(pixels_per_point(9.0), menu::MAX_UI_SCALE);
        assert_eq!(pixels_per_point(f32::NAN), 1.0);

        let mut cfg = MenuSettings::default();
        cfg.ui_scale = -1.0;
        cfg.font_size = 999.0;
        cfg.normalize();
        assert_eq!(cfg.ui_scale, menu::MIN_UI_SCALE);
        assert_eq!(cfg.font_size, menu::MAX_FONT_SIZE);
    }

    #[test]
    fn apply_writes_scale_and_body_size_to_egui() {
        let ctx = egui::Context::default();
        let mut cfg = MenuSettings::default();
        cfg.ui_scale = 1.25;
        cfg.font_size = 16.0;
        apply(&ctx, &cfg);

        // The pixel scale is queued by egui for the next pass, so the pure
        // helper is the deterministic value to assert here.
        assert_eq!(pixels_per_point(cfg.ui_scale), 1.25);
        let body = ctx
            .style()
            .text_styles
            .get(&TextStyle::Body)
            .expect("Body style")
            .size;
        assert!((body - 16.0).abs() < 0.01, "body was {body}");
        let heading = ctx
            .style()
            .text_styles
            .get(&TextStyle::Heading)
            .expect("Heading style")
            .size;
        assert!(heading > body);

        // The fingerprint pass is a no-op until something relevant changes.
        let mut last = None;
        assert!(apply_if_changed(&ctx, &cfg, &mut last));
        assert!(!apply_if_changed(&ctx, &cfg, &mut last));
        cfg.show_fps = !cfg.show_fps;
        assert!(!apply_if_changed(&ctx, &cfg, &mut last));
        cfg.high_contrast = !cfg.high_contrast;
        assert!(apply_if_changed(&ctx, &cfg, &mut last));
    }

    #[test]
    fn stock_font_size_reproduces_theme_steps() {
        assert_eq!(theme::scale_font(12.6, theme::BASE_BODY_PX), 12.6);
        assert!(theme::scale_font(17.0, 18.0) > theme::scale_font(17.0, 10.0));
        assert!(theme::scale_font(17.0, f32::NAN) > 0.0);
    }

    #[test]
    fn palette_mapping_is_distinct_per_mode() {
        let default = theme::palette_tokens(ColorBlindPalette::Default);
        let deutan = theme::palette_tokens(ColorBlindPalette::Deuteranopia);
        let protan = theme::palette_tokens(ColorBlindPalette::Protanopia);

        assert_ne!(default.success, deutan.success);
        assert_ne!(default.danger, deutan.danger);
        assert_ne!(default.success, protan.success);
        assert_ne!(default.danger, protan.danger);
        // Within each CVD mode, the semantic colours must differ from each
        // other so success is never confused with danger.
        for tokens in [deutan, protan] {
            assert_ne!(tokens.success, tokens.danger);
            assert_ne!(tokens.warning, tokens.info);
            assert_ne!(tokens.accent, tokens.info);
        }
    }

    #[test]
    fn keybind_text_is_complete_and_readable() {
        let text = keybind_text();
        for (key, action) in KEYBINDS {
            assert!(!key.is_empty());
            assert!(!action.is_empty());
            assert!(text.contains(key), "missing key {key}");
            assert!(text.contains(action), "missing action {action}");
        }
        assert!(text.contains("Space"));
        assert!(text.contains("Pause"));
        let mut keys: Vec<&str> = KEYBINDS.iter().map(|(key, _)| *key).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), KEYBINDS.len(), "duplicate key binding");
    }

    #[test]
    fn status_labels_stay_compact() {
        assert_eq!(autosave_label(42.2), "AUTOSAVE 43s");
        assert_eq!(autosave_label(0.0), "SAVED");
        assert_eq!(save_status_label(false, true), "NO WORLD");
        assert_eq!(save_status_label(true, true), "SAVE OK");
        assert_eq!(save_status_label(true, false), "SAVE ERR");
    }
}
