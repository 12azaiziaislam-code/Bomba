//! Shared visual language for the whole application.
//!
//! The UI deliberately uses one palette, one spacing scale and one type scale:
//! crisp Silkscreen for machine labels, Ubuntu for prose, Hack for numbers,
//! Noto Naskh for Arabic and Noto Emoji for symbols. Keeping all of that in one
//! module means the start menu and the in-game HUD cannot drift apart again.

use eframe::egui::{
    self, Align, Color32, FontData, FontDefinitions, FontFamily, FontId, Margin, Response,
    RichText, Sense, Stroke, Ui, Vec2,
};
use std::sync::Arc;

pub const PIXEL: &str = "pixel";
pub const PIXEL_SOFT: &str = "pixel_soft";
pub const ARABIC: &str = "arabic";

// ---------------------------------------------------------------------------
// Palette
// ---------------------------------------------------------------------------

pub const BG_VOID: Color32 = Color32::from_rgb(4, 7, 14);
pub const BG_PANEL: Color32 = Color32::from_rgb(9, 14, 25);
pub const BG_PANEL_ALT: Color32 = Color32::from_rgb(12, 19, 33);
pub const BG_CARD: Color32 = Color32::from_rgb(14, 22, 39);
pub const BG_CARD_HI: Color32 = Color32::from_rgb(19, 31, 53);
pub const BG_INSET: Color32 = Color32::from_rgb(6, 10, 18);

pub const STROKE_DIM: Color32 = Color32::from_rgb(31, 45, 68);
pub const STROKE: Color32 = Color32::from_rgb(47, 67, 98);
pub const STROKE_HI: Color32 = Color32::from_rgb(83, 121, 168);

pub const TEXT: Color32 = Color32::from_rgb(224, 233, 246);
pub const TEXT_DIM: Color32 = Color32::from_rgb(146, 163, 188);
pub const TEXT_FAINT: Color32 = Color32::from_rgb(98, 114, 138);

pub const GOLD: Color32 = Color32::from_rgb(247, 205, 112);
pub const CYAN: Color32 = Color32::from_rgb(112, 208, 245);
pub const TEAL: Color32 = Color32::from_rgb(99, 224, 187);
pub const GREEN: Color32 = Color32::from_rgb(116, 229, 151);
pub const BLUE: Color32 = Color32::from_rgb(111, 166, 240);
pub const VIOLET: Color32 = Color32::from_rgb(190, 146, 250);
pub const AMBER: Color32 = Color32::from_rgb(240, 170, 82);
pub const RED: Color32 = Color32::from_rgb(236, 112, 106);

// ---------------------------------------------------------------------------
// Fonts
// ---------------------------------------------------------------------------

pub fn pixel_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(PIXEL.into()))
}

pub fn pixel_soft_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(PIXEL_SOFT.into()))
}

pub fn arabic_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(ARABIC.into()))
}

/// Install every bundled family. Arabic is deliberately placed before the
/// Latin font in both regular families so codepoints that Ubuntu lacks always
/// reach Noto Naskh instead of a replacement box.
pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    fonts.font_data.insert(
        "noto_naskh_arabic".to_owned(),
        FontData::from_static(include_bytes!("../../assets/fonts/ArabicUI.ttf")).into(),
    );
    fonts.font_data.insert(
        "ui_emoji".to_owned(),
        Arc::new(
            FontData::from_static(include_bytes!("../../assets/fonts/UIEmoji.ttf")).tweak(
                egui::FontTweak {
                    scale: 0.82,
                    ..Default::default()
                },
            ),
        ),
    );
    fonts.font_data.insert(
        "silkscreen".to_owned(),
        FontData::from_static(include_bytes!("../../assets/fonts/Silkscreen-Bold.ttf")).into(),
    );
    fonts.font_data.insert(
        "silkscreen_soft".to_owned(),
        FontData::from_static(include_bytes!("../../assets/fonts/Silkscreen-Regular.ttf")).into(),
    );

    if let Some(family) = fonts.families.get_mut(&FontFamily::Proportional) {
        // Primary Latin glyphs first, then the complete fallback chain.
        family.insert(1, "noto_naskh_arabic".to_owned());
        family.push("ui_emoji".to_owned());
        family.push("Hack".to_owned()); // arrows, block glyphs, box drawing
    }
    if let Some(family) = fonts.families.get_mut(&FontFamily::Monospace) {
        family.insert(1, "noto_naskh_arabic".to_owned());
        family.push("ui_emoji".to_owned());
    }

    let default_fallbacks = vec![
        "ui_emoji".to_owned(),
        "NotoEmoji-Regular".to_owned(),
        "emoji-icon-font".to_owned(),
    ];
    let mut pixel_family = vec!["silkscreen".to_owned()];
    pixel_family.extend(default_fallbacks.iter().cloned());
    fonts
        .families
        .insert(FontFamily::Name(PIXEL.into()), pixel_family);

    let mut soft_family = vec!["silkscreen_soft".to_owned()];
    soft_family.extend(default_fallbacks.iter().cloned());
    fonts
        .families
        .insert(FontFamily::Name(PIXEL_SOFT.into()), soft_family);

    fonts.families.insert(
        FontFamily::Name(ARABIC.into()),
        vec!["noto_naskh_arabic".to_owned()],
    );

    ctx.set_fonts(fonts);
}

// ---------------------------------------------------------------------------
// Global style
// ---------------------------------------------------------------------------

pub fn apply_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();

    style.text_styles.insert(
        egui::TextStyle::Heading,
        FontId::new(17.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        egui::TextStyle::Body,
        FontId::new(12.8, FontFamily::Proportional),
    );
    style.text_styles.insert(
        egui::TextStyle::Button,
        FontId::new(12.6, FontFamily::Proportional),
    );
    style.text_styles.insert(
        egui::TextStyle::Small,
        FontId::new(11.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        egui::TextStyle::Monospace,
        FontId::new(11.6, FontFamily::Monospace),
    );

    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(10.0, 5.0);
    style.spacing.window_margin = Margin::same(12);
    style.spacing.menu_margin = Margin::same(8);
    style.spacing.indent = 16.0;
    style.spacing.slider_width = 148.0;
    style.spacing.interact_size = Vec2::new(30.0, 24.0);
    style.spacing.icon_width = 16.0;
    style.spacing.icon_width_inner = 8.0;
    style.spacing.icon_spacing = 6.0;
    style.spacing.tooltip_width = 340.0;
    style.spacing.combo_height = 260.0;
    style.interaction.tooltip_delay = 0.28;
    style.interaction.show_tooltips_only_when_still = true;
    style.visuals.striped = true;

    style.spacing.scroll.bar_width = 9.0;
    style.spacing.scroll.bar_inner_margin = 3.0;
    style.spacing.scroll.bar_outer_margin = 2.0;
    style.spacing.scroll.handle_min_length = 32.0;
    style.spacing.scroll.floating = false;
    style.spacing.scroll.foreground_color = true;

    let mut v = egui::Visuals::dark();
    v.panel_fill = BG_PANEL;
    v.window_fill = BG_PANEL_ALT;
    v.faint_bg_color = Color32::from_rgb(16, 25, 43);
    v.extreme_bg_color = BG_INSET;
    v.code_bg_color = BG_INSET;
    v.override_text_color = Some(TEXT);
    v.hyperlink_color = CYAN;
    v.warn_fg_color = AMBER;
    v.error_fg_color = RED;

    let radius = egui::CornerRadius::same(4);
    v.widgets.noninteractive.corner_radius = radius;
    v.widgets.noninteractive.bg_fill = BG_CARD;
    v.widgets.noninteractive.weak_bg_fill = BG_CARD;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, STROKE_DIM);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);

    v.widgets.inactive.corner_radius = radius;
    v.widgets.inactive.bg_fill = BG_CARD;
    v.widgets.inactive.weak_bg_fill = BG_CARD;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, STROKE);
    // Also used for scrollbar handles when `scroll.foreground_color` is on.
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, STROKE_HI);

    v.widgets.hovered.corner_radius = radius;
    v.widgets.hovered.bg_fill = BG_CARD_HI;
    v.widgets.hovered.weak_bg_fill = BG_CARD_HI;
    v.widgets.hovered.bg_stroke = Stroke::new(1.2, STROKE_HI);
    v.widgets.hovered.fg_stroke = Stroke::new(1.2, CYAN);

    v.widgets.active.corner_radius = radius;
    v.widgets.active.bg_fill = Color32::from_rgb(24, 50, 79);
    v.widgets.active.weak_bg_fill = Color32::from_rgb(24, 50, 79);
    v.widgets.active.bg_stroke = Stroke::new(1.3, CYAN);
    v.widgets.active.fg_stroke = Stroke::new(1.4, CYAN);

    v.selection.bg_fill = Color32::from_rgb(27, 72, 108);
    v.selection.stroke = Stroke::new(1.0, CYAN);

    v.window_corner_radius = egui::CornerRadius::same(6);
    v.window_stroke = Stroke::new(1.0, STROKE);
    v.window_shadow = egui::epaint::Shadow {
        offset: [0, 8],
        blur: 22,
        spread: 0,
        color: Color32::from_rgba_premultiplied(0, 0, 0, 145),
    };
    v.popup_shadow = egui::epaint::Shadow {
        offset: [0, 5],
        blur: 16,
        spread: 0,
        color: Color32::from_rgba_premultiplied(0, 0, 0, 120),
    };
    v.menu_corner_radius = egui::CornerRadius::same(4);
    v.window_highlight_topmost = false;
    v.interact_cursor = Some(egui::CursorIcon::PointingHand);
    v.slider_trailing_fill = true;
    v.resize_corner_size = 10.0;
    v.clip_rect_margin = 2.0;
    v.button_frame = true;
    v.collapsing_header_frame = false;
    v.indent_has_left_vline = true;

    style.visuals = v;
    ctx.set_style(style);
}

// ---------------------------------------------------------------------------
// Reusable widgets
// ---------------------------------------------------------------------------

pub fn panel_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0, STROKE_DIM))
        .inner_margin(Margin::symmetric(12, 10))
}

/// A pixel-art dashboard section label: accent notch, tracked capitals and a
/// fading rule. It is painted (rather than assembled from labels) so every
/// header has identical height even at different DPI scales.
pub fn section_header_accent(ui: &mut Ui, title: &str, accent: Color32) {
    ui.add_space(7.0);
    let width = ui.available_width().max(40.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 18.0), Sense::hover());
    let p = ui.painter();
    let notch = egui::Rect::from_min_size(rect.min + Vec2::new(0.0, 1.0), Vec2::new(3.0, 13.0));
    p.rect_filled(notch, 0.0, accent);
    p.rect_filled(
        egui::Rect::from_min_size(rect.min + Vec2::new(4.0, 4.0), Vec2::new(3.0, 3.0)),
        0.0,
        accent.gamma_multiply(0.45),
    );
    p.text(
        rect.min + Vec2::new(12.0, 9.0),
        egui::Align2::LEFT_CENTER,
        title.to_uppercase(),
        pixel_font(9.0),
        TEXT,
    );
    let y = rect.bottom() - 1.0;
    p.line_segment(
        [
            egui::Pos2::new(rect.left(), y),
            egui::Pos2::new(rect.right(), y),
        ],
        Stroke::new(1.0, STROKE_DIM),
    );
    p.line_segment(
        [
            egui::Pos2::new(rect.left(), y),
            egui::Pos2::new(rect.left() + 42.0, y),
        ],
        Stroke::new(1.0, accent.gamma_multiply(0.7)),
    );
    ui.add_space(3.0);
}

pub fn subheading(ui: &mut Ui, title: &str, color: Color32) {
    ui.add_space(4.0);
    ui.label(
        RichText::new(title.to_uppercase())
            .font(pixel_soft_font(8.5))
            .color(color),
    );
}

/// Heading for a content block inside an inspector tab. Uses the body face
/// (not the display pixel face) so names and long titles stay readable, but
/// keeps the same accent-bar language as the rest of the dashboard.
pub fn content_heading(ui: &mut Ui, text: impl Into<String>) {
    content_heading_accent(ui, text, CYAN);
}

pub fn content_heading_accent(ui: &mut Ui, text: impl Into<String>, accent: Color32) {
    let text = text.into();
    ui.add_space(5.0);
    ui.horizontal(|ui| {
        let (bar, _) = ui.allocate_exact_size(Vec2::new(3.0, 15.0), Sense::hover());
        ui.painter().rect_filled(bar, 0.0, accent);
        ui.label(RichText::new(text).size(14.2).strong().color(TEXT));
    });
}

pub fn badge(ui: &mut Ui, text: &str, color: Color32) -> Response {
    egui::Frame::NONE
        .fill(color.gamma_multiply(0.14))
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.55)))
        .corner_radius(egui::CornerRadius::same(3))
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).font(pixel_soft_font(8.0)).color(color));
        })
        .response
}

pub fn stat_row(ui: &mut Ui, label: &str, value: &str, color: Color32) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(11.4).color(TEXT_DIM));
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(value)
                    .font(egui::FontId::monospace(11.4))
                    .color(color),
            );
        });
    });
}

/// A label/value row for a settings form. The value is right-aligned so the
/// eye can scan units (`2,200 citizens`, `1x`) without hunting through prose.
pub fn setting_row(ui: &mut Ui, label: &str, value: &str, color: Color32) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(11.2).color(TEXT_DIM));
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(value)
                    .font(egui::FontId::monospace(11.0))
                    .color(color),
            );
        });
    });
}

/// Consistent secondary action button used by the HUD control panels. Keeps
/// the dense left/right rails from looking like a pile of default widgets.
pub fn action_button(ui: &mut Ui, label: &str, accent: Color32) -> Response {
    ui.add(
        egui::Button::new(RichText::new(label).size(11.2).color(TEXT))
            .fill(BG_CARD)
            .stroke(Stroke::new(1.0, accent.gamma_multiply(0.42)))
            .corner_radius(egui::CornerRadius::same(3))
            .min_size(Vec2::new(0.0, 22.0)),
    )
    .on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Small muted caption line. Pairs with `section_header_accent` so secondary
/// read-outs sit on a consistent 10-11px type step.
pub fn caption(ui: &mut Ui, text: impl Into<String>) {
    ui.add(egui::Label::new(RichText::new(text).size(10.4).color(TEXT_FAINT)).wrap());
}

/// Fills otherwise empty inspector space with a friendly, informative state
/// instead of a large black void. Glyph is any short unicode/emoji marker.
pub fn empty_state(ui: &mut Ui, glyph: &str, title: &str, body: &str) {
    ui.add_space(6.0);
    egui::Frame::NONE
        .fill(BG_INSET)
        .stroke(Stroke::new(1.0, STROKE_DIM))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(Margin::symmetric(12, 11))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.vertical_centered(|ui| {
                ui.label(RichText::new(glyph).size(18.0).color(STROKE_HI));
                ui.add_space(2.0);
                ui.label(
                    RichText::new(title)
                        .font(pixel_soft_font(8.2))
                        .color(TEXT_DIM),
                );
                ui.add_space(3.0);
                ui.add(egui::Label::new(RichText::new(body).size(10.6).color(TEXT_FAINT)).wrap());
            });
        });
}

/// Truncate a string in the middle while preserving its head and tail. Used by
/// compact HUD/status lines where the most useful parts are both ends (version,
/// seed) and the middle can be elided.
pub fn truncate_middle(text: &str, max_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if max_chars == 0 {
        return String::new();
    }
    if chars.len() <= max_chars {
        return text.to_string();
    }
    if max_chars <= 3 {
        return chars.into_iter().take(max_chars).collect();
    }
    let keep = max_chars - 1;
    let head = keep.div_ceil(2);
    let tail = keep - head;
    let mut out: String = chars.iter().take(head).collect();
    out.push('…');
    out.extend(chars.iter().skip(chars.len() - tail));
    out
}

/// A compact top-bar tab that reads as a segmented control rather than a row
/// of default egui buttons.
pub fn tab(ui: &mut Ui, selected: bool, label: &str) -> Response {
    let text = RichText::new(label)
        .size(11.5)
        .color(if selected { TEXT } else { TEXT_DIM });
    let fill = if selected {
        Color32::from_rgb(24, 52, 82)
    } else {
        Color32::TRANSPARENT
    };
    let stroke = if selected {
        Stroke::new(1.0, CYAN.gamma_multiply(0.8))
    } else {
        Stroke::new(1.0, Color32::TRANSPARENT)
    };
    ui.add(
        egui::Button::new(text)
            .fill(fill)
            .stroke(stroke)
            .corner_radius(egui::CornerRadius::same(3))
            .min_size(Vec2::new(0.0, 22.0)),
    )
}

pub fn hairline(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
    ui.painter().line_segment(
        [rect.left_center(), rect.right_center()],
        Stroke::new(1.0, STROKE_DIM),
    );
}

pub fn accent_tint(color: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn has_glyph(bytes: &[u8], ch: char) -> bool {
        let face = ttf_parser::Face::parse(bytes, 0).expect("font should parse");
        face.glyph_index(ch).is_some()
    }

    #[test]
    fn truncate_middle_keeps_head_and_tail() {
        assert_eq!(truncate_middle("short", 10), "short");
        assert_eq!(
            truncate_middle("autosave 60s v0.4.2 seed 42", 14)
                .chars()
                .count(),
            14
        );
        assert_eq!(truncate_middle("abcdefghij", 7), "abc…hij".to_string());
        assert_eq!(truncate_middle("abcdef", 0), "");
        assert_eq!(truncate_middle("abcdef", 2), "ab");
    }

    #[test]
    fn bundled_fonts_cover_arabic_and_modern_symbols() {
        let arabic = include_bytes!("../../assets/fonts/ArabicUI.ttf");
        assert!(has_glyph(arabic, '\u{0627}'), "Arabic alef missing");
        assert!(has_glyph(arabic, '\u{FEDF}'), "Arabic initial lam missing");
        assert!(has_glyph(arabic, '\u{FEFC}'), "lam-alef ligature missing");

        let emoji = include_bytes!("../../assets/fonts/UIEmoji.ttf");
        for ch in [
            '\u{2699}',
            '\u{1F680}',
            '\u{1FA90}',
            '\u{1F9A0}',
            '\u{26A0}',
        ] {
            assert!(
                has_glyph(emoji, ch),
                "missing UI symbol U+{:04X}",
                ch as u32
            );
        }

        let pixel = include_bytes!("../../assets/fonts/Silkscreen-Regular.ttf");
        for ch in ['G', '2', 'D', ':', '/'] {
            assert!(has_glyph(pixel, ch), "pixel font missing {ch:?}");
        }
    }
}
