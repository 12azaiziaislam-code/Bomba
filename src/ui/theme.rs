//! Shared visual language for the whole application.
//!
//! The UI deliberately uses one palette, one spacing scale and one type scale:
//! crisp Silkscreen for machine labels, Ubuntu for prose, Hack for numbers,
//! Noto Naskh for Arabic and Noto Emoji for symbols. Keeping all of that in one
//! module means the start menu and the in-game HUD cannot drift apart again.

// This module is the shared design system: helpers land here before panels adopt
// them, so allow unused items instead of warning on every new widget.
#![allow(dead_code)]

use eframe::egui::{
    self, Align, Color32, FontData, FontDefinitions, FontFamily, FontId, Margin, Response,
    RichText, Sense, Stroke, TextureHandle, Ui, Vec2,
};
use std::sync::Arc;

pub const PIXEL: &str = "pixel";
pub const PIXEL_SOFT: &str = "pixel_soft";
pub const ARABIC: &str = "arabic";

// ---------------------------------------------------------------------------
// Palette
// ---------------------------------------------------------------------------

// Background layers step up in even luminance so nested surfaces stay
// readable: void < inset < panel < panel_alt < card < card_hovered.
pub const BG_VOID: Color32 = Color32::from_rgb(5, 8, 16);
pub const BG_PANEL: Color32 = Color32::from_rgb(10, 15, 27);
pub const BG_PANEL_ALT: Color32 = Color32::from_rgb(13, 20, 35);
pub const BG_CARD: Color32 = Color32::from_rgb(16, 25, 43);
pub const BG_CARD_HI: Color32 = Color32::from_rgb(23, 36, 60);
pub const BG_INSET: Color32 = Color32::from_rgb(7, 11, 20);

pub const STROKE_DIM: Color32 = Color32::from_rgb(30, 44, 67);
pub const STROKE: Color32 = Color32::from_rgb(52, 74, 107);
pub const STROKE_HI: Color32 = Color32::from_rgb(96, 140, 190);

pub const TEXT: Color32 = Color32::from_rgb(231, 239, 250);
pub const TEXT_DIM: Color32 = Color32::from_rgb(154, 170, 194);
pub const TEXT_FAINT: Color32 = Color32::from_rgb(106, 122, 146);

pub const GOLD: Color32 = Color32::from_rgb(250, 209, 116);
pub const CYAN: Color32 = Color32::from_rgb(118, 214, 248);
pub const TEAL: Color32 = Color32::from_rgb(104, 229, 192);
pub const GREEN: Color32 = Color32::from_rgb(122, 232, 158);
pub const BLUE: Color32 = Color32::from_rgb(118, 171, 244);
pub const VIOLET: Color32 = Color32::from_rgb(195, 152, 252);
pub const AMBER: Color32 = Color32::from_rgb(244, 176, 88);
pub const RED: Color32 = Color32::from_rgb(240, 120, 114);

/// Stable clade colour for a heritable hue in `[0, 1)`. The value is kept
/// bright enough for dark HUD cards and for a one-pixel world accent, so the
/// same lineage reads identically in the inspector, the map and the world.
pub fn lineage_color(hue: f32) -> Color32 {
    let h = hue.rem_euclid(1.0) * 6.0;
    let c = 0.64;
    let x = c * (1.0 - (h % 2.0 - 1.0).abs());
    let (r, g, b) = match h as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = 0.34;
    Color32::from_rgb(
        ((r + m).min(1.0) * 255.0) as u8,
        ((g + m).min(1.0) * 255.0) as u8,
        ((b + m).min(1.0) * 255.0) as u8,
    )
}

// ---------------------------------------------------------------------------
// Design tokens: one 4px spacing scale, one type scale, one corner scale.
// ---------------------------------------------------------------------------

pub const SPACE_1: f32 = 4.0;
pub const SPACE_2: f32 = 8.0;
pub const SPACE_3: f32 = 12.0;
pub const SPACE_4: f32 = 16.0;

pub const RADIUS_SM: u8 = 3;
pub const RADIUS_MD: u8 = 4;
pub const RADIUS_LG: u8 = 6;

pub const FONT_MICRO: f32 = 8.0;
pub const FONT_CAPTION: f32 = 10.4;
pub const FONT_BODY: f32 = 11.4;
pub const FONT_LABEL: f32 = 12.8;
pub const FONT_TITLE: f32 = 14.2;

/// Base size of the `Body` text style. Accessibility font scaling is expressed
/// relative to this value so the default settings reproduce the stock theme.
pub const BASE_BODY_PX: f32 = 12.8;

// ---------------------------------------------------------------------------
// Accessibility tokens
// ---------------------------------------------------------------------------

/// High-contrast text ramp. Pure white plus two deliberately bright greys so
/// the three hierarchy steps survive on dark panels and in bright rooms.
pub const HC_TEXT: Color32 = Color32::from_rgb(255, 255, 255);
pub const HC_TEXT_DIM: Color32 = Color32::from_rgb(222, 232, 244);
pub const HC_TEXT_FAINT: Color32 = Color32::from_rgb(186, 201, 220);
pub const HC_STROKE: Color32 = Color32::from_rgb(132, 168, 210);

/// Semantic accent colours for one colour-vision mode. Call sites that need a
/// success/warning/error hint should prefer these over the raw palette so the
/// accessibility choice actually reaches the screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PaletteTokens {
    pub success: Color32,
    pub warning: Color32,
    pub danger: Color32,
    pub info: Color32,
    pub accent: Color32,
}

/// Okabe–Ito derived palettes. The default mode is the game's existing
/// blue/gold scheme; the two CVD modes avoid red-green pairs and keep the
/// semantic colours distinguishable by luminance as well as hue.
pub fn palette_tokens(palette: super::menu::ColorBlindPalette) -> PaletteTokens {
    use super::menu::ColorBlindPalette;
    match palette {
        ColorBlindPalette::Default => PaletteTokens {
            success: GREEN,
            warning: AMBER,
            danger: RED,
            info: CYAN,
            accent: GOLD,
        },
        ColorBlindPalette::Deuteranopia => PaletteTokens {
            success: Color32::from_rgb(0, 158, 115),
            warning: Color32::from_rgb(230, 159, 0),
            danger: Color32::from_rgb(213, 94, 0),
            info: Color32::from_rgb(0, 114, 178),
            accent: Color32::from_rgb(240, 228, 66),
        },
        ColorBlindPalette::Protanopia => PaletteTokens {
            success: Color32::from_rgb(86, 180, 233),
            warning: Color32::from_rgb(240, 228, 66),
            danger: Color32::from_rgb(213, 94, 0),
            info: Color32::from_rgb(204, 121, 167),
            accent: Color32::from_rgb(230, 159, 0),
        },
    }
}

/// Text ramp selection shared by the settings panel and the live style pass.
pub fn contrast_text(high_contrast: bool) -> (Color32, Color32, Color32) {
    if high_contrast {
        (HC_TEXT, HC_TEXT_DIM, HC_TEXT_FAINT)
    } else {
        (TEXT, TEXT_DIM, TEXT_FAINT)
    }
}

/// Scale one stock font size to a user-selected body size. Results are gently
/// bounded so a deliberate large setting can never produce unreadably huge or
/// hairline text in compact panels.
pub fn scale_font(stock_px: f32, body_px: f32) -> f32 {
    let ratio = if body_px.is_finite() {
        (body_px / BASE_BODY_PX).clamp(0.72, 1.55)
    } else {
        1.0
    };
    (stock_px * ratio).clamp(6.0, 34.0)
}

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

// ---------------------------------------------------------------------------
// Nine-slice panel frame
// ---------------------------------------------------------------------------
//
// A 3x3 procedural texture: four 4 px corners, four stretchable edges and a
// transparent centre. Panels keep their cheap flat fill, then this frame is
// painted over the outer 4 px with a 1 px highlight/dark bevel. Corners are
// never scaled, so the frame stays crisp from a 190 px inspector rail to a
// 1280 px dashboard. If the texture cannot be created (a headless context or a
// future renderer without texture support), callers fall back to the original
// flat Frame with its 1 px stroke.

pub const NINE_SLICE_CELL_PX: usize = 4;
pub const NINE_SLICE_TEXTURE_PX: usize = NINE_SLICE_CELL_PX * 3;
pub const NINE_SLICE_BORDER: f32 = NINE_SLICE_CELL_PX as f32;

fn nine_slice_texture_id() -> egui::Id {
    egui::Id::new("genesis_theme_nine_slice_frame_v1")
}

fn nine_slice_image() -> egui::ColorImage {
    let n = NINE_SLICE_TEXTURE_PX;
    let mut pixels = vec![0u8; n * n * 4];
    let mut put = |x: usize, y: usize, c: Color32| {
        let i = (y * n + x) * 4;
        pixels[i] = c.r();
        pixels[i + 1] = c.g();
        pixels[i + 2] = c.b();
        pixels[i + 3] = c.a();
    };

    // Outer bevel: lit top/left, dark bottom/right. The second pixel carries a
    // quieter inner line so the frame still reads on very dark panels.
    for i in 0..n {
        put(i, 0, STROKE_HI);
        put(0, i, STROKE);
        put(i, n - 1, BG_INSET);
        put(n - 1, i, BG_INSET);
    }
    for i in 1..4 {
        put(i, 1, BG_CARD_HI);
        put(1, i, BG_CARD_HI);
        put(i, n - 2, STROKE_DIM);
        put(n - 2, i, STROKE_DIM);
    }
    // Tiny corner brackets make the 4 px corners read as deliberate pixel art
    // instead of a generic rounded rectangle.
    put(1, 1, STROKE_HI);
    put(NINE_SLICE_CELL_PX + 1, 1, STROKE);
    put(1, NINE_SLICE_CELL_PX + 1, STROKE);
    put(n - 2, n - 2, BG_INSET);

    egui::ColorImage::from_rgba_unmultiplied([n, n], &pixels)
}

/// Cached 12x12 frame texture. `None` means the caller must use the flat
/// fallback; this keeps card drawing safe on contexts where texture upload is
/// unavailable.
pub fn nine_slice_texture(ctx: &egui::Context) -> Option<TextureHandle> {
    let id = nine_slice_texture_id();
    if let Some(handle) = ctx.data_mut(|d| d.get_temp::<TextureHandle>(id)) {
        return Some(handle);
    }
    let handle = ctx.load_texture(
        "theme_nine_slice_frame",
        nine_slice_image(),
        egui::TextureOptions::NEAREST,
    );
    ctx.data_mut(|d| d.insert_temp(id, handle.clone()));
    Some(handle)
}

/// UV rectangles for the nine source cells, row-major. A quarter-texel inset
/// prevents NEAREST sampling from bleeding a neighbouring cell at high DPI.
pub fn nine_slice_uv_cells(cell_px: usize, texture_px: usize) -> [[egui::Rect; 3]; 3] {
    let cell = cell_px.max(1) as f32;
    let tex = texture_px.max(cell_px.max(1) * 3) as f32;
    let inset = 0.25_f32.min(cell * 0.10);
    let mut cells = [[egui::Rect::NOTHING; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            let x0 = col as f32 * cell;
            let y0 = row as f32 * cell;
            cells[row][col] = egui::Rect::from_min_max(
                egui::pos2((x0 + inset) / tex, (y0 + inset) / tex),
                egui::pos2((x0 + cell - inset) / tex, (y0 + cell - inset) / tex),
            );
        }
    }
    cells
}

/// Destination rectangles for a panel `rect`. The border is clamped to half the
/// shorter side so degenerate or very small panels never produce overlapping
/// quads or negative-size rectangles.
pub fn nine_slice_dest_cells(rect: egui::Rect, border: f32) -> [[egui::Rect; 3]; 3] {
    let w = rect.width().max(0.0);
    let h = rect.height().max(0.0);
    let b = if border.is_finite() {
        border.max(0.0).min(w * 0.5).min(h * 0.5)
    } else {
        0.0
    };
    let xs = [rect.left(), rect.left() + b, rect.right() - b, rect.right()];
    let ys = [rect.top(), rect.top() + b, rect.bottom() - b, rect.bottom()];
    let mut cells = [[egui::Rect::NOTHING; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            cells[row][col] = egui::Rect::from_min_max(
                egui::pos2(xs[col], ys[row]),
                egui::pos2(xs[col + 1], ys[row + 1]),
            );
        }
    }
    cells
}

fn nine_slice_mesh(
    rect: egui::Rect,
    border: f32,
    texture: &TextureHandle,
    tint: Color32,
) -> egui::Mesh {
    let uvs = nine_slice_uv_cells(NINE_SLICE_CELL_PX, NINE_SLICE_TEXTURE_PX);
    let dst = nine_slice_dest_cells(rect, border);
    let mut mesh = egui::Mesh::default();
    mesh.texture_id = texture.id();
    for row in 0..3 {
        for col in 0..3 {
            let cell = dst[row][col];
            if cell.width() > 0.0 && cell.height() > 0.0 {
                mesh.add_rect_with_uv(cell, uvs[row][col], tint);
            }
        }
    }
    mesh
}

/// Paint the cached 9-slice over an already-filled panel. Returns `false` when
/// no texture is available, which is the explicit flat-frame fallback signal.
pub fn paint_nine_slice(
    painter: &egui::Painter,
    rect: egui::Rect,
    border: f32,
    texture: Option<&TextureHandle>,
    tint: Color32,
) -> bool {
    let Some(texture) = texture else {
        return false;
    };
    let mesh = nine_slice_mesh(rect, border, texture, tint);
    if mesh.is_empty() {
        return false;
    }
    painter.add(egui::Shape::mesh(mesh));
    true
}

/// Shared framed-surface implementation for cards and key panels. The body is
/// filled and laid out exactly like the old flat Frame; when the procedural
/// frame texture is ready, its bevel is painted over the outer 4 px afterwards
/// (inside the regular 7-12 px content margin, so text is never covered).
fn framed_surface<R>(
    ui: &mut Ui,
    fill: Color32,
    accent: Option<Color32>,
    margin: Margin,
    add: impl FnOnce(&mut Ui) -> R,
) -> egui::InnerResponse<R> {
    let texture = nine_slice_texture(ui.ctx());
    let mut frame = egui::Frame::NONE
        .fill(fill)
        .corner_radius(egui::CornerRadius::same(RADIUS_LG))
        .inner_margin(margin);
    if texture.is_none() {
        // The pre-9-slice frame, kept bit-for-bit as the fallback.
        frame = frame.stroke(Stroke::new(1.0, STROKE_DIM));
    }
    let response = frame.show(ui, add);
    if let Some(texture) = texture.as_ref() {
        let rect = response.response.rect;
        paint_nine_slice(ui.painter(), rect, NINE_SLICE_BORDER, Some(texture), Color32::WHITE);
        if let Some(accent) = accent {
            // Per-accent corner ticks: the shared texture stays neutral, while
            // every card keeps its semantic colour without a texture per hue.
            let p = ui.painter();
            p.line_segment(
                [
                    rect.left_top() + Vec2::new(2.0, 1.5),
                    rect.left_top() + Vec2::new(10.0, 1.5),
                ],
                Stroke::new(1.0, accent.gamma_multiply(0.85)),
            );
            p.line_segment(
                [
                    rect.left_top() + Vec2::new(1.5, 2.0),
                    rect.left_top() + Vec2::new(1.5, 9.0),
                ],
                Stroke::new(1.0, accent.gamma_multiply(0.70)),
            );
        }
    }
    response
}

/// A section card with an accent header, uniform 4 px-grid padding and the
/// shared 9-slice bevel. This is the canonical panel used by inspectors and
/// dashboards; `section_card` remains as the heading-style variant.
pub fn card<R>(
    ui: &mut Ui,
    accent: Color32,
    title: &str,
    add: impl FnOnce(&mut Ui) -> R,
) -> R {
    framed_surface(ui, BG_CARD, Some(accent), Margin::symmetric(10, 7), |ui| {
        ui.set_width(ui.available_width());
        section_header_accent(ui, title, accent);
        add(ui)
    })
    .inner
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
    // `horizontal_top` plus an explicit wrap keeps long tab titles inside the
    // inspector instead of painting through the panel border. The accent bar
    // stays anchored to the first line when the title wraps.
    ui.horizontal_top(|ui| {
        let (bar, _) = ui.allocate_exact_size(Vec2::new(3.0, 15.0), Sense::hover());
        ui.painter().rect_filled(bar, 0.0, accent);
        ui.add(egui::Label::new(RichText::new(text).size(14.2).strong().color(TEXT)).wrap());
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

/// Label/value row. The label column is measured so long labels wrap onto a
/// second line instead of being clipped by the right-aligned value.
pub fn stat_row(ui: &mut Ui, label: &str, value: &str, color: Color32) {
    let value_font = egui::FontId::monospace(FONT_BODY);
    let avail = ui.available_width();
    let value_w = ui
        .painter()
        .layout_no_wrap(value.to_owned(), value_font.clone(), color)
        .size()
        .x
        .min((avail * 0.62).max(48.0));
    let label_w = (avail - value_w - SPACE_2).max(avail * 0.34);
    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(label_w, 0.0),
            egui::Layout::top_down(Align::Min),
            |ui| {
                ui.add(
                    egui::Label::new(RichText::new(label).size(FONT_BODY).color(TEXT_DIM))
                        .wrap(),
                );
            },
        );
        // Constrain the value to its measured slot instead of letting a long
        // sentence push the whole row past the panel edge.
        ui.allocate_ui_with_layout(
            Vec2::new(value_w.max(48.0), 0.0),
            egui::Layout::top_down(Align::Max),
            |ui| {
                ui.add(
                    egui::Label::new(RichText::new(value).font(value_font).color(color)).wrap(),
                );
            },
        );
    });
}

/// Three-argument convenience wrapper for `stat_row` that uses the primary text
/// colour. Kept separate so the existing four-argument call sites still build.
pub fn stat_row_plain(ui: &mut Ui, label: &str, value: &str) {
    stat_row(ui, label, value, TEXT);
}

/// Same as `stat_row` but prefixes the quiet label with a 12x12 atlas icon.
/// Keeps the label wrapping behaviour so narrow inspector columns never clip.
pub fn stat_row_icon(
    ui: &mut Ui,
    label: &str,
    value: &str,
    color: Color32,
    icon: Option<&TextureHandle>,
) {
    let value_font = egui::FontId::monospace(FONT_BODY);
    let avail = ui.available_width();
    let value_w = ui
        .painter()
        .layout_no_wrap(value.to_owned(), value_font.clone(), color)
        .size()
        .x
        .min((avail * 0.62).max(48.0));
    let label_w = (avail - value_w - SPACE_2).max(avail * 0.34);
    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(label_w, 0.0),
            egui::Layout::top_down(Align::Min),
            |ui| {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if let Some(icon) = icon {
                        ui.add(egui::Image::new(icon).fit_to_exact_size(Vec2::splat(12.0)));
                    }
                    ui.add(
                        egui::Label::new(RichText::new(label).size(FONT_BODY).color(TEXT_DIM))
                            .wrap(),
                    );
                });
            },
        );
        // Constrain the value to its measured slot instead of letting a long
        // sentence push the whole row past the panel edge.
        ui.allocate_ui_with_layout(
            Vec2::new(value_w.max(48.0), 0.0),
            egui::Layout::top_down(Align::Max),
            |ui| {
                ui.add(
                    egui::Label::new(RichText::new(value).font(value_font).color(color)).wrap(),
                );
            },
        );
    });
}

/// Full-width variant: label above, value below. Use for long values (sentence
/// fragments, lists of names) where a side-by-side row would clip.
pub fn stat_row_wide(ui: &mut Ui, label: &str, value: &str, color: Color32) {
    ui.vertical(|ui| {
        ui.add(
            egui::Label::new(RichText::new(label).size(FONT_CAPTION).color(TEXT_FAINT)).wrap(),
        );
        ui.add_space(1.0);
        ui.add(
            egui::Label::new(RichText::new(value).size(FONT_BODY).color(color)).wrap(),
        );
    });
}

/// A framed dashboard section with an accent notch heading and uniform padding.
/// Returns the frame response so callers can attach hover/scroll behaviour.
pub fn section_card<R>(
    ui: &mut Ui,
    title: &str,
    accent: Color32,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> egui::InnerResponse<R> {
    framed_surface(
        ui,
        BG_CARD,
        Some(accent),
        Margin::same(SPACE_3 as i8),
        |ui| {
            ui.set_width(ui.available_width());
            let (rule, _) =
                ui.allocate_exact_size(Vec2::new(ui.available_width(), 2.0), Sense::hover());
            ui.painter().rect_filled(
                egui::Rect::from_min_size(rule.min, Vec2::new(28.0, 2.0)),
                egui::CornerRadius::same(1),
                accent,
            );
            ui.painter().line_segment(
                [rule.left_bottom(), rule.right_bottom()],
                Stroke::new(1.0, STROKE_DIM),
            );
            ui.add_space(SPACE_2);
            ui.horizontal(|ui| {
                let (bar, _) = ui.allocate_exact_size(Vec2::new(3.0, 12.0), Sense::hover());
                ui.painter().rect_filled(bar, 0.0, accent);
                ui.add_space(SPACE_1);
                ui.label(
                    RichText::new(title.to_uppercase())
                        .font(pixel_font(9.5))
                        .color(TEXT),
                );
            });
            ui.add_space(SPACE_1);
            add_contents(ui)
        },
    )
}

/// Pill-shaped metadata chip. Same visual language as `badge` but with roomier
/// proportions for values that sit inline with body text.
pub fn chip(ui: &mut Ui, text: &str, color: Color32) -> Response {
    egui::Frame::NONE
        .fill(color.gamma_multiply(0.16))
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.60)))
        .corner_radius(egui::CornerRadius::same(RADIUS_SM))
        .inner_margin(Margin::symmetric(7, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(FONT_CAPTION + 0.2).color(color));
        })
        .response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Red alert chip with the standard warning glyph.
pub fn alert_chip(ui: &mut Ui, text: &str) -> Response {
    chip(ui, &format!("\u{26A0} {text}"), RED)
}

/// Amber advisory chip, one step softer than `alert_chip`.
pub fn warn_chip(ui: &mut Ui, text: &str) -> Response {
    chip(ui, &format!("\u{26A0} {text}"), AMBER)
}

/// Dense toolbar button with an explicit selected state.
pub fn toolbar_button(ui: &mut Ui, label: &str, active: bool) -> Response {
    let (fill, stroke, text) = if active {
        (
            CYAN.gamma_multiply(0.18),
            Stroke::new(1.0, CYAN.gamma_multiply(0.75)),
            TEXT,
        )
    } else {
        (BG_CARD, Stroke::new(1.0, STROKE_DIM), TEXT_DIM)
    };
    ui.add(
        egui::Button::new(RichText::new(label).size(FONT_BODY).color(text))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(egui::CornerRadius::same(RADIUS_SM))
            .min_size(Vec2::new(0.0, 22.0)),
    )
    .on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Square glyph button for close/expand/step controls.
pub fn icon_button(ui: &mut Ui, glyph: &str, tooltip: &str) -> Response {
    ui.add(
        egui::Button::new(RichText::new(glyph).size(12.0).color(TEXT_DIM))
            .fill(BG_INSET)
            .stroke(Stroke::new(1.0, STROKE_DIM))
            .corner_radius(egui::CornerRadius::same(RADIUS_SM))
            .min_size(Vec2::splat(22.0)),
    )
    .on_hover_text(tooltip)
    .on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Square atlas-icon button for close/expand/zoom controls. `glyph` is the
/// text fallback when the requested texture is unavailable.
pub fn icon_button_icon(
    ui: &mut Ui,
    icon: Option<&TextureHandle>,
    glyph: &str,
    tooltip: &str,
) -> Response {
    let Some(icon) = icon else {
        return icon_button(ui, glyph, tooltip);
    };
    let image = egui::Image::new(icon).fit_to_exact_size(Vec2::splat(14.0));
    ui.add(
        egui::Button::image(image)
            .fill(BG_INSET)
            .stroke(Stroke::new(1.0, STROKE_DIM))
            .corner_radius(egui::CornerRadius::same(RADIUS_SM))
            .min_size(Vec2::splat(22.0)),
    )
    .on_hover_text(tooltip)
    .on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Label + slider + unit on one row, with a quiet label column that wraps.
pub fn slider_row<R: egui::emath::Numeric>(
    ui: &mut Ui,
    label: &str,
    value: &mut R,
    range: std::ops::RangeInclusive<R>,
    unit: &str,
) -> Response {
    ui.horizontal(|ui| {
        let label_w = 96.0_f32.min((ui.available_width() * 0.45).max(48.0));
        ui.allocate_ui_with_layout(
            Vec2::new(label_w, 0.0),
            egui::Layout::top_down(Align::Min),
            |ui| {
                ui.add(
                    egui::Label::new(RichText::new(label).size(11.2).color(TEXT_DIM)).wrap(),
                );
            },
        );
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            let mut slider = egui::Slider::new(value, range).show_value(true);
            if !unit.is_empty() {
                slider = slider.suffix(format!(" {unit}"));
            }
            ui.add_sized(
                Vec2::new(ui.available_width().max(72.0), 18.0),
                slider,
            )
        })
        .inner
    })
    .inner
}

/// Centred empty state with a title, explanation and caller-provided actions.
pub fn empty_state_card(
    ui: &mut Ui,
    title: &str,
    body: &str,
    actions: impl FnOnce(&mut Ui),
) -> Response {
    egui::Frame::NONE
        .fill(BG_INSET)
        .stroke(Stroke::new(1.0, STROKE_DIM))
        .corner_radius(egui::CornerRadius::same(RADIUS_LG))
        .inner_margin(Margin::same(SPACE_3 as i8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("\u{25C7}").size(18.0).color(STROKE_HI));
                ui.add_space(SPACE_1);
                ui.label(
                    RichText::new(title)
                        .size(FONT_LABEL)
                        .strong()
                        .color(TEXT_DIM),
                );
                ui.add_space(SPACE_1);
                ui.add(
                    egui::Label::new(
                        RichText::new(body).size(FONT_CAPTION).color(TEXT_FAINT),
                    )
                    .wrap(),
                );
                ui.add_space(SPACE_2);
                actions(ui);
            });
        })
        .response
}

/// Keycap used in shortcut hints, e.g. `kbd(ui, "F1")`.
pub fn kbd(ui: &mut Ui, text: &str) -> Response {
    egui::Frame::NONE
        .fill(BG_PANEL_ALT)
        .stroke(Stroke::new(1.0, STROKE))
        .corner_radius(egui::CornerRadius::same(RADIUS_SM))
        .inner_margin(Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text)
                    .font(pixel_soft_font(7.6))
                    .color(TEXT_DIM),
            );
        })
        .response
}

/// Group digits with commas. Pure helper so panels format counts identically.
pub fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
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
            .min_size(Vec2::new(0.0, 22.0))
            // Buttons in a plain horizontal row default to `Extend`, which
            // pushes long labels under the panel border. Wrapping keeps every
            // label readable at the 200-300 px rail widths.
            .wrap(),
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

/// Characters that fit in a panel header's right-hand status label once the
/// left title and its inset have been reserved. Returns `0` when the label
/// should be omitted rather than painted across the title.
///
/// The header paints both labels with the painter, so this budget is what
/// keeps "SCIENTIFIC INSPECTOR" and "RESEARCH DIRECTORATE" from colliding
/// when the inspector is dragged to its 190 px minimum width.
pub fn header_right_budget(
    available_width: f32,
    title_width: f32,
    avg_right_char_px: f32,
) -> usize {
    if !available_width.is_finite()
        || !title_width.is_finite()
        || !avg_right_char_px.is_finite()
        || avg_right_char_px <= 0.0
    {
        return 0;
    }
    let room = available_width - 12.0 - title_width - SPACE_2;
    if room < avg_right_char_px {
        0
    } else {
        (room / avg_right_char_px).floor() as usize
    }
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

/// Segmented-control tab with a 16x16 atlas icon. Falls back to the text-only
/// tab when the texture is absent, so old call sites and missing ids stay
/// usable. The icon/label gap is 4 px and the text label is always kept.
pub fn tab_icon(
    ui: &mut Ui,
    selected: bool,
    label: &str,
    icon: Option<&TextureHandle>,
) -> Response {
    let Some(icon) = icon else {
        return tab(ui, selected, label);
    };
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
    let image = egui::Image::new(icon).fit_to_exact_size(Vec2::splat(13.0));
    ui.scope(|ui| {
        ui.spacing_mut().icon_spacing = 4.0;
        ui.add(
            egui::Button::image_and_text(image, text)
                .fill(fill)
                .stroke(stroke)
                .corner_radius(egui::CornerRadius::same(3))
                .min_size(Vec2::new(0.0, 22.0)),
        )
    })
    .inner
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
    fn thousands_groups_digits() {
        assert_eq!(thousands(0), "0");
        assert_eq!(thousands(42), "42");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(1_000), "1,000");
        assert_eq!(thousands(2_200), "2,200");
        assert_eq!(thousands(1_234_567), "1,234,567");
    }

    #[test]
    fn spacing_scale_is_4px_grid() {
        for step in [SPACE_1, SPACE_2, SPACE_3, SPACE_4] {
            assert_eq!(step % 4.0, 0.0);
        }
        assert!(SPACE_1 < SPACE_2 && SPACE_2 < SPACE_3 && SPACE_3 < SPACE_4);
    }

    #[test]
    fn background_layers_increase_in_luminance() {
        let lum = |c: Color32| 0.2126 * c.r() as f32 + 0.7152 * c.g() as f32 + 0.0722 * c.b() as f32;
        assert!(lum(BG_VOID) < lum(BG_INSET));
        assert!(lum(BG_INSET) < lum(BG_PANEL));
        assert!(lum(BG_PANEL) < lum(BG_PANEL_ALT));
        assert!(lum(BG_PANEL_ALT) < lum(BG_CARD));
        assert!(lum(BG_CARD) < lum(BG_CARD_HI));
    }

    #[test]
    fn text_contrast_is_legible_on_cards() {
        let lum = |c: Color32| 0.2126 * c.r() as f32 + 0.7152 * c.g() as f32 + 0.0722 * c.b() as f32;
        assert!((lum(TEXT) - lum(BG_CARD)).abs() > 100.0);
        assert!((lum(TEXT_DIM) - lum(BG_CARD)).abs() > 50.0);
        assert!((lum(TEXT_FAINT) - lum(BG_CARD)).abs() > 25.0);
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
    fn header_status_budget_shrinks_with_the_panel() {
        // At the 300 px inspector default the 20-character right label fits.
        assert!(header_right_budget(276.0, 90.0, 3.2) >= 20);
        // At the 190 px minimum only an elided label can be painted.
        let narrow = header_right_budget(166.0, 90.0, 3.2);
        assert!((4..20).contains(&narrow), "budget was {narrow}");
        // If the title itself consumes the row the label is skipped entirely.
        assert_eq!(header_right_budget(150.0, 140.0, 3.2), 0);
        // Non-finite layout values never panic or produce a giant label.
        assert_eq!(header_right_budget(f32::NAN, 90.0, 3.2), 0);
        assert_eq!(header_right_budget(276.0, 90.0, 0.0), 0);
    }

    #[test]
    fn lineage_colours_are_stable_bright_and_distinct() {
        let a = lineage_color(0.10);
        let b = lineage_color(0.45);
        let c = lineage_color(0.80);
        assert_eq!(a, lineage_color(0.10));
        assert_ne!(a, b);
        assert_ne!(b, c);
        for color in [a, b, c, lineage_color(-0.3), lineage_color(1.7)] {
            let lum = 0.2126 * color.r() as f32
                + 0.7152 * color.g() as f32
                + 0.0722 * color.b() as f32;
            assert!(lum > 90.0, "clade colour too dark for the HUD: {color:?}");
        }
    }

    #[test]
    fn nine_slice_uv_cells_are_ordered_and_do_not_bleed() {
        let cells = nine_slice_uv_cells(NINE_SLICE_CELL_PX, NINE_SLICE_TEXTURE_PX);
        let px = NINE_SLICE_TEXTURE_PX as f32;
        for row in 0..3 {
            for col in 0..3 {
                let uv = cells[row][col];
                let x0 = col as f32 * NINE_SLICE_CELL_PX as f32;
                let y0 = row as f32 * NINE_SLICE_CELL_PX as f32;
                assert!(uv.min.x * px >= x0);
                assert!(uv.min.y * px >= y0);
                assert!(uv.max.x * px <= x0 + NINE_SLICE_CELL_PX as f32);
                assert!(uv.max.y * px <= y0 + NINE_SLICE_CELL_PX as f32);
                assert!(uv.width() > 0.0 && uv.height() > 0.0);
                if col < 2 {
                    assert!(uv.max.x <= cells[row][col + 1].min.x);
                }
                if row < 2 {
                    assert!(uv.max.y <= cells[row + 1][col].min.y);
                }
            }
        }
        // The four corners address the four texture corners, not the centre.
        assert!(cells[0][0].min.x < 0.25 && cells[0][0].min.y < 0.25);
        assert!(cells[2][2].max.x > 0.75 && cells[2][2].max.y > 0.75);

        // The stretchable centre cell is fully transparent: the frame is a
        // border overlay and must never tint text or content.
        let image = nine_slice_image();
        let n = NINE_SLICE_TEXTURE_PX;
        for y in NINE_SLICE_CELL_PX..NINE_SLICE_CELL_PX * 2 {
            for x in NINE_SLICE_CELL_PX..NINE_SLICE_CELL_PX * 2 {
                assert_eq!(image.pixels[y * n + x].a(), 0, "centre pixel ({x},{y}) is opaque");
            }
        }
        assert!(image.pixels[0].a() > 0);
        assert!(image.pixels[(n - 1) * n + (n - 1)].a() > 0);
    }

    #[test]
    fn nine_slice_destination_keeps_corners_and_fits_1024_1280() {
        for width in [190.0_f32, 1024.0, 1280.0] {
            for height in [48.0_f32, 240.0, 720.0] {
                let rect = egui::Rect::from_min_size(egui::pos2(13.0, 7.0), Vec2::new(width, height));
                let cells = nine_slice_dest_cells(rect, NINE_SLICE_BORDER);
                for row in 0..3 {
                    for col in 0..3 {
                        let c = cells[row][col];
                        assert!(rect.contains_rect(c), "cell {row}/{col} escapes {rect:?}");
                        if col < 2 {
                            assert!((c.right() - cells[row][col + 1].left()).abs() < 1e-4);
                        }
                        if row < 2 {
                            assert!((c.bottom() - cells[row + 1][col].top()).abs() < 1e-4);
                        }
                    }
                }
                assert!((cells[0][0].width() - NINE_SLICE_BORDER).abs() < 1e-4);
                assert!((cells[2][2].height() - NINE_SLICE_BORDER).abs() < 1e-4);
                // The stretchable middle is never negative, even on a tiny chip.
                assert!(cells[1][1].width() >= 0.0 && cells[1][1].height() >= 0.0);
            }
        }

        // Degenerate panels clamp the border instead of folding rectangles.
        let tiny = egui::Rect::from_min_size(egui::Pos2::ZERO, Vec2::splat(3.0));
        let cells = nine_slice_dest_cells(tiny, NINE_SLICE_BORDER);
        assert!(cells[1][1].width() == 0.0);
        assert!(!cells[0][0].width().is_nan());
        let nan = nine_slice_dest_cells(tiny, f32::NAN);
        assert_eq!(nan[0][0].width(), 0.0);
        assert!(nan[2][2].right().is_finite());
    }

    #[test]
    fn nine_slice_frame_falls_back_to_flat_when_texture_is_missing() {
        egui::__run_test_ui(|ui| {
            let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, Vec2::new(320.0, 90.0));
            assert!(!paint_nine_slice(ui.painter(), rect, NINE_SLICE_BORDER, None, Color32::WHITE));
            // A real context uploads the cached texture; painting then succeeds.
            let texture = nine_slice_texture(ui.ctx()).expect("test context supports textures");
            assert!(paint_nine_slice(
                ui.painter(),
                rect,
                NINE_SLICE_BORDER,
                Some(&texture),
                Color32::WHITE
            ));
            assert!(nine_slice_texture(ui.ctx()).is_some());
        });
    }

    #[test]
    fn framed_card_layout_never_overflows_1024_or_1280() {
        for width in [1024.0_f32, 1280.0] {
            egui::__run_test_ui(|ui| {
                ui.allocate_ui_with_layout(
                    Vec2::new(width, 320.0),
                    egui::Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_width(width);
                        let response = framed_surface(
                            ui,
                            BG_CARD,
                            Some(CYAN),
                            Margin::symmetric(10, 7),
                            |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(RichText::new("responsive card").size(FONT_BODY));
                            },
                        );
                        assert!(response.response.rect.width() <= width + 0.5);
                        assert!(response.response.rect.height() > 0.0);
                        // 4 px bevel + 10 px inner margin always leaves real
                        // content width; the same holds at the 190 px rail.
                        assert!(response.response.rect.width() > 2.0 * NINE_SLICE_BORDER);
                    },
                );
            });
        }
    }

    #[test]
    fn icon_helpers_fall_back_to_text_when_texture_is_missing() {
        egui::__run_test_ui(|ui| {
            let tab = tab_icon(ui, false, "SOLAR", None);
            assert!(tab.rect.width() > 0.0 && tab.rect.height() > 0.0);
            let button = icon_button_icon(ui, None, "+", "Zoom in");
            assert!(button.rect.width() > 0.0 && button.rect.height() > 0.0);
        });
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
