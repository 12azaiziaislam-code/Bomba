//! Interactive institutional technology DAG.
//!
//! The simulation owns the truth: [`TechState`] decides what is complete and
//! [`TechState::set_research_target`] refuses anything whose DAG prerequisites
//! or era gate are unmet. This module is therefore a *view over* the real
//! graph. It never grants a technology, fabricates progress, or offers a node
//! whose prerequisites are missing. Clicking a node only asks the simulation
//! for a research order; the sim may still reject it and the reason is shown.

use super::theme;
use crate::sim::civilization::Tribe;
use crate::sim::tech::{
    InstitutionRequirement, IndustryRequirement, TechContext, TechEra, TechId, TechRequirement,
};
use eframe::egui::{
    self, Align, Align2, Color32, CursorIcon, FontId, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2,
};

const PAD: f32 = 22.0;
const LANE_HEADER_H: f32 = 27.0;
const LANE_PAD: f32 = 14.0;
const LANE_GAP: f32 = 14.0;
const NODE_W: f32 = 202.0;
const NODE_H: f32 = 72.0;
const NODE_GAP_X: f32 = 34.0;
const NODE_GAP_Y: f32 = 11.0;
const MIN_ZOOM: f32 = 0.55;
const MAX_ZOOM: f32 = 1.55;

/// Camera state for the tech screen. Kept in `GenesisApp` so the view survives
/// switching between the map and the tree.
pub struct TechTreeState {
    pub pan: Vec2,
    pub zoom: f32,
}

impl Default for TechTreeState {
    fn default() -> Self {
        Self {
            pan: Vec2::ZERO,
            zoom: 1.0,
        }
    }
}

impl TechTreeState {
    pub fn reset(&mut self) {
        self.pan = Vec2::ZERO;
        self.zoom = 1.0;
    }
}

/// What the player asked the simulation to do this frame.
#[derive(Default)]
pub struct TechTreeAction {
    pub set_target: Option<TechId>,
    pub clear_target: bool,
}

pub struct TechTreeView<'a> {
    pub tribe: &'a Tribe,
    pub ctx: &'a TechContext,
    pub notice: Option<&'a str>,
    pub notice_error: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NodeState {
    Complete,
    Target,
    Ready,
    Waiting,
    Locked,
}

impl NodeState {
    fn color(self) -> Color32 {
        match self {
            NodeState::Complete => theme::GREEN,
            NodeState::Target => theme::GOLD,
            NodeState::Ready => theme::CYAN,
            NodeState::Waiting => theme::AMBER,
            NodeState::Locked => theme::TEXT_FAINT,
        }
    }

    fn label(self) -> &'static str {
        match self {
            NodeState::Complete => "COMPLETE",
            NodeState::Target => "RESEARCH TARGET",
            NodeState::Ready => "AVAILABLE",
            NodeState::Waiting => "WAITING ON INSTITUTIONS",
            NodeState::Locked => "LOCKED",
        }
    }
}

/// Every node has one historical band for layout. This is presentation only;
/// the real gate is `node.era_gate`, which the detail panel always reports.
fn display_era(id: TechId) -> TechEra {
    match id {
        TechId::Fire | TechId::Tools | TechId::Shelter => TechEra::StoneAndFire,
        TechId::Agriculture | TechId::Masonry | TechId::Schooling => TechEra::Agriculture,
        TechId::Herbalism => TechEra::Medicine,
        TechId::Metallurgy => TechEra::Metallurgy,
        TechId::Writing | TechId::Mathematics | TechId::Universities => {
            TechEra::WritingAndSchools
        }
        TechId::Physics
        | TechId::Chemistry
        | TechId::Engineering
        | TechId::Electricity => TechEra::Engineering,
        TechId::Computing
        | TechId::FuelIndustry
        | TechId::EngineIndustry
        | TechId::AirframeIndustry
        | TechId::LaunchInfrastructure => TechEra::Computing,
        TechId::Rocketry | TechId::Aerospace => TechEra::Aerospace,
    }
}

const LANES: [TechEra; 8] = [
    TechEra::StoneAndFire,
    TechEra::Agriculture,
    TechEra::Medicine,
    TechEra::Metallurgy,
    TechEra::WritingAndSchools,
    TechEra::Engineering,
    TechEra::Computing,
    TechEra::Aerospace,
];

struct Layout {
    nodes: Vec<(TechId, Rect)>,
    lanes: Vec<(TechEra, Rect)>,
    content: Vec2,
}

fn layout() -> Layout {
    let mut lanes = Vec::with_capacity(LANES.len());
    let mut nodes = Vec::with_capacity(TechId::COUNT);
    let mut y = PAD;
    let inner_w = 5.0 * NODE_W + 4.0 * NODE_GAP_X + 2.0 * LANE_PAD;
    for era in LANES {
        let members: Vec<TechId> = TechId::ALL
            .into_iter()
            .filter(|id| display_era(*id) == era)
            .collect();
        let rows = members.len().max(1) as f32;
        let height =
            LANE_HEADER_H + LANE_PAD * 2.0 + rows * NODE_H + (rows - 1.0) * NODE_GAP_Y;
        lanes.push((era, Rect::from_min_size(Pos2::new(PAD, y), Vec2::new(inner_w, height))));
        for (i, id) in members.into_iter().enumerate() {
            let rect = Rect::from_min_size(
                Pos2::new(
                    PAD + LANE_PAD + i as f32 * (NODE_W + NODE_GAP_X),
                    y + LANE_HEADER_H + LANE_PAD + i as f32 * (NODE_H + NODE_GAP_Y),
                ),
                Vec2::new(NODE_W, NODE_H),
            );
            nodes.push((id, rect));
        }
        y += height + LANE_GAP;
    }
    let content = Vec2::new(PAD * 2.0 + inner_w, y);
    Layout {
        nodes,
        lanes,
        content,
    }
}

fn clamp_axis(value: f32, content: f32, viewport: f32) -> f32 {
    if content <= viewport {
        (viewport - content) * 0.5
    } else {
        let min = viewport - content - 28.0;
        let max = 28.0;
        value.clamp(min, max)
    }
}

fn node_state(tech: &crate::sim::tech::TechState, ctx: &TechContext, id: TechId) -> NodeState {
    if tech.is_complete(id) {
        NodeState::Complete
    } else if tech.research_target() == Some(id) {
        NodeState::Target
    } else if !tech.can_target(id, ctx) {
        NodeState::Locked
    } else if tech.missing(id, ctx).is_empty() {
        NodeState::Ready
    } else {
        NodeState::Waiting
    }
}

pub fn show(ui: &mut Ui, state: &mut TechTreeState, view: TechTreeView<'_>) -> TechTreeAction {
    let mut action = TechTreeAction::default();
    toolbar(ui, state, &view, &mut action);
    ui.add_space(4.0);

    egui::Frame::NONE
        .fill(theme::BG_INSET)
        .stroke(Stroke::new(1.0, theme::STROKE_DIM))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::same(2))
        .show(ui, |ui| {
            ui.horizontal_top(|ui| {
                let details_w = if ui.available_width() > 940.0 { 300.0 } else { 0.0 };
                let canvas_w =
                    (ui.available_width() - details_w - if details_w > 0.0 { 10.0 } else { 0.0 })
                        .max(320.0);
                let canvas_size = Vec2::new(canvas_w, ui.available_height().max(240.0));
                let (canvas_rect, response) =
                    ui.allocate_exact_size(canvas_size, Sense::click_and_drag());

                let layout = layout();
                let hover_pos = ui.ctx().pointer_hover_pos();
                let over_canvas = hover_pos.is_some_and(|p| canvas_rect.contains(p));

                // --- Camera input ------------------------------------------
                if over_canvas {
                    let scroll = ui.input(|i| i.smooth_scroll_delta);
                    let ctrl = ui.input(|i| i.modifiers.ctrl);
                    if ctrl && scroll.y.abs() > 0.01 {
                        let old = state.zoom;
                        let new =
                            (old * (1.0 + scroll.y * 0.0018)).clamp(MIN_ZOOM, MAX_ZOOM);
                        if let Some(ptr) = hover_pos {
                            let local = ptr - canvas_rect.min;
                            state.pan = local - (local - state.pan) * (new / old);
                        }
                        state.zoom = new;
                    } else if scroll != Vec2::ZERO {
                        state.pan += scroll;
                    }
                }
                if response.dragged_by(egui::PointerButton::Primary)
                    || response.dragged_by(egui::PointerButton::Middle)
                {
                    state.pan += response.drag_delta();
                }
                let zoom = state.zoom;
                let content_px = layout.content * zoom;
                state.pan.x = clamp_axis(state.pan.x, content_px.x, canvas_rect.width());
                state.pan.y = clamp_axis(state.pan.y, content_px.y, canvas_rect.height());

                let origin = canvas_rect.min + state.pan;
                let to_screen = |p: Pos2| origin + p.to_vec2() * zoom;
                let screen_rect = |r: Rect| {
                    Rect::from_min_size(to_screen(r.min), r.size() * zoom)
                };

                let painter = ui.painter_at(canvas_rect);
                painter.rect_filled(canvas_rect, 0.0, theme::BG_VOID);
                paint_grid(&painter, canvas_rect, origin, zoom);

                // --- Era lanes ---------------------------------------------
                for (era, rect) in &layout.lanes {
                    let sr = screen_rect(*rect);
                    painter.rect_filled(sr, 4.0, theme::BG_PANEL_ALT);
                    painter.rect_stroke(
                        sr,
                        4.0,
                        Stroke::new(1.0, theme::STROKE_DIM),
                        egui::StrokeKind::Inside,
                    );
                    let accent = paint_era_accent(&painter, sr, *era);
                    painter.text(
                        sr.left_top() + Vec2::new(10.0, 7.0),
                        Align2::LEFT_TOP,
                        era.name().to_uppercase(),
                        FontId::new((8.5 * zoom).max(6.0), theme::pixel_soft_font(8.5).family),
                        accent,
                    );
                    let reached = view.tribe.era >= *era;
                    painter.text(
                        sr.right_top() + Vec2::new(-10.0, 7.0),
                        Align2::RIGHT_TOP,
                        if reached { "ERA REACHED" } else { "FUTURE" },
                        FontId::new((7.2 * zoom).max(5.5), theme::pixel_soft_font(7.2).family),
                        if reached { theme::GREEN } else { theme::TEXT_FAINT },
                    );
                }

                // --- Prerequisite edges ------------------------------------
                for (id, rect) in &layout.nodes {
                    for prereq in id.node().prerequisites {
                        if let Some((_, from)) = layout.nodes.iter().find(|(n, _)| n == prereq) {
                            let done = view.tribe.tech.is_complete(*prereq);
                            let color = if done {
                                theme::GREEN.gamma_multiply(0.55)
                            } else {
                                theme::STROKE.gamma_multiply(0.85)
                            };
                            paint_edge(
                                &painter,
                                screen_rect(*from),
                                screen_rect(*rect),
                                color,
                                zoom,
                            );
                        }
                    }
                }

                // --- Nodes --------------------------------------------------
                let mut hovered = None;
                for (id, rect) in &layout.nodes {
                    let sr = screen_rect(*rect);
                    let node = id.node();
                    let state_kind = node_state(&view.tribe.tech, view.ctx, *id);
                    let missing = view.tribe.tech.missing(*id, view.ctx);
                    paint_node(
                        &painter,
                        sr,
                        zoom,
                        *id,
                        node,
                        state_kind,
                        view.tribe.tech.progress_fraction(*id),
                        missing.first(),
                    );

                    let resp = ui
                        .interact(
                            sr.intersect(canvas_rect),
                            ui.id().with(("tech_node", id.index())),
                            Sense::click(),
                        )
                        .on_hover_cursor(CursorIcon::PointingHand);
                    if resp.hovered() {
                        hovered = Some(*id);
                        painter.rect_stroke(
                            sr.expand(1.0),
                            5.0,
                            Stroke::new(1.4, state_kind.color()),
                            egui::StrokeKind::Outside,
                        );
                    }
                    if resp.clicked() {
                        action.set_target = Some(*id);
                    }
                    resp.on_hover_ui(|ui| draw_tooltip(ui, &view, *id));
                }

                // --- Detail rail -------------------------------------------
                if details_w > 0.0 {
                    ui.add_space(8.0);
                    let focus = hovered
                        .or_else(|| view.tribe.tech.research_target())
                        .or_else(|| view.tribe.tech.active_research(view.ctx));
                    ui.allocate_ui(Vec2::new(details_w, ui.available_height()), |ui| {
                        egui::Frame::NONE
                            .fill(theme::BG_PANEL)
                            .stroke(Stroke::new(1.0, theme::STROKE_DIM))
                            .corner_radius(egui::CornerRadius::same(4))
                            .inner_margin(egui::Margin::symmetric(10, 8))
                            .show(ui, |ui| {
                                ui.set_min_width(details_w - 22.0);
                                detail_panel(ui, &view, focus, &mut action);
                            });
                    });
                }
            });
        });

    action
}

fn toolbar(
    ui: &mut Ui,
    state: &mut TechTreeState,
    view: &TechTreeView<'_>,
    action: &mut TechTreeAction,
) {
    let completed = view.tribe.tech.completed_count();
    let target = view.tribe.tech.research_target();
    ui.horizontal_wrapped(|ui| {
        theme::content_heading_accent(ui, "TECHNOLOGY DAG", theme::CYAN);
        theme::badge(ui, &format!("{} / {}", completed, TechId::COUNT), theme::GREEN);
        theme::badge(ui, view.tribe.era.name(), theme::VIOLET);
        ui.label(
            RichText::new(format!("{} · {}", view.tribe.name, view.tribe.culture.name()))
                .size(11.4)
                .color(theme::TEXT_DIM),
        );
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            if theme::action_button(ui, "Reset View", theme::BLUE).clicked() {
                state.reset();
            }
            if ui
                .add(egui::Button::new("+").min_size(Vec2::new(24.0, 22.0)))
                .clicked()
            {
                state.zoom = (state.zoom * 1.15).clamp(MIN_ZOOM, MAX_ZOOM);
            }
            if ui
                .add(egui::Button::new("−").min_size(Vec2::new(24.0, 22.0)))
                .clicked()
            {
                state.zoom = (state.zoom / 1.15).clamp(MIN_ZOOM, MAX_ZOOM);
            }
            if target.is_some() && theme::action_button(ui, "Auto Research", theme::AMBER).clicked()
            {
                action.clear_target = true;
            }
        });
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(if let Some(id) = target {
                format!(
                    "Player target: {} · {:.0}% · click another available node to redirect",
                    id.name(),
                    view.tribe.tech.progress_fraction(id) * 100.0
                )
            } else {
                "Automatic research: the village picks the next available programme".to_string()
            })
            .size(10.6)
            .color(if target.is_some() { theme::GOLD } else { theme::TEXT_FAINT }),
        );
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new("Drag pan · Ctrl+wheel zoom · Click node to target")
                    .size(10.0)
                    .color(theme::TEXT_FAINT),
            );
        });
    });
    if let Some(notice) = view.notice {
        ui.label(
            RichText::new(notice)
                .size(10.8)
                .color(if view.notice_error {
                    theme::RED
                } else {
                    theme::GREEN
                }),
        );
    }
}

fn paint_grid(painter: &egui::Painter, rect: Rect, origin: Pos2, zoom: f32) {
    let step = (46.0 * zoom).clamp(24.0, 80.0);
    let ox = origin.x.rem_euclid(step);
    let oy = origin.y.rem_euclid(step);
    let grid = Color32::from_rgba_unmultiplied(38, 56, 82, 60);
    let mut x = rect.left() + ox;
    while x < rect.right() {
        painter.line_segment(
            [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
            Stroke::new(1.0, grid),
        );
        x += step;
    }
    let mut y = rect.top() + oy;
    while y < rect.bottom() {
        painter.line_segment(
            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
            Stroke::new(1.0, grid),
        );
        y += step;
    }
}

fn paint_era_accent(painter: &egui::Painter, lane: Rect, era: TechEra) -> Color32 {
    let color = match era {
        TechEra::StoneAndFire => theme::AMBER,
        TechEra::Agriculture => theme::GREEN,
        TechEra::Medicine => theme::TEAL,
        TechEra::Metallurgy => Color32::from_rgb(224, 154, 104),
        TechEra::WritingAndSchools => theme::CYAN,
        TechEra::Engineering => theme::BLUE,
        TechEra::Computing => theme::VIOLET,
        TechEra::Aerospace => theme::GOLD,
    };
    painter.rect_filled(
        Rect::from_min_size(lane.left_top(), Vec2::new(4.0, lane.height())),
        0.0,
        color.gamma_multiply(0.8),
    );
    color
}

fn paint_edge(painter: &egui::Painter, from: Rect, to: Rect, color: Color32, zoom: f32) {
    let (start, end) = if (from.center().y - to.center().y).abs() < 4.0 {
        (from.right_center(), to.left_center())
    } else {
        (from.center_bottom(), to.center_top())
    };
    let dir = if start.x < end.x - 8.0 { 1.0 } else { -1.0 };
    let dy = (end.y - start.y).abs().max(20.0);
    let c1 = Pos2::new(start.x + dir * dy * 0.35, start.y + dy * 0.45);
    let c2 = Pos2::new(end.x - dir * dy * 0.35, end.y - dy * 0.45);
    let segments = 18;
    let mut prev = start;
    for i in 1..=segments {
        let t = i as f32 / segments as f32;
        let p = cubic(start, c1, c2, end, t);
        painter.line_segment([prev, p], Stroke::new((1.1 * zoom).max(0.7), color));
        prev = p;
    }
    painter.circle_filled(end, (2.0 * zoom).max(1.2), color);
}

fn cubic(a: Pos2, b: Pos2, c: Pos2, d: Pos2, t: f32) -> Pos2 {
    let u = 1.0 - t;
    let x = u * u * u * a.x + 3.0 * u * u * t * b.x + 3.0 * u * t * t * c.x + t * t * t * d.x;
    let y = u * u * u * a.y + 3.0 * u * u * t * b.y + 3.0 * u * t * t * c.y + t * t * t * d.y;
    Pos2::new(x, y)
}

fn paint_node(
    painter: &egui::Painter,
    rect: Rect,
    zoom: f32,
    id: TechId,
    node: &crate::sim::tech::TechNode,
    state: NodeState,
    progress: f32,
    first_missing: Option<&TechRequirement>,
) {
    let accent = state.color();
    let fill = match state {
        NodeState::Complete => Color32::from_rgb(13, 40, 30),
        NodeState::Target => Color32::from_rgb(44, 36, 16),
        NodeState::Ready => theme::BG_CARD_HI,
        NodeState::Waiting => theme::BG_CARD,
        NodeState::Locked => Color32::from_rgb(10, 15, 24),
    };
    painter.rect_filled(rect, 4.0, fill);
    painter.rect_stroke(
        rect,
        4.0,
        Stroke::new(
            if state == NodeState::Target { 1.8 } else { 1.0 },
            if state == NodeState::Locked {
                theme::STROKE_DIM
            } else {
                accent.gamma_multiply(0.8)
            },
        ),
        egui::StrokeKind::Inside,
    );
    // Status notch.
    painter.rect_filled(
        Rect::from_min_size(rect.left_top(), Vec2::new(3.0, rect.height())),
        0.0,
        accent.gamma_multiply(if state == NodeState::Locked { 0.35 } else { 0.95 }),
    );

    let pad = 9.0 * zoom;
    let text_color = if state == NodeState::Locked {
        theme::TEXT_DIM
    } else {
        theme::TEXT
    };
    painter.text(
        rect.left_top() + Vec2::new(pad, 7.0 * zoom),
        Align2::LEFT_TOP,
        id.name(),
        FontId::new((10.0 * zoom).max(6.5), theme::pixel_font(10.0).family),
        text_color,
    );
    let cost = format!(
        "RP {:.0}{}{}",
        node.cost,
        if node.materials > 0.0 {
            format!(" · MAT {:.0}", node.materials)
        } else {
            String::new()
        },
        if node.literacy > 0.0 {
            format!(" · LIT {:.0}%", node.literacy * 100.0)
        } else {
            String::new()
        }
    );
    painter.text(
        rect.left_top() + Vec2::new(pad, 24.0 * zoom),
        Align2::LEFT_TOP,
        cost,
        FontId::new((8.1 * zoom).max(5.5), egui::FontFamily::Monospace),
        theme::TEXT_FAINT,
    );

    // Status line, or the first concrete lock reason.
    let status = match (state, first_missing) {
        (NodeState::Locked | NodeState::Waiting, Some(missing)) => {
            format!("{} · {}", state.label(), missing.describe())
        }
        _ => state.label().to_string(),
    };
    painter.text(
        rect.left_top() + Vec2::new(pad, 40.0 * zoom),
        Align2::LEFT_TOP,
        theme::truncate_middle(&status, 30),
        FontId::new((7.9 * zoom).max(5.2), theme::pixel_soft_font(7.9).family),
        accent,
    );

    if state != NodeState::Complete {
        let bar = Rect::from_min_max(
            rect.left_bottom() + Vec2::new(pad, -11.0 * zoom),
            rect.right_bottom() + Vec2::new(-pad, -6.0 * zoom),
        );
        painter.rect_filled(bar, 1.0, theme::BG_VOID);
        if progress > 0.001 {
            let mut filled = bar;
            filled.set_width(bar.width() * progress.clamp(0.0, 1.0));
            painter.rect_filled(filled, 1.0, accent.gamma_multiply(0.85));
        }
        painter.rect_stroke(
            bar,
            1.0,
            Stroke::new(0.8, theme::STROKE_DIM),
            egui::StrokeKind::Inside,
        );
        if state == NodeState::Target {
            painter.text(
                rect.right_top() + Vec2::new(-pad, 7.0 * zoom),
                Align2::RIGHT_TOP,
                "◆",
                FontId::new((9.0 * zoom).max(6.0), theme::pixel_font(9.0).family),
                theme::GOLD,
            );
        }
    }
}

fn draw_tooltip(ui: &mut Ui, view: &TechTreeView<'_>, id: TechId) {
    ui.set_max_width(380.0);
    let node = id.node();
    let missing = view.tribe.tech.missing(id, view.ctx);
    let state = node_state(&view.tribe.tech, view.ctx, id);
    ui.label(
        RichText::new(id.name())
            .size(14.0)
            .strong()
            .color(state.color()),
    );
    ui.label(RichText::new(node.description).size(11.0).color(theme::TEXT_DIM));
    ui.separator();
    ui.horizontal(|ui| {
        theme::badge(ui, state.label(), state.color());
        theme::badge(ui, node.era_gate.name(), theme::VIOLET);
        ui.label(
            RichText::new(format!(
                "progress {:.0}%",
                view.tribe.tech.progress_fraction(id) * 100.0
            ))
            .size(10.4)
            .color(theme::TEXT_FAINT),
        );
    });
    if !node.prerequisites.is_empty() {
        ui.add_space(3.0);
        ui.label(RichText::new("PREREQUISITES").font(theme::pixel_soft_font(8.0)).color(theme::TEXT_FAINT));
        for prereq in node.prerequisites {
            let met = view.tribe.tech.is_complete(*prereq);
            ui.colored_label(
                if met { theme::GREEN } else { theme::RED },
                format!("{} {}", if met { "✓" } else { "✗" }, prereq.name()),
            );
        }
    }
    ui.add_space(3.0);
    ui.label(RichText::new("COST & GATES").font(theme::pixel_soft_font(8.0)).color(theme::TEXT_FAINT));
    ui.label(
        RichText::new(format!(
            "{:.0} research · {:.0} materials · {:.0}% literacy",
            node.cost,
            node.materials,
            node.literacy * 100.0
        ))
        .size(10.6)
        .color(theme::TEXT_DIM),
    );
    let institutions = institutions_line(&node.institutions);
    if !institutions.is_empty() {
        ui.label(RichText::new(institutions).size(10.6).color(theme::TEXT_DIM));
    }
    let industry = industry_line(&node.industry);
    if !industry.is_empty() {
        ui.label(RichText::new(industry).size(10.6).color(theme::TEXT_DIM));
    }
    ui.add_space(3.0);
    if missing.is_empty() {
        ui.colored_label(theme::GREEN, "All requirements met — ready to research.");
    } else {
        ui.label(RichText::new("WHY IT IS LOCKED / WAITING").font(theme::pixel_soft_font(8.0)).color(theme::TEXT_FAINT));
        for req in missing.iter().take(6) {
            ui.colored_label(
                if matches!(
                    req,
                    TechRequirement::Prerequisite(_) | TechRequirement::EraGate(_)
                ) {
                    theme::RED
                } else {
                    theme::AMBER
                },
                format!("• {}", req.describe()),
            );
        }
        if missing.len() > 6 {
            ui.small(format!("…and {} more", missing.len() - 6));
        }
    }
    if !node.unlocks.is_empty() {
        ui.add_space(3.0);
        ui.label(RichText::new("UNLOCKS").font(theme::pixel_soft_font(8.0)).color(theme::TEXT_FAINT));
        ui.label(RichText::new(node.unlocks.join(", ")).size(10.6).color(theme::TEXT_DIM));
    }
    ui.separator();
    if view.tribe.tech.research_target() == Some(id) {
        ui.colored_label(theme::GOLD, "Current research target.");
    } else if view.tribe.tech.can_target(id, view.ctx) {
        ui.colored_label(theme::CYAN, "Click to set this as the research target.");
    } else {
        ui.colored_label(
            theme::RED,
            "Cannot target yet: DAG prerequisites or the era gate are unmet.",
        );
    }
}

fn institutions_line(inst: &InstitutionRequirement) -> String {
    let mut parts = Vec::new();
    if inst.schools > 0 {
        parts.push(format!("{} school(s)", inst.schools));
    }
    if inst.universities > 0 {
        parts.push(format!("{} lab(s)", inst.universities));
    }
    if inst.workshops > 0 {
        parts.push(format!("{} workshop(s)", inst.workshops));
    }
    if inst.clinics > 0 {
        parts.push(format!("{} clinic(s)", inst.clinics));
    }
    if inst.launchpads > 0 {
        parts.push(format!("{} launchpad(s)", inst.launchpads));
    }
    if inst.population > 0 {
        parts.push(format!("pop {}", inst.population));
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("Institutions: {}", parts.join(", "))
    }
}

fn industry_line(industry: &IndustryRequirement) -> String {
    let mut parts = Vec::new();
    if industry.min_score > 0.0 {
        parts.push(format!("industrial base {:.0}", industry.min_score));
    }
    if industry.fuel {
        parts.push("fuel industry".to_string());
    }
    if industry.engine {
        parts.push("engine industry".to_string());
    }
    if industry.airframe {
        parts.push("airframe industry".to_string());
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("Industry: {}", parts.join(", "))
    }
}

fn detail_panel(
    ui: &mut Ui,
    view: &TechTreeView<'_>,
    focus: Option<TechId>,
    action: &mut TechTreeAction,
) {
    let Some(id) = focus else {
        theme::empty_state(
            ui,
            "◈",
            "NO PROGRAMME",
            "Hover a technology to inspect it, or click an available node to give the village a research order.",
        );
        return;
    };
    let node = id.node();
    let state = node_state(&view.tribe.tech, view.ctx, id);
    let missing = view.tribe.tech.missing(id, view.ctx);
    ui.horizontal(|ui| {
        ui.label(RichText::new(id.name()).size(15.0).strong().color(state.color()));
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            theme::badge(ui, state.label(), state.color());
        });
    });
    ui.label(RichText::new(node.description).size(11.0).color(theme::TEXT_DIM));
    ui.add_space(4.0);
    theme::stat_row(ui, "Historical band", display_era(id).name(), theme::TEXT);
    theme::stat_row(ui, "Era gate", node.era_gate.name(), theme::VIOLET);
    theme::stat_row(ui, "Research cost", &format!("{:.0} RP", node.cost), theme::CYAN);
    theme::stat_row(
        ui,
        "Materials on completion",
        &format!("{:.0}", node.materials),
        theme::AMBER,
    );
    if node.literacy > 0.0 {
        theme::stat_row(
            ui,
            "Literacy",
            &format!("{:.0}% (have {:.0}%)", node.literacy * 100.0, view.ctx.literacy * 100.0),
            if view.ctx.literacy + 1e-4 >= node.literacy {
                theme::GREEN
            } else {
                theme::RED
            },
        );
    }
    ui.add_space(3.0);
    ui.add(
        egui::ProgressBar::new(view.tribe.tech.progress_fraction(id))
            .text(format!(
                "{:.0}% · {:.0}/{:.0} RP",
                view.tribe.tech.progress_fraction(id) * 100.0,
                view.tribe.tech.progress(id),
                node.cost
            )),
    );

    theme::subheading(ui, "Prerequisites", theme::TEXT_FAINT);
    if node.prerequisites.is_empty() {
        ui.small("None — root technology.");
    }
    for prereq in node.prerequisites {
        let met = view.tribe.tech.is_complete(*prereq);
        ui.colored_label(
            if met { theme::GREEN } else { theme::RED },
            format!("{} {}", if met { "✓" } else { "✗" }, prereq.name()),
        );
    }

    theme::subheading(ui, "Unlocks", theme::TEXT_FAINT);
    if node.unlocks.is_empty() {
        ui.small("No direct unlocks.");
    } else {
        ui.small(node.unlocks.join(", "));
    }

    theme::subheading(ui, "Remaining requirements", theme::TEXT_FAINT);
    if missing.is_empty() {
        ui.colored_label(theme::GREEN, "Everything is in place.");
    } else {
        for req in missing.iter().take(8) {
            let hard = matches!(
                req,
                TechRequirement::Prerequisite(_) | TechRequirement::EraGate(_)
            );
            ui.colored_label(
                if hard { theme::RED } else { theme::AMBER },
                format!("• {}", req.describe()),
            );
        }
    }

    ui.add_space(8.0);
    let target = view.tribe.tech.research_target();
    if target == Some(id) {
        if theme::action_button(ui, "Clear Research Target", theme::AMBER).clicked() {
            action.clear_target = true;
        }
    } else if state == NodeState::Complete {
        theme::caption(ui, "This technology is already complete.");
    } else if view.tribe.tech.can_target(id, view.ctx) {
        if theme::action_button(ui, "Set as Research Target", theme::GOLD).clicked() {
            action.set_target = Some(id);
        }
    } else {
        theme::caption(
            ui,
            "Locked by the DAG — complete the prerequisites and reach the era gate first.",
        );
    }
}
