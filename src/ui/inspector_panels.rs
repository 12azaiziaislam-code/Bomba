//! Rich dossier panels for the Entity inspector tab.
//!
//! Everything here is presentation only: values are read from the real
//! simulation snapshots and the per-being autonomy mind. Nothing is invented;
//! sections whose backing data is unavailable are omitted by the caller.
//!
//! The visual language reuses [`theme`]: section cards with accent notches,
//! compact label/value rows, coloured need meters and pixel-font chips, so the
//! dossier sits naturally beside the Lexicon, Society, Space and Events tabs.

use super::actor_anim::PoseView;
use super::pixel_sprites::{ReactionEmote, SpriteAtlas};
use super::render_world::{humanoid_layers, HumanoidLayer};
use super::theme;
use crate::sim::autonomy::{Goal, NeedState, Outcome};
use crate::sim::beings::BeingSnapshot;
use crate::ui::outfit_variants::OutfitEnvironment;
use crate::sim::brain::Discovery;
use crate::sim::dossier::{BeingDossier, FaunaDossier, GOAL_WEIGHT_MAX};
use crate::sim::fauna::{FaunaSnapshot, FaunaState, FaunaWorld, SpatialGrid};
use crate::sim::live_signal::{LiveSignalCode, LiveSignalMeaning};
use crate::sim::trace::{self, BeingTrace, RECENT_TRACE_ENTRIES};
use crate::sim::Simulation;
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, RichText, Sense, Stroke,
    TextureHandle, Ui, Vec2,
};

// ---------------------------------------------------------------------------
// Need model + derivation (pure)
// ---------------------------------------------------------------------------

/// The wellbeing meters shown in the dossier. Values are always normalised so
/// `1.0` means "fully satisfied".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeedKind {
    Energy,
    Hunger,
    Social,
    Health,
    Safety,
    Morale,
}

impl NeedKind {
    /// Human-readable label shown next to the meter.
    pub fn label(self) -> &'static str {
        match self {
            NeedKind::Energy => "Energy",
            NeedKind::Hunger => "Food",
            NeedKind::Social => "Social",
            NeedKind::Health => "Health",
            NeedKind::Safety => "Safety",
            NeedKind::Morale => "Morale",
        }
    }

    /// Accent colour used when the need is healthy.
    pub fn color(self) -> Color32 {
        match self {
            NeedKind::Energy => theme::GOLD,
            NeedKind::Hunger => theme::AMBER,
            NeedKind::Social => theme::VIOLET,
            NeedKind::Health => theme::GREEN,
            NeedKind::Safety => theme::BLUE,
            NeedKind::Morale => theme::TEAL,
        }
    }
}

/// One snapshot of the real need values. `hunger`/`safety` come from the
/// autonomy mind and are `None` when a mind has not been synced yet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeedLevels {
    pub energy: f32,
    pub hunger: Option<f32>,
    pub social: f32,
    pub health: f32,
    pub safety: Option<f32>,
    pub morale: f32,
}

impl NeedLevels {
    pub fn from_being(snap: &BeingSnapshot, needs: Option<&NeedState>) -> Self {
        Self {
            energy: fraction(snap.energy, snap.max_energy),
            hunger: needs.map(|n| n.hunger.clamp(0.0, 1.0)),
            social: snap.social_need.clamp(0.0, 1.0),
            health: snap.health.clamp(0.0, 1.0),
            safety: needs.map(|n| n.safety.clamp(0.0, 1.0)),
            morale: snap.morale.clamp(0.0, 1.0),
        }
    }
}

// Worries themselves come from `crate::sim::dossier`; the UI only maps the
// dossier's severity onto colours.

// ---------------------------------------------------------------------------
// Formatting helpers (pure)
// ---------------------------------------------------------------------------

pub fn fraction(value: f32, max: f32) -> f32 {
    if max <= 0.0 {
        0.0
    } else {
        (value / max).clamp(0.0, 1.0)
    }
}

/// Compact age text. Long-lived creatures read in years, everyone else in days.
pub fn format_age(days: f32) -> String {
    let days = days.max(0.0);
    if days >= 365.0 {
        format!("{:.1} yrs", days / 365.0)
    } else if days >= 100.0 {
        format!("{:.0} days", days)
    } else {
        format!("{:.1} days", days)
    }
}

/// 0.634 -> "63%".
pub fn format_percent(frac: f32) -> String {
    format!("{:.0}%", frac.clamp(0.0, 1.0) * 100.0)
}

/// Wealth in grams with a compact thousands suffix.
pub fn format_wealth(grams: f32) -> String {
    let g = grams.max(0.0);
    if g >= 1000.0 {
        format!("{:.1}k g", g / 1000.0)
    } else {
        format!("{:.1} g", g)
    }
}

/// Goal weight as a readable multiplier.
pub fn format_weight(weight: f32) -> String {
    format!("{:.2}x", weight.max(0.0))
}

/// A one-line description of what a fauna state means.
pub fn fauna_state_summary(state: FaunaState) -> &'static str {
    match state {
        FaunaState::Wandering => "Roaming the biome in search of opportunity.",
        FaunaState::Foraging => "Grazing on local plant biomass.",
        FaunaState::Hunting => "Prowling for prey.",
        FaunaState::Fleeing => "Fleeing from a nearby threat.",
        FaunaState::Soaring => "Circling on the warm air.",
        FaunaState::Swimming => "Cruising the open water.",
        FaunaState::Herding => "Following the herd leader.",
    }
}

/// Habitat words derived from the real species flags. Diet itself comes from
/// the shared dossier so the inspector cannot drift from the simulation.
pub fn species_habitat(species: crate::sim::fauna::Species) -> &'static str {
    if species.is_aquatic() {
        "Aquatic"
    } else if species.is_aerial() {
        "Aerial"
    } else {
        "Terrestrial"
    }
}

// ---------------------------------------------------------------------------
// Extra data pulled from the live simulation
// ---------------------------------------------------------------------------

/// Real values the snapshot does not carry: the long-horizon mind, tribe
/// identity, social memory and nearby predators.
pub struct BeingExtras {
    pub needs: Option<NeedState>,
    pub focus_goal: Option<Goal>,
    pub focus_action: Option<&'static str>,
    pub last_outcome: Option<&'static str>,
    pub ambition: f32,
    pub openness: f32,
    pub conviction: f32,
    pub grievance: f32,
    pub tribe_name: Option<String>,
    pub tribe_members: usize,
    pub nearby_predators: usize,
    pub events: Vec<(f64, &'static str)>,
    /// Real curiosity signals from this being's neural brain.
    pub curiosity: f32,
    pub competence: f32,
    pub learning_progress: f32,
    pub goal_switches: u32,
}

impl BeingExtras {
    pub fn collect(sim: &Simulation, snap: &BeingSnapshot) -> Self {
        let autonomy = &sim.beings.autonomy;
        let mind = autonomy
            .ids()
            .iter()
            .position(|&id| id == snap.id)
            .and_then(|idx| autonomy.mind(idx));

        let mut events = Vec::new();
        if let Some(mind) = mind {
            let mut memories: Vec<_> = mind.memory.events.iter().collect();
            memories.sort_by(|a, b| b.day.total_cmp(&a.day));
            for event in memories.into_iter().take(4) {
                events.push((event.day, outcome_label(event.outcome)));
            }
        }

        let tribe = snap
            .tribe_id
            .and_then(|tid| sim.civ.tribes.iter().find(|t| t.id == tid));
        let brain = sim
            .beings
            .index_of_id(snap.id)
            .and_then(|idx| sim.beings.brains.get(idx));

        Self {
            needs: mind.map(|m| m.needs),
            focus_goal: mind.map(|m| m.current_goal),
            focus_action: mind
                .and_then(|m| m.plan.get(m.plan_step))
                .map(|step| step.action.name()),
            last_outcome: mind.and_then(|m| m.last_outcome).map(outcome_label),
            ambition: mind.map(|m| m.ambition).unwrap_or(0.0),
            openness: mind.map(|m| m.culture_openness).unwrap_or(0.0),
            conviction: mind.map(|m| m.conviction).unwrap_or(0.0),
            grievance: mind.map(|m| m.needs.grievance).unwrap_or(0.0),
            tribe_name: tribe.map(|t| t.name.clone()),
            tribe_members: tribe.map(|t| t.member_count).unwrap_or(0),
            nearby_predators: count_predators_near(&sim.fauna, snap.x, snap.y, 26.0),
            events,
            curiosity: brain.map(|b| b.curiosity()).unwrap_or(0.0),
            competence: brain
                .map(|b| b.competence.clamp(0.0, 1.0))
                .unwrap_or(0.0),
            learning_progress: brain.map(|b| b.learning_progress()).unwrap_or(0.0),
            goal_switches: mind.map(|m| m.goal_switches).unwrap_or(0),
        }
    }
}

pub fn outcome_label(outcome: Outcome) -> &'static str {
    match outcome {
        Outcome::Ate => "Ate a meal",
        Outcome::Rested => "Rested",
        Outcome::Worked => "Worked",
        Outcome::Studied => "Studied",
        Outcome::Taught => "Taught someone",
        Outcome::Traded => "Traded goods",
        Outcome::Built => "Built something",
        Outcome::Explored => "Explored",
        Outcome::Socialized => "Socialised",
        Outcome::Discovery => "Made a discovery",
        Outcome::ChildBorn => "A child was born",
        Outcome::Promoted => "Was promoted",
        Outcome::Injured => "Was injured",
        Outcome::Starved => "Went hungry",
        Outcome::Failed => "A plan failed",
        Outcome::Revolution => "Joined an uprising",
    }
}

pub fn count_predators_near(fauna: &FaunaWorld, x: f32, y: f32, radius: f32) -> usize {
    let r2 = radius * radius;
    let mut count = 0;
    for i in 0..fauna.ids.len() {
        if !fauna.species[i].is_predator() {
            continue;
        }
        let dx = SpatialGrid::wrapped_dx(x, fauna.x[i]);
        let dy = fauna.y[i] - y;
        if dx * dx + dy * dy <= r2 {
            count += 1;
        }
    }
    count
}

/// Nearby company for a selected animal, counted from the live fauna rows.
pub struct FaunaExtras {
    pub same_species: usize,
    pub predators: usize,
    pub prey: usize,
    pub radius: f32,
}

impl FaunaExtras {
    pub fn collect(fauna: &FaunaWorld, snap: &FaunaSnapshot, radius: f32) -> Self {
        let r2 = radius * radius;
        let mut extras = Self {
            same_species: 0,
            predators: 0,
            prey: 0,
            radius,
        };
        for i in 0..fauna.ids.len() {
            if fauna.ids[i] == snap.id {
                continue;
            }
            let dx = SpatialGrid::wrapped_dx(snap.x, fauna.x[i]);
            let dy = fauna.y[i] - snap.y;
            if dx * dx + dy * dy > r2 {
                continue;
            }
            let species = fauna.species[i];
            if species == snap.species {
                extras.same_species += 1;
            } else if species.is_predator() {
                extras.predators += 1;
            } else if species.is_herbivore_prey() {
                extras.prey += 1;
            }
        }
        extras
    }
}

// ---------------------------------------------------------------------------
// Painting primitives
// ---------------------------------------------------------------------------

fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let lerp = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgba_unmultiplied(
        lerp(a.r(), b.r()),
        lerp(a.g(), b.g()),
        lerp(a.b(), b.b()),
        lerp(a.a(), b.a()),
    )
}

fn bar_color(base: Color32, value: f32) -> Color32 {
    if value < 0.30 {
        mix(theme::RED, base, 0.15)
    } else if value < 0.55 {
        mix(theme::AMBER, base, 0.55)
    } else {
        base
    }
}

fn worry_color(severity: f32) -> Color32 {
    if severity >= 0.70 {
        theme::RED
    } else if severity >= 0.40 {
        theme::AMBER
    } else {
        theme::GOLD
    }
}

// ---------------------------------------------------------------------------
// Dossier -> view rows (pure)
// ---------------------------------------------------------------------------
//
// The inspector never re-derives these values: every helper below is a direct
// projection of the shared dossier, so the UI and the simulation agree.

/// Worry badges, most urgent first, from the dossier.
pub fn worry_badges(dossier: &BeingDossier) -> Vec<(String, Color32)> {
    dossier
        .worries
        .iter()
        .take(6)
        .map(|w| (w.label.clone(), worry_color(w.severity)))
        .collect()
}

/// Trait badges from the dossier. The dossier already includes personality.
pub fn trait_badges(dossier: &BeingDossier) -> Vec<(String, Color32)> {
    dossier
        .traits
        .iter()
        .map(|t| (t.clone(), theme::VIOLET))
        .collect()
}

/// Skill rows `(name, 0..1 level)` from the dossier.
pub fn skill_rows(dossier: &BeingDossier) -> Vec<(String, f32)> {
    dossier
        .skills
        .iter()
        .map(|s| (s.name.clone(), s.level))
        .collect()
}

/// Goal rows `(name, 0..1 normalized weight)` from the dossier.
pub fn goal_rows(dossier: &BeingDossier) -> Vec<(String, f32)> {
    dossier.goals.clone()
}

/// Relationship rows `(kind, name, 0..1 bond)` from the dossier.
pub fn relationship_rows(dossier: &BeingDossier) -> Vec<(String, String, f32)> {
    dossier
        .relationships
        .iter()
        .map(|r| (r.kind.clone(), r.name.clone(), r.bond))
        .collect()
}

/// Threat badges for an animal, from the dossier.
pub fn fauna_threat_badges(dossier: &FaunaDossier) -> Vec<(String, Color32)> {
    dossier
        .threats
        .iter()
        .take(5)
        .map(|t| (t.clone(), fauna_threat_color(t)))
        .collect()
}

fn fauna_threat_color(label: &str) -> Color32 {
    match label {
        "Collapsing" | "Hunted" | "Starving" => theme::RED,
        "Predators nearby" | "Old age" => theme::AMBER,
        _ => theme::GOLD,
    }
}

/// Raw goal weight behind a dossier-normalized value.
pub fn raw_goal_weight(normalized: f32) -> f32 {
    normalized.clamp(0.0, 1.0) * GOAL_WEIGHT_MAX
}

/// Soft vertical gradient clipped to a rounded rectangle by insetting each
/// strip near the corners. Cheap enough for one card per frame.
fn rounded_gradient(painter: &egui::Painter, rect: Rect, radius: f32, top: Color32, bottom: Color32) {
    let r = radius.min(rect.height() * 0.5).max(0.0);
    let steps = 28;
    for i in 0..steps {
        let t0 = i as f32 / steps as f32;
        let t1 = (i + 1) as f32 / steps as f32;
        let y0 = rect.top() + t0 * rect.height();
        let y1 = rect.top() + t1 * rect.height();
        let dy = if y0 < rect.top() + r {
            rect.top() + r - y0
        } else if y1 > rect.bottom() - r {
            y1 - (rect.bottom() - r)
        } else {
            0.0
        };
        let inset = if dy > 0.0 && r > 0.0 {
            r - (r * r - dy * dy).max(0.0).sqrt()
        } else {
            0.0
        };
        let strip = Rect::from_min_max(
            Pos2::new(rect.left() + inset, y0),
            Pos2::new(rect.right() - inset, (y1 + 0.6).min(rect.bottom())),
        );
        if strip.width() > 0.0 {
            painter.rect_filled(strip, 0.0, mix(top, bottom, (t0 + t1) * 0.5));
        }
    }
}

fn draw_chip_row(
    painter: &egui::Painter,
    center_x: f32,
    y: f32,
    height: f32,
    chips: &[(String, Color32)],
    max_width: f32,
) {
    let gap = 5.0;
    let chip_width = |text: &str| (text.chars().count() as f32 * 4.7 + 13.0).min(max_width);
    let mut selected: Vec<(&str, Color32, f32)> = Vec::new();
    let mut total = 0.0;
    for (text, color) in chips {
        let w = chip_width(text);
        if !selected.is_empty() && total + w + gap > max_width {
            break;
        }
        total += w + gap;
        selected.push((text.as_str(), *color, w));
    }
    if selected.is_empty() {
        return;
    }
    total -= gap;
    let mut x = center_x - total * 0.5;
    for (text, color, w) in selected {
        let rect = Rect::from_min_size(Pos2::new(x, y), Vec2::new(w, height));
        painter.rect_filled(
            rect,
            CornerRadius::same((height * 0.5) as u8),
            color.gamma_multiply(0.16),
        );
        painter.rect_stroke(
            rect,
            CornerRadius::same((height * 0.5) as u8),
            Stroke::new(1.0, color.gamma_multiply(0.55)),
            egui::StrokeKind::Inside,
        );
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            text,
            theme::pixel_soft_font(8.0),
            color,
        );
        x += w + gap;
    }
}

/// Large portrait card: soft gradient, accent ring, layered drop shadow,
/// nearest-neighbour sprite with a gentle idle bob and a row of chips.
pub struct Portrait<'a> {
    pub texture: Option<&'a TextureHandle>,
    /// When non-empty, these composited layers are drawn instead of `texture`,
    /// so a citizen portrait matches the same body/outfit/head/tool stack used
    /// on the map. Animals keep the single `texture` path.
    pub layers: Vec<HumanoidLayer>,
    pub name: String,
    pub subtitle: String,
    pub meta: String,
    pub chips: Vec<(String, Color32)>,
    pub accent: Color32,
    pub seed: u64,
}

pub fn portrait_header(ui: &mut Ui, portrait: &Portrait<'_>, anim_time: f32) {
    const CARD_H: f32 = 226.0;
    const SPRITE_BOX: f32 = 128.0;

    let width = ui.available_width();
    // Reserve room around the card so the soft shadow is not clipped.
    let (outer, _) = ui.allocate_exact_size(Vec2::new(width, CARD_H + 18.0), Sense::hover());
    let rect = Rect::from_min_max(
        Pos2::new(outer.left() + 2.0, outer.top() + 2.0),
        Pos2::new(outer.right() - 2.0, outer.bottom() - 16.0),
    );
    let painter = ui.painter();

    // Layered drop shadow (largest first so the stack reads soft).
    for i in (1..=6).rev() {
        let grow = i as f32 * 2.2;
        let alpha = (18.0 / i as f32) as u8;
        painter.rect_filled(
            rect.expand(grow).translate(Vec2::new(0.0, 3.0)),
            CornerRadius::same((8.0 + grow) as u8),
            Color32::from_rgba_premultiplied(0, 0, 0, alpha),
        );
    }

    // Gradient body and accent ring.
    let top = mix(theme::BG_CARD, portrait.accent, 0.12);
    let bottom = mix(theme::BG_INSET, portrait.accent, 0.04);
    rounded_gradient(&painter, rect, 9.0, top, bottom);
    painter.rect_stroke(
        rect,
        CornerRadius::same(9),
        Stroke::new(1.2, portrait.accent.gamma_multiply(0.55)),
        egui::StrokeKind::Inside,
    );
    // Highlight notch along the top edge.
    let notch = Rect::from_min_size(
        Pos2::new(rect.left() + 14.0, rect.top() + 1.5),
        Vec2::new((rect.width() * 0.35).min(96.0), 2.0),
    );
    painter.rect_filled(notch, CornerRadius::same(1), portrait.accent.gamma_multiply(0.85));

    // Sprite framing.
    let bob = (anim_time * 2.1 + portrait.seed as f32 * 0.013).sin() * 2.4;
    let breathe = 1.0 + 0.015 * (anim_time * 1.7 + portrait.seed as f32 * 0.021).sin();
    let sprite_area = Rect::from_center_size(
        Pos2::new(rect.center().x, rect.top() + 11.0 + SPRITE_BOX * 0.5),
        Vec2::splat(SPRITE_BOX),
    );

    // Faint accent glow behind the body.
    for i in (1..=4).rev() {
        painter.circle_filled(
            sprite_area.center() + Vec2::new(0.0, bob),
            SPRITE_BOX * 0.30 + i as f32 * 6.0,
            theme::accent_tint(portrait.accent, 4 + i as u8 * 2),
        );
    }

    let aspect = if !portrait.layers.is_empty() {
        // Packed sheets share one large atlas texture, so the texture's own
        // aspect says nothing about the sprite cell. Use the citizen cell
        // aspect (front view) instead.
        0.95 / 1.32
    } else {
        portrait
            .texture
            .map(|t| {
                let size = t.size_vec2();
                if size.y > 0.5 {
                    size.x / size.y
                } else {
                    1.0
                }
            })
            .unwrap_or(1.0)
            .clamp(0.45, 1.6)
    };
    let fit_h = (SPRITE_BOX - 8.0).max(24.0);
    let fit_w = (SPRITE_BOX - 8.0).max(24.0);
    let mut draw_w = fit_w;
    let mut draw_h = draw_w / aspect;
    if draw_h > fit_h {
        draw_h = fit_h;
        draw_w = draw_h * aspect;
    }
    draw_w *= breathe;
    draw_h *= breathe;
    let sprite_rect = Rect::from_center_size(
        sprite_area.center() + Vec2::new(0.0, bob),
        Vec2::new(draw_w, draw_h),
    );

    // Contact shadow under the feet.
    let foot = Rect::from_center_size(
        Pos2::new(
            sprite_area.center().x,
            sprite_rect.bottom() - 1.0 + bob.abs() * 0.4,
        ),
        Vec2::new(draw_w * 0.52, 6.0),
    );
    painter.rect_filled(
        foot,
        CornerRadius::same(3),
        Color32::from_rgba_premultiplied(0, 0, 0, 90),
    );

    if !portrait.layers.is_empty() {
        for layer in &portrait.layers {
            // Gesture offsets are author pixels inside a 20 x 24 cell, so they
            // scale with the portrait rect and keep the feet anchored.
            let layer_rect = if layer.offset == Vec2::ZERO {
                sprite_rect
            } else {
                sprite_rect.translate(Vec2::new(
                    layer.offset.x * sprite_rect.width() / 20.0,
                    layer.offset.y * sprite_rect.height() / 24.0,
                ))
            };
            painter.image(layer.texture.id(), layer_rect, layer.uv, layer.tint);
        }
    } else {
        match portrait.texture {
        Some(tex) => {
            painter.image(tex.id(), sprite_rect, super::UV_NORMAL, Color32::WHITE);
        }
        None => {
            painter.rect_filled(
                sprite_rect,
                CornerRadius::same(6),
                theme::BG_INSET,
            );
            painter.rect_stroke(
                sprite_rect,
                CornerRadius::same(6),
                Stroke::new(1.0, theme::STROKE_DIM),
                egui::StrokeKind::Inside,
            );
            painter.text(
                sprite_rect.center(),
                Align2::CENTER_CENTER,
                "NO SPRITE",
                theme::pixel_soft_font(9.0),
                theme::TEXT_FAINT,
            );
        }
        }
    }

    let name_y = rect.top() + 150.0;
    let name = theme::truncate_middle(&portrait.name, 30);
    painter.text(
        Pos2::new(rect.center().x, name_y),
        Align2::CENTER_TOP,
        name,
        FontId::proportional(15.5),
        theme::TEXT,
    );
    painter.text(
        Pos2::new(rect.center().x, name_y + 21.0),
        Align2::CENTER_TOP,
        theme::truncate_middle(&portrait.subtitle, 42),
        FontId::proportional(11.0),
        portrait.accent,
    );
    painter.text(
        Pos2::new(rect.center().x, name_y + 38.0),
        Align2::CENTER_TOP,
        theme::truncate_middle(&portrait.meta, 46),
        FontId::monospace(9.5),
        theme::TEXT_FAINT,
    );
    draw_chip_row(
        &painter,
        rect.center().x,
        name_y + 57.0,
        19.0,
        &portrait.chips,
        rect.width() - 18.0,
    );
}

/// A section card with an accent header and consistent inner spacing. Delegates
/// to the shared 9-slice panel frame so inspectors and dashboards cannot drift.
pub fn card<R>(ui: &mut Ui, accent: Color32, title: &str, add: impl FnOnce(&mut Ui) -> R) -> R {
    theme::card(ui, accent, title, add)
}

/// Compact decision-trace card for the selected citizen.
///
/// Shows the newest decisions first, each with tick, action label, applied
/// reward, decision-time energy and the three strongest outputs. The CSV export
/// is bounded by the ring capacity and writes to the OS temp directory.
pub fn draw_trace_card(
    ui: &mut Ui,
    trace: Option<&BeingTrace>,
    being_id: u64,
    export_note: &mut Option<String>,
) {
    card(ui, theme::CYAN, "TRACE", |ui| {
        let Some(trace) = trace else {
            ui.add(
                egui::Label::new(
                    RichText::new("No decision trace for this citizen yet.")
                        .size(10.5)
                        .color(theme::TEXT_DIM),
                )
                .wrap(),
            );
            return;
        };
        if trace.is_empty() {
            ui.add(
                egui::Label::new(
                    RichText::new("Waiting for the next full decision tick.")
                        .size(10.5)
                        .color(theme::TEXT_DIM),
                )
                .wrap(),
            );
            return;
        }

        let summary = trace.summary();
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.label(
                RichText::new(format!("{} kept", summary.entries))
                    .monospace()
                    .size(10.0)
                    .color(theme::TEXT_DIM),
            );
            if let (Some(action), Some(reward)) = (summary.last_action, summary.last_reward) {
                ui.label(
                    RichText::new(format!("last {} {reward:+.2}", trace::action_label(action)))
                        .monospace()
                        .size(10.0)
                        .color(if reward >= 0.0 {
                            theme::GREEN
                        } else {
                            theme::RED
                        }),
                );
            }
        });
        ui.label(
            RichText::new("tick · action · reward · energy")
                .size(9.4)
                .color(theme::TEXT_FAINT),
        );
        ui.add_space(2.0);

        for entry in trace
            .entries()
            .rev()
            .take(RECENT_TRACE_ENTRIES.min(trace.len()))
        {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(
                    RichText::new(format!("t{}", entry.tick))
                        .monospace()
                        .size(10.0)
                        .color(theme::TEXT_DIM),
                );
                ui.label(
                    RichText::new(trace::action_label(entry.action))
                        .size(10.2)
                        .color(theme::CYAN),
                );
                ui.label(
                    RichText::new(format!("{:+.2}", entry.reward))
                        .monospace()
                        .size(10.0)
                        .color(if entry.reward >= 0.0 {
                            theme::GREEN
                        } else {
                            theme::RED
                        }),
                );
                ui.label(
                    RichText::new(format!("E{:.0}", entry.energy))
                        .monospace()
                        .size(10.0)
                        .color(theme::TEXT_DIM),
                );
                if entry.recurrent {
                    ui.label(
                        RichText::new("RNN")
                            .monospace()
                            .size(9.0)
                            .color(theme::VIOLET),
                    );
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 7.0;
                for (action, value) in trace::top_outputs(&entry.outputs) {
                    ui.label(
                        RichText::new(format!("{} {value:+.2}", trace::action_label(action)))
                            .monospace()
                            .size(9.4)
                            .color(theme::TEXT_DIM),
                    );
                }
            });
            ui.add_space(2.0);
        }

        ui.add_space(2.0);
        if ui.button("Export CSV").clicked() {
            let path = std::env::temp_dir().join(format!("genesis_trace_{being_id}.csv"));
            match std::fs::write(&path, trace.to_csv()) {
                Ok(()) => {
                    *export_note = Some(format!("Saved: {}", path.display()));
                }
                Err(error) => {
                    *export_note = Some(format!("Export failed: {error}"));
                }
            }
        }
        if let Some(note) = export_note {
            ui.add(
                egui::Label::new(
                    RichText::new(note.as_str())
                        .monospace()
                        .size(9.4)
                        .color(theme::TEXT_DIM),
                )
                .wrap(),
            );
        }
    });
}

/// Compact need meter with its label, value and a saturated fill.
pub fn meter(ui: &mut Ui, label: &str, value: f32, color: Color32, value_text: &str) {
    let width = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 27.0), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.text(
        Pos2::new(rect.left(), rect.top() + 1.0),
        Align2::LEFT_TOP,
        label,
        FontId::proportional(11.2),
        theme::TEXT_DIM,
    );
    painter.text(
        Pos2::new(rect.right(), rect.top() + 1.5),
        Align2::RIGHT_TOP,
        value_text,
        FontId::monospace(10.4),
        bar_color(color, value),
    );
    let track = Rect::from_min_max(
        Pos2::new(rect.left(), rect.bottom() - 8.0),
        Pos2::new(rect.right(), rect.bottom() - 3.0),
    );
    painter.rect_filled(track, CornerRadius::same(2), theme::BG_INSET);
    let fill = track.width() * value.clamp(0.0, 1.0);
    if fill > 0.5 {
        painter.rect_filled(
            Rect::from_min_max(track.min, Pos2::new(track.left() + fill, track.bottom())),
            CornerRadius::same(2),
            bar_color(color, value),
        );
    }
    painter.rect_stroke(
        track,
        CornerRadius::same(2),
        Stroke::new(0.8, theme::STROKE_DIM),
        egui::StrokeKind::Inside,
    );
}

fn chip_line(ui: &mut Ui, chips: &[(&str, Color32)]) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        ui.spacing_mut().item_spacing.y = 4.0;
        for (text, color) in chips {
            let _ = theme::badge(ui, text, *color);
        }
    });
}

fn emote_label(emote: ReactionEmote) -> &'static str {
    match emote {
        ReactionEmote::None => "Calm",
        ReactionEmote::Alert => "Alert",
        ReactionEmote::Discovery => "Inspired",
        ReactionEmote::Love => "Affectionate",
        ReactionEmote::Build => "Building",
        ReactionEmote::Sick => "Ailing",
        ReactionEmote::Harvest => "Harvesting",
        ReactionEmote::Trade => "Trading",
        ReactionEmote::Study => "Studying",
    }
}

fn citizen_status(snap: &BeingSnapshot) -> (&'static str, Color32) {
    if snap.infected_strain.is_some() {
        ("SICK", theme::RED)
    } else if snap.health < 0.60 && !snap.injuries.is_empty() {
        ("INJURED", theme::AMBER)
    } else if snap.studying_at_school {
        ("STUDYING", theme::CYAN)
    } else if snap.inside_home {
        ("AT HOME", theme::TEAL)
    } else if snap.working {
        ("WORKING", theme::AMBER)
    } else if snap.speaking {
        ("SPEAKING", theme::VIOLET)
    } else {
        ("ACTIVE", theme::GREEN)
    }
}

fn derived_biography(snap: &BeingSnapshot, extras: &BeingExtras) -> String {
    let culture = snap.culture.name();
    let role = snap.role.name();
    let place = match &extras.tribe_name {
        Some(tribe) => format!("of {tribe}"),
        None => "without a tribe".to_string(),
    };
    let action = extras
        .focus_action
        .map(|a| a.to_lowercase())
        .unwrap_or_else(|| "finding a purpose".to_string());
    let goal = extras
        .focus_goal
        .map(|g| format!(" Current focus: {}.", g.name()))
        .unwrap_or_default();
    format!(
        "{role} {place} ({culture}), {action}.{goal} Generation {}, age {}.",
        snap.generation,
        format_age(snap.age_days)
    )
}

// ---------------------------------------------------------------------------
// Citizen dossier
// ---------------------------------------------------------------------------

/// Portrait entry point: build the exact layer stack the world renderer uses,
/// from the snapshot's identity fields and the already-stabilised environment.
pub fn snapshot_layers(
    atlas: &SpriteAtlas,
    snap: &BeingSnapshot,
    view: PoseView,
    env: OutfitEnvironment,
) -> Vec<HumanoidLayer> {
    humanoid_layers(
        atlas,
        snap.era,
        snap.culture,
        snap.role,
        snap.wealth,
        snap.id,
        snap.age_days,
        snap.skin_tone,
        snap.hair_color,
        snap.has_tool,
        view,
        env,
    )
}

fn signal_production_line(code: &LiveSignalCode) -> String {
    LiveSignalMeaning::ALL
        .iter()
        .map(|meaning| format!("{}→{}", meaning.label(), code.produce(*meaning)))
        .collect::<Vec<_>>()
        .join(" · ")
}

fn signal_interpretation_line(code: &LiveSignalCode) -> String {
    let mut symbols = Vec::new();
    for meaning in LiveSignalMeaning::ALL {
        let symbol = code.produce(meaning);
        if !symbols.contains(&symbol) {
            symbols.push(symbol);
        }
    }
    symbols.sort_unstable();
    symbols
        .into_iter()
        .map(|symbol| format!("{symbol}→{}", code.decode(symbol).label()))
        .collect::<Vec<_>>()
        .join(" · ")
}

#[allow(clippy::too_many_arguments)]
pub fn draw_being_dossier(
    ui: &mut Ui,
    snap: &BeingSnapshot,
    dossier: &BeingDossier,
    extras: &BeingExtras,
    atlas: Option<&SpriteAtlas>,
    anim_time: f32,
    outfit_env: OutfitEnvironment,
    view: PoseView,
    follow: &mut bool,
) {
    // Match the exact pose, facing and outfit the citizen wears on the map:
    // the caller resolves the same stabilised environment and this uses the
    // same shared layer builder, so portrait and world sprite cannot diverge.
    let layers = atlas
        .map(|a| snapshot_layers(a, snap, view, outfit_env))
        .unwrap_or_default();
    let frame = snap.walk_frame as usize;
    let texture = if layers.is_empty() {
        atlas.map(|a| a.humanoid_tex(snap.era, snap.culture, frame))
    } else {
        None
    };
    let (status, status_color) = citizen_status(snap);
    let portrait = Portrait {
        texture,
        layers,
        name: format!("{} #{}", dossier.name, snap.id),
        subtitle: format!(
            "{} · {} · {}",
            dossier.role,
            snap.culture.name(),
            snap.era.name()
        ),
        meta: format!(
            "Gen {} · Lineage #{} · {:.1}, {:.1}",
            snap.generation, snap.lineage_id, snap.x, snap.y
        ),
        chips: vec![
            (status.to_string(), status_color),
            (format_age(dossier.age_days), theme::TEXT_DIM),
            (emote_label(snap.emote).to_string(), theme::VIOLET),
        ],
        accent: theme::lineage_color(snap.hue),
        seed: snap.id,
    };
    portrait_header(ui, &portrait, anim_time);

    ui.horizontal(|ui| {
        ui.checkbox(follow, "Follow camera");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new(format!("ID {}", snap.id))
                    .font(FontId::monospace(9.5))
                    .color(theme::TEXT_FAINT),
            );
        });
    });

    let energy = (dossier.energy_pct / 100.0).clamp(0.0, 1.0);
    let levels = NeedLevels::from_being(snap, extras.needs.as_ref());

    ui.add_space(3.0);
    let _ = card(ui, theme::TEAL, "Vital Signs", |ui| {
        meter(
            ui,
            NeedKind::Energy.label(),
            energy,
            NeedKind::Energy.color(),
            &format!("{:.0}/{:.0}", snap.energy, snap.max_energy),
        );
        if let Some(hunger) = levels.hunger {
            meter(
                ui,
                NeedKind::Hunger.label(),
                1.0 - hunger,
                NeedKind::Hunger.color(),
                &format!("hunger {:.0}%", hunger * 100.0),
            );
        }
        meter(
            ui,
            NeedKind::Social.label(),
            1.0 - levels.social,
            NeedKind::Social.color(),
            &format!("need {:.0}%", levels.social * 100.0),
        );
        meter(
            ui,
            NeedKind::Health.label(),
            levels.health,
            NeedKind::Health.color(),
            &format!("{:.0}%", levels.health * 100.0),
        );
        if let Some(safety) = levels.safety {
            meter(
                ui,
                NeedKind::Safety.label(),
                1.0 - safety,
                NeedKind::Safety.color(),
                &format!("danger {:.0}%", safety * 100.0),
            );
        }
        meter(
            ui,
            NeedKind::Morale.label(),
            levels.morale,
            NeedKind::Morale.color(),
            &format!("{:.0}%", levels.morale * 100.0),
        );
        let health_color = if levels.health < 0.35 {
            theme::RED
        } else if levels.health < 0.60 {
            theme::AMBER
        } else {
            theme::GREEN
        };
        theme::stat_row(ui, "Condition", &dossier.health_summary, health_color);
        if extras.nearby_predators > 0 {
            theme::stat_row(
                ui,
                "Predators nearby",
                &format!("{} within 26 tiles", extras.nearby_predators),
                theme::RED,
            );
        }
    });

    let worries = worry_badges(dossier);
    ui.add_space(4.0);
    let _ = card(ui, theme::AMBER, "Worries", |ui| {
        if worries.is_empty() {
            chip_line(ui, &[("No pressing worries", theme::GREEN)]);
            theme::caption(ui, "All tracked needs are within a comfortable range.");
        } else {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                for (text, color) in &worries {
                    let _ = theme::badge(ui, text, *color);
                }
            });
            let worst = dossier
                .worries
                .first()
                .map(|w| w.label.as_str())
                .unwrap_or("No pressing worries");
            theme::caption(ui, format!("Most urgent: {}.", worst.to_lowercase()));
        }
    });

    // Education & learning -------------------------------------------------
    let known_words = snap.proto_lexicon.len();
    let known_discoveries = Discovery::ALL
        .iter()
        .filter(|&&d| (snap.discoveries & (d as u16)) != 0)
        .count();
    let education = (dossier.education_pct / 100.0).clamp(0.0, 1.0);
    let literacy = (dossier.literacy_pct / 100.0).clamp(0.0, 1.0);
    ui.add_space(4.0);
    let _ = card(ui, theme::GOLD, "Education & Learning", |ui| {
        meter(
            ui,
            "Education",
            education,
            theme::GOLD,
            &format!("{:.0}%", dossier.education_pct),
        );
        meter(
            ui,
            "Reading fluency",
            literacy,
            theme::BLUE,
            &format!("{:.0}%", dossier.literacy_pct),
        );
        theme::stat_row(
            ui,
            "Known words",
            &format!("{known_words}"),
            theme::CYAN,
        );
        theme::stat_row(
            ui,
            "Invented / learned",
            &format!(
                "{} / {}",
                snap.proto_lexicon.invented, snap.proto_lexicon.learned
            ),
            theme::TEXT_DIM,
        );
        theme::stat_row(
            ui,
            "Discoveries",
            &format!("{known_discoveries} / {}", Discovery::ALL.len()),
            theme::VIOLET,
        );
        meter(
            ui,
            "Discoveries known",
            known_discoveries as f32 / Discovery::ALL.len().max(1) as f32,
            theme::VIOLET,
            &format!("{known_discoveries}/{}", Discovery::ALL.len()),
        );
        let school = match snap.school_building_id {
            Some(id) if snap.studying_at_school => format!("School #{id} (studying)"),
            Some(id) => format!("School #{id}"),
            None => "No school".to_string(),
        };
        theme::stat_row(ui, "School", &school, theme::TEXT);
        theme::stat_row(
            ui,
            "Learning drive",
            &format_weight(raw_goal_weight(dossier.learn_weight)),
            theme::CYAN,
        );
        if known_discoveries > 0 {
            let names: Vec<&str> = Discovery::ALL
                .iter()
                .filter(|&&d| (snap.discoveries & (d as u16)) != 0)
                .map(|d| d.name())
                .take(3)
                .collect();
            theme::caption(ui, format!("Latest knowledge: {}", names.join(", ")));
        }
    });

    // Emergent signal code --------------------------------------------------
    ui.add_space(4.0);
    let _ = card(ui, theme::BLUE, "Signal Code", |ui| {
        theme::stat_row_wide(
            ui,
            "Reports",
            &signal_production_line(&snap.live_signal_code),
            theme::CYAN,
        );
        theme::stat_row_wide(
            ui,
            "Reads",
            &signal_interpretation_line(&snap.live_signal_code),
            theme::TEXT_DIM,
        );
        theme::caption(
            ui,
            "Private context→symbol code learned from live conversation; inherited with bounded mutation.",
        );
    });

    // Personality & traits -------------------------------------------------
    ui.add_space(4.0);
    let _ = card(ui, theme::VIOLET, "Character & Traits", |ui| {
        let curiosity_chip = extras
            .needs
            .map(|n| format!("Curious {}", format_percent(n.curiosity)));
        let traits = trait_badges(dossier);
        let mut chips: Vec<(&str, Color32)> =
            traits.iter().map(|(t, c)| (t.as_str(), *c)).collect();
        chips.push((snap.culture.name(), theme::CYAN));
        chips.push((dossier.aspiration.as_str(), theme::GOLD));
        if let Some(chip) = curiosity_chip.as_deref() {
            chips.push((chip, theme::BLUE));
        }
        chip_line(ui, &chips);
        ui.add_space(2.0);
        theme::stat_row(
            ui,
            "Ambition",
            &format_percent(extras.ambition),
            theme::GOLD,
        );
        theme::stat_row(
            ui,
            "Openness",
            &format_percent(extras.openness),
            theme::CYAN,
        );
        if extras.conviction > 0.02 {
            theme::stat_row(
                ui,
                "Conviction",
                &format_percent(extras.conviction),
                theme::AMBER,
            );
        }
        if extras.grievance > 0.02 {
            theme::stat_row(
                ui,
                "Grievance",
                &format_percent(extras.grievance),
                theme::RED,
            );
        }
    });

    // Aspirations & goals --------------------------------------------------
    ui.add_space(4.0);
    let _ = card(ui, theme::CYAN, "Aspirations & Goals", |ui| {
        if let Some(focus) = extras.focus_goal {
            chip_line(ui, &[(focus.name(), theme::CYAN)]);
        }
        // Real signals from the being's learned world model. Curiosity is the
        // last intrinsic reward, competence comes from actual outcomes, and
        // learning progress is the current drop in prediction error.
        ui.add_space(2.0);
        meter(
            ui,
            "Curiosity",
            extras.curiosity,
            theme::VIOLET,
            &format_percent(extras.curiosity),
        );
        meter(
            ui,
            "Competence",
            extras.competence,
            theme::GREEN,
            &format_percent(extras.competence),
        );
        meter(
            ui,
            "Learning progress",
            extras.learning_progress,
            theme::CYAN,
            &format_percent(extras.learning_progress),
        );
        theme::stat_row(
            ui,
            "Goal switches",
            &format!("{}", extras.goal_switches),
            theme::TEXT_DIM,
        );
        ui.add_space(2.0);
        for (name, value) in goal_rows(dossier) {
            let focused = extras
                .focus_goal
                .map(|g| g.name() == name.as_str())
                .unwrap_or(false);
            meter(
                ui,
                &name,
                value,
                if focused { theme::CYAN } else { theme::BLUE },
                &format_weight(raw_goal_weight(value)),
            );
        }
        let skills = skill_rows(dossier);
        if !skills.is_empty() {
            ui.add_space(2.0);
            theme::subheading(ui, "Practised skills", theme::TEXT_DIM);
            for (name, level) in &skills {
                meter(
                    ui,
                    name,
                    level.clamp(0.0, 1.0),
                    theme::TEAL,
                    &format_percent(*level),
                );
            }
        }
    });

    // Relationships & family ----------------------------------------------
    ui.add_space(4.0);
    let _ = card(ui, theme::TEAL, "Kin & Community", |ui| {
        match &extras.tribe_name {
            Some(_) => {
                theme::stat_row(
                    ui,
                    "Tribe",
                    &format!("{} ({} members)", dossier.tribe, extras.tribe_members),
                    theme::TEAL,
                );
            }
            None => {
                theme::stat_row(ui, "Tribe", "Nomad", theme::TEXT_DIM);
            }
        }
        theme::stat_row(
            ui,
            "Children",
            &format!("{}", snap.offspring_count),
            theme::GOLD,
        );
        let relationships = relationship_rows(dossier);
        if let Some((kind, name, bond)) = relationships.first() {
            theme::stat_row(
                ui,
                &format!("Strongest bond · {name}"),
                &format!("{} ({})", format_percent(*bond), kind),
                theme::VIOLET,
            );
        }
        for (kind, name, bond) in relationships.iter().skip(1).take(2) {
            theme::stat_row(
                ui,
                &format!("{kind} · {name}"),
                &format_percent(*bond),
                theme::VIOLET,
            );
        }
        let home = match snap.home_id {
            Some(hid) if snap.inside_home => format!("Home #{hid} (inside)"),
            Some(hid) => format!("Home #{hid}"),
            None => "No home".to_string(),
        };
        theme::stat_row(ui, "Home", &home, theme::TEXT_DIM);
        let work = match snap.work_building_id {
            Some(id) if snap.working => format!("Work #{id} (inside)"),
            Some(id) => format!("Work #{id}"),
            None => "No workplace".to_string(),
        };
        theme::stat_row(ui, "Workplace", &work, theme::TEXT_DIM);
        theme::stat_row(
            ui,
            "Civic trust",
            &format_percent(snap.civic_trust),
            theme::BLUE,
        );
    });

    // Daily life -----------------------------------------------------------
    ui.add_space(4.0);
    let _ = card(ui, theme::BLUE, "Daily Life", |ui| {
        theme::stat_row(ui, "Role", &dossier.role, theme::CYAN);
        theme::stat_row(ui, "Status", &dossier.status, theme::TEXT);
        theme::stat_row(
            ui,
            "Activity",
            extras.focus_action.unwrap_or("Idle"),
            theme::TEXT,
        );
        if let Some(outcome) = extras.last_outcome {
            theme::stat_row(ui, "Last outcome", outcome, theme::TEXT_DIM);
        }
        theme::stat_row(
            ui,
            "Fitness",
            &format!("{:.1}", snap.fitness),
            theme::TEXT_DIM,
        );
        theme::stat_row(
            ui,
            "Wealth",
            &format_wealth(dossier.wealth),
            theme::GOLD,
        );
        theme::stat_row(ui, "Inventory", &dossier.inventory_summary, theme::TEXT_DIM);
        theme::stat_row(
            ui,
            "Food eaten",
            &format!("{:.1}", snap.food_eaten),
            theme::TEXT_DIM,
        );
        theme::stat_row(
            ui,
            "Prey hunted",
            &format!("{}", snap.prey_hunted),
            theme::TEXT_DIM,
        );
        if snap.infected_strain.is_some() {
            theme::stat_row(ui, "Health state", "Infected", theme::RED);
        } else {
            theme::stat_row(
                ui,
                "Immunity",
                &format!(
                    "{:.0}% (+{:.0}% acquired)",
                    snap.immunity_gene * 100.0,
                    snap.recovered_immunity * 100.0
                ),
                theme::GREEN,
            );
        }
        theme::stat_row(
            ui,
            "Mutation rate",
            &format!("{:.1}%", snap.mutation_rate * 100.0),
            theme::VIOLET,
        );
        theme::stat_row(
            ui,
            "Clade colour",
            &format!("Hue {:.0}%", snap.hue * 100.0),
            theme::lineage_color(snap.hue),
        );
    });

    // Biography ------------------------------------------------------------
    ui.add_space(4.0);
    let _ = card(ui, theme::AMBER, "Life Chronicle", |ui| {
        let mut shown = 0usize;
        for entry in dossier.biography.iter().rev().take(6) {
            timeline_row(ui, entry, theme::AMBER);
            shown += 1;
        }
        if shown == 0 {
            for (day, label) in extras.events.iter().take(5) {
                timeline_row(ui, &format!("Day {:.0} - {label}", day), theme::AMBER);
                shown += 1;
            }
        }
        if shown == 0 {
            theme::caption(ui, derived_biography(snap, extras));
        } else {
            ui.add_space(1.0);
            theme::caption(ui, derived_biography(snap, extras));
        }
    });
}

fn timeline_row(ui: &mut Ui, text: &str, accent: Color32) {
    ui.horizontal(|ui| {
        let (dot, _) = ui.allocate_exact_size(Vec2::new(10.0, 14.0), Sense::hover());
        ui.painter()
            .circle_filled(dot.center(), 2.4, accent.gamma_multiply(0.85));
        ui.add(
            egui::Label::new(RichText::new(text).size(10.6).color(theme::TEXT_DIM)).wrap(),
        );
    });
}

// ---------------------------------------------------------------------------
// Fauna dossier
// ---------------------------------------------------------------------------

pub fn draw_fauna_dossier(
    ui: &mut Ui,
    snap: &FaunaSnapshot,
    dossier: &FaunaDossier,
    extras: &FaunaExtras,
    atlas: Option<&SpriteAtlas>,
    anim_time: f32,
) {
    let frame = ((anim_time * 7.0) as usize + snap.id as usize) % 2;
    let texture = atlas.map(|a| a.wildlife_tex(snap.species, frame));
    let state_color = match snap.state {
        FaunaState::Fleeing => theme::RED,
        FaunaState::Hunting => theme::AMBER,
        FaunaState::Foraging => theme::GREEN,
        FaunaState::Swimming => theme::BLUE,
        FaunaState::Soaring => theme::CYAN,
        FaunaState::Wandering => theme::TEXT_DIM,
        FaunaState::Herding => theme::TEAL,
    };
    let portrait = Portrait {
        texture,
        layers: Vec::new(),
        name: format!("{} #{}", species_common_name(snap.species), snap.id),
        subtitle: format!(
            "{} · {} · {}",
            dossier.species,
            dossier.diet,
            species_habitat(snap.species)
        ),
        meta: format!(
            "Gen {} · {} · {:.1}, {:.1}",
            snap.generation,
            format_age(dossier.age_days),
            dossier.position.0,
            dossier.position.1
        ),
        chips: vec![
            (dossier.state.clone(), state_color),
            (dossier.diet.clone(), theme::AMBER),
        ],
        accent: theme::GREEN,
        seed: snap.id ^ 0x51A7,
    };
    portrait_header(ui, &portrait, anim_time);

    ui.add_space(3.0);
    let _ = card(ui, theme::TEAL, "Vital Signs", |ui| {
        let energy = (dossier.energy_pct / 100.0).clamp(0.0, 1.0);
        meter(
            ui,
            "Energy",
            energy,
            theme::GOLD,
            &format!("{:.0}% · {:.0}/{:.0}", dossier.energy_pct, snap.energy, snap.max_energy),
        );
        theme::stat_row(
            ui,
            "Condition",
            &format!("{:.0}% vitality", dossier.health_pct),
            bar_color(theme::GREEN, energy),
        );
        meter(
            ui,
            "Health",
            fraction(snap.health, snap.max_health),
            theme::GREEN,
            &format!("{:.0}/{:.0}", snap.health, snap.max_health),
        );
        theme::stat_row(
            ui,
            "Hunger",
            &format!("{:.0}%", snap.hunger.clamp(0.0, 1.0) * 100.0),
            theme::AMBER,
        );
        theme::stat_row(
            ui,
            "Sex",
            if snap.sex == 0 { "Female" } else { "Male" },
            theme::TEXT_DIM,
        );
        if snap.disease > 0.02 {
            theme::stat_row(
                ui,
                "Parasites / disease",
                &format!("{:.0}%", snap.disease.clamp(0.0, 1.0) * 100.0),
                theme::RED,
            );
        }
        theme::stat_row(ui, "Age", &format_age(dossier.age_days), theme::TEXT);
        theme::stat_row(
            ui,
            "Generation",
            &format!("{}", snap.generation),
            theme::TEXT_DIM,
        );
        theme::stat_row(ui, "State", &dossier.state, state_color);
        theme::stat_row(
            ui,
            "Temperament",
            if snap.species.is_predator() {
                "Predatory"
            } else if snap.species.is_herbivore_prey() {
                "Prey"
            } else {
                "Free-roaming"
            },
            theme::TEXT_DIM,
        );
    });

    ui.add_space(4.0);
    let _ = card(ui, theme::GREEN, "Ecology", |ui| {
        theme::stat_row(ui, "Species", &dossier.species, theme::TEXT);
        theme::stat_row(ui, "Diet", &dossier.diet, theme::AMBER);
        theme::stat_row(ui, "Habitat", species_habitat(snap.species), theme::BLUE);
        if snap.herd_id != 0 {
            theme::stat_row(
                ui,
                "Stored herd / pack",
                &format!("#{}", snap.herd_id),
                theme::TEAL,
            );
        }
        theme::stat_row(
            ui,
            "Position",
            &format!("{:.1}, {:.1}", dossier.position.0, dossier.position.1),
            theme::TEXT_FAINT,
        );
        theme::stat_row(ui, "Behaviour", &dossier.state, state_color);
        ui.add_space(1.0);
        theme::caption(ui, fauna_state_summary(snap.state));
    });

    ui.add_space(4.0);
    let _ = card(ui, theme::BLUE, "Company & Threats", |ui| {
        theme::stat_row(ui, "Group", &dossier.group, theme::TEAL);
        let r = extras.radius as i32;
        theme::stat_row(
            ui,
            &format!("Herd / pack (within {r} tiles)"),
            &format!("{}", extras.same_species),
            theme::TEAL,
        );
        if snap.species.is_herbivore_prey() {
            theme::stat_row(
                ui,
                "Predators nearby",
                &format!("{}", extras.predators),
                if extras.predators > 0 { theme::RED } else { theme::GREEN },
            );
        }
        if snap.species.is_predator() {
            theme::stat_row(
                ui,
                "Prey nearby",
                &format!("{}", extras.prey),
                if extras.prey > 0 { theme::GREEN } else { theme::AMBER },
            );
        }
        if snap.species.is_aerial() || snap.species.is_aquatic() {
            theme::stat_row(ui, "Territory", "Open range", theme::TEXT_FAINT);
        }
    });

    ui.add_space(4.0);
    let threats = fauna_threat_badges(dossier);
    let _ = card(ui, theme::AMBER, "Worries", |ui| {
        if threats.is_empty() {
            chip_line(ui, &[("Content", theme::GREEN)]);
            theme::caption(ui, "Energy is healthy and no threat is within sight.");
        } else {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                for (text, color) in &threats {
                    let _ = theme::badge(ui, text, *color);
                }
            });
        }
    });
}

fn species_common_name(species: crate::sim::fauna::Species) -> &'static str {
    species.common_name()
}

// ---------------------------------------------------------------------------
// Empty-inspector overview helpers
// ---------------------------------------------------------------------------

/// One real event line shown in the empty inspector's "Recent Chronicle" card.
#[derive(Clone, Debug, PartialEq)]
pub struct ChronicleEntry {
    pub year: f64,
    pub source: &'static str,
    pub text: String,
}

impl ChronicleEntry {
    pub fn year_label(&self) -> String {
        format!("Yr {:.1}", self.year)
    }

    /// One-line rendering used by the compact chronicle list.
    pub fn line(&self) -> String {
        format!("{} · {} — {}", self.year_label(), self.source, self.text)
    }
}

/// `Yr 0007 · Day 128` for the world summary card. Day 1 is the first day of
/// a year; the year length matches the simulation's 365.25-day calendar.
pub fn format_year_day(elapsed_days: f64) -> String {
    let days = if elapsed_days.is_finite() {
        elapsed_days.max(0.0)
    } else {
        0.0
    };
    let year = (days / 365.25).floor() as u64;
    let day = (days % 365.25).floor() as u64 + 1;
    format!("Yr {:04} · Day {:03}", year, day.min(365))
}

/// Parse civilization/hazard log lines shaped `[Yr 12.3] message` into
/// chronicle entries tagged with their source. Malformed or empty lines are
/// skipped so the overview never shows placeholder noise.
pub fn chronicle_from_log<'a>(
    lines: impl IntoIterator<Item = &'a String>,
    source: &'static str,
) -> Vec<ChronicleEntry> {
    lines
        .into_iter()
        .filter_map(|line| {
            let rest = line.strip_prefix('[')?;
            let (head, text) = rest.split_once(']')?;
            let (tag, value) = head.split_once(' ')?;
            if tag != "Yr" {
                return None;
            }
            let year: f64 = value.trim().parse().ok()?;
            if !year.is_finite() {
                return None;
            }
            let text = text.trim();
            if text.is_empty() {
                return None;
            }
            Some(ChronicleEntry {
                year,
                source,
                text: text.to_string(),
            })
        })
        .collect()
}

/// Newest-first chronicle, capped at `limit`. Logs append oldest-first, so a
/// stable sort over the reversed list keeps later lines first when two events
/// share the same year.
pub fn recent_chronicle(mut entries: Vec<ChronicleEntry>, limit: usize) -> Vec<ChronicleEntry> {
    entries.reverse();
    entries.sort_by(|a, b| {
        b.year
            .partial_cmp(&a.year)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    entries.truncate(limit);
    entries
}

/// Case-insensitive search over the year tag, source and body of one entry.
/// A blank query matches everything so the caller can always route through it.
pub fn chronicle_matches(entry: &ChronicleEntry, query: &str) -> bool {
    let needle = query.trim().to_lowercase();
    if needle.is_empty() {
        return true;
    }
    entry.source.to_lowercase().contains(&needle)
        || entry.text.to_lowercase().contains(&needle)
        || entry.year_label().to_lowercase().contains(&needle)
}

/// Search then order by recency, capped at `limit`. The empty inspector uses
/// this so typing in the compact search box narrows the same real log lines
/// that the full CHRONICLE tab shows.
pub fn filter_chronicle(
    entries: Vec<ChronicleEntry>,
    query: &str,
    limit: usize,
) -> Vec<ChronicleEntry> {
    let filtered: Vec<ChronicleEntry> = entries
        .into_iter()
        .filter(|entry| chronicle_matches(entry, query))
        .collect();
    recent_chronicle(filtered, limit)
}

/// Compact "3 of 12 matching · 40 total" read-out for the chronicle card.
/// Shown counts are clamped so a caller can never print more rows than match.
pub fn chronicle_count_label(shown: usize, matched: usize, total: usize) -> String {
    let shown = shown.min(matched);
    if total == 0 {
        "No events recorded".to_string()
    } else if matched < total {
        format!("{} of {} matching · {} total", shown, matched, total)
    } else {
        format!("{} newest of {} events", shown, total)
    }
}

/// Clip a single line to `max_chars` characters (not bytes) with an ellipsis.
/// Newlines collapse to spaces so a wrapped log message can never break the
/// compact card layout, and the result always stays inside the bound.
pub fn clamp_line(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let clean: String = text
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    let chars: Vec<char> = clean.chars().collect();
    if chars.len() <= max_chars {
        return clean;
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = chars.iter().take(max_chars - 1).collect();
    out.push('…');
    out
}

/// One card in the empty inspector. Kept as an enum so the section order and
/// presence can be unit-tested without an egui context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverviewSection {
    WorldSummary,
    QuickActions,
    Research,
    RecentChronicle,
    HowToInspect,
}

/// Sections rendered when nothing is selected, in display order. The selected
/// state never reaches this list: it keeps the portrait dossier instead.
pub fn overview_sections(has_selection: bool) -> &'static [OverviewSection] {
    if has_selection {
        &[]
    } else {
        &[
            OverviewSection::WorldSummary,
            OverviewSection::QuickActions,
            OverviewSection::Research,
            OverviewSection::RecentChronicle,
            OverviewSection::HowToInspect,
        ]
    }
}

/// Real values behind the compact RESEARCH card in the empty inspector.
#[derive(Clone, Debug, PartialEq)]
pub struct ResearchOverview {
    pub labs: usize,
    pub villages: usize,
    /// Player target or automatic programme for the leading village.
    pub programme: Option<String>,
    pub completed: usize,
    pub total: usize,
}

impl ResearchOverview {
    pub fn availability(&self) -> String {
        match (self.labs, self.villages) {
            (0, 0) => "No settlement yet".to_string(),
            (0, _) => "No lab · academy first".to_string(),
            (1, 1) => "1 lab online".to_string(),
            (labs, 1) => format!("{} labs online", labs),
            (labs, villages) => format!("{} labs · {} villages", labs, villages),
        }
    }

    pub fn programme_label(&self) -> String {
        if self.total > 0 && self.completed >= self.total {
            return "All technologies complete".to_string();
        }
        match &self.programme {
            Some(programme) => format!(
                "{} · {}/{}",
                clamp_line(programme, 24),
                self.completed,
                self.total
            ),
            None => format!("Idle · {}/{}", self.completed, self.total),
        }
    }
}

/// Compact digest of the most recent headless lab sweep (`lab_out/*/summary.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct LabDigest {
    pub name: String,
    pub runs: usize,
    pub ticks: u32,
    pub best: Option<String>,
    pub extinctions: usize,
}

/// Parse only the fields the card needs. Truncated or unrelated JSON returns
/// `None` instead of a fabricated experiment.
pub fn parse_lab_digest(json: &str) -> Option<LabDigest> {
    let doc: serde_json::Value = serde_json::from_str(json).ok()?;
    let name = doc.get("name")?.as_str()?.trim();
    if name.is_empty() {
        return None;
    }
    let runs = doc
        .get("runs")
        .and_then(|v| v.as_array())
        .map(|runs| runs.len())
        .unwrap_or(0);
    let ticks = doc
        .get("ticks")
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
        .min(u32::MAX as u64) as u32;
    let extinctions = doc
        .get("extinctions")
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
        .min(usize::MAX as u64) as usize;
    let best = doc
        .get("ranking")
        .and_then(|v| v.as_array())
        .and_then(|ranking| ranking.first())
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string);
    Some(LabDigest {
        name: clamp_line(name, 28),
        runs,
        ticks,
        best,
        extinctions,
    })
}

/// One-line summary of a sweep, bounded for the narrow rail.
pub fn lab_digest_line(digest: &LabDigest) -> String {
    let mut line = format!(
        "{} · {} runs · {} ticks",
        digest.name, digest.runs, digest.ticks
    );
    if let Some(best) = &digest.best {
        line.push_str(&format!(" · best {}", best));
    }
    if digest.extinctions > 0 {
        line.push_str(&format!(" · {} extinct", digest.extinctions));
    }
    clamp_line(&line, 78)
}

/// Newest `lab_out/<experiment>/summary.json` by modification time, read once
/// per process. `None` simply means no sweep has been run yet; the card then
/// shows the command that creates one.
pub fn latest_lab_digest() -> Option<LabDigest> {
    use std::sync::OnceLock;
    static CACHE: OnceLock<Option<LabDigest>> = OnceLock::new();
    CACHE.get_or_init(scan_lab_out).clone()
}

fn scan_lab_out() -> Option<LabDigest> {
    let root = std::env::current_dir().ok()?.join("lab_out");
    let mut best: Option<(std::time::SystemTime, LabDigest)> = None;
    let mut consider = |path: &std::path::Path| {
        let Ok(text) = std::fs::read_to_string(path) else {
            return;
        };
        let Some(digest) = parse_lab_digest(&text) else {
            return;
        };
        let stamp = std::fs::metadata(path)
            .and_then(|meta| meta.modified())
            .unwrap_or(std::time::UNIX_EPOCH);
        if best
            .as_ref()
            .map(|(older, _)| stamp > *older)
            .unwrap_or(true)
        {
            best = Some((stamp, digest));
        }
    };
    consider(&root.join("summary.json"));
    if let Ok(entries) = std::fs::read_dir(&root) {
        for entry in entries.flatten() {
            consider(&entry.path().join("summary.json"));
        }
    }
    best.map(|(_, digest)| digest)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::beings::BeingsWorld;
    use crate::sim::civilization::CivilizationSystem;
    use crate::sim::dossier::{being_dossier, fauna_dossier};
    use crate::sim::fauna::{FaunaState, FaunaWorld, Species};
    use crate::sim::planet::Planet;
    use crate::sim::tech::TechId;

    fn worlds(seed: u64, beings: usize) -> (BeingsWorld, CivilizationSystem) {
        let planet = Planet::generate(seed);
        let beings = BeingsWorld::new(seed, &planet, beings);
        let civ = CivilizationSystem::new(seed);
        (beings, civ)
    }

    #[test]
    fn need_labels_are_human_readable_and_unique() {
        let labels: Vec<&str> = [
            NeedKind::Energy,
            NeedKind::Hunger,
            NeedKind::Social,
            NeedKind::Health,
            NeedKind::Safety,
            NeedKind::Morale,
        ]
        .iter()
        .map(|k| k.label())
        .collect();
        assert_eq!(labels, vec!["Energy", "Food", "Social", "Health", "Safety", "Morale"]);
        let mut unique = labels.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), labels.len());
        assert!(labels.iter().all(|l| !l.is_empty()));
    }

    #[test]
    fn worry_badges_are_the_dossier_worries() {
        let (mut beings, civ) = worlds(11, 24);
        assert!(beings.len() > 0);

        beings.energy[0] = 1.0;
        beings.max_energy[0] = 100.0;
        beings.food_inv[0] = 0.0;
        beings.social_need[0] = 0.95;
        beings.health[0] = 0.40;
        beings.wounds[0] = 0.60;
        beings.pain[0] = 0.50;
        if let Some(mind) = beings.autonomy.mind_mut(0) {
            mind.needs.hunger = 0.90;
            mind.needs.belonging = 0.90;
            mind.needs.safety = 0.80;
        }

        let dossier = being_dossier(&beings, &civ, 0);
        let badges = worry_badges(&dossier);
        let badge_labels: Vec<&str> = badges.iter().map(|(label, _)| label.as_str()).collect();
        let dossier_labels: Vec<&str> =
            dossier.worries.iter().map(|w| w.label.as_str()).collect();

        assert_eq!(badge_labels, dossier_labels);
        assert!(!badge_labels.is_empty());
        // The panel shows "Most urgent" from the first dossier worry.
        assert_eq!(dossier.worries[0].label, badge_labels[0]);
        assert!(dossier
            .worries
            .windows(2)
            .all(|w| w[0].severity >= w[1].severity));
    }

    #[test]
    fn inspector_rows_are_direct_dossier_projections() {
        let (mut beings, civ) = worlds(23, 24);
        assert!(beings.len() > 8);

        beings.education_level[1] = 0.80;
        beings.wealth[1] = 12.5;
        if let Some(mind) = beings.autonomy.mind_mut(1) {
            mind.goals[Goal::Learn.index()] = 1.95;
            mind.aspiration = crate::sim::autonomy::Aspiration::Scientist;
        }
        for i in 1..6 {
            let person_id = beings.ids[i];
            beings
                .autonomy
                .remember_person(1, person_id, 0.0, 0.0, 0.9 - i as f32 * 0.05, 0.0);
        }

        let dossier = being_dossier(&beings, &civ, 1);

        // Traits.
        let trait_labels: Vec<String> = trait_badges(&dossier)
            .into_iter()
            .map(|(t, _)| t)
            .collect();
        assert_eq!(trait_labels, dossier.traits);
        assert!(trait_labels.iter().any(|t| t == "Learned"));

        // Skills.
        let skills = skill_rows(&dossier);
        let dossier_skills: Vec<(String, f32)> = dossier
            .skills
            .iter()
            .map(|s| (s.name.clone(), s.level))
            .collect();
        assert_eq!(skills, dossier_skills);
        assert!(!skills.is_empty());

        // Goals are shown in dossier order with the dossier's normalized weight.
        let goals = goal_rows(&dossier);
        assert_eq!(goals, dossier.goals);
        let learn = goals
            .iter()
            .find(|(name, _)| name == "Learn")
            .expect("Learn goal present");
        assert!((raw_goal_weight(learn.1) - 1.95).abs() < 0.001);
        assert!((dossier.learn_weight - 1.95 / GOAL_WEIGHT_MAX).abs() < 0.001);

        // Relationships.
        let rels = relationship_rows(&dossier);
        let dossier_rels: Vec<(String, String, f32)> = dossier
            .relationships
            .iter()
            .map(|r| (r.kind.clone(), r.name.clone(), r.bond))
            .collect();
        assert_eq!(rels, dossier_rels);
        assert!(!rels.is_empty());
        assert!(rels.windows(2).all(|r| r[0].2 >= r[1].2));
    }

    #[test]
    fn dossier_backed_sections_have_real_data() {
        let (mut beings, civ) = worlds(31, 24);
        beings.education_level[0] = 0.50;
        beings.food_inv[0] = 3.0;
        beings.carried_mats[0] = 1.5;
        beings.bios[0].push_back("Built the first hearth".to_string());

        let dossier = being_dossier(&beings, &civ, 0);

        assert!(!dossier.name.is_empty());
        assert!(!dossier.role.is_empty());
        assert!(!dossier.tribe.is_empty());
        assert!(!dossier.status.is_empty());
        assert!((dossier.education_pct - 50.0).abs() < 0.01);
        // Literacy follows the civilization layer, not an inspector invention.
        assert!((dossier.literacy_pct - (0.15 + 0.50 * 0.85) * 100.0).abs() < 0.01);
        assert!(!dossier.skills.is_empty());
        assert!(!dossier.traits.is_empty());
        assert!(!dossier.goals.is_empty());
        assert!(!dossier.biography.is_empty());
        assert!(dossier.health_summary.contains("Health"));
        assert!(dossier.inventory_summary.contains("food"));
        assert!(dossier.inventory_summary.contains("materials"));
        assert!((0.0..=100.0).contains(&dossier.energy_pct));
        assert!((0.0..=100.0).contains(&dossier.social_pct));
    }

    #[test]
    fn formatting_helpers_are_stable() {
        assert_eq!(format_age(5.84), "5.8 days");
        assert_eq!(format_age(730.0), "2.0 yrs");
        assert_eq!(format_percent(0.634), "63%");
        assert_eq!(format_percent(-1.0), "0%");
        assert_eq!(format_wealth(1234.0), "1.2k g");
        assert_eq!(format_wealth(12.34), "12.3 g");
        assert_eq!(format_weight(1.234), "1.23x");
        assert_eq!(fraction(50.0, 100.0), 0.5);
        assert_eq!(fraction(1.0, 0.0), 0.0);
        assert!((raw_goal_weight(0.5) - 1.30).abs() < 0.001);
    }

    fn entry(year: f64, source: &'static str, text: &str) -> ChronicleEntry {
        ChronicleEntry {
            year,
            source,
            text: text.to_string(),
        }
    }

    #[test]
    fn year_day_readout_matches_the_calendar() {
        assert_eq!(format_year_day(0.0), "Yr 0000 · Day 001");
        assert_eq!(format_year_day(0.9), "Yr 0000 · Day 001");
        assert_eq!(format_year_day(364.0), "Yr 0000 · Day 365");
        assert_eq!(format_year_day(365.25), "Yr 0001 · Day 001");
        assert_eq!(format_year_day(365.25 * 12.0 + 127.0), "Yr 0012 · Day 128");
        // Bad input must not panic or print NaN.
        assert_eq!(format_year_day(-5.0), "Yr 0000 · Day 001");
        assert_eq!(format_year_day(f64::NAN), "Yr 0000 · Day 001");
    }

    #[test]
    fn chronicle_parses_tagged_log_lines_and_skips_noise() {
        let lines = vec![
            "[Yr 2.0] First village founded".to_string(),
            "[Yr 3.5] Plague reaches the lowlands".to_string(),
            "untagged line".to_string(),
            "[Yr nope] bad year".to_string(),
            "[Yr 4.0]   ".to_string(),
        ];
        let entries = chronicle_from_log(&lines, "Society");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].year, 2.0);
        assert_eq!(entries[0].source, "Society");
        assert_eq!(entries[0].text, "First village founded");
        assert_eq!(entries[1].year_label(), "Yr 3.5");
        assert_eq!(
            entries[1].line(),
            "Yr 3.5 · Society — Plague reaches the lowlands"
        );
    }

    #[test]
    fn recent_chronicle_is_newest_first_and_capped() {
        let entries = vec![
            entry(1.0, "Society", "a"),
            entry(2.0, "Hazards", "b"),
            entry(2.0, "Society", "c"),
            entry(3.0, "Space", "d"),
            entry(4.0, "Society", "e"),
        ];
        let recent = recent_chronicle(entries.clone(), 3);
        assert_eq!(recent.len(), 3);
        assert_eq!(
            recent.iter().map(|e| e.text.as_str()).collect::<Vec<_>>(),
            vec!["e", "d", "c"]
        );
        // A larger limit keeps every entry, still newest first.
        let all = recent_chronicle(entries, 10);
        assert_eq!(all.len(), 5);
        assert!(all.windows(2).all(|w| w[0].year >= w[1].year));
        // Zero or empty input is handled without panicking.
        assert!(recent_chronicle(Vec::new(), 4).is_empty());
        assert!(recent_chronicle(all, 0).is_empty());
    }

    #[test]
    fn fauna_threat_badges_are_the_dossier_threats() {
        let planet = Planet::generate(7);
        let mut fauna = FaunaWorld::new(7, &planet, 40, 10);
        assert!(fauna.len() > 0);

        fauna.species[0] = Species::Wolf;
        fauna.state[0] = FaunaState::Fleeing;
        fauna.energy[0] = 20.0;
        fauna.max_energy[0] = 100.0;

        let dossier = fauna_dossier(&fauna, 0);
        let badges = fauna_threat_badges(&dossier);
        let badge_labels: Vec<&str> = badges.iter().map(|(label, _)| label.as_str()).collect();
        let dossier_threats: Vec<&str> = dossier.threats.iter().map(|t| t.as_str()).collect();

        assert_eq!(badge_labels, dossier_threats);
        assert!(badge_labels.contains(&"Hunted"));
        assert!(badge_labels.contains(&"Starving"));
    }

    #[test]
    fn fauna_habitat_uses_species_flags() {
        use crate::sim::fauna::Species;
        assert_eq!(species_habitat(Species::Eagle), "Aerial");
        assert_eq!(species_habitat(Species::Fish), "Aquatic");
        assert_eq!(species_habitat(Species::Bear), "Terrestrial");
    }

    #[test]
    fn chronicle_search_matches_source_text_and_year() {
        let entries = vec![
            entry(1.0, "Society", "First village founded"),
            entry(2.0, "Hazards", "Wildfire reaches the lowlands"),
            entry(3.5, "Space", "First orbital launch"),
        ];

        assert!(chronicle_matches(&entries[0], ""));
        assert!(chronicle_matches(&entries[0], "  "));
        assert!(chronicle_matches(&entries[0], "village"));
        assert!(chronicle_matches(&entries[1], "HAZARD"));
        assert!(chronicle_matches(&entries[2], "yr 3.5"));
        assert!(!chronicle_matches(&entries[2], "plague"));

        // Filtering searches before ordering so the cap keeps newest matches.
        let filtered = filter_chronicle(entries, "society", 4);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].text, "First village founded");

        let all = filter_chronicle(
            vec![
                entry(1.0, "Society", "a"),
                entry(2.0, "Hazards", "hazard b"),
                entry(3.0, "Society", "hazard c"),
            ],
            "hazard",
            1,
        );
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].text, "hazard c");
        assert!(filter_chronicle(Vec::new(), "anything", 3).is_empty());
    }

    #[test]
    fn chronicle_count_label_is_bounded_and_honest() {
        assert_eq!(chronicle_count_label(0, 0, 0), "No events recorded");
        assert_eq!(chronicle_count_label(6, 12, 40), "6 of 12 matching · 40 total");
        assert_eq!(chronicle_count_label(6, 6, 6), "6 newest of 6 events");
        // A caller passing more shown rows than matches cannot overstate.
        assert_eq!(chronicle_count_label(9, 3, 3), "3 newest of 3 events");
    }

    #[test]
    fn clamp_line_respects_character_bounds() {
        assert_eq!(clamp_line("short", 10), "short");
        assert_eq!(clamp_line("a\nb", 10), "a b");
        assert_eq!(clamp_line("abcdef", 4), "abc…");
        assert_eq!(clamp_line("abcdef", 1), "…");
        assert_eq!(clamp_line("abcdef", 0), "");
        // Multibyte text is clipped by chars, never by bytes.
        let greek = "ΩΩΩΩΩΩΩΩ";
        let clipped = clamp_line(greek, 5);
        assert_eq!(clipped.chars().count(), 5);
        assert!(clipped.ends_with('…'));
        assert!(clamp_line(&"x".repeat(200), 40).chars().count() <= 40);
    }

    #[test]
    fn empty_state_always_offers_the_full_section_set() {
        let sections = overview_sections(false);
        assert_eq!(
            sections,
            &[
                OverviewSection::WorldSummary,
                OverviewSection::QuickActions,
                OverviewSection::Research,
                OverviewSection::RecentChronicle,
                OverviewSection::HowToInspect,
            ]
        );
        // Selected dossier takes the rail; the overview list stays empty.
        assert!(overview_sections(true).is_empty());
    }

    #[test]
    fn research_availability_and_programme_labels_are_compact() {
        let empty = ResearchOverview {
            labs: 0,
            villages: 0,
            programme: None,
            completed: 0,
            total: TechId::COUNT,
        };
        assert_eq!(empty.availability(), "No settlement yet");
        assert_eq!(
            empty.programme_label(),
            format!("Idle · 0/{}", TechId::COUNT)
        );

        let early = ResearchOverview {
            labs: 0,
            villages: 2,
            programme: Some("Universities".to_string()),
            completed: 3,
            total: TechId::COUNT,
        };
        assert_eq!(early.availability(), "No lab · academy first");
        assert_eq!(
            early.programme_label(),
            format!("Universities · 3/{}", TechId::COUNT)
        );

        let labs = ResearchOverview {
            labs: 4,
            villages: 2,
            programme: None,
            completed: 7,
            total: 20,
        };
        assert_eq!(labs.availability(), "4 labs · 2 villages");
        assert_eq!(labs.programme_label(), "Idle · 7/20");

        let done = ResearchOverview {
            labs: 1,
            villages: 1,
            programme: Some("Ignored".to_string()),
            completed: 20,
            total: 20,
        };
        assert_eq!(done.availability(), "1 lab online");
        assert_eq!(done.programme_label(), "All technologies complete");
    }

    #[test]
    fn lab_digest_parses_real_summary_and_rejects_noise() {
        let json = r#"{
            "name": "baseline",
            "ticks": 300,
            "agents": 60,
            "extinctions": 2,
            "ranking": ["learning_evolution", "learning", "no_learning"],
            "runs": [{"seed": 1}, {"seed": 2}]
        }"#;
        let digest = parse_lab_digest(json).expect("valid digest");
        assert_eq!(digest.name, "baseline");
        assert_eq!(digest.runs, 2);
        assert_eq!(digest.ticks, 300);
        assert_eq!(digest.best.as_deref(), Some("learning_evolution"));
        assert_eq!(digest.extinctions, 2);
        let line = lab_digest_line(&digest);
        assert!(line.contains("baseline"));
        assert!(line.contains("2 runs"));
        assert!(line.contains("learning_evolution"));
        assert!(line.chars().count() <= 78);

        assert!(parse_lab_digest("not json").is_none());
        assert!(parse_lab_digest(r#"{"runs": []}"#).is_none());
        assert!(parse_lab_digest(r#"{"name": "   "}"#).is_none());
        assert!(parse_lab_digest(r#"{"name": 42}"#).is_none());
    }

    #[test]
    fn lab_digest_line_stays_bounded_for_long_names() {
        let digest = LabDigest {
            name: clamp_line(&"very-long-experiment-name-".repeat(4), 28),
            runs: 123,
            ticks: 9_999,
            best: Some("a".repeat(60)),
            extinctions: 7,
        };
        let line = lab_digest_line(&digest);
        assert!(line.chars().count() <= 78, "digest line too long: {line}");
        assert!(line.ends_with('…'));
    }
}
