//! Rich dossier panels for the Entity inspector tab.
//!
//! Everything here is presentation only: values are read from the real
//! simulation snapshots and the per-being autonomy mind. Nothing is invented;
//! sections whose backing data is unavailable are omitted by the caller.
//!
//! The visual language reuses [`theme`]: section cards with accent notches,
//! compact label/value rows, coloured need meters and pixel-font chips, so the
//! dossier sits naturally beside the Lexicon, Society, Space and Events tabs.

use super::pixel_sprites::{ReactionEmote, SpriteAtlas};
use super::render_world::{humanoid_layers, HumanoidLayer};
use super::theme;
use crate::sim::autonomy::{Aspiration, Goal, NeedState, Outcome, GOAL_COUNT};
use crate::sim::beings::BeingSnapshot;
use crate::sim::planet::Planet;
use crate::ui::outfit_variants::{ClimateBand, DisasterOverlay, DisasterSample, Season};
use crate::sim::brain::Discovery;
use crate::sim::fauna::{FaunaSnapshot, FaunaState, FaunaWorld, SpatialGrid};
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
    pub const ALL: [NeedKind; 6] = [
        NeedKind::Energy,
        NeedKind::Hunger,
        NeedKind::Social,
        NeedKind::Health,
        NeedKind::Safety,
        NeedKind::Morale,
    ];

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

/// A real, human-readable worry derived from the lowest needs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Worry {
    pub kind: NeedKind,
    pub label: &'static str,
    /// 0.0 (mild) .. 1.0 (critical). Used only for colour and ordering.
    pub severity: f32,
}

/// Derive worries from need levels. At most one worry per need is returned,
/// ordered from most to least severe. Nothing is emitted for a satisfied need.
pub fn derive_worries(levels: NeedLevels, sick: bool) -> Vec<Worry> {
    let mut worries = Vec::with_capacity(NeedKind::ALL.len() + 1);

    push_low(
        &mut worries,
        NeedKind::Energy,
        levels.energy,
        0.55,
        0.30,
        "Tired",
        "Exhausted",
    );
    if let Some(hunger) = levels.hunger {
        push_high(
            &mut worries,
            NeedKind::Hunger,
            hunger,
            0.45,
            0.75,
            "Hungry",
            "Starving",
        );
    }
    push_high(
        &mut worries,
        NeedKind::Social,
        levels.social,
        0.50,
        0.75,
        "Lonely",
        "Isolated",
    );
    push_low(
        &mut worries,
        NeedKind::Health,
        levels.health,
        0.70,
        0.35,
        "Wounded",
        "Badly wounded",
    );
    if let Some(safety) = levels.safety {
        push_high(
            &mut worries,
            NeedKind::Safety,
            safety,
            0.40,
            0.70,
            "Uneasy",
            "In danger",
        );
    }
    push_low(
        &mut worries,
        NeedKind::Morale,
        levels.morale,
        0.45,
        0.20,
        "Low spirits",
        "Despairing",
    );
    if sick {
        // Illness is a condition on top of the need meters, so it is appended
        // after the one-per-need dedupe instead of replacing "Wounded".
        worries.push(Worry {
            kind: NeedKind::Health,
            label: "Sick",
            severity: 0.85,
        });
    }

    worries.sort_by(|a, b| b.severity.total_cmp(&a.severity));
    // One entry per need; keep whichever variant scored highest first.
    let mut seen: Vec<NeedKind> = Vec::with_capacity(worries.len());
    worries.retain(|w| {
        if w.label == "Sick" {
            true
        } else if seen.contains(&w.kind) {
            false
        } else {
            seen.push(w.kind);
            true
        }
    });
    worries.sort_by(|a, b| b.severity.total_cmp(&a.severity));
    worries
}

fn push_low(
    out: &mut Vec<Worry>,
    kind: NeedKind,
    value: f32,
    warn: f32,
    critical: f32,
    warn_label: &'static str,
    critical_label: &'static str,
) {
    if value <= critical {
        let sev = 0.70 + 0.30 * fraction(critical - value, critical.max(1e-4));
        out.push(Worry {
            kind,
            label: critical_label,
            severity: sev.clamp(0.0, 1.0),
        });
    } else if value <= warn {
        let sev = 0.15 + 0.45 * fraction(warn - value, (warn - critical).max(1e-4));
        out.push(Worry {
            kind,
            label: warn_label,
            severity: sev.clamp(0.0, 1.0),
        });
    }
}

fn push_high(
    out: &mut Vec<Worry>,
    kind: NeedKind,
    value: f32,
    warn: f32,
    critical: f32,
    warn_label: &'static str,
    critical_label: &'static str,
) {
    if value >= critical {
        let sev = 0.70 + 0.30 * fraction(value - critical, (1.0 - critical).max(1e-4));
        out.push(Worry {
            kind,
            label: critical_label,
            severity: sev.clamp(0.0, 1.0),
        });
    } else if value >= warn {
        let sev = 0.15 + 0.45 * fraction(value - warn, (critical - warn).max(1e-4));
        out.push(Worry {
            kind,
            label: warn_label,
            severity: sev.clamp(0.0, 1.0),
        });
    }
}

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

/// Diet/habitat words derived from the real species flags.
pub fn species_diet(species: crate::sim::fauna::Species) -> &'static str {
    if species.is_predator() {
        "Predator"
    } else if species.is_herbivore_prey() {
        if species == crate::sim::fauna::Species::Boar {
            "Omnivore"
        } else {
            "Herbivore"
        }
    } else {
        "Forager"
    }
}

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
    pub goals: Option<[f32; GOAL_COUNT]>,
    pub role_affinity: Option<[f32; 4]>,
    pub focus_goal: Option<Goal>,
    pub focus_action: Option<&'static str>,
    pub last_outcome: Option<&'static str>,
    pub aspiration: Option<Aspiration>,
    pub ambition: f32,
    pub openness: f32,
    pub conviction: f32,
    pub grievance: f32,
    pub tribe_name: Option<String>,
    pub tribe_members: usize,
    pub nearby_predators: usize,
    pub bonds: Vec<(String, f32)>,
    pub events: Vec<(f64, &'static str)>,
}

impl BeingExtras {
    pub fn collect(sim: &Simulation, snap: &BeingSnapshot) -> Self {
        let autonomy = &sim.beings.autonomy;
        let mind = autonomy
            .ids()
            .iter()
            .position(|&id| id == snap.id)
            .and_then(|idx| autonomy.mind(idx));

        let mut bonds = Vec::new();
        let mut events = Vec::new();
        if let Some(mind) = mind {
            let mut people: Vec<_> = mind
                .memory
                .people
                .iter()
                .filter(|p| p.affinity > 0.02)
                .collect();
            people.sort_by(|a, b| b.affinity.total_cmp(&a.affinity));
            for person in people.into_iter().take(3) {
                let name = sim
                    .beings
                    .ids
                    .iter()
                    .position(|&id| id == person.id)
                    .map(|idx| sim.beings.names[idx].clone())
                    .unwrap_or_else(|| format!("#{}", person.id));
                bonds.push((name, person.affinity.clamp(0.0, 1.0)));
            }
            let mut memories: Vec<_> = mind.memory.events.iter().collect();
            memories.sort_by(|a, b| b.day.total_cmp(&a.day));
            for event in memories.into_iter().take(4) {
                events.push((event.day, outcome_label(event.outcome)));
            }
        }

        let tribe = snap
            .tribe_id
            .and_then(|tid| sim.civ.tribes.iter().find(|t| t.id == tid));

        Self {
            needs: mind.map(|m| m.needs),
            goals: mind.map(|m| m.goals),
            role_affinity: mind.map(|m| m.role_affinity),
            focus_goal: mind.map(|m| m.current_goal),
            focus_action: mind
                .and_then(|m| m.plan.get(m.plan_step))
                .map(|step| step.action.name()),
            last_outcome: mind.and_then(|m| m.last_outcome).map(outcome_label),
            aspiration: mind.map(|m| m.aspiration),
            ambition: mind.map(|m| m.ambition).unwrap_or(0.0),
            openness: mind.map(|m| m.culture_openness).unwrap_or(0.0),
            conviction: mind.map(|m| m.conviction).unwrap_or(0.0),
            grievance: mind.map(|m| m.needs.grievance).unwrap_or(0.0),
            tribe_name: tribe.map(|t| t.name.clone()),
            tribe_members: tribe.map(|t| t.member_count).unwrap_or(0),
            nearby_predators: count_predators_near(&sim.fauna, snap.x, snap.y, 26.0),
            bonds,
            events,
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

pub fn derive_fauna_worries(snap: &FaunaSnapshot, extras: &FaunaExtras) -> Vec<Worry> {
    let energy = fraction(snap.energy, snap.max_energy);
    let mut worries = Vec::new();
    if energy <= 0.25 {
        worries.push(Worry {
            kind: NeedKind::Energy,
            label: "Starving",
            severity: 0.90,
        });
    } else if energy <= 0.50 {
        worries.push(Worry {
            kind: NeedKind::Energy,
            label: "Hungry",
            severity: 0.45 + (0.50 - energy) * 1.2,
        });
    }
    if snap.species.is_herbivore_prey() && extras.predators > 0 {
        worries.push(Worry {
            kind: NeedKind::Safety,
            label: "Hunted",
            severity: (0.55 + 0.1 * extras.predators.min(3) as f32).min(1.0),
        });
    }
    if extras.same_species == 0
        && (snap.species.is_herbivore_prey()
            || matches!(snap.species, crate::sim::fauna::Species::Wolf))
    {
        worries.push(Worry {
            kind: NeedKind::Social,
            label: "Isolated",
            severity: 0.30,
        });
    }
    worries.sort_by(|a, b| b.severity.total_cmp(&a.severity));
    worries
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
            painter.image(layer.texture.id(), sprite_rect, layer.uv, layer.tint);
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

/// A section card with an accent header and consistent inner spacing.
pub fn card<R>(ui: &mut Ui, accent: Color32, title: &str, add: impl FnOnce(&mut Ui) -> R) -> R {
    egui::Frame::NONE
        .fill(theme::BG_CARD)
        .stroke(Stroke::new(1.0, theme::STROKE_DIM))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            theme::section_header_accent(ui, title, accent);
            add(ui)
        })
        .inner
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

pub fn draw_being_dossier(
    ui: &mut Ui,
    snap: &BeingSnapshot,
    extras: &BeingExtras,
    atlas: Option<&SpriteAtlas>,
    anim_time: f32,
    planet: Option<&Planet>,
    orbit_angle: f64,
    follow: &mut bool,
) {
    let frame = ((anim_time * 1.6) as usize + snap.id as usize) % 2;
    // Match the exact outfit the citizen wears on the map: same biome climate,
    // season, disaster residue, era/culture/role/wealth body and head/hat/tool
    // layers. The old single `humanoid_tex` showed a different person.
    let (climate, disaster) = match planet {
        Some(p) => {
            let tile = p.idx_at(snap.x + 0.5, snap.y + 0.5);
            (
                ClimateBand::from_biome(p.biome[tile]),
                DisasterOverlay::classify(DisasterSample {
                    fire: p.fire[tile],
                    standing_water: p.standing_water[tile],
                    temperature_c: p.temp[tile],
                    soot: 0.0,
                }),
            )
        }
        None => (ClimateBand::Temperate, DisasterOverlay::Clean),
    };
    let season = Season::from_orbit_angle(orbit_angle);
    let layers = atlas
        .map(|a| {
            humanoid_layers(
                a,
                snap.era,
                snap.culture,
                snap.role,
                snap.wealth,
                snap.id,
                snap.age_days,
                snap.skin_tone,
                snap.hair_color,
                snap.has_tool,
                frame,
                climate,
                season,
                disaster,
            )
        })
        .unwrap_or_default();
    let texture = if layers.is_empty() {
        atlas.map(|a| a.humanoid_tex(snap.era, snap.culture, frame))
    } else {
        None
    };
    let (status, status_color) = citizen_status(snap);
    let portrait = Portrait {
        texture,
        layers,
        name: format!("{} #{}", snap.name, snap.id),
        subtitle: format!(
            "{} · {} · {}",
            snap.role.name(),
            snap.culture.name(),
            snap.era.name()
        ),
        meta: format!(
            "Gen {} · Lineage #{} · {:.1}, {:.1}",
            snap.generation, snap.lineage_id, snap.x, snap.y
        ),
        chips: vec![
            (status.to_string(), status_color),
            (format!("{}", format_age(snap.age_days)), theme::TEXT_DIM),
            (emote_label(snap.emote).to_string(), theme::VIOLET),
        ],
        accent: theme::CYAN,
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

    let energy = fraction(snap.energy, snap.max_energy);
    let levels = NeedLevels::from_being(snap, extras.needs.as_ref());
    let sick = snap.infected_strain.is_some();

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
        if snap.shock > 0.02 || snap.pain > 0.02 {
            theme::stat_row(
                ui,
                "Shock / Pain",
                &format!("{:.0}% / {:.0}%", snap.shock * 100.0, snap.pain * 100.0),
                theme::AMBER,
            );
        }
        if extras.nearby_predators > 0 {
            theme::stat_row(
                ui,
                "Predators nearby",
                &format!("{} within 26 tiles", extras.nearby_predators),
                theme::RED,
            );
        }
    });

    let worries = derive_worries(levels, sick);
    ui.add_space(4.0);
    let _ = card(ui, theme::AMBER, "Worries", |ui| {
        if worries.is_empty() {
            chip_line(ui, &[("No pressing worries", theme::GREEN)]);
            theme::caption(ui, "All tracked needs are within a comfortable range.");
        } else {
            let chips: Vec<(String, Color32)> = worries
                .iter()
                .take(6)
                .map(|w| (w.label.to_string(), worry_color(w.severity)))
                .collect();
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                for (text, color) in &chips {
                    let _ = theme::badge(ui, text, *color);
                }
            });
            let worst = worries
                .first()
                .map(|w| w.label)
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
    let literacy = (0.40 + snap.education_level.clamp(0.0, 1.0) * 0.60).clamp(0.0, 1.0);
    ui.add_space(4.0);
    let _ = card(ui, theme::GOLD, "Education & Learning", |ui| {
        meter(
            ui,
            "Education",
            snap.education_level.clamp(0.0, 1.0),
            theme::GOLD,
            &format_percent(snap.education_level),
        );
        meter(ui, "Reading fluency", literacy, theme::BLUE, &format_percent(literacy));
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
        if let Some(goals) = extras.goals {
            theme::stat_row(
                ui,
                "Learning drive",
                &format_weight(goals[Goal::Learn.index()]),
                theme::CYAN,
            );
        }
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

    // Personality & traits -------------------------------------------------
    ui.add_space(4.0);
    let _ = card(ui, theme::VIOLET, "Character & Traits", |ui| {
        let curiosity_chip = extras
            .needs
            .map(|n| format!("Curious {}", format_percent(n.curiosity)));
        let mut chips: Vec<(&str, Color32)> = vec![
            (snap.personality.name(), theme::VIOLET),
            (snap.culture.name(), theme::CYAN),
        ];
        if let Some(aspiration) = extras.aspiration {
            chips.push((aspiration.name(), theme::GOLD));
        }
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
        if snap.has_tool {
            theme::stat_row(ui, "Craft", "Carries a personal tool", theme::TEAL);
        }
    });

    // Aspirations & goals --------------------------------------------------
    if let Some(goals) = extras.goals {
        ui.add_space(4.0);
        let _ = card(ui, theme::CYAN, "Aspirations & Goals", |ui| {
            if let Some(focus) = extras.focus_goal {
                chip_line(ui, &[(focus.name(), theme::CYAN)]);
            }
            for goal in Goal::ALL {
                let weight = goals[goal.index()].max(0.0);
                let focused = extras.focus_goal == Some(goal);
                meter(
                    ui,
                    goal.name(),
                    (weight / 2.60).clamp(0.0, 1.0),
                    if focused { theme::CYAN } else { theme::BLUE },
                    &format_weight(weight),
                );
            }
            if let Some(skills) = extras.role_affinity {
                ui.add_space(2.0);
                theme::subheading(ui, "Practised skills", theme::TEXT_DIM);
                for (i, role) in crate::sim::autonomy::ALL_ROLES.iter().enumerate() {
                    meter(
                        ui,
                        role.name(),
                        skills[i].clamp(0.0, 1.0),
                        theme::TEAL,
                        &format_percent(skills[i]),
                    );
                }
            }
        });
    }

    // Relationships & family ----------------------------------------------
    ui.add_space(4.0);
    let _ = card(ui, theme::TEAL, "Kin & Community", |ui| {
        match &extras.tribe_name {
            Some(name) => {
                theme::stat_row(
                    ui,
                    "Tribe",
                    &format!("{name} ({} members)", extras.tribe_members),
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
        if let Some((name, affinity)) = extras.bonds.first() {
            theme::stat_row(
                ui,
                &format!("Strongest bond · {name}"),
                &format_percent(*affinity),
                theme::VIOLET,
            );
        }
        for (name, affinity) in extras.bonds.iter().skip(1).take(2) {
            theme::stat_row(ui, &format!("Bond · {name}"), &format_percent(*affinity), theme::VIOLET);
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
        theme::stat_row(ui, "Role", snap.role.name(), theme::CYAN);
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
            &format_wealth(snap.wealth),
            theme::GOLD,
        );
        theme::stat_row(
            ui,
            "Carrying",
            &format!("{:.1} materials", snap.carried_mats),
            theme::TEXT_DIM,
        );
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
    });

    // Biography ------------------------------------------------------------
    ui.add_space(4.0);
    let _ = card(ui, theme::AMBER, "Life Chronicle", |ui| {
        let mut shown = 0usize;
        for entry in snap.bio.iter().rev().take(6) {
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
            snap.species.name(),
            species_diet(snap.species),
            species_habitat(snap.species)
        ),
        meta: format!(
            "Gen {} · {} · {:.1}, {:.1}",
            snap.generation,
            format_age(snap.age_days),
            snap.x,
            snap.y
        ),
        chips: vec![
            (snap.state.name().to_string(), state_color),
            (species_diet(snap.species).to_string(), theme::AMBER),
        ],
        accent: theme::GREEN,
        seed: snap.id ^ 0x51A7,
    };
    portrait_header(ui, &portrait, anim_time);

    ui.add_space(3.0);
    let _ = card(ui, theme::TEAL, "Vital Signs", |ui| {
        let energy = fraction(snap.energy, snap.max_energy);
        meter(
            ui,
            "Energy",
            energy,
            theme::GOLD,
            &format!("{:.0}/{:.0}", snap.energy, snap.max_energy),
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
        theme::stat_row(ui, "Age", &format_age(snap.age_days), theme::TEXT);
        theme::stat_row(
            ui,
            "Generation",
            &format!("{}", snap.generation),
            theme::TEXT_DIM,
        );
        theme::stat_row(ui, "State", snap.state.name(), state_color);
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
        theme::stat_row(ui, "Species", snap.species.name(), theme::TEXT);
        theme::stat_row(ui, "Diet", species_diet(snap.species), theme::AMBER);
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
            &format!("{:.1}, {:.1}", snap.x, snap.y),
            theme::TEXT_FAINT,
        );
        theme::stat_row(ui, "Behaviour", snap.state.name(), state_color);
        ui.add_space(1.0);
        theme::caption(ui, fauna_state_summary(snap.state));
    });

    ui.add_space(4.0);
    let _ = card(ui, theme::BLUE, "Company & Threats", |ui| {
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
    let worries = derive_fauna_worries(snap, extras);
    let _ = card(ui, theme::AMBER, "Worries", |ui| {
        if worries.is_empty() {
            chip_line(ui, &[("Content", theme::GREEN)]);
            theme::caption(ui, "Energy is healthy and no threat is within sight.");
        } else {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                for worry in worries.iter().take(5) {
                    let _ = theme::badge(ui, worry.label, worry_color(worry.severity));
                }
            });
        }
    });
}

fn species_common_name(species: crate::sim::fauna::Species) -> &'static str {
    species.common_name()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn calm() -> NeedLevels {
        NeedLevels {
            energy: 0.9,
            hunger: Some(0.1),
            social: 0.1,
            health: 0.95,
            safety: Some(0.05),
            morale: 0.9,
        }
    }

    #[test]
    fn need_labels_are_human_readable_and_unique() {
        let labels: Vec<&str> = NeedKind::ALL.iter().map(|k| k.label()).collect();
        assert_eq!(labels, vec!["Energy", "Food", "Social", "Health", "Safety", "Morale"]);
        let mut unique = labels.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), labels.len());
        assert!(labels.iter().all(|l| !l.is_empty()));
    }

    #[test]
    fn satisfied_needs_produce_no_worries() {
        assert!(derive_worries(calm(), false).is_empty());
    }

    #[test]
    fn worry_derivation_flags_lowest_needs() {
        let levels = NeedLevels {
            energy: 0.12,
            hunger: Some(0.85),
            social: 0.82,
            health: 0.25,
            safety: Some(0.78),
            morale: 0.15,
        };
        let worries = derive_worries(levels, true);
        let labels: Vec<&str> = worries.iter().map(|w| w.label).collect();
        for expected in [
            "Exhausted",
            "Starving",
            "Isolated",
            "Badly wounded",
            "In danger",
            "Despairing",
            "Sick",
        ] {
            assert!(labels.contains(&expected), "missing worry {expected} in {labels:?}");
        }
        // Sorted by severity, most urgent first.
        assert!(worries.windows(2).all(|w| w[0].severity >= w[1].severity));
    }

    #[test]
    fn worries_keep_only_the_worst_variant_per_need() {
        let levels = NeedLevels {
            energy: 0.20,
            hunger: Some(0.50),
            social: 0.55,
            health: 0.90,
            safety: Some(0.0),
            morale: 0.90,
        };
        let worries = derive_worries(levels, false);
        let energy: Vec<&Worry> = worries.iter().filter(|w| w.kind == NeedKind::Energy).collect();
        assert_eq!(energy.len(), 1);
        assert_eq!(energy[0].label, "Exhausted");
        let hunger: Vec<&Worry> = worries.iter().filter(|w| w.kind == NeedKind::Hunger).collect();
        assert_eq!(hunger.len(), 1);
        assert_eq!(hunger[0].label, "Hungry");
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
    }

    #[test]
    fn fauna_diet_and_habitat_use_species_flags() {
        use crate::sim::fauna::Species;
        assert_eq!(species_diet(Species::Deer), "Herbivore");
        assert_eq!(species_diet(Species::Boar), "Omnivore");
        assert_eq!(species_diet(Species::Wolf), "Predator");
        assert_eq!(species_habitat(Species::Eagle), "Aerial");
        assert_eq!(species_habitat(Species::Fish), "Aquatic");
        assert_eq!(species_habitat(Species::Bear), "Terrestrial");
    }
}
