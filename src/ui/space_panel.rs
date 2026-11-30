//! Space and colony management screen.
//!
//! The old SPACE tab was a read-only summary. This panel turns the existing
//! simulation state into a working console: every world in the solar system,
//! its landability, the current Hohmann departure window, per-body launch
//! readiness and the real blockers reported by
//! [`SpaceProgram::assess_launch`], plus the colonies, their stockpiles and
//! their supply horizon.
//!
//! Actions are delegated to the simulation instead of being re-implemented
//! here: missions call `launch_to`, resupply calls `launch_supply_run`,
//! abandonment calls `abandon_colony`, and research priority calls the
//! civilisation DAG's `set_player_research_target`. When an action cannot run,
//! the button is disabled and the exact first blocker is shown underneath.

use super::space_icons::{SpaceIcon, SpaceIconAtlas};
use super::theme;
use crate::sim::beings::BeingsWorld;
use crate::sim::civilization::{CivilizationSystem, Tribe};
use crate::sim::planetary_map::{
    LandingSite, SurfaceOverlay, SurfaceSummary, PLANETARY_TEX_H, PLANETARY_TEX_W,
};
use crate::sim::ships::{MissionFit, ModuleKind, ShipClass, ShipDesign};
use crate::sim::solar_system::BodyKind;
use crate::sim::space::{
    BodyEnvironment, BodyTerraform, ColonyStatus, LaunchAssessment, MissionKind, SpaceColony,
    TravelPlan,
};
use crate::sim::tech::TechId;
use crate::sim::Simulation;
use eframe::egui::{self, Color32, RichText};

/// Bodies worth listing: the Sun is not a destination and Earth is the origin.
/// Every terrestrial world, moon, gas giant and the belt is included.
pub fn is_destination_body(kind: BodyKind) -> bool {
    kind != BodyKind::Star
}

/// Human label for a body class, shared by the list and the detail header.
pub fn body_kind_label(kind: BodyKind) -> &'static str {
    match kind {
        BodyKind::Star => "Star",
        BodyKind::Terrestrial => "Planet",
        BodyKind::Moon => "Moon",
        BodyKind::GasGiant => "Gas giant",
        BodyKind::AsteroidBelt => "Asteroid belt",
    }
}

/// How a lander can physically reach a body. This mirrors
/// `CelestialBody::is_landable` / `supports_aerostat` / `supports_mining_outpost`
/// without needing a body borrow, which keeps it directly testable.
pub fn landability_for_kind(kind: BodyKind) -> &'static str {
    match kind {
        BodyKind::Star => "NO LANDING",
        BodyKind::Terrestrial | BodyKind::Moon => "LANDABLE",
        BodyKind::GasGiant => "CLOUD DECK",
        BodyKind::AsteroidBelt => "BELT ANCHORAGE",
    }
}

/// Availability of a management action. `Blocked` always carries the reason
/// shown to the player, so a disabled button is never a mystery.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActionState {
    Ready,
    Blocked(String),
}

impl ActionState {
    pub fn is_ready(&self) -> bool {
        matches!(self, ActionState::Ready)
    }

    pub fn reason(&self) -> Option<&str> {
        match self {
            ActionState::Ready => None,
            ActionState::Blocked(reason) => Some(reason.as_str()),
        }
    }

    fn blocked(reason: impl Into<String>) -> Self {
        ActionState::Blocked(reason.into())
    }
}

/// Departure-window line. Uses the plan's real phase angle, required angle,
/// wait and flight time; nothing is estimated here.
pub fn travel_window_label(plan: &TravelPlan) -> String {
    if plan.window_open {
        format!(
            "WINDOW OPEN · phase {:.0}° (need {:.0}°) · {:.0} d flight",
            plan.phase_angle_deg, plan.required_phase_deg, plan.duration_days
        )
    } else {
        format!(
            "WINDOW CLOSED · wait {:.0} d · phase {:.0}° (need {:.0}°) · {:.0} d flight",
            plan.wait_days, plan.phase_angle_deg, plan.required_phase_deg, plan.duration_days
        )
    }
}

/// Readiness headline including the first concrete blocker.
pub fn readiness_line(can_launch: bool, blockers: &[String]) -> String {
    if can_launch {
        "LAUNCH READY".to_string()
    } else {
        let first = blockers
            .first()
            .cloned()
            .unwrap_or_else(|| "launch prerequisites not met".to_string());
        format!("LAUNCH BLOCKED · {first}")
    }
}

/// Compact colony stock read-out used by the colony card. Every figure is a
/// real stock; `supplies` is the sum of the first three.
pub fn colony_stock_line(colony: &SpaceColony) -> String {
    format!(
        "O2 {:.0} · water {:.0} · food {:.0} · fuel {:.0} · parts {:.0}",
        colony.oxygen, colony.water, colony.food, colony.fuel, colony.parts
    )
}

/// Visible shortage line. Empty when every stock is above the epsilon.
pub fn colony_shortage_line(colony: &SpaceColony) -> Option<String> {
    let shortages = colony.shortages();
    if shortages.is_empty() {
        None
    } else {
        Some(format!("SHORTAGE: {}", shortages.join(", ")))
    }
}

/// Inbound resupply line. `None` means the player must dispatch a ship.
pub fn resupply_eta_line(days: Option<f64>) -> String {
    match days {
        Some(d) if d <= 0.5 => "Resupply: arriving now".to_string(),
        Some(d) => format!("Resupply: inbound, {:.0} d", d),
        None => "Resupply: none inbound".to_string(),
    }
}

/// One surveyed landing site, including the quality that drives risk and yield.
pub fn site_survey_line(site: &LandingSite) -> String {
    format!(
        "{} · {} · quality {:.0}% · hazard {:.0}% · richness {:.0}%",
        site.name,
        site.site_type.name(),
        site.quality * 100.0,
        site.hazard * 100.0,
        site.resource_richness * 100.0
    )
}

/// Per-body hazard read-out. Uses the map's measured coverage when a surface
/// map exists and falls back to the deterministic environment profile.
pub fn hazard_profile_line(env: &BodyEnvironment, summary: Option<&SurfaceSummary>) -> String {
    if let Some(summary) = summary {
        let hazards = summary
            .hazards
            .iter()
            .take(3)
            .map(|h| format!("{} {:.0}%", h.kind.name(), h.coverage * 100.0))
            .collect::<Vec<_>>()
            .join(" · ");
        if !hazards.is_empty() {
            return format!("{} · mean risk {:.0}%", hazards, env.hazard_risk * 100.0);
        }
    }
    let hazards = env
        .dominant_hazards
        .iter()
        .take(3)
        .map(|h| h.name())
        .collect::<Vec<_>>()
        .join(" · ");
    format!("{} · mean risk {:.0}%", hazards, env.hazard_risk * 100.0)
}

/// Supply horizon plus the real per-day consumption rate.
pub fn supply_horizon_line(days: f32, per_day: f32) -> String {
    format!("{days:.0} d · {per_day:.1}/day")
}

/// Current terraforming stage and measured completion.
pub fn terraform_stage_line(state: &BodyTerraform) -> String {
    format!(
        "{} · {:.0}% complete",
        state.stage().name(),
        state.progress() * 100.0
    )
}

/// The four measured stage values behind the stage label.
pub fn terraform_components_line(state: &BodyTerraform) -> String {
    format!(
        "Atmosphere {:.0}% · warming {:.0}% · water {:.0}% · biomass {:.0}%",
        state.atmosphere * 100.0,
        state.temperature * 100.0,
        state.water * 100.0,
        state.biomass * 100.0
    )
}

/// Next physical gate the process still has to clear.
pub fn terraform_threshold_line(state: &BodyTerraform) -> String {
    format!("Next threshold: {}", state.next_threshold())
}

/// Real inputs currently feeding the process.
pub fn terraform_inputs_line(state: &BodyTerraform, fuel: f32, industry: f32) -> String {
    format!(
        "Volatiles {:.1} · fuel {:.0} · industry {:.0}%",
        state.volatiles,
        fuel.max(0.0),
        industry.clamp(0.0, 1.0) * 100.0
    )
}

/// Per-year trend of the measured stages plus the derived side effects.
pub fn terraform_trend_line(state: &BodyTerraform) -> String {
    let active = state.trend_atmosphere.abs() > 1e-4
        || state.trend_temperature.abs() > 1e-4
        || state.trend_water.abs() > 1e-4
        || state.trend_biomass.abs() > 1e-4;
    let dust = format!(
        "dust {:.0}% · radiation {:.0}%",
        state.dust * 100.0,
        state.radiation * 100.0
    );
    if active {
        format!(
            "Atm {:+.1}%/yr · warm {:+.1}%/yr · water {:+.1}%/yr · bio {:+.1}%/yr · {dust}",
            state.trend_atmosphere * 100.0,
            state.trend_temperature * 100.0,
            state.trend_water * 100.0,
            state.trend_biomass * 100.0
        )
    } else {
        format!("Stalled: no working facilities or inputs · {dust}")
    }
}

/// Mission package summary. All values come from the planned `TravelPlan`.
pub fn mission_cargo_line(plan: &TravelPlan) -> String {
    format!(
        "fuel {:.0} · supplies {:.0} · equipment {:.0} · {:.0} t",
        plan.fuel_units, plan.supply_units, plan.equipment_units, plan.launch_mass_tons
    )
}

/// Whether a mission to this body can be planned and launched now.
pub fn launch_action(can_host_colony: bool, assessment: Option<&LaunchAssessment>) -> ActionState {
    if !can_host_colony {
        return ActionState::blocked("this body cannot host a colony");
    }
    let Some(assessment) = assessment else {
        return ActionState::blocked("no village can crew a mission yet");
    };
    if assessment.plan.is_none() {
        return ActionState::blocked(
            assessment
                .blockers
                .first()
                .cloned()
                .unwrap_or_else(|| "no surveyed landing surface".to_string()),
        );
    }
    if !assessment.can_launch {
        return ActionState::blocked(
            assessment
                .blockers
                .first()
                .cloned()
                .unwrap_or_else(|| "launch requirements unmet".to_string()),
        );
    }
    ActionState::Ready
}

/// Whether a colony can receive a supplies flight. An abandoned site may be
/// reopened by a supply run, so status alone is not a blocker.
pub fn supply_action(assessment: Option<&LaunchAssessment>) -> ActionState {
    let Some(assessment) = assessment else {
        return ActionState::blocked("no village can crew a supply run yet");
    };
    if !assessment.can_launch {
        return ActionState::blocked(
            assessment
                .blockers
                .first()
                .cloned()
                .unwrap_or_else(|| "supply flight requirements unmet".to_string()),
        );
    }
    ActionState::Ready
}

/// Abandoning an already abandoned site is meaningless.
pub fn abandon_action(status: ColonyStatus) -> ActionState {
    if status.is_active() {
        ActionState::Ready
    } else {
        ActionState::blocked("colony is already abandoned")
    }
}

/// Research priority availability from the real DAG gate.
pub fn research_action(complete: bool, can_target: bool, missing: &str) -> ActionState {
    if complete {
        ActionState::blocked("technology already complete")
    } else if !can_target {
        ActionState::blocked(if missing.is_empty() {
            "prerequisites or era gate unmet".to_string()
        } else {
            missing.to_string()
        })
    } else {
        ActionState::Ready
    }
}

#[derive(Clone)]
pub struct SpacePanelState {
    pub selected_body: Option<usize>,
    pub planned_body: Option<usize>,
    pub crew: usize,
    pub notice: Option<String>,
    pub notice_error: bool,
    /// Selected map overlay for the inline body preview.
    pub preview_overlay: SurfaceOverlay,
    preview_key: Option<(usize, SurfaceOverlay, i32)>,
    preview_texture: Option<egui::TextureHandle>,
    /// Shipyard draft: class, modules and the selected built blueprint.
    pub design_class: ShipClass,
    pub draft_modules: Vec<ModuleKind>,
    pub selected_design: Option<u64>,
}

impl Default for SpacePanelState {
    fn default() -> Self {
        Self {
            selected_body: None,
            planned_body: None,
            crew: 12,
            notice: None,
            notice_error: false,
            preview_overlay: SurfaceOverlay::Terrain,
            preview_key: None,
            preview_texture: None,
            design_class: ShipClass::Crew,
            draft_modules: ShipClass::Crew.standard_modules(),
            selected_design: None,
        }
    }
}

struct BodySummary {
    idx: usize,
    name: &'static str,
    kind: BodyKind,
    habitability: f32,
    gravity_g: f32,
    mean_temp_c: f32,
    can_host_colony: bool,
    colony_count: usize,
}

struct ColonyRow {
    colony: SpaceColony,
    body_name: &'static str,
    supply_state: ActionState,
    abandon_state: ActionState,
}

struct ResearchRow {
    id: TechId,
    complete: bool,
    active: bool,
    can_target: bool,
    missing: String,
}

enum PendingAction {
    Launch { body: usize },
    Supply { colony_id: u32 },
    Abandon { colony_id: u32 },
    Research(TechId),
    SaveDesign { class: ShipClass, modules: Vec<ModuleKind> },
    BuildShip { design_id: u64 },
}

/// Legend rows for the inline surface preview. Every row is measured from the
/// selected body's real generated map; nothing is hard-coded per body.
fn overlay_legend(
    overlay: SurfaceOverlay,
    summary: Option<&SurfaceSummary>,
) -> Vec<(Color32, String)> {
    let mut rows = Vec::new();
    match overlay {
        SurfaceOverlay::Terrain => {
            rows.push((theme::TEXT_DIM, "Bright = high ground".to_string()));
            rows.push((theme::TEXT_FAINT, "Dark = basins and mare".to_string()));
            rows.push((Color32::from_rgb(150, 214, 244), "Pale blue = ice".to_string()));
            if let Some(summary) = summary {
                rows.push((
                    theme::CYAN,
                    format!("Water/ice coverage {:.0}%", summary.water_coverage * 100.0),
                ));
            }
        }
        SurfaceOverlay::Biome => {
            if let Some(summary) = summary {
                for biome in summary.biomes.iter().take(5) {
                    let c = biome.kind.color();
                    rows.push((
                        Color32::from_rgb(c[0], c[1], c[2]),
                        format!("{} {:.0}%", biome.kind.name(), biome.coverage * 100.0),
                    ));
                }
            }
        }
        SurfaceOverlay::Resources => {
            if let Some(summary) = summary {
                for r in summary.resources.iter().take(5) {
                    let c = r.kind.color();
                    rows.push((
                        Color32::from_rgb(c[0], c[1], c[2]),
                        format!(
                            "{} · {:.0}% avg · {} tiles",
                            r.kind.name(),
                            r.avg_richness * 100.0,
                            r.tiles
                        ),
                    ));
                }
            }
        }
        SurfaceOverlay::Hazards => {
            if let Some(summary) = summary {
                for h in summary.hazards.iter().take(5) {
                    let c = h.kind.color();
                    rows.push((
                        Color32::from_rgb(c[0], c[1], c[2]),
                        format!(
                            "{} · {:.0}% of surface",
                            h.kind.name(),
                            h.coverage * 100.0
                        ),
                    ));
                }
            }
        }
        SurfaceOverlay::Habitability => {
            rows.push((theme::GREEN, "Green = survivable ground".to_string()));
            rows.push((Color32::from_rgb(56, 154, 84), "Dark = marginal".to_string()));
            if let Some(summary) = summary {
                rows.push((
                    theme::CYAN,
                    format!(
                        "Mean habitability {:.0}%",
                        summary.mean_habitability * 100.0
                    ),
                ));
            }
        }
    }
    rows
}

/// Draw the full space and colony management screen.
pub fn show(
    ui: &mut egui::Ui,
    sim: &mut Simulation,
    state: &mut SpacePanelState,
    selected_tribe_id: Option<u32>,
) {
    let icons = SpaceIconAtlas::get(ui.ctx());
    let focus_idx = focus_tribe_index(&sim.civ, selected_tribe_id);
    let focus_name = focus_idx
        .map(|idx| sim.civ.tribes[idx].name.clone())
        .unwrap_or_else(|| "No village".to_string());
    let literacy = focus_idx
        .map(|idx| tribe_literacy(&sim.beings, sim.civ.tribes[idx].id))
        .unwrap_or(0.15);

    let bodies: Vec<BodySummary> = sim
        .solar
        .bodies
        .iter()
        .enumerate()
        .filter(|(_, b)| is_destination_body(b.kind))
        .map(|(idx, b)| BodySummary {
            idx,
            name: b.name,
            kind: b.kind,
            habitability: b.habitability,
            gravity_g: b.gravity_g,
            mean_temp_c: b.mean_temp_c,
            can_host_colony: b.can_host_colony(),
            colony_count: sim
                .space
                .colonies
                .iter()
                .filter(|c| c.body_idx == idx)
                .count(),
        })
        .collect();

    // Pick a sensible default once, then keep the player's selection.
    let selected_valid = state
        .selected_body
        .map(|idx| bodies.iter().any(|b| b.idx == idx))
        .unwrap_or(false);
    if !selected_valid {
        let earth = sim.solar.earth_index;
        state.selected_body = bodies
            .iter()
            .find(|b| b.idx != earth && b.can_host_colony && b.colony_count > 0)
            .or_else(|| bodies.iter().find(|b| b.idx != earth && b.can_host_colony))
            .map(|b| b.idx)
            .or_else(|| bodies.first().map(|b| b.idx));
        state.planned_body = None;
    }

    let selected_idx = state.selected_body;
    let selected = selected_idx.and_then(|idx| bodies.iter().find(|b| b.idx == idx));
    let focus_tribe = focus_idx.map(|idx| &sim.civ.tribes[idx]);
    let selected_env = selected_idx.and_then(|idx| sim.space.body_environment(idx));
    let selected_summary = selected_idx.and_then(|idx| sim.space.body_surface_summary(idx));
    let selected_sites: Vec<LandingSite> = selected_idx
        .map(|idx| sim.space.landing_sites(idx).to_vec())
        .unwrap_or_default();
    let selected_colonies: Vec<SpaceColony> = selected_idx
        .map(|idx| {
            sim.space
                .colonies
                .iter()
                .filter(|c| c.body_idx == idx)
                .cloned()
                .collect()
        })
        .unwrap_or_default();

    // Inline preview map. Rebuilt only when the body, overlay or terraforming
    // level changes; the generated tile layer itself is never regenerated.
    let preview_tex = if let Some(idx) = selected_idx {
        let terra = sim.space.body_terraforming(idx);
        let key = (idx, state.preview_overlay, (terra * 1000.0).round() as i32);
        if state.preview_key != Some(key) {
            if let Some(map) = sim.space.surface_map(idx) {
                let rgba = map.render_overlay(state.preview_overlay, terra);
                let img = egui::ColorImage::from_rgba_unmultiplied(
                    [PLANETARY_TEX_W, PLANETARY_TEX_H],
                    &rgba,
                );
                state.preview_texture = Some(ui.ctx().load_texture(
                    format!("space_preview_{idx}"),
                    img,
                    egui::TextureOptions::NEAREST,
                ));
                state.preview_key = Some(key);
            }
        }
        state.preview_texture.clone()
    } else {
        None
    };

    let plan = selected_idx.and_then(|idx| {
        focus_tribe.and_then(|_| sim.space.travel_plan(&sim.solar, idx, state.crew))
    });
    let assessment = match (selected_idx, focus_tribe) {
        (Some(idx), Some(tribe)) => {
            Some(sim.space.assess_launch(&sim.solar, tribe, idx, state.crew))
        }
        _ => None,
    };

    let mut colonies: Vec<ColonyRow> = Vec::with_capacity(sim.space.colonies.len());
    for colony in sim.space.colonies.iter().cloned() {
        let body_name = sim
            .solar
            .bodies
            .get(colony.body_idx)
            .map(|b| b.name)
            .unwrap_or("Unknown");
        let colony_assessment = focus_tribe.map(|tribe| {
            sim.space.assess_launch_for(
                &sim.solar,
                tribe,
                colony.body_idx,
                state.crew.max(2),
                MissionKind::SupplyRun,
            )
        });
        colonies.push(ColonyRow {
            supply_state: supply_action(colony_assessment.as_ref()),
            abandon_state: abandon_action(colony.status),
            colony,
            body_name,
        });
    }

    let research = focus_tribe.map(|tribe| {
        let ctx = tribe.tech_context(literacy);
        [
            TechId::LaunchInfrastructure,
            TechId::Rocketry,
            TechId::Aerospace,
        ]
        .into_iter()
        .map(|id| {
            let complete = tribe.tech.is_complete(id);
            let can_target = !complete && tribe.tech.can_target(id, &ctx);
            let missing = if complete || can_target {
                String::new()
            } else {
                tribe
                    .tech
                    .missing(id, &ctx)
                    .iter()
                    .take(2)
                    .map(|r| r.describe())
                    .collect::<Vec<_>>()
                    .join("; ")
            };
            ResearchRow {
                id,
                complete,
                active: tribe.tech.research_target() == Some(id),
                can_target,
                missing,
            }
        })
        .collect::<Vec<_>>()
    });

    // ------------------------------------------------------------------
    // Shipyard state. Blueprints and hulls are per-village, so they are
    // filtered to the command village rather than shown globally.
    // ------------------------------------------------------------------
    let yard_designs: Vec<ShipDesign> = focus_tribe
        .map(|tribe| {
            sim.space
                .yard
                .designs
                .iter()
                .filter(|d| d.tribe == tribe.name)
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    if let Some(sel) = state.selected_design {
        if !yard_designs.iter().any(|d| d.id == sel) {
            state.selected_design = None;
        }
    }
    if state.selected_design.is_none() {
        state.selected_design = yard_designs.first().map(|d| d.id);
    }
    let draft = ShipDesign::new(
        0,
        "Draft",
        state.design_class,
        state.draft_modules.clone(),
        focus_name.clone(),
        sim.space.current_year,
    );
    let draft_stats = draft.stats();
    let draft_error = draft.validate().err();
    let build_orders: Vec<(u64, String, f32, f32, String)> = focus_tribe
        .map(|tribe| {
            sim.space
                .yard
                .orders
                .iter()
                .filter(|o| o.tribe == tribe.name)
                .map(|o| {
                    let name = sim
                        .space
                        .yard
                        .design(o.design_id)
                        .map(|d| d.name.clone())
                        .unwrap_or_else(|| "Unknown".to_string());
                    (o.id, name, o.progress(), o.remaining_days, o.tribe.clone())
                })
                .collect()
        })
        .unwrap_or_default();
    let ready_hulls = focus_tribe
        .map(|tribe| sim.space.ready_hull_count(&tribe.name))
        .unwrap_or(0);
    let selected_design = state
        .selected_design
        .and_then(|id| sim.space.yard.design(id).cloned());
    let selected_stats = selected_design.as_ref().map(|d| d.stats());

    let selected_kind = selected_idx.and_then(|idx| {
        sim.solar
            .bodies
            .get(idx)
            .map(crate::sim::space::MissionKind::for_body)
    });
    let ship_fit: Option<MissionFit> = match (selected_idx, state.selected_design, selected_kind) {
        (Some(idx), Some(did), Some(kind)) => {
            sim.space
                .design_fit_for(&sim.solar, idx, state.crew, kind, did)
        }
        _ => None,
    };
    let selected_ready_hulls = match (state.selected_design, focus_tribe) {
        (Some(design_id), Some(tribe)) => sim
            .space
            .yard
            .ready_hulls_for(&tribe.name, design_id)
            .count(),
        _ => 0,
    };

    let mut pending: Option<PendingAction> = None;

    // ------------------------------------------------------------------
    // Campaign summary
    // ------------------------------------------------------------------
    theme::section_card(ui, "Space Program", theme::BLUE, |ui| {
        ui.horizontal_wrapped(|ui| {
            theme::badge(
                ui,
                &format!("{} LAUNCHES", sim.space.total_launches),
                theme::GOLD,
            );
            theme::badge(
                ui,
                &format!("{} COLONIES", sim.space.colonies.len()),
                theme::CYAN,
            );
            theme::badge(
                ui,
                &format!("{} OFF-WORLD", sim.space.total_space_population()),
                theme::GREEN,
            );
            theme::badge(
                ui,
                &format!("{} IN TRANSIT", sim.space.ships_in_transit.len()),
                theme::VIOLET,
            );
        });
        ui.add_space(4.0);
        theme::stat_row(ui, "Command village", &focus_name, theme::TEXT);
        ui.label(
            RichText::new(
                "A mission is crewed by the selected or largest village. \
                 Every number below comes from the live simulation.",
            )
            .size(10.2)
            .color(theme::TEXT_FAINT),
        );
    });

    // ------------------------------------------------------------------
    // Research priority
    // ------------------------------------------------------------------
    theme::section_card(
        ui,
        "Launch Research Priority",
        theme::VIOLET,
        |ui| match &research {
            None => {
                theme::caption(ui, "No village exists to receive a research order.");
            }
            Some(rows) => {
                for row in rows {
                    let state_now = research_action(row.complete, row.can_target, &row.missing);
                    ui.horizontal_wrapped(|ui| {
                        let color = if row.complete {
                            theme::GREEN
                        } else if row.active {
                            theme::CYAN
                        } else if row.can_target {
                            theme::AMBER
                        } else {
                            theme::TEXT_FAINT
                        };
                        let status = if row.complete {
                            "COMPLETE"
                        } else if row.active {
                            "PRIORITY"
                        } else if row.can_target {
                            "AVAILABLE"
                        } else {
                            "LOCKED"
                        };
                        ui.label(
                            RichText::new(format!("{} · {}", row.id.name(), status))
                                .size(11.0)
                                .color(color),
                        );
                        if !row.complete {
                            let clicked = ui
                                .add_enabled_ui(state_now.is_ready(), |ui| {
                                    theme::action_button(ui, "Prioritise", theme::VIOLET).clicked()
                                })
                                .inner;
                            if clicked {
                                pending = Some(PendingAction::Research(row.id));
                            }
                        }
                    });
                    if let Some(reason) = state_now.reason() {
                        theme::caption(ui, reason);
                    }
                }
                ui.add_space(2.0);
                theme::caption(
                    ui,
                    "Priority orders only steer the existing technology DAG; \
                     they never grant a technology.",
                );
            }
        },
    );

    // ------------------------------------------------------------------
    // Shipyard: blueprints, modules, stats and the build queue
    // ------------------------------------------------------------------
    theme::section_card(ui, "Shipyard", theme::CYAN, |ui| {
        let Some(tribe) = focus_tribe else {
            theme::caption(ui, "No village can operate a shipyard.");
            return;
        };
        theme::content_heading(ui, "Design a hull");
        ui.horizontal_wrapped(|ui| {
            for class in ShipClass::ALL {
                if ui
                    .selectable_label(
                        state.design_class == class,
                        RichText::new(class.name()).size(10.6),
                    )
                    .on_hover_text(class.role())
                    .clicked()
                {
                    state.design_class = class;
                    state.draft_modules = class.standard_modules();
                }
            }
        });
        theme::caption(
            ui,
            format!(
                "{} · {} of {} slots used",
                state.design_class.role(),
                state.draft_modules.len(),
                state.design_class.slots()
            ),
        );
        ui.horizontal_wrapped(|ui| {
            for kind in ModuleKind::ALL {
                let count = state
                    .draft_modules
                    .iter()
                    .filter(|m| **m == kind)
                    .count();
                let active = count > 0;
                let label = format!("{} {}", kind.short(), count);
                if ui.selectable_label(active, RichText::new(label).size(10.0)).clicked() {
                    if let Some(pos) = state.draft_modules.iter().position(|m| *m == kind) {
                        state.draft_modules.remove(pos);
                    } else if state.draft_modules.len() < state.design_class.slots() {
                        state.draft_modules.push(kind);
                    }
                }
            }
        });

        theme::stat_row(
            ui,
            "Mass dry / wet",
            &format!(
                "{:.1} t / {:.1} t",
                draft_stats.dry_mass_t, draft_stats.wet_mass_t
            ),
            theme::TEXT_DIM,
        );
        theme::stat_row(
            ui,
            "Delta-v",
            &format!(
                "{:.1} km/s · {} engines · {} tanks",
                draft_stats.delta_v_kms, draft_stats.engine_count, draft_stats.fuel_modules
            ),
            theme::GREEN,
        );
        theme::stat_row(
            ui,
            "Crew / cargo",
            &format!(
                "{} berths · {:.1} t cargo · {:.0} supplies",
                draft_stats.crew_capacity, draft_stats.cargo_t, draft_stats.life_support_units
            ),
            theme::TEXT_DIM,
        );
        theme::stat_row(
            ui,
            "Build / upkeep",
            &format!(
                "{:.0} materials · {:.0} d · {:.3}/day",
                draft_stats.construction_materials,
                draft_stats.construction_days,
                draft_stats.maintenance_per_day
            ),
            theme::AMBER,
        );
        theme::stat_row(
            ui,
            "Recovery",
            if draft_stats.reusable {
                "reusable hull (heat shield + two engines)"
            } else {
                "expendable hull"
            },
            if draft_stats.reusable {
                theme::GREEN
            } else {
                theme::TEXT_FAINT
            },
        );
        if let Some(err) = &draft_error {
            ui.add(
                egui::Label::new(RichText::new(format!("✖ {err}")).size(10.2).color(theme::RED))
                    .wrap(),
            );
        }
        ui.add_space(3.0);
        let save_state = if draft_error.is_none() {
            ActionState::Ready
        } else {
            ActionState::blocked(draft_error.clone().unwrap_or_default())
        };
        if ui
            .add_enabled_ui(save_state.is_ready(), |ui| {
                theme::action_button(ui, "Save blueprint", theme::CYAN).clicked()
            })
            .inner
        {
            pending = Some(PendingAction::SaveDesign {
                class: state.design_class,
                modules: state.draft_modules.clone(),
            });
        }

        ui.add_space(5.0);
        theme::hairline(ui);
        theme::content_heading(ui, "Blueprints and build queue");
        if yard_designs.is_empty() {
            theme::caption(ui, "No blueprint saved yet. Design one above.");
        }
        for design in &yard_designs {
            let stats = design.stats();
            let selected_here = state.selected_design == Some(design.id);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .selectable_label(
                        selected_here,
                        RichText::new(format!(
                            "{} · {} · {:.1} km/s · {:.0} mat",
                            design.name,
                            design.class.name(),
                            stats.delta_v_kms,
                            stats.construction_materials
                        ))
                        .size(10.4),
                    )
                    .clicked()
                {
                    state.selected_design = Some(design.id);
                }
                let can_build = stats.construction_materials <= tribe.materials_available();
                if ui
                    .add_enabled_ui(can_build, |ui| {
                        theme::action_button(ui, "Build", theme::GREEN).clicked()
                    })
                    .inner
                {
                    pending = Some(PendingAction::BuildShip {
                        design_id: design.id,
                    });
                }
            });
            theme::caption(
                ui,
                &format!(
                    "{} modules · {:.0} d build · {}",
                    design.modules.len(),
                    stats.construction_days,
                    if stats.reusable { "reusable" } else { "expendable" }
                ),
            );
        }
        if let Some(stats) = selected_stats {
            if let Some(design) = &selected_design {
                theme::stat_row(
                    ui,
                    "Selected",
                    &format!(
                        "{} · {} ready hull{} · {:.0} mat",
                        design.name,
                        selected_ready_hulls,
                        if selected_ready_hulls == 1 { "" } else { "s" },
                        stats.construction_materials
                    ),
                    theme::CYAN,
                );
            }
        }
        if !build_orders.is_empty() {
            for (_, name, progress, remaining, _) in &build_orders {
                theme::stat_row(
                    ui,
                    "Building",
                    &format!(
                        "{} · {:.0}% · {:.0} d left",
                        name,
                        progress * 100.0,
                        remaining
                    ),
                    theme::AMBER,
                );
            }
        } else if ready_hulls > 0 {
            theme::caption(ui, &format!("{ready_hulls} hull(s) ready for launch."));
        }
        theme::caption(
            ui,
            "Construction pays the full module cost up front. Only a finished hull can launch.",
        );
    });

    // ------------------------------------------------------------------
    // Bodies
    // ------------------------------------------------------------------
    theme::section_card(ui, "Solar Bodies", theme::GOLD, |ui| {
        for body in &bodies {
            let selected_here = state.selected_body == Some(body.idx);
            ui.horizontal_top(|ui| {
                icons.show(ui, SpaceIcon::for_body_kind(body.kind), 16.0);
                ui.vertical(|ui| {
                    let label =
                        format!("{}  ·  {}", body.name, body_kind_label(body.kind));
                    let resp = ui.selectable_value(
                        &mut state.selected_body,
                        Some(body.idx),
                        RichText::new(label).size(11.2),
                    );
                    if resp.clicked() {
                        state.planned_body = None;
                    }
                    theme::caption(
                        ui,
                        format!(
                            "{} · hab {:.0}% · {:.2} g · {:.0} °C · {} colon{}",
                            landability_for_kind(body.kind),
                            body.habitability * 100.0,
                            body.gravity_g,
                            body.mean_temp_c,
                            body.colony_count,
                            if body.colony_count == 1 { "y" } else { "ies" }
                        ),
                    );
                });
            });
            if selected_here {
                ui.add_space(2.0);
            }
        }
    });

    // ------------------------------------------------------------------
    // Selected body detail: travel window, readiness, mission actions
    // ------------------------------------------------------------------
    if let Some(body) = selected {
        theme::content_heading_accent(
            ui,
            &format!("{} · {}", body.name, body_kind_label(body.kind)),
            theme::CYAN,
        );
        ui.horizontal_wrapped(|ui| {
            icons.show(ui, SpaceIcon::for_body_kind(body.kind), 18.0);
            theme::badge(
                ui,
                landability_for_kind(body.kind),
                landability_color(body.kind),
            );
            if body.colony_count > 0 {
                theme::badge(ui, &format!("{} COLONIES", body.colony_count), theme::GREEN);
            }
        });
        ui.add_space(3.0);

        if preview_tex.is_some() {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Map").size(10.2).color(theme::TEXT_DIM));
                for overlay in SurfaceOverlay::ALL {
                    ui.selectable_value(
                        &mut state.preview_overlay,
                        overlay,
                        RichText::new(overlay.name()).size(10.0),
                    );
                }
            });
            if let Some(tex) = &preview_tex {
                let width = ui.available_width().clamp(220.0, 360.0);
                ui.add(egui::Image::new((
                    tex.id(),
                    egui::vec2(width, width * 0.5),
                )));
            }
            if let Some(summary) = selected_summary {
                theme::caption(
                    ui,
                    &format!(
                        "{} · mean hazard {:.0}% · mean habitability {:.0}% · water/ice {:.0}%",
                        summary.class.name(),
                        summary.mean_hazard * 100.0,
                        summary.mean_habitability * 100.0,
                        summary.water_coverage * 100.0
                    ),
                );
            }
            for (color, text) in overlay_legend(state.preview_overlay, selected_summary) {
                ui.label(RichText::new(text).size(9.8).color(color));
            }
        }

        if let Some(env) = &selected_env {
            theme::stat_row(
                ui,
                "Surface hazards",
                &hazard_profile_line(env, selected_summary),
                theme::RED,
            );
            if !selected_sites.is_empty() {
                theme::stat_row(
                    ui,
                    "Landing survey",
                    &format!(
                        "{} sites · best quality {:.0}%",
                        selected_sites.len(),
                        env.best_site_quality * 100.0
                    ),
                    theme::CYAN,
                );
                for site in &selected_sites {
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!(
                                "{} · ({}, {})",
                                site_survey_line(site),
                                site.x,
                                site.y
                            ))
                            .size(10.0)
                            .color(theme::TEXT_DIM),
                        )
                        .wrap(),
                    );
                }
            } else {
                theme::caption(ui, "No surveyed landing sites are exposed on this body.");
            }
            if !selected_colonies.is_empty() {
                ui.add_space(3.0);
                theme::content_heading(ui, "Colony Logistics");
                for colony in &selected_colonies {
                    theme::stat_row(ui, &colony.name, &colony_stock_line(colony), theme::AMBER);
                    if let Some(shortage) = colony_shortage_line(colony) {
                        ui.add(
                            egui::Label::new(
                                RichText::new(shortage).size(10.2).color(theme::RED),
                            )
                            .wrap(),
                        );
                    }
                    theme::caption(
                        ui,
                        &resupply_eta_line(sim.space.inbound_resupply_days(colony.id)),
                    );
                }
            }
        }

        if let Some(tf) = selected_idx.and_then(|idx| sim.space.terraform_state(idx)) {
            ui.add_space(3.0);
            theme::content_heading(ui, "Terraforming");
            theme::stat_row(ui, "Stage", &terraform_stage_line(tf), theme::TEAL);
            theme::stat_row(ui, "Measured stages", &terraform_components_line(tf), theme::GREEN);
            theme::stat_row(ui, "Threshold", &terraform_threshold_line(tf), theme::CYAN);
            let active_colonies: Vec<&SpaceColony> = selected_colonies
                .iter()
                .filter(|c| c.status.is_active() && c.population > 0.0)
                .collect();
            let body_fuel: f32 = active_colonies.iter().map(|c| c.fuel).sum();
            let body_industry = active_colonies
                .iter()
                .map(|c| c.industry)
                .fold(0.0_f32, f32::max);
            theme::stat_row(
                ui,
                "Inputs",
                &terraform_inputs_line(tf, body_fuel, body_industry),
                theme::AMBER,
            );
            theme::stat_row(ui, "Trend", &terraform_trend_line(tf), theme::GOLD);
            if active_colonies.is_empty() {
                theme::caption(
                    ui,
                    "No working colony on this body: the process cannot advance.",
                );
            }
        }

        if body.idx == sim.solar.earth_index {
            theme::caption(ui, "Earth is the origin of every expedition.");
        } else if !body.can_host_colony {
            theme::caption(ui, "This body cannot host a permanent settlement.");
        } else {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Crew").size(10.4).color(theme::TEXT_DIM));
                ui.add(
                    egui::DragValue::new(&mut state.crew)
                        .range(2..=60)
                        .speed(1.0),
                );
                theme::caption(ui, "crew per mission");
            });

            match &plan {
                Some(plan) => {
                    let window_color = if plan.window_open {
                        theme::GREEN
                    } else {
                        theme::AMBER
                    };
                    ui.add(
                        egui::Label::new(
                            RichText::new(travel_window_label(plan))
                                .size(11.0)
                                .color(window_color),
                        )
                        .wrap(),
                    );
                    theme::stat_row(
                        ui,
                        "Distance / transfer",
                        &format!(
                            "{:.2} AU · {:.0} d flight · {:.0} d total",
                            plan.distance_au,
                            plan.duration_days,
                            plan.total_days()
                        ),
                        theme::TEXT_DIM,
                    );
                    theme::stat_row(
                        ui,
                        "Delta-v / mass",
                        &format!(
                            "{:.1} km/s · {:.0} t",
                            plan.delta_v_kms, plan.launch_mass_tons
                        ),
                        theme::TEXT_DIM,
                    );
                    theme::stat_row(
                        ui,
                        "Cargo need",
                        &format!(
                            "fuel {:.0} · supplies {:.0} · equipment {:.0}",
                            plan.fuel_units, plan.supply_units, plan.equipment_units
                        ),
                        theme::AMBER,
                    );
                    theme::stat_row(
                        ui,
                        "Risk / site",
                        &format!(
                            "{:.0}% · landing site {}",
                            plan.risk * 100.0,
                            plan.landing_site + 1
                        ),
                        theme::RED,
                    );
                }
                None => {
                    theme::caption(
                        ui,
                        "No travel plan: the destination has no surveyed landing surface yet.",
                    );
                }
            }

            ui.add_space(4.0);
            if let Some(fit) = &ship_fit {
                let (label, color) = if fit.ready {
                    ("HULL FIT", theme::GREEN)
                } else {
                    ("HULL UNFIT", theme::RED)
                };
                ui.add(
                    egui::Label::new(RichText::new(label).size(10.8).color(color)).wrap(),
                );
                theme::stat_row(
                    ui,
                    "Delta-v margin",
                    &format!(
                        "{:.1} / {:.1} km/s · margin {:.1}",
                        fit.available_delta_v_kms,
                        fit.required_delta_v_kms,
                        fit.delta_v_margin
                    ),
                    if fit.delta_v_margin >= 0.0 {
                        theme::GREEN
                    } else {
                        theme::RED
                    },
                );
                theme::stat_row(
                    ui,
                    "Hull capacity",
                    &format!(
                        "{} / {} crew · {:.1} / {:.1} t cargo",
                        fit.crew,
                        fit.crew_capacity,
                        fit.cargo_used_t,
                        fit.cargo_capacity_t
                    ),
                    theme::TEXT_DIM,
                );
                for blocker in fit.blockers.iter().take(3) {
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!("⚠ {blocker}")).size(10.0).color(theme::RED),
                        )
                        .wrap(),
                    );
                }
                for warning in fit.warnings.iter().take(2) {
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!("· {warning}"))
                                .size(9.8)
                                .color(theme::TEXT_FAINT),
                        )
                        .wrap(),
                    );
                }
                if state.selected_design.is_some() {
                    theme::caption(
                        ui,
                        &format!(
                            "{selected_ready_hulls} ready hull(s) for this blueprint. Build one in the shipyard if zero."
                        ),
                    );
                }
            }

            ui.add_space(4.0);
            if let Some(assessment) = &assessment {
                let ready = assessment.can_launch;
                ui.add(
                    egui::Label::new(
                        RichText::new(readiness_line(ready, &assessment.blockers))
                            .size(11.2)
                            .color(if ready { theme::GREEN } else { theme::RED }),
                    )
                    .wrap(),
                );
                theme::stat_row(
                    ui,
                    "Stock available",
                    &format!(
                        "fuel/goods {:.0} · supplies {:.0} · materials {:.0}",
                        assessment.fuel_available,
                        assessment.supplies_available,
                        assessment.equipment_available
                    ),
                    theme::TEXT_DIM,
                );
                for blocker in assessment.blockers.iter().take(4) {
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!("⚠ {blocker}"))
                                .size(10.2)
                                .color(theme::RED),
                        )
                        .wrap(),
                    );
                }
            } else {
                theme::caption(ui, "No village is available to crew this mission.");
            }

            ui.add_space(4.0);
            let mut launch_state = launch_action(body.can_host_colony, assessment.as_ref());
            if let Some(fit) = &ship_fit {
                if !fit.ready {
                    launch_state = ActionState::blocked(
                        fit.primary_blocker().unwrap_or("selected hull cannot fly this mission"),
                    );
                } else if selected_ready_hulls == 0 {
                    launch_state =
                        ActionState::blocked("no ready hull for this blueprint; build one first");
                }
            }
            let plan_state = if plan.is_some() {
                ActionState::Ready
            } else {
                ActionState::blocked("no travel plan yet")
            };
            let existing = focus_tribe
                .map(|tribe| {
                    colonies.iter().any(|row| {
                        row.colony.body_idx == body.idx
                            && row.colony.founder_tribe == tribe.name
                            && row.colony.status.is_active()
                    })
                })
                .unwrap_or(false);

            ui.horizontal_wrapped(|ui| {
                let clicked = ui
                    .add_enabled_ui(plan_state.is_ready(), |ui| {
                        theme::action_button(ui, "Plan mission", theme::CYAN).clicked()
                    })
                    .inner;
                if clicked {
                    state.planned_body = Some(body.idx);
                    state.notice = Some(format!(
                        "Mission plan opened for {}: {} d flight, {:.0} fuel, {:.0} supplies.",
                        body.name,
                        plan.as_ref().map(|p| p.duration_days).unwrap_or(0.0),
                        plan.as_ref().map(|p| p.fuel_units).unwrap_or(0.0),
                        plan.as_ref().map(|p| p.supply_units).unwrap_or(0.0)
                    ));
                    state.notice_error = false;
                }

                let launch_label = if existing {
                    "Reinforce colony"
                } else if state.selected_design.is_some() {
                    "Launch built hull"
                } else {
                    "Found colony"
                };
                let clicked = ui
                    .add_enabled_ui(launch_state.is_ready(), |ui| {
                        theme::action_button(ui, launch_label, theme::GREEN).clicked()
                    })
                    .inner;
                if clicked {
                    pending = Some(PendingAction::Launch { body: body.idx });
                }
            });
            if let Some(reason) = launch_state.reason() {
                theme::caption(ui, reason);
            }

            if state.planned_body == Some(body.idx) {
                if let Some(plan) = &plan {
                    let mission_kind = sim
                        .solar
                        .bodies
                        .get(body.idx)
                        .map(MissionKind::for_body)
                        .unwrap_or(MissionKind::BodyOutpost);
                    ui.add_space(4.0);
                    theme::section_card(ui, "Mission Plan", theme::CYAN, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            icons.show(
                                ui,
                                SpaceIcon::for_mission_kind(mission_kind),
                                18.0,
                            );
                            ui.label(
                                RichText::new(mission_kind.name())
                                    .size(11.0)
                                    .color(theme::CYAN),
                            );
                        });
                        ui.add_space(2.0);
                        theme::stat_row(
                            ui,
                            "Destination / class",
                            &format!("{} · {}", plan.target_name, plan.target_class.name()),
                            theme::TEXT,
                        );
                        theme::stat_row(
                            ui,
                            "Departure",
                            &travel_window_label(plan),
                            if plan.window_open {
                                theme::GREEN
                            } else {
                                theme::AMBER
                            },
                        );
                        theme::stat_row(
                            ui,
                            "Crew / colonists",
                            &format!("{}", plan.crew),
                            theme::GREEN,
                        );
                        theme::stat_row(ui, "Packages", &mission_cargo_line(plan), theme::AMBER);
                        theme::stat_row(
                            ui,
                            "Landing site",
                            &format!(
                                "site {} of {} · quality {:.0}% · hazard {:.0}% · richness {:.0}%",
                                plan.landing_site + 1,
                                plan_landing_site_count(sim, body.idx),
                                plan.site_quality * 100.0,
                                plan.site_hazard * 100.0,
                                plan.site_richness * 100.0
                            ),
                            theme::CYAN,
                        );
                        theme::stat_row(
                            ui,
                            "Arrival risk",
                            &format!(
                                "{:.0}% · landing site {} of {}",
                                plan.risk * 100.0,
                                plan.landing_site + 1,
                                plan_landing_site_count(sim, body.idx)
                            ),
                            theme::RED,
                        );
                        theme::caption(
                            ui,
                            "Confirming consumes the listed fuel, supplies and equipment \
                             from the command village before liftoff.",
                        );
                    });
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Colonies: kind, stock, supply horizon, resupply and abandonment
    // ------------------------------------------------------------------
    theme::section_card(ui, "Colonies", theme::GREEN, |ui| {
        if colonies.is_empty() {
            theme::empty_state(
                ui,
                "🪐",
                "NO COLONIES YET",
                "Found a colony from a landable world, gas-giant cloud deck or belt anchorage.",
            );
        } else {
            for row in &colonies {
                let c = &row.colony;
                ui.horizontal_wrapped(|ui| {
                    icons.show(ui, SpaceIcon::for_colony_kind(c.kind), 16.0);
                    ui.label(
                        RichText::new(c.name.clone())
                            .size(11.6)
                            .color(Color32::from_rgb(c.color[0], c.color[1], c.color[2])),
                    );
                    theme::badge(
                        ui,
                        c.status.name().to_uppercase().as_str(),
                        status_color(c.status),
                    );
                });
                theme::caption(
                    ui,
                    format!(
                        "{} · {} · {} · founded Yr {:.1}",
                        row.body_name,
                        c.kind.name(),
                        c.founder_tribe,
                        c.founded_year
                    ),
                );
                theme::stat_row(
                    ui,
                    "Population / domes",
                    &format!(
                        "{:.0} / {} (cap {:.0})",
                        c.population,
                        c.domes,
                        c.population_cap()
                    ),
                    theme::GREEN,
                );
                theme::stat_row(ui, "Stock", &colony_stock_line(c), theme::AMBER);
                if let Some(shortage) = colony_shortage_line(c) {
                    ui.add(
                        egui::Label::new(RichText::new(shortage).size(10.2).color(theme::RED))
                            .wrap(),
                    );
                }
                theme::stat_row(
                    ui,
                    "Supply horizon",
                    &supply_horizon_line(c.supply_days_left(), c.consumption_per_day()),
                    supply_color(c.supply_days_left()),
                );
                theme::stat_row(
                    ui,
                    "Fuel / parts",
                    &format!(
                        "{:.0} d fuel · {:.0} d parts",
                        c.fuel_days_left(),
                        c.parts_days_left()
                    ),
                    if c.fuel <= crate::sim::space::COLONY_STOCK_EPSILON
                        || c.parts <= crate::sim::space::COLONY_STOCK_EPSILON
                    {
                        theme::RED
                    } else {
                        theme::TEXT_DIM
                    },
                );
                theme::stat_row(
                    ui,
                    "Next resupply",
                    &resupply_eta_line(sim.space.inbound_resupply_days(c.id)),
                    theme::CYAN,
                );
                if c.kind.is_mining() {
                    theme::stat_row(
                        ui,
                        "Mining",
                        &format!(
                            "{:.1} ore/day · {:.0} lifetime",
                            c.mining_yield, c.mined_units
                        ),
                        theme::GOLD,
                    );
                }
                if let Some(tf) = sim.space.terraform_state(c.body_idx) {
                    theme::stat_row(
                        ui,
                        "Terraforming",
                        &format!(
                            "{} · {:.0}% · {}",
                            tf.stage().name(),
                            tf.progress() * 100.0,
                            tf.next_threshold()
                        ),
                        theme::TEAL,
                    );
                }

                ui.horizontal_wrapped(|ui| {
                    let label = if c.status.is_active() {
                        "Send supplies"
                    } else {
                        "Reopen with supplies"
                    };
                    let clicked = ui
                        .add_enabled_ui(row.supply_state.is_ready(), |ui| {
                            theme::action_button(ui, label, theme::CYAN).clicked()
                        })
                        .inner;
                    if clicked {
                        pending = Some(PendingAction::Supply { colony_id: c.id });
                    }
                    let clicked = ui
                        .add_enabled_ui(row.abandon_state.is_ready(), |ui| {
                            theme::action_button(ui, "Abandon", theme::RED).clicked()
                        })
                        .inner;
                    if clicked {
                        pending = Some(PendingAction::Abandon { colony_id: c.id });
                    }
                });
                if let Some(reason) = row.supply_state.reason() {
                    theme::caption(ui, format!("Supplies: {reason}"));
                }
                if let Some(reason) = row.abandon_state.reason() {
                    theme::caption(ui, format!("Abandon: {reason}"));
                }
                ui.add_space(5.0);
                theme::hairline(ui);
            }
        }
    });

    // ------------------------------------------------------------------
    // Ships in transit
    // ------------------------------------------------------------------
    theme::section_card(ui, "In Transit", theme::VIOLET, |ui| {
        if sim.space.ships_in_transit.is_empty() {
            theme::caption(ui, "No ships are currently between worlds.");
        } else {
            for ship in &sim.space.ships_in_transit {
                let target = sim
                    .solar
                    .bodies
                    .get(ship.target_body_idx)
                    .map(|b| b.name)
                    .unwrap_or("Unknown");
                ui.horizontal_wrapped(|ui| {
                    icons.show(ui, SpaceIcon::for_mission_kind(ship.kind), 15.0);
                    ui.label(
                        RichText::new(format!("{} · {}", ship.name, ship.kind.name()))
                            .size(11.0)
                            .color(Color32::from_rgb(
                                ship.color[0],
                                ship.color[1],
                                ship.color[2],
                            )),
                    );
                });
                theme::stat_row(
                    ui,
                    "Target / progress",
                    &format!("{} · {:.0}%", target, ship.progress * 100.0),
                    theme::CYAN,
                );
                theme::stat_row(
                    ui,
                    "Crew / cargo",
                    &format!(
                        "{} crew · supplies {:.0} · equipment {:.0}",
                        ship.colonists, ship.cargo_supplies, ship.cargo_equipment
                    ),
                    theme::TEXT_DIM,
                );
                if let Some(design) = sim.space.yard.design(ship.design_id) {
                    let stats = design.stats();
                    theme::stat_row(
                        ui,
                        "Hull",
                        &format!(
                            "{} · {:.1} km/s · {:.1} t · {}",
                            design.class.name(),
                            stats.delta_v_kms,
                            stats.wet_mass_t,
                            if stats.reusable { "reusable" } else { "expendable" }
                        ),
                        theme::CYAN,
                    );
                }
            }
        }
    });

    // ------------------------------------------------------------------
    // Active alerts and event log
    // ------------------------------------------------------------------
    let alerts = sim.space.active_alerts();
    if !alerts.is_empty() {
        let header = if alerts
            .iter()
            .any(|a| a.level == crate::sim::space_events::AlertLevel::Critical)
        {
            theme::RED
        } else {
            theme::AMBER
        };
        theme::section_card(ui, "Active Alerts", header, |ui| {
            for alert in &alerts {
                let color = match alert.level {
                    crate::sim::space_events::AlertLevel::Critical => theme::RED,
                    crate::sim::space_events::AlertLevel::Warning => theme::AMBER,
                    crate::sim::space_events::AlertLevel::Info => theme::CYAN,
                };
                ui.add(
                    egui::Label::new(
                        RichText::new(format!(
                            "{} · {}",
                            alert.level.name(),
                            alert.message
                        ))
                        .size(10.4)
                        .color(color),
                    )
                    .wrap(),
                );
            }
        });
    }

    if !sim.space.events.events.is_empty() {
        theme::section_card(ui, "Deep Space Events", theme::VIOLET, |ui| {
            for event in sim.space.events.recent(8) {
                let color = if event.kind.is_danger() && event.severity >= 0.6 {
                    theme::RED
                } else if event.kind.is_rescue() {
                    theme::CYAN
                } else {
                    theme::TEXT_DIM
                };
                ui.add(
                    egui::Label::new(
                        RichText::new(format!(
                            "[Yr {:.1}] {} ({:.0}%): {}",
                            event.year,
                            event.kind.name(),
                            event.severity * 100.0,
                            event.message
                        ))
                        .size(10.2)
                        .color(color),
                    )
                    .wrap(),
                );
            }
        });
    }

    // ------------------------------------------------------------------
    // Space log
    // ------------------------------------------------------------------
    if !sim.space.space_log.is_empty() {
        theme::section_card(ui, "Space Chronicle", theme::TEXT_FAINT, |ui| {
            for line in sim.space.space_log.iter().rev().take(8) {
                ui.add(
                    egui::Label::new(RichText::new(line).size(10.2).color(theme::TEXT_DIM)).wrap(),
                );
            }
        });
    }

    if let Some(notice) = &state.notice {
        ui.add_space(3.0);
        ui.add(
            egui::Label::new(
                RichText::new(notice)
                    .size(10.4)
                    .color(if state.notice_error {
                        theme::RED
                    } else {
                        theme::GREEN
                    }),
            )
            .wrap(),
        );
    }

    // ------------------------------------------------------------------
    // Apply actions after drawing so no widget borrows the simulation.
    // ------------------------------------------------------------------
    let Some(action) = pending else {
        return;
    };
    let focus_id = resolve_focus_tribe(&sim.civ, selected_tribe_id).map(|i| sim.civ.tribes[i].id);
    match action {
        PendingAction::Research(id) => {
            if let Some(tribe_id) = focus_id {
                match sim
                    .civ
                    .set_player_research_target(Some(tribe_id), id, literacy)
                {
                    Ok(_) => {
                        state.notice = Some(format!("Research priority set to {}.", id.name()));
                        state.notice_error = false;
                    }
                    Err(err) => {
                        state.notice = Some(err.describe());
                        state.notice_error = true;
                    }
                }
            } else {
                state.notice = Some("No village can receive a research order.".into());
                state.notice_error = true;
            }
        }
        PendingAction::SaveDesign { class, modules } => {
            let result = focus_idx.map(|idx| {
                let Simulation { space, civ, .. } = sim;
                let tribe = &civ.tribes[idx];
                space.design_ship(
                    tribe,
                    format!("{} Custom", class.name()),
                    class,
                    modules,
                )
            });
            match result {
                Some(Ok(_)) => {
                    state.notice = Some("Ship blueprint saved to the yard.".into());
                    state.notice_error = false;
                }
                Some(Err(err)) => {
                    state.notice = Some(err);
                    state.notice_error = true;
                }
                None => {
                    state.notice = Some("No village can own a blueprint.".into());
                    state.notice_error = true;
                }
            }
        }
        PendingAction::BuildShip { design_id } => {
            let result = focus_idx.map(|idx| {
                let Simulation { space, civ, .. } = sim;
                let tribe = &mut civ.tribes[idx];
                space.queue_ship(tribe, design_id)
            });
            match result {
                Some(Ok(_)) => {
                    state.notice = Some("Hull laid down in the shipyard.".into());
                    state.notice_error = false;
                }
                Some(Err(err)) => {
                    state.notice = Some(err);
                    state.notice_error = true;
                }
                None => {
                    state.notice = Some("No village can build a hull.".into());
                    state.notice_error = true;
                }
            }
        }
        PendingAction::Launch { body } => {
            let selected_design = state.selected_design;
            let result = focus_idx.map(|idx| {
                let Simulation {
                    solar, space, civ, ..
                } = sim;
                let tribe = &mut civ.tribes[idx];
                let kind = solar
                    .bodies
                    .get(body)
                    .map(crate::sim::space::MissionKind::for_body)
                    .unwrap_or(crate::sim::space::MissionKind::BodyOutpost);
                match selected_design {
                    Some(design_id) => {
                        space.launch_with_design(solar, tribe, body, state.crew, kind, design_id)
                    }
                    None => space.launch_to(solar, tribe, body, state.crew, kind),
                }
            });
            match result {
                Some(Ok(_)) => {
                    state.planned_body = None;
                    state.notice =
                        Some(format!("Mission launched toward {}.", body_name(sim, body)));
                    state.notice_error = false;
                }
                Some(Err(err)) => {
                    state.notice = Some(err.message);
                    state.notice_error = true;
                }
                None => {
                    state.notice = Some("No village is available to crew this mission.".into());
                    state.notice_error = true;
                }
            }
        }
        PendingAction::Supply { colony_id } => {
            let result = focus_idx.map(|idx| {
                let Simulation {
                    solar, space, civ, ..
                } = sim;
                let tribe = &mut civ.tribes[idx];
                space.launch_supply_run(solar, tribe, colony_id, state.crew.max(2))
            });
            match result {
                Some(Ok(_)) => {
                    state.notice = Some(format!(
                        "Supply flight dispatched to colony #{}.",
                        colony_id
                    ));
                    state.notice_error = false;
                }
                Some(Err(err)) => {
                    state.notice = Some(err.message);
                    state.notice_error = true;
                }
                None => {
                    state.notice = Some("No village is available to crew this flight.".into());
                    state.notice_error = true;
                }
            }
        }
        PendingAction::Abandon { colony_id } => {
            let year = sim.space.current_year;
            if sim.space.abandon_colony(colony_id, year) {
                state.notice = Some(format!(
                    "Colony #{} abandoned. A later supply run can reopen the site.",
                    colony_id
                ));
                state.notice_error = false;
            } else {
                state.notice = Some("That colony is already abandoned.".into());
                state.notice_error = true;
            }
        }
    }
}

fn body_name(sim: &Simulation, body: usize) -> &'static str {
    sim.solar
        .bodies
        .get(body)
        .map(|b| b.name)
        .unwrap_or("Unknown")
}

fn plan_landing_site_count(sim: &Simulation, body: usize) -> usize {
    let count = sim.space.landing_sites(body).len();
    count.max(1)
}

fn focus_tribe_index(civ: &CivilizationSystem, selected: Option<u32>) -> Option<usize> {
    resolve_focus_tribe(civ, selected)
}

/// Selected village when it still exists, otherwise the largest one. This is
/// the same rule the rest of the inspector uses, so actions match the read-out.
fn resolve_focus_tribe(civ: &CivilizationSystem, selected: Option<u32>) -> Option<usize> {
    if let Some(id) = selected {
        if let Some(idx) = civ.tribes.iter().position(|t| t.id == id) {
            return Some(idx);
        }
    }
    civ.tribes
        .iter()
        .enumerate()
        .max_by_key(|(_, t): &(usize, &Tribe)| t.member_count)
        .map(|(idx, _)| idx)
}

/// Same literacy estimate used by the technology tab and the launch gate.
fn tribe_literacy(beings: &BeingsWorld, tribe_id: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for i in 0..beings.len() {
        if beings.tribe_id.get(i).copied().flatten() == Some(tribe_id) {
            sum += beings.education_level.get(i).copied().unwrap_or(0.0);
            count += 1;
        }
    }
    if count == 0 {
        0.15
    } else {
        (0.15 + (sum / count as f32) * 0.85).clamp(0.0, 1.0)
    }
}

fn landability_color(kind: BodyKind) -> Color32 {
    match kind {
        BodyKind::Terrestrial | BodyKind::Moon => theme::GREEN,
        BodyKind::GasGiant => theme::CYAN,
        BodyKind::AsteroidBelt => theme::GOLD,
        BodyKind::Star => theme::TEXT_FAINT,
    }
}

fn status_color(status: ColonyStatus) -> Color32 {
    match status {
        ColonyStatus::Outpost => theme::CYAN,
        ColonyStatus::Growing => theme::TEAL,
        ColonyStatus::Stable => theme::GREEN,
        ColonyStatus::Starving => theme::RED,
        ColonyStatus::Abandoned => theme::TEXT_FAINT,
    }
}

fn supply_color(days: f32) -> Color32 {
    if days < 20.0 {
        theme::RED
    } else if days < 60.0 {
        theme::AMBER
    } else {
        theme::GREEN
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::planetary_map::SurfaceClass;

    fn plan(window_open: bool, wait_days: f64) -> TravelPlan {
        TravelPlan {
            origin_body: 0,
            target_body: 5,
            target_name: "Mars",
            target_class: SurfaceClass::Rocky,
            distance_au: 1.52,
            delta_v_kms: 12.0,
            duration_days: 258.0,
            launch_mass_tons: 30.0,
            fuel_units: 120.0,
            supply_units: 60.0,
            equipment_units: 40.0,
            crew: 12,
            risk: 0.12,
            tech_mask: 0,
            landing_site: 0,
            site_quality: 0.62,
            site_hazard: 0.30,
            site_richness: 0.55,
            phase_angle_deg: 44.0,
            required_phase_deg: 44.0,
            window_open,
            wait_days,
            phase_penalty: 0.0,
        }
    }

    fn assessment(can_launch: bool, blockers: &[&str], with_plan: bool) -> LaunchAssessment {
        LaunchAssessment {
            plan: with_plan.then(|| plan(true, 0.0)),
            can_launch,
            blockers: blockers.iter().map(|b| b.to_string()).collect(),
            missing_tech: Vec::new(),
            fuel_available: 500.0,
            supplies_available: 300.0,
            equipment_available: 200.0,
        }
    }

    #[test]
    fn body_kinds_map_to_landing_modes() {
        assert_eq!(body_kind_label(BodyKind::Terrestrial), "Planet");
        assert_eq!(body_kind_label(BodyKind::Moon), "Moon");
        assert_eq!(body_kind_label(BodyKind::GasGiant), "Gas giant");
        assert_eq!(body_kind_label(BodyKind::AsteroidBelt), "Asteroid belt");
        assert_eq!(landability_for_kind(BodyKind::Terrestrial), "LANDABLE");
        assert_eq!(landability_for_kind(BodyKind::Moon), "LANDABLE");
        assert_eq!(landability_for_kind(BodyKind::GasGiant), "CLOUD DECK");
        assert_eq!(
            landability_for_kind(BodyKind::AsteroidBelt),
            "BELT ANCHORAGE"
        );
        assert_eq!(landability_for_kind(BodyKind::Star), "NO LANDING");
        assert!(!is_destination_body(BodyKind::Star));
        assert!(is_destination_body(BodyKind::AsteroidBelt));
    }

    #[test]
    fn travel_window_label_shows_open_and_waiting_states() {
        let open = travel_window_label(&plan(true, 0.0));
        assert!(open.starts_with("WINDOW OPEN"), "{open}");
        assert!(open.contains("44°"));
        assert!(open.contains("258 d flight"));

        let closed = travel_window_label(&plan(false, 87.0));
        assert!(closed.starts_with("WINDOW CLOSED"), "{closed}");
        assert!(closed.contains("wait 87 d"));
    }

    #[test]
    fn stock_and_cargo_lines_use_one_decimal_policy() {
        assert_eq!(supply_horizon_line(42.4, 0.86), "42 d · 0.9/day");
        assert_eq!(supply_horizon_line(7.6, 1.26), "8 d · 1.3/day");
        assert_eq!(
            mission_cargo_line(&plan(true, 0.0)),
            "fuel 120 · supplies 60 · equipment 40 · 30 t"
        );
    }

    #[test]
    fn readiness_line_names_the_first_blocker() {
        assert_eq!(readiness_line(true, &[]), "LAUNCH READY");
        let blocked = readiness_line(
            false,
            &[
                "no operational launchpad (build one first)".to_string(),
                "missing technology: Rocketry".to_string(),
            ],
        );
        assert!(blocked.starts_with("LAUNCH BLOCKED"));
        assert!(blocked.contains("no operational launchpad"));
        assert!(!blocked.contains("Rocketry"));
        assert!(readiness_line(false, &[]).contains("prerequisites not met"));
    }

    #[test]
    fn launch_action_explains_every_disabled_case() {
        let blocked = launch_action(false, None);
        assert_eq!(blocked.reason(), Some("this body cannot host a colony"));

        let no_tribe = launch_action(true, None);
        assert!(no_tribe.reason().unwrap().contains("no village"));

        let no_plan = launch_action(
            true,
            Some(&assessment(false, &["no surveyed surface"], false)),
        );
        assert_eq!(no_plan.reason(), Some("no surveyed surface"));

        let blocked_by_base = launch_action(
            true,
            Some(&assessment(false, &["no launchpad", "no fuel"], true)),
        );
        assert_eq!(blocked_by_base.reason(), Some("no launchpad"));

        let ready = launch_action(true, Some(&assessment(true, &[], true)));
        assert!(ready.is_ready());
    }

    #[test]
    fn supply_action_uses_real_launch_gate_and_abandon_state() {
        assert!(supply_action(Some(&assessment(true, &[], true))).is_ready());
        assert_eq!(
            supply_action(Some(&assessment(false, &["needs 30 fuel"], true))).reason(),
            Some("needs 30 fuel")
        );
        assert!(supply_action(None).reason().unwrap().contains("no village"));

        assert!(abandon_action(ColonyStatus::Stable).is_ready());
        assert_eq!(
            abandon_action(ColonyStatus::Abandoned).reason(),
            Some("colony is already abandoned")
        );
    }

    #[test]
    fn research_action_reflects_dag_gate() {
        assert!(research_action(false, true, "").is_ready());
        assert_eq!(
            research_action(true, false, "").reason(),
            Some("technology already complete")
        );
        assert_eq!(
            research_action(false, false, "requires Engineering").reason(),
            Some("requires Engineering")
        );
        assert_eq!(
            research_action(false, false, "").reason(),
            Some("prerequisites or era gate unmet")
        );
    }

    #[test]
    fn colony_stock_horizon_is_monotonic() {
        // Sanity check the colour thresholds used by the supply row.
        assert_eq!(supply_color(5.0), theme::RED);
        assert_eq!(supply_color(30.0), theme::AMBER);
        assert_eq!(supply_color(120.0), theme::GREEN);
    }

    #[test]
    fn resupply_and_landing_lines_are_explicit() {
        assert_eq!(
            resupply_eta_line(None),
            "Resupply: none inbound"
        );
        assert_eq!(
            resupply_eta_line(Some(0.2)),
            "Resupply: arriving now"
        );
        assert_eq!(
            resupply_eta_line(Some(87.4)),
            "Resupply: inbound, 87 d"
        );

        let site = LandingSite {
            id: 1,
            name: "Mars Beta".to_string(),
            x: 10,
            y: 20,
            site_type: crate::sim::planetary_map::LandingSiteType::Ground,
            quality: 0.72,
            hazard: 0.31,
            habitability: 0.20,
            resource_richness: 0.48,
            mean_temp_c: -60.0,
            resources: vec![crate::sim::planetary_map::ResourceKind::Iron],
        };
        let line = site_survey_line(&site);
        assert!(line.contains("Mars Beta"));
        assert!(line.contains("Ground"));
        assert!(line.contains("quality 72%"));
        assert!(line.contains("hazard 31%"));
        assert!(line.contains("richness 48%"));
    }

    #[test]
    fn hazard_profile_line_names_measured_hazards() {
        let env = BodyEnvironment {
            body_idx: 5,
            body_name: "Mars",
            hazard_risk: 0.42,
            dominant_hazards: vec![crate::sim::planetary_map::HazardKind::DustStorms],
            landing_site_count: 5,
            best_site_quality: 0.7,
            oxygen_access: 0.1,
            water_access: 0.2,
            food_access: 0.2,
            fuel_access: 0.3,
            parts_access: 0.6,
            solar_factor: 0.6,
        };
        let line = hazard_profile_line(&env, None);
        assert!(line.contains("Dust Storms"), "{line}");
        assert!(line.contains("mean risk 42%"), "{line}");
    }

    #[test]
    fn preview_legend_uses_real_map_data() {
        let solar = crate::sim::solar_system::SolarSystem::new(7);
        let idx = solar.body_index("Mars").expect("Mars");
        let map = crate::sim::planetary_map::PlanetaryMap::generate(7, idx, &solar.bodies[idx]);
        let biomes = overlay_legend(SurfaceOverlay::Biome, Some(&map.summary));
        assert!(!biomes.is_empty());
        assert!(biomes.iter().any(|(_, text)| text.contains('%')));
        let resources = overlay_legend(SurfaceOverlay::Resources, Some(&map.summary));
        assert!(resources.iter().any(|(_, text)| text.contains("tiles")));
        let hazards = overlay_legend(SurfaceOverlay::Hazards, Some(&map.summary));
        assert!(hazards.iter().any(|(_, text)| text.contains("surface")));
    }

    fn terraform_lines_report_measured_stage_inputs_and_trend() {
        let state = BodyTerraform {
            body_idx: 5,
            can_terraform: true,
            base_habitability: 0.2,
            base_mean_temp_c: -60.0,
            target_mean_temp_c: 15.0,
            atmosphere: 0.62,
            temperature: 0.44,
            water: 0.21,
            biomass: 0.0,
            volatiles: 12.5,
            dust: 0.18,
            radiation: 0.42,
            trend_atmosphere: 0.021,
            trend_temperature: 0.012,
            trend_water: 0.004,
            trend_biomass: 0.0,
            trend_volatiles: -0.3,
        };
        let stage = terraform_stage_line(&state);
        assert!(stage.contains("Hydrosphere"), "{stage}");
        assert!(stage.contains("% complete"), "{stage}");
        let components = terraform_components_line(&state);
        assert!(components.contains("Atmosphere 62%"), "{components}");
        assert!(components.contains("water 21%"), "{components}");
        let threshold = terraform_threshold_line(&state);
        assert!(threshold.contains("Surface water 30%"), "{threshold}");
        let inputs = terraform_inputs_line(&state, 40.0, 0.5);
        assert!(inputs.contains("Volatiles 12.5"), "{inputs}");
        assert!(inputs.contains("fuel 40"), "{inputs}");
        assert!(inputs.contains("industry 50%"), "{inputs}");
        let trend = terraform_trend_line(&state);
        assert!(trend.contains("Atm +2.1%/yr"), "{trend}");
        assert!(trend.contains("dust 18%"), "{trend}");
        assert!(trend.contains("radiation 42%"), "{trend}");
    }
}
