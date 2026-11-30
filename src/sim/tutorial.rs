//! Guided tutorial objectives driven by real simulation state.
//!
//! The tutorial never grants progress from a button click. Each step evaluates a
//! predicate over the live world: a living selected citizen with an autonomy
//! mind, an operational home or farm, a completed [`TechId`] node, or a village
//! that has kept people, food and shelter for a number of simulated days.
//! [`TutorialProbe`] is a read-only snapshot and [`TutorialState::observe`]
//! cannot mutate the simulation, so a free-play world is unaffected even if a
//! caller feeds it a satisfying probe.
//!
//! Only the final completion flag is persisted, through
//! [`crate::ui::menu::MenuSettings::tutorial_done`]. Intermediate progress is
//! always re-derived from the live world, so no save format changes are needed.

use crate::sim::autonomy::NeedState;
use crate::sim::civilization::{BuildingKind, Tribe};
use crate::sim::planet::{Planet, GRID_H, GRID_W};
use crate::sim::tech::{TechId, TechState};
use crate::sim::Simulation;

/// A village is stable when at least this many citizens live in it.
pub const STABLE_POPULATION_MIN: usize = 10;
/// The stability predicate must hold for this many simulated days.
pub const STABLE_DAYS_REQUIRED: f32 = 10.0;
/// Radius searched for fresh water around a selected citizen, in world tiles.
pub const WATER_SEARCH_RADIUS: i32 = 48;

/// Ordered tutorial objectives. The discriminant is also the progress index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TutorialObjective {
    InspectCitizen = 0,
    FoodAndWater = 1,
    Shelter = 2,
    FirstTech = 3,
    Farm = 4,
    StablePopulation = 5,
}

pub const TUTORIAL_OBJECTIVES: [TutorialObjective; 6] = [
    TutorialObjective::InspectCitizen,
    TutorialObjective::FoodAndWater,
    TutorialObjective::Shelter,
    TutorialObjective::FirstTech,
    TutorialObjective::Farm,
    TutorialObjective::StablePopulation,
];

impl TutorialObjective {
    pub fn title(self) -> &'static str {
        match self {
            Self::InspectCitizen => "Select a citizen",
            Self::FoodAndWater => "Read food and water",
            Self::Shelter => "A shelter is built",
            Self::FirstTech => "Research a first technology",
            Self::Farm => "A field is planted",
            Self::StablePopulation => "A stable village",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Self::InspectCitizen => {
                "Click a person on the Earth surface. The CITIZEN tab opens the live needs card."
            }
            Self::FoodAndWater => {
                "Food carried is the citizen's real inventory. Fresh water is measured from the terrain around them."
            }
            Self::Shelter => {
                "Citizens build huts from wood and materials on their own. Raise WARP to watch the work finish."
            }
            Self::FirstTech => {
                "Open TECH and target an available node. Raise WARP; research only advances when the DAG and institutions allow it."
            }
            Self::Farm => {
                "A farm needs Agriculture and delivered materials. Raise WARP; the village builds one when it can afford it."
            }
            Self::StablePopulation => {
                "The village must keep residents, food in store and a finished home for several simulated days at high WARP."
            }
        }
    }

    pub fn next_action(self) -> &'static str {
        match self {
            Self::InspectCitizen => "Click a living citizen, or use CAMERA > Smartest Citizen.",
            Self::FoodAndWater => "Pick a citizen near a river or lake and read Vital Signs.",
            Self::Shelter => "Wait for an operational Hut, House or Estate in the village.",
            Self::FirstTech => "Open TECH, target an available node and let it reach 100%.",
            Self::Farm => "Complete Agriculture, then wait for an operational Farm Plot.",
            Self::StablePopulation => "Keep the village fed and housed; use WARP to pass 10 days.",
        }
    }
}

/// A read-only view of everything the objectives evaluate. Produced from the
/// real simulation; no field is a user-chosen completion flag.
#[derive(Clone, Debug)]
pub struct TutorialProbe {
    pub day: f64,
    pub selected_citizen_id: Option<u64>,
    pub selected_citizen_name: Option<String>,
    pub citizen_alive: bool,
    /// True when the inspector is showing the selected citizen's needs card.
    pub needs_view_open: bool,
    pub citizen_hunger: Option<f32>,
    pub citizen_food: Option<f32>,
    /// Distance in tiles to the nearest water tile, when one is in range.
    pub nearest_water_tiles: Option<f32>,
    pub focus_tribe_name: Option<String>,
    pub focus_population: usize,
    pub focus_food: f32,
    pub operational_homes: u16,
    pub operational_farms: u16,
    pub completed_techs: usize,
    /// Name and fraction of the first completed node, or of the current
    /// research programme while none is complete.
    pub tech_name: Option<String>,
    pub tech_progress: f32,
    pub world_population: usize,
}

impl Default for TutorialProbe {
    fn default() -> Self {
        Self {
            day: 0.0,
            selected_citizen_id: None,
            selected_citizen_name: None,
            citizen_alive: false,
            needs_view_open: false,
            citizen_hunger: None,
            citizen_food: None,
            nearest_water_tiles: None,
            focus_tribe_name: None,
            focus_population: 0,
            focus_food: 0.0,
            operational_homes: 0,
            operational_farms: 0,
            completed_techs: 0,
            tech_name: None,
            tech_progress: 0.0,
            world_population: 0,
        }
    }
}

impl TutorialProbe {
    /// Build the probe from live state. The focus village is the selected
    /// citizen's village, then the explicitly selected village, then the
    /// largest living settlement.
    pub fn from_sim(
        sim: &Simulation,
        selected_being_id: Option<u64>,
        selected_tribe_id: Option<u32>,
        needs_view_open: bool,
    ) -> Self {
        let mut probe = Self {
            day: sim.elapsed_days,
            world_population: sim.beings.len(),
            needs_view_open: needs_view_open && selected_being_id.is_some(),
            selected_citizen_id: selected_being_id,
            ..Self::default()
        };

        let mut citizen_tribe = None;
        if let Some(id) = selected_being_id {
            if let Some(idx) = sim.beings.ids.iter().position(|&x| x == id) {
                probe.citizen_alive = true;
                probe.selected_citizen_name = sim.beings.names.get(idx).cloned();
                probe.citizen_food = sim.beings.food_inv.get(idx).copied();
                probe.citizen_hunger = mind_needs(&sim.beings.autonomy, id).map(|n| n.hunger);
                citizen_tribe = sim.beings.tribe_id.get(idx).copied().flatten();
                if let (Some(&x), Some(&y)) = (sim.beings.x.get(idx), sim.beings.y.get(idx)) {
                    probe.nearest_water_tiles =
                        nearest_water_tiles(&sim.planet, x, y, WATER_SEARCH_RADIUS);
                }
            }
        }
        if !probe.citizen_alive {
            probe.needs_view_open = false;
        }

        let focus = citizen_tribe
            .or(selected_tribe_id)
            .and_then(|id| sim.civ.tribes.iter().find(|t| t.id == id))
            .or_else(|| {
                sim.civ
                    .tribes
                    .iter()
                    .max_by_key(|t| (t.member_count, std::cmp::Reverse(t.id)))
            });
        if let Some(tribe) = focus {
            probe.focus_tribe_name = Some(tribe.name.clone());
            probe.focus_population = tribe.member_count;
            probe.focus_food = tribe.food_stock;
            probe.operational_homes = operational_homes(tribe);
            probe.operational_farms = tribe.operational_buildings(BuildingKind::FarmPlot);
            probe.completed_techs = tribe.tech.completed_count();
            let (name, progress) = tech_readout(&tribe.tech, tribe);
            probe.tech_name = name;
            probe.tech_progress = progress;
        }
        probe
    }

    /// The exact predicate for one objective. Used by both the tutorial state
    /// machine and the headless tests.
    pub fn objective_met(&self, objective: TutorialObjective) -> bool {
        match objective {
            TutorialObjective::InspectCitizen => {
                self.selected_citizen_id.is_some() && self.citizen_alive && self.needs_view_open
            }
            TutorialObjective::FoodAndWater => {
                self.objective_met(TutorialObjective::InspectCitizen)
                    && self.citizen_food.is_some()
                    && self.nearest_water_tiles.is_some()
            }
            TutorialObjective::Shelter => self.operational_homes > 0,
            TutorialObjective::FirstTech => self.completed_techs > 0,
            TutorialObjective::Farm => self.operational_farms > 0,
            TutorialObjective::StablePopulation => {
                self.focus_tribe_name.is_some()
                    && self.focus_population >= STABLE_POPULATION_MIN
                    && self.focus_food > 0.0
                    && self.operational_homes > 0
            }
        }
    }

    /// One compact English line with the live values behind the predicate.
    pub fn current_value(&self, objective: TutorialObjective) -> String {
        match objective {
            TutorialObjective::InspectCitizen => {
                if let (Some(name), Some(id)) = (
                    self.selected_citizen_name.as_deref(),
                    self.selected_citizen_id,
                ) {
                    if self.citizen_alive {
                        format!("{name} #{id} alive · {} citizens", self.world_population)
                    } else {
                        format!("#{id} is no longer alive")
                    }
                } else {
                    "No citizen selected".to_string()
                }
            }
            TutorialObjective::FoodAndWater => {
                let food = self
                    .citizen_food
                    .map(|v| format!("{v:.1} carried"))
                    .unwrap_or_else(|| "no food reading".to_string());
                let hunger = self
                    .citizen_hunger
                    .map(|v| format!("hunger {:.0}%", v * 100.0))
                    .unwrap_or_else(|| "hunger unknown".to_string());
                let water = self
                    .nearest_water_tiles
                    .map(|v| format!("water {v:.0} tiles"))
                    .unwrap_or_else(|| "no water within 48 tiles".to_string());
                format!("{food} · {hunger} · {water}")
            }
            TutorialObjective::Shelter => format!(
                "{} · {} home(s) operational",
                self.tribe_label(),
                self.operational_homes
            ),
            TutorialObjective::FirstTech => {
                let name = self.tech_name.as_deref().unwrap_or("no programme");
                format!(
                    "{} · {:.0}% · {} / {} technologies",
                    name,
                    self.tech_progress * 100.0,
                    self.completed_techs,
                    TechId::COUNT
                )
            }
            TutorialObjective::Farm => format!(
                "{} · {} farm(s) operational",
                self.tribe_label(),
                self.operational_farms
            ),
            TutorialObjective::StablePopulation => format!(
                "{} · {} / {} residents · food {:.0}",
                self.tribe_label(),
                self.focus_population,
                STABLE_POPULATION_MIN,
                self.focus_food
            ),
        }
    }

    fn tribe_label(&self) -> &str {
        self.focus_tribe_name.as_deref().unwrap_or("No village yet")
    }
}

fn operational_homes(tribe: &Tribe) -> u16 {
    [BuildingKind::Hut, BuildingKind::House, BuildingKind::Estate]
        .iter()
        .map(|kind| tribe.operational_buildings(*kind))
        .sum()
}

/// First completed node, otherwise the player target, otherwise the active
/// programme, otherwise the node with the most progress.
fn tech_readout(tech: &TechState, tribe: &Tribe) -> (Option<String>, f32) {
    if let Some(id) = TechId::ALL.iter().copied().find(|id| tech.is_complete(*id)) {
        return (Some(id.name().to_string()), 1.0);
    }
    let ctx = tribe.tech_context(0.5);
    let active = tech
        .research_target()
        .or_else(|| tech.active_research(&ctx))
        .or_else(|| {
            TechId::ALL
                .iter()
                .copied()
                .max_by(|a, b| {
                    tech.progress_fraction(*a)
                        .total_cmp(&tech.progress_fraction(*b))
                })
                .filter(|id| tech.progress_fraction(*id) > 0.0)
        });
    match active {
        Some(id) => (Some(id.name().to_string()), tech.progress_fraction(id)),
        None => (None, 0.0),
    }
}

fn mind_needs(autonomy: &crate::sim::autonomy::AutonomySystem, being_id: u64) -> Option<NeedState> {
    let idx = autonomy.ids().iter().position(|&id| id == being_id)?;
    autonomy.mind(idx).map(|mind| mind.needs)
}

fn nearest_water_tiles(planet: &Planet, x: f32, y: f32, radius: i32) -> Option<f32> {
    let cx = Planet::wrap_x(x.floor() as i32) as i32;
    let cy = Planet::clamp_y(y.floor() as i32) as i32;
    for r in 0..=radius {
        for dy in -r..=r {
            let gy = cy + dy;
            if gy < 0 || gy >= GRID_H as i32 {
                continue;
            }
            for dx in -r..=r {
                if dx * dx + dy * dy > r * r {
                    continue;
                }
                let gx = Planet::wrap_x(cx + dx);
                let idx = gy as usize * GRID_W + gx;
                if planet.biome[idx].is_water() || planet.river[idx] {
                    return Some(r as f32);
                }
            }
        }
    }
    None
}

/// Result of one observation callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TutorialEvent {
    Idle,
    Advanced(usize),
    Completed,
}

/// In-memory tutorial progress. Only the final flag is persisted.
#[derive(Clone, Debug)]
pub struct TutorialState {
    pub active: bool,
    pub panel_open: bool,
    pub completed: bool,
    pub skipped: bool,
    pub objective_index: usize,
    pub stable_days: f32,
    last_day: Option<f64>,
}

impl Default for TutorialState {
    fn default() -> Self {
        Self {
            active: false,
            panel_open: false,
            completed: false,
            skipped: false,
            objective_index: 0,
            stable_days: 0.0,
            last_day: None,
        }
    }
}

impl TutorialState {
    /// A fresh guided run. Intermediate progress always starts empty because it
    /// is re-derived from the world on every observation.
    pub fn tutorial_run() -> Self {
        Self {
            active: true,
            panel_open: true,
            completed: false,
            skipped: false,
            objective_index: 0,
            stable_days: 0.0,
            last_day: None,
        }
    }

    pub fn total_objectives() -> usize {
        TUTORIAL_OBJECTIVES.len()
    }

    pub fn current_objective(&self) -> Option<TutorialObjective> {
        TUTORIAL_OBJECTIVES.get(self.objective_index).copied()
    }

    pub fn progress_fraction(&self) -> f32 {
        let total = Self::total_objectives().max(1) as f32;
        if self.completed {
            1.0
        } else {
            (self.objective_index as f32 / total).clamp(0.0, 1.0)
        }
    }

    pub fn skip(&mut self) {
        self.active = false;
        self.panel_open = false;
        self.skipped = true;
    }

    /// Reset all progress and clear the persisted completion flag.
    pub fn restart(&mut self, completion_flag: &mut bool) {
        *self = Self::tutorial_run();
        *completion_flag = false;
    }

    /// Advance only from predicates in `probe`. At most one objective is
    /// completed per call so progress stays ordered and visible. The simulation
    /// is never mutated here; the only external write is the completion flag,
    /// which is set exactly once and is idempotent.
    pub fn observe(&mut self, probe: &TutorialProbe, completion_flag: &mut bool) -> TutorialEvent {
        if !self.active || self.completed {
            return TutorialEvent::Idle;
        }
        let Some(objective) = self.current_objective() else {
            return TutorialEvent::Idle;
        };
        let now = probe.day;
        if !probe.objective_met(objective) {
            if objective == TutorialObjective::StablePopulation {
                self.stable_days = 0.0;
            }
            self.last_day = Some(now);
            return TutorialEvent::Idle;
        }

        if objective == TutorialObjective::StablePopulation {
            let dt = match self.last_day {
                Some(prev) if now >= prev => (now - prev).clamp(0.0, 30.0) as f32,
                _ => 0.0,
            };
            self.last_day = Some(now);
            self.stable_days += dt;
            if self.stable_days + 1e-4 < STABLE_DAYS_REQUIRED {
                return TutorialEvent::Idle;
            }
        }

        self.objective_index += 1;
        self.stable_days = 0.0;
        self.last_day = Some(now);
        if self.objective_index >= Self::total_objectives() {
            self.objective_index = Self::total_objectives() - 1;
            self.completed = true;
            self.active = false;
            self.panel_open = true;
            *completion_flag = true;
            return TutorialEvent::Completed;
        }
        TutorialEvent::Advanced(self.objective_index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::civilization::{
        Building, CultureStyle, GovType, Orientation, TileRect, TribePolicy,
    };
    use crate::sim::social::TribeLanguage;
    use crate::sim::tech::TechContext;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn fixture(seed: u64) -> Simulation {
        let mut sim = Simulation::new_fresh(seed);
        sim.cpu_pressure = 0.0;
        sim.time_scale = 0.2;
        sim
    }

    fn blank_tribe(id: u32, members: usize, cx: f32, cy: f32) -> Tribe {
        let mut rng = StdRng::seed_from_u64(0x7A17_0000 ^ id as u64);
        Tribe {
            id,
            name: format!("Tutorial{id}"),
            culture: CultureStyle::Timberland,
            color: [190, 150, 90],
            center_x: cx,
            center_y: cy,
            territory_radius: 30.0,
            founded_year: 0.0,
            member_count: members,
            gov_type: GovType::TribalCouncil,
            policy: TribePolicy::FocusFoodAndFarms,
            leader_id: None,
            approval: 0.8,
            tax_rate: 0.5,
            election_timer_days: 60.0,
            last_election: None,
            food_stock: 500.0,
            wood_stock: 400.0,
            ore_stock: 200.0,
            goods_stock: 200.0,
            materials: 400.0,
            known_discoveries: 0,
            archived_discoveries: 0,
            tech: TechState::new(),
            era: crate::sim::tech::TechEra::StoneAndFire,
            tools_crafted: 0,
            buildings: Vec::new(),
            farms: 0,
            clinics: 0,
            schools: 0,
            workshops: 0,
            labs: 0,
            markets: 0,
            has_launchpad: false,
            language: TribeLanguage::new(&mut rng),
        }
    }

    fn completed(id: u32, kind: BuildingKind, cx: f32, cy: f32) -> Building {
        Building::completed(
            id,
            kind,
            TileRect::from_center_size(cx, cy, kind.footprint_tiles()),
            Orientation::South,
        )
    }

    /// Put citizen 0 one tile from real water and attach them to tribe 1.
    fn anchor_citizen_at_water(sim: &mut Simulation, tribe_id: u32) -> u64 {
        let water = sim
            .planet
            .biome
            .iter()
            .position(|b| b.is_water())
            .expect("fixture planet must contain water");
        let wx = (water % GRID_W) as i32;
        let wy = (water / GRID_W) as i32;
        sim.beings.x[0] = Planet::wrap_x(wx + 1) as f32 + 0.5;
        sim.beings.y[0] = Planet::clamp_y(wy) as f32 + 0.5;
        sim.beings.tribe_id[0] = Some(tribe_id);
        sim.beings.ids[0]
    }

    fn probe(sim: &Simulation, selected: u64) -> TutorialProbe {
        TutorialProbe::from_sim(sim, Some(selected), None, true)
    }

    #[test]
    fn tutorial_objectives_advance_in_order_for_a_constructed_world() {
        let mut sim = fixture(0x7A17_0001);
        let mut tribe = blank_tribe(1, 30, 100.0, 100.0);
        tribe.buildings = vec![
            completed(101, BuildingKind::Hut, 96.0, 100.0),
            completed(102, BuildingKind::FarmPlot, 104.0, 100.0),
        ];
        tribe
            .tech
            .add_research(TechId::Fire, 1_000.0, &TechContext::default());
        assert!(tribe.tech.is_complete(TechId::Fire));
        sim.civ.tribes.push(tribe);
        let selected = anchor_citizen_at_water(&mut sim, 1);

        let mut state = TutorialState::tutorial_run();
        let mut done = false;

        for (expected, objective) in TUTORIAL_OBJECTIVES.iter().enumerate() {
            assert_eq!(state.objective_index, expected);
            assert_eq!(state.current_objective(), Some(*objective));
            let p = probe(&sim, selected);
            assert!(
                p.objective_met(*objective),
                "constructed world must satisfy {objective:?}: {}",
                p.current_value(*objective)
            );
            let event = state.observe(&p, &mut done);
            if *objective == TutorialObjective::StablePopulation {
                assert_eq!(event, TutorialEvent::Idle);
            } else {
                assert_eq!(event, TutorialEvent::Advanced(expected + 1));
            }
        }

        // Stability accumulates from real simulated days, never from a click.
        let mut day = sim.elapsed_days;
        for _ in 0..STABLE_DAYS_REQUIRED.ceil() as usize + 1 {
            day += 1.0;
            let mut p = probe(&sim, selected);
            p.day = day;
            let event = state.observe(&p, &mut done);
            if state.completed {
                assert_eq!(event, TutorialEvent::Completed);
                break;
            }
        }
        assert!(state.completed, "stable population objective must complete");
        assert!(done, "completion must set the persistent flag");
        assert_eq!(state.objective_index, TUTORIAL_OBJECTIVES.len() - 1);
    }

    #[test]
    fn tutorial_skip_predicates_reject_unrelated_state() {
        let mut sim = fixture(0x7A17_0002);
        let mut focus = blank_tribe(1, 30, 100.0, 100.0);
        let mut other = blank_tribe(2, 12, 300.0, 100.0);
        other.buildings = vec![
            completed(201, BuildingKind::Hut, 300.0, 100.0),
            completed(202, BuildingKind::FarmPlot, 304.0, 100.0),
        ];
        other
            .tech
            .add_research(TechId::Fire, 1_000.0, &TechContext::default());
        sim.civ.tribes.push(focus);
        sim.civ.tribes.push(other);
        let selected = anchor_citizen_at_water(&mut sim, 1);

        let mut state = TutorialState::tutorial_run();
        let mut done = false;

        // Shelter: a hearth is not a home, a planned hut is not operational and
        // another village's hut does not count for the focused village.
        state.objective_index = TutorialObjective::Shelter as usize;
        sim.civ.tribes[0].buildings = vec![completed(301, BuildingKind::Hearth, 100.0, 100.0)];
        assert!(!probe(&sim, selected).objective_met(TutorialObjective::Shelter));
        sim.civ.tribes[0].buildings.push(Building::new(
            302,
            BuildingKind::Hut,
            TileRect::from_center_size(104.0, 104.0, 3.0),
            Orientation::South,
        ));
        assert!(!probe(&sim, selected).objective_met(TutorialObjective::Shelter));
        sim.civ.tribes[0]
            .buildings
            .push(completed(303, BuildingKind::Hut, 96.0, 96.0));
        assert!(probe(&sim, selected).objective_met(TutorialObjective::Shelter));
        // The other village was ignored for the focused predicate.
        assert_eq!(probe(&sim, selected).operational_homes, 1);

        // First tech: legacy discovery bits and partial progress are not a
        // completed node.
        state.objective_index = TutorialObjective::FirstTech as usize;
        sim.civ.tribes[0].known_discoveries = 0xFFFF;
        sim.civ.tribes[0].tech = TechState::new();
        sim.civ.tribes[0]
            .tech
            .add_research(TechId::Fire, 1.0, &TechContext::default());
        let partial = probe(&sim, selected);
        assert_eq!(partial.completed_techs, 0);
        assert!(!partial.objective_met(TutorialObjective::FirstTech));
        assert_eq!(state.observe(&partial, &mut done), TutorialEvent::Idle);

        // Farm: a stale `farms` cache or a planned plot is not an operational
        // field. Only the real completed building satisfies the step.
        state.objective_index = TutorialObjective::Farm as usize;
        sim.civ.tribes[0].farms = 3;
        assert!(!probe(&sim, selected).objective_met(TutorialObjective::Farm));
        sim.civ.tribes[0].buildings.push(Building::new(
            304,
            BuildingKind::FarmPlot,
            TileRect::from_center_size(108.0, 100.0, 3.0),
            Orientation::South,
        ));
        assert!(!probe(&sim, selected).objective_met(TutorialObjective::Farm));
        assert_eq!(
            state.observe(&probe(&sim, selected), &mut done),
            TutorialEvent::Idle
        );

        // Stability: population without a village food store or a home is not
        // a stable village.
        state.objective_index = TutorialObjective::StablePopulation as usize;
        sim.civ.tribes[0].food_stock = 0.0;
        assert!(!probe(&sim, selected).objective_met(TutorialObjective::StablePopulation));
        sim.civ.tribes[0].food_stock = 500.0;
        sim.civ.tribes[0].buildings.retain(|b| !b.kind.is_home());
        assert!(!probe(&sim, selected).objective_met(TutorialObjective::StablePopulation));
        assert!(!state.completed);
    }

    #[test]
    fn tutorial_completion_is_idempotent() {
        let mut sim = fixture(0x7A17_0003);
        let mut tribe = blank_tribe(1, 30, 100.0, 100.0);
        tribe.buildings = vec![
            completed(401, BuildingKind::Hut, 96.0, 100.0),
            completed(402, BuildingKind::FarmPlot, 104.0, 100.0),
        ];
        tribe
            .tech
            .add_research(TechId::Fire, 1_000.0, &TechContext::default());
        sim.civ.tribes.push(tribe);
        let selected = anchor_citizen_at_water(&mut sim, 1);

        let mut state = TutorialState::tutorial_run();
        let mut done = false;
        for _ in 0..TUTORIAL_OBJECTIVES.len() * 2 {
            let p = probe(&sim, selected);
            state.observe(&p, &mut done);
        }
        let mut day = sim.elapsed_days;
        for _ in 0..(STABLE_DAYS_REQUIRED.ceil() as usize + 2) {
            day += 1.0;
            let mut p = probe(&sim, selected);
            p.day = day;
            state.observe(&p, &mut done);
        }
        assert!(state.completed);
        assert!(done);

        let index = state.objective_index;
        let days = state.stable_days;
        let p = probe(&sim, selected);
        let again = state.observe(&p, &mut done);
        assert_eq!(again, TutorialEvent::Idle);
        assert_eq!(state.objective_index, index);
        assert!((state.stable_days - days).abs() < 1e-6);
        assert!(state.completed);
        assert!(done, "a second completion must not clear the flag");
    }

    #[test]
    fn tutorial_restart_resets_progress_and_flag() {
        let mut sim = fixture(0x7A17_0004);
        sim.civ.tribes.push(blank_tribe(1, 30, 100.0, 100.0));
        let selected = anchor_citizen_at_water(&mut sim, 1);
        let mut state = TutorialState::tutorial_run();
        let mut done = true;
        state.objective_index = 4;
        state.stable_days = 7.5;
        state.completed = true;
        state.active = false;

        state.restart(&mut done);
        assert_eq!(state.objective_index, 0);
        assert_eq!(state.stable_days, 0.0);
        assert!(!state.completed);
        assert!(!state.skipped);
        assert!(state.active);
        assert!(state.panel_open);
        assert!(!done, "restart clears the persisted completion flag");

        let p = probe(&sim, selected);
        assert!(p.objective_met(TutorialObjective::InspectCitizen));
        assert_eq!(state.observe(&p, &mut done), TutorialEvent::Advanced(1));
    }

    #[test]
    fn tutorial_has_no_effect_on_a_free_play_world() {
        let mut sim = fixture(0x7A17_0005);
        let mut tribe = blank_tribe(1, 30, 100.0, 100.0);
        tribe.buildings = vec![
            completed(501, BuildingKind::Hut, 96.0, 100.0),
            completed(502, BuildingKind::FarmPlot, 104.0, 100.0),
        ];
        tribe
            .tech
            .add_research(TechId::Fire, 1_000.0, &TechContext::default());
        sim.civ.tribes.push(tribe);
        let selected = anchor_citizen_at_water(&mut sim, 1);

        let before_ids = sim.beings.ids.clone();
        let before_days = sim.elapsed_days;
        let before_tribes = sim.civ.tribes.len();
        let before_buildings = sim.civ.tribes[0].buildings.len();
        let before_tech = sim.civ.tribes[0].tech.completed_mask();

        let mut state = TutorialState::default();
        let mut done = false;
        let p = probe(&sim, selected);
        assert!(p.objective_met(TutorialObjective::InspectCitizen));
        assert_eq!(state.observe(&p, &mut done), TutorialEvent::Idle);
        assert_eq!(state.objective_index, 0);
        assert!(!state.completed);
        assert!(!done);

        // No simulation field changed: the probe reads, observe only advances
        // the tutorial's own counters.
        assert_eq!(sim.beings.ids, before_ids);
        assert_eq!(sim.elapsed_days, before_days);
        assert_eq!(sim.civ.tribes.len(), before_tribes);
        assert_eq!(sim.civ.tribes[0].buildings.len(), before_buildings);
        assert_eq!(sim.civ.tribes[0].tech.completed_mask(), before_tech);
    }

    #[test]
    fn tutorial_objectives_are_reachable_in_a_normal_world() {
        // The constructed fixture above proves the state machine. This bounded
        // real-world run proves the predicates are reachable without cheats:
        // a normal settlement builds a home and a farm and completes a
        // technology within the same 50-year envelope the scenario checks use.
        let mut sim = Simulation::new_fresh(0x7A17_0099);
        sim.max_beings = 260;
        sim.cpu_pressure = 0.0;
        for _ in 0..45 {
            sim.time_scale = 365.25 / 0.05;
            sim.cpu_pressure = 0.0;
            sim.advance(0.05);
            let found = sim.civ.tribes.iter().find_map(|t| {
                let homes: u16 = [BuildingKind::Hut, BuildingKind::House, BuildingKind::Estate]
                    .iter()
                    .map(|k| t.operational_buildings(*k))
                    .sum();
                if homes > 0
                    && t.operational_buildings(BuildingKind::FarmPlot) > 0
                    && t.tech.completed_count() > 0
                    && t.member_count >= STABLE_POPULATION_MIN
                    && t.food_stock > 0.0
                {
                    Some(t.id)
                } else {
                    None
                }
            });
            if let Some(tribe_id) = found {
                let probe = TutorialProbe::from_sim(&sim, None, Some(tribe_id), false);
                assert!(probe.objective_met(TutorialObjective::Shelter));
                assert!(probe.objective_met(TutorialObjective::FirstTech));
                assert!(probe.objective_met(TutorialObjective::Farm));
                assert!(
                    probe.objective_met(TutorialObjective::StablePopulation),
                    "stable village predicate was not met: {}",
                    probe.current_value(TutorialObjective::StablePopulation)
                );
                return;
            }
        }
        panic!("a normal world never produced a housed, farmed, food-positive village with a technology");
    }

    #[test]
    fn tutorial_probe_reports_real_live_values() {
        let mut sim = fixture(0x7A17_0006);
        let mut tribe = blank_tribe(1, 22, 100.0, 100.0);
        tribe.buildings = vec![completed(601, BuildingKind::Hut, 96.0, 100.0)];
        sim.civ.tribes.push(tribe);
        let selected = anchor_citizen_at_water(&mut sim, 1);
        let p = probe(&sim, selected);

        assert_eq!(p.world_population, sim.beings.len());
        assert_eq!(p.focus_population, 22);
        assert_eq!(p.operational_homes, 1);
        assert_eq!(p.operational_farms, 0);
        assert_eq!(p.completed_techs, 0);
        let water = p
            .nearest_water_tiles
            .expect("citizen is one tile from water");
        assert!(water <= 2.0, "water distance was {water}");
        assert!(p.citizen_food.is_some());
        assert!(p.citizen_hunger.is_some(), "live autonomy mind must exist");
        assert!(p
            .current_value(TutorialObjective::Shelter)
            .contains("1 home"));
    }
}
