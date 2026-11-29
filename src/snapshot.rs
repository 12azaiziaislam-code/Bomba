//! Data contract between the simulation core and the 2D renderer.
//!
//! A [`WorldSnapshot`] is a read-only, plain-data view of one simulation tick.
//! It deliberately contains no references, no renderer state and no handles
//! into the simulation, so the research core can keep simulating while a
//! visualizer consumes a snapshot on another thread/frame.
//!
//! [`Simulation::snapshot`] is a pure adapter: it only reads existing state and
//! never mutates the world, accumulates RNG draws or changes behaviour. Lists
//! are sorted by stable ids so the same simulation state always yields the same
//! snapshot, independent of the internal active/dormant LOD row order.

// This wave defines the contract; the renderer adoption wave is what consumes
// it outside `cfg(test)`. Keep the build quiet until then.
#![allow(dead_code)]

use crate::sim::autonomy::Action as AutonomyAction;
use crate::sim::beings::InteriorActivity;
use crate::sim::civilization::{Building, BuildingKind, CitizenRole, CultureStyle};
use crate::sim::injury::DistressKind;
use crate::sim::planet::{Biome, GRID_H, GRID_W};
use crate::sim::social::SpeechAct;
use crate::sim::tech::TechEra;
use crate::sim::Simulation;
use std::collections::{HashMap, HashSet};

/// Symbol namespace marker for spoken-word signals. Word ids from the fixed
/// lexicon occupy `0..=255`, so distress signals start one past that range.
pub const SIGNAL_DISTRESS_BASE: u16 = 0x0100;

/// One complete render view of the world.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldSnapshot {
    /// Monotonic simulation tick counter (`Simulation::total_ticks`).
    pub tick: u64,
    /// Elapsed whole years (`elapsed_days / 365.25`).
    pub year: f64,
    /// Day of the current year in `0.0..365.25`.
    pub day: f64,
    pub agents: Vec<AgentView>,
    pub buildings: Vec<BuildingView>,
    /// Recent speech and distress signals, oldest-independent and sorted by
    /// `(from, symbol, age_days)` for deterministic replication.
    pub signals: Vec<SignalView>,
    pub env: EnvView,
}

/// A living citizen as the renderer sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct AgentView {
    /// Stable citizen id from the simulation. Never a row index.
    pub id: u64,
    pub x: f32,
    pub y: f32,
    pub role: CitizenRole,
    pub era: TechEra,
    pub culture: CultureStyle,
    pub wealth: f32,
    pub age_days: f32,
    pub skin: [u8; 3],
    pub hair: [u8; 3],
    pub has_tool: bool,
    pub health: f32,
    pub energy: f32,
    pub action: ActionView,
    pub tribe: Option<u32>,
}

/// Coarse, renderable action state derived from real simulation state.
///
/// `Birth` and `Death` exist for transient effect layers; the adapter marks the
/// final phase of a human courtship as `Birth`. Removed beings are not present
/// in a snapshot, so `Death` is only produced by the pure helper for callers
/// that build their own input row (e.g. a death animation feed).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActionView {
    Idle,
    Walk,
    Run,
    Forage,
    Build,
    Carry,
    Fight,
    Flee,
    Court,
    Birth,
    Death,
    Signal,
    Teach,
    Study,
    Craft,
    Launch,
}

/// A structure on the map. `x`/`y` are the footprint centre in world tiles and
/// `w`/`h` its full footprint size, so renderers never need to guess scale.
#[derive(Clone, Debug, PartialEq)]
pub struct BuildingView {
    pub id: u32,
    pub kind: BuildingKind,
    pub tribe: u32,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    /// Construction progress in `0.0..=1.0`.
    pub progress: f32,
    pub completed: bool,
}

/// A speech or distress signal emitted into the world.
///
/// `symbol` is namespaced: values below [`SIGNAL_DISTRESS_BASE`] are spoken
/// word ids from the fixed lexicon (`0..=255`); values at or above it encode a
/// [`DistressKind`] as `SIGNAL_DISTRESS_BASE + kind as u16`.
#[derive(Clone, Debug, PartialEq)]
pub struct SignalView {
    pub from: u64,
    pub x: f32,
    pub y: f32,
    pub symbol: u16,
    /// Days since emission. Fresh speech is `0.0`.
    pub age_days: f32,
}

/// Terrain layers the renderer needs, in row-major `width * height` order.
#[derive(Clone, Debug, PartialEq)]
pub struct EnvView {
    pub width: usize,
    pub height: usize,
    /// [`Biome`] discriminant (`0..=10`, declaration order in `sim::planet`).
    pub biome: Vec<u8>,
    /// Active fire intensity per tile (`0.0..=1.0`).
    pub fire: Vec<f32>,
    /// Local flood/standing water depth proxy per tile (`0.0..=1.0`).
    pub water: Vec<f32>,
    /// Surface temperature in degrees Celsius.
    pub temperature: Vec<f32>,
}

/// Everything the pure action mapper is allowed to consult. Kept free of
/// references so it can be unit-tested as a truth table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActionInputs {
    pub dead: bool,
    pub birthing: bool,
    pub courting: bool,
    pub fleeing: bool,
    pub fighting: bool,
    pub launching: bool,
    pub speaking: bool,
    pub teaching: bool,
    pub inside_home: bool,
    /// The kind of building the citizen is inside, if any.
    pub inside_kind: Option<BuildingKind>,
    pub interior: InteriorActivity,
    pub studying: bool,
    pub working: bool,
    pub build_intent: bool,
    pub carrying: bool,
    pub sprinting: bool,
    pub foraging: bool,
    pub has_tool: bool,
}

/// Pure action derivation. Priority: terminal events, courtship, combat,
/// launches, speech, interiors, then exterior work and locomotion.
pub fn action_view(inputs: ActionInputs) -> ActionView {
    if inputs.dead {
        return ActionView::Death;
    }
    if inputs.birthing {
        return ActionView::Birth;
    }
    if inputs.courting {
        return ActionView::Court;
    }
    if inputs.fleeing {
        return ActionView::Flee;
    }
    if inputs.fighting {
        return ActionView::Fight;
    }
    if inputs.launching {
        return ActionView::Launch;
    }
    if inputs.speaking {
        return if inputs.teaching {
            ActionView::Teach
        } else {
            ActionView::Signal
        };
    }
    if inputs.inside_home {
        return match inputs.interior {
            InteriorActivity::Resting => ActionView::Idle,
            InteriorActivity::Studying => ActionView::Study,
            InteriorActivity::Working => workplace_action(None, inputs.has_tool),
            InteriorActivity::Idle => ActionView::Idle,
        };
    }
    if let Some(kind) = inputs.inside_kind {
        return match inputs.interior {
            InteriorActivity::Resting => ActionView::Idle,
            InteriorActivity::Studying => ActionView::Study,
            InteriorActivity::Working => workplace_action(Some(kind), inputs.has_tool),
            InteriorActivity::Idle => ActionView::Idle,
        };
    }
    if inputs.studying {
        return ActionView::Study;
    }
    if inputs.build_intent {
        return ActionView::Build;
    }
    if inputs.carrying {
        return ActionView::Carry;
    }
    if inputs.working {
        return if inputs.has_tool {
            ActionView::Craft
        } else {
            ActionView::Build
        };
    }
    if inputs.foraging {
        return ActionView::Forage;
    }
    if inputs.sprinting {
        return ActionView::Run;
    }
    ActionView::Walk
}

fn workplace_action(kind: Option<BuildingKind>, has_tool: bool) -> ActionView {
    match kind {
        Some(BuildingKind::FarmPlot) => ActionView::Forage,
        Some(BuildingKind::Lab) | Some(BuildingKind::Academy) => ActionView::Study,
        Some(BuildingKind::Workshop) => {
            if has_tool {
                ActionView::Craft
            } else {
                ActionView::Build
            }
        }
        Some(BuildingKind::Clinic) => {
            if has_tool {
                ActionView::Craft
            } else {
                ActionView::Idle
            }
        }
        Some(BuildingKind::Launchpad) => ActionView::Launch,
        Some(BuildingKind::Barn) | Some(BuildingKind::Market) => ActionView::Carry,
        Some(BuildingKind::Hearth)
        | Some(BuildingKind::Hut)
        | Some(BuildingKind::House)
        | Some(BuildingKind::Estate) => ActionView::Idle,
        // Home work or an unknown structure: tools distinguish crafting from
        // hauling/building labour.
        None => {
            if has_tool {
                ActionView::Craft
            } else {
                ActionView::Build
            }
        }
    }
}

/// Map a [`Biome`] to its stable contract byte.
pub fn biome_code(biome: Biome) -> u8 {
    match biome {
        Biome::DeepOcean => 0,
        Biome::ShallowWater => 1,
        Biome::Beach => 2,
        Biome::Desert => 3,
        Biome::Savanna => 4,
        Biome::Grassland => 5,
        Biome::Forest => 6,
        Biome::Taiga => 7,
        Biome::Tundra => 8,
        Biome::Mountain => 9,
        Biome::SnowPeak => 10,
    }
}

/// Map one authored building onto the renderer contract.
pub fn building_view(tribe: u32, building: &Building) -> BuildingView {
    let (x, y) = building.footprint.center();
    BuildingView {
        id: building.id,
        kind: building.kind,
        tribe,
        x,
        y,
        w: building.footprint.w as f32,
        h: building.footprint.h as f32,
        progress: building.progress().clamp(0.0, 1.0),
        completed: building.is_complete(),
    }
}

fn wrapped_dx(from: f32, to: f32) -> f32 {
    let w = GRID_W as f32;
    let mut dx = to - from;
    if dx > w * 0.5 {
        dx -= w;
    } else if dx < -w * 0.5 {
        dx += w;
    }
    dx
}

impl Simulation {
    /// Read-only adapter from the live simulation to the renderer contract.
    ///
    /// This never mutates simulation state and is deterministic for the same
    /// state: agents and buildings are sorted by id and signals by
    /// `(from, symbol, age_days)`.
    pub fn snapshot(&self) -> WorldSnapshot {
        let beings = &self.beings;

        // Building kind lookup is used for interior action mapping and for the
        // flattened building list.
        let mut building_kinds: HashMap<u32, BuildingKind> = HashMap::new();
        let mut buildings: Vec<BuildingView> = Vec::new();
        for tribe in &self.civ.tribes {
            for building in &tribe.buildings {
                building_kinds.insert(building.id, building.kind);
                buildings.push(building_view(tribe.id, building));
            }
        }
        buildings.sort_by_key(|b| b.id);

        // Human courtship drives Court/Birth. The final phase of a real pair
        // reads as the birth transition; no synthetic pairs are invented.
        let mut courting: HashSet<u64> = HashSet::new();
        let mut birthing: HashSet<u64> = HashSet::new();
        for pair in self.courtship.active() {
            if !pair.kind.is_human() {
                continue;
            }
            let target = if pair.progress() >= 0.85 {
                &mut birthing
            } else {
                &mut courting
            };
            target.insert(pair.a_id);
            target.insert(pair.b_id);
        }

        // Active rocket liftoffs make nearby citizens part of the launch.
        let liftoffs: Vec<(f32, f32)> = self
            .space
            .active_liftoffs
            .iter()
            .map(|l| (l.x, l.y))
            .collect();

        let mut agents: Vec<AgentView> = Vec::with_capacity(beings.len());
        for i in 0..beings.len() {
            let inside_kind = beings
                .inside_building_id(i)
                .and_then(|id| building_kinds.get(&id).copied());
            let speaking = beings.speaking[i];
            let teaching = speaking
                && beings.last_spoken[i]
                    .map(|utterance| utterance.act == SpeechAct::Teach)
                    .unwrap_or(false);
            let sprinting = beings.last_outputs[i][3] > 0.35 && beings.energy[i] > 20.0;
            let foraging = beings
                .autonomy
                .cached_intent(i)
                .map(|intent| intent.action == AutonomyAction::Forage)
                .unwrap_or(false);
            let launching = liftoffs.iter().any(|&(lx, ly)| {
                let dx = wrapped_dx(lx, beings.x[i]);
                let dy = ly - beings.y[i];
                dx * dx + dy * dy <= 8.0 * 8.0
            });
            let id = beings.ids[i];
            let inputs = ActionInputs {
                dead: false,
                birthing: birthing.contains(&id),
                courting: courting.contains(&id),
                fleeing: false,
                fighting: false,
                launching,
                speaking,
                teaching,
                inside_home: beings.inside_home[i],
                inside_kind,
                interior: beings.interior_activity[i],
                studying: beings.studying_at_school[i],
                working: beings.working[i],
                build_intent: beings.build_intent[i],
                carrying: beings.carried_mats[i] >= 0.02,
                sprinting,
                foraging,
                has_tool: beings.has_tool[i],
            };
            agents.push(AgentView {
                id,
                x: beings.x[i],
                y: beings.y[i],
                role: beings.role[i],
                era: beings.era[i],
                culture: beings.culture[i],
                wealth: beings.wealth[i],
                age_days: beings.age_days[i],
                skin: beings.genome[i].skin_tone,
                hair: beings.genome[i].hair_color,
                has_tool: beings.has_tool[i],
                health: beings.health_at(i),
                energy: beings.energy[i],
                action: action_view(inputs),
                tribe: beings.tribe_id[i],
            });
        }
        agents.sort_by_key(|a| a.id);

        let mut signals: Vec<SignalView> = Vec::new();
        for i in 0..beings.len() {
            if beings.speaking[i] {
                signals.push(SignalView {
                    from: beings.ids[i],
                    x: beings.x[i],
                    y: beings.y[i],
                    symbol: beings.spoken_word[i] as u16,
                    age_days: 0.0,
                });
            }
        }
        for event in beings.injury.distress.active() {
            signals.push(SignalView {
                from: event.source_id,
                x: event.x,
                y: event.y,
                symbol: SIGNAL_DISTRESS_BASE
                    + match event.kind {
                        DistressKind::Scream => 0,
                        DistressKind::Agonized => 1,
                        DistressKind::DeathRattle => 2,
                    },
                age_days: event.age_days.max(0.0),
            });
        }
        signals.sort_by_key(|s| (s.from, s.symbol, s.age_days.to_bits()));

        WorldSnapshot {
            tick: self.total_ticks,
            year: self.years(),
            day: self.elapsed_days.rem_euclid(365.25),
            agents,
            buildings,
            signals,
            env: EnvView {
                width: GRID_W,
                height: GRID_H,
                biome: self.planet.biome.iter().copied().map(biome_code).collect(),
                fire: self.planet.fire.clone(),
                water: self.planet.standing_water.clone(),
                temperature: self.planet.temp.clone(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::beings::BeingsWorld;
    use crate::sim::civilization::{Orientation, TileRect};

    #[test]
    fn snapshot_contains_every_living_being_with_stable_ids() {
        let sim = Simulation::new(7);
        let snap = sim.snapshot();

        assert_eq!(snap.agents.len(), sim.beings.len());
        let mut ids: Vec<u64> = snap.agents.iter().map(|a| a.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), snap.agents.len(), "agent ids must be unique");

        let mut expected: Vec<u64> = sim.beings.ids.clone();
        expected.sort_unstable();
        assert_eq!(ids, expected, "snapshot must cover every living being");

        // Sorting by id makes the contract independent of LOD row order.
        assert!(snap.agents.windows(2).all(|w| w[0].id <= w[1].id));
    }

    #[test]
    fn snapshot_is_deterministic_for_the_same_state() {
        let mut sim = Simulation::new(11);
        sim.time_scale = 200.0;
        for _ in 0..8 {
            sim.advance(0.05);
        }
        let a = sim.snapshot();
        let b = sim.snapshot();
        assert_eq!(a, b, "two reads of one state must produce one snapshot");
    }

    #[test]
    fn action_mapping_truth_table() {
        let base = ActionInputs {
            interior: InteriorActivity::Idle,
            ..Default::default()
        };
        assert_eq!(action_view(base), ActionView::Walk);

        let with = |f: fn(&mut ActionInputs)| {
            let mut i = base;
            f(&mut i);
            action_view(i)
        };

        assert_eq!(with(|i| i.dead = true), ActionView::Death);
        assert_eq!(with(|i| i.birthing = true), ActionView::Birth);
        assert_eq!(with(|i| i.courting = true), ActionView::Court);
        assert_eq!(with(|i| i.fleeing = true), ActionView::Flee);
        assert_eq!(with(|i| i.fighting = true), ActionView::Fight);
        assert_eq!(with(|i| i.launching = true), ActionView::Launch);
        assert_eq!(with(|i| i.speaking = true), ActionView::Signal);
        assert_eq!(
            with(|i| {
                i.speaking = true;
                i.teaching = true;
            }),
            ActionView::Teach
        );

        // Interiors.
        assert_eq!(
            with(|i| {
                i.inside_home = true;
                i.interior = InteriorActivity::Resting;
            }),
            ActionView::Idle
        );
        assert_eq!(
            with(|i| {
                i.inside_home = true;
                i.interior = InteriorActivity::Studying;
            }),
            ActionView::Study
        );
        assert_eq!(
            with(|i| {
                i.inside_home = true;
                i.interior = InteriorActivity::Working;
                i.has_tool = true;
            }),
            ActionView::Craft
        );
        assert_eq!(
            with(|i| {
                i.inside_home = true;
                i.interior = InteriorActivity::Working;
            }),
            ActionView::Build
        );
        assert_eq!(
            with(|i| {
                i.inside_kind = Some(BuildingKind::FarmPlot);
                i.interior = InteriorActivity::Working;
            }),
            ActionView::Forage
        );
        assert_eq!(
            with(|i| {
                i.inside_kind = Some(BuildingKind::Academy);
                i.interior = InteriorActivity::Working;
            }),
            ActionView::Study
        );
        assert_eq!(
            with(|i| {
                i.inside_kind = Some(BuildingKind::Lab);
                i.interior = InteriorActivity::Working;
            }),
            ActionView::Study
        );
        assert_eq!(
            with(|i| {
                i.inside_kind = Some(BuildingKind::Workshop);
                i.interior = InteriorActivity::Working;
            }),
            ActionView::Build
        );
        assert_eq!(
            with(|i| {
                i.inside_kind = Some(BuildingKind::Workshop);
                i.interior = InteriorActivity::Working;
                i.has_tool = true;
            }),
            ActionView::Craft
        );
        assert_eq!(
            with(|i| {
                i.inside_kind = Some(BuildingKind::Market);
                i.interior = InteriorActivity::Working;
            }),
            ActionView::Carry
        );

        // Exterior activities.
        assert_eq!(with(|i| i.studying = true), ActionView::Study);
        assert_eq!(with(|i| i.build_intent = true), ActionView::Build);
        assert_eq!(with(|i| i.carrying = true), ActionView::Carry);
        assert_eq!(with(|i| i.working = true), ActionView::Build);
        assert_eq!(
            with(|i| {
                i.working = true;
                i.has_tool = true;
            }),
            ActionView::Craft
        );
        assert_eq!(with(|i| i.foraging = true), ActionView::Forage);
        assert_eq!(with(|i| i.sprinting = true), ActionView::Run);
    }

    #[test]
    fn building_footprint_is_mapped_from_authoritative_rect() {
        let rect = TileRect::new(4, 6, 5, 3);
        let building = Building::completed(42, BuildingKind::Lab, rect, Orientation::South);
        let view = building_view(7, &building);

        assert_eq!(view.id, 42);
        assert_eq!(view.kind, BuildingKind::Lab);
        assert_eq!(view.tribe, 7);
        assert_eq!((view.x, view.y), (6.5, 7.5));
        assert_eq!((view.w, view.h), (5.0, 3.0));
        assert!((view.progress - 1.0).abs() < 1e-6);
        assert!(view.completed);
    }

    #[test]
    fn empty_world_snapshot_does_not_panic() {
        let mut sim = Simulation::new(3);
        sim.beings = BeingsWorld::new(3, &sim.planet, 0);

        let snap = sim.snapshot();
        assert!(snap.agents.is_empty());
        assert!(snap.buildings.is_empty());
        assert!(snap.signals.is_empty());
        assert_eq!(snap.env.width, GRID_W);
        assert_eq!(snap.env.height, GRID_H);
        assert_eq!(snap.env.biome.len(), GRID_W * GRID_H);
        assert_eq!(snap.env.fire.len(), GRID_W * GRID_H);
        assert_eq!(snap.env.water.len(), GRID_W * GRID_H);
        assert_eq!(snap.env.temperature.len(), GRID_W * GRID_H);
    }

    #[test]
    fn speech_becomes_a_namespaced_signal() {
        let mut sim = Simulation::new(5);
        sim.beings.speaking[0] = true;
        sim.beings.spoken_word[0] = 42;
        sim.beings.last_spoken[0] = None;
        let id = sim.beings.ids[0];

        let snap = sim.snapshot();
        let signal = snap
            .signals
            .iter()
            .find(|s| s.from == id && s.symbol < SIGNAL_DISTRESS_BASE)
            .expect("speaking citizen must emit a speech signal");
        assert_eq!(signal.symbol, 42);
        assert_eq!(signal.age_days, 0.0);
    }
}
