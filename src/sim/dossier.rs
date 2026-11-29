//! Read-only, presentation-ready dossiers for the inspector.
//!
//! Nothing in this module mutates the simulation. Every value is derived from
//! state that already exists in [`BeingsWorld`], [`crate::sim::autonomy`],
//! [`crate::sim::innovation`], [`CivilizationSystem`] or [`FaunaWorld`]. The
//! module exists so the UI can render a rich entity card without duplicating
//! (and accidentally drifting from) the simulation's own formulas.
//!
//! Bounds are deliberate: worries are capped at 5, skills at 8, relationships
//! at 6 and biography lines at 8, so one dossier can never grow without limit.

use crate::sim::autonomy::{role_index, Aspiration, BeingMind, Goal};
use crate::sim::beings::{BeingsWorld, InteriorActivity};
use crate::sim::civilization::{CitizenRole, CivilizationSystem};
use crate::sim::fauna::{FaunaState, FaunaWorld, SpatialGrid, Species};
use crate::sim::innovation::Experiment;
use crate::sim::tech::TechEra;

const MAX_WORRIES: usize = 5;
const MAX_SKILLS: usize = 8;
const MAX_RELATIONSHIPS: usize = 6;
const MAX_BIOGRAPHY: usize = 8;
const MAX_TRAITS: usize = 6;
/// The autonomy layer clamps every goal weight to this maximum. Keeping the
/// same scale makes the dossier values directly comparable with a 0..1 bar.
/// Public so presentation code can show the raw weight behind a normalized one.
pub const GOAL_WEIGHT_MAX: f32 = 2.60;
/// `role_affinity` is clamped to this maximum by `practice_role`.
const ROLE_AFFINITY_MAX: f32 = 1.80;

/// One human-readable pressure on a being.
#[derive(Clone, Debug, PartialEq)]
pub struct Worry {
    pub label: String,
    /// 0..1, higher is more urgent.
    pub severity: f32,
}

/// One learned skill or role disposition.
#[derive(Clone, Debug, PartialEq)]
pub struct SkillLine {
    pub name: String,
    /// 0..1.
    pub level: f32,
}

/// One remembered person.
#[derive(Clone, Debug, PartialEq)]
pub struct RelLine {
    pub kind: String,
    pub name: String,
    /// 0..1.
    pub bond: f32,
}

/// Full dossier for one living citizen.
#[derive(Clone, Debug, PartialEq)]
pub struct BeingDossier {
    pub name: String,
    pub role: String,
    /// Tribe name plus its current era, e.g. `"Verdant Tribe (Agriculture)"`.
    pub tribe: String,
    pub age_days: f32,
    pub status: String,
    pub worries: Vec<Worry>,
    /// 0..100.
    pub education_pct: f32,
    /// 0..100. Derived exactly like the civilization layer:
    /// `0.15 + 0.85 * education_level`.
    pub literacy_pct: f32,
    /// 0..1. Normalized weight of the learned `Learn` goal (`weight / 2.6`).
    pub learn_weight: f32,
    pub skills: Vec<SkillLine>,
    pub traits: Vec<String>,
    pub aspiration: String,
    /// `(goal name, normalized weight 0..1)`, strongest first.
    pub goals: Vec<(String, f32)>,
    pub relationships: Vec<RelLine>,
    pub biography: Vec<String>,
    pub health_summary: String,
    pub inventory_summary: String,
    pub wealth: f32,
    /// 0..100 of `energy / max_energy`.
    pub energy_pct: f32,
    /// 0..100 social wellbeing, i.e. `1 - social_need`. Low means lonely.
    pub social_pct: f32,
}

/// Read-only dossier for one animal.
#[derive(Clone, Debug, PartialEq)]
pub struct FaunaDossier {
    pub name: String,
    pub species: String,
    pub diet: String,
    pub age_days: f32,
    pub state: String,
    /// 0..100.
    pub energy_pct: f32,
    /// 0..100. Fauna has no separate health pool; this mirrors the energy
    /// fraction because energy is the animal's only vitality resource.
    pub health_pct: f32,
    pub group: String,
    pub position: (f32, f32),
    pub threats: Vec<String>,
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Build a dossier from live simulation state. Out-of-range indices return a
/// safe, empty dossier instead of panicking (the UI may race a death/removal).
pub fn being_dossier(beings: &BeingsWorld, civ: &CivilizationSystem, idx: usize) -> BeingDossier {
    let Some(name) = beings.names.get(idx).cloned() else {
        return empty_being_dossier();
    };

    let mind = mind_for(beings, idx);
    let energy = beings.energy.get(idx).copied().unwrap_or(0.0);
    let max_energy = beings
        .max_energy
        .get(idx)
        .copied()
        .unwrap_or(1.0)
        .max(0.001);
    let energy_frac = (energy / max_energy).clamp(0.0, 1.0);
    let health = beings.health_at(idx);
    let wounds = beings.wounds_at(idx);
    let bleeding = beings.bleeding_at(idx);
    let pain = beings.pain_at(idx);
    let shock = beings.shock_at(idx);
    let social_need = beings.social_need.get(idx).copied().unwrap_or(0.0);
    let infection = beings.infection_strain.get(idx).copied().flatten();
    let infection_days = beings.infection_days.get(idx).copied().unwrap_or(0.0);
    let food_inv = beings.food_inv.get(idx).copied().unwrap_or(0.0);

    let role = beings
        .role
        .get(idx)
        .copied()
        .unwrap_or(CitizenRole::Forager);
    let tribe = beings
        .tribe_id
        .get(idx)
        .copied()
        .flatten()
        .and_then(|tid| civ.tribes.iter().find(|t| t.id == tid));
    let tribe_line = match tribe {
        Some(t) => format!("{} ({})", t.name, era_label(t.era)),
        None => "Unaffiliated".to_string(),
    };

    let age_days = beings.age_days.get(idx).copied().unwrap_or(0.0);
    let wealth = beings.wealth.get(idx).copied().unwrap_or(0.0);
    let education = beings.education_level.get(idx).copied().unwrap_or(0.0);
    let education_pct = (education * 100.0).clamp(0.0, 100.0);
    // The civilization layer defines literacy from education as
    // `0.15 + 0.85 * education` (see `CivilizationSystem::step`).
    let literacy_pct = ((0.15 + education.clamp(0.0, 1.0) * 0.85) * 100.0).clamp(0.0, 100.0);

    let goals = goal_lines(mind);
    let learn_weight = goal_level(mind, Goal::Learn);

    let worries = being_worries(
        beings,
        idx,
        mind,
        energy_frac,
        food_inv,
        health,
        wounds,
        bleeding,
        pain,
        social_need,
        infection,
        infection_days,
        tribe.map(|t| t.food_stock),
    );

    BeingDossier {
        name,
        role: role.name().to_string(),
        tribe: tribe_line,
        age_days,
        status: being_status(beings, civ, idx, health, energy_frac, infection),
        worries,
        education_pct,
        literacy_pct,
        learn_weight,
        skills: being_skills(beings, idx, mind),
        traits: being_traits(beings, idx, mind, age_days, education, wealth),
        aspiration: mind
            .map(|m| m.aspiration)
            .unwrap_or(Aspiration::Steward)
            .name()
            .to_string(),
        goals,
        relationships: being_relationships(beings, mind),
        biography: being_biography(beings, idx),
        health_summary: health_summary(
            beings, idx, health, wounds, bleeding, pain, shock, infection,
        ),
        inventory_summary: inventory_summary(beings, idx),
        wealth,
        energy_pct: (energy_frac * 100.0).clamp(0.0, 100.0),
        social_pct: ((1.0 - social_need.clamp(0.0, 1.0)) * 100.0).clamp(0.0, 100.0),
    }
}

/// Build an animal dossier from live fauna state. Out-of-range indices return a
/// safe, empty dossier.
pub fn fauna_dossier(fauna: &FaunaWorld, idx: usize) -> FaunaDossier {
    let (Some(&id), Some(&sp)) = (fauna.ids.get(idx), fauna.species.get(idx)) else {
        return empty_fauna_dossier();
    };

    let energy = fauna.energy.get(idx).copied().unwrap_or(0.0);
    let max_energy = fauna.max_energy.get(idx).copied().unwrap_or(1.0).max(0.001);
    let energy_frac = (energy / max_energy).clamp(0.0, 1.0);
    let age_days = fauna.age_days.get(idx).copied().unwrap_or(0.0);
    let state = fauna
        .state
        .get(idx)
        .copied()
        .unwrap_or(FaunaState::Wandering);
    let x = fauna.x.get(idx).copied().unwrap_or(0.0);
    let y = fauna.y.get(idx).copied().unwrap_or(0.0);

    let nearby_same = count_nearby(fauna, idx, sp, 20.0, false);
    let nearby_predators = count_nearby(fauna, idx, sp, 24.0, true);
    let group = if nearby_same == 0 {
        "Solitary".to_string()
    } else {
        format!("{} of {}", group_noun(sp), nearby_same + 1)
    };

    let max_age = if sp.is_predator() { 220.0 } else { 190.0 };
    let mut threats = Vec::new();
    if energy <= 0.0 {
        threats.push("Collapsing".to_string());
    }
    if state == FaunaState::Fleeing {
        threats.push("Hunted".to_string());
    }
    if nearby_predators > 0 {
        threats.push("Predators nearby".to_string());
    }
    if energy_frac < 0.30 {
        threats.push("Starving".to_string());
    }
    if age_days > max_age * 0.85 {
        threats.push("Old age".to_string());
    }
    threats.truncate(MAX_WORRIES);

    FaunaDossier {
        name: format!("{} #{}", short_species(sp), id),
        species: sp.name().to_string(),
        diet: diet_for(sp).to_string(),
        age_days,
        state: state.name().to_string(),
        energy_pct: (energy_frac * 100.0).clamp(0.0, 100.0),
        // Fauna has no separate health pool. Energy is the only vitality
        // resource in the simulation (an animal dies at energy <= 0), so this
        // is the honest mapping rather than an invented number.
        health_pct: (energy_frac * 100.0).clamp(0.0, 100.0),
        group,
        position: (x, y),
        threats,
    }
}

// ---------------------------------------------------------------------------
// Being helpers
// ---------------------------------------------------------------------------

fn empty_being_dossier() -> BeingDossier {
    BeingDossier {
        name: "Unknown".to_string(),
        role: "Unknown".to_string(),
        tribe: "Unaffiliated".to_string(),
        age_days: 0.0,
        status: "Unknown".to_string(),
        worries: Vec::new(),
        education_pct: 0.0,
        literacy_pct: 0.0,
        learn_weight: 0.0,
        skills: Vec::new(),
        traits: Vec::new(),
        aspiration: "None".to_string(),
        goals: Vec::new(),
        relationships: Vec::new(),
        biography: Vec::new(),
        health_summary: "No data".to_string(),
        inventory_summary: "No data".to_string(),
        wealth: 0.0,
        energy_pct: 0.0,
        social_pct: 0.0,
    }
}

fn empty_fauna_dossier() -> FaunaDossier {
    FaunaDossier {
        name: "Unknown animal".to_string(),
        species: "Unknown".to_string(),
        diet: "Unknown".to_string(),
        age_days: 0.0,
        state: "Unknown".to_string(),
        energy_pct: 0.0,
        health_pct: 0.0,
        group: "Unknown".to_string(),
        position: (0.0, 0.0),
        threats: Vec::new(),
    }
}

/// The autonomy mind is row-aligned with the being arrays. The owner-id check
/// keeps a stale or partially restored row from producing another person's
/// inner life.
fn mind_for<'a>(beings: &'a BeingsWorld, idx: usize) -> Option<&'a BeingMind> {
    let id = *beings.ids.get(idx)?;
    beings.autonomy.mind(idx).filter(|m| m.owner_id == id)
}

fn goal_level(mind: Option<&BeingMind>, goal: Goal) -> f32 {
    mind.map(|m| m.goals[goal.index()] / GOAL_WEIGHT_MAX)
        .unwrap_or(0.0)
        .clamp(0.0, 1.0)
}

fn goal_lines(mind: Option<&BeingMind>) -> Vec<(String, f32)> {
    let Some(mind) = mind else {
        return Vec::new();
    };
    let mut goals: Vec<(String, f32)> = Goal::ALL
        .iter()
        .map(|&g| (g.name().to_string(), goal_level(Some(mind), g)))
        .collect();
    goals.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    goals
}

fn push_worry(worries: &mut Vec<Worry>, label: &str, severity: f32) {
    if severity > 0.05 {
        worries.push(Worry {
            label: label.to_string(),
            severity: severity.clamp(0.0, 1.0),
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn being_worries(
    beings: &BeingsWorld,
    idx: usize,
    mind: Option<&BeingMind>,
    energy_frac: f32,
    food_inv: f32,
    health: f32,
    wounds: f32,
    bleeding: f32,
    pain: f32,
    social_need: f32,
    infection: Option<u32>,
    infection_days: f32,
    tribe_food: Option<f32>,
) -> Vec<Worry> {
    let mut worries = Vec::new();

    let food_frac = (food_inv / 8.0).clamp(0.0, 1.0);
    let hunger = mind
        .map(|m| m.needs.hunger)
        .unwrap_or(0.0)
        .max((1.0 - food_frac) * 0.60);
    if hunger > 0.30 {
        push_worry(&mut worries, "Hungry", hunger);
    }

    let exhaustion = (1.0 - energy_frac).clamp(0.0, 1.0);
    if exhaustion > 0.30 {
        push_worry(&mut worries, "Exhausted", exhaustion);
    }

    let lonely = social_need
        .clamp(0.0, 1.0)
        .max(mind.map(|m| m.needs.belonging).unwrap_or(0.0));
    if lonely > 0.45 {
        push_worry(&mut worries, "Lonely", lonely);
    }

    let wound = (1.0 - health).max(wounds).max(bleeding * 1.2);
    if wound > 0.18 {
        push_worry(&mut worries, "Wounded", wound);
    }
    if bleeding > 0.20 {
        push_worry(&mut worries, "Bleeding", bleeding);
    }
    if pain > 0.28 {
        push_worry(&mut worries, "In pain", pain);
    }

    let safety = mind.map(|m| m.needs.safety).unwrap_or(0.0);
    if safety > 0.35 {
        push_worry(&mut worries, "In danger", safety);
    }

    if infection.is_some() {
        let severity = (0.40 + infection_days / 6.0).clamp(0.0, 0.95);
        push_worry(&mut worries, "Sick", severity);
    }

    if beings.home_id.get(idx).copied().flatten().is_none() {
        push_worry(&mut worries, "Homeless", 0.55);
    }

    if let Some(stock) = tribe_food {
        if stock <= 0.5 {
            push_worry(&mut worries, "Food stores empty", 0.80);
        } else if stock < 12.0 {
            push_worry(
                &mut worries,
                "Food stores low",
                ((1.0 - stock / 12.0) * 0.60).clamp(0.0, 1.0),
            );
        }
    }

    worries.sort_by(|a, b| {
        b.severity
            .total_cmp(&a.severity)
            .then_with(|| a.label.cmp(&b.label))
    });
    worries.truncate(MAX_WORRIES);
    worries
}

fn being_status(
    beings: &BeingsWorld,
    civ: &CivilizationSystem,
    idx: usize,
    health: f32,
    energy_frac: f32,
    infection: Option<u32>,
) -> String {
    if let Some(bid) = beings.inside_building.get(idx).copied().flatten() {
        let activity = beings
            .interior_activity
            .get(idx)
            .copied()
            .unwrap_or(InteriorActivity::Idle)
            .name();
        if beings.inside_home.get(idx).copied().unwrap_or(false) {
            return format!("{} at home", activity);
        }
        if let Some(place) = building_label_for(civ, bid) {
            return format!("{} at the {}", activity, place);
        }
        return format!("{} indoors", activity);
    }

    if beings.studying_at_school.get(idx).copied().unwrap_or(false) {
        let place = beings
            .school_building_id
            .get(idx)
            .copied()
            .flatten()
            .and_then(|bid| building_label_for(civ, bid))
            .unwrap_or("school");
        return if place == "school" {
            "Studying at school".to_string()
        } else {
            format!("Studying at the {}", place)
        };
    }

    if beings.working.get(idx).copied().unwrap_or(false) {
        if let Some(place) = beings
            .work_id
            .get(idx)
            .copied()
            .flatten()
            .and_then(|bid| building_label_for(civ, bid))
        {
            return format!("Working at the {}", place);
        }
        return "Working".to_string();
    }

    if infection.is_some() {
        return "Fighting an illness".to_string();
    }
    if health < 0.35 {
        return "Recovering from wounds".to_string();
    }
    if energy_frac < 0.20 {
        return "Exhausted".to_string();
    }
    if let Some(intent) = beings.autonomy.cached_intent(idx) {
        return action_status(intent.action).to_string();
    }
    "Idle".to_string()
}

fn action_status(action: crate::sim::autonomy::Action) -> &'static str {
    use crate::sim::autonomy::Action;
    match action {
        Action::Rest => "Resting",
        Action::Study => "Studying",
        Action::Work => "Working",
        Action::Forage => "Foraging",
        Action::Build => "Building",
        Action::Socialize => "Socializing",
        Action::Explore => "Exploring",
        Action::SeekStatus => "Seeking status",
    }
}

fn being_skills(beings: &BeingsWorld, idx: usize, mind: Option<&BeingMind>) -> Vec<SkillLine> {
    let mut skills = Vec::new();

    if let Some(mind) = mind {
        for role in [
            CitizenRole::Forager,
            CitizenRole::Builder,
            CitizenRole::Scholar,
            CitizenRole::Healer,
        ] {
            let level = (mind.role_affinity[role_index(role)] / ROLE_AFFINITY_MAX).clamp(0.0, 1.0);
            skills.push(SkillLine {
                name: role.name().to_string(),
                level,
            });
        }
    }

    if let Some(im) = beings.innovation.mind(idx) {
        for exp in Experiment::ALL {
            let level = im.competence[exp.index()].clamp(0.0, 1.0);
            if level > 0.02 {
                skills.push(SkillLine {
                    name: title_case(exp.label()),
                    level,
                });
            }
        }
    }

    skills.sort_by(|a, b| {
        b.level
            .total_cmp(&a.level)
            .then_with(|| a.name.cmp(&b.name))
    });
    skills.truncate(MAX_SKILLS);
    skills
}

fn being_traits(
    beings: &BeingsWorld,
    idx: usize,
    mind: Option<&BeingMind>,
    age_days: f32,
    education: f32,
    wealth: f32,
) -> Vec<String> {
    let mut traits = Vec::new();
    if let Some(p) = beings.personality.get(idx) {
        traits.push(p.name().to_string());
    }

    if beings.ambition_score(idx) >= 0.55 {
        push_unique(&mut traits, "Ambitious");
    }
    if education >= 0.60 {
        push_unique(&mut traits, "Learned");
    }
    let discoveries = beings.discoveries.get(idx).copied().unwrap_or(0);
    let attempts = beings.innovation.mind(idx).map(|m| m.attempts).unwrap_or(0);
    if discoveries.count_ones() >= 2 || attempts >= 3 {
        push_unique(&mut traits, "Inventive");
    }
    if beings.affection.get(idx).copied().unwrap_or(0.0) >= 0.60 {
        push_unique(&mut traits, "Compassionate");
    }
    if mind.map(|m| m.needs.grievance).unwrap_or(0.0) >= 0.50 {
        push_unique(&mut traits, "Resentful");
    }
    if age_days >= 120.0 {
        push_unique(&mut traits, "Seasoned");
    }
    if wealth >= 20.0 {
        push_unique(&mut traits, "Prosperous");
    }

    traits.truncate(MAX_TRAITS);
    traits
}

fn being_relationships(beings: &BeingsWorld, mind: Option<&BeingMind>) -> Vec<RelLine> {
    let Some(mind) = mind else {
        return Vec::new();
    };

    let mut lines: Vec<RelLine> = mind
        .memory
        .people
        .iter()
        .map(|p| {
            let name = beings
                .index_of_id(p.id)
                .and_then(|i| beings.names.get(i).cloned())
                .unwrap_or_else(|| format!("Citizen #{}", p.id));
            let kind = match p.shared_goal {
                Some(g) => format!("Ally ({})", g.name()),
                None => "Known".to_string(),
            };
            RelLine {
                kind,
                name,
                bond: p.affinity.clamp(0.0, 1.0),
            }
        })
        .collect();

    lines.sort_by(|a, b| b.bond.total_cmp(&a.bond).then_with(|| a.name.cmp(&b.name)));
    lines.truncate(MAX_RELATIONSHIPS);
    lines
}

fn being_biography(beings: &BeingsWorld, idx: usize) -> Vec<String> {
    let mut bio: Vec<String> = beings
        .bios
        .get(idx)
        .map(|b| b.iter().cloned().collect())
        .unwrap_or_default();
    if bio.len() > MAX_BIOGRAPHY {
        bio.drain(0..bio.len() - MAX_BIOGRAPHY);
    }
    bio
}

#[allow(clippy::too_many_arguments)]
fn health_summary(
    beings: &BeingsWorld,
    idx: usize,
    health: f32,
    wounds: f32,
    bleeding: f32,
    pain: f32,
    shock: f32,
    infection: Option<u32>,
) -> String {
    let mut parts = Vec::new();
    if let Some(injuries) = beings.injuries_at(idx) {
        let n = injuries.len();
        if n == 1 {
            parts.push("1 injury".to_string());
        } else if n > 1 {
            parts.push(format!("{} injuries", n));
        }
    }
    if bleeding > 0.05 {
        parts.push("bleeding".to_string());
    }
    if wounds > 0.05 {
        parts.push("wounded".to_string());
    }
    if pain > 0.15 {
        parts.push("in pain".to_string());
    }
    if shock > 0.20 {
        parts.push("in shock".to_string());
    }
    if infection.is_some() {
        parts.push("infected".to_string());
    }
    if health < 0.35 {
        parts.push("critical".to_string());
    }

    let pct = (health.clamp(0.0, 1.0) * 100.0).round();
    if parts.is_empty() {
        format!("Health {:.0}% - stable", pct)
    } else {
        format!("Health {:.0}% - {}", pct, parts.join(", "))
    }
}

fn inventory_summary(beings: &BeingsWorld, idx: usize) -> String {
    let mut parts = Vec::new();
    let mut add = |label: &str, value: f32| {
        if value > 0.05 {
            parts.push(format!("{} {:.1}", label, value));
        }
    };
    add("food", beings.food_inv.get(idx).copied().unwrap_or(0.0));
    add("wood", beings.wood_inv.get(idx).copied().unwrap_or(0.0));
    add("ore", beings.ore_inv.get(idx).copied().unwrap_or(0.0));
    add("goods", beings.goods_inv.get(idx).copied().unwrap_or(0.0));
    add(
        "materials",
        beings.carried_mats.get(idx).copied().unwrap_or(0.0),
    );
    if beings.has_tool.get(idx).copied().unwrap_or(false) {
        parts.push("carrying a tool".to_string());
    }

    if parts.is_empty() {
        "Empty-handed".to_string()
    } else {
        parts.join(", ")
    }
}

// ---------------------------------------------------------------------------
// Fauna helpers
// ---------------------------------------------------------------------------

fn short_species(sp: Species) -> &'static str {
    match sp {
        Species::Deer => "Deer",
        Species::Bison => "Bison",
        Species::Boar => "Boar",
        Species::Wolf => "Wolf",
        Species::Bear => "Bear",
        Species::Eagle => "Eagle",
        Species::Fish => "Fish",
    }
}

fn diet_for(sp: Species) -> &'static str {
    match sp {
        Species::Deer | Species::Bison => "Herbivore",
        Species::Boar => "Omnivore",
        Species::Wolf | Species::Bear => "Carnivore",
        Species::Eagle => "Carnivore (aerial)",
        Species::Fish => "Aquatic feeder",
    }
}

fn group_noun(sp: Species) -> &'static str {
    match sp {
        Species::Deer | Species::Bison | Species::Boar => "Herd",
        Species::Wolf => "Pack",
        Species::Bear => "Bear group",
        Species::Eagle => "Flock",
        Species::Fish => "School",
    }
}

/// Count nearby animals. When `predators_only` is set, only predators of a
/// different species count, so a wolf is not threatened by its pack mates.
fn count_nearby(
    fauna: &FaunaWorld,
    idx: usize,
    own_species: Species,
    radius: f32,
    predators_only: bool,
) -> usize {
    let Some(&x) = fauna.x.get(idx) else {
        return 0;
    };
    let Some(&y) = fauna.y.get(idx) else {
        return 0;
    };
    let r2 = radius * radius;
    let mut count = 0usize;
    for j in 0..fauna.len() {
        if j == idx {
            continue;
        }
        let Some(&other) = fauna.species.get(j) else {
            continue;
        };
        if predators_only {
            if !other.is_predator() || other == own_species {
                continue;
            }
        } else if other != own_species {
            continue;
        }
        let Some(&ox) = fauna.x.get(j) else {
            continue;
        };
        let Some(&oy) = fauna.y.get(j) else {
            continue;
        };
        let dx = SpatialGrid::wrapped_dx(x, ox);
        let dy = oy - y;
        if dx * dx + dy * dy <= r2 {
            count += 1;
        }
    }
    count
}

// ---------------------------------------------------------------------------
// Shared formatting helpers
// ---------------------------------------------------------------------------

fn era_label(era: TechEra) -> &'static str {
    let name = era.name();
    name.split_once(": ").map(|(_, rest)| rest).unwrap_or(name)
}

fn building_label_for(civ: &CivilizationSystem, id: u32) -> Option<&'static str> {
    civ.tribes
        .iter()
        .flat_map(|t| t.buildings.iter())
        .find(|b| b.id == id)
        .map(|b| building_label(b.kind))
}

fn building_label(kind: crate::sim::civilization::BuildingKind) -> &'static str {
    use crate::sim::civilization::BuildingKind;
    match kind {
        BuildingKind::Hearth => "Hearth",
        BuildingKind::Hut => "Hut",
        BuildingKind::House => "House",
        BuildingKind::Estate => "Estate",
        BuildingKind::FarmPlot => "Farm",
        BuildingKind::Barn => "Barn",
        BuildingKind::Clinic => "Clinic",
        BuildingKind::Academy => "Academy",
        BuildingKind::Workshop => "Workshop",
        BuildingKind::Lab => "Laboratory",
        BuildingKind::Market => "Market",
        BuildingKind::Launchpad => "Launchpad",
    }
}

fn push_unique(list: &mut Vec<String>, value: &str) {
    if !list.iter().any(|x| x == value) {
        list.push(value.to_string());
    }
}

fn title_case(label: &str) -> String {
    let mut chars = label.chars();
    match chars.next() {
        Some(first) => {
            let mut out: String = first.to_uppercase().collect();
            out.push_str(chars.as_str());
            out
        }
        None => String::new(),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::autonomy::{Aspiration, Goal};
    use crate::sim::beings::BeingsWorld;
    use crate::sim::civilization::CivilizationSystem;
    use crate::sim::fauna::{FaunaState, FaunaWorld, Species};
    use crate::sim::planet::Planet;

    fn worlds(seed: u64, beings: usize) -> (BeingsWorld, CivilizationSystem) {
        let planet = Planet::generate(seed);
        let beings = BeingsWorld::new(seed, &planet, beings);
        let civ = CivilizationSystem::new(seed);
        (beings, civ)
    }

    #[test]
    fn worries_follow_low_energy_and_food_and_are_sorted() {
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
        let labels: Vec<&str> = dossier.worries.iter().map(|w| w.label.as_str()).collect();
        assert!(labels.contains(&"Hungry"), "worries: {:?}", labels);
        assert!(labels.contains(&"Exhausted"), "worries: {:?}", labels);
        assert!(labels.contains(&"Lonely"), "worries: {:?}", labels);

        assert!(dossier.worries.len() <= MAX_WORRIES);
        assert!(dossier
            .worries
            .windows(2)
            .all(|w| w[0].severity >= w[1].severity));
        assert!(dossier
            .worries
            .iter()
            .all(|w| (0.0..=1.0).contains(&w.severity)));
        assert!((dossier.energy_pct - 1.0).abs() < 0.01);
        assert!((dossier.social_pct - 5.0).abs() < 0.01);
    }

    #[test]
    fn education_literacy_goals_and_aspiration_reflect_real_state() {
        let (mut beings, civ) = worlds(23, 24);
        assert!(beings.len() > 1);

        beings.education_level[1] = 0.80;
        beings.wealth[1] = 12.5;

        if let Some(mind) = beings.autonomy.mind_mut(1) {
            mind.goals[Goal::Learn.index()] = 1.95;
            mind.goals[Goal::Wealth.index()] = 2.60;
            mind.aspiration = Aspiration::Scientist;
        }

        let dossier = being_dossier(&beings, &civ, 1);
        assert!((dossier.education_pct - 80.0).abs() < 0.01);
        assert!((dossier.literacy_pct - 83.0).abs() < 0.01);
        assert!((dossier.wealth - 12.5).abs() < 0.001);
        assert_eq!(dossier.aspiration, "Scientist");

        let learn = dossier
            .goals
            .iter()
            .find(|(name, _)| name == "Learn")
            .expect("Learn goal present");
        assert!((learn.1 - 1.95 / 2.60).abs() < 0.001);
        assert!((dossier.learn_weight - 1.95 / 2.60).abs() < 0.001);
        assert!(dossier.goals.windows(2).all(|g| g[0].1 >= g[1].1));
        assert!(dossier.skills.len() <= MAX_SKILLS);
    }

    #[test]
    fn fauna_dossier_has_real_species_diet_and_state() {
        let planet = Planet::generate(7);
        let mut fauna = FaunaWorld::new(7, &planet, 40, 10);
        assert!(fauna.len() > 0);

        fauna.species[0] = Species::Wolf;
        fauna.state[0] = FaunaState::Fleeing;
        fauna.energy[0] = 20.0;
        fauna.max_energy[0] = 100.0;

        let dossier = fauna_dossier(&fauna, 0);
        assert!(dossier.species.contains("Timber Wolf"));
        assert_eq!(dossier.diet, "Carnivore");
        assert_eq!(dossier.state, "Fleeing");
        assert!((dossier.energy_pct - 20.0).abs() < 0.01);
        assert!((dossier.health_pct - 20.0).abs() < 0.01);
        assert!((dossier.age_days - fauna.age_days[0]).abs() < 0.001);
        assert_eq!(dossier.position, (fauna.x[0], fauna.y[0]));
        assert!(dossier.name.starts_with("Wolf #"));
        assert!(dossier.threats.contains(&"Hunted".to_string()));
        assert!(dossier.threats.contains(&"Starving".to_string()));
    }

    #[test]
    fn biography_and_relationships_are_bounded_and_out_of_range_is_safe() {
        let (mut beings, civ) = worlds(31, 24);
        assert!(beings.len() > 8);

        for i in 0..12 {
            beings.bios[0].push_back(format!("synthetic line {}", i));
        }
        for i in 1..8 {
            let person_id = beings.ids[i];
            beings
                .autonomy
                .remember_person(0, person_id, 0.0, 0.0, 0.9 - i as f32 * 0.05, 0.0);
        }

        let dossier = being_dossier(&beings, &civ, 0);
        assert!(dossier.biography.len() <= MAX_BIOGRAPHY);
        assert!(dossier.relationships.len() <= MAX_RELATIONSHIPS);
        assert!(dossier
            .relationships
            .windows(2)
            .all(|r| r[0].bond >= r[1].bond));

        let missing = being_dossier(&beings, &civ, usize::MAX);
        assert_eq!(missing.name, "Unknown");
        assert!(missing.worries.is_empty());
        assert!(missing.biography.is_empty());
        assert!(missing.relationships.is_empty());
        assert!(missing.skills.is_empty());
        assert!(missing.goals.is_empty());
        assert_eq!(missing.status, "Unknown");

        let planet = Planet::generate(31);
        let fauna = FaunaWorld::new(31, &planet, 8, 4);
        let missing_fauna = fauna_dossier(&fauna, usize::MAX);
        assert_eq!(missing_fauna.name, "Unknown animal");
        assert_eq!(missing_fauna.species, "Unknown");
        assert!(missing_fauna.threats.is_empty());
        assert_eq!(missing_fauna.position, (0.0, 0.0));
    }
}
