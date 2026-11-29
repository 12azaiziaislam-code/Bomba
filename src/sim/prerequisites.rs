//! Civilization prerequisites: a realistic ladder for governments,
//! institutions and industries.
//!
//! The simulation already models discoveries, farms, workshops, libraries and
//! political legitimacy. This module turns those facts into explicit gates so
//! a village cannot jump from a Stone Age council to a technocracy, cannot
//! build schools without teachers, and cannot declare war or launch rockets
//! without an industrial and scientific base.
//!
//! Every gate is a [`Prerequisite`] checked against a [`CivProfile`] snapshot.
//! The snapshot is derived from the real tribe each civilization tick, so the
//! gates cannot be satisfied by a UI flag or a saved counter.

use crate::sim::brain::Discovery;
use std::collections::BTreeMap;

/// Number of simulated days a government may fail its requirements before it
/// loses one tier. This prevents a single bad harvest from instantly erasing a
/// kingdom while still making fragile states collapse.
pub const GOVERNMENT_COLLAPSE_DAYS: f32 = 20.0;

/// Ordered political ladder. A state must climb these tiers one at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GovernmentTier {
    TribalCouncil = 0,
    Chiefdom = 1,
    Kingdom = 2,
    Empire = 3,
    Republic = 4,
    Technocracy = 5,
}

impl GovernmentTier {
    pub const LADDER: [GovernmentTier; 6] = [
        GovernmentTier::TribalCouncil,
        GovernmentTier::Chiefdom,
        GovernmentTier::Kingdom,
        GovernmentTier::Empire,
        GovernmentTier::Republic,
        GovernmentTier::Technocracy,
    ];

    pub fn name(self) -> &'static str {
        match self {
            GovernmentTier::TribalCouncil => "Tribal Council",
            GovernmentTier::Chiefdom => "Chiefdom",
            GovernmentTier::Kingdom => "Kingdom",
            GovernmentTier::Empire => "Empire",
            GovernmentTier::Republic => "Republic",
            GovernmentTier::Technocracy => "Technocracy",
        }
    }

    pub fn index(self) -> u8 {
        self as u8
    }

    pub fn from_index(index: u8) -> Self {
        match index {
            0 => GovernmentTier::TribalCouncil,
            1 => GovernmentTier::Chiefdom,
            2 => GovernmentTier::Kingdom,
            3 => GovernmentTier::Empire,
            4 => GovernmentTier::Republic,
            _ => GovernmentTier::Technocracy,
        }
    }

    pub fn next(self) -> Option<GovernmentTier> {
        GovernmentTier::LADDER
            .get(self.index() as usize + 1)
            .copied()
    }

    pub fn previous(self) -> Option<GovernmentTier> {
        let i = self.index() as usize;
        i.checked_sub(1).map(|p| GovernmentTier::LADDER[p])
    }

    /// Population, agricultural surplus, writing, law, legitimacy and
    /// infrastructure are required at every step above the tribal council.
    pub fn requirements(self) -> &'static [Prerequisite] {
        match self {
            GovernmentTier::TribalCouncil => &[],
            GovernmentTier::Chiefdom => CHIEFDOM_REQUIREMENTS,
            GovernmentTier::Kingdom => KINGDOM_REQUIREMENTS,
            GovernmentTier::Empire => EMPIRE_REQUIREMENTS,
            GovernmentTier::Republic => REPUBLIC_REQUIREMENTS,
            GovernmentTier::Technocracy => TECHNOCRACY_REQUIREMENTS,
        }
    }
}

/// A single measurable gate. The values are compared against a real
/// [`CivProfile`]; nothing here is a boolean cheat flag.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Prerequisite {
    Population(u32),
    /// Months of stored staple food beyond daily consumption.
    FoodSurplus(f32),
    Discovery(Discovery),
    /// Completed, operational structures.
    Buildings(u32),
    Schools(u32),
    Courts(u32),
    Labs(u32),
    Teachers(u32),
    /// Composite legal development, 0..1.
    Laws(f32),
    /// Consent/acceptance of the regime, 0..1.
    Legitimacy(f32),
    /// Composite settlement infrastructure score.
    Infrastructure(f32),
    /// Fraction of nearby land covered by real road tiles, 0..1.
    Roads(f32),
    /// Treasury materials available for public works.
    Materials(f32),
    /// At least one smelting workshop is producing finished goods.
    Industry,
    /// Literacy plus engineering/ laboratory capacity.
    Science,
    /// Agriculture, settled homes and livestock/pasture use.
    AnimalDomestication,
}

impl Prerequisite {
    pub fn label(self) -> &'static str {
        match self {
            Prerequisite::Population(_) => "population",
            Prerequisite::FoodSurplus(_) => "food surplus",
            Prerequisite::Discovery(d) => d.name(),
            Prerequisite::Buildings(_) => "completed buildings",
            Prerequisite::Schools(_) => "schools",
            Prerequisite::Courts(_) => "courts",
            Prerequisite::Labs(_) => "laboratories",
            Prerequisite::Teachers(_) => "teachers",
            Prerequisite::Laws(_) => "laws",
            Prerequisite::Legitimacy(_) => "legitimacy",
            Prerequisite::Infrastructure(_) => "infrastructure",
            Prerequisite::Roads(_) => "roads",
            Prerequisite::Materials(_) => "materials",
            Prerequisite::Industry => "industry",
            Prerequisite::Science => "science",
            Prerequisite::AnimalDomestication => "animal domestication",
        }
    }

    /// Current and required values used by diagnostics and tests.
    pub fn values(self, profile: &CivProfile) -> (f32, f32) {
        match self {
            Prerequisite::Population(n) => (profile.population as f32, n as f32),
            Prerequisite::FoodSurplus(n) => (profile.food_surplus, n),
            Prerequisite::Discovery(d) => (if profile.has_discovery(d) { 1.0 } else { 0.0 }, 1.0),
            Prerequisite::Buildings(n) => (profile.buildings as f32, n as f32),
            Prerequisite::Schools(n) => (profile.schools as f32, n as f32),
            Prerequisite::Courts(n) => (profile.courts as f32, n as f32),
            Prerequisite::Labs(n) => (profile.labs as f32, n as f32),
            Prerequisite::Teachers(n) => (profile.teachers as f32, n as f32),
            Prerequisite::Laws(n) => (profile.laws, n),
            Prerequisite::Legitimacy(n) => (profile.legitimacy, n),
            Prerequisite::Infrastructure(n) => (profile.infrastructure, n),
            Prerequisite::Roads(n) => (profile.roads, n),
            Prerequisite::Materials(n) => (profile.materials, n),
            Prerequisite::Industry => (if profile.industry { 1.0 } else { 0.0 }, 1.0),
            Prerequisite::Science => (if profile.science { 1.0 } else { 0.0 }, 1.0),
            Prerequisite::AnimalDomestication => (
                if profile.animal_domestication {
                    1.0
                } else {
                    0.0
                },
                1.0,
            ),
        }
    }

    pub fn check(self, profile: &CivProfile) -> PrerequisiteStatus {
        let (have, need) = self.values(profile);
        PrerequisiteStatus {
            prerequisite: self,
            have,
            need,
        }
    }

    pub fn is_met(self, profile: &CivProfile) -> bool {
        self.check(profile).met()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrerequisiteStatus {
    pub prerequisite: Prerequisite,
    pub have: f32,
    pub need: f32,
}

impl PrerequisiteStatus {
    pub fn met(&self) -> bool {
        self.have + 1e-5 >= self.need
    }

    pub fn describe(&self) -> String {
        format!(
            "{} {:.2}/{:.2}",
            self.prerequisite.label(),
            self.have,
            self.need
        )
    }
}

/// Facts about a tribe at one tick. Built from buildings, citizens, laws and
/// the physical road layer; not persisted independently.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct CivProfile {
    pub population: u32,
    /// Months of reserve food beyond current daily consumption.
    pub food_surplus: f32,
    pub discoveries: u16,
    pub buildings: u32,
    pub homes: u32,
    pub farms: u32,
    pub clinics: u32,
    pub schools: u32,
    pub workshops: u32,
    pub labs: u32,
    pub markets: u32,
    pub courts: u32,
    pub teachers: u32,
    pub scholars: u32,
    pub materials: f32,
    pub goods: f32,
    /// Composite legal development, 0..1.
    pub laws: f32,
    /// Consent/acceptance of the regime, 0..1.
    pub legitimacy: f32,
    /// Composite settlement infrastructure score.
    pub infrastructure: f32,
    /// Fraction of nearby land covered by real road tiles, 0..1.
    pub roads: f32,
    pub industry: bool,
    pub science: bool,
    pub animal_domestication: bool,
}

impl CivProfile {
    pub fn has_discovery(&self, discovery: Discovery) -> bool {
        (self.discoveries & discovery as u16) != 0
    }
}

/// The physical/institutional things a tribe can build or fund.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InstitutionKind {
    School,
    Court,
    Prison,
    Police,
    Sanitation,
    WaterWorks,
    Road,
    MountedTransport,
    Mail,
    Media,
    Weapons,
    Nuclear,
}

impl InstitutionKind {
    pub fn name(self) -> &'static str {
        match self {
            InstitutionKind::School => "school",
            InstitutionKind::Court => "court",
            InstitutionKind::Prison => "prison",
            InstitutionKind::Police => "police",
            InstitutionKind::Sanitation => "sanitation",
            InstitutionKind::WaterWorks => "water works",
            InstitutionKind::Road => "road",
            InstitutionKind::MountedTransport => "mounted transport",
            InstitutionKind::Mail => "mail",
            InstitutionKind::Media => "media",
            InstitutionKind::Weapons => "weapons",
            InstitutionKind::Nuclear => "nuclear weapons",
        }
    }

    pub fn requirements(self) -> &'static [Prerequisite] {
        match self {
            InstitutionKind::School => SCHOOL_REQUIREMENTS,
            InstitutionKind::Court => COURT_REQUIREMENTS,
            InstitutionKind::Prison => PRISON_REQUIREMENTS,
            InstitutionKind::Police => POLICE_REQUIREMENTS,
            InstitutionKind::Sanitation => SANITATION_REQUIREMENTS,
            InstitutionKind::WaterWorks => WATER_REQUIREMENTS,
            InstitutionKind::Road => ROAD_REQUIREMENTS,
            InstitutionKind::MountedTransport => MOUNTED_TRANSPORT_REQUIREMENTS,
            InstitutionKind::Mail => MAIL_REQUIREMENTS,
            InstitutionKind::Media => MEDIA_REQUIREMENTS,
            InstitutionKind::Weapons => WEAPONS_REQUIREMENTS,
            InstitutionKind::Nuclear => NUCLEAR_REQUIREMENTS,
        }
    }
}

/// Building categories, deliberately decoupled from the civilization module's
/// rendering enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Structure {
    UrbanHousing,
    Farm,
    Clinic,
    School,
    Workshop,
    Laboratory,
    Market,
    Launchpad,
}

impl Structure {
    pub fn name(self) -> &'static str {
        match self {
            Structure::UrbanHousing => "urban housing",
            Structure::Farm => "farm",
            Structure::Clinic => "clinic",
            Structure::School => "school",
            Structure::Workshop => "workshop",
            Structure::Laboratory => "laboratory",
            Structure::Market => "market",
            Structure::Launchpad => "launchpad",
        }
    }

    pub fn requirements(self) -> &'static [Prerequisite] {
        match self {
            Structure::UrbanHousing => URBAN_HOUSING_REQUIREMENTS,
            Structure::Farm => FARM_REQUIREMENTS,
            Structure::Clinic => CLINIC_REQUIREMENTS,
            Structure::School => SCHOOL_REQUIREMENTS,
            Structure::Workshop => WORKSHOP_REQUIREMENTS,
            Structure::Laboratory => LAB_REQUIREMENTS,
            Structure::Market => MARKET_REQUIREMENTS,
            Structure::Launchpad => LAUNCHPAD_REQUIREMENTS,
        }
    }
}

/// Evaluates all gates for a single profile snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct CivRequirements {
    pub profile: CivProfile,
}

impl CivRequirements {
    pub fn new(profile: CivProfile) -> Self {
        Self { profile }
    }

    pub fn missing(&self, requirements: &[Prerequisite]) -> Vec<PrerequisiteStatus> {
        requirements
            .iter()
            .copied()
            .map(|p| p.check(&self.profile))
            .filter(|status| !status.met())
            .collect()
    }

    pub fn meets(&self, requirements: &[Prerequisite]) -> bool {
        requirements
            .iter()
            .all(|requirement| requirement.is_met(&self.profile))
    }

    pub fn government_ready(&self, tier: GovernmentTier) -> bool {
        self.meets(tier.requirements())
    }

    pub fn government_missing(&self, tier: GovernmentTier) -> Vec<PrerequisiteStatus> {
        self.missing(tier.requirements())
    }

    /// Highest tier whose complete requirement set is satisfied. Actual
    /// promotion is still sequential; see [`CivRequirementsState`].
    pub fn highest_government_tier(&self) -> GovernmentTier {
        GovernmentTier::LADDER
            .iter()
            .rev()
            .copied()
            .find(|&tier| self.government_ready(tier))
            .unwrap_or(GovernmentTier::TribalCouncil)
    }

    pub fn institution_allowed(&self, kind: InstitutionKind) -> bool {
        self.meets(kind.requirements())
    }

    pub fn institution_missing(&self, kind: InstitutionKind) -> Vec<PrerequisiteStatus> {
        self.missing(kind.requirements())
    }

    pub fn structure_allowed(&self, structure: Structure) -> bool {
        self.meets(structure.requirements())
    }

    /// Like [`Self::structure_allowed`], but discovery prerequisites are
    /// treated as proven by the caller's authoritative completed-technology
    /// state. Use this only where the caller checks the `TechState` directly;
    /// the legacy citizen-knowledge mask is a cache and can lag behind a
    /// completed programme when its original knowers die. Institutional,
    /// industrial, food, material and building requirements are still enforced.
    pub fn structure_allowed_with_proven_tech(&self, structure: Structure) -> bool {
        structure.requirements().iter().all(|requirement| match requirement {
            Prerequisite::Discovery(_) => true,
            other => other.is_met(&self.profile),
        })
    }

    pub fn structure_missing(&self, structure: Structure) -> Vec<PrerequisiteStatus> {
        self.missing(structure.requirements())
    }

    /// Armies require a weapons industry, a scientific base and enough food
    /// surplus to feed people who are not farming.
    pub fn can_declare_war(&self) -> bool {
        self.institution_allowed(InstitutionKind::Weapons)
            && self.profile.food_surplus >= 1.0
            && self.profile.population >= 20
    }

    pub fn can_build_rockets(&self) -> bool {
        self.structure_allowed(Structure::Launchpad)
    }

    pub fn can_use_media(&self) -> bool {
        self.institution_allowed(InstitutionKind::Media)
    }

    pub fn can_use_nuclear(&self) -> bool {
        self.institution_allowed(InstitutionKind::Nuclear)
    }
}

/// Persistent, derived government state. Profiles are overwritten every tick,
/// so this state never becomes an independent source of truth.
#[derive(Clone, Debug)]
pub struct GovernmentState {
    pub tier: GovernmentTier,
    pub unmet_days: f32,
    pub changed_year: f64,
}

impl Default for GovernmentState {
    fn default() -> Self {
        Self {
            tier: GovernmentTier::TribalCouncil,
            unmet_days: 0.0,
            changed_year: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GovernmentChange {
    Stable,
    Promoted(GovernmentTier),
    Demoted(GovernmentTier),
}

impl GovernmentChange {
    pub fn new_tier(self) -> Option<GovernmentTier> {
        match self {
            GovernmentChange::Stable => None,
            GovernmentChange::Promoted(tier) | GovernmentChange::Demoted(tier) => Some(tier),
        }
    }

    pub fn is_promotion(self) -> bool {
        matches!(self, GovernmentChange::Promoted(_))
    }
}

#[derive(Clone, Debug, Default)]
pub struct CivRequirementsState {
    profiles: BTreeMap<u32, CivProfile>,
    governments: BTreeMap<u32, GovernmentState>,
}

impl CivRequirementsState {
    pub fn profile(&self, tribe_id: u32) -> Option<&CivProfile> {
        self.profiles.get(&tribe_id)
    }

    pub fn government(&self, tribe_id: u32) -> Option<&GovernmentState> {
        self.governments.get(&tribe_id)
    }

    pub fn government_tier(&self, tribe_id: u32) -> GovernmentTier {
        self.governments
            .get(&tribe_id)
            .map(|g| g.tier)
            .unwrap_or(GovernmentTier::TribalCouncil)
    }

    /// Restore the derived ladder position from a loaded government. Used
    /// after loading a world, where the ladder state is rebuilt from the saved
    /// `GovType` instead of being persisted twice.
    pub fn seed_government_tier(&mut self, tribe_id: u32, tier: GovernmentTier) {
        let state = self.governments.entry(tribe_id).or_default();
        state.tier = tier;
        state.unmet_days = 0.0;
    }

    /// Update the derived profile and advance/decay the government by at most
    /// one tier per call. Promotion requires every prerequisite of the next
    /// tier; demotion requires a sustained failure of the current tier.
    pub fn update_government(
        &mut self,
        tribe_id: u32,
        profile: CivProfile,
        dt_days: f32,
        year: f64,
    ) -> GovernmentChange {
        let requirements = CivRequirements::new(profile.clone());
        self.profiles.insert(tribe_id, profile);
        let state = self.governments.entry(tribe_id).or_default();
        let current = state.tier;

        if let Some(next) = current.next() {
            if requirements.government_ready(next) {
                state.tier = next;
                state.unmet_days = 0.0;
                state.changed_year = year;
                return GovernmentChange::Promoted(next);
            }
        }

        if !requirements.government_ready(current) {
            state.unmet_days = (state.unmet_days + dt_days.max(0.0)).min(10_000.0);
            if state.unmet_days >= GOVERNMENT_COLLAPSE_DAYS {
                if let Some(previous) = current.previous() {
                    state.tier = previous;
                    state.unmet_days = 0.0;
                    state.changed_year = year;
                    return GovernmentChange::Demoted(previous);
                }
                state.unmet_days = GOVERNMENT_COLLAPSE_DAYS;
            }
        } else {
            state.unmet_days = 0.0;
        }

        GovernmentChange::Stable
    }

    pub fn retain(&mut self, live_tribe_ids: &[u32]) {
        self.profiles.retain(|id, _| live_tribe_ids.contains(id));
        self.governments.retain(|id, _| live_tribe_ids.contains(id));
    }
}

// --- Requirement tables ---------------------------------------------------

use Discovery::{
    Agriculture, Chemistry, Computing, Electricity, Engineering, Herbalism, Masonry, Rocketry,
    Smelting, Writing,
};

const CHIEFDOM_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Population(24),
    Prerequisite::FoodSurplus(1.0),
    Prerequisite::Discovery(Writing),
    Prerequisite::Laws(0.20),
    Prerequisite::Legitimacy(0.35),
    Prerequisite::Infrastructure(2.0),
    Prerequisite::Buildings(2),
];

const KINGDOM_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Population(60),
    Prerequisite::FoodSurplus(2.0),
    Prerequisite::Discovery(Writing),
    Prerequisite::Laws(0.32),
    Prerequisite::Legitimacy(0.45),
    Prerequisite::Infrastructure(9.0),
    Prerequisite::Buildings(4),
];

const EMPIRE_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Population(140),
    Prerequisite::FoodSurplus(3.0),
    Prerequisite::Discovery(Writing),
    Prerequisite::Laws(0.40),
    Prerequisite::Legitimacy(0.50),
    Prerequisite::Infrastructure(20.0),
    Prerequisite::Buildings(8),
    Prerequisite::Roads(0.02),
];

const REPUBLIC_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Population(110),
    Prerequisite::FoodSurplus(2.5),
    Prerequisite::Discovery(Writing),
    Prerequisite::Discovery(Engineering),
    Prerequisite::Laws(0.46),
    Prerequisite::Legitimacy(0.55),
    Prerequisite::Infrastructure(16.0),
    Prerequisite::Schools(1),
];

const TECHNOCRACY_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Population(170),
    Prerequisite::FoodSurplus(3.5),
    Prerequisite::Discovery(Writing),
    Prerequisite::Discovery(Electricity),
    Prerequisite::Discovery(Computing),
    Prerequisite::Laws(0.46),
    Prerequisite::Legitimacy(0.50),
    Prerequisite::Infrastructure(28.0),
    Prerequisite::Schools(2),
    Prerequisite::Labs(1),
    Prerequisite::Science,
];

const SCHOOL_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Writing),
    Prerequisite::Teachers(1),
    Prerequisite::Buildings(2),
    Prerequisite::Population(12),
];

const COURT_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Writing),
    Prerequisite::Laws(0.25),
    Prerequisite::Buildings(2),
    Prerequisite::Population(20),
];

const PRISON_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Writing),
    Prerequisite::Laws(0.40),
    Prerequisite::Courts(1),
    Prerequisite::Buildings(3),
    Prerequisite::Population(30),
];

const POLICE_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Writing),
    Prerequisite::Laws(0.20),
    Prerequisite::Population(20),
];

const SANITATION_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Engineering),
    Prerequisite::Discovery(Masonry),
    Prerequisite::Infrastructure(5.0),
    Prerequisite::Population(20),
];

const WATER_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Engineering),
    Prerequisite::Discovery(Masonry),
    Prerequisite::Buildings(3),
    Prerequisite::Infrastructure(4.0),
    Prerequisite::Population(15),
];

const ROAD_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Population(12),
    Prerequisite::Materials(20.0),
    Prerequisite::Infrastructure(1.0),
];

const MOUNTED_TRANSPORT_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::AnimalDomestication,
    Prerequisite::Roads(0.08),
    Prerequisite::Buildings(2),
];

const MAIL_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Writing),
    Prerequisite::Roads(0.08),
    Prerequisite::Buildings(3),
    Prerequisite::Population(20),
];

const MEDIA_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Electricity),
    Prerequisite::Discovery(Computing),
    Prerequisite::Infrastructure(8.0),
    Prerequisite::Population(40),
];

const WEAPONS_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Industry,
    Prerequisite::Science,
    Prerequisite::FoodSurplus(1.0),
    Prerequisite::Infrastructure(4.0),
    Prerequisite::Population(20),
];

const NUCLEAR_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Industry,
    Prerequisite::Science,
    Prerequisite::Discovery(Chemistry),
    Prerequisite::Discovery(Rocketry),
    Prerequisite::Infrastructure(12.0),
    Prerequisite::Population(60),
];

const URBAN_HOUSING_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Agriculture),
    Prerequisite::Discovery(Masonry),
    Prerequisite::FoodSurplus(1.0),
    Prerequisite::Buildings(1),
];

const FARM_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Agriculture),
    Prerequisite::Population(6),
];

const CLINIC_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Herbalism),
    Prerequisite::Buildings(2),
    Prerequisite::Population(10),
];

const WORKSHOP_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Smelting),
    Prerequisite::FoodSurplus(1.0),
    Prerequisite::Buildings(2),
    Prerequisite::Population(14),
    Prerequisite::Materials(26.0),
];

const LAB_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Computing),
    Prerequisite::Discovery(Engineering),
    Prerequisite::Discovery(Writing),
    Prerequisite::Industry,
    Prerequisite::FoodSurplus(1.5),
    Prerequisite::Buildings(5),
    Prerequisite::Materials(35.0),
];

const MARKET_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Agriculture),
    Prerequisite::FoodSurplus(0.5),
    Prerequisite::Buildings(2),
    Prerequisite::Population(12),
];

// A launch pad is a *physical* structure that proves Rocketry in the world.
// The Rocketry technology itself deliberately does not require an operational
// pad (only Launch Infrastructure and the industrial chain), so this
// structure -> technology edge is acyclic. Aerospace and `launch_ready()`
// enforce the operational pad after Rocketry is complete.
const LAUNCHPAD_REQUIREMENTS: &[Prerequisite] = &[
    Prerequisite::Discovery(Rocketry),
    Prerequisite::Industry,
    Prerequisite::Science,
    Prerequisite::FoodSurplus(2.0),
    Prerequisite::Buildings(6),
    Prerequisite::Materials(80.0),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::brain::Discovery::{Fire, FlintTools, ShelterCraft};

    fn basic_profile() -> CivProfile {
        CivProfile {
            population: 12,
            food_surplus: 0.5,
            discoveries: (Fire as u16) | (FlintTools as u16) | (ShelterCraft as u16),
            buildings: 1,
            homes: 1,
            laws: 0.15,
            legitimacy: 0.30,
            infrastructure: 1.0,
            ..CivProfile::default()
        }
    }

    fn modern_profile() -> CivProfile {
        CivProfile {
            population: 240,
            food_surplus: 4.0,
            discoveries: Discovery::ALL.iter().fold(0u16, |m, d| m | *d as u16),
            buildings: 18,
            homes: 10,
            farms: 6,
            clinics: 1,
            schools: 2,
            workshops: 2,
            labs: 1,
            markets: 1,
            courts: 2,
            teachers: 8,
            scholars: 5,
            materials: 600.0,
            goods: 200.0,
            laws: 0.70,
            legitimacy: 0.75,
            infrastructure: 40.0,
            roads: 0.25,
            industry: true,
            science: true,
            animal_domestication: true,
        }
    }

    #[test]
    fn government_ladder_requires_surplus_writing_laws_and_infrastructure() {
        let tribal = CivRequirements::new(CivProfile::default());
        assert_eq!(
            tribal.highest_government_tier(),
            GovernmentTier::TribalCouncil
        );

        // Population and food alone are not enough: writing, law, legitimacy
        // and infrastructure are explicit gates.
        let mut profile = basic_profile();
        profile.population = 80;
        profile.food_surplus = 4.0;
        profile.infrastructure = 12.0;
        profile.buildings = 6;
        let req = CivRequirements::new(profile.clone());
        assert!(!req.government_ready(GovernmentTier::Kingdom));
        assert!(req
            .government_missing(GovernmentTier::Kingdom)
            .iter()
            .any(|s| s.prerequisite == Prerequisite::Discovery(Writing)));

        profile.discoveries |= Writing as u16;
        profile.laws = 0.40;
        profile.legitimacy = 0.45;
        let req = CivRequirements::new(profile);
        assert!(req.government_ready(GovernmentTier::Chiefdom));
        assert!(req.government_ready(GovernmentTier::Kingdom));
    }

    #[test]
    fn republic_and_technocracy_need_education_and_computing() {
        let mut profile = modern_profile();
        let req = CivRequirements::new(profile.clone());
        assert!(req.government_ready(GovernmentTier::Republic));
        assert!(req.government_ready(GovernmentTier::Technocracy));

        profile.schools = 0;
        let req = CivRequirements::new(profile.clone());
        assert!(!req.government_ready(GovernmentTier::Republic));
        assert!(!req.government_ready(GovernmentTier::Technocracy));

        profile.schools = 2;
        profile.discoveries &= !(Computing as u16);
        let req = CivRequirements::new(profile);
        assert!(!req.government_ready(GovernmentTier::Technocracy));
    }

    #[test]
    fn schools_are_blocked_without_writing_or_teachers() {
        let mut profile = modern_profile();
        profile.discoveries &= !(Writing as u16);
        let req = CivRequirements::new(profile.clone());
        assert!(!req.structure_allowed(Structure::School));
        assert!(req
            .structure_missing(Structure::School)
            .iter()
            .any(|s| s.prerequisite == Prerequisite::Discovery(Writing)));

        profile.discoveries |= Writing as u16;
        profile.teachers = 0;
        let req = CivRequirements::new(profile.clone());
        assert!(!req.structure_allowed(Structure::School));
        assert!(req
            .structure_missing(Structure::School)
            .iter()
            .any(|s| s.prerequisite == Prerequisite::Teachers(1)));

        profile.teachers = 1;
        assert!(CivRequirements::new(profile).structure_allowed(Structure::School));
    }

    #[test]
    fn courts_and_prisons_require_law_and_writing() {
        let mut profile = modern_profile();
        profile.discoveries &= !(Writing as u16);
        let req = CivRequirements::new(profile.clone());
        assert!(!req.institution_allowed(InstitutionKind::Court));
        assert!(!req.institution_allowed(InstitutionKind::Prison));

        profile.discoveries |= Writing as u16;
        profile.laws = 0.10;
        let req = CivRequirements::new(profile.clone());
        assert!(!req.institution_allowed(InstitutionKind::Court));

        profile.laws = 0.35;
        let req = CivRequirements::new(profile.clone());
        assert!(req.institution_allowed(InstitutionKind::Court));
        assert!(!req.institution_allowed(InstitutionKind::Prison));

        profile.laws = 0.60;
        profile.courts = 0;
        let req = CivRequirements::new(profile.clone());
        assert!(!req.institution_allowed(InstitutionKind::Prison));
        profile.courts = 1;
        assert!(CivRequirements::new(profile).institution_allowed(InstitutionKind::Prison));
    }

    #[test]
    fn roads_horses_mail_media_weapons_and_nuclear_are_gated() {
        let bare = CivRequirements::new(CivProfile::default());
        assert!(!bare.institution_allowed(InstitutionKind::Road));
        assert!(!bare.institution_allowed(InstitutionKind::MountedTransport));
        assert!(!bare.institution_allowed(InstitutionKind::Mail));
        assert!(!bare.institution_allowed(InstitutionKind::Media));
        assert!(!bare.institution_allowed(InstitutionKind::Weapons));
        assert!(!bare.institution_allowed(InstitutionKind::Nuclear));

        // Roads need labour (population) plus material.
        let mut profile = modern_profile();
        profile.materials = 0.0;
        assert!(!CivRequirements::new(profile.clone()).institution_allowed(InstitutionKind::Road));
        profile.materials = 50.0;
        profile.population = 40;
        assert!(CivRequirements::new(profile.clone()).institution_allowed(InstitutionKind::Road));

        // Horses need domestication and real roads.
        profile.animal_domestication = false;
        assert!(!CivRequirements::new(profile.clone())
            .institution_allowed(InstitutionKind::MountedTransport));
        profile.animal_domestication = true;
        profile.roads = 0.0;
        assert!(!CivRequirements::new(profile.clone())
            .institution_allowed(InstitutionKind::MountedTransport));
        profile.roads = 0.20;
        assert!(CivRequirements::new(profile.clone())
            .institution_allowed(InstitutionKind::MountedTransport));

        // Mail needs writing + roads.
        profile.discoveries &= !(Writing as u16);
        assert!(!CivRequirements::new(profile.clone()).institution_allowed(InstitutionKind::Mail));
        profile.discoveries |= Writing as u16;
        assert!(CivRequirements::new(profile.clone()).institution_allowed(InstitutionKind::Mail));

        // Media needs electricity + computing.
        profile.discoveries &= !(Electricity as u16);
        assert!(!CivRequirements::new(profile.clone()).institution_allowed(InstitutionKind::Media));
        profile.discoveries |= Electricity as u16;
        assert!(CivRequirements::new(profile.clone()).institution_allowed(InstitutionKind::Media));

        // Weapons need industry + science.
        profile.industry = false;
        assert!(
            !CivRequirements::new(profile.clone()).institution_allowed(InstitutionKind::Weapons)
        );
        profile.industry = true;
        profile.science = false;
        assert!(
            !CivRequirements::new(profile.clone()).institution_allowed(InstitutionKind::Weapons)
        );
        profile.science = true;
        assert!(CivRequirements::new(profile.clone()).institution_allowed(InstitutionKind::Weapons));

        // Nuclear needs the whole industrial/scientific chain.
        profile.population = 240;
        profile.discoveries &= !(Rocketry as u16);
        assert!(
            !CivRequirements::new(profile.clone()).institution_allowed(InstitutionKind::Nuclear)
        );
        profile.discoveries |= Rocketry as u16;
        assert!(CivRequirements::new(profile).institution_allowed(InstitutionKind::Nuclear));
    }

    #[test]
    fn urbanization_and_industry_need_agricultural_surplus() {
        let mut profile = modern_profile();
        profile.food_surplus = 0.2;
        profile.discoveries &= !(Agriculture as u16);
        let req = CivRequirements::new(profile.clone());
        assert!(!req.structure_allowed(Structure::UrbanHousing));
        assert!(!req.structure_allowed(Structure::Workshop));

        profile.discoveries |= Agriculture as u16;
        profile.food_surplus = 1.2;
        let req = CivRequirements::new(profile.clone());
        assert!(req.structure_allowed(Structure::UrbanHousing));
        assert!(req.structure_allowed(Structure::Workshop));
        assert!(req.can_declare_war());
    }

    #[test]
    fn rockets_need_industry_science_and_surplus() {
        let mut profile = modern_profile();
        profile.discoveries &= !(Rocketry as u16);
        assert!(!CivRequirements::new(profile.clone()).can_build_rockets());
        profile.discoveries |= Rocketry as u16;
        profile.industry = false;
        assert!(!CivRequirements::new(profile.clone()).can_build_rockets());
        profile.industry = true;
        profile.science = true;
        profile.food_surplus = 0.5;
        assert!(!CivRequirements::new(profile.clone()).can_build_rockets());
        profile.food_surplus = 2.5;
        assert!(CivRequirements::new(profile).can_build_rockets());
    }

    #[test]
    fn government_state_promotes_one_tier_at_a_time_and_collapses_slowly() {
        let profile = modern_profile();
        let mut state = CivRequirementsState::default();
        assert_eq!(
            state.update_government(1, profile.clone(), 1.0, 0.0),
            GovernmentChange::Promoted(GovernmentTier::Chiefdom)
        );
        assert_eq!(
            state.update_government(1, profile.clone(), 1.0, 1.0),
            GovernmentChange::Promoted(GovernmentTier::Kingdom)
        );
        assert_eq!(
            state.update_government(1, profile, 1.0, 2.0),
            GovernmentChange::Promoted(GovernmentTier::Empire)
        );

        let collapsed = CivProfile::default();
        assert_eq!(
            state.update_government(1, collapsed.clone(), 1.0, 3.0),
            GovernmentChange::Stable
        );
        assert_eq!(
            state.update_government(1, collapsed, GOVERNMENT_COLLAPSE_DAYS, 4.0),
            GovernmentChange::Demoted(GovernmentTier::Kingdom)
        );
        assert_eq!(state.government_tier(1), GovernmentTier::Kingdom);
    }
}
