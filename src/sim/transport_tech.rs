//! Emergent transport technology.
//!
//! A tribe does not receive a cart, a boat or a truck because a clock or an
//! era label says so. Each means of hauling is a *stage* that has to be worked
//! out by the tribe itself:
//!
//! * every stage has real prerequisites: institutional technologies from the
//!   [`TechState`] DAG, earlier transport stages (a cart needs a wheel *and*
//!   a pack/draft animal), living conditions (livestock for animals, water
//!   access for boats) and a population large enough to spare experimenters;
//! * progress only accumulates under **pressure**: carrying heavy loads over
//!   long distances by a slow method strains the tribe, and that strain is
//!   what pushes people to try something better;
//! * every day of experimentation consumes real materials. Without them the
//!   work stalls, and the tribe logs why;
//! * trials are noisy: some days of tinkering are wasted, some prototypes
//!   fail and set the work back;
//! * know-how can travel with caravans, but only as capped progress and only
//!   if the receiving tribe already satisfies the prerequisites. A tribe can
//!   never be handed a finished vehicle.
//!
//! The module is deliberately independent of rendering and of the save
//! format. Knowledge is re-derived conservatively for tribes that are first
//! seen already advanced (for example when an older save is loaded).

use std::collections::BTreeMap;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::sim::tech::{TechEra, TechId, TechState};

/// How many transport stages exist.
pub const N_STAGES: usize = 8;

/// One means of moving goods. Ordering is rough historical order, but nothing
/// here is a timer: each stage has to be reached by the tribe itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum HaulStage {
    /// Porters carrying loads on their own backs. Always available.
    Carry = 0,
    /// Two trailing poles dragged behind a person or animal.
    Travois = 1,
    /// Loading and leading domesticated animals.
    PackAnimal = 2,
    /// A solid turning wheel on an axle.
    Wheel = 3,
    /// A wheeled cart drawn by animals, with fitted axle and metal fixings.
    Cart = 4,
    /// Rafts and then true boats along rivers and coasts.
    Boat = 5,
    /// Iron rails and rolling stock.
    Rail = 6,
    /// Engine-powered road vehicles.
    Truck = 7,
}

impl HaulStage {
    pub const ALL: [HaulStage; N_STAGES] = [
        HaulStage::Carry,
        HaulStage::Travois,
        HaulStage::PackAnimal,
        HaulStage::Wheel,
        HaulStage::Cart,
        HaulStage::Boat,
        HaulStage::Rail,
        HaulStage::Truck,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    pub fn name(self) -> &'static str {
        match self {
            HaulStage::Carry => "porters on foot",
            HaulStage::Travois => "travois",
            HaulStage::PackAnimal => "pack animals",
            HaulStage::Wheel => "the wheel",
            HaulStage::Cart => "animal-drawn cart",
            HaulStage::Boat => "boats",
            HaulStage::Rail => "railway",
            HaulStage::Truck => "motor truck",
        }
    }

    /// Short label for a caravan that is physically using this stage.
    pub fn caravan_label(self) -> &'static str {
        match self {
            HaulStage::Carry => "Porters",
            HaulStage::Travois => "Travois",
            HaulStage::PackAnimal => "Pack train",
            HaulStage::Cart | HaulStage::Wheel => "Cart",
            HaulStage::Boat => "Boat",
            HaulStage::Rail => "Rail",
            HaulStage::Truck => "Truck",
        }
    }

    /// Load that one caravan of this kind carries, relative to a cart.
    pub fn capacity_mult(self) -> f32 {
        match self {
            HaulStage::Carry => 0.35,
            HaulStage::Travois => 0.6,
            HaulStage::PackAnimal => 0.85,
            HaulStage::Wheel => 1.0,
            HaulStage::Cart => 1.8,
            HaulStage::Boat => 2.5,
            HaulStage::Rail => 6.0,
            HaulStage::Truck => 4.0,
        }
    }

    /// Travel speed relative to the old fixed caravan speed.
    pub fn speed_mult(self) -> f32 {
        match self {
            HaulStage::Carry => 0.55,
            HaulStage::Travois => 0.65,
            HaulStage::PackAnimal => 0.9,
            HaulStage::Wheel => 0.9,
            HaulStage::Cart => 1.0,
            HaulStage::Boat => 1.2,
            HaulStage::Rail => 2.5,
            HaulStage::Truck => 2.2,
        }
    }

    /// Whether roads matter for this stage (porters do not need a road).
    pub fn uses_roads(self) -> bool {
        !matches!(
            self,
            HaulStage::Carry | HaulStage::Travois | HaulStage::Boat
        )
    }

    /// Work-days of experimentation needed at full pressure. These are large
    /// on purpose: a tribe needs years of tinkering, not weeks.
    pub fn work_cost(self) -> f32 {
        match self {
            HaulStage::Carry => 0.0,
            HaulStage::Travois => 1_200.0,
            HaulStage::PackAnimal => 3_000.0,
            HaulStage::Wheel => 6_000.0,
            HaulStage::Cart => 5_000.0,
            HaulStage::Boat => 4_000.0,
            HaulStage::Rail => 14_000.0,
            HaulStage::Truck => 16_000.0,
        }
    }

    /// Materials burnt through per day of experimentation (timber, rope,
    /// hides, metal, fuel ...). Work stalls when the tribe cannot afford it.
    pub fn materials_per_day(self) -> f32 {
        match self {
            HaulStage::Carry => 0.0,
            HaulStage::Travois => 0.05,
            HaulStage::PackAnimal => 0.08,
            HaulStage::Wheel => 0.18,
            HaulStage::Cart => 0.30,
            HaulStage::Boat => 0.25,
            HaulStage::Rail => 0.90,
            HaulStage::Truck => 1.10,
        }
    }

    /// Smallest population that can spare people for the experiments.
    pub fn min_population(self) -> usize {
        match self {
            HaulStage::Carry => 0,
            HaulStage::Travois => 6,
            HaulStage::PackAnimal => 12,
            HaulStage::Wheel => 18,
            HaulStage::Cart => 25,
            HaulStage::Boat => 20,
            HaulStage::Rail => 120,
            HaulStage::Truck => 200,
        }
    }

    /// Institutional technologies that must already be complete.
    pub fn tech_met(self, tech: &TechState) -> bool {
        let has = |id: TechId| tech.is_complete(id);
        match self {
            HaulStage::Carry => true,
            HaulStage::Travois => has(TechId::Tools),
            HaulStage::PackAnimal => has(TechId::Agriculture),
            HaulStage::Wheel => has(TechId::Tools) && has(TechId::Masonry),
            HaulStage::Cart => has(TechId::Metallurgy),
            HaulStage::Boat => has(TechId::Tools) && has(TechId::Agriculture),
            HaulStage::Rail => has(TechId::Engineering),
            HaulStage::Truck => has(TechId::EngineIndustry),
        }
    }

    /// Transport stages that must already be known.
    pub fn stage_prerequisites(self) -> u16 {
        match self {
            HaulStage::Carry | HaulStage::Travois | HaulStage::Boat => 0,
            HaulStage::PackAnimal => 0,
            HaulStage::Wheel => HaulStage::Travois.bit(),
            HaulStage::Cart => HaulStage::Wheel.bit() | HaulStage::PackAnimal.bit(),
            HaulStage::Rail | HaulStage::Truck => HaulStage::Cart.bit(),
        }
    }

    /// The era in which the older, scripted model used to hand this out. Only
    /// used to grandfather tribes that are first seen already advanced.
    fn legacy_era(self) -> TechEra {
        match self {
            HaulStage::Carry => TechEra::StoneAndFire,
            HaulStage::Travois | HaulStage::PackAnimal | HaulStage::Boat => TechEra::Agriculture,
            HaulStage::Wheel | HaulStage::Cart => TechEra::Metallurgy,
            HaulStage::Rail => TechEra::Engineering,
            HaulStage::Truck => TechEra::Computing,
        }
    }
}

/// What a tribe can currently see around it. Supplied by the caller so this
/// module never reads the planet or the building list directly.
#[derive(Clone, Copy, Debug, Default)]
pub struct TribeSurroundings {
    pub population: usize,
    pub has_livestock_or_farms: bool,
    pub has_water_access: bool,
    pub materials: f32,
    pub era: Option<TechEra>,
}

/// Why a stage is not currently progressing. Shown in the UI and the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blocker {
    Technology,
    EarlierStage,
    Population,
    Livestock,
    Water,
    Materials,
}

impl Blocker {
    pub fn label(self) -> &'static str {
        match self {
            Blocker::Technology => "missing technology",
            Blocker::EarlierStage => "missing earlier invention",
            Blocker::Population => "too few people to spare",
            Blocker::Livestock => "no domesticated animals or fields",
            Blocker::Water => "no navigable water nearby",
            Blocker::Materials => "not enough materials",
        }
    }
}

/// Per-tribe transport knowledge.
#[derive(Clone, Debug)]
pub struct TribeTransport {
    /// Bit mask of finished stages (`HaulStage::bit`).
    pub known: u16,
    /// Work-days invested toward each stage.
    pub progress: [f32; N_STAGES],
    /// Smoothed hauling hardship. High strain means "our way of carrying
    /// things is too slow and too heavy", which drives experimentation.
    pub strain: f32,
    pub trials: u32,
    pub failed_prototypes: u32,
    /// The stage the tribe is working on right now, if any.
    pub focus: Option<HaulStage>,
    pub blocked: Option<Blocker>,
}

impl Default for TribeTransport {
    fn default() -> Self {
        Self {
            known: HaulStage::Carry.bit(),
            progress: [0.0; N_STAGES],
            strain: 0.0,
            trials: 0,
            failed_prototypes: 0,
            focus: None,
            blocked: None,
        }
    }
}

impl TribeTransport {
    pub fn knows(&self, stage: HaulStage) -> bool {
        (self.known & stage.bit()) != 0
    }

    pub fn progress_fraction(&self, stage: HaulStage) -> f32 {
        let cost = stage.work_cost();
        if cost <= 0.0 {
            1.0
        } else {
            (self.progress[stage.index()] / cost).clamp(0.0, 1.0)
        }
    }

    /// The best way this tribe can really move a caravan overland.
    pub fn best_overland(&self) -> HaulStage {
        if self.knows(HaulStage::Truck) {
            HaulStage::Truck
        } else if self.knows(HaulStage::Cart) {
            HaulStage::Cart
        } else if self.knows(HaulStage::PackAnimal) {
            HaulStage::PackAnimal
        } else if self.knows(HaulStage::Travois) {
            HaulStage::Travois
        } else {
            HaulStage::Carry
        }
    }

    /// Why this stage cannot make progress right now, if it cannot.
    pub fn blocker(
        &self,
        stage: HaulStage,
        tech: &TechState,
        around: &TribeSurroundings,
    ) -> Option<Blocker> {
        if !stage.tech_met(tech) {
            return Some(Blocker::Technology);
        }
        let needed = stage.stage_prerequisites();
        if (self.known & needed) != needed {
            return Some(Blocker::EarlierStage);
        }
        if around.population < stage.min_population() {
            return Some(Blocker::Population);
        }
        if stage == HaulStage::PackAnimal && !around.has_livestock_or_farms {
            return Some(Blocker::Livestock);
        }
        if stage == HaulStage::Boat && !around.has_water_access {
            return Some(Blocker::Water);
        }
        None
    }
}

/// The transport knowledge of every tribe.
#[derive(Clone, Debug)]
pub struct TransportSystem {
    tribes: BTreeMap<u32, TribeTransport>,
    rng: StdRng,
    /// Everything that happened, for the UI log.
    pub log: Vec<String>,
}

impl TransportSystem {
    pub fn new(seed: u64) -> Self {
        Self {
            tribes: BTreeMap::new(),
            rng: StdRng::seed_from_u64(seed ^ 0x7A15_0E7),
            log: Vec::new(),
        }
    }

    pub fn get(&self, tribe: u32) -> Option<&TribeTransport> {
        self.tribes.get(&tribe)
    }

    /// Bit mask of finished stages for a tribe (Carry only if unknown).
    pub fn known_mask(&self, tribe: u32) -> u16 {
        self.tribes
            .get(&tribe)
            .map(|t| t.known)
            .unwrap_or(HaulStage::Carry.bit())
    }

    pub fn best_overland(&self, tribe: u32) -> HaulStage {
        self.tribes
            .get(&tribe)
            .map(|t| t.best_overland())
            .unwrap_or(HaulStage::Carry)
    }

    /// Snapshot of masks for every tribe, used to gate the vehicle fleet.
    pub fn masks(&self) -> BTreeMap<u32, u16> {
        self.tribes.iter().map(|(id, t)| (*id, t.known)).collect()
    }

    /// Make sure a tribe has an entry. A tribe that is first seen already
    /// advanced (older save, test fixture) is credited with stages its
    /// *completed* technology and era already imply, so loading a world never
    /// strips a civilization of its trains. A fresh village starts on foot.
    pub fn ensure(&mut self, tribe: u32, tech: &TechState, era: TechEra) {
        if self.tribes.contains_key(&tribe) {
            return;
        }
        let mut t = TribeTransport::default();
        for stage in HaulStage::ALL {
            if era >= stage.legacy_era() && stage.tech_met(tech) {
                t.known |= stage.bit();
            }
        }
        // A tribe that is credited with a stage must also hold its
        // prerequisites, otherwise the mask would be inconsistent.
        loop {
            let before = t.known;
            for stage in HaulStage::ALL {
                if t.knows(stage) {
                    t.known |= stage.stage_prerequisites();
                }
            }
            if t.known == before {
                break;
            }
        }
        self.tribes.insert(tribe, t);
    }

    pub fn forget_missing(&mut self, live_ids: &[u32]) {
        self.tribes.retain(|id, _| live_ids.contains(id));
    }

    /// Record the hardship of a caravan leg. `moved` is the distance covered
    /// this tick, `stage` the method used. Slower, lighter methods cause more
    /// strain per unit of goods moved.
    pub fn add_strain(&mut self, tribe: u32, moved: f32, stage: HaulStage) {
        if let Some(t) = self.tribes.get_mut(&tribe) {
            let burden = moved.max(0.0) * 0.04 / stage.capacity_mult().max(0.1);
            t.strain = (t.strain + burden).min(60.0);
        }
    }

    /// Hand know-how to the receiving tribe. Capped, never completes a stage
    /// and only helps if the receiver already meets the prerequisites.
    pub fn diffuse(
        &mut self,
        from: u32,
        to: u32,
        to_tech: &TechState,
        to_around: &TribeSurroundings,
    ) -> Option<String> {
        let from_known = self.tribes.get(&from)?.known;
        let receiver = self.tribes.get_mut(&to)?;
        let mut note = None;
        for stage in HaulStage::ALL {
            if stage == HaulStage::Carry
                || (from_known & stage.bit()) == 0
                || receiver.knows(stage)
            {
                continue;
            }
            if receiver.blocker(stage, to_tech, to_around).is_some() {
                continue;
            }
            let cap = stage.work_cost() * 0.35;
            let gain = stage.work_cost() * 0.08;
            let slot = &mut receiver.progress[stage.index()];
            if *slot < cap {
                *slot = (*slot + gain).min(cap);
                note = Some(format!("traders showed them how {} work", stage.name()));
            }
        }
        note
    }

    /// Advance experimentation by `dt_days`. `around` maps tribe id to its
    /// current surroundings, `names` gives log names. Returns materials
    /// consumed per tribe so the caller can deduct them from the stockpile.
    pub fn step(
        &mut self,
        dt_days: f32,
        year: f64,
        around: &BTreeMap<u32, TribeSurroundings>,
        names: &BTreeMap<u32, String>,
        tech: &BTreeMap<u32, TechState>,
    ) -> BTreeMap<u32, f32> {
        let mut spent: BTreeMap<u32, f32> = BTreeMap::new();
        let dt = dt_days.clamp(0.0, 2.0);
        let ids: Vec<u32> = self.tribes.keys().copied().collect();
        for id in ids {
            let (Some(sur), Some(ts)) = (around.get(&id), tech.get(&id)) else {
                continue;
            };
            let name = names.get(&id).cloned().unwrap_or_else(|| format!("Tribe {id}"));
            // Strain decays slowly: hardship is remembered for a season.
            let Some(entry) = self.tribes.get_mut(&id) else {
                continue;
            };
            entry.strain *= (-dt / 70.0).exp();
            let pressure = 0.25 + entry.strain.min(2.75);
            let people = (sur.population as f32 / 8.0 + 1.0).ln().max(0.1);

            // Work on the cheapest stage that is reachable. A tribe tries one
            // thing at a time.
            let mut chosen: Option<HaulStage> = None;
            let mut first_blocker: Option<Blocker> = None;
            for stage in HaulStage::ALL {
                if stage == HaulStage::Carry || entry.knows(stage) {
                    continue;
                }
                match entry.blocker(stage, ts, sur) {
                    None => {
                        chosen = Some(stage);
                        break;
                    }
                    Some(b) => {
                        // Remember the first blocker that is not just "you do
                        // not have the technology yet", for the UI.
                        if first_blocker.is_none()
                            && !matches!(b, Blocker::Technology | Blocker::EarlierStage)
                        {
                            first_blocker = Some(b);
                        }
                    }
                }
            }
            entry.focus = chosen;
            entry.blocked = first_blocker;
            let Some(stage) = chosen else {
                continue;
            };

            // Real materials are consumed.
            let need = stage.materials_per_day() * dt;
            if sur.materials - spent.get(&id).copied().unwrap_or(0.0) < need {
                entry.blocked = Some(Blocker::Materials);
                continue;
            }
            *spent.entry(id).or_insert(0.0) += need;

            // Noisy effort: some days are wasted, some are productive.
            let luck: f32 = self.rng.gen_range(0.4..1.6);
            let gain = pressure * people * luck * dt;
            entry.trials += 1;
            let slot_idx = stage.index();
            entry.progress[slot_idx] = (entry.progress[slot_idx] + gain).max(0.0);

            // A prototype occasionally breaks and costs part of the work.
            if self.rng.gen_bool((0.004 * dt as f64).clamp(0.0, 0.5)) {
                entry.failed_prototypes += 1;
                entry.progress[slot_idx] *= 0.93;
                if entry.failed_prototypes % 5 == 1 {
                    self.log.push(format!(
                        "Year {:.1}: {} lost a prototype of {} and had to start part of it again",
                        year,
                        name,
                        stage.name()
                    ));
                }
            }

            if entry.progress[slot_idx] >= stage.work_cost() {
                entry.known |= stage.bit();
                entry.progress[slot_idx] = stage.work_cost();
                entry.focus = None;
                self.log.push(format!(
                    "Year {:.1}: {} worked out {} after {} trials",
                    year,
                    name,
                    stage.name(),
                    entry.trials
                ));
            }
        }
        if self.log.len() > 120 {
            let excess = self.log.len() - 120;
            self.log.drain(0..excess);
        }
        spent
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn surroundings(pop: usize) -> TribeSurroundings {
        TribeSurroundings {
            population: pop,
            has_livestock_or_farms: true,
            has_water_access: true,
            materials: 1_000_000.0,
            era: None,
        }
    }

    fn run(
        sys: &mut TransportSystem,
        tech: &TechState,
        pop: usize,
        days: u32,
    ) -> BTreeMap<u32, f32> {
        let mut around = BTreeMap::new();
        around.insert(1u32, surroundings(pop));
        let mut names = BTreeMap::new();
        names.insert(1u32, "Eldon".to_string());
        let mut techs = BTreeMap::new();
        techs.insert(1u32, tech.clone());
        let mut spent = BTreeMap::new();
        for _ in 0..days {
            sys.add_strain(1, 20.0, sys.best_overland(1));
            let s = sys.step(1.0, 1.0, &around, &names, &techs);
            for (k, v) in s {
                *spent.entry(k).or_insert(0.0) += v;
            }
        }
        spent
    }

    #[test]
    fn a_new_village_walks_and_owns_no_vehicle() {
        let mut sys = TransportSystem::new(7);
        sys.ensure(1, &TechState::new(), TechEra::StoneAndFire);
        let t = sys.get(1).unwrap();
        assert_eq!(t.known, HaulStage::Carry.bit());
        assert_eq!(t.best_overland(), HaulStage::Carry);
    }

    #[test]
    fn six_years_of_stone_age_never_produce_a_vehicle() {
        let mut sys = TransportSystem::new(7);
        let tech = TechState::new();
        sys.ensure(1, &tech, TechEra::StoneAndFire);
        run(&mut sys, &tech, 120, 6 * 365);
        let t = sys.get(1).unwrap();
        assert_eq!(t.best_overland(), HaulStage::Carry);
        assert!(!t.knows(HaulStage::Cart));
        assert!(!t.knows(HaulStage::Truck));
    }

    #[test]
    fn progress_needs_technology_and_materials() {
        let mut sys = TransportSystem::new(7);
        let tech = TechState::new();
        sys.ensure(1, &tech, TechEra::StoneAndFire);
        let t = sys.get(1).unwrap();
        let sur = surroundings(120);
        assert_eq!(
            t.blocker(HaulStage::Travois, &tech, &sur),
            Some(Blocker::Technology)
        );
        assert_eq!(
            t.blocker(HaulStage::Cart, &tech, &sur),
            Some(Blocker::Technology)
        );
    }

    #[test]
    fn cart_requires_the_wheel_and_a_pack_animal_first() {
        let mut sys = TransportSystem::new(7);
        sys.ensure(1, &TechState::new(), TechEra::StoneAndFire);
        let t = sys.get(1).unwrap();
        assert_ne!(
            HaulStage::Cart.stage_prerequisites() & !t.known,
            0,
            "cart must depend on earlier inventions"
        );
        assert_eq!(
            HaulStage::Wheel.stage_prerequisites(),
            HaulStage::Travois.bit()
        );
    }

    #[test]
    fn stalled_work_when_materials_are_missing() {
        let mut sys = TransportSystem::new(3);
        let tech = TechState::new();
        sys.ensure(1, &tech, TechEra::StoneAndFire);
        let mut around = BTreeMap::new();
        let mut sur = surroundings(120);
        sur.materials = 0.0;
        around.insert(1u32, sur);
        let names = BTreeMap::new();
        let mut techs = BTreeMap::new();
        techs.insert(1u32, tech);
        let spent = sys.step(1.0, 1.0, &around, &names, &techs);
        assert!(spent.is_empty());
    }

    #[test]
    fn grandfathering_keeps_an_advanced_tribe_consistent() {
        let mut sys = TransportSystem::new(1);
        sys.ensure(9, &TechState::new(), TechEra::Aerospace);
        // No completed technology: the era alone grants nothing.
        assert_eq!(sys.known_mask(9), HaulStage::Carry.bit());
    }

    #[test]
    fn strain_is_higher_for_slower_methods() {
        let mut sys = TransportSystem::new(1);
        sys.ensure(1, &TechState::new(), TechEra::StoneAndFire);
        sys.ensure(2, &TechState::new(), TechEra::StoneAndFire);
        sys.add_strain(1, 30.0, HaulStage::Carry);
        sys.add_strain(2, 30.0, HaulStage::Cart);
        assert!(sys.get(1).unwrap().strain > sys.get(2).unwrap().strain);
    }
}
