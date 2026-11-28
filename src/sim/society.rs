//! Social stratification, land tenure, migration, crime and mobility.
//!
//! Nothing in this module is a scripted outcome. A class is a position a
//! citizen reaches from real wealth, schooling and work; land rent moves
//! wealth from tenants to owners; people leave a settlement when its food,
//! safety and opportunity compare badly with a neighbour's; and crime is a
//! function of deprivation, inequality, grievance and the reach of courts.
//!
//! The module is intentionally pure with respect to the rest of the world:
//! [`SocietySystem::step`] consumes a snapshot of each settlement and returns
//! bounded reports. `civilization.rs` applies those reports to actual beings
//! (wealth, energy, position, tribe membership), so this layer can be tested
//! without constructing a whole `Simulation`.

use crate::sim::civilization::CitizenRole;
use crate::sim::planet::GRID_W;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub const NUM_CLASSES: usize = 5;
/// Society is a slow variable: it refreshes roughly every four days.
pub const SOCIETY_INTERVAL_DAYS: f32 = 4.0;
pub const MAX_SOCIETIES: usize = 64;
pub const MAX_TRACKED_MEMBERS: usize = 8_192;
pub const MAX_PARCELS_PER_TRIBE: usize = 64;
pub const MAX_MIGRATIONS_PER_STEP: usize = 24;
pub const MAX_CRIMES_PER_STEP: usize = 32;
pub const MAX_RENT_TRANSFERS_PER_STEP: usize = 2_048;
pub const MAX_MOBILITY_EVENTS_PER_STEP: usize = 64;
pub const MAX_LOG: usize = 48;

/// Wealth, schooling and occupation sort a citizen into one of these strata.
/// The ordering is the social rank used for mobility (Laborer is the bottom).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SocialClass {
    Laborer,
    Artisan,
    Merchant,
    Scholar,
    Noble,
}

impl SocialClass {
    pub const ALL: [SocialClass; NUM_CLASSES] = [
        SocialClass::Laborer,
        SocialClass::Artisan,
        SocialClass::Merchant,
        SocialClass::Scholar,
        SocialClass::Noble,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn from_index(i: usize) -> Self {
        Self::ALL[i.min(NUM_CLASSES - 1)]
    }

    pub fn from_rank(rank: i32) -> Self {
        Self::ALL[rank.clamp(0, (NUM_CLASSES - 1) as i32) as usize]
    }

    pub fn rank(self) -> u8 {
        self as u8
    }

    pub fn name(self) -> &'static str {
        match self {
            SocialClass::Laborer => "Laborer",
            SocialClass::Artisan => "Artisan",
            SocialClass::Merchant => "Merchant",
            SocialClass::Scholar => "Scholar",
            SocialClass::Noble => "Noble",
        }
    }

    /// Baseline standing before personal achievement is added.
    pub fn base_status(self) -> f32 {
        match self {
            SocialClass::Laborer => 0.12,
            SocialClass::Artisan => 0.30,
            SocialClass::Merchant => 0.52,
            SocialClass::Scholar => 0.72,
            SocialClass::Noble => 0.90,
        }
    }

    /// A vote is not equal in a stratified settlement. This is a real weight
    /// used by elections, not a display label.
    pub fn vote_power(self) -> u32 {
        match self {
            SocialClass::Laborer | SocialClass::Artisan | SocialClass::Merchant => 1,
            SocialClass::Scholar => 2,
            SocialClass::Noble => 3,
        }
    }

    /// How much attention a speaker commands in cross-tribe diplomacy.
    pub fn social_influence(self) -> f32 {
        match self {
            SocialClass::Laborer => 0.10,
            SocialClass::Artisan => 0.25,
            SocialClass::Merchant => 0.45,
            SocialClass::Scholar => 0.70,
            SocialClass::Noble => 0.85,
        }
    }

    /// Parcels a member of this class can administer before the rest of the
    /// land is left to common use.
    pub fn land_capacity(self) -> usize {
        match self {
            SocialClass::Laborer => 1,
            SocialClass::Artisan => 2,
            SocialClass::Merchant => 6,
            SocialClass::Scholar => 2,
            SocialClass::Noble => 10,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrimeKind {
    Theft,
    Assault,
    Smuggling,
}

impl CrimeKind {
    pub fn index(self) -> usize {
        match self {
            CrimeKind::Theft => 0,
            CrimeKind::Assault => 1,
            CrimeKind::Smuggling => 2,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            CrimeKind::Theft => "theft",
            CrimeKind::Assault => "assault",
            CrimeKind::Smuggling => "smuggling",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CrimeProfile {
    pub theft: u32,
    pub assault: u32,
    pub smuggling: u32,
    pub convicted: u32,
    pub unpunished: u32,
    pub courts_used: u32,
    pub pressure: f32,
}

impl CrimeProfile {
    pub fn total(&self) -> u32 {
        self.theft + self.assault + self.smuggling
    }
}

/// A piece of settlement land. `owner_id` and `tenant_id` are stable citizen
/// ids, so ownership survives membership churn and save/load.
#[derive(Clone, Debug, PartialEq)]
pub struct LandParcel {
    pub id: u32,
    pub owner_id: Option<u64>,
    pub tenant_id: Option<u64>,
    pub tiles: f32,
    pub fertility: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct MemberStatus {
    pub id: u64,
    pub tribe_id: u32,
    pub class: SocialClass,
    pub status: f32,
    pub grievance: f32,
    pub land_tiles: f32,
    pub rent_paid: f32,
    pub rent_received: f32,
    /// Progress towards the next rank. Clamped to [-1, 1]; crossing resets it.
    pub mobility: f32,
    pub crimes_committed: u32,
    pub convictions: u32,
    pub last_class_change_day: f64,
    pub migrated_day: f64,
}

impl MemberStatus {
    fn new(id: u64, tribe_id: u32, year: f64) -> Self {
        Self {
            id,
            tribe_id,
            class: SocialClass::Laborer,
            status: SocialClass::Laborer.base_status(),
            grievance: 0.0,
            land_tiles: 0.0,
            rent_paid: 0.0,
            rent_received: 0.0,
            mobility: 0.0,
            crimes_committed: 0,
            convictions: 0,
            last_class_change_day: year * 365.25,
            migrated_day: -1.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TribeSociety {
    pub tribe_id: u32,
    pub class_counts: [u32; NUM_CLASSES],
    pub gini: f32,
    pub mean_wealth: f32,
    pub land_value: f32,
    pub rent_rate: f32,
    pub land_tiles: f32,
    pub parcels: Vec<LandParcel>,
    pub crime: CrimeProfile,
    pub unrest: f32,
    pub migrants_in: u32,
    pub migrants_out: u32,
    pub promotions: u32,
    pub demotions: u32,
    /// Push component: how well this settlement feeds its people.
    pub food_security: f32,
    /// Pull component: order, courts and absence of war.
    pub safety: f32,
    /// Pull component: work, markets, land and era.
    pub opportunity: f32,
    pub attractiveness: f32,
    pub(crate) next_parcel_id: u32,
}

impl TribeSociety {
    fn new(tribe_id: u32) -> Self {
        Self {
            tribe_id,
            class_counts: [0; NUM_CLASSES],
            gini: 0.0,
            mean_wealth: 0.0,
            land_value: 1.0,
            rent_rate: 0.002,
            land_tiles: 0.0,
            parcels: Vec::new(),
            crime: CrimeProfile::default(),
            unrest: 0.0,
            migrants_in: 0,
            migrants_out: 0,
            promotions: 0,
            demotions: 0,
            food_security: 0.0,
            safety: 0.0,
            opportunity: 0.0,
            attractiveness: 0.0,
            next_parcel_id: 1,
        }
    }

    pub fn class_count(&self, class: SocialClass) -> u32 {
        self.class_counts[class.index()]
    }
}

// ---------------------------------------------------------------------------
// Inputs and reports
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct SocietyMemberInput {
    pub id: u64,
    pub wealth: f32,
    pub education: f32,
    pub role: CitizenRole,
    pub energy_ratio: f32,
    pub homeless: bool,
}

#[derive(Clone, Debug)]
pub struct TribeSocietyInput {
    pub tribe_id: u32,
    pub center_x: f32,
    pub center_y: f32,
    pub era: u8,
    pub population: u32,
    /// 0 = starvation, 1 = secure surplus.
    pub food_security: f32,
    pub hunger_ratio: f32,
    /// External safety (war, raids), before internal crime is considered.
    pub safety: f32,
    pub farms: u16,
    pub markets: u16,
    pub jobs: u32,
    pub employed: u32,
    pub courts: u16,
    pub police: u16,
    pub prisons: u16,
    pub legitimacy: f32,
    pub corruption: f32,
    pub tax_rate: f32,
    pub at_war: bool,
    pub leader_id: Option<u64>,
    pub members: Vec<SocietyMemberInput>,
}

impl TribeSocietyInput {
    pub fn homeless_ratio(&self) -> f32 {
        if self.members.is_empty() {
            0.0
        } else {
            self.members.iter().filter(|m| m.homeless).count() as f32
                / self.members.len() as f32
        }
    }

    fn unemployed_ratio(&self) -> f32 {
        let pop = self.population.max(1) as f32;
        (1.0 - self.employed as f32 / pop).clamp(0.0, 1.0)
    }

    fn jobs_ratio(&self) -> f32 {
        (self.jobs as f32 / self.population.max(1) as f32).clamp(0.0, 1.5) / 1.5
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RentTransfer {
    pub member_id: u64,
    pub tribe_id: u32,
    /// Positive for an owner, negative for a tenant.
    pub delta: f32,
    pub land_tiles: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct CrimeEvent {
    pub tribe_id: u32,
    pub kind: CrimeKind,
    pub offender_id: u64,
    pub victim_id: Option<u64>,
    /// Wealth stolen, damage done, or value smuggled.
    pub amount: f32,
    pub convicted: bool,
    /// True when a court actually handled the case.
    pub court: bool,
    pub fine: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct MigrationEvent {
    pub being_id: u64,
    pub from_tribe: u32,
    pub to_tribe: u32,
    /// Difference in attractiveness that caused the move.
    pub pull: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct MobilityEvent {
    pub being_id: u64,
    pub from: SocialClass,
    pub to: SocialClass,
}

#[derive(Clone, Debug)]
pub struct TribeSocietyReport {
    pub tribe_id: u32,
    pub class_counts: [u32; NUM_CLASSES],
    pub gini: f32,
    pub food_security: f32,
    pub safety: f32,
    pub opportunity: f32,
    pub attractiveness: f32,
    pub crime_pressure: f32,
    pub crime_total: u32,
    pub courts_used: u32,
    pub unrest: f32,
    pub rent_paid: f32,
    pub rent_received: f32,
}

#[derive(Clone, Debug, Default)]
pub struct SocietyReport {
    pub tribes: Vec<TribeSocietyReport>,
    pub rent: Vec<RentTransfer>,
    pub crimes: Vec<CrimeEvent>,
    pub migrations: Vec<MigrationEvent>,
    pub mobility: Vec<MobilityEvent>,
    pub log: Vec<String>,
}

// ---------------------------------------------------------------------------
// System
// ---------------------------------------------------------------------------

pub struct SocietySystem {
    pub tribes: BTreeMap<u32, TribeSociety>,
    pub members: BTreeMap<u64, MemberStatus>,
    pub log: VecDeque<String>,
    pub total_migrations: u64,
    pub total_crimes: u64,
    pub total_convictions: u64,
    pub total_promotions: u64,
    pub total_demotions: u64,
    pub total_rent_moved: f64,
    pub(crate) accum_days: f32,
    rng: StdRng,
}

impl SocietySystem {
    pub fn new(seed: u64) -> Self {
        Self {
            tribes: BTreeMap::new(),
            members: BTreeMap::new(),
            log: VecDeque::with_capacity(MAX_LOG),
            total_migrations: 0,
            total_crimes: 0,
            total_convictions: 0,
            total_promotions: 0,
            total_demotions: 0,
            total_rent_moved: 0.0,
            accum_days: 0.0,
            rng: StdRng::seed_from_u64(seed ^ 0x50C1_37AB),
        }
    }

    pub fn class_of(&self, member_id: u64) -> Option<SocialClass> {
        self.members.get(&member_id).map(|m| m.class)
    }

    pub fn status_of(&self, member_id: u64) -> f32 {
        self.members
            .get(&member_id)
            .map(|m| m.status)
            .unwrap_or(0.0)
    }

    pub fn grievance_of(&self, member_id: u64) -> f32 {
        self.members
            .get(&member_id)
            .map(|m| m.grievance)
            .unwrap_or(0.0)
    }

    pub fn tribe(&self, tribe_id: u32) -> Option<&TribeSociety> {
        self.tribes.get(&tribe_id)
    }

    pub fn class_counts(&self, tribe_id: u32) -> [u32; NUM_CLASSES] {
        self.tribes
            .get(&tribe_id)
            .map(|t| t.class_counts)
            .unwrap_or([0; NUM_CLASSES])
    }

    /// Explainability hook: how attractive is `to` compared with `from`?
    pub fn migration_pressure_between(&self, from: u32, to: u32) -> f32 {
        let a = self.tribes.get(&from).map(|t| t.attractiveness).unwrap_or(0.0);
        let b = self.tribes.get(&to).map(|t| t.attractiveness).unwrap_or(0.0);
        b - a
    }

    /// Main tick. `dt_days` is accumulated internally; the heavy pass only
    /// runs once per [`SOCIETY_INTERVAL_DAYS`]. Reports are always bounded.
    pub fn step(
        &mut self,
        inputs: &[TribeSocietyInput],
        dt_days: f32,
        year: f64,
    ) -> SocietyReport {
        let mut report = SocietyReport::default();
        if dt_days <= 0.0 {
            return report;
        }
        self.accum_days += dt_days;
        if self.accum_days < SOCIETY_INTERVAL_DAYS {
            return report;
        }
        let step_dt = self.accum_days.min(SOCIETY_INTERVAL_DAYS * 2.0);
        self.accum_days = 0.0;

        self.prune(inputs);

        for input in inputs {
            if !self.tribes.contains_key(&input.tribe_id) {
                if self.tribes.len() >= MAX_SOCIETIES {
                    continue;
                }
                self.tribes
                    .insert(input.tribe_id, TribeSociety::new(input.tribe_id));
            }
            let known: BTreeSet<u64> = self.members.keys().copied().collect();
            self.track_members(input, year);
            self.update_classes(input, step_dt, year, &known, &mut report);
            let rent_before = report.rent.len();
            self.update_land(input, step_dt, &mut report);
            let (rent_paid, rent_received) = report.rent[rent_before..]
                .iter()
                .filter(|r| r.tribe_id == input.tribe_id)
                .fold((0.0_f32, 0.0_f32), |(paid, received), r| {
                    if r.delta < 0.0 {
                        (paid - r.delta, received)
                    } else {
                        (paid, received + r.delta)
                    }
                });
            self.update_crime(input, step_dt, year, &mut report);
            self.update_attractiveness(input);
            if let Some(t) = self.tribes.get(&input.tribe_id) {
                report.tribes.push(TribeSocietyReport {
                    tribe_id: t.tribe_id,
                    class_counts: t.class_counts,
                    gini: t.gini,
                    food_security: t.food_security,
                    safety: t.safety,
                    opportunity: t.opportunity,
                    attractiveness: t.attractiveness,
                    crime_pressure: t.crime.pressure,
                    crime_total: t.crime.total(),
                    courts_used: t.crime.courts_used,
                    unrest: t.unrest,
                    rent_paid,
                    rent_received,
                });
            }
        }

        self.migrate(inputs, step_dt, year, &mut report);
        self.recount_classes();
        self.flush_log(year, &mut report);
        report
    }

    fn prune(&mut self, inputs: &[TribeSocietyInput]) {
        let alive: BTreeSet<u64> = inputs
            .iter()
            .flat_map(|i| i.members.iter().map(|m| m.id))
            .collect();
        self.members.retain(|id, _| alive.contains(id));
        let live_tribes: BTreeSet<u32> = inputs.iter().map(|i| i.tribe_id).collect();
        self.tribes.retain(|id, _| live_tribes.contains(id));
    }

    fn track_members(&mut self, input: &TribeSocietyInput, year: f64) {
        for m in &input.members {
            if self.members.len() >= MAX_TRACKED_MEMBERS && !self.members.contains_key(&m.id) {
                break;
            }
            let entry = self
                .members
                .entry(m.id)
                .or_insert_with(|| MemberStatus::new(m.id, input.tribe_id, year));
            entry.tribe_id = input.tribe_id;
        }
    }

    fn update_classes(
        &mut self,
        input: &TribeSocietyInput,
        dt_days: f32,
        year: f64,
        known: &BTreeSet<u64>,
        report: &mut SocietyReport,
    ) {
        let mut wealths: Vec<f32> = input.members.iter().map(|m| m.wealth.max(0.0)).collect();
        let n = wealths.len();
        if n == 0 {
            if let Some(t) = self.tribes.get_mut(&input.tribe_id) {
                t.class_counts = [0; NUM_CLASSES];
                t.gini = 0.0;
                t.mean_wealth = 0.0;
            }
            return;
        }
        wealths.sort_by(|a, b| a.total_cmp(b));
        let quant = |p: f32| -> f32 {
            let idx = ((n - 1) as f32 * p).round() as usize;
            wealths[idx.min(n - 1)]
        };
        let p80 = quant(0.80);
        let p95 = quant(0.95);
        let sum: f32 = wealths.iter().sum();
        let mean = sum / n as f32;
        let gini = gini_of(&wealths);

        struct Update {
            id: u64,
            class: SocialClass,
            previous: SocialClass,
            fresh: bool,
            mobility: f32,
            status: f32,
            grievance: f32,
            change_day: f64,
        }

        let mut updates: Vec<Update> = Vec::with_capacity(n);
        for m in &input.members {
            let existing = self.members.get(&m.id).map(|s| (s.class, s.mobility));
            let (mut class, mut mobility) = existing.unwrap_or((SocialClass::Laborer, 0.0));
            let previous = class;
            let fresh = !known.contains(&m.id);
            let target = target_class(m, input.era, p80, p95, previous);
            let wealth_norm = (m.wealth.max(0.0) / p95.max(1.0)).clamp(0.0, 1.0);

            if fresh {
                class = target;
                mobility = 0.0;
            } else {
                let now = class.rank() as i32;
                let want = target.rank() as i32;
                if want > now {
                    mobility += (0.018 + 0.045 * m.education.clamp(0.0, 1.0) + 0.020 * wealth_norm)
                        * dt_days;
                    if mobility >= 1.0 {
                        class = SocialClass::from_rank(now + 1);
                        mobility = 0.0;
                    }
                } else if want < now {
                    mobility -=
                        (0.012 + 0.020 * wealth_norm + if m.homeless { 0.02 } else { 0.0 })
                            * dt_days;
                    if mobility <= -1.0 {
                        class = SocialClass::from_rank(now - 1);
                        mobility = 0.0;
                    }
                } else {
                    mobility *= (1.0 - (0.020 * dt_days)).clamp(0.0, 1.0);
                }
            }
            mobility = mobility.clamp(-1.0, 1.0);

            let office = if input.leader_id == Some(m.id) {
                0.10
            } else {
                0.0
            };
            let status = (class.base_status() * 0.60
                + wealth_norm * 0.22
                + m.education.clamp(0.0, 1.0) * 0.18
                + office)
                .clamp(0.02, 1.0);
            let deprivation = (1.0 - m.energy_ratio.clamp(0.0, 1.0)) * 0.45
                + if m.homeless { 0.25 } else { 0.0 }
                + (1.0 - status) * 0.10;
            let grievance = (self
                .members
                .get(&m.id)
                .map(|s| s.grievance)
                .unwrap_or(0.0)
                * 0.88
                + deprivation * 0.12)
                .clamp(0.0, 1.0);

            updates.push(Update {
                id: m.id,
                class,
                previous,
                fresh,
                mobility,
                status,
                grievance,
                change_day: year * 365.25,
            });
        }

        for u in updates {
            if let Some(s) = self.members.get_mut(&u.id) {
                s.class = u.class;
                s.mobility = u.mobility;
                s.status = u.status;
                s.grievance = u.grievance;
                if u.fresh {
                    s.last_class_change_day = u.change_day;
                } else if u.class != u.previous {
                    s.last_class_change_day = u.change_day;
                    if u.class > u.previous {
                        self.total_promotions += 1;
                        if let Some(t) = self.tribes.get_mut(&input.tribe_id) {
                            t.promotions += 1;
                        }
                    } else {
                        self.total_demotions += 1;
                        if let Some(t) = self.tribes.get_mut(&input.tribe_id) {
                            t.demotions += 1;
                        }
                    }
                    if report.mobility.len() < MAX_MOBILITY_EVENTS_PER_STEP {
                        report.mobility.push(MobilityEvent {
                            being_id: u.id,
                            from: u.previous,
                            to: u.class,
                        });
                    }
                }
            }
        }

        if let Some(t) = self.tribes.get_mut(&input.tribe_id) {
            t.gini = gini;
            t.mean_wealth = mean;
            t.class_counts = [0; NUM_CLASSES];
        }
        for m in &input.members {
            if let Some(s) = self.members.get(&m.id) {
                if let Some(t) = self.tribes.get_mut(&input.tribe_id) {
                    t.class_counts[s.class.index()] += 1;
                }
            }
        }
    }

    fn update_land(
        &mut self,
        input: &TribeSocietyInput,
        dt_days: f32,
        report: &mut SocietyReport,
    ) {
        let pop = input.members.len().max(1) as f32;
        let target_tiles =
            (pop * 2.0 + input.farms as f32 * 3.0 + input.markets as f32 * 2.0).clamp(8.0, 640.0);
        let want_parcels =
            ((target_tiles / 4.0).ceil() as usize).clamp(1, MAX_PARCELS_PER_TRIBE);

        let members: Vec<(u64, SocialClass, f32)> = input
            .members
            .iter()
            .filter_map(|m| {
                self.members
                    .get(&m.id)
                    .map(|s| (m.id, s.class, m.wealth.max(0.0)))
            })
            .collect();
        let ids: BTreeSet<u64> = members.iter().map(|(id, _, _)| *id).collect();

        // Land value rises with era, markets and local demand.
        let land_value =
            (0.65 + input.era as f32 * 0.22 + input.markets as f32 * 0.10).clamp(0.4, 6.0);
        let rent_rate = (0.0016 + input.era as f32 * 0.00035).clamp(0.001, 0.004);

        let mut deltas: BTreeMap<u64, f32> = BTreeMap::new();
        let mut owned_tiles: BTreeMap<u64, f32> = BTreeMap::new();

        {
            let Some(t) = self.tribes.get_mut(&input.tribe_id) else {
                return;
            };
            t.land_value = land_value;
            t.rent_rate = rent_rate;
            while t.parcels.len() < want_parcels {
                let id = t.next_parcel_id;
                t.next_parcel_id = t.next_parcel_id.wrapping_add(1).max(1);
                t.parcels.push(LandParcel {
                    id,
                    owner_id: None,
                    tenant_id: None,
                    tiles: 4.0,
                    fertility: 0.5 + (id % 7) as f32 * 0.05,
                });
            }
            t.parcels.truncate(want_parcels);
            t.land_tiles = t.parcels.iter().map(|p| p.tiles).sum();
            for p in &mut t.parcels {
                if p
                    .owner_id
                    .map(|id| !ids.contains(&id))
                    .unwrap_or(false)
                {
                    p.owner_id = None;
                    p.tenant_id = None;
                }
                if p
                    .tenant_id
                    .map(|id| !ids.contains(&id) || Some(id) == p.owner_id)
                    .unwrap_or(false)
                {
                    p.tenant_id = None;
                }
            }

            // Owners claim parcels in class/wealth order up to their capacity.
            let mut owners = members.clone();
            owners.sort_by(|a, b| {
                b.1.rank()
                    .cmp(&a.1.rank())
                    .then(b.2.total_cmp(&a.2))
                    .then(a.0.cmp(&b.0))
            });
            let mut claimed: BTreeMap<u64, usize> = BTreeMap::new();
            for p in &mut t.parcels {
                if p.owner_id.is_some() {
                    if let Some(owner) = p.owner_id {
                        *claimed.entry(owner).or_insert(0) += 1;
                    }
                    continue;
                }
                for (id, class, wealth) in &owners {
                    if *wealth < 0.5 {
                        continue;
                    }
                    let used = claimed.get(id).copied().unwrap_or(0);
                    if used < class.land_capacity() {
                        p.owner_id = Some(*id);
                        *claimed.entry(*id).or_insert(0) += 1;
                        break;
                    }
                }
            }

            // Tenants come from landless lower strata, poorest first.
            let mut tenants: Vec<(u64, f32)> = members
                .iter()
                .filter(|(id, class, _)| {
                    *class <= SocialClass::Artisan && !claimed.contains_key(id)
                })
                .map(|(id, _, wealth)| (*id, *wealth))
                .collect();
            tenants.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            let mut next_tenant = 0usize;
            for p in &mut t.parcels {
                let Some(owner) = p.owner_id else {
                    p.tenant_id = None;
                    continue;
                };
                owned_tiles
                    .entry(owner)
                    .and_modify(|v| *v += p.tiles)
                    .or_insert(p.tiles);
                if p.tenant_id.is_none() && !tenants.is_empty() {
                    for _ in 0..tenants.len() {
                        let (candidate, _) = tenants[next_tenant % tenants.len()];
                        next_tenant += 1;
                        if candidate != owner {
                            p.tenant_id = Some(candidate);
                            break;
                        }
                    }
                }
                let Some(tenant) = p.tenant_id else {
                    continue;
                };
                let wealth = members
                    .iter()
                    .find(|(id, _, _)| *id == tenant)
                    .map(|(_, _, w)| *w)
                    .unwrap_or(0.0);
                let rent = (p.tiles * land_value * rent_rate * dt_days).clamp(0.0, 4.0);
                let affordable = (wealth * 0.04 + 0.01).min(rent);
                if affordable > 0.0001 {
                    *deltas.entry(owner).or_insert(0.0) += affordable;
                    *deltas.entry(tenant).or_insert(0.0) -= affordable;
                }
            }
        }

        for (id, tiles) in &owned_tiles {
            if let Some(m) = self.members.get_mut(id) {
                m.land_tiles = *tiles;
            }
        }

        for (id, delta) in deltas {
            if delta.abs() < 1e-5 {
                continue;
            }
            let land = owned_tiles.get(&id).copied().unwrap_or(0.0);
            if let Some(m) = self.members.get_mut(&id) {
                if delta > 0.0 {
                    m.rent_received += delta;
                    m.grievance = (m.grievance - 0.004).clamp(0.0, 1.0);
                } else {
                    let paid = -delta;
                    m.rent_paid += paid;
                    let burden = (paid / (m.land_tiles + 0.5)).clamp(0.0, 1.0);
                    m.grievance = (m.grievance + 0.010 + burden * 0.02).clamp(0.0, 1.0);
                }
            }
            self.total_rent_moved += delta.abs() as f64;
            if report.rent.len() < MAX_RENT_TRANSFERS_PER_STEP {
                report.rent.push(RentTransfer {
                    member_id: id,
                    tribe_id: input.tribe_id,
                    delta,
                    land_tiles: land,
                });
            }
        }
    }

    fn update_crime(
        &mut self,
        input: &TribeSocietyInput,
        dt_days: f32,
        year: f64,
        report: &mut SocietyReport,
    ) {
        let pop = input.members.len();
        if pop == 0 {
            return;
        }
        let members: Vec<(u64, SocialClass, f32, f32)> = input
            .members
            .iter()
            .filter_map(|m| {
                self.members
                    .get(&m.id)
                    .map(|s| (m.id, s.class, m.wealth.max(0.0), s.grievance))
            })
            .collect();
        let gini = self.tribes.get(&input.tribe_id).map(|t| t.gini).unwrap_or(0.0);
        let avg_grievance = members.iter().map(|(_, _, _, g)| *g).sum::<f32>() / pop as f32;
        let homeless = input.homeless_ratio();
        let deprivation =
            (input.hunger_ratio * 0.55 + homeless * 0.25 + (1.0 - input.food_security) * 0.20)
                .clamp(0.0, 1.0);
        let court_reach = input.courts as f32 * 0.10 + input.police as f32 * 0.06;
        let weak_state =
            ((1.0 - input.legitimacy) * 0.20 + input.corruption * 0.15).clamp(0.0, 0.35);
        let pressure = (0.05
            + deprivation * 0.38
            + gini * 0.24
            + avg_grievance * 0.22
            + weak_state
            + if input.at_war { 0.12 } else { 0.0 }
            - court_reach * 0.55
            - input.prisons as f32 * 0.01)
            .clamp(0.0, 1.0);

        let expected = (pressure * pop as f32 * 0.006 * dt_days).clamp(0.0, 6.0);
        let mut incidents = expected.floor() as u32;
        if self.rng.gen::<f32>() < expected.fract() {
            incidents += 1;
        }
        incidents = incidents.min(6);

        let mut crimes: Vec<CrimeEvent> = Vec::new();
        for _ in 0..incidents {
            if report.crimes.len() >= MAX_CRIMES_PER_STEP {
                break;
            }
            if members.is_empty() {
                break;
            }
            // Offenders are drawn from the most aggrieved and least wealthy.
            let mut candidates: Vec<(u64, f32)> = members
                .iter()
                .map(|(id, _, wealth, grievance)| {
                    let wnorm = (wealth / (members.iter().map(|m| m.2).fold(0.0, f32::max) + 1.0))
                        .clamp(0.0, 1.0);
                    (*id, 0.10 + grievance * 2.0 + (1.0 - wnorm) * 0.6)
                })
                .collect();
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            candidates.truncate(6);
            let pick = self.rng.gen_range(0..candidates.len());
            let offender = candidates[pick].0;

            let roll = self.rng.gen::<f32>();
            let theft_weight = 0.50 + deprivation * 0.30;
            let assault_weight = 0.18 + avg_grievance * 0.35;
            let kind = if roll < theft_weight {
                CrimeKind::Theft
            } else if roll < theft_weight + assault_weight {
                CrimeKind::Assault
            } else {
                CrimeKind::Smuggling
            };

            let victim = match kind {
                CrimeKind::Theft => members
                    .iter()
                    .filter(|(id, _, _, _)| *id != offender)
                    .max_by(|a, b| a.2.total_cmp(&b.2).then(b.0.cmp(&a.0)))
                    .map(|(id, _, _, _)| *id),
                CrimeKind::Assault => {
                    if members.len() < 2 {
                        None
                    } else {
                        let mut idx = self.rng.gen_range(0..members.len());
                        if members[idx].0 == offender {
                            idx = (idx + 1) % members.len();
                        }
                        Some(members[idx].0)
                    }
                }
                CrimeKind::Smuggling => None,
            };
            if matches!(kind, CrimeKind::Theft | CrimeKind::Assault) && victim.is_none() {
                continue;
            }

            let amount = match kind {
                CrimeKind::Theft => members
                    .iter()
                    .find(|(id, _, _, _)| Some(*id) == victim)
                    .map(|(_, _, w, _)| (w * 0.03).clamp(0.05, 3.0))
                    .unwrap_or(0.05),
                CrimeKind::Assault => (1.5 + pressure * 6.0).clamp(0.5, 8.0),
                CrimeKind::Smuggling => (0.2 + pressure * 1.6).clamp(0.1, 2.0),
            };

            let handled_by_court = input.courts > 0;
            let conviction_chance = (0.05
                + court_reach
                + input.legitimacy * 0.10
                - input.corruption * 0.20
                - pressure * 0.10)
                .clamp(0.01, 0.92);
            let convicted = handled_by_court && self.rng.gen::<f32>() < conviction_chance;
            let fine = if convicted {
                (amount * 1.2 + 0.05).clamp(0.0, 3.0)
            } else {
                0.0
            };

            crimes.push(CrimeEvent {
                tribe_id: input.tribe_id,
                kind,
                offender_id: offender,
                victim_id: victim,
                amount,
                convicted,
                court: handled_by_court,
                fine,
            });
        }

        for crime in &crimes {
            if let Some(m) = self.members.get_mut(&crime.offender_id) {
                m.crimes_committed = m.crimes_committed.saturating_add(1);
                if crime.convicted {
                    m.convictions = m.convictions.saturating_add(1);
                    m.status = (m.status - 0.12).max(0.02);
                    m.grievance = (m.grievance + 0.10).clamp(0.0, 1.0);
                    m.mobility = (m.mobility - 0.35).clamp(-1.0, 1.0);
                } else {
                    m.grievance = (m.grievance + 0.02).clamp(0.0, 1.0);
                }
            }
        }
        // A convicted offender may fall a rank; this is punishment, not a
        // scripted event.
        let mut demotions: Vec<MobilityEvent> = Vec::new();
        for crime in &crimes {
            if !crime.convicted {
                continue;
            }
            if let Some(m) = self.members.get_mut(&crime.offender_id) {
                if m.class.rank() > 0 && m.mobility <= -1.0 {
                    let from = m.class;
                    m.class = SocialClass::from_rank(from.rank() as i32 - 1);
                    m.mobility = 0.0;
                    m.last_class_change_day = year * 365.25;
                    if report.mobility.len() < MAX_MOBILITY_EVENTS_PER_STEP {
                        report.mobility.push(MobilityEvent {
                            being_id: m.id,
                            from,
                            to: m.class,
                        });
                    }
                    demotions.push(MobilityEvent {
                        being_id: m.id,
                        from,
                        to: m.class,
                    });
                }
            }
        }
        if !demotions.is_empty() {
            self.total_demotions += demotions.len() as u64;
            if let Some(t) = self.tribes.get_mut(&input.tribe_id) {
                t.demotions += demotions.len() as u32;
            }
        }

        let total_crimes = crimes.len() as u32;
        let convictions = crimes.iter().filter(|c| c.convicted).count() as u32;
        if total_crimes > 0 {
            self.total_crimes += total_crimes as u64;
            self.total_convictions += convictions as u64;
        }
        if let Some(t) = self.tribes.get_mut(&input.tribe_id) {
            t.crime.pressure = pressure;
            t.crime.theft += crimes
                .iter()
                .filter(|c| c.kind == CrimeKind::Theft)
                .count() as u32;
            t.crime.assault += crimes
                .iter()
                .filter(|c| c.kind == CrimeKind::Assault)
                .count() as u32;
            t.crime.smuggling += crimes
                .iter()
                .filter(|c| c.kind == CrimeKind::Smuggling)
                .count() as u32;
            t.crime.convicted += convictions;
            t.crime.unpunished += total_crimes - convictions;
            if input.courts > 0 {
                t.crime.courts_used += total_crimes;
            }
            let unrest = (0.45 * avg_grievance
                + 0.35 * pressure
                + 0.20 * (1.0 - input.legitimacy))
                .clamp(0.0, 1.0);
            t.unrest = unrest;
        }

        for crime in crimes {
            if report.crimes.len() < MAX_CRIMES_PER_STEP {
                report.crimes.push(crime);
            }
        }
    }

    fn update_attractiveness(&mut self, input: &TribeSocietyInput) {
        let Some(t) = self.tribes.get(&input.tribe_id) else {
            return;
        };
        let food = input.food_security.clamp(0.0, 1.0);
        let crime = t.crime.pressure;
        let courts = input.courts as f32 * 0.035 + input.police as f32 * 0.025;
        let safety =
            (input.safety.clamp(0.0, 1.0) * (1.0 - crime * 0.55) + courts).clamp(0.0, 1.0);
        let land_per_capita = (t.land_tiles / input.population.max(1) as f32).clamp(0.0, 8.0) / 8.0;
        let opportunity = (input.jobs_ratio() * 0.40
            + input.era as f32 * 0.035
            + input.markets as f32 * 0.06
            + (1.0 - input.homeless_ratio()) * 0.20
            + land_per_capita * 0.20
            + (1.0 - input.unemployed_ratio()) * 0.10)
            .clamp(0.0, 1.0);
        let attractiveness = (food * 0.45 + safety * 0.30 + opportunity * 0.25).clamp(0.0, 1.0);
        if let Some(t) = self.tribes.get_mut(&input.tribe_id) {
            t.food_security = food;
            t.safety = safety;
            t.opportunity = opportunity;
            t.attractiveness = attractiveness;
        }
    }

    fn migrate(
        &mut self,
        inputs: &[TribeSocietyInput],
        dt_days: f32,
        year: f64,
        report: &mut SocietyReport,
    ) {
        if self.tribes.len() < 2 {
            return;
        }
        let mut centers: BTreeMap<u32, (f32, f32)> = BTreeMap::new();
        for input in inputs {
            centers.insert(input.tribe_id, (input.center_x, input.center_y));
        }
        let order: Vec<(u32, f32)> = self
            .tribes
            .iter()
            .map(|(id, t)| (*id, t.attractiveness))
            .collect();
        let mut moved: BTreeSet<u64> = BTreeSet::new();
        let mut migrations: Vec<MigrationEvent> = Vec::new();

        for (src_id, src_attr) in &order {
            if migrations.len() >= MAX_MIGRATIONS_PER_STEP {
                break;
            }
            let Some((src_x, src_y)) = centers.get(src_id).copied() else {
                continue;
            };
            let mut best: Option<(u32, f32)> = None;
            for (dst_id, dst_attr) in &order {
                if dst_id == src_id {
                    continue;
                }
                let Some((dst_x, dst_y)) = centers.get(dst_id).copied() else {
                    continue;
                };
                let dx = wrapped_dx(src_x, dst_x);
                let dy = src_y - dst_y;
                let distance = (dx * dx + dy * dy).sqrt();
                if distance > 420.0 {
                    continue;
                }
                let pull = dst_attr - src_attr;
                if pull <= 0.12 {
                    continue;
                }
                if best
                    .map(|(_, b)| pull > b)
                    .unwrap_or(true)
                {
                    best = Some((*dst_id, pull));
                }
            }
            let Some((dst_id, pull)) = best else {
                continue;
            };
            let src_pop = self
                .members
                .values()
                .filter(|m| m.tribe_id == *src_id)
                .count();
            if src_pop < 4 {
                continue;
            }
            let quota = ((pull * src_pop as f32 * 0.05 * (dt_days / SOCIETY_INTERVAL_DAYS))
                .round() as usize)
                .clamp(1, 3);
            let mut candidates: Vec<(u64, f32)> = self
                .members
                .values()
                .filter(|m| {
                    m.tribe_id == *src_id
                        && !moved.contains(&m.id)
                        && m.class != SocialClass::Noble
                })
                .map(|m| (m.id, m.grievance))
                .collect();
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let take = quota.min(candidates.len()).min(MAX_MIGRATIONS_PER_STEP - migrations.len());
            let before = migrations.len();
            for (id, _) in candidates.into_iter().take(take) {
                if !moved.insert(id) {
                    continue;
                }
                if let Some(m) = self.members.get_mut(&id) {
                    m.tribe_id = dst_id;
                    m.migrated_day = year * 365.25;
                    m.grievance = (m.grievance - 0.15).max(0.0);
                }
                migrations.push(MigrationEvent {
                    being_id: id,
                    from_tribe: *src_id,
                    to_tribe: dst_id,
                    pull,
                });
            }
            let moved_now = migrations.len() - before;
            if moved_now > 0 {
                self.total_migrations = self.total_migrations.saturating_add(moved_now as u64);
                if let Some(t) = self.tribes.get_mut(src_id) {
                    t.migrants_out = t.migrants_out.saturating_add(moved_now as u32);
                }
                if let Some(t) = self.tribes.get_mut(&dst_id) {
                    t.migrants_in = t.migrants_in.saturating_add(moved_now as u32);
                }
                if report.log.len() < 12 {
                    report.log.push(format!(
                        "{} people left tribe #{} for #{} (pull {:+.2})",
                        moved_now, src_id, dst_id, pull
                    ));
                }
            }
        }

        let remaining = MAX_MIGRATIONS_PER_STEP.saturating_sub(report.migrations.len());
        report.migrations.extend(migrations.into_iter().take(remaining));
    }

    fn recount_classes(&mut self) {
        for t in self.tribes.values_mut() {
            t.class_counts = [0; NUM_CLASSES];
        }
        for m in self.members.values() {
            if let Some(t) = self.tribes.get_mut(&m.tribe_id) {
                t.class_counts[m.class.index()] += 1;
            }
        }
    }

    fn flush_log(&mut self, year: f64, report: &mut SocietyReport) {
        for msg in &report.log {
            if self.log.len() >= MAX_LOG {
                self.log.pop_front();
            }
            self.log.push_back(format!("[Yr {:.1}] {}", year, msg));
        }
    }
}

fn target_class(
    m: &SocietyMemberInput,
    era: u8,
    p80: f32,
    p95: f32,
    current: SocialClass,
) -> SocialClass {
    let wealth = m.wealth.max(0.0);
    let education = m.education.clamp(0.0, 1.0);
    if (wealth >= p95 && wealth > 2.0 && (education >= 0.55 || current == SocialClass::Noble))
        || (current == SocialClass::Noble && wealth >= p80)
    {
        return SocialClass::Noble;
    }
    if m.role == CitizenRole::Scholar && education >= 0.60 {
        return SocialClass::Scholar;
    }
    if wealth >= p80.max(2.0) && (era >= 1 || m.role == CitizenRole::Builder) {
        return SocialClass::Merchant;
    }
    if m.role == CitizenRole::Builder || education >= 0.30 {
        return SocialClass::Artisan;
    }
    SocialClass::Laborer
}

fn gini_of(sorted_ascending: &[f32]) -> f32 {
    let n = sorted_ascending.len();
    if n == 0 {
        return 0.0;
    }
    let sum: f32 = sorted_ascending.iter().sum();
    if sum <= 1e-5 {
        return 0.0;
    }
    let weight: f32 = sorted_ascending
        .iter()
        .enumerate()
        .map(|(i, v)| (i as f32 + 1.0) * v)
        .sum();
    ((2.0 * weight) / (n as f32 * sum) - (n as f32 + 1.0) / n as f32).clamp(0.0, 1.0)
}

fn wrapped_dx(from: f32, to: f32) -> f32 {
    let d = to - from;
    if d > GRID_W as f32 * 0.5 {
        d - GRID_W as f32
    } else if d < -(GRID_W as f32) * 0.5 {
        d + GRID_W as f32
    } else {
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn member(
        id: u64,
        wealth: f32,
        education: f32,
        role: CitizenRole,
        energy: f32,
        homeless: bool,
    ) -> SocietyMemberInput {
        SocietyMemberInput {
            id,
            wealth,
            education,
            role,
            energy_ratio: energy,
            homeless,
        }
    }

    fn tribe_input(tribe_id: u32, members: Vec<SocietyMemberInput>) -> TribeSocietyInput {
        let pop = members.len() as u32;
        TribeSocietyInput {
            tribe_id,
            center_x: 100.0 + tribe_id as f32 * 40.0,
            center_y: 300.0,
            era: 1,
            population: pop.max(1),
            food_security: 0.6,
            hunger_ratio: 0.1,
            safety: 0.8,
            farms: 2,
            markets: 1,
            jobs: pop,
            employed: pop,
            courts: 0,
            police: 0,
            prisons: 0,
            legitimacy: 0.6,
            corruption: 0.1,
            tax_rate: 0.3,
            at_war: false,
            leader_id: None,
            members,
        }
    }

    fn sample_population(start: u64, n: usize) -> Vec<SocietyMemberInput> {
        (0..n)
            .map(|i| {
                let wealth = (i * i) as f32 * 0.35 + 0.5;
                let education = (i as f32 / n as f32).clamp(0.0, 1.0);
                member(
                    start + i as u64,
                    wealth,
                    education,
                    if i % 5 == 0 {
                        CitizenRole::Builder
                    } else if i % 7 == 0 {
                        CitizenRole::Scholar
                    } else {
                        CitizenRole::Forager
                    },
                    0.85,
                    false,
                )
            })
            .collect()
    }

    /// Run enough steps for the slow society pass to execute `ticks` times.
    fn run(
        sys: &mut SocietySystem,
        input: &TribeSocietyInput,
        ticks: usize,
        year: &mut f64,
    ) -> SocietyReport {
        let mut all = SocietyReport::default();
        for _ in 0..ticks {
            *year += SOCIETY_INTERVAL_DAYS as f64 / 365.25;
            let r = sys.step(std::slice::from_ref(input), SOCIETY_INTERVAL_DAYS, *year);
            all.rent.extend(r.rent);
            all.crimes.extend(r.crimes);
            all.migrations.extend(r.migrations);
            all.mobility.extend(r.mobility);
            all.tribes.extend(r.tribes);
            all.log.extend(r.log);
        }
        all
    }

    #[test]
    fn classes_emerge_from_wealth_education_and_role() {
        let members = sample_population(1, 40);
        let input = tribe_input(1, members);
        let mut sys = SocietySystem::new(7);
        let mut year = 0.0;
        let report = run(&mut sys, &input, 4, &mut year);
        let counts = sys.class_counts(1);
        assert!(report.tribes.len() >= 1);
        assert!(counts[SocialClass::Laborer.index()] > 0);
        assert!(
            counts[SocialClass::Merchant.index()] + counts[SocialClass::Noble.index()] > 0,
            "wealthy members must not all stay labourers: {:?}",
            counts
        );
        let rich = sys.class_of(40).unwrap();
        let poor = sys.class_of(1).unwrap();
        assert!(
            rich >= poor,
            "richer member {:?} should not rank below poorer {:?}",
            rich,
            poor
        );
        let class_sum: u32 = counts.iter().sum();
        assert_eq!(class_sum as usize, input.members.len());
    }

    #[test]
    fn migration_follows_real_push_pull_and_does_not_fire_between_equals() {
        let mut poor_members = Vec::new();
        let mut rich_members = Vec::new();
        for i in 0..20u64 {
            poor_members.push(member(i + 1, 1.0, 0.2, CitizenRole::Forager, 0.4, true));
            rich_members.push(member(i + 101, 12.0, 0.4, CitizenRole::Builder, 0.9, false));
        }
        let mut poor = tribe_input(1, poor_members);
        poor.food_security = 0.10;
        poor.hunger_ratio = 0.8;
        poor.safety = 0.20;
        poor.jobs = 4;
        poor.employed = 2;
        poor.center_x = 100.0;
        let mut rich = tribe_input(2, rich_members);
        rich.food_security = 0.95;
        rich.hunger_ratio = 0.0;
        rich.safety = 0.95;
        rich.jobs = 40;
        rich.employed = 40;
        rich.center_x = 260.0;

        let mut sys = SocietySystem::new(11);
        let mut year = 0.0;
        let mut all = SocietyReport::default();
        for _ in 0..6 {
            year += SOCIETY_INTERVAL_DAYS as f64 / 365.25;
            let r = sys.step(&[poor.clone(), rich.clone()], SOCIETY_INTERVAL_DAYS, year);
            all.migrations.extend(r.migrations);
        }
        assert!(!all.migrations.is_empty(), "push-pull should move people");
        assert!(all
            .migrations
            .iter()
            .all(|m| m.from_tribe == 1 && m.to_tribe == 2));
        assert!(sys.migration_pressure_between(1, 2) > 0.12);

        // Two identical settlements have no reason to exchange people.
        let mut equal = SocietySystem::new(12);
        let mut year = 0.0;
        let mut equal_migrations = 0;
        for _ in 0..6 {
            year += SOCIETY_INTERVAL_DAYS as f64 / 365.25;
            let r = equal.step(
                &[poor.clone(), poor.clone()],
                SOCIETY_INTERVAL_DAYS,
                year,
            );
            equal_migrations += r.migrations.len();
        }
        assert_eq!(equal_migrations, 0);
    }

    #[test]
    fn rent_moves_wealth_from_tenants_to_land_owners() {
        let mut members = Vec::new();
        for i in 0..6u64 {
            members.push(member(i + 1, 40.0, 0.9, CitizenRole::Scholar, 0.95, false));
        }
        for i in 0..14u64 {
            members.push(member(i + 101, 1.0, 0.1, CitizenRole::Forager, 0.8, false));
        }
        let mut input = tribe_input(3, members);
        input.markets = 2;
        input.farms = 4;
        let mut sys = SocietySystem::new(13);
        let mut year = 0.0;
        let report = run(&mut sys, &input, 3, &mut year);
        assert!(!report.rent.is_empty(), "landed society must charge rent");
        let paid: f32 = report.rent.iter().filter(|r| r.delta < 0.0).map(|r| -r.delta).sum();
        let received: f32 = report.rent.iter().filter(|r| r.delta > 0.0).map(|r| r.delta).sum();
        assert!(paid > 0.0);
        assert!((paid - received).abs() < 1e-3);
        assert!(report.rent.iter().any(|r| r.land_tiles > 0.0));
        assert!(sys.total_rent_moved > 0.0);
        let tenant = sys.members.values().find(|m| m.rent_paid > 0.0);
        assert!(tenant.is_some(), "tenants must actually pay");
        let owner = sys.members.values().find(|m| m.rent_received > 0.0);
        assert!(owner.is_some(), "owners must actually receive");
    }

    #[test]
    fn crime_comes_from_deprivation_and_courts_change_the_outcome() {
        let mut desperate_members = Vec::new();
        let mut orderly_members = Vec::new();
        for i in 0..40u64 {
            desperate_members.push(member(i + 1, 0.5, 0.1, CitizenRole::Forager, 0.2, true));
        }
        for i in 0..60u64 {
            orderly_members.push(member(i + 101, 4.0, 0.5, CitizenRole::Builder, 0.95, false));
        }
        let mut desperate = tribe_input(1, desperate_members);
        desperate.food_security = 0.05;
        desperate.hunger_ratio = 0.9;
        desperate.legitimacy = 0.15;
        desperate.corruption = 0.4;
        let mut orderly = tribe_input(2, orderly_members);
        orderly.food_security = 0.55;
        orderly.hunger_ratio = 0.25;
        orderly.legitimacy = 0.85;
        orderly.corruption = 0.05;
        orderly.courts = 1;
        orderly.police = 1;
        orderly.prisons = 1;

        let mut sys = SocietySystem::new(17);
        let mut year = 0.0;
        let mut desperate_crimes = 0;
        let mut orderly_crimes = 0;
        for _ in 0..60 {
            year += SOCIETY_INTERVAL_DAYS as f64 / 365.25;
            let r = sys.step(&[desperate.clone(), orderly.clone()], SOCIETY_INTERVAL_DAYS, year);
            desperate_crimes += r.crimes.iter().filter(|c| c.tribe_id == 1).count();
            orderly_crimes += r.crimes.iter().filter(|c| c.tribe_id == 2).count();
        }
        assert!(
            desperate_crimes > orderly_crimes,
            "deprivation must drive more crime ({} vs {})",
            desperate_crimes,
            orderly_crimes
        );
        let desperate_state = sys.tribe(1).unwrap();
        let orderly_state = sys.tribe(2).unwrap();
        assert!(desperate_state.crime.pressure > orderly_state.crime.pressure);
        assert!(orderly_state.crime.courts_used > 0);
        assert!(orderly_state.crime.convicted > 0, "courts must convict some crimes");
        assert!(sys.total_crimes > 0);
        assert!(sys.total_convictions > 0);
    }

    #[test]
    fn social_mobility_changes_rank_when_conditions_change() {
        let members: Vec<SocietyMemberInput> = (0..10u64)
            .map(|i| member(i + 1, 1.0, 0.05, CitizenRole::Forager, 0.7, false))
            .collect();
        let input = tribe_input(1, members);
        let mut sys = SocietySystem::new(19);
        let mut year = 0.0;
        run(&mut sys, &input, 2, &mut year);
        assert_eq!(sys.class_of(1).unwrap(), SocialClass::Laborer);
        let start_rank = sys.class_of(1).unwrap().rank();

        // The same person acquires schooling and capital.
        let mut improved = input.clone();
        for m in &mut improved.members {
            m.wealth = 30.0;
            m.education = 0.8;
            m.role = CitizenRole::Scholar;
            m.energy_ratio = 0.95;
        }
        let report = run(&mut sys, &improved, 40, &mut year);
        let rank = sys.class_of(1).unwrap().rank();
        assert!(
            rank > start_rank,
            "mobility should raise rank ({} -> {})",
            start_rank,
            rank
        );
        assert!(!report.mobility.is_empty());
        assert!(sys.total_promotions > 0);
    }

    #[test]
    fn bounds_hold_under_adversarial_load() {
        let mut members = Vec::new();
        for i in 0..400u64 {
            members.push(member(
                i + 1,
                (i % 50) as f32,
                (i % 10) as f32 / 10.0,
                CitizenRole::Forager,
                (i % 100) as f32 / 100.0,
                i % 3 == 0,
            ));
        }
        let mut inputs = Vec::new();
        for tid in 0..70u32 {
            let mut input = tribe_input(tid, members.clone());
            input.food_security = 0.1;
            input.hunger_ratio = 0.9;
            input.courts = 2;
            input.center_x = (tid as f32 * 17.0).rem_euclid(GRID_W as f32);
            input.center_y = 100.0 + (tid as f32 * 7.0).rem_euclid(400.0);
            inputs.push(input);
        }
        let mut sys = SocietySystem::new(23);
        let mut year = 0.0;
        for _ in 0..30 {
            year += SOCIETY_INTERVAL_DAYS as f64 / 365.25;
            let r = sys.step(&inputs, SOCIETY_INTERVAL_DAYS, year);
            assert!(r.crimes.len() <= MAX_CRIMES_PER_STEP);
            assert!(r.migrations.len() <= MAX_MIGRATIONS_PER_STEP);
            assert!(r.rent.len() <= MAX_RENT_TRANSFERS_PER_STEP);
            assert!(r.mobility.len() <= MAX_MOBILITY_EVENTS_PER_STEP);
        }
        assert!(sys.tribes.len() <= MAX_SOCIETIES);
        assert!(sys.members.len() <= MAX_TRACKED_MEMBERS);
        assert!(sys.log.len() <= MAX_LOG);
        for t in sys.tribes.values() {
            assert!(t.parcels.len() <= MAX_PARCELS_PER_TRIBE);
            assert!(t.gini.is_finite() && (0.0..=1.0).contains(&t.gini));
            assert!(t.crime.pressure.is_finite());
        }
        for m in sys.members.values() {
            assert!((0.0..=1.0).contains(&m.status));
            assert!((0.0..=1.0).contains(&m.grievance));
            assert!(m.mobility.is_finite());
            assert!(m.land_tiles >= 0.0);
        }
    }
}
