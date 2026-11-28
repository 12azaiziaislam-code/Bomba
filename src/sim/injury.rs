//! Bounded pain / bleeding / shock / infection, blood decals, distress
//! signals and massacre memory.
//!
//! Everything here is intentionally abstract: severities are normalized
//! `0.0..=1.0` values and body locations are coarse regions, never graphic
//! detail. Every collection has a hard cap and every decay is time-based, so
//! the layer is safe under fast-forward and long-running worlds.

use std::collections::VecDeque;

/// At most this many injuries are tracked per being. Additional hits merge
/// into an existing wound or replace the lightest one.
pub const MAX_ACTIVE_INJURIES: usize = 6;

/// Hard cap on simultaneously drawn blood decals. New spills coalesce with
/// nearby stains first and otherwise replace the oldest stain.
pub const MAX_BLOOD_DECALS: usize = 384;

/// Hard cap on active distress signals (screams, agony, death rattles).
pub const MAX_DISTRESS_EVENTS: usize = 64;

/// Hard cap on remembered massacres.
pub const MAX_MASSACRE_RECORDS: usize = 48;

/// A blood stain loses its intensity over roughly this many simulated days.
pub const BLOOD_FADE_DAYS: f32 = 5.0;

/// Distress events stay visible/audible for this long, then are recycled.
pub const DISTRESS_LIFETIME_DAYS: f32 = 0.08;

/// Radius within which an agonized signal is heard.
pub const DISTRESS_HEARING_RADIUS: f32 = 36.0;

/// A lethal event with at least this many deaths is remembered as a massacre.
pub const MASSACRE_THRESHOLD: u32 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InjuryType {
    Cut,
    Stab,
    Fracture,
    Burn,
    Crush,
}

impl InjuryType {
    pub const ALL: [InjuryType; 5] = [
        InjuryType::Cut,
        InjuryType::Stab,
        InjuryType::Fracture,
        InjuryType::Burn,
        InjuryType::Crush,
    ];

    pub fn name(self) -> &'static str {
        match self {
            InjuryType::Cut => "cut",
            InjuryType::Stab => "stab",
            InjuryType::Fracture => "fracture",
            InjuryType::Burn => "burn",
            InjuryType::Crush => "crush",
        }
    }

    /// Normalized bleed rate contribution per unit severity.
    pub fn bleeding_factor(self) -> f32 {
        match self {
            InjuryType::Cut => 0.55,
            InjuryType::Stab => 0.90,
            InjuryType::Fracture => 0.08,
            InjuryType::Burn => 0.22,
            InjuryType::Crush => 0.50,
        }
    }

    /// Normalized pain contribution per unit severity.
    pub fn pain_factor(self) -> f32 {
        match self {
            InjuryType::Cut => 0.55,
            InjuryType::Stab => 0.80,
            InjuryType::Fracture => 0.95,
            InjuryType::Burn => 1.00,
            InjuryType::Crush => 0.85,
        }
    }

    /// Normalized acute shock contribution per unit severity.
    pub fn shock_factor(self) -> f32 {
        match self {
            InjuryType::Cut => 0.20,
            InjuryType::Stab => 0.55,
            InjuryType::Fracture => 0.45,
            InjuryType::Burn => 0.65,
            InjuryType::Crush => 0.75,
        }
    }

    /// Infection risk per unit severity and day.
    pub fn infection_risk(self) -> f32 {
        match self {
            InjuryType::Cut => 0.35,
            InjuryType::Stab => 0.60,
            InjuryType::Fracture => 0.18,
            InjuryType::Burn => 0.50,
            InjuryType::Crush => 0.32,
        }
    }

    /// Severity healed per simulated day under good rest and care.
    pub fn heal_rate(self) -> f32 {
        match self {
            InjuryType::Cut => 0.085,
            InjuryType::Stab => 0.060,
            InjuryType::Fracture => 0.032,
            InjuryType::Burn => 0.048,
            InjuryType::Crush => 0.040,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyLocation {
    Head,
    Torso,
    Arm,
    Leg,
}

impl BodyLocation {
    pub const ALL: [BodyLocation; 4] = [
        BodyLocation::Head,
        BodyLocation::Torso,
        BodyLocation::Arm,
        BodyLocation::Leg,
    ];

    pub fn name(self) -> &'static str {
        match self {
            BodyLocation::Head => "head",
            BodyLocation::Torso => "torso",
            BodyLocation::Arm => "arm",
            BodyLocation::Leg => "leg",
        }
    }

    pub fn bleeding_mult(self) -> f32 {
        match self {
            BodyLocation::Head => 1.25,
            BodyLocation::Torso => 1.10,
            BodyLocation::Arm => 0.85,
            BodyLocation::Leg => 0.95,
        }
    }

    pub fn pain_mult(self) -> f32 {
        match self {
            BodyLocation::Head => 1.20,
            BodyLocation::Torso => 1.05,
            BodyLocation::Arm => 0.85,
            BodyLocation::Leg => 0.90,
        }
    }

    pub fn shock_mult(self) -> f32 {
        match self {
            BodyLocation::Head => 1.30,
            BodyLocation::Torso => 1.15,
            BodyLocation::Arm => 0.75,
            BodyLocation::Leg => 0.85,
        }
    }

    /// Deterministic location choice from a stable hash. No RNG is consumed.
    pub fn from_hash(hash: u64) -> Self {
        match hash % 4 {
            0 => BodyLocation::Head,
            1 => BodyLocation::Torso,
            2 => BodyLocation::Arm,
            _ => BodyLocation::Leg,
        }
    }
}

/// One bounded wound on a being.
#[derive(Clone, Copy, Debug)]
pub struct Injury {
    pub kind: InjuryType,
    pub location: BodyLocation,
    pub severity: f32,
    pub age_days: f32,
    pub treated: bool,
}

impl Injury {
    pub fn new(kind: InjuryType, location: BodyLocation, severity: f32) -> Self {
        Self {
            kind,
            location,
            severity: severity.clamp(0.01, 1.0),
            age_days: 0.0,
            treated: false,
        }
    }

    pub fn bleeding(&self) -> f32 {
        let treatment = if self.treated { 0.35 } else { 1.0 };
        self.severity * self.kind.bleeding_factor() * self.location.bleeding_mult() * treatment
    }

    pub fn pain(&self) -> f32 {
        let fresh = (1.0 - self.age_days * 0.08).clamp(0.45, 1.0);
        self.severity * self.kind.pain_factor() * self.location.pain_mult() * fresh
    }

    pub fn shock(&self) -> f32 {
        self.severity.powf(1.4) * self.kind.shock_factor() * self.location.shock_mult()
    }

    /// Untreated and older wounds become more dangerous until infection peaks.
    pub fn infection_pressure(&self) -> f32 {
        let treatment = if self.treated { 0.12 } else { 1.0 };
        let maturity = (self.age_days * 0.35).clamp(0.0, 1.0);
        self.severity * self.kind.infection_risk() * maturity * treatment
    }

    /// Advances healing. Returns `true` once the wound has effectively closed.
    pub fn advance(&mut self, dt_days: f32, resting: bool, care: bool) -> bool {
        let dt = dt_days.clamp(0.0, 7.0);
        self.age_days += dt;
        if care {
            self.treated = true;
        }
        let recovery = 1.0
            + if resting { 0.65 } else { 0.0 }
            + if care { 0.85 } else { 0.0 };
        self.severity =
            (self.severity - self.kind.heal_rate() * recovery * dt).clamp(0.0, 1.0);
        self.severity <= 0.01
    }
}

/// Per-being collection of active injuries plus systemic infection.
#[derive(Clone, Debug, Default)]
pub struct InjurySet {
    wounds: [Option<Injury>; MAX_ACTIVE_INJURIES],
    systemic_infection: f32,
}

impl InjurySet {
    pub fn add(&mut self, injury: Injury) {
        // Merge with a similar existing wound first; this keeps the per-being
        // array bounded even under repeated area damage.
        for slot in self.wounds.iter_mut().flatten() {
            if slot.kind == injury.kind && slot.location == injury.location {
                slot.severity = (slot.severity + injury.severity * 0.6).min(1.0);
                slot.age_days = slot.age_days.min(injury.age_days);
                slot.treated &= injury.treated;
                return;
            }
        }
        if let Some(slot) = self.wounds.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(injury);
            return;
        }
        // Full: replace the lightest wound if the new one is worse.
        let mut lightest = 0usize;
        let mut lightest_sev = f32::MAX;
        for (i, slot) in self.wounds.iter().enumerate() {
            if let Some(w) = slot {
                if w.severity < lightest_sev {
                    lightest = i;
                    lightest_sev = w.severity;
                }
            }
        }
        if injury.severity >= lightest_sev {
            self.wounds[lightest] = Some(injury);
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &Injury> {
        self.wounds.iter().flatten()
    }

    pub fn len(&self) -> usize {
        self.wounds.iter().flatten().count()
    }

    pub fn is_empty(&self) -> bool {
        self.wounds.iter().all(Option::is_none)
    }

    /// Aggregate 0..1 wound severity.
    pub fn severity(&self) -> f32 {
        (self.iter().map(|w| w.severity).sum::<f32>() / 1.35).clamp(0.0, 1.0)
    }

    pub fn bleeding(&self) -> f32 {
        self.iter().map(Injury::bleeding).sum::<f32>().clamp(0.0, 1.0)
    }

    pub fn pain(&self) -> f32 {
        self.iter().map(Injury::pain).sum::<f32>().clamp(0.0, 1.0)
    }

    pub fn acute_shock(&self) -> f32 {
        self.iter().map(Injury::shock).sum::<f32>().clamp(0.0, 1.0)
    }

    pub fn infection_pressure(&self) -> f32 {
        self.iter()
            .map(Injury::infection_pressure)
            .sum::<f32>()
            .clamp(0.0, 1.0)
    }

    pub fn systemic_infection(&self) -> f32 {
        self.systemic_infection.clamp(0.0, 1.0)
    }

    pub fn worst(&self) -> Option<Injury> {
        self.iter().copied().max_by(|a, b| a.severity.total_cmp(&b.severity))
    }

    /// Ages, heals and (for untreated wounds) worsens systemic infection.
    /// `dt_days` is clamped so a pathological fast-forward cannot overflow.
    pub fn advance(&mut self, dt_days: f32, resting: bool, care: bool) {
        let dt = dt_days.clamp(0.0, 7.0);
        if dt <= 0.0 {
            return;
        }
        for slot in self.wounds.iter_mut() {
            if let Some(w) = slot {
                if w.advance(dt, resting, care) {
                    *slot = None;
                }
            }
        }
        let pressure = self.infection_pressure();
        if pressure > 0.01 {
            let resistance = if care { 0.35 } else { 1.0 };
            self.systemic_infection =
                (self.systemic_infection + pressure * 0.006 * resistance * dt).min(1.0);
        } else {
            self.systemic_infection = (self.systemic_infection - 0.025 * dt).max(0.0);
        }
        // A healed body slowly clears residual infection.
        if self.is_empty() {
            self.systemic_infection = (self.systemic_infection - 0.040 * dt).max(0.0);
        }
    }
}

/// One bounded blood stain. `amount` is also its visual opacity.
#[derive(Clone, Copy, Debug)]
pub struct BloodDecal {
    pub x: f32,
    pub y: f32,
    pub amount: f32,
    pub age_days: f32,
}

impl BloodDecal {
    pub fn opacity(&self) -> f32 {
        self.amount.clamp(0.0, 1.0)
    }
}

/// Pooled, coalescing blood decals with a hard cap and day-scale fade.
#[derive(Clone, Debug, Default)]
pub struct BloodField {
    decals: Vec<BloodDecal>,
    /// Round-robin replacement cursor used when the cap is reached. This keeps
    /// spawning O(1) plus a short recent-merge scan instead of scanning the
    /// whole pool on every wound.
    next_slot: usize,
    pub total_spawned: u64,
    pub dropped: u64,
}

impl BloodField {
    pub fn spawn(&mut self, x: f32, y: f32, amount: f32) {
        let amount = amount.clamp(0.0, 1.0);
        if amount <= 0.001 {
            return;
        }
        // Coalesce with a nearby recent stain so a battle leaves pools, not a
        // sea of thousands of one-pixel dots. Scanning only the most recent
        // stains keeps the per-wound cost bounded under mass-casualty pulses.
        let merge_r2 = 2.2 * 2.2;
        for d in self.decals.iter_mut().rev().take(16) {
            let dx = wrapped_dx(x, d.x);
            let dy = y - d.y;
            if dx * dx + dy * dy <= merge_r2 {
                d.amount = (d.amount + amount * 0.55).min(1.0);
                d.age_days = d.age_days.min(0.35);
                self.total_spawned = self.total_spawned.saturating_add(1);
                return;
            }
        }
        if self.decals.len() >= MAX_BLOOD_DECALS {
            // Round-robin replacement is deterministic and avoids a full-pool
            // scan on every new wound.
            let slot = self.next_slot % MAX_BLOOD_DECALS;
            self.next_slot = (self.next_slot + 1) % MAX_BLOOD_DECALS;
            if amount < 0.20 && self.decals[slot].amount > amount {
                self.dropped = self.dropped.saturating_add(1);
                return;
            }
            self.decals[slot] = BloodDecal {
                x,
                y,
                amount,
                age_days: 0.0,
            };
        } else {
            self.decals.push(BloodDecal {
                x,
                y,
                amount,
                age_days: 0.0,
            });
        }
        self.total_spawned = self.total_spawned.saturating_add(1);
    }

    pub fn step(&mut self, dt_days: f32) {
        let dt = dt_days.clamp(0.0, 30.0);
        if dt <= 0.0 {
            return;
        }
        let fade = dt / BLOOD_FADE_DAYS;
        for d in self.decals.iter_mut() {
            d.age_days += dt;
            d.amount = (d.amount - fade).max(0.0);
        }
        self.decals
            .retain(|d| d.amount > 0.015 && d.age_days <= BLOOD_FADE_DAYS);
    }

    pub fn len(&self) -> usize {
        self.decals.len()
    }

    pub fn is_empty(&self) -> bool {
        self.decals.is_empty()
    }

    pub fn decals(&self) -> &[BloodDecal] {
        &self.decals
    }

    /// Camera/LOD query: only returns stains inside the box, capped by
    /// `max_count`. Near zoom can request more than far zoom.
    pub fn lod_decals(
        &self,
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
        max_count: usize,
    ) -> Vec<BloodDecal> {
        let mut out = Vec::with_capacity(max_count.min(self.decals.len()));
        for d in &self.decals {
            if d.x >= min_x && d.x <= max_x && d.y >= min_y && d.y <= max_y {
                out.push(*d);
                if out.len() >= max_count {
                    break;
                }
            }
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistressKind {
    Scream,
    Agonized,
    DeathRattle,
}

impl DistressKind {
    pub fn name(self) -> &'static str {
        match self {
            DistressKind::Scream => "scream",
            DistressKind::Agonized => "agonized cry",
            DistressKind::DeathRattle => "death rattle",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DistressEvent {
    pub x: f32,
    pub y: f32,
    pub intensity: f32,
    pub kind: DistressKind,
    pub source_id: u64,
    pub age_days: f32,
}

impl DistressEvent {
    pub fn radius(self) -> f32 {
        DISTRESS_HEARING_RADIUS * (0.35 + self.intensity * 0.65)
    }

    pub fn freshness(self) -> f32 {
        (1.0 - self.age_days / DISTRESS_LIFETIME_DAYS).clamp(0.0, 1.0)
    }
}

/// Recently emitted distress signals plus the next tick's pending queue.
/// Pending signals are merged by source/proximity so a massacre cannot flood
/// the morale pass.
#[derive(Clone, Debug, Default)]
pub struct DistressField {
    active: VecDeque<DistressEvent>,
    pending: VecDeque<DistressEvent>,
    pub total_emitted: u64,
    pub total_heard: u64,
}

impl DistressField {
    pub fn emit(
        &mut self,
        x: f32,
        y: f32,
        intensity: f32,
        kind: DistressKind,
        source_id: u64,
    ) {
        let intensity = intensity.clamp(0.05, 1.0);
        // Coalesce pending signals from the same source or the same nearby
        // cluster; this is what keeps a mass-casualty pulse bounded.
        for ev in self.pending.iter_mut() {
            let dx = wrapped_dx(x, ev.x);
            let dy = y - ev.y;
            if ev.source_id == source_id || dx * dx + dy * dy < 36.0 {
                ev.intensity = (ev.intensity + intensity * 0.5).min(1.0);
                return;
            }
        }
        let ev = DistressEvent {
            x,
            y,
            intensity,
            kind,
            source_id,
            age_days: 0.0,
        };
        if self.pending.len() >= MAX_DISTRESS_EVENTS {
            self.pending.pop_front();
        }
        self.pending.push_back(ev);
        if self.active.len() >= MAX_DISTRESS_EVENTS {
            self.active.pop_front();
        }
        self.active.push_back(ev);
        self.total_emitted = self.total_emitted.saturating_add(1);
    }

    pub fn step(&mut self, dt_days: f32) {
        let dt = dt_days.clamp(0.0, 7.0);
        if dt <= 0.0 {
            return;
        }
        for ev in self.active.iter_mut() {
            ev.age_days += dt;
        }
        self.active
            .retain(|ev| ev.age_days <= DISTRESS_LIFETIME_DAYS);
    }

    pub fn active(&self) -> impl Iterator<Item = &DistressEvent> {
        self.active.iter()
    }

    pub fn active_len(&self) -> usize {
        self.active.len()
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Consumes the pending queue for this tick's morale propagation.
    pub fn drain_pending(&mut self) -> Vec<DistressEvent> {
        self.pending.drain(..).collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MassacreKind {
    Battle,
    Raid,
    Nuclear,
    Disaster,
    Other,
}

impl MassacreKind {
    pub fn name(self) -> &'static str {
        match self {
            MassacreKind::Battle => "battle",
            MassacreKind::Raid => "raid",
            MassacreKind::Nuclear => "nuclear strike",
            MassacreKind::Disaster => "disaster",
            MassacreKind::Other => "massacre",
        }
    }
}

/// A remembered mass-casualty event. Stored in bounded history and consumed
/// by the conflict layer for relationship/memory effects.
#[derive(Clone, Debug)]
pub struct MassacreRecord {
    pub year: f64,
    pub x: f32,
    pub y: f32,
    pub attacker: Option<u32>,
    pub victim: Option<u32>,
    pub deaths: u32,
    pub injured: u32,
    pub kind: MassacreKind,
}

impl MassacreRecord {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        year: f64,
        x: f32,
        y: f32,
        attacker: Option<u32>,
        victim: Option<u32>,
        deaths: u32,
        injured: u32,
        kind: MassacreKind,
    ) -> Self {
        Self {
            year,
            x,
            y,
            attacker,
            victim,
            deaths,
            injured,
            kind,
        }
    }

    pub fn summary(&self) -> String {
        format!(
            "[Yr {:.1}] {} at ({:.0}, {:.0}): {} dead, {} injured",
            self.year,
            self.kind.name(),
            self.x,
            self.y,
            self.deaths,
            self.injured
        )
    }
}

/// World-level injury state owned by `BeingsWorld`.
#[derive(Clone, Debug, Default)]
pub struct InjuryWorld {
    pub blood: BloodField,
    pub distress: DistressField,
    pub massacres: VecDeque<MassacreRecord>,
    pub total_massacres: u64,
}

impl InjuryWorld {
    pub fn step(&mut self, dt_days: f32) {
        self.blood.step(dt_days);
        self.distress.step(dt_days);
    }

    /// Records a massacre only if it crosses the death threshold and then
    /// keeps history bounded. Returns whether it was remembered.
    pub fn record_massacre(&mut self, record: MassacreRecord) -> bool {
        if record.deaths < MASSACRE_THRESHOLD {
            return false;
        }
        if self.massacres.len() >= MAX_MASSACRE_RECORDS {
            self.massacres.pop_front();
        }
        self.massacres.push_back(record);
        self.total_massacres = self.total_massacres.saturating_add(1);
        true
    }

    pub fn massacres(&self) -> impl Iterator<Item = &MassacreRecord> {
        self.massacres.iter()
    }

    pub fn last_massacre(&self) -> Option<&MassacreRecord> {
        self.massacres.back()
    }
}

/// Toroidal horizontal distance used by the world grid.
#[inline]
fn wrapped_dx(from: f32, to: f32) -> f32 {
    let w = crate::sim::planet::GRID_W as f32;
    let mut dx = to - from;
    if dx > w * 0.5 {
        dx -= w;
    } else if dx < -w * 0.5 {
        dx += w;
    }
    dx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::beings::BeingsWorld;
    use crate::sim::planet::Planet;

    #[test]
    fn injury_progression_bleeds_pains_and_infects() {
        let mut set = InjurySet::default();
        set.add(Injury::new(
            InjuryType::Stab,
            BodyLocation::Torso,
            0.70,
        ));
        assert_eq!(set.len(), 1);
        assert!(set.bleeding() > 0.3);
        assert!(set.pain() > 0.3);
        assert!(set.acute_shock() > 0.0);

        // Untreated wounds mature and produce systemic infection.
        let before = set.infection_pressure();
        for _ in 0..6 {
            set.advance(0.45, false, false);
        }
        assert!(set.infection_pressure() >= before);
        assert!(set.systemic_infection() > 0.0);

        // Rest and care heal the wound and clear the infection.
        for _ in 0..4_000 {
            set.advance(1.0, true, true);
        }
        assert!(set.is_empty(), "wound should eventually close");
        assert!(set.systemic_infection() < 0.05);
    }

    #[test]
    fn blood_decals_are_capped_coalesced_and_fade() {
        let mut blood = BloodField::default();
        for i in 0..(MAX_BLOOD_DECALS * 4) {
            blood.spawn(
                (i % 41) as f32 * 5.0,
                (i / 41) as f32 * 5.0,
                0.45,
            );
        }
        assert!(blood.len() <= MAX_BLOOD_DECALS);
        assert!(blood.total_spawned > blood.len() as u64);
        let before = blood.len();
        blood.step(1.0);
        assert!(blood.len() <= before);
        blood.step(BLOOD_FADE_DAYS + 1.0);
        assert!(blood.is_empty(), "old decals must fade away");
    }

    #[test]
    fn screams_propagate_to_nearby_morale() {
        let planet = Planet::generate(21);
        let mut world = BeingsWorld::new(21, &planet, 8);
        for i in 0..world.active_len() {
            world.x[i] = 100.0;
            world.y[i] = 100.0;
            world.morale[i] = 1.0;
        }
        world.injury.distress.emit(
            100.0,
            100.0,
            0.9,
            DistressKind::Scream,
            u64::MAX,
        );
        let heard = world.process_distress_events();
        assert!(heard > 0, "nearby beings should hear the scream");
        assert!(
            world.morale[0] < 1.0,
            "hearing agony must reduce morale"
        );
        assert!(world.injury.distress.total_heard >= heard as u64);
    }

    #[test]
    fn massacre_history_is_thresholded_and_bounded() {
        let planet = Planet::generate(22);
        let mut world = BeingsWorld::new(22, &planet, 4);
        let small = MassacreRecord::new(
            1.0,
            10.0,
            10.0,
            Some(1),
            Some(2),
            MASSACRE_THRESHOLD - 1,
            2,
            MassacreKind::Battle,
        );
        assert!(!world.record_massacre(small));

        for i in 0..(MAX_MASSACRE_RECORDS + 20) {
            let rec = MassacreRecord::new(
                2.0 + i as f64,
                20.0,
                20.0,
                Some(1),
                Some(2),
                12,
                8,
                MassacreKind::Battle,
            );
            assert!(world.record_massacre(rec));
        }
        assert_eq!(world.injury.massacres.len(), MAX_MASSACRE_RECORDS);
        assert!(world.injury.last_massacre().is_some());
    }

    #[test]
    fn high_speed_and_repeated_damage_stay_bounded() {
        let planet = Planet::generate(23);
        let mut world = BeingsWorld::new(23, &planet, 32);
        for _ in 0..200 {
            world.apply_area_damage(
                100.0,
                100.0,
                500.0,
                4.0,
                crate::sim::beings::DeathCause::Combat,
            );
            world.injury.step(10_000.0);
        }
        assert!(world.injury.blood.len() <= MAX_BLOOD_DECALS);
        assert!(world.injury.distress.active_len() <= MAX_DISTRESS_EVENTS);
        for i in 0..world.active_len() {
            assert!(world.injuries[i].len() <= MAX_ACTIVE_INJURIES);
            assert!(world.health[i].is_finite());
            assert!(world.shock[i].is_finite());
            assert!(world.morale[i].is_finite());
        }
        // A huge fast-forward still empties blood without allocating more.
        world.injury.blood.step(1_000_000.0);
        assert!(world.injury.blood.is_empty());
    }
}
