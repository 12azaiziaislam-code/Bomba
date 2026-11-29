//! Remnants: the physical, inspectable traces left behind when settlements,
//! buildings and people disappear.
//!
//! Settlements used to vanish without a trace: a tribe losing its last member
//! simply dropped out of `CivilizationSystem::tribes`, taking its buildings
//! with it, and dead beings were removed from the active row set with only a
//! name in `recent_deaths`. This layer keeps the evidence in the world:
//! collapsed footprints, graves, corpses, plague markers, abandoned luggage
//! and the travelling cohorts of people who left one place for another.
//!
//! # Persistence
//!
//! Remnants survive a checkpoint from `WORLD_VERSION` 10 on. Older saves load
//! with an empty layer and fill it as the simulation continues, so they are
//! never rejected just because this layer did not exist yet. The writer and
//! reader both respect the hard caps below, and [`RemnantsSystem::restore`]
//! trims a hostile file to them as well.
//!
//! Everything here is deterministic: ids and render seeds come from hashing
//! positions/ids, and no global RNG is consulted.

use crate::sim::beings::DeathCause;
use crate::sim::civilization::{BuildingKind, TileRect};

pub const MAX_RUINS: usize = 2048;
pub const MAX_GRAVES: usize = 1024;
pub const MAX_CORPSES: usize = 1024;
pub const MAX_COHORTS: usize = 64;
pub const MAX_BUNDLES: usize = 512;
pub const MAX_PLAGUE_MARKERS: usize = 512;

/// Broad class of a remnant, for renderers and inspectors that only need a
/// symbol/palette rather than the concrete record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RemnantKind {
    Ruin,
    Grave,
    Corpse,
    LuggageBundle,
    MigrantCohort,
    PlagueMarker,
    AbandonedCart,
}

/// Backwards/alias-friendly name used by tools that speak of "ruin kinds".
pub type RuinKind = RemnantKind;

impl RemnantKind {
    pub fn name(self) -> &'static str {
        match self {
            RemnantKind::Ruin => "ruin",
            RemnantKind::Grave => "grave",
            RemnantKind::Corpse => "corpse",
            RemnantKind::LuggageBundle => "luggage",
            RemnantKind::MigrantCohort => "migrants",
            RemnantKind::PlagueMarker => "plague",
            RemnantKind::AbandonedCart => "cart",
        }
    }
}

/// Why a place or person stopped being part of the living world.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RemnantCause {
    Abandoned,
    Famine,
    Plague,
    War,
    Disaster,
    Extinct,
}

impl RemnantCause {
    pub fn name(self) -> &'static str {
        match self {
            RemnantCause::Abandoned => "abandoned",
            RemnantCause::Famine => "famine",
            RemnantCause::Plague => "plague",
            RemnantCause::War => "war",
            RemnantCause::Disaster => "disaster",
            RemnantCause::Extinct => "extinction",
        }
    }

    /// Classify a being's death so the remnants tell the same story as the
    /// mortality counters.
    pub fn from_death(cause: DeathCause) -> Self {
        match cause {
            DeathCause::Starvation => RemnantCause::Famine,
            DeathCause::Disease | DeathCause::Infection => RemnantCause::Plague,
            DeathCause::Combat | DeathCause::Nuclear => RemnantCause::War,
            DeathCause::Disaster | DeathCause::Shock => RemnantCause::Disaster,
            // Predation/bleeding/wounds and old age are ordinary losses; a
            // grave with an abandoned settlement is the closest honest label.
            DeathCause::OldAge
            | DeathCause::Predation
            | DeathCause::Wound
            | DeathCause::Bleeding
            | DeathCause::Unknown => RemnantCause::Abandoned,
        }
    }
}

/// A collapsed, overgrown or otherwise lost structure. `decay` grows from 0
/// (freshly lost) to 1 (fully reclaimed by nature) and is a renderer input,
/// not a lifetime: ruins remain as evidence.
#[derive(Clone, Debug)]
pub struct Ruin {
    pub id: u32,
    pub kind: BuildingKind,
    pub footprint: TileRect,
    pub x: f32,
    pub y: f32,
    pub cause: RemnantCause,
    pub year: f64,
    pub decay: f32,
    pub seed: u64,
}

/// A burial ground or mass grave. `count` is the number of people remembered.
#[derive(Clone, Debug)]
pub struct Grave {
    pub x: f32,
    pub y: f32,
    pub count: u32,
    pub cause: RemnantCause,
    pub year: f64,
}

/// A body that is still exposed. Corpses fade quickly; graves do not.
#[derive(Clone, Debug)]
pub struct CorpseMark {
    pub x: f32,
    pub y: f32,
    pub cause: RemnantCause,
    pub year: f64,
    pub decay: f32,
}

/// A group of people moving from one settlement/region to another.
#[derive(Clone, Debug)]
pub struct MigrantCohort {
    pub from: (f32, f32),
    pub to: (f32, f32),
    pub count: u32,
    pub year: f64,
    /// 0 at departure, 1 on arrival. The cohort is dropped from the live set
    /// once it arrives; the destination's ruins/graves then carry the story.
    pub progress: f32,
}

/// Discarded bundles, carts and belongings left by fleeing or departing
/// people. `seed` picks the deterministic props/props orientation.
#[derive(Clone, Debug)]
pub struct Bundle {
    pub x: f32,
    pub y: f32,
    pub seed: u64,
}

/// A contaminated/plague-struck place, separate from the bodies it produced.
#[derive(Clone, Debug)]
pub struct PlagueMarker {
    pub x: f32,
    pub y: f32,
    pub count: u32,
    pub year: f64,
    pub decay: f32,
}

/// Bounded, deterministic remnant ledger.
pub struct RemnantsSystem {
    ruins: Vec<Ruin>,
    graves: Vec<Grave>,
    corpses: Vec<CorpseMark>,
    cohorts: Vec<MigrantCohort>,
    bundles: Vec<Bundle>,
    plague_markers: Vec<PlagueMarker>,
    next_ruin_id: u32,
    /// Total records dropped because a bound was reached. Useful for tests and
    /// for telling the player that evidence was lost to history.
    pub dropped: u64,
}

impl Default for RemnantsSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl RemnantsSystem {
    pub fn new() -> Self {
        Self {
            ruins: Vec::new(),
            graves: Vec::new(),
            corpses: Vec::new(),
            cohorts: Vec::new(),
            bundles: Vec::new(),
            plague_markers: Vec::new(),
            next_ruin_id: 1,
            dropped: 0,
        }
    }

    pub fn ruins(&self) -> &[Ruin] {
        &self.ruins
    }

    pub fn graves(&self) -> &[Grave] {
        &self.graves
    }

    pub fn corpses(&self) -> &[CorpseMark] {
        &self.corpses
    }

    pub fn cohorts(&self) -> &[MigrantCohort] {
        &self.cohorts
    }

    pub fn bundles(&self) -> &[Bundle] {
        &self.bundles
    }

    pub fn plague_markers(&self) -> &[PlagueMarker] {
        &self.plague_markers
    }

    /// Next ruin id to assign. Persisted so a loaded world never reuses an id
    /// whose ruin has already been evicted by the bound.
    pub fn next_ruin_id(&self) -> u32 {
        self.next_ruin_id
    }

    /// Rebuild the ledger from a checkpoint. Every vector is trimmed to its
    /// hard cap (keeping the newest rows, matching `push_bounded`), so a
    /// corrupt or hand-edited file cannot grow memory without bound.
    #[allow(clippy::too_many_arguments)]
    pub fn restore(
        mut ruins: Vec<Ruin>,
        mut graves: Vec<Grave>,
        mut corpses: Vec<CorpseMark>,
        mut cohorts: Vec<MigrantCohort>,
        mut bundles: Vec<Bundle>,
        mut plague_markers: Vec<PlagueMarker>,
        next_ruin_id: u32,
        dropped: u64,
    ) -> Self {
        trim_tail(&mut ruins, MAX_RUINS);
        trim_tail(&mut graves, MAX_GRAVES);
        trim_tail(&mut corpses, MAX_CORPSES);
        trim_tail(&mut cohorts, MAX_COHORTS);
        trim_tail(&mut bundles, MAX_BUNDLES);
        trim_tail(&mut plague_markers, MAX_PLAGUE_MARKERS);
        Self {
            ruins,
            graves,
            corpses,
            cohorts,
            bundles,
            plague_markers,
            next_ruin_id: next_ruin_id.max(1),
            dropped,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.ruins.is_empty()
            && self.graves.is_empty()
            && self.corpses.is_empty()
            && self.cohorts.is_empty()
            && self.bundles.is_empty()
            && self.plague_markers.is_empty()
    }

    /// Record the loss of one building, whatever removed it. A lost home also
    /// leaves a bundle of belongings on the doorstep, and a lost market leaves
    /// an abandoned cart.
    pub fn record_building_loss(
        &mut self,
        kind: BuildingKind,
        footprint: TileRect,
        x: f32,
        y: f32,
        cause: RemnantCause,
        year: f64,
    ) -> u32 {
        let id = self.next_ruin_id;
        self.next_ruin_id = self.next_ruin_id.wrapping_add(1).max(1);
        let seed = mix(
            id as u64
                ^ (x.to_bits() as u64).rotate_left(21)
                ^ (y.to_bits() as u64).rotate_left(42),
        );
        push_bounded(
            &mut self.ruins,
            Ruin {
                id,
                kind,
                footprint,
                x,
                y,
                cause,
                year,
                decay: 0.0,
                seed,
            },
            MAX_RUINS,
            &mut self.dropped,
        );
        if kind.is_home() {
            push_bounded(
                &mut self.bundles,
                Bundle {
                    x,
                    y,
                    seed: mix(seed ^ 0xB0D1_6E55),
                },
                MAX_BUNDLES,
                &mut self.dropped,
            );
        } else if kind == BuildingKind::Market {
            push_bounded(
                &mut self.bundles,
                Bundle {
                    x,
                    y,
                    seed: mix(seed ^ 0xCA47_0000),
                },
                MAX_BUNDLES,
                &mut self.dropped,
            );
        }
        id
    }

    /// Record one death at a world position. Nearby deaths are folded into one
    /// grave so a plague/famine does not produce thousands of one-person
    /// markers. Every death also leaves a corpse that expires naturally.
    pub fn record_death(&mut self, x: f32, y: f32, cause: RemnantCause, year: f64) {
        self.record_deaths(x, y, 1, cause, year);
    }

    /// Record a mass death (plague, famine, war, disaster, extinction). Bodies
    /// are aggregated into one grave per event, with a bounded number of
    /// corpse markers for the renderer, plus a plague marker when relevant.
    pub fn record_deaths(&mut self, x: f32, y: f32, count: u32, cause: RemnantCause, year: f64) {
        if count == 0 {
            return;
        }
        // Fold into an existing grave within a small radius so repeated
        // deaths in the same event area tell one story.
        const GRAVE_MERGE_R2: f32 = 14.0 * 14.0;
        let existing = self
            .graves
            .iter_mut()
            .find(|g| dist2(g.x, g.y, x, y) <= GRAVE_MERGE_R2);
        if let Some(g) = existing {
            g.count = g.count.saturating_add(count);
            g.year = year;
            // A more violent/later cause wins so the grave reflects the
            // dominant story of the site.
            if cause != RemnantCause::Abandoned {
                g.cause = cause;
            }
        } else {
            push_bounded(
                &mut self.graves,
                Grave {
                    x,
                    y,
                    count,
                    cause,
                    year,
                },
                MAX_GRAVES,
                &mut self.dropped,
            );
        }

        // One corpse marker per few deaths, capped at four per event.
        let marks = ((count as f32).sqrt().ceil() as u32).clamp(1, 4);
        for k in 0..marks {
            let angle = (k as f32 / marks as f32) * std::f32::consts::TAU;
            let r = 0.9 + 0.4 * k as f32;
            push_bounded(
                &mut self.corpses,
                CorpseMark {
                    x: x + angle.cos() * r,
                    y: y + angle.sin() * r,
                    cause,
                    year,
                    decay: 0.0,
                },
                MAX_CORPSES,
                &mut self.dropped,
            );
        }

        if cause == RemnantCause::Plague {
            let marker = self
                .plague_markers
                .iter_mut()
                .find(|m| dist2(m.x, m.y, x, y) <= GRAVE_MERGE_R2);
            if let Some(m) = marker {
                m.count = m.count.saturating_add(count);
                m.year = year;
                m.decay = 0.0;
            } else {
                push_bounded(
                    &mut self.plague_markers,
                    PlagueMarker {
                        x,
                        y,
                        count,
                        year,
                        decay: 0.0,
                    },
                    MAX_PLAGUE_MARKERS,
                    &mut self.dropped,
                );
            }
        }
    }

    /// Record people moving from one place to another. Cohorts are bounded and
    /// advance every `step` until they arrive.
    pub fn record_migration(
        &mut self,
        from: (f32, f32),
        to: (f32, f32),
        count: u32,
        year: f64,
    ) {
        if count == 0 {
            return;
        }
        // Merge with a cohort already travelling the same route so a stream of
        // migrants is one visible trail, not hundreds of overlapping ones.
        if let Some(c) = self
            .cohorts
            .iter_mut()
            .find(|c| dist2(c.from.0, c.from.1, from.0, from.1) <= 24.0 * 24.0
                && dist2(c.to.0, c.to.1, to.0, to.1) <= 24.0 * 24.0)
        {
            c.count = c.count.saturating_add(count);
            c.progress = c.progress.min(0.5);
            c.year = year;
            return;
        }
        push_bounded(
            &mut self.cohorts,
            MigrantCohort {
                from,
                to,
                count,
                year,
                progress: 0.0,
            },
            MAX_COHORTS,
            &mut self.dropped,
        );
    }

    /// Advance decay/overgrowth, expire exposed corpses and plague markers, and
    /// move migrant cohorts towards their destination.
    pub fn step(&mut self, dt_days: f32, _year: f64) {
        if dt_days <= 0.0 {
            return;
        }
        // Overgrowth: a ruin reaches full decay in roughly 260 years.
        let ruin_rate = dt_days / (365.25 * 260.0);
        for r in &mut self.ruins {
            r.decay = (r.decay + ruin_rate).min(1.0);
        }
        // Exposed bodies are gone within a couple of months.
        let corpse_rate = dt_days / 45.0;
        for c in &mut self.corpses {
            c.decay = (c.decay + corpse_rate).min(1.0);
        }
        self.corpses.retain(|c| c.decay < 1.0);
        // Plague contamination fades over roughly five years.
        let plague_rate = dt_days / (365.25 * 5.0);
        for m in &mut self.plague_markers {
            m.decay = (m.decay + plague_rate).min(1.0);
        }
        self.plague_markers.retain(|m| m.decay < 1.0);
        // Cohorts travel at a walking pace: distance / 6 tiles/day, plus a
        // minimum of two days so short hops are still visible.
        for c in &mut self.cohorts {
            let d = dist(c.from.0, c.from.1, c.to.0, c.to.1);
            let travel_days = (d / 6.0 + 2.0).max(2.0);
            c.progress = (c.progress + dt_days / travel_days).min(1.0);
        }
        self.cohorts.retain(|c| c.progress < 1.0);
    }

    /// Everything recorded within `r` tiles of `(x, y)`, for inspectors.
    pub fn near(&self, x: f32, y: f32, r: f32) -> Nearby<'_> {
        let r2 = r * r;
        Nearby {
            ruins: self
                .ruins
                .iter()
                .filter(|o| dist2(o.x, o.y, x, y) <= r2)
                .collect(),
            graves: self
                .graves
                .iter()
                .filter(|o| dist2(o.x, o.y, x, y) <= r2)
                .collect(),
            corpses: self
                .corpses
                .iter()
                .filter(|o| dist2(o.x, o.y, x, y) <= r2)
                .collect(),
            cohorts: self
                .cohorts
                .iter()
                .filter(|o| {
                    dist2(o.from.0, o.from.1, x, y) <= r2 || dist2(o.to.0, o.to.1, x, y) <= r2
                })
                .collect(),
            bundles: self
                .bundles
                .iter()
                .filter(|o| dist2(o.x, o.y, x, y) <= r2)
                .collect(),
            plague_markers: self
                .plague_markers
                .iter()
                .filter(|o| dist2(o.x, o.y, x, y) <= r2)
                .collect(),
        }
    }
}

/// Borrowed view returned by [`RemnantsSystem::near`].
pub struct Nearby<'a> {
    pub ruins: Vec<&'a Ruin>,
    pub graves: Vec<&'a Grave>,
    pub corpses: Vec<&'a CorpseMark>,
    pub cohorts: Vec<&'a MigrantCohort>,
    pub bundles: Vec<&'a Bundle>,
    pub plague_markers: Vec<&'a PlagueMarker>,
}

impl Nearby<'_> {
    pub fn is_empty(&self) -> bool {
        self.ruins.is_empty()
            && self.graves.is_empty()
            && self.corpses.is_empty()
            && self.cohorts.is_empty()
            && self.bundles.is_empty()
            && self.plague_markers.is_empty()
    }
}

fn push_bounded<T>(v: &mut Vec<T>, item: T, max: usize, dropped: &mut u64) {
    if v.len() >= max {
        v.remove(0);
        *dropped = dropped.saturating_add(1);
    }
    v.push(item);
}

/// Keep only the newest `max` entries of a restored vector.
fn trim_tail<T>(v: &mut Vec<T>, max: usize) {
    if v.len() > max {
        v.drain(..v.len() - max);
    }
}

#[inline]
fn dist2(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let dx = ax - bx;
    let dy = ay - by;
    dx * dx + dy * dy
}

#[inline]
fn dist(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    dist2(ax, ay, bx, by).sqrt()
}

/// Stable splitmix-style mixing; deterministic across runs/platforms.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: f32, y: f32) -> TileRect {
        TileRect::from_center_size(x, y, 3.0)
    }

    #[test]
    fn building_loss_records_ruin_and_luggage() {
        let mut r = RemnantsSystem::new();
        r.record_building_loss(
            BuildingKind::Hut,
            rect(40.0, 50.0),
            40.0,
            50.0,
            RemnantCause::Abandoned,
            12.0,
        );
        assert_eq!(r.ruins().len(), 1);
        assert_eq!(r.ruins()[0].kind, BuildingKind::Hut);
        assert_eq!(r.ruins()[0].cause, RemnantCause::Abandoned);
        assert_eq!(r.bundles().len(), 1, "a lost home leaves belongings");
    }

    #[test]
    fn nearby_deaths_share_one_grave() {
        let mut r = RemnantsSystem::new();
        r.record_deaths(10.0, 10.0, 5, RemnantCause::Plague, 3.0);
        r.record_deaths(11.0, 12.0, 7, RemnantCause::Famine, 3.1);
        assert_eq!(r.graves().len(), 1, "same-site deaths aggregate");
        assert_eq!(r.graves()[0].count, 12);
        assert_eq!(r.graves()[0].cause, RemnantCause::Famine);
        assert_eq!(r.plague_markers().len(), 1);
        assert!(!r.corpses().is_empty());
    }

    #[test]
    fn corpses_expire_and_cohorts_arrive() {
        let mut r = RemnantsSystem::new();
        r.record_death(5.0, 5.0, RemnantCause::War, 1.0);
        r.record_migration((0.0, 0.0), (30.0, 0.0), 9, 1.0);
        assert_eq!(r.corpses().len(), 1);
        assert_eq!(r.cohorts().len(), 1);
        // 60 days: the corpse is gone, the short migration has arrived.
        r.step(60.0, 1.2);
        assert!(r.corpses().is_empty());
        assert!(r.cohorts().is_empty());
        // The grave is permanent.
        assert_eq!(r.graves().len(), 1);
    }

    #[test]
    fn ruin_decay_grows_but_stays_bounded() {
        let mut r = RemnantsSystem::new();
        r.record_building_loss(
            BuildingKind::House,
            rect(0.0, 0.0),
            0.0,
            0.0,
            RemnantCause::War,
            1.0,
        );
        r.step(365.25 * 500.0, 501.0);
        assert!((r.ruins()[0].decay - 1.0).abs() < 1e-6);
        assert_eq!(r.ruins().len(), 1, "ruins remain as evidence");
    }

    #[test]
    fn vectors_are_bounded_and_deterministic() {
        let mut a = RemnantsSystem::new();
        let mut b = RemnantsSystem::new();
        for i in 0..(MAX_RUINS + 25) {
            let x = (i % 100) as f32;
            let y = (i / 100) as f32;
            a.record_building_loss(
                BuildingKind::Workshop,
                rect(x, y),
                x,
                y,
                RemnantCause::Extinct,
                1.0,
            );
            b.record_building_loss(
                BuildingKind::Workshop,
                rect(x, y),
                x,
                y,
                RemnantCause::Extinct,
                1.0,
            );
        }
        assert_eq!(a.ruins().len(), MAX_RUINS);
        assert!(a.dropped >= 25);
        // Same inputs give the same ids/seeds.
        assert_eq!(a.ruins()[0].seed, b.ruins()[0].seed);
        assert_eq!(
            a.ruins().last().unwrap().seed,
            b.ruins().last().unwrap().seed
        );
    }

    #[test]
    fn near_filters_by_radius() {
        let mut r = RemnantsSystem::new();
        r.record_death(100.0, 100.0, RemnantCause::Famine, 1.0);
        r.record_death(300.0, 300.0, RemnantCause::War, 1.0);
        let near = r.near(100.0, 100.0, 20.0);
        assert_eq!(near.graves.len(), 1);
        assert_eq!(near.corpses.len(), 1);
        assert!(!near.is_empty());
        assert!(r.near(600.0, 600.0, 5.0).is_empty());
    }
}
