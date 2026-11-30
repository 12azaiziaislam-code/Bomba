//! Live open-ended pressure: novelty search and MAP-Elites for real citizens.
//!
//! The lab already explores behaviour with [`crate::lab_openended`]. This module
//! brings the same pressure into the living world without inventing outcomes:
//! every descriptor is measured from a real citizen (distance walked, food
//! actually eaten, real social links, real discovered knowledge) and every
//! niche quality comes from observable life state (health, food security and
//! surviving offspring).
//!
//! ```text
//! live citizen ──► behaviour descriptor ──► novelty archive ──► novelty
//!       │                                        │
//!       └──► lineage descriptor ──► niche grid ◄──┘
//!                                      │
//!                                      └──► curriculum frontier (empty cells)
//!                                                 │
//!                                      mate preference (small bonus only)
//! ```
//!
//! The archive is capped at [`MAX_LIVE_ARCHIVE`] entries, the lineage grid at
//! [`LIVE_NICHE_RESOLUTION`]^4 cells, and the sampled profile/lineage maps at
//! [`MAX_LIVE_PROFILES`] / [`MAX_LIVE_LINEAGES`]. All stores are ordered or
//! insertion-ordered, so replaying the same world produces the same archive,
//! the same frontier and the same mate bonuses. Nothing here replaces the
//! existing health, food, partnership or population gates: the novelty bonus
//! only reorders otherwise eligible mates.

use std::collections::BTreeMap;

/// Hard cap on archived citizen descriptors.
pub const MAX_LIVE_ARCHIVE: usize = 4096;
/// MAP-Elites bins per behaviour axis (4 axes => 256 cells).
pub const LIVE_NICHE_RESOLUTION: usize = 4;
/// Hard cap on sampled citizen profiles.
pub const MAX_LIVE_PROFILES: usize = 32_768;
/// Hard cap on tracked lineage descriptors.
pub const MAX_LIVE_LINEAGES: usize = 8192;
/// Neighbours averaged into a novelty score.
pub const LIVE_NOVELTY_K: usize = 8;
/// Archived behaviour expires after this many world days.
pub const LIVE_ARCHIVE_TTL_DAYS: f64 = 120.0;
/// A citizen profile not refreshed for this long is forgotten.
pub const LIVE_PROFILE_TTL_DAYS: f64 = 45.0;
/// A lineage descriptor not refreshed for this long is forgotten.
pub const LIVE_LINEAGE_TTL_DAYS: f64 = 180.0;
/// Citizens sampled per simulation tick, so the pass stays bounded.
pub const LIVE_SAMPLE_BUDGET: usize = 64;
/// Refresh the curriculum after this many observations.
const CURRICULUM_REFRESH: u64 = 32;
/// Descriptors closer than this are treated as duplicates.
const DUPLICATE_EPS: f32 = 1.0e-5;
/// Movement normalisation: tiles per day treated as full-speed exploration.
const MOVEMENT_FULL: f32 = 24.0;
/// Forage normalisation: food units per day treated as full foraging.
const FORAGE_FULL: f32 = 4.0;

#[inline]
fn unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Four measured behaviour axes, each normalised into `[0, 1]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LiveBehaviour {
    /// Distance actually covered, normalised by a full day of travel.
    pub movement: f32,
    /// Food actually eaten since the previous sample.
    pub forage: f32,
    /// Real partner/kin/friend links held by the citizen.
    pub social: f32,
    /// Breadth of knowledge actually discovered.
    pub tech: f32,
}

impl LiveBehaviour {
    pub const fn new(movement: f32, forage: f32, social: f32, tech: f32) -> Self {
        Self {
            movement,
            forage,
            social,
            tech,
        }
    }

    /// Finite copy clamped axis by axis into `[0, 1]`.
    pub fn clamped(self) -> Self {
        Self {
            movement: unit(self.movement),
            forage: unit(self.forage),
            social: unit(self.social),
            tech: unit(self.tech),
        }
    }

    fn blended(self, other: Self, weight: f32) -> Self {
        let w = unit(weight);
        let a = self.clamped();
        let b = other.clamped();
        Self::new(
            a.movement + (b.movement - a.movement) * w,
            a.forage + (b.forage - a.forage) * w,
            a.social + (b.social - a.social) * w,
            a.tech + (b.tech - a.tech) * w,
        )
    }
}

/// Root-mean-square distance between two descriptors, in `[0, 1]`.
pub fn live_distance(a: LiveBehaviour, b: LiveBehaviour) -> f32 {
    let a = a.clamped();
    let b = b.clamped();
    let dm = a.movement - b.movement;
    let df = a.forage - b.forage;
    let ds = a.social - b.social;
    let dt = a.tech - b.tech;
    ((dm * dm + df * df + ds * ds + dt * dt) * 0.25).sqrt()
}

/// One real citizen sample. The caller supplies measured state only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveObservation {
    pub id: u64,
    pub lineage: u32,
    pub x: f32,
    pub y: f32,
    /// World width in tiles, used to wrap movement across the map seam.
    pub world_width: f32,
    /// Cumulative food actually eaten by this citizen.
    pub food_eaten: f32,
    /// Number of real partner/kin/friend links.
    pub relationships: u32,
    /// Real discovery bit mask.
    pub discovery_bits: u16,
    /// Current health in `[0, 1]`.
    pub health: f32,
    /// Current stored food, in food units.
    pub food_inv: f32,
    /// Living offspring count.
    pub offspring: u32,
    /// World day of the sample.
    pub day: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ArchiveEntry {
    descriptor: LiveBehaviour,
    lineage: u32,
    day: f64,
}

/// Bounded, aging novelty archive of citizen descriptors.
#[derive(Clone, Debug)]
pub struct LiveNoveltyArchive {
    capacity: usize,
    entries: Vec<ArchiveEntry>,
    insertions: u64,
    replacements: u64,
}

impl LiveNoveltyArchive {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.clamp(1, MAX_LIVE_ARCHIVE),
            entries: Vec::new(),
            insertions: 0,
            replacements: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn insertions(&self) -> u64 {
        self.insertions
    }

    pub fn replacements(&self) -> u64 {
        self.replacements
    }

    /// Archived descriptors, oldest first.
    pub fn entries(&self) -> impl Iterator<Item = LiveBehaviour> + '_ {
        self.entries.iter().map(|entry| entry.descriptor)
    }

    /// Add a descriptor. Duplicates are ignored; a full archive evicts its
    /// oldest entry, so memory and query cost stay bounded.
    pub fn insert(&mut self, descriptor: LiveBehaviour, lineage: u32, day: f64) -> bool {
        let descriptor = descriptor.clamped();
        if self
            .entries
            .iter()
            .any(|entry| live_distance(entry.descriptor, descriptor) <= DUPLICATE_EPS)
        {
            return false;
        }
        if self.entries.len() >= self.capacity {
            self.entries.remove(0);
            self.replacements = self.replacements.saturating_add(1);
        }
        self.entries.push(ArchiveEntry {
            descriptor,
            lineage,
            day: if day.is_finite() { day.max(0.0) } else { 0.0 },
        });
        self.insertions = self.insertions.saturating_add(1);
        true
    }

    /// Mean distance to the `k` nearest archived descriptors. An empty archive
    /// reports maximum novelty `1.0`.
    pub fn novelty(&self, descriptor: LiveBehaviour, k: usize) -> f32 {
        if self.entries.is_empty() {
            return 1.0;
        }
        let descriptor = descriptor.clamped();
        let mut distances: Vec<f32> = self
            .entries
            .iter()
            .map(|entry| live_distance(entry.descriptor, descriptor))
            .collect();
        let k = k.clamp(1, distances.len());
        if k < distances.len() {
            distances.select_nth_unstable_by(k - 1, |a, b| a.total_cmp(b));
        }
        distances[..k].iter().sum::<f32>() / k as f32
    }

    /// Drop entries older than [`LIVE_ARCHIVE_TTL_DAYS`]. Returns how many
    /// expired. Insertion order is chronological, so this is a prefix drain.
    pub fn decay(&mut self, day: f64) -> usize {
        if !day.is_finite() {
            return 0;
        }
        let cutoff = day - LIVE_ARCHIVE_TTL_DAYS;
        let expired = self.entries.iter().take_while(|e| e.day < cutoff).count();
        if expired > 0 {
            self.entries.drain(..expired);
        }
        expired
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct NicheCell {
    lineage: u32,
    descriptor: LiveBehaviour,
    quality: f32,
}

/// MAP-Elites archive over lineage behaviour descriptors.
#[derive(Clone, Debug)]
pub struct LiveNicheGrid {
    resolution: usize,
    cells: Vec<Option<NicheCell>>,
    filled: usize,
}

impl LiveNicheGrid {
    pub fn new(resolution: usize) -> Self {
        let resolution = resolution.clamp(1, LIVE_NICHE_RESOLUTION.max(1));
        Self {
            resolution,
            cells: vec![None; resolution.pow(4)],
            filled: 0,
        }
    }

    pub fn resolution(&self) -> usize {
        self.resolution
    }

    pub fn capacity(&self) -> usize {
        self.cells.len()
    }

    pub fn filled(&self) -> usize {
        self.filled
    }

    pub fn coverage(&self) -> f32 {
        self.filled as f32 / self.cells.len() as f32
    }

    pub fn qd_score(&self) -> f32 {
        let total: f64 = self
            .cells
            .iter()
            .flatten()
            .map(|cell| f64::from(cell.quality))
            .sum();
        total.min(f64::from(f32::MAX)) as f32
    }

    fn clamp_axis(&self, value: f32) -> usize {
        let last = self.resolution - 1;
        ((unit(value) * self.resolution as f32) as usize).min(last)
    }

    /// Flat cell index for a descriptor.
    pub fn cell_index(&self, descriptor: LiveBehaviour) -> usize {
        let d = descriptor.clamped();
        let r = self.resolution;
        self.clamp_axis(d.movement)
            + r * (self.clamp_axis(d.forage) + r * (self.clamp_axis(d.social) + r * self.clamp_axis(d.tech)))
    }

    /// Centre of a flat cell, used by the curriculum.
    pub fn cell_centre(&self, index: usize) -> LiveBehaviour {
        let r = self.resolution;
        let x = index % r;
        let y = (index / r) % r;
        let z = (index / (r * r)) % r;
        let w = index / (r * r * r);
        let centre = |v: usize| (v as f32 + 0.5) / r as f32;
        LiveBehaviour::new(centre(x), centre(y), centre(z), centre(w))
    }

    /// Insert a lineage descriptor, keeping the best quality per cell.
    /// Returns true when the cell was empty or the quality improved.
    pub fn insert(&mut self, descriptor: LiveBehaviour, lineage: u32, quality: f32) -> bool {
        let descriptor = descriptor.clamped();
        let quality = if quality.is_finite() {
            quality.clamp(0.0, 1.0e6)
        } else {
            0.0
        };
        let index = self.cell_index(descriptor);
        let replace = match &self.cells[index] {
            Some(cell) => quality > cell.quality,
            None => true,
        };
        if replace {
            if self.cells[index].is_none() {
                self.filled += 1;
            }
            self.cells[index] = Some(NicheCell {
                lineage,
                descriptor,
                quality,
            });
        }
        replace
    }

    fn is_empty(&self, index: usize) -> bool {
        self.cells.get(index).map_or(true, Option::is_none)
    }
}

/// Round-robin frontier over empty MAP-Elites cells.
#[derive(Clone, Debug)]
pub struct LiveCurriculum {
    resolution: usize,
    frontier: Vec<usize>,
    cursor: usize,
    refreshes: u64,
    targets: u64,
}

impl LiveCurriculum {
    pub fn new(resolution: usize) -> Self {
        Self {
            resolution: resolution.clamp(1, LIVE_NICHE_RESOLUTION.max(1)),
            frontier: Vec::new(),
            cursor: 0,
            refreshes: 0,
            targets: 0,
        }
    }

    pub fn frontier_len(&self) -> usize {
        self.frontier.len()
    }

    pub fn is_complete(&self) -> bool {
        self.frontier.is_empty()
    }

    pub fn refreshes(&self) -> u64 {
        self.refreshes
    }

    pub fn targets_issued(&self) -> u64 {
        self.targets
    }

    pub fn refresh(&mut self, grid: &LiveNicheGrid) -> usize {
        self.resolution = grid.resolution();
        self.frontier.clear();
        for index in 0..grid.capacity() {
            if grid.is_empty(index) {
                self.frontier.push(index);
            }
        }
        self.cursor = if self.frontier.is_empty() {
            0
        } else {
            self.cursor % self.frontier.len()
        };
        self.refreshes = self.refreshes.saturating_add(1);
        self.frontier.len()
    }

    /// Centre of the next empty niche, advancing the cursor.
    pub fn next_target(&mut self, grid: &LiveNicheGrid) -> Option<LiveBehaviour> {
        if self.frontier.is_empty() {
            return None;
        }
        let index = self.frontier[self.cursor];
        self.cursor = (self.cursor + 1) % self.frontier.len();
        self.targets = self.targets.saturating_add(1);
        Some(grid.cell_centre(index))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LiveOpenEndedMetrics {
    pub archive_size: usize,
    pub archive_capacity: usize,
    pub archive_growth: u64,
    pub archive_replacements: u64,
    /// Mean cached novelty of tracked lineages.
    pub novelty_mean: f32,
    pub novelty_max: f32,
    pub coverage: f32,
    pub filled: usize,
    pub capacity: usize,
    pub qd_score: f32,
    pub frontier: usize,
    pub lineages: usize,
    pub profiles: usize,
    pub samples: u64,
    pub curriculum_targets: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Profile {
    descriptor: LiveBehaviour,
    lineage: u32,
    last_x: f32,
    last_y: f32,
    last_food: f32,
    last_day: f64,
    novelty: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct LineageProfile {
    descriptor: LiveBehaviour,
    quality: f32,
    novelty: f32,
    last_day: f64,
}

/// Live novelty archive + lineage niche grid + curriculum.
#[derive(Clone, Debug)]
pub struct LiveOpenEnded {
    archive: LiveNoveltyArchive,
    grid: LiveNicheGrid,
    curriculum: LiveCurriculum,
    profiles: BTreeMap<u64, Profile>,
    lineages: BTreeMap<u32, LineageProfile>,
    target: Option<LiveBehaviour>,
    observations: u64,
    next_refresh: u64,
    cursor: u64,
}

impl LiveOpenEnded {
    pub fn new(_seed: u64) -> Self {
        let grid = LiveNicheGrid::new(LIVE_NICHE_RESOLUTION);
        let mut curriculum = LiveCurriculum::new(LIVE_NICHE_RESOLUTION);
        curriculum.refresh(&grid);
        let target = curriculum.next_target(&grid);
        Self {
            archive: LiveNoveltyArchive::new(MAX_LIVE_ARCHIVE),
            grid,
            curriculum,
            profiles: BTreeMap::new(),
            lineages: BTreeMap::new(),
            target,
            observations: 0,
            next_refresh: 1 + CURRICULUM_REFRESH,
            cursor: 0,
        }
    }

    pub fn archive(&self) -> &LiveNoveltyArchive {
        &self.archive
    }

    pub fn grid(&self) -> &LiveNicheGrid {
        &self.grid
    }

    pub fn curriculum(&self) -> &LiveCurriculum {
        &self.curriculum
    }

    pub fn current_target(&self) -> Option<LiveBehaviour> {
        self.target
    }

    pub fn sample_budget(&self) -> usize {
        LIVE_SAMPLE_BUDGET
    }

    /// Next row window to sample, advancing a bounded round-robin cursor.
    pub fn take_sample_start(&mut self, population: usize) -> Option<usize> {
        if population == 0 {
            return None;
        }
        let start = (self.cursor as usize) % population;
        self.cursor = (self.cursor + LIVE_SAMPLE_BUDGET as u64) % population.max(1) as u64;
        Some(start)
    }

    /// Measure and record one real citizen. The descriptor is derived from
    /// observed behaviour, never from genes or a scripted target.
    pub fn observe(&mut self, obs: LiveObservation) -> LiveBehaviour {
        let day = if obs.day.is_finite() {
            obs.day.max(0.0)
        } else {
            0.0
        };
        let (movement, forage) = match self.profiles.get(&obs.id) {
            Some(prev) => {
                let dt = (day - prev.last_day).max(1.0 / 24.0) as f32;
                let mut dx = (obs.x - prev.last_x).abs();
                if obs.world_width.is_finite() && obs.world_width > 0.0 {
                    let width = obs.world_width;
                    if dx > width * 0.5 {
                        dx = (width - dx).abs();
                    }
                }
                let dy = (obs.y - prev.last_y).abs();
                let dist = (dx * dx + dy * dy).sqrt();
                let dfood = (obs.food_eaten - prev.last_food).max(0.0);
                (
                    (dist / dt / MOVEMENT_FULL).clamp(0.0, 1.0),
                    (dfood / dt / FORAGE_FULL).clamp(0.0, 1.0),
                )
            }
            None => (0.0, 0.0),
        };
        let descriptor = LiveBehaviour::new(
            movement,
            forage,
            (obs.relationships as f32 / 8.0).clamp(0.0, 1.0),
            (obs.discovery_bits.count_ones() as f32 / 14.0).clamp(0.0, 1.0),
        );
        let quality = (unit(obs.health) * 0.5
            + (obs.food_inv / 8.0).clamp(0.0, 1.0) * 0.3
            + (obs.offspring as f32 / 6.0).clamp(0.0, 1.0) * 0.2)
            .clamp(0.0, 1.0);
        self.record(obs.id, obs.lineage, descriptor, quality, day, obs.x, obs.y, obs.food_eaten);
        descriptor
    }

    /// Record a descriptor directly. Public for tests and for callers that
    /// already measured behaviour in their own units; the same bounds apply.
    pub fn observe_behaviour(
        &mut self,
        id: u64,
        lineage: u32,
        descriptor: LiveBehaviour,
        quality: f32,
        day: f64,
    ) -> LiveBehaviour {
        self.record(id, lineage, descriptor.clamped(), quality, day, 0.0, 0.0, 0.0);
        descriptor.clamped()
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        id: u64,
        lineage: u32,
        descriptor: LiveBehaviour,
        quality: f32,
        day: f64,
        x: f32,
        y: f32,
        food: f32,
    ) {
        self.observations = self.observations.saturating_add(1);
        let novelty = self.archive.novelty(descriptor, LIVE_NOVELTY_K);

        let profile = self.profiles.get(&id).copied();
        let (last_x, last_y, _) = profile
            .map(|p| (p.last_x, p.last_y, p.last_food))
            .unwrap_or((x, y, food));
        if profile.is_some() || self.profiles.len() < MAX_LIVE_PROFILES {
            self.profiles.insert(
                id,
                Profile {
                    descriptor,
                    lineage,
                    last_x,
                    last_y,
                    last_food: food,
                    last_day: day,
                    novelty,
                },
            );
        }

        if novelty >= 0.02 {
            self.archive.insert(descriptor, lineage, day);
        }
        self.grid.insert(descriptor, lineage, quality.clamp(0.0, 1.0));

        let lineage_profile = self.lineages.get(&lineage).copied();
        if lineage_profile.is_some() || self.lineages.len() < MAX_LIVE_LINEAGES {
            let smoothed = lineage_profile
                .map(|p| p.descriptor.blended(descriptor, 0.20))
                .unwrap_or(descriptor);
            let best_quality = lineage_profile
                .map(|p| p.quality.max(quality))
                .unwrap_or(quality);
            self.lineages.insert(
                lineage,
                LineageProfile {
                    descriptor: smoothed,
                    quality: best_quality.clamp(0.0, 1.0),
                    novelty: self.archive.novelty(smoothed, LIVE_NOVELTY_K),
                    last_day: day,
                },
            );
        }

        if self.observations >= self.next_refresh {
            self.curriculum.refresh(&self.grid);
            self.target = self.curriculum.next_target(&self.grid);
            self.next_refresh = self.observations.saturating_add(CURRICULUM_REFRESH);
        }
    }

    /// Age the archive and forget profiles/lineages that have not been seen.
    pub fn decay(&mut self, day: f64) {
        if !day.is_finite() {
            return;
        }
        self.archive.decay(day);
        self.profiles
            .retain(|_, profile| day - profile.last_day <= LIVE_PROFILE_TTL_DAYS);
        self.lineages
            .retain(|_, lineage| day - lineage.last_day <= LIVE_LINEAGE_TTL_DAYS);
    }

    /// Small additive mate bonus for a lineage exploring an underfilled niche.
    /// Returns `0.0` for an unknown lineage, so existing selection is unchanged
    /// for unsampled citizens.
    pub fn lineage_bonus(&self, lineage: u32) -> f32 {
        let Some(profile) = self.lineages.get(&lineage) else {
            return 0.0;
        };
        let target = self
            .target
            .map(|target| 1.0 - live_distance(profile.descriptor, target))
            .unwrap_or(0.0);
        (0.60 * unit(profile.novelty) + 0.40 * unit(target)).clamp(0.0, 1.0)
    }

    pub fn metrics(&self) -> LiveOpenEndedMetrics {
        let mut novelty_sum = 0.0f32;
        let mut novelty_max = 0.0f32;
        for profile in self.lineages.values() {
            novelty_sum += profile.novelty;
            novelty_max = novelty_max.max(profile.novelty);
        }
        let lineages = self.lineages.len();
        let novelty_mean = if lineages == 0 {
            0.0
        } else {
            novelty_sum / lineages as f32
        };
        LiveOpenEndedMetrics {
            archive_size: self.archive.len(),
            archive_capacity: self.archive.capacity(),
            archive_growth: self.archive.insertions(),
            archive_replacements: self.archive.replacements(),
            novelty_mean,
            novelty_max,
            coverage: self.grid.coverage(),
            filled: self.grid.filled(),
            capacity: self.grid.capacity(),
            qd_score: self.grid.qd_score(),
            frontier: self.curriculum.frontier_len(),
            lineages,
            profiles: self.profiles.len(),
            samples: self.observations,
            curriculum_targets: self.curriculum.targets_issued(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn away(seed: u64) -> LiveBehaviour {
        // Deterministic spread over the four axes.
        let a = ((seed * 37) % 97) as f32 / 96.0;
        let b = ((seed * 61 + 7) % 89) as f32 / 88.0;
        let c = ((seed * 17 + 29) % 83) as f32 / 82.0;
        let d = ((seed * 53 + 11) % 79) as f32 / 78.0;
        LiveBehaviour::new(a, b, c, d)
    }

    #[test]
    fn archive_inserts_deduplicates_and_decays() {
        let mut archive = LiveNoveltyArchive::new(16);
        let d = LiveBehaviour::new(0.25, 0.5, 0.75, 0.1);
        assert!(archive.insert(d, 1, 100.0));
        assert!(
            !archive.insert(d, 1, 100.5),
            "a duplicate cannot grow the archive"
        );
        assert_eq!(archive.len(), 1);
        assert!(archive.insert(LiveBehaviour::new(0.9, 0.1, 0.2, 0.8), 2, 101.0));
        assert_eq!(archive.len(), 2);

        // Nothing expires before the TTL; the old entry expires after it.
        assert_eq!(archive.decay(100.0 + LIVE_ARCHIVE_TTL_DAYS - 1.0), 0);
        assert_eq!(archive.len(), 2);
        assert_eq!(archive.decay(101.0 + LIVE_ARCHIVE_TTL_DAYS + 1.0), 2);
        assert!(archive.is_empty());
        assert!(archive.novelty(d, 4) == 1.0);
    }

    #[test]
    fn archive_is_bounded_and_novelty_falls() {
        let mut archive = LiveNoveltyArchive::new(32);
        let probe = LiveBehaviour::new(0.5, 0.5, 0.5, 0.5);
        assert_eq!(archive.novelty(probe, 4), 1.0);
        for seed in 0..200u64 {
            archive.insert(away(seed), 1, seed as f64);
        }
        assert_eq!(archive.len(), 32);
        assert_eq!(archive.capacity(), 32);
        assert!(archive.replacements() > 0);
        assert!(archive.insertions() >= 32);

        let mut dense = LiveNoveltyArchive::new(256);
        for seed in 0..200u64 {
            dense.insert(away(seed), 1, seed as f64);
        }
        let mut near = LiveNoveltyArchive::new(256);
        near.insert(probe, 1, 0.0);
        assert!(
            near.novelty(probe, 4) <= dense.novelty(probe, 4),
            "a denser archive must not report more novelty"
        );
    }

    #[test]
    fn curriculum_only_targets_empty_cells() {
        let mut grid = LiveNicheGrid::new(2);
        assert_eq!(grid.capacity(), 16);
        assert!(grid.insert(LiveBehaviour::new(0.1, 0.1, 0.1, 0.1), 1, 0.5));
        let mut curriculum = LiveCurriculum::new(2);
        assert_eq!(curriculum.refresh(&grid), 15);

        let mut seen = Vec::new();
        for _ in 0..15 {
            let target = curriculum.next_target(&grid).expect("empty niche remains");
            let index = grid.cell_index(target);
            assert!(grid.is_empty(index), "curriculum targeted a filled niche");
            seen.push(index);
        }
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 15);

        for index in 0..grid.capacity() {
            if grid.is_empty(index) {
                let centre = grid.cell_centre(index);
                assert!(grid.insert(centre, 100 + index as u32, 0.5));
            }
        }
        assert_eq!(curriculum.refresh(&grid), 0);
        assert!(curriculum.is_complete());
        assert_eq!(curriculum.next_target(&grid), None);
    }

    #[test]
    fn lineage_bonus_prefers_target_niche_and_unknown_is_neutral() {
        let mut open = LiveOpenEnded::new(1);
        assert_eq!(open.lineage_bonus(7), 0.0);
        let target = open.current_target().expect("frontier starts empty");

        // A lineage already sampling the empty frontier centre is more useful
        // than one sampling the opposite corner.
        open.observe_behaviour(1, 10, target, 0.8, 1.0);
        open.observe_behaviour(
            2,
            20,
            LiveBehaviour::new(1.0 - target.movement, 1.0 - target.forage, 1.0 - target.social, 1.0 - target.tech),
            0.8,
            1.0,
        );
        assert!(
            open.lineage_bonus(10) > open.lineage_bonus(20),
            "the lineage in the targeted niche must score higher"
        );
    }

    #[test]
    fn sampling_is_bounded_and_deterministic() {
        fn run(seed: u64) -> (LiveOpenEndedMetrics, Vec<LiveBehaviour>) {
            let mut open = LiveOpenEnded::new(seed);
            for step in 0..600u64 {
                let d = away(step + seed);
                let lineage = (step % 7) as u32;
                open.observe_behaviour(step % 40, lineage, d, 0.2 + (step % 5) as f32 * 0.1, step as f64);
            }
            open.decay(600.0);
            (open.metrics(), open.archive.entries().collect())
        }
        let a = run(5);
        let b = run(5);
        assert_eq!(a, b, "same samples must replay exactly");
        assert!(a.0.archive_size <= MAX_LIVE_ARCHIVE);
        assert!(a.0.filled <= a.0.capacity);
        assert!(a.0.profiles <= MAX_LIVE_PROFILES);
        assert!(a.0.lineages <= MAX_LIVE_LINEAGES);
        assert!(a.0.samples == 600);
        assert!(a.0.frontier <= a.0.capacity);
        assert_ne!(a.0.lineages, 0);
        assert!((0.0..=1.0).contains(&a.0.coverage));
        assert!(a.0.qd_score >= 0.0);
    }

    #[test]
    fn observe_derives_movement_and_forage_from_real_deltas() {
        let mut open = LiveOpenEnded::new(3);
        let first = LiveObservation {
            id: 9,
            lineage: 4,
            x: 10.0,
            y: 10.0,
            world_width: 100.0,
            food_eaten: 1.0,
            relationships: 4,
            discovery_bits: 0b101,
            health: 1.0,
            food_inv: 8.0,
            offspring: 1,
            day: 10.0,
        };
        assert_eq!(open.observe(first), LiveBehaviour::new(0.0, 0.0, 0.5, 2.0 / 14.0));
        let second = LiveObservation {
            x: 22.0,
            y: 20.0,
            food_eaten: 5.0,
            day: 10.5,
            ..first
        };
        let d = open.observe(second);
        assert!(d.movement > 0.5, "real movement must register: {d:?}");
        assert!(d.forage > 0.5, "real food intake must register: {d:?}");
        assert!((0.0..=1.0).contains(&d.movement));
        assert!((0.0..=1.0).contains(&d.forage));
    }
}
