//! Cumulative culture and functional tools for *living* citizens.
//!
//! The research labs already model the ratchet (`lab_culture`) and tool wear
//! (`lab_tools`) on synthetic cohorts. This module wires the same mechanisms
//! into [`crate::sim::beings::BeingsWorld`], so the totals shown by the
//! inspector come from real citizens, real lessons and real task attempts.
//!
//! # Culture
//!
//! The six organic [`Discovery`] skills carry a per-citizen quality level in
//! `0..=100`. A citizen who discovers or observes a skill starts at
//! [`START_LEVEL`]; practice and successful experiments raise it. Teaching
//! copies toward the teacher's level with a fidelity built from:
//!
//! * the relationship between the two citizens (kin, partners, proximity,
//!   affection),
//! * the teacher's own skill,
//! * the attention the learner pays,
//! * the teacher-learner skill gap.
//!
//! Lessons are ordinary events between two nearby living citizens. Death
//! removes the citizen's row. If no other carrier and no school archive still
//! holds the skill, the available level falls and one loss event is recorded.
//! Historical peaks never decrease, so cumulative improvement is visible even
//! after a loss.
//!
//! Schools and books are a real archive. `BeingsWorld` receives the union of
//! the tribes' `archived_discoveries` masks from the civilization layer and
//! keeps the best archived level for each organic skill. A dead carrier does
//! not erase a skill that a school still preserves.
//!
//! Word learning already happens in [`crate::sim::proto_language`]; this module
//! records its real fidelity and reports the best/mean confidence of living
//! proto-lexicons as live word level.
//!
//! # Tools
//!
//! `has_tool` remains the physical possession flag (the renderer reads it).
//! [`LiveTools`] adds a hidden durability and a learned tool skill for every
//! row. A tool helps only while `durability > 0`; a broken tool contributes no
//! bonus and cannot raise tool skill. Real task attempts wear the tool, and a
//! success raises its owner's tool skill. Repair is a real workshop/home action
//! that consumes carried materials.
//!
//! # Persistence
//!
//! These levels, durabilities, skills and counters are deliberately
//! **in-memory only**. They are rebuilt deterministically when a world loads:
//! levels come from the persisted `discoveries` bits, `has_tool` rows receive a
//! fresh durability, and the counters start at zero. This keeps the world save
//! format unchanged (no version bump). The inspector documents the values as
//! live measurements, not as saved history.
//!
//! Everything is bounded: six traits, levels in `0..=100`, durability in
//! `0..=100`, tool skill in `0..=1`, and saturating counters.

use crate::sim::brain::Discovery;

/// Number of organic skills tracked as live culture.
pub const TRAIT_COUNT: usize = 6;

/// The organic discoveries, in stable trait-slot order. Institutional
/// discoveries are learned at school but are not independently inventable and
/// are therefore not part of the live ratchet.
pub const TRAITS: [Discovery; TRAIT_COUNT] = [
    Discovery::Fire,
    Discovery::FlintTools,
    Discovery::ShelterCraft,
    Discovery::Agriculture,
    Discovery::Herbalism,
    Discovery::Masonry,
];

/// Highest possible skill level.
pub const MAX_LEVEL: f32 = 100.0;
/// Quality of a citizen who has just discovered or observed a skill.
pub const START_LEVEL: f32 = 20.0;
/// Quality preserved by a school or book archive.
pub const ARCHIVE_LEVEL: f32 = 60.0;
/// Fraction of an archived level recovered by one reading/lesson.
pub const BOOK_FIDELITY: f32 = 0.80;
/// Lowest and highest teaching fidelity.
pub const MIN_FIDELITY: f32 = 0.05;
pub const MAX_FIDELITY: f32 = 0.98;

/// Fresh tool durability.
pub const MAX_DURABILITY: f32 = 100.0;
/// Base durability removed by one tool use.
pub const BASE_WEAR: f32 = 1.2;
/// Success-probability bonus of a perfect, fully-skilled tool.
pub const TOOL_BONUS: f32 = 0.42;
/// Lowest and highest task success probability.
pub const MIN_SUCCESS_CHANCE: f32 = 0.01;
pub const MAX_SUCCESS_CHANCE: f32 = 0.99;

const EPS: f32 = 1e-6;

/// Category of a live cultural trait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraitKind {
    Recipe,
    Tool,
    Word,
}

impl TraitKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Recipe => "recipe",
            Self::Tool => "tool",
            Self::Word => "word",
        }
    }
}

/// Category for a live trait slot.
pub fn trait_kind(index: usize) -> TraitKind {
    if index == 1 {
        TraitKind::Tool
    } else {
        TraitKind::Recipe
    }
}

/// Slot for a discovery, or `None` for an institutional technology.
pub fn trait_index(discovery: Discovery) -> Option<usize> {
    TRAITS.iter().position(|d| *d == discovery)
}

/// Slot for a discovery bit.
pub fn trait_index_from_bit(bit: u16) -> Option<usize> {
    TRAITS.iter().position(|d| (*d as u16) == bit)
}

/// Stable label of a live trait slot.
pub fn trait_label(index: usize) -> &'static str {
    TRAITS.get(index).map(|d| d.name()).unwrap_or("—")
}

fn clamp_level(level: f32) -> f32 {
    if level.is_nan() {
        0.0
    } else {
        level.clamp(0.0, MAX_LEVEL)
    }
}

fn unit(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

fn splitmix64(mut state: u64) -> u64 {
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    state = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    state ^ (state >> 31)
}

/// Where a transmission came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LessonKind {
    /// Parent/child or caregiver/child.
    Vertical,
    /// Peer, neighbour or skilled model.
    Peer,
    /// School lesson or book.
    Book,
}

/// Result of one real lesson.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TeachOutcome {
    pub trait_index: usize,
    pub before: f32,
    pub after: f32,
    pub fidelity: f32,
    pub gain: f32,
    pub kind: LessonKind,
}

/// One row of live cultural state, aligned with `BeingsWorld` by stable id.
#[derive(Clone, Debug)]
pub struct LiveCulture {
    ids: Vec<u64>,
    levels: Vec<[f32; TRAIT_COUNT]>,
    archive: [f32; TRAIT_COUNT],
    available: [f32; TRAIT_COUNT],
    peak: [f32; TRAIT_COUNT],
    rng: u64,
    total_transmissions: u64,
    vertical_transmissions: u64,
    peer_transmissions: u64,
    book_transmissions: u64,
    fidelity_sum: f64,
    word_transmissions: u64,
    word_fidelity_sum: f64,
    loss_events: u64,
    improvements: u64,
}

impl LiveCulture {
    pub fn new(seed: u64) -> Self {
        Self {
            ids: Vec::new(),
            levels: Vec::new(),
            archive: [0.0; TRAIT_COUNT],
            available: [0.0; TRAIT_COUNT],
            peak: [0.0; TRAIT_COUNT],
            rng: seed ^ 0xC0_11_EC_71_C0_FF_EE_01,
            total_transmissions: 0,
            vertical_transmissions: 0,
            peer_transmissions: 0,
            book_transmissions: 0,
            fidelity_sum: 0.0,
            word_transmissions: 0,
            word_fidelity_sum: 0.0,
            loss_events: 0,
            improvements: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.levels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    pub fn ids(&self) -> &[u64] {
        &self.ids
    }

    fn row_from_discoveries(discoveries: u16) -> [f32; TRAIT_COUNT] {
        let mut row = [0.0; TRAIT_COUNT];
        for (index, discovery) in TRAITS.iter().enumerate() {
            if discoveries & (*discovery as u16) != 0 {
                row[index] = START_LEVEL;
            }
        }
        row
    }

    pub fn push_being(&mut self, id: u64, discoveries: u16) {
        self.ids.push(id);
        self.levels.push(Self::row_from_discoveries(discoveries));
    }

    pub fn swap(&mut self, a: usize, b: usize) {
        if a < self.levels.len() && b < self.levels.len() {
            self.ids.swap(a, b);
            self.levels.swap(a, b);
        }
    }

    pub fn pop(&mut self) {
        self.ids.pop();
        self.levels.pop();
    }

    /// Reconcile rows after a world load. Rows are matched by stable citizen
    /// id; a loaded save has no live levels, so they are rebuilt from the
    /// persisted discovery bits and documented as live-only measurements.
    pub fn ensure_synced(&mut self, ids: &[u64], discoveries: &[u16]) {
        if self.ids.len() == ids.len()
            && self.levels.len() == ids.len()
            && self.ids.iter().eq(ids.iter())
        {
            return;
        }
        let old_ids = std::mem::take(&mut self.ids);
        let old_levels = std::mem::take(&mut self.levels);
        self.ids.reserve(ids.len());
        self.levels.reserve(ids.len());
        for (i, id) in ids.iter().copied().enumerate() {
            let mut row = old_ids
                .iter()
                .position(|old| *old == id)
                .and_then(|old_idx| old_levels.get(old_idx).copied())
                .unwrap_or([0.0; TRAIT_COUNT]);
            if let Some(&bits) = discoveries.get(i) {
                for (index, discovery) in TRAITS.iter().enumerate() {
                    if bits & (*discovery as u16) != 0 && row[index] <= 0.0 {
                        row[index] = START_LEVEL;
                    }
                }
            }
            self.ids.push(id);
            self.levels.push(row);
        }
    }

    pub fn level(&self, idx: usize, trait_index: usize) -> f32 {
        self.levels
            .get(idx)
            .and_then(|row| row.get(trait_index))
            .copied()
            .unwrap_or(0.0)
    }

    /// Best known level for one citizen across all live traits.
    pub fn best_for(&self, idx: usize) -> f32 {
        self.levels
            .get(idx)
            .map(|row| row.iter().copied().fold(0.0, f32::max))
            .unwrap_or(0.0)
    }

    /// Mean known level for one citizen; zero when nothing is known.
    pub fn mean_for(&self, idx: usize) -> f32 {
        self.levels
            .get(idx)
            .map(|row| row.iter().sum::<f32>() / TRAIT_COUNT as f32)
            .unwrap_or(0.0)
    }

    /// Record a new discovery/observation at `level`.
    pub fn note_discovery(&mut self, idx: usize, discovery: Discovery, level: f32) {
        let Some(trait_index) = trait_index(discovery) else {
            return;
        };
        let Some(row) = self.levels.get_mut(idx) else {
            return;
        };
        let level = clamp_level(level);
        if level > row[trait_index] {
            row[trait_index] = level;
        }
    }

    /// Real practice raises an already known skill. Unknown skills are not
    /// learned by practice alone; a discovery/lesson must come first.
    pub fn practice(&mut self, idx: usize, discovery: Discovery, gain: f32) {
        let Some(trait_index) = trait_index(discovery) else {
            return;
        };
        let Some(row) = self.levels.get_mut(idx) else {
            return;
        };
        if row[trait_index] <= 0.0 || row[trait_index] >= MAX_LEVEL || !gain.is_finite() {
            return;
        }
        row[trait_index] = (row[trait_index] + gain.max(0.0)).min(MAX_LEVEL);
    }

    /// Best trait this teacher can actually teach this learner.
    pub fn lesson_for(&self, teacher: usize, learner: usize) -> Option<(usize, f32, f32)> {
        let teacher_row = self.levels.get(teacher)?;
        let learner_row = self.levels.get(learner)?;
        let mut best: Option<(usize, f32)> = None;
        for index in 0..TRAIT_COUNT {
            let gap = teacher_row[index] - learner_row[index];
            if gap > 1.0 && best.map(|(_, g)| gap > g).unwrap_or(true) {
                best = Some((index, gap));
            }
        }
        best.map(|(index, _)| (index, teacher_row[index], learner_row[index]))
    }

    /// Best lesson that also respects the learner's persisted prerequisite
    /// mask. A teacher cannot hand over agriculture to somebody who has never
    /// controlled fire just because it is the largest level gap.
    pub fn lesson_for_known(
        &self,
        teacher: usize,
        learner: usize,
        learner_knowledge: u16,
    ) -> Option<(usize, f32, f32)> {
        let teacher_row = self.levels.get(teacher)?;
        let learner_row = self.levels.get(learner)?;
        let mut best: Option<(usize, f32)> = None;
        for index in 0..TRAIT_COUNT {
            let discovery = TRAITS[index];
            if learner_knowledge & discovery.prereq_mask() != discovery.prereq_mask() {
                continue;
            }
            let gap = teacher_row[index] - learner_row[index];
            if gap > 1.0 && best.map(|(_, g)| gap > g).unwrap_or(true) {
                best = Some((index, gap));
            }
        }
        best.map(|(index, _)| (index, teacher_row[index], learner_row[index]))
    }

    /// True when either direction has a real lesson to give.
    pub fn teachable(&self, a: usize, b: usize) -> bool {
        self.lesson_for(a, b).is_some() || self.lesson_for(b, a).is_some()
    }

    fn next_unit(&mut self) -> f32 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (splitmix64(self.rng) >> 40) as f32 / (1u32 << 24) as f32
    }

    fn next_signed(&mut self) -> f32 {
        2.0 * self.next_unit() - 1.0
    }

    /// Fidelity of a lesson. Exposed so telemetry/tests can compare conditions.
    pub fn fidelity(teacher_level: f32, learner_level: f32, relationship: f32, attention: f32, skill_gap: f32) -> f32 {
        let teacher = clamp_level(teacher_level) / MAX_LEVEL;
        let before = clamp_level(learner_level);
        let gap = ((clamp_level(teacher_level) - before) / MAX_LEVEL * 0.5
            + unit(skill_gap.abs()) * 0.5)
            .clamp(0.0, 1.0);
        (0.38 + 0.32 * unit(relationship) + 0.15 * teacher + 0.10 * unit(attention) - 0.20 * gap)
            .clamp(MIN_FIDELITY, MAX_FIDELITY)
    }

    /// Teach one specific trait. Never lowers the learner. Returns `None` when
    /// there is nothing to learn or the indices are out of range.
    #[allow(clippy::too_many_arguments)]
    pub fn teach(
        &mut self,
        teacher: usize,
        learner: usize,
        trait_index: usize,
        relationship: f32,
        attention: f32,
        skill_gap: f32,
        kind: LessonKind,
    ) -> Option<TeachOutcome> {
        if teacher == learner || trait_index >= TRAIT_COUNT {
            return None;
        }
        let teacher_level = self.levels.get(teacher)?.get(trait_index).copied()?;
        let before = self.levels.get(learner)?.get(trait_index).copied()?;
        if teacher_level <= before + EPS {
            return None;
        }
        let attention = unit(attention).max(0.05);
        let fidelity = Self::fidelity(teacher_level, before, relationship, attention, skill_gap);
        let copied = (teacher_level - before) * fidelity * attention;
        let jitter = self.next_signed() * (teacher_level - before) * (1.0 - fidelity) * 0.04;
        let after = (before + copied + jitter).clamp(before, MAX_LEVEL);
        if after <= before + EPS {
            return None;
        }
        self.levels[learner][trait_index] = after;
        self.record_transmission(fidelity, kind);
        Some(TeachOutcome {
            trait_index,
            before,
            after,
            fidelity,
            gain: after - before,
            kind,
        })
    }

    /// Read a trait from a school/book archive at the given level.
    pub fn learn_from_book(
        &mut self,
        learner: usize,
        trait_index: usize,
        archive_level: f32,
    ) -> Option<TeachOutcome> {
        if trait_index >= TRAIT_COUNT {
            return None;
        }
        let before = self.levels.get(learner)?.get(trait_index).copied()?;
        let shelf = clamp_level(archive_level);
        if shelf <= before + EPS {
            return None;
        }
        let after = (before + (shelf - before) * BOOK_FIDELITY).clamp(before, MAX_LEVEL);
        if after <= before + EPS {
            return None;
        }
        self.levels[learner][trait_index] = after;
        self.record_transmission(BOOK_FIDELITY, LessonKind::Book);
        Some(TeachOutcome {
            trait_index,
            before,
            after,
            fidelity: BOOK_FIDELITY,
            gain: after - before,
            kind: LessonKind::Book,
        })
    }

    fn record_transmission(&mut self, fidelity: f32, kind: LessonKind) {
        let fidelity = unit(fidelity);
        self.total_transmissions = self.total_transmissions.saturating_add(1);
        match kind {
            LessonKind::Vertical => {
                self.vertical_transmissions = self.vertical_transmissions.saturating_add(1)
            }
            LessonKind::Peer => self.peer_transmissions = self.peer_transmissions.saturating_add(1),
            LessonKind::Book => self.book_transmissions = self.book_transmissions.saturating_add(1),
        }
        self.fidelity_sum += f64::from(fidelity);
    }

    /// Record a real word imitation from the proto-language layer.
    pub fn record_word_transmission(&mut self, fidelity: f32, _attention: f32) {
        self.word_transmissions = self.word_transmissions.saturating_add(1);
        self.word_fidelity_sum += f64::from(unit(fidelity));
    }

    /// Mirror the current institutional archive. A school/book keeps the best
    /// level seen so far for every archived organic skill; if no institution
    /// preserves a skill, its archive copy is gone.
    pub fn sync_archive_mask(&mut self, mask: u16) {
        for (index, discovery) in TRAITS.iter().enumerate() {
            if mask & (*discovery as u16) != 0 {
                self.archive[index] = self
                    .archive[index]
                    .max(self.available[index])
                    .max(ARCHIVE_LEVEL)
                    .min(MAX_LEVEL);
            } else {
                self.archive[index] = 0.0;
            }
        }
    }

    pub fn archive_level(&self, trait_index: usize) -> f32 {
        self.archive.get(trait_index).copied().unwrap_or(0.0)
    }

    /// Recompute what the living population + archives can still provide and
    /// count a loss when a trait fell because its last carrier died.
    pub fn refresh_available(&mut self) {
        for index in 0..TRAIT_COUNT {
            let mut live = 0.0f32;
            for row in &self.levels {
                live = live.max(row[index]);
            }
            let available = live.max(self.archive[index]).min(MAX_LEVEL);
            if available + EPS < self.available[index] {
                self.loss_events = self.loss_events.saturating_add(1);
            }
            if available > self.peak[index] + EPS {
                self.peak[index] = available;
                self.improvements = self.improvements.saturating_add(1);
            }
            self.available[index] = available;
        }
    }

    pub fn best_level(&self) -> f32 {
        self.available.iter().copied().fold(0.0, f32::max)
    }

    pub fn mean_level(&self) -> f32 {
        self.available.iter().sum::<f32>() / TRAIT_COUNT as f32
    }

    pub fn peak_level(&self) -> f32 {
        self.peak.iter().copied().fold(0.0, f32::max)
    }

    pub fn known_traits(&self) -> u32 {
        self.available.iter().filter(|level| **level > 0.0).count() as u32
    }

    pub fn transmissions(&self) -> u64 {
        self.total_transmissions
    }

    pub fn loss_events(&self) -> u64 {
        self.loss_events
    }

    pub fn mean_fidelity(&self) -> f32 {
        let n = self.total_transmissions + self.word_transmissions;
        if n == 0 {
            0.0
        } else {
            ((self.fidelity_sum + self.word_fidelity_sum) / n as f64) as f32
        }
    }

    pub fn word_fidelity(&self) -> f32 {
        if self.word_transmissions == 0 {
            0.0
        } else {
            (self.word_fidelity_sum / self.word_transmissions as f64) as f32
        }
    }
}

/// One scored task attempt. Counts are updated in [`LiveTools::attempt`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToolAttempt {
    pub success: bool,
    pub chance: f32,
    pub used_tool: bool,
    pub power: f32,
    pub wear: f32,
    pub broke: bool,
}

/// Result of a repair attempt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepairOutcome {
    pub success: bool,
    pub before: f32,
    pub after: f32,
    pub chance: f32,
}

/// Physical durability and learned skill for every living citizen's tool.
#[derive(Clone, Debug)]
pub struct LiveTools {
    ids: Vec<u64>,
    durability: Vec<f32>,
    skill: Vec<f32>,
    uses: Vec<u32>,
    repairs: Vec<u32>,
    pub uses_with: u64,
    pub successes_with: u64,
    pub uses_without: u64,
    pub successes_without: u64,
    pub wear_total: f32,
    pub repair_attempts: u64,
    pub successful_repairs: u64,
    pub break_events: u64,
}

impl LiveTools {
    pub fn new() -> Self {
        Self {
            ids: Vec::new(),
            durability: Vec::new(),
            skill: Vec::new(),
            uses: Vec::new(),
            repairs: Vec::new(),
            uses_with: 0,
            successes_with: 0,
            uses_without: 0,
            successes_without: 0,
            wear_total: 0.0,
            repair_attempts: 0,
            successful_repairs: 0,
            break_events: 0,
        }
    }

    pub fn push_being(&mut self, id: u64, has_tool: bool) {
        self.ids.push(id);
        self.durability.push(if has_tool { MAX_DURABILITY } else { 0.0 });
        self.skill.push(0.0);
        self.uses.push(0);
        self.repairs.push(0);
    }

    pub fn swap(&mut self, a: usize, b: usize) {
        if a < self.ids.len() && b < self.ids.len() {
            self.ids.swap(a, b);
            self.durability.swap(a, b);
            self.skill.swap(a, b);
            self.uses.swap(a, b);
            self.repairs.swap(a, b);
        }
    }

    pub fn pop(&mut self) {
        self.ids.pop();
        self.durability.pop();
        self.skill.pop();
        self.uses.pop();
        self.repairs.pop();
    }

    /// Reconcile after a load. The save stores `has_tool` but not durability,
    /// so a carried tool is restored fresh; empty rows get zero.
    pub fn ensure_synced(&mut self, ids: &[u64], has_tool: &[bool]) {
        if self.ids.len() == ids.len()
            && self.durability.len() == ids.len()
            && self.ids.iter().eq(ids.iter())
        {
            return;
        }
        let old_ids = std::mem::take(&mut self.ids);
        let old_durability = std::mem::take(&mut self.durability);
        let old_skill = std::mem::take(&mut self.skill);
        let old_uses = std::mem::take(&mut self.uses);
        let old_repairs = std::mem::take(&mut self.repairs);
        for (i, id) in ids.iter().copied().enumerate() {
            if let Some(old) = old_ids.iter().position(|candidate| *candidate == id) {
                self.ids.push(id);
                self.durability
                    .push(old_durability.get(old).copied().unwrap_or(0.0));
                self.skill.push(old_skill.get(old).copied().unwrap_or(0.0));
                self.uses.push(old_uses.get(old).copied().unwrap_or(0));
                self.repairs.push(old_repairs.get(old).copied().unwrap_or(0));
            } else {
                let carried = has_tool.get(i).copied().unwrap_or(false);
                self.ids.push(id);
                self.durability
                    .push(if carried { MAX_DURABILITY } else { 0.0 });
                self.skill.push(0.0);
                self.uses.push(0);
                self.repairs.push(0);
            }
        }
    }

    pub fn durability_at(&self, idx: usize) -> f32 {
        self.durability.get(idx).copied().unwrap_or(0.0)
    }

    pub fn skill_at(&self, idx: usize) -> f32 {
        self.skill.get(idx).copied().unwrap_or(0.0)
    }

    pub fn uses_at(&self, idx: usize) -> u32 {
        self.uses.get(idx).copied().unwrap_or(0)
    }

    pub fn repairs_at(&self, idx: usize) -> u32 {
        self.repairs.get(idx).copied().unwrap_or(0)
    }

    /// Give or replace a tool without touching the learned tool skill.
    pub fn grant(&mut self, idx: usize) {
        if let Some(durability) = self.durability.get_mut(idx) {
            *durability = MAX_DURABILITY;
        }
    }

    pub fn is_working(&self, idx: usize) -> bool {
        self.durability_at(idx) > 0.0
    }

    /// Condition in `0..=1`; zero when broken.
    pub fn condition(&self, idx: usize) -> f32 {
        let durability = self.durability_at(idx);
        if durability <= 0.0 {
            0.0
        } else {
            0.35 + 0.65 * (durability / MAX_DURABILITY).clamp(0.0, 1.0)
        }
    }

    /// Effective tool power in `0..=1`; zero when broken.
    pub fn power(&self, idx: usize) -> f32 {
        if !self.is_working(idx) {
            0.0
        } else {
            self.condition(idx) * (0.55 + 0.45 * unit(self.skill_at(idx)))
        }
    }

    pub fn bare_chance(competence: f32, difficulty: f32) -> f32 {
        let competence = unit(competence);
        let difficulty = unit(difficulty);
        (0.05 + competence * (1.0 - 0.65 * difficulty))
            .clamp(MIN_SUCCESS_CHANCE, MAX_SUCCESS_CHANCE)
    }

    pub fn chance_for(competence: f32, difficulty: f32, power: f32) -> f32 {
        (Self::bare_chance(competence, difficulty) + TOOL_BONUS * unit(power))
            .clamp(MIN_SUCCESS_CHANCE, MAX_SUCCESS_CHANCE)
    }

    /// Score one real task. `roll` is the caller's deterministic random draw in
    /// `[0,1)`. A broken tool is not used and receives no bonus.
    pub fn attempt(
        &mut self,
        idx: usize,
        possession: bool,
        competence: f32,
        difficulty: f32,
        roll: f32,
    ) -> ToolAttempt {
        let working = possession && self.is_working(idx);
        let power = if working { self.power(idx) } else { 0.0 };
        let chance = Self::chance_for(competence, difficulty, power);
        let success = unit(roll) < chance;
        let mut wear = 0.0;
        let mut broke = false;
        if working {
            let difficulty = unit(difficulty);
            wear = BASE_WEAR * (0.80 + 0.40 * difficulty) * if success { 1.0 } else { 1.25 };
            if let Some(durability) = self.durability.get_mut(idx) {
                let before = *durability;
                *durability = (*durability - wear).max(0.0);
                wear = before - *durability;
                if *durability <= 0.0 {
                    broke = true;
                }
            }
            if let Some(skill) = self.skill.get_mut(idx) {
                if success {
                    *skill = (*skill + 0.012 + 0.018 * (1.0 - *skill)).clamp(0.0, 1.0);
                }
            }
            if let Some(uses) = self.uses.get_mut(idx) {
                *uses = uses.saturating_add(1);
            }
            self.uses_with = self.uses_with.saturating_add(1);
            if success {
                self.successes_with = self.successes_with.saturating_add(1);
            }
            self.wear_total += wear;
            if broke {
                self.break_events = self.break_events.saturating_add(1);
            }
        } else {
            self.uses_without = self.uses_without.saturating_add(1);
            if success {
                self.successes_without = self.successes_without.saturating_add(1);
            }
        }
        ToolAttempt {
            success,
            chance,
            used_tool: working,
            power,
            wear,
            broke,
        }
    }

    /// Repair an existing tool. The caller decides the material cost.
    pub fn repair(&mut self, idx: usize, possession: bool, roll: f32) -> Option<RepairOutcome> {
        if !possession {
            return None;
        }
        let before = self.durability_at(idx);
        if before >= MAX_DURABILITY - 0.01 {
            return None;
        }
        let chance = (0.35 + 0.55 * unit(self.skill_at(idx))).clamp(0.05, 0.95);
        let success = unit(roll) < chance;
        self.repair_attempts = self.repair_attempts.saturating_add(1);
        if success {
            let skill = unit(self.skill_at(idx));
            let after = (before + 22.0 + 38.0 * skill).min(MAX_DURABILITY);
            if let Some(durability) = self.durability.get_mut(idx) {
                *durability = after;
            }
            if let Some(repairs) = self.repairs.get_mut(idx) {
                *repairs = repairs.saturating_add(1);
            }
            self.successful_repairs = self.successful_repairs.saturating_add(1);
            Some(RepairOutcome {
                success: true,
                before,
                after,
                chance,
            })
        } else {
            Some(RepairOutcome {
                success: false,
                before,
                after: before,
                chance,
            })
        }
    }

    pub fn working_count(&self) -> usize {
        self.durability.iter().filter(|d| **d > 0.0).count()
    }

    pub fn mean_durability(&self, _population: usize) -> f32 {
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for durability in &self.durability {
            if *durability > 0.0 {
                sum += *durability;
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            sum / count as f32
        }
    }

    pub fn mean_skill(&self, population: usize) -> f32 {
        if population == 0 {
            0.0
        } else {
            self.skill.iter().sum::<f32>() / population as f32
        }
    }
}

/// Honest live measurements for the inspector/research panel.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveCultureReport {
    pub population: usize,
    pub best_level: f32,
    pub mean_level: f32,
    pub peak_level: f32,
    pub mean_fidelity: f32,
    pub transmissions: u64,
    pub vertical_transmissions: u64,
    pub peer_transmissions: u64,
    pub book_transmissions: u64,
    pub word_transmissions: u64,
    pub word_fidelity: f32,
    pub losses: u64,
    pub improvements: u64,
    pub known_traits: u32,
    pub trait_levels: [f32; TRAIT_COUNT],
    pub trait_peaks: [f32; TRAIT_COUNT],
    pub best_trait: &'static str,
    pub word_best: f32,
    pub word_mean: f32,
    pub tools: LiveToolReport,
}

/// Tool-use telemetry derived from real attempts.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveToolReport {
    pub working_tools: usize,
    pub carrying_rate: f32,
    pub mean_durability: f32,
    pub mean_skill: f32,
    pub uses_with: u64,
    pub successes_with: u64,
    pub uses_without: u64,
    pub successes_without: u64,
    pub use_rate: f32,
    pub success_with_tool: f32,
    pub success_without_tool: f32,
    pub tool_advantage: f32,
    pub repairs: u64,
    pub repair_attempts: u64,
    pub breaks: u64,
    pub wear_total: f32,
}

impl LiveToolReport {
    pub fn from_tools(tools: &LiveTools, population: usize, days: f64) -> Self {
        let working = tools.working_count();
        let success_with_tool = if tools.uses_with == 0 {
            0.0
        } else {
            tools.successes_with as f32 / tools.uses_with as f32
        };
        let success_without_tool = if tools.uses_without == 0 {
            0.0
        } else {
            tools.successes_without as f32 / tools.uses_without as f32
        };
        let citizen_days = (population as f64 * days.max(0.0)).max(1.0);
        let attempts = tools.uses_with + tools.uses_without;
        Self {
            working_tools: working,
            carrying_rate: if population == 0 {
                0.0
            } else {
                working as f32 / population as f32
            },
            mean_durability: tools.mean_durability(population),
            mean_skill: tools.mean_skill(population),
            uses_with: tools.uses_with,
            successes_with: tools.successes_with,
            uses_without: tools.uses_without,
            successes_without: tools.successes_without,
            use_rate: (attempts as f64 / citizen_days) as f32,
            success_with_tool,
            success_without_tool,
            tool_advantage: if tools.uses_with == 0 || tools.uses_without == 0 {
                0.0
            } else {
                success_with_tool - success_without_tool
            },
            repairs: tools.successful_repairs,
            repair_attempts: tools.repair_attempts,
            breaks: tools.break_events,
            wear_total: tools.wear_total,
        }
    }
}

impl LiveCulture {
    /// Build a report from live state. `word_best`/`word_mean` are computed by
    /// the caller from the living proto-lexicons, so they are always real
    /// confidence values rather than a lab simulation.
    pub fn report(
        &self,
        word_best: f32,
        word_mean: f32,
        tools: &LiveTools,
        population: usize,
        days: f64,
    ) -> LiveCultureReport {
        let mut trait_levels = [0.0f32; TRAIT_COUNT];
        let mut trait_peaks = [0.0f32; TRAIT_COUNT];
        let mut best_trait = "—";
        let mut best_level = 0.0f32;
        for (index, level) in self.available.iter().copied().enumerate() {
            trait_levels[index] = level;
            trait_peaks[index] = self.peak[index];
            if level > best_level {
                best_level = level;
                best_trait = trait_label(index);
            }
        }
        LiveCultureReport {
            population,
            best_level,
            mean_level: self.mean_level(),
            peak_level: self.peak_level(),
            mean_fidelity: self.mean_fidelity(),
            transmissions: self.total_transmissions,
            vertical_transmissions: self.vertical_transmissions,
            peer_transmissions: self.peer_transmissions,
            book_transmissions: self.book_transmissions,
            word_transmissions: self.word_transmissions,
            word_fidelity: self.word_fidelity(),
            losses: self.loss_events,
            improvements: self.improvements,
            known_traits: self.known_traits(),
            trait_levels,
            trait_peaks,
            best_trait,
            word_best: unit(word_best) * 100.0,
            word_mean: unit(word_mean) * 100.0,
            tools: LiveToolReport::from_tools(tools, population, days),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn culture_with_teacher(seed: u64) -> LiveCulture {
        let mut culture = LiveCulture::new(seed);
        culture.push_being(1, 0);
        culture.push_being(2, 0);
        culture.note_discovery(0, Discovery::Fire, 80.0);
        culture.note_discovery(1, Discovery::Fire, 10.0);
        culture.refresh_available();
        culture
    }

    #[test]
    fn teaching_raises_learner_level_and_faithfulness() {
        let mut high = culture_with_teacher(7);
        let fire = trait_index(Discovery::Fire).unwrap();
        let good = high
            .teach(0, 1, fire, 0.95, 0.95, 0.20, LessonKind::Vertical)
            .expect("a real lesson");
        assert!(good.after > good.before);
        assert!(good.fidelity > 0.70, "close kin lesson fidelity {}", good.fidelity);

        let mut low = culture_with_teacher(7);
        let poor = low
            .teach(0, 1, fire, 0.05, 0.15, 0.90, LessonKind::Peer)
            .expect("a marginal lesson still transfers something");
        assert!(poor.after > poor.before);
        assert!(poor.fidelity < good.fidelity);
        assert!(
            good.after - good.before > poor.after - poor.before,
            "attentive close teaching must transfer more: {} vs {}",
            good.gain,
            poor.gain
        );
        assert!(good.after <= MAX_LEVEL && poor.after <= MAX_LEVEL);
    }

    #[test]
    fn no_transmission_loses_skill_when_last_carrier_dies() {
        let mut culture = LiveCulture::new(11);
        culture.push_being(1, 0);
        culture.note_discovery(0, Discovery::FlintTools, 90.0);
        culture.refresh_available();
        assert!(culture.best_level() >= 90.0);
        let peak = culture.peak_level();

        // Death: the row is swapped out and the population recomputes.
        culture.pop();
        culture.refresh_available();
        assert_eq!(culture.known_traits(), 0);
        assert_eq!(culture.loss_events(), 1);
        assert!(culture.best_level() <= EPS);
        assert!(peak >= 90.0, "historical peak must not be erased by death");
        assert!(culture.peak_level() >= 90.0);
    }

    #[test]
    fn school_archive_preserves_skill_after_carriers_die() {
        let mut culture = LiveCulture::new(13);
        culture.push_being(1, 0);
        culture.note_discovery(0, Discovery::Masonry, 55.0);
        culture.refresh_available();
        culture.sync_archive_mask(Discovery::Masonry as u16);
        culture.pop();
        culture.refresh_available();
        assert!(
            culture.level(0, trait_index(Discovery::Masonry).unwrap()) <= EPS,
            "dead rows do not keep a private level"
        );
        assert!(culture
            .archive_level(trait_index(Discovery::Masonry).unwrap())
            >= ARCHIVE_LEVEL);
        assert_eq!(culture.known_traits(), 1, "book still preserves the skill");
        assert_eq!(culture.loss_events(), 0, "archive covers the best variant");
    }

    #[test]
    fn book_lessons_are_imperfect_but_raise_the_reader() {
        let mut culture = LiveCulture::new(17);
        culture.push_being(1, 0);
        culture.note_discovery(0, Discovery::Agriculture, 20.0);
        culture.sync_archive_mask(Discovery::Agriculture as u16);
        let outcome = culture
            .learn_from_book(0, trait_index(Discovery::Agriculture).unwrap(), 80.0)
            .expect("a readable book");
        assert!(outcome.after > 20.0 && outcome.after < 80.0);
        assert!((outcome.fidelity - BOOK_FIDELITY).abs() < EPS);
    }

    #[test]
    fn tool_improves_success_and_wears_out() {
        let mut tools = LiveTools::new();
        tools.push_being(1, true);
        let bare = LiveTools::bare_chance(0.40, 0.40);
        let with_tool = LiveTools::chance_for(0.40, 0.40, tools.power(0));
        assert!(with_tool > bare + 0.10);
        let outcome = tools.attempt(0, true, 0.40, 0.40, 0.50);
        assert!(outcome.success && outcome.used_tool);
        assert!(outcome.wear > 0.0);
        assert!(tools.durability_at(0) < MAX_DURABILITY);
        assert!(tools.skill_at(0) > 0.0, "success must raise tool skill");
        assert_eq!(tools.uses_with, 1);
        assert_eq!(tools.successes_with, 1);
        assert_eq!(tools.uses_without, 0);

        // Wear it out without any scripted shortcuts.
        for _ in 0..500 {
            tools.attempt(0, true, 0.40, 0.40, 0.99);
        }
        assert_eq!(tools.durability_at(0), 0.0);
        assert!(tools.break_events >= 1);
        let broken_power = tools.power(0);
        assert_eq!(broken_power, 0.0);
        let broken = tools.attempt(0, true, 0.40, 0.40, 0.0);
        assert!(!broken.used_tool);
        assert!((broken.chance - bare).abs() < EPS);
        assert!(broken.success, "the bare-handed attempt can still succeed");
    }

    #[test]
    fn broken_tool_gets_no_bonus_and_no_skill_gain() {
        let mut tools = LiveTools::new();
        tools.push_being(1, true);
        for _ in 0..500 {
            tools.attempt(0, true, 0.1, 0.2, 0.99);
        }
        let skill = tools.skill_at(0);
        let bare = LiveTools::bare_chance(0.1, 0.2);
        let outcome = tools.attempt(0, true, 0.1, 0.2, 0.0);
        assert!(!outcome.used_tool);
        assert!((outcome.power - 0.0).abs() < EPS);
        assert!((outcome.chance - bare).abs() < EPS);
        assert!((tools.skill_at(0) - skill).abs() < EPS);
    }

    #[test]
    fn repair_restores_durability_and_is_bounded() {
        let mut tools = LiveTools::new();
        tools.push_being(1, true);
        for _ in 0..40 {
            tools.attempt(0, true, 0.2, 0.5, 0.99);
        }
        let before = tools.durability_at(0);
        assert!(before < MAX_DURABILITY);
        let repaired = tools.repair(0, true, 0.0).expect("a repair attempt");
        assert!(repaired.success);
        assert!(tools.durability_at(0) > before);
        assert!(tools.durability_at(0) <= MAX_DURABILITY);
        assert_eq!(tools.successful_repairs, 1);
    }

    /// Bounded live-world measurement used by the wave report. Run with
    /// `cargo test --release live_culture_bounded_measurement -- --ignored
    /// --nocapture`.
    #[test]
    #[ignore]
    fn live_culture_bounded_measurement() {
        let mut sim = crate::sim::Simulation::new_fresh(0x11FE_C0DE_2026);
        sim.time_scale = 60.0;
        for _ in 0..160 {
            sim.advance(0.05);
            // The adaptive CPU budget depends on wall-clock frame time. Pin it
            // so this measurement is a fixed-dt run and not a machine-speed
            // lottery.
            sim.cpu_pressure = 0.0;
        }
        let report = sim.beings.live_culture_report(sim.elapsed_days);
        println!(
            "LIVE CULTURE days={:.1} pop={} best={:.1} mean={:.1} peak={:.1} fidelity={:.3} tx={} (v{} p{} b{}) losses={} known={} words={} word_fid={:.3} word_best={:.1} word_mean={:.1}",
            sim.elapsed_days,
            report.population,
            report.best_level,
            report.mean_level,
            report.peak_level,
            report.mean_fidelity,
            report.transmissions,
            report.vertical_transmissions,
            report.peer_transmissions,
            report.book_transmissions,
            report.losses,
            report.known_traits,
            report.word_transmissions,
            report.word_fidelity,
            report.word_best,
            report.word_mean,
        );
        println!(
            "LIVE TOOLS working={} carry={:.2}% dur={:.1} skill={:.3} tasks_with={} ok_with={:.3} tasks_bare={} ok_bare={:.3} use_rate={:.4}/cit-day repairs={}/{} breaks={} wear={:.1}",
            report.tools.working_tools,
            report.tools.carrying_rate * 100.0,
            report.tools.mean_durability,
            report.tools.mean_skill,
            report.tools.uses_with,
            report.tools.success_with_tool,
            report.tools.uses_without,
            report.tools.success_without_tool,
            report.tools.use_rate,
            report.tools.repairs,
            report.tools.repair_attempts,
            report.tools.breaks,
            report.tools.wear_total,
        );
        assert!(report.population > 0);
        assert!(report.best_level.is_finite() && report.best_level <= MAX_LEVEL);
        assert!(report.tools.success_with_tool.is_finite());
    }

    #[test]
    fn report_reads_live_culture_and_real_tool_attempts() {
        let mut culture = LiveCulture::new(21);
        let mut tools = LiveTools::new();
        culture.push_being(1, 0);
        tools.push_being(1, true);
        culture.note_discovery(0, Discovery::Fire, 70.0);
        culture.refresh_available();
        tools.attempt(0, true, 0.4, 0.4, 0.0);
        tools.attempt(0, false, 0.4, 0.4, 0.99);
        let report = culture.report(0.80, 0.40, &tools, 1, 10.0);
        assert_eq!(report.population, 1);
        assert!((report.best_level - 70.0).abs() < EPS);
        assert_eq!(report.known_traits, 1);
        assert_eq!(report.tools.uses_with, 1);
        assert_eq!(report.tools.successes_with, 1);
        assert_eq!(report.tools.uses_without, 1);
        assert_eq!(report.tools.successes_without, 0);
        assert!(report.tools.use_rate > 0.0);
        assert!((report.word_best - 80.0).abs() < EPS);
        assert!((report.word_mean - 40.0).abs() < EPS);
    }

    #[test]
    fn extreme_values_stay_bounded_and_reproducible() {
        let mut a = LiveCulture::new(99);
        let mut b = LiveCulture::new(99);
        for culture in [&mut a, &mut b] {
            culture.push_being(1, 0);
            culture.note_discovery(0, Discovery::Fire, f32::INFINITY);
            culture.note_discovery(0, Discovery::Fire, f32::NAN);
            culture.refresh_available();
            assert!(culture.best_level().is_finite());
            assert!(culture.best_level() <= MAX_LEVEL);
        }
        assert_eq!(a.best_level(), b.best_level());
        assert_eq!(a.known_traits(), b.known_traits());

        let mut tools = LiveTools::new();
        tools.push_being(1, true);
        let attempt = tools.attempt(0, true, f32::NAN, f32::INFINITY, f32::NAN);
        assert!(attempt.chance.is_finite());
        assert!(tools.durability_at(0).is_finite());
    }
}
