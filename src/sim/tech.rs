//! Institutional technology DAG.
//!
//! The old 14-bit `Discovery` mask is still useful as an individual citizen's
//! raw knowledge (who has heard of fire, who can read). It is deliberately no
//! longer the authority for a village's era or for spaceflight. A tribe owns a
//! [`TechState`]: every technology must be researched along a real DAG, and a
//! node only completes when its prerequisites, era gate, schools, laboratories,
//! workshops, launch infrastructure, literacy, materials and industrial base
//! are all present. Caravans and teachers may spread *knowledge* of a node, but
//! they can only add capped research progress, never mark it complete.

use std::fmt;

/// Broad historical bands. The era is derived from completed technology plus
/// the institutions that actually exist in the settlement; it is never a
/// simple "highest bit" lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TechEra {
    StoneAndFire = 0,
    Agriculture = 1,
    Medicine = 2,
    Metallurgy = 3,
    WritingAndSchools = 4,
    Engineering = 5,
    Computing = 6,
    Aerospace = 7,
}

impl TechEra {
    /// Test/scenario helper: map a legacy discovery bit mask onto an era.
    /// The live simulation derives the era from completed technology and
    /// institutions; this exists only so fixture tribes can declare a band.
    #[cfg(test)]
    pub fn from_discoveries(mask: u16) -> Self {
        use crate::sim::brain::Discovery;
        fn ready(mask: u16, discovery: Discovery) -> bool {
            let required = discovery.prereq_mask();
            if (mask & required) != required {
                return false;
            }
            Discovery::ALL.iter().all(|&dependency| {
                let bit = dependency as u16;
                if (required & bit) == 0 {
                    return true;
                }
                ready(mask, dependency)
            })
        }
        let era_ready = |d: Discovery| ready(mask, d);
        if (mask & (Discovery::Rocketry as u16)) != 0 && era_ready(Discovery::Rocketry) {
            TechEra::Aerospace
        } else if (mask & (Discovery::Computing as u16)) != 0 && era_ready(Discovery::Computing) {
            TechEra::Computing
        } else if (mask & (Discovery::Engineering as u16)) != 0 && era_ready(Discovery::Engineering)
        {
            TechEra::Engineering
        } else if (mask & (Discovery::Writing as u16)) != 0 && era_ready(Discovery::Writing) {
            TechEra::WritingAndSchools
        } else if (mask & (Discovery::Smelting as u16)) != 0 && era_ready(Discovery::Smelting) {
            TechEra::Metallurgy
        } else if (mask & (Discovery::Herbalism as u16)) != 0 && era_ready(Discovery::Herbalism) {
            TechEra::Medicine
        } else if (mask & (Discovery::Agriculture as u16)) != 0 && era_ready(Discovery::Agriculture)
        {
            TechEra::Agriculture
        } else {
            TechEra::StoneAndFire
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            TechEra::StoneAndFire => "0: Stone & Fire",
            TechEra::Agriculture => "1: Agriculture",
            TechEra::Medicine => "2: Medicine",
            TechEra::Metallurgy => "3: Metallurgy",
            TechEra::WritingAndSchools => "4: Academies",
            TechEra::Engineering => "5: Engineering",
            TechEra::Computing => "6: Computing",
            TechEra::Aerospace => "7: Aerospace",
        }
    }
}

impl fmt::Display for TechEra {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One node in the technology DAG. The discriminants are stable scenario/save
/// identifiers; the actual authority is the `u64` set in [`TechState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum TechId {
    Fire = 0,
    Tools = 1,
    Shelter = 2,
    Agriculture = 3,
    Herbalism = 4,
    Masonry = 5,
    Schooling = 6,
    Writing = 7,
    Mathematics = 8,
    Metallurgy = 9,
    Universities = 10,
    Physics = 11,
    Chemistry = 12,
    Engineering = 13,
    Electricity = 14,
    Computing = 15,
    FuelIndustry = 16,
    EngineIndustry = 17,
    AirframeIndustry = 18,
    LaunchInfrastructure = 19,
    Rocketry = 20,
    Aerospace = 21,
}

impl TechId {
    pub const COUNT: usize = 22;

    /// Topological order: every node appears after all of its prerequisites.
    pub const ALL: [TechId; TechId::COUNT] = [
        TechId::Fire,
        TechId::Tools,
        TechId::Shelter,
        TechId::Agriculture,
        TechId::Herbalism,
        TechId::Masonry,
        TechId::Schooling,
        TechId::Writing,
        TechId::Mathematics,
        TechId::Metallurgy,
        TechId::Universities,
        TechId::Physics,
        TechId::Chemistry,
        TechId::Engineering,
        TechId::Electricity,
        TechId::Computing,
        TechId::FuelIndustry,
        TechId::EngineIndustry,
        TechId::AirframeIndustry,
        TechId::LaunchInfrastructure,
        TechId::Rocketry,
        TechId::Aerospace,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn bit(self) -> u64 {
        1u64 << (self as u8)
    }

    pub fn name(self) -> &'static str {
        self.node().name
    }

    pub fn node(self) -> &'static TechNode {
        &NODES[self.index()]
    }

    /// Legacy individual-knowledge bit used by the old `Discovery` enum and
    /// physical books. It is only a cache for citizens and UI; technology
    /// completion is tracked by [`TechState`], not by this bit.
    pub const fn legacy_bit(self) -> u16 {
        match self {
            TechId::Fire => 1 << 0,
            TechId::Tools => 1 << 1,
            TechId::Shelter => 1 << 2,
            TechId::Agriculture => 1 << 3,
            TechId::Herbalism => 1 << 4,
            TechId::Masonry => 1 << 5,
            TechId::Metallurgy => 1 << 6,
            TechId::Writing => 1 << 7,
            // Mathematics occupies the old Architecture bit so estate-building
            // skill still has a legacy carrier.
            TechId::Mathematics => 1 << 8,
            TechId::Engineering => 1 << 9,
            TechId::Electricity => 1 << 10,
            TechId::Computing => 1 << 11,
            TechId::Chemistry => 1 << 12,
            TechId::Rocketry | TechId::Aerospace => 1 << 13,
            TechId::Schooling
            | TechId::Universities
            | TechId::Physics
            | TechId::FuelIndustry
            | TechId::EngineIndustry
            | TechId::AirframeIndustry
            | TechId::LaunchInfrastructure => 0,
        }
    }

    pub fn from_legacy_bit(bit: u16) -> Option<TechId> {
        match bit {
            1 => Some(TechId::Fire),
            2 => Some(TechId::Tools),
            4 => Some(TechId::Shelter),
            8 => Some(TechId::Agriculture),
            16 => Some(TechId::Herbalism),
            32 => Some(TechId::Masonry),
            64 => Some(TechId::Metallurgy),
            128 => Some(TechId::Writing),
            256 => Some(TechId::Mathematics),
            512 => Some(TechId::Engineering),
            1024 => Some(TechId::Electricity),
            2048 => Some(TechId::Computing),
            4096 => Some(TechId::Chemistry),
            8192 => Some(TechId::Rocketry),
            _ => None,
        }
    }
}

/// Minimum real buildings and people needed to begin a research programme.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InstitutionRequirement {
    pub schools: u16,
    pub universities: u16,
    pub workshops: u16,
    pub clinics: u16,
    pub launchpads: u16,
    pub population: usize,
}

impl InstitutionRequirement {
    pub const NONE: Self = Self {
        schools: 0,
        universities: 0,
        workshops: 0,
        clinics: 0,
        launchpads: 0,
        population: 0,
    };
}

/// Industrial capabilities that must exist beyond a bare population count.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IndustryRequirement {
    pub min_score: f32,
    pub fuel: bool,
    pub engine: bool,
    pub airframe: bool,
}

impl IndustryRequirement {
    pub const NONE: Self = Self {
        min_score: 0.0,
        fuel: false,
        engine: false,
        airframe: false,
    };
}

/// A single technology definition. All values are deliberately explicit so a
/// missing school, laboratory, workshop or industrial capability can be shown
/// to the player instead of silently granting a tech.
#[derive(Clone, Copy, Debug)]
pub struct TechNode {
    pub id: TechId,
    pub name: &'static str,
    pub description: &'static str,
    pub prerequisites: &'static [TechId],
    /// Research points required.
    pub cost: f32,
    /// Treasury materials consumed when the node completes.
    pub materials: f32,
    /// 0..1 literacy needed to work on and complete the programme.
    pub literacy: f32,
    pub institutions: InstitutionRequirement,
    pub industry: IndustryRequirement,
    /// Era that must already exist before research can begin. This is a real
    /// gate, not a display label.
    pub era_gate: TechEra,
    pub unlocks: &'static [&'static str],
}

/// A concrete settlement snapshot used to evaluate requirements. The
/// civilization layer fills this from operational buildings and living
/// citizens, so a planned or burned-down building cannot satisfy a gate.
#[derive(Clone, Copy, Debug)]
pub struct TechContext {
    pub population: usize,
    pub schools: u16,
    pub universities: u16,
    pub workshops: u16,
    pub clinics: u16,
    pub farms: u16,
    pub launchpads: u16,
    pub literacy: f32,
    pub materials: f32,
    pub goods: f32,
    pub industry_score: f32,
}

impl Default for TechContext {
    fn default() -> Self {
        Self {
            population: 0,
            schools: 0,
            universities: 0,
            workshops: 0,
            clinics: 0,
            farms: 0,
            launchpads: 0,
            literacy: 0.0,
            materials: 0.0,
            goods: 0.0,
            industry_score: 0.0,
        }
    }
}

impl TechContext {
    pub fn industry_score(workshops: u16, universities: u16, goods: f32, ore: f32) -> f32 {
        workshops as f32 * 4.0
            + universities as f32 * 6.0
            + (goods.max(0.0) * 0.05).min(30.0)
            + (ore.max(0.0) * 0.02).min(10.0)
    }
}

/// A missing requirement, suitable for UI and tests.
#[derive(Clone, Debug, PartialEq)]
pub enum TechRequirement {
    Prerequisite(TechId),
    EraGate(TechEra),
    Schools(u16),
    Universities(u16),
    Workshops(u16),
    Clinics(u16),
    Launchpads(u16),
    Population(usize),
    Literacy(f32),
    Materials(f32),
    IndustrialBase(f32),
    FuelIndustry,
    EngineIndustry,
    AirframeIndustry,
}

/// Why a player-selected research target was refused. A target never bypasses
/// the DAG: if prerequisites or the era gate are missing the order is rejected
/// and the unmet requirements are returned so the UI can explain the lock.
#[derive(Clone, Debug, PartialEq)]
pub enum ResearchTargetError {
    AlreadyComplete(TechId),
    Blocked {
        id: TechId,
        missing: Vec<TechRequirement>,
    },
}

impl ResearchTargetError {
    pub fn describe(&self) -> String {
        match self {
            ResearchTargetError::AlreadyComplete(id) => {
                format!("{} is already complete", id.name())
            }
            ResearchTargetError::Blocked { id, missing } => {
                if missing.is_empty() {
                    format!("{} cannot be targeted yet", id.name())
                } else {
                    format!(
                        "{} is locked: {}",
                        id.name(),
                        missing
                            .iter()
                            .map(|r| r.describe())
                            .collect::<Vec<_>>()
                            .join("; ")
                    )
                }
            }
        }
    }
}

impl TechRequirement {
    pub fn describe(&self) -> String {
        match self {
            TechRequirement::Prerequisite(id) => format!("requires {}", id.name()),
            TechRequirement::EraGate(era) => format!("needs era {}", era.name()),
            TechRequirement::Schools(n) => format!("needs {} school(s)", n),
            TechRequirement::Universities(n) => format!("needs {} lab/university(ies)", n),
            TechRequirement::Workshops(n) => format!("needs {} workshop(s)", n),
            TechRequirement::Clinics(n) => format!("needs {} clinic(s)", n),
            TechRequirement::Launchpads(n) => format!("needs {} operational launchpad(s)", n),
            TechRequirement::Population(n) => format!("needs population {}", n),
            TechRequirement::Literacy(v) => format!("needs {:.0}% literacy", v * 100.0),
            TechRequirement::Materials(v) => format!("needs {:.0} materials", v),
            TechRequirement::IndustrialBase(v) => format!("needs industrial base {:.0}", v),
            TechRequirement::FuelIndustry => "needs fuel industry".to_string(),
            TechRequirement::EngineIndustry => "needs engine industry".to_string(),
            TechRequirement::AirframeIndustry => "needs airframe industry".to_string(),
        }
    }
}

/// Per-tribe technology progress. `completed` is the only authority for era
/// and spaceflight; progress is kept separate so a failed institution check
/// leaves a waiting programme instead of a free unlock.
#[derive(Clone, Debug)]
pub struct TechState {
    completed: u64,
    progress: [f32; TechId::COUNT],
    /// Player-directed programme. `None` means the simulation chooses the next
    /// available node automatically. This is a preference only: research still
    /// flows through [`TechState::add_research`], which enforces every
    /// prerequisite, era gate, institution, material, literacy and industry
    /// requirement. It is intentionally not part of the save format; after a
    /// reload the settlement simply resumes automatic selection.
    target: Option<TechId>,
}

impl Default for TechState {
    fn default() -> Self {
        Self::new()
    }
}

impl TechState {
    pub const fn new() -> Self {
        Self {
            completed: 0,
            progress: [0.0; TechId::COUNT],
            target: None,
        }
    }

    /// Restore a saved state. Points are clamped so a corrupt or older file
    /// cannot create negative, infinite or over-budget progress.
    pub fn from_parts(completed: u64, progress: [f32; TechId::COUNT]) -> Self {
        let valid = (1u64 << TechId::COUNT) - 1;
        let mut state = Self::new();
        state.completed = completed & valid;
        for id in TechId::ALL {
            let p = progress[id.index()];
            state.progress[id.index()] = if p.is_finite() {
                p.clamp(0.0, id.node().cost.max(0.0))
            } else {
                0.0
            };
        }
        state
    }

    pub fn completed_mask(&self) -> u64 {
        self.completed
    }

    pub fn completed_count(&self) -> usize {
        self.completed.count_ones() as usize
    }

    pub fn is_complete(&self, id: TechId) -> bool {
        (self.completed & id.bit()) != 0
    }

    pub fn progress(&self, id: TechId) -> f32 {
        self.progress[id.index()]
    }

    pub fn progress_fraction(&self, id: TechId) -> f32 {
        (self.progress(id) / id.node().cost.max(0.001)).clamp(0.0, 1.0)
    }

    pub fn prerequisites_met(&self, id: TechId) -> bool {
        id.node()
            .prerequisites
            .iter()
            .all(|prereq| self.is_complete(*prereq))
    }

    pub fn era_gate_met(&self, id: TechId, ctx: &TechContext) -> bool {
        self.era(ctx) >= id.node().era_gate
    }

    /// Return every unmet requirement. Completed nodes have no missing
    /// requirements. The order is stable for UI and tests.
    pub fn missing(&self, id: TechId, ctx: &TechContext) -> Vec<TechRequirement> {
        let node = id.node();
        let mut out = Vec::new();
        for prereq in node.prerequisites {
            if !self.is_complete(*prereq) {
                out.push(TechRequirement::Prerequisite(*prereq));
            }
        }
        if self.era(ctx) < node.era_gate {
            out.push(TechRequirement::EraGate(node.era_gate));
        }
        let inst = node.institutions;
        if ctx.schools < inst.schools {
            out.push(TechRequirement::Schools(inst.schools));
        }
        if ctx.universities < inst.universities {
            out.push(TechRequirement::Universities(inst.universities));
        }
        if ctx.workshops < inst.workshops {
            out.push(TechRequirement::Workshops(inst.workshops));
        }
        if ctx.clinics < inst.clinics {
            out.push(TechRequirement::Clinics(inst.clinics));
        }
        if ctx.launchpads < inst.launchpads {
            out.push(TechRequirement::Launchpads(inst.launchpads));
        }
        if ctx.population < inst.population {
            out.push(TechRequirement::Population(inst.population));
        }
        if ctx.literacy + 1e-4 < node.literacy {
            out.push(TechRequirement::Literacy(node.literacy));
        }
        if ctx.materials + 1e-4 < node.materials {
            out.push(TechRequirement::Materials(node.materials));
        }
        if ctx.industry_score + 1e-4 < node.industry.min_score {
            out.push(TechRequirement::IndustrialBase(node.industry.min_score));
        }
        if node.industry.fuel && !self.is_complete(TechId::FuelIndustry) {
            out.push(TechRequirement::FuelIndustry);
        }
        if node.industry.engine && !self.is_complete(TechId::EngineIndustry) {
            out.push(TechRequirement::EngineIndustry);
        }
        if node.industry.airframe && !self.is_complete(TechId::AirframeIndustry) {
            out.push(TechRequirement::AirframeIndustry);
        }
        out
    }

    pub fn can_complete(&self, id: TechId, ctx: &TechContext) -> bool {
        !self.is_complete(id) && self.missing(id, ctx).is_empty()
    }

    /// The player's current research order, if any. A completed node is never
    /// reported as an active target.
    pub fn research_target(&self) -> Option<TechId> {
        self.target.filter(|id| !self.is_complete(*id))
    }

    /// Clear the player order so the simulation returns to automatic selection.
    pub fn clear_research_target(&mut self) {
        self.target = None;
    }

    /// True when a node may be chosen as a player target: it is incomplete,
    /// every prerequisite is complete, and the settlement's current era
    /// satisfies the node's era gate. Missing schools, laboratories, materials
    /// or literacy do not block *choosing* a target; they only hold progress
    /// until the village catches up, exactly as they do for automatic research.
    pub fn can_target(&self, id: TechId, ctx: &TechContext) -> bool {
        !self.is_complete(id) && self.prerequisites_met(id) && self.era_gate_met(id, ctx)
    }

    /// Give the leading/selected tribe a research priority. This is the only
    /// way a player can steer the DAG; it refuses anything whose DAG
    /// prerequisites or era gate are unmet, so a click can never jump the
    /// queue or grant a technology.
    pub fn set_research_target(
        &mut self,
        id: TechId,
        ctx: &TechContext,
    ) -> Result<(), ResearchTargetError> {
        if self.is_complete(id) {
            return Err(ResearchTargetError::AlreadyComplete(id));
        }
        if !self.can_target(id, ctx) {
            let missing: Vec<TechRequirement> = self
                .missing(id, ctx)
                .into_iter()
                .filter(|req| {
                    matches!(
                        req,
                        TechRequirement::Prerequisite(_) | TechRequirement::EraGate(_)
                    )
                })
                .collect();
            return Err(ResearchTargetError::Blocked { id, missing });
        }
        self.target = Some(id);
        Ok(())
    }

    /// Next programme to work on. A valid player target always wins. Otherwise
    /// prefer a node whose full requirements are already met; then continue an
    /// existing project, and only then start a blocked node. This lets a
    /// village that has not built its school still research metallurgy, while
    /// Writing remains visibly blocked until the school exists.
    pub fn next_research(&self, ctx: &TechContext) -> Option<TechId> {
        if let Some(target) = self.research_target() {
            if self.prerequisites_met(target) && self.era_gate_met(target, ctx) {
                return Some(target);
            }
        }
        let available: Vec<TechId> = TechId::ALL
            .into_iter()
            .filter(|id| {
                !self.is_complete(*id)
                    && self.prerequisites_met(*id)
                    && self.era_gate_met(*id, ctx)
            })
            .collect();
        available
            .iter()
            .copied()
            .find(|id| self.missing(*id, ctx).is_empty())
            .or_else(|| {
                available
                    .iter()
                    .copied()
                    .find(|id| self.progress(*id) > 0.0)
            })
            .or_else(|| available.first().copied())
    }

    /// The programme currently closest to completion, for UI display. A valid
    /// player target is always reported first so the interface reflects the
    /// order the player actually gave.
    pub fn active_research(&self, ctx: &TechContext) -> Option<TechId> {
        if let Some(target) = self.research_target() {
            if self.prerequisites_met(target) && self.era_gate_met(target, ctx) {
                return Some(target);
            }
        }
        TechId::ALL
            .into_iter()
            .filter(|id| {
                !self.is_complete(*id)
                    && self.prerequisites_met(*id)
                    && self.era_gate_met(*id, ctx)
            })
            .max_by(|a, b| {
                self.progress_fraction(*a)
                    .total_cmp(&self.progress_fraction(*b))
                    .then_with(|| b.cmp(a))
            })
            .or_else(|| self.next_research(ctx))
    }

    /// Add research points. Completion requires every institutional, material,
    /// literacy and industrial requirement to be satisfied *now*. If the
    /// requirements fail, progress is capped at the node cost and the
    /// programme waits.
    pub fn add_research(
        &mut self,
        id: TechId,
        points: f32,
        ctx: &TechContext,
    ) -> Option<TechId> {
        if self.is_complete(id)
            || !self.prerequisites_met(id)
            || !self.era_gate_met(id, ctx)
        {
            return None;
        }
        let node = id.node();
        if points.is_finite() {
            let slot = &mut self.progress[id.index()];
            *slot = (*slot + points.max(0.0)).min(node.cost.max(0.0));
        }
        if self.progress[id.index()] + 1e-4 >= node.cost && self.missing(id, ctx).is_empty() {
            self.completed |= id.bit();
            if self.target == Some(id) {
                self.target = None;
            }
            Some(id)
        } else {
            None
        }
    }

    /// Knowledge diffusion (teachers, caravans, copied books). It can never
    /// complete a node and it refuses nodes whose prerequisites or era gate are
    /// absent. A receiver must also already have the schools, laboratories,
    /// workshops, literacy, materials and industrial base the programme needs;
    /// knowledge cannot be absorbed by a village that lacks the institutions to
    /// understand it. The cap keeps a single caravan or teacher from carrying a
    /// village through a meaningful part of a research programme.
    pub fn diffuse(&mut self, id: TechId, amount: f32, ctx: &TechContext) -> bool {
        if self.is_complete(id)
            || !self.prerequisites_met(id)
            || !self.era_gate_met(id, ctx)
            || !amount.is_finite()
            || amount <= 0.0
            || !self.missing(id, ctx).is_empty()
        {
            return false;
        }
        let node = id.node();
        let slot = &mut self.progress[id.index()];
        let before = *slot;
        // Diffusion can fill at most a fifth of a programme on its own, and it
        // must never erase progress already earned by local research.
        let limit = (node.cost * 0.20).max(before).min(node.cost);
        *slot = (*slot + amount).min(limit);
        *slot > before
    }

    /// Era derived from completed technology plus the real institutions that
    /// exist. Every band has a technological anchor and an institutional check;
    /// no bit in a caravan mask can raise it.
    pub fn era(&self, ctx: &TechContext) -> TechEra {
        let has_school = ctx.schools > 0;
        let has_university = ctx.universities > 0;
        if self.is_complete(TechId::Rocketry)
            && self.is_complete(TechId::Aerospace)
            && self.is_complete(TechId::Computing)
            && ctx.launchpads > 0
            && has_university
            && ctx.workshops >= 2
        {
            TechEra::Aerospace
        } else if self.is_complete(TechId::Computing)
            && self.is_complete(TechId::Electricity)
            && self.is_complete(TechId::Mathematics)
            && has_university
        {
            TechEra::Computing
        } else if self.is_complete(TechId::Engineering)
            && self.is_complete(TechId::Physics)
            && self.is_complete(TechId::Universities)
            && has_university
            && ctx.workshops > 0
        {
            TechEra::Engineering
        } else if self.is_complete(TechId::Writing)
            && self.is_complete(TechId::Mathematics)
            && has_school
        {
            TechEra::WritingAndSchools
        } else if self.is_complete(TechId::Metallurgy)
            && self.is_complete(TechId::Masonry)
            && ctx.workshops > 0
        {
            TechEra::Metallurgy
        } else if self.is_complete(TechId::Herbalism) && ctx.clinics > 0 {
            TechEra::Medicine
        } else if self.is_complete(TechId::Agriculture) {
            TechEra::Agriculture
        } else {
            TechEra::StoneAndFire
        }
    }

    /// Final launch gate. Rocketry alone is not enough: the aerospace programme
    /// and its operational launch infrastructure must also exist.
    pub fn permits_launch(&self, ctx: &TechContext) -> bool {
        self.is_complete(TechId::Rocketry)
            && self.is_complete(TechId::Aerospace)
            && self.is_complete(TechId::LaunchInfrastructure)
            && ctx.launchpads > 0
            && ctx.universities >= 1
            && ctx.workshops >= 2
    }

    /// Scenario support only: tests explicitly install a completed DAG to
    /// exercise the space layer without waiting centuries. Normal simulation
    /// code never calls this.
    #[cfg(test)]
    pub fn complete_all_for_scripted_scenario(&mut self) {
        for id in TechId::ALL {
            self.completed |= id.bit();
        }
    }
}

const PREREQ_NONE: &[TechId] = &[];
const PREREQ_TOOLS: &[TechId] = &[TechId::Tools];
const PREREQ_FIRE_TOOLS: &[TechId] = &[TechId::Fire, TechId::Tools];
const PREREQ_AGRI: &[TechId] = &[TechId::Agriculture];
const PREREQ_SCHOOL_MASONRY: &[TechId] = &[TechId::Schooling, TechId::Masonry];
const PREREQ_WRITING: &[TechId] = &[TechId::Writing];
const PREREQ_WRITING_MATH_MASONRY: &[TechId] =
    &[TechId::Writing, TechId::Mathematics, TechId::Masonry];
const PREREQ_MATH_UNIVERSITIES: &[TechId] = &[TechId::Mathematics, TechId::Universities];
const PREREQ_PHYSICS_METALLURGY: &[TechId] = &[TechId::Physics, TechId::Metallurgy];
const PREREQ_PHYSICS_MATH_METALLURGY: &[TechId] =
    &[TechId::Physics, TechId::Mathematics, TechId::Metallurgy];
const PREREQ_ENGINEERING_PHYSICS: &[TechId] = &[TechId::Engineering, TechId::Physics];
const PREREQ_ELECTRICITY_MATH_UNIVERSITIES: &[TechId] =
    &[TechId::Electricity, TechId::Mathematics, TechId::Universities];
const PREREQ_CHEM_ENGINEERING: &[TechId] = &[TechId::Chemistry, TechId::Engineering];
const PREREQ_ENGINEERING_METALLURGY: &[TechId] =
    &[TechId::Engineering, TechId::Metallurgy];
const PREREQ_ENGINEERING_ELECTRICITY_AIRFRAME: &[TechId] = &[
    TechId::Engineering,
    TechId::Electricity,
    TechId::AirframeIndustry,
];
const PREREQ_ROCKETRY: &[TechId] = &[
    TechId::Writing,
    TechId::Mathematics,
    TechId::Physics,
    TechId::Chemistry,
    TechId::Metallurgy,
    TechId::Engineering,
    TechId::Electricity,
    TechId::Computing,
    TechId::Universities,
    TechId::FuelIndustry,
    TechId::EngineIndustry,
    TechId::AirframeIndustry,
    TechId::LaunchInfrastructure,
];
const PREREQ_AEROSPACE: &[TechId] = &[
    TechId::Rocketry,
    TechId::Computing,
    TechId::LaunchInfrastructure,
];

const UNLOCKS_FIRE: &[&str] = &["hearth", "warmth", "cooking"];
const UNLOCKS_TOOLS: &[&str] = &["flint tools", "tool-assisted gathering"];
const UNLOCKS_SHELTER: &[&str] = &["shelter construction"];
const UNLOCKS_AGRI: &[&str] = &["farm plots", "stored food"];
const UNLOCKS_HERB: &[&str] = &["clinics", "herbal medicine"];
const UNLOCKS_MASONRY: &[&str] = &["workshops", "masonry homes", "estate upgrades"];
const UNLOCKS_SCHOOLING: &[&str] = &["academies", "formal schooling"];
const UNLOCKS_WRITING: &[&str] = &["written records", "libraries"];
const UNLOCKS_MATH: &[&str] = &["accounting", "geometry", "estate architecture"];
const UNLOCKS_METALLURGY: &[&str] = &["metalworking", "better tools"];
const UNLOCKS_UNIVERSITIES: &[&str] = &["research laboratories"];
const UNLOCKS_PHYSICS: &[&str] = &["mechanics", "thermodynamics"];
const UNLOCKS_CHEMISTRY: &[&str] = &["propellants", "materials science"];
const UNLOCKS_ENGINEERING: &[&str] = &["precision engineering", "industrial planning"];
const UNLOCKS_ELECTRICITY: &[&str] = &["generators", "electric labs"];
const UNLOCKS_COMPUTING: &[&str] = &["electronic computation"];
const UNLOCKS_FUEL: &[&str] = &["rocket fuel industry"];
const UNLOCKS_ENGINE: &[&str] = &["rocket engine industry"];
const UNLOCKS_AIRFRAME: &[&str] = &["airframe industry"];
const UNLOCKS_LAUNCH: &[&str] = &["orbital launchpads"];
const UNLOCKS_ROCKETRY: &[&str] = &["rocket vehicles", "suborbital tests"];
const UNLOCKS_AEROSPACE: &[&str] = &["crewed orbital launches", "lunar and planetary missions"];

/// The authoritative technology table. The order matches `TechId::ALL` and is
/// checked by a unit test.
pub const NODES: [TechNode; TechId::COUNT] = [
    TechNode {
        id: TechId::Fire,
        name: "Fire",
        description: "Controlled fire for warmth, cooking and protection.",
        prerequisites: PREREQ_NONE,
        cost: 15.0,
        materials: 0.0,
        literacy: 0.0,
        institutions: InstitutionRequirement::NONE,
        industry: IndustryRequirement::NONE,
        era_gate: TechEra::StoneAndFire,
        unlocks: UNLOCKS_FIRE,
    },
    TechNode {
        id: TechId::Tools,
        name: "Flint Tools",
        description: "Shaped stone, bone and wood tools.",
        prerequisites: PREREQ_NONE,
        cost: 15.0,
        materials: 0.0,
        literacy: 0.0,
        institutions: InstitutionRequirement::NONE,
        industry: IndustryRequirement::NONE,
        era_gate: TechEra::StoneAndFire,
        unlocks: UNLOCKS_TOOLS,
    },
    TechNode {
        id: TechId::Shelter,
        name: "Shelter Craft",
        description: "Weatherproof huts and communal shelter.",
        prerequisites: PREREQ_TOOLS,
        cost: 20.0,
        materials: 0.0,
        literacy: 0.0,
        institutions: InstitutionRequirement::NONE,
        industry: IndustryRequirement::NONE,
        era_gate: TechEra::StoneAndFire,
        unlocks: UNLOCKS_SHELTER,
    },
    TechNode {
        id: TechId::Agriculture,
        name: "Agriculture",
        description: "Deliberate cultivation and stored harvests.",
        prerequisites: PREREQ_FIRE_TOOLS,
        cost: 40.0,
        materials: 0.0,
        literacy: 0.0,
        institutions: InstitutionRequirement::NONE,
        industry: IndustryRequirement::NONE,
        era_gate: TechEra::StoneAndFire,
        unlocks: UNLOCKS_AGRI,
    },
    TechNode {
        id: TechId::Herbalism,
        name: "Herbal Medicine",
        description: "Observation and preparation of healing plants.",
        prerequisites: &[TechId::Fire],
        cost: 30.0,
        materials: 0.0,
        literacy: 0.0,
        institutions: InstitutionRequirement::NONE,
        industry: IndustryRequirement::NONE,
        era_gate: TechEra::StoneAndFire,
        unlocks: UNLOCKS_HERB,
    },
    TechNode {
        id: TechId::Masonry,
        name: "Masonry",
        description: "Cut stone, mortar and durable public works.",
        prerequisites: PREREQ_AGRI,
        cost: 55.0,
        materials: 8.0,
        literacy: 0.02,
        institutions: InstitutionRequirement::NONE,
        industry: IndustryRequirement::NONE,
        era_gate: TechEra::Agriculture,
        unlocks: UNLOCKS_MASONRY,
    },
    TechNode {
        id: TechId::Schooling,
        name: "Formal Schooling",
        description: "A permanent teaching institution that preserves oral knowledge.",
        prerequisites: PREREQ_AGRI,
        cost: 60.0,
        materials: 10.0,
        literacy: 0.02,
        institutions: InstitutionRequirement::NONE,
        industry: IndustryRequirement::NONE,
        era_gate: TechEra::Agriculture,
        unlocks: UNLOCKS_SCHOOLING,
    },
    TechNode {
        id: TechId::Writing,
        name: "Writing",
        description: "A durable script, scribes and the first archives.",
        prerequisites: PREREQ_SCHOOL_MASONRY,
        cost: 90.0,
        materials: 12.0,
        literacy: 0.10,
        institutions: InstitutionRequirement {
            schools: 1,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement::NONE,
        era_gate: TechEra::Agriculture,
        unlocks: UNLOCKS_WRITING,
    },
    TechNode {
        id: TechId::Mathematics,
        name: "Mathematics",
        description: "Number, measurement, geometry and proof.",
        prerequisites: PREREQ_WRITING,
        cost: 110.0,
        materials: 10.0,
        literacy: 0.18,
        institutions: InstitutionRequirement {
            schools: 1,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement::NONE,
        era_gate: TechEra::Agriculture,
        unlocks: UNLOCKS_MATH,
    },
    TechNode {
        id: TechId::Metallurgy,
        name: "Metallurgy",
        description: "Smelting, alloys and metal tools in a real workshop.",
        prerequisites: &[TechId::Masonry, TechId::Fire],
        cost: 140.0,
        materials: 18.0,
        literacy: 0.05,
        institutions: InstitutionRequirement {
            workshops: 1,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement {
            min_score: 4.0,
            ..IndustryRequirement::NONE
        },
        era_gate: TechEra::Agriculture,
        unlocks: UNLOCKS_METALLURGY,
    },
    TechNode {
        id: TechId::Universities,
        name: "Universities & Laboratories",
        description: "Specialised research institutions beyond primary schools.",
        prerequisites: PREREQ_WRITING_MATH_MASONRY,
        cost: 180.0,
        materials: 25.0,
        literacy: 0.25,
        institutions: InstitutionRequirement {
            schools: 1,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement {
            min_score: 4.0,
            ..IndustryRequirement::NONE
        },
        era_gate: TechEra::WritingAndSchools,
        unlocks: UNLOCKS_UNIVERSITIES,
    },
    TechNode {
        id: TechId::Physics,
        name: "Physics",
        description: "Mechanics, heat, optics and a predictive physical model.",
        prerequisites: PREREQ_MATH_UNIVERSITIES,
        cost: 220.0,
        materials: 30.0,
        literacy: 0.35,
        institutions: InstitutionRequirement {
            universities: 1,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement {
            min_score: 6.0,
            ..IndustryRequirement::NONE
        },
        era_gate: TechEra::WritingAndSchools,
        unlocks: UNLOCKS_PHYSICS,
    },
    TechNode {
        id: TechId::Chemistry,
        name: "Chemistry",
        description: "Elements, reactions, refined chemicals and propellants.",
        prerequisites: PREREQ_PHYSICS_METALLURGY,
        cost: 240.0,
        materials: 35.0,
        literacy: 0.35,
        institutions: InstitutionRequirement {
            universities: 1,
            workshops: 1,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement {
            min_score: 10.0,
            ..IndustryRequirement::NONE
        },
        era_gate: TechEra::Metallurgy,
        unlocks: UNLOCKS_CHEMISTRY,
    },
    TechNode {
        id: TechId::Engineering,
        name: "Engineering",
        description: "Precision design, tolerances and large-project planning.",
        prerequisites: PREREQ_PHYSICS_MATH_METALLURGY,
        cost: 260.0,
        materials: 40.0,
        literacy: 0.30,
        institutions: InstitutionRequirement {
            workshops: 2,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement {
            min_score: 10.0,
            ..IndustryRequirement::NONE
        },
        era_gate: TechEra::Metallurgy,
        unlocks: UNLOCKS_ENGINEERING,
    },
    TechNode {
        id: TechId::Electricity,
        name: "Electricity",
        description: "Generators, grids and powered instruments.",
        prerequisites: PREREQ_ENGINEERING_PHYSICS,
        cost: 320.0,
        materials: 45.0,
        literacy: 0.40,
        institutions: InstitutionRequirement {
            universities: 1,
            workshops: 2,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement {
            min_score: 15.0,
            ..IndustryRequirement::NONE
        },
        era_gate: TechEra::Engineering,
        unlocks: UNLOCKS_ELECTRICITY,
    },
    TechNode {
        id: TechId::Computing,
        name: "Computing",
        description: "Electronic computation, control systems and numerical simulation.",
        prerequisites: PREREQ_ELECTRICITY_MATH_UNIVERSITIES,
        cost: 420.0,
        materials: 60.0,
        literacy: 0.50,
        institutions: InstitutionRequirement {
            schools: 1,
            universities: 2,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement {
            min_score: 22.0,
            ..IndustryRequirement::NONE
        },
        era_gate: TechEra::Engineering,
        unlocks: UNLOCKS_COMPUTING,
    },
    TechNode {
        id: TechId::FuelIndustry,
        name: "Fuel Industry",
        description: "Industrial propellant synthesis, storage and handling.",
        prerequisites: PREREQ_CHEM_ENGINEERING,
        cost: 360.0,
        materials: 60.0,
        literacy: 0.40,
        institutions: InstitutionRequirement {
            universities: 1,
            workshops: 2,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement {
            min_score: 20.0,
            ..IndustryRequirement::NONE
        },
        era_gate: TechEra::Engineering,
        unlocks: UNLOCKS_FUEL,
    },
    TechNode {
        id: TechId::EngineIndustry,
        name: "Engine Industry",
        description: "Precision combustion chambers, nozzles and turbopumps.",
        prerequisites: PREREQ_ENGINEERING_METALLURGY,
        cost: 340.0,
        materials: 55.0,
        literacy: 0.35,
        institutions: InstitutionRequirement {
            universities: 1,
            workshops: 2,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement {
            min_score: 18.0,
            ..IndustryRequirement::NONE
        },
        era_gate: TechEra::Engineering,
        unlocks: UNLOCKS_ENGINE,
    },
    TechNode {
        id: TechId::AirframeIndustry,
        name: "Airframe Industry",
        description: "Lightweight structures, tankage and vehicle integration.",
        prerequisites: PREREQ_ENGINEERING_METALLURGY,
        cost: 340.0,
        materials: 50.0,
        literacy: 0.30,
        institutions: InstitutionRequirement {
            workshops: 2,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement {
            min_score: 18.0,
            ..IndustryRequirement::NONE
        },
        era_gate: TechEra::Engineering,
        unlocks: UNLOCKS_AIRFRAME,
    },
    TechNode {
        id: TechId::LaunchInfrastructure,
        name: "Launch Infrastructure",
        description: "Proven launch pads, assembly halls, tracking and range safety.",
        prerequisites: PREREQ_ENGINEERING_ELECTRICITY_AIRFRAME,
        cost: 480.0,
        materials: 70.0,
        literacy: 0.40,
        institutions: InstitutionRequirement {
            universities: 1,
            workshops: 2,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement {
            min_score: 25.0,
            ..IndustryRequirement::NONE
        },
        era_gate: TechEra::Engineering,
        unlocks: UNLOCKS_LAUNCH,
    },
    TechNode {
        id: TechId::Rocketry,
        name: "Rocketry",
        description: "A complete launch vehicle programme built on the full knowledge and industrial chain.",
        prerequisites: PREREQ_ROCKETRY,
        cost: 900.0,
        materials: 120.0,
        literacy: 0.55,
        // Deliberately no `launchpads` building requirement. The rocket
        // programme is the *knowledge* that makes launch-site construction
        // possible; requiring an operational pad here would close a cycle
        // (Rocketry -> pad -> Rocketry). Launch Infrastructure is the acyclic
        // technology gate, while the operational pad is required later by
        // Aerospace and by `launch_ready()`.
        institutions: InstitutionRequirement {
            schools: 1,
            universities: 2,
            workshops: 3,
            launchpads: 0,
            population: 20,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement {
            min_score: 35.0,
            fuel: true,
            engine: true,
            airframe: true,
        },
        era_gate: TechEra::Computing,
        unlocks: UNLOCKS_ROCKETRY,
    },
    TechNode {
        id: TechId::Aerospace,
        name: "Aerospace",
        description: "Operational orbital launch, life support and interplanetary mission planning.",
        prerequisites: PREREQ_AEROSPACE,
        cost: 1200.0,
        materials: 160.0,
        literacy: 0.60,
        institutions: InstitutionRequirement {
            schools: 1,
            universities: 2,
            workshops: 3,
            launchpads: 1,
            population: 24,
            ..InstitutionRequirement::NONE
        },
        industry: IndustryRequirement {
            min_score: 45.0,
            fuel: true,
            engine: true,
            airframe: true,
        },
        era_gate: TechEra::Computing,
        unlocks: UNLOCKS_AEROSPACE,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    fn full_context() -> TechContext {
        TechContext {
            population: 80,
            schools: 2,
            universities: 3,
            workshops: 4,
            clinics: 1,
            farms: 3,
            launchpads: 1,
            literacy: 0.9,
            materials: 5000.0,
            goods: 2000.0,
            industry_score: 200.0,
        }
    }

    #[test]
    fn node_table_is_topological_and_complete() {
        assert_eq!(NODES.len(), TechId::COUNT);
        for (i, id) in TechId::ALL.into_iter().enumerate() {
            assert_eq!(id.index(), i);
            assert_eq!(NODES[i].id, id);
            for prereq in NODES[i].prerequisites {
                assert!(
                    prereq.index() < i,
                    "{} lists non-topological prerequisite {}",
                    id.name(),
                    prereq.name()
                );
            }
        }
    }

    #[test]
    fn rocketry_is_gated_by_launch_infrastructure_not_a_building_cycle() {
        // Launchpad construction requires both Launch Infrastructure and
        // Rocketry. Rocketry therefore must not require an operational pad:
        // that would close the cycle Rocketry -> pad -> Rocketry. Launch
        // Infrastructure is the acyclic technology gate; the physical pad is
        // required later by Aerospace and by `launch_ready()`.
        assert!(TechId::Rocketry
            .node()
            .prerequisites
            .contains(&TechId::LaunchInfrastructure));
        assert_eq!(
            TechId::Rocketry.node().institutions.launchpads,
            0,
            "Rocketry must not require an operational launchpad (building/tech cycle)"
        );
        assert!(
            !TechId::LaunchInfrastructure
                .node()
                .prerequisites
                .contains(&TechId::Rocketry),
            "Launch Infrastructure must not depend on Rocketry"
        );
        assert!(TechId::Aerospace
            .node()
            .prerequisites
            .contains(&TechId::Rocketry));
    }

    #[test]
    fn full_research_chain_reaches_aerospace_era() {
        let ctx = full_context();
        let mut tech = TechState::new();
        for id in TechId::ALL {
            let completed = tech.add_research(id, 1_000_000.0, &ctx);
            assert!(
                completed.is_some() || tech.is_complete(id),
                "research chain stalled at {}: {:?}",
                id.name(),
                tech.missing(id, &ctx)
            );
        }
        assert!(tech.is_complete(TechId::Rocketry));
        assert!(tech.is_complete(TechId::Aerospace));
        assert_eq!(tech.era(&ctx), TechEra::Aerospace);
        assert_eq!(tech.completed_count(), TechId::COUNT);
    }

    #[test]
    fn no_rocket_before_the_full_chain() {
        let ctx = full_context();
        let mut tech = TechState::new();
        for id in TechId::ALL {
            if id != TechId::Rocketry && id != TechId::Aerospace {
                tech.add_research(id, 1_000_000.0, &ctx);
            }
        }
        assert!(tech.is_complete(TechId::LaunchInfrastructure));
        assert!(tech.is_complete(TechId::FuelIndustry));
        assert!(!tech.is_complete(TechId::Rocketry));
        assert!(!tech.permits_launch(&ctx));

        // Even if raw caravan-style knowledge is present, Rocketry is not a
        // completed programme until the launch vehicle itself is researched.
        assert!(!tech.is_complete(TechId::Rocketry));
        assert!(!tech.permits_launch(&ctx));
    }

    #[test]
    fn missing_school_blocks_writing() {
        let prereq_ctx = TechContext {
            schools: 0,
            industry_score: 4.0,
            ..full_context()
        };
        let mut tech = TechState::new();
        for id in TechId::ALL {
            if id.index() < TechId::Writing.index() {
                tech.add_research(id, 1_000_000.0, &prereq_ctx);
            }
        }
        assert!(tech.is_complete(TechId::Schooling));
        assert!(tech.is_complete(TechId::Masonry));
        assert!(tech
            .missing(TechId::Writing, &prereq_ctx)
            .contains(&TechRequirement::Schools(1)));

        let completed = tech.add_research(TechId::Writing, 1_000_000.0, &prereq_ctx);
        assert!(completed.is_none(), "writing completed without a school");
        assert!(!tech.is_complete(TechId::Writing));

        let school_ctx = TechContext {
            schools: 1,
            ..prereq_ctx
        };
        let completed = tech.add_research(TechId::Writing, 1_000_000.0, &school_ctx);
        assert_eq!(completed, Some(TechId::Writing));
    }

    #[test]
    fn missing_industry_blocks_rocketry() {
        let ctx = full_context();
        let mut tech = TechState::new();
        for id in TechId::ALL {
            if id != TechId::Rocketry && id != TechId::Aerospace {
                tech.add_research(id, 1_000_000.0, &ctx);
            }
        }
        let no_industry = TechContext {
            population: 80,
            schools: 2,
            universities: 2,
            workshops: 0,
            clinics: 1,
            farms: 3,
            launchpads: 1,
            literacy: 0.9,
            materials: 5000.0,
            goods: 2000.0,
            industry_score: 0.0,
        };
        assert!(tech
            .missing(TechId::Rocketry, &no_industry)
            .iter()
            .any(|r| matches!(r, TechRequirement::IndustrialBase(_))
                || matches!(r, TechRequirement::Workshops(_))));
        assert_eq!(
            tech.add_research(TechId::Rocketry, 1_000_000.0, &no_industry),
            None
        );
        assert!(!tech.is_complete(TechId::Rocketry));
        assert!(!tech.permits_launch(&no_industry));

        let with_industry = TechContext {
            workshops: 4,
            industry_score: 200.0,
            ..no_industry
        };
        assert_eq!(
            tech.add_research(TechId::Rocketry, 1_000_000.0, &with_industry),
            Some(TechId::Rocketry)
        );
        // Rocketry is not yet an operational aerospace programme.
        assert!(!tech.permits_launch(&with_industry));
        assert_eq!(
            tech.add_research(TechId::Aerospace, 1_000_000.0, &with_industry),
            Some(TechId::Aerospace)
        );
        assert!(tech.permits_launch(&with_industry));
    }

    #[test]
    fn era_is_derived_from_tech_and_institutions() {
        let ctx = full_context();
        let mut tech = TechState::new();
        for id in TechId::ALL {
            tech.add_research(id, 1_000_000.0, &ctx);
        }
        assert_eq!(tech.era(&ctx), TechEra::Aerospace);

        // The completed bits alone are not an era. Without schools, labs,
        // workshops or a launchpad the village falls back to Agriculture.
        let bare = TechContext {
            population: 80,
            materials: 5000.0,
            literacy: 0.9,
            ..TechContext::default()
        };
        assert_eq!(tech.era(&bare), TechEra::Agriculture);
        assert!(!tech.permits_launch(&bare));
    }

    #[test]
    fn blocked_writing_does_not_block_independent_industry() {
        let ctx = TechContext {
            schools: 0,
            workshops: 1,
            literacy: 0.5,
            materials: 5000.0,
            industry_score: 10.0,
            ..full_context()
        };
        let mut tech = TechState::new();
        for id in TechId::ALL {
            if id.index() < TechId::Writing.index() {
                tech.add_research(id, 1_000_000.0, &ctx);
            }
        }
        assert!(tech.is_complete(TechId::Schooling));
        assert!(!tech.is_complete(TechId::Writing));
        let next = tech.next_research(&ctx).expect("another branch is possible");
        assert_eq!(next, TechId::Metallurgy);
    }

    #[test]
    fn diffusion_cannot_bypass_prerequisites() {
        let ctx = full_context();
        let mut tech = TechState::new();
        tech.add_research(TechId::Fire, 1_000_000.0, &ctx);
        tech.add_research(TechId::Tools, 1_000_000.0, &ctx);
        tech.add_research(TechId::Agriculture, 1_000_000.0, &ctx);
        assert!(tech.is_complete(TechId::Agriculture));

        // A caravan "teaching Rocketry" cannot skip the DAG or complete it.
        assert!(!tech.diffuse(TechId::Rocketry, 1_000_000.0, &ctx));
        assert!(!tech.is_complete(TechId::Rocketry));
        assert_eq!(tech.progress(TechId::Rocketry), 0.0);

        // Even an available node receives only capped progress, never a
        // complete technology.
        assert!(tech.diffuse(TechId::Schooling, 1_000_000.0, &ctx));
        assert!(!tech.is_complete(TechId::Schooling));
        assert!(tech.progress(TechId::Schooling) <= TechId::Schooling.node().cost * 0.5 + 1e-4);
    }

    #[test]
    fn high_speed_research_is_bounded() {
        let ctx = full_context();
        let mut tech = TechState::new();
        for _ in 0..10_000 {
            if let Some(next) = tech.next_research(&ctx) {
                tech.add_research(next, f32::INFINITY, &ctx);
                tech.add_research(next, f32::NAN, &ctx);
            }
        }
        assert!(tech.progress(TechId::Aerospace).is_finite());
        assert!(tech.completed_count() <= TechId::COUNT);
        assert!(tech.era(&ctx) <= TechEra::Aerospace);
    }

    #[test]
    fn player_target_steers_research_and_clears_on_completion() {
        let ctx = full_context();
        let mut tech = TechState::new();
        for id in [TechId::Fire, TechId::Tools, TechId::Agriculture] {
            tech.add_research(id, 1_000_000.0, &ctx);
        }

        // A far-future node is refused; the DAG is not a shortcut menu.
        match tech.set_research_target(TechId::Rocketry, &ctx) {
            Err(ResearchTargetError::Blocked { missing, .. }) => {
                assert!(missing
                    .iter()
                    .any(|r| matches!(r, TechRequirement::Prerequisite(_))));
            }
            other => panic!("Rocketry should be blocked, got {other:?}"),
        }
        assert_eq!(tech.research_target(), None);

        // An available branch can be prioritised even though automatic
        // selection would otherwise pick the first ready node.
        tech.set_research_target(TechId::Schooling, &ctx)
            .expect("Schooling is available");
        assert_eq!(tech.research_target(), Some(TechId::Schooling));
        assert_eq!(tech.next_research(&ctx), Some(TechId::Schooling));
        assert_eq!(tech.active_research(&ctx), Some(TechId::Schooling));

        assert_eq!(
            tech.add_research(TechId::Schooling, 1_000_000.0, &ctx),
            Some(TechId::Schooling)
        );
        assert_eq!(tech.research_target(), None);
        // Automatic selection resumes for the next node.
        assert!(tech.next_research(&ctx).is_some());
    }

    #[test]
    fn target_refuses_unmet_era_gate_and_completed_nodes() {
        // Writing + Mathematics need an operational school to lift the era.
        let ctx = TechContext {
            schools: 0,
            ..full_context()
        };
        let mut tech = TechState::from_parts(
            TechId::Fire.bit()
                | TechId::Tools.bit()
                | TechId::Agriculture.bit()
                | TechId::Masonry.bit()
                | TechId::Schooling.bit()
                | TechId::Writing.bit()
                | TechId::Mathematics.bit(),
            [0.0; TechId::COUNT],
        );
        // Writing + Mathematics without an operational school stay in the
        // Agriculture era, so Universities' era gate is unmet even though its
        // prerequisites are complete.
        assert_eq!(tech.era(&ctx), TechEra::Agriculture);
        assert!(tech.prerequisites_met(TechId::Universities));
        match tech.set_research_target(TechId::Universities, &ctx) {
            Err(ResearchTargetError::Blocked { missing, .. }) => {
                assert_eq!(missing, vec![TechRequirement::EraGate(TechEra::WritingAndSchools)]);
            }
            other => panic!("Universities should fail its era gate, got {other:?}"),
        }
        assert!(matches!(
            tech.set_research_target(TechId::Writing, &ctx),
            Err(ResearchTargetError::AlreadyComplete(TechId::Writing))
        ));
    }

    #[test]
    fn target_waits_for_missing_institutions_instead_of_bypassing_them() {
        let no_school = TechContext {
            schools: 0,
            ..full_context()
        };
        let mut tech = TechState::new();
        for id in [
            TechId::Fire,
            TechId::Tools,
            TechId::Agriculture,
            TechId::Masonry,
            TechId::Schooling,
        ] {
            tech.add_research(id, 1_000_000.0, &no_school);
        }
        // Prerequisites and era gate are satisfied, but the school is not.
        // The player may still choose Writing as a goal; progress is capped
        // and the node cannot complete until the academy exists.
        tech.set_research_target(TechId::Writing, &no_school)
            .expect("Writing may be targeted while waiting for its school");
        assert_eq!(tech.next_research(&no_school), Some(TechId::Writing));
        assert_eq!(
            tech.add_research(TechId::Writing, 1_000_000.0, &no_school),
            None
        );
        assert!(!tech.is_complete(TechId::Writing));
        assert!(tech.progress(TechId::Writing) <= TechId::Writing.node().cost + 1e-4);
        assert_eq!(tech.research_target(), Some(TechId::Writing));

        let with_school = TechContext {
            schools: 1,
            ..no_school
        };
        assert_eq!(
            tech.add_research(TechId::Writing, 1_000_000.0, &with_school),
            Some(TechId::Writing)
        );
        assert_eq!(tech.research_target(), None);
    }
}
