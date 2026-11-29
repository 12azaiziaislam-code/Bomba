//! Portable minds and cross-world evaluation.
//!
//! A [`crate::mind::MindArtifact`] is already self-describing: it carries its
//! architecture, layer shapes, a *checksummed* weight blob and an interface
//! hash over `(architecture, input, output)`. This module turns that artifact
//! into a **transferable organism** and measures whether the same controller
//! still behaves well when the world changes.
//!
//! ```text
//! LabGenome / LabCore ──► PortableMind ──► file ──► PortableMind ──► LabGenome
//!                              │
//!                              └──► evaluate_suite
//!                                     ├─ baseline   (same world seed)
//!                                     ├─ new seed   (same config, new world)
//!                                     └─ variant    (scarcer food, more hazard)
//! ```
//!
//! # Export / import rules
//!
//! * The artifact is validated before it is written and again after it is
//!   parsed. Nothing with non-finite genes, an invalid shape or a stale
//!   interface hash can enter a runtime.
//! * The interface hash is preserved byte-for-byte. [`PortableMind::load`] (and
//!   [`import_mind`]) take the hash the consumer expects and reject anything
//!   else with [`MindError::Interface`].
//! * The envelope has its own magic, version, bounded source name and FNV-1a
//!   checksum, so a truncated or hand-edited file is a clear format error
//!   rather than a silently different mind.
//!
//! # Evaluation
//!
//! [`evaluate_mind`] drops a bounded clonal cohort of one mind into a
//! [`LabWorld`] and records:
//!
//! * **survival** - fraction of the cohort still alive at the end,
//! * **energy** - mean final energy over the whole cohort, normalised by
//!   [`ENERGY_CAP`] (dead agents contribute zero),
//! * **accuracy** - fraction of eat actions that actually removed food,
//! * **mean_steps** - mean lifetime in ticks (survivors get the full horizon).
//!
//! Actions use the same layout as `lab_core`: `0..=3` move north/south/east/
//! west, `4` eats the current cell. Inference is batched through [`LabGpu`]
//! (CPU reference fallback), so a cohort of identical minds exercises exactly
//! the same path as a heterogeneous population. The heritable `trait.*`
//! metrics written by [`LabGenome::to_mind`] are honoured for speed, sensing
//! radius and metabolism; absent metrics fall back to neutral.
//!
//! [`evaluate_suite`] runs three scenarios and reports the **transfer gap**:
//!
//! ```text
//! score = 0.5 * survival + 0.3 * energy + 0.2 * accuracy        (0..=1)
//! gap   = baseline_score - transfer_score                        (-1..=1)
//! relative_gap = gap / max(baseline_score, 1e-3)                 (-1..=1)
//! ```
//!
//! Positive gaps mean the mind transferred worse. All evaluation loops are
//! bounded by [`MAX_EVAL_AGENTS`], [`MAX_EVAL_TICKS`], [`MAX_WORLD_DIM`] and
//! the aggregate [`MAX_AGENT_TICKS`] budget, and every reported value is finite.

#![allow(dead_code)]

use crate::lab_core::{
    BASE_METABOLISM, EAT_EFFICIENCY, ENERGY_CAP, INITIAL_AGE_SPREAD, MAX_AGE_MIN, MAX_AGE_SPREAD,
    METABOLISM_SPREAD, MOVE_COST, REGROW_DT, SENSORS, START_ENERGY,
};
use crate::lab_genome::{LabGenome, LabTraits, N_TRAITS, TRAIT_NEUTRAL};
use crate::lab_gpu::{LabGpu, LabRoute};
use crate::lab_metrics::N_ACTIONS;
use crate::lab_world::LabWorld;
use crate::mind::{interface_hash_for, MindArtifact, MindError, MindResult, ARCH_MLP, INPUT_CLAMP};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::path::Path;

/// Sensor width consumed by every lab mind.
pub const MIND_SENSORS: usize = SENSORS;
/// Action width consumed by every lab mind (0..=3 move, 4 eat).
pub const MIND_ACTIONS: usize = N_ACTIONS;
/// Maximum clonal cohort size per scenario.
pub const MAX_EVAL_AGENTS: usize = 1_024;
/// Hard horizon cap for one scenario.
pub const MAX_EVAL_TICKS: u32 = 2_048;
/// Aggregate `agents * ticks` budget for one scenario.
pub const MAX_AGENT_TICKS: u64 = 2_000_000;
/// Smallest accepted world edge.
pub const MIN_WORLD_DIM: usize = 8;
/// Largest accepted world edge.
pub const MAX_WORLD_DIM: usize = 512;
/// Largest hazard multiplier accepted by [`EvalConfig::bounded`].
pub const MAX_HAZARD_SCALE: f32 = 8.0;
/// Energy cost per tick of a fully expressed hazard cell.
pub const HAZARD_DAMAGE: f32 = 0.02;
/// Score weight of survival.
pub const SCORE_SURVIVAL: f32 = 0.5;
/// Score weight of normalised final energy.
pub const SCORE_ENERGY: f32 = 0.3;
/// Score weight of eat accuracy.
pub const SCORE_ACCURACY: f32 = 0.2;
/// Denominator floor for relative gaps (keeps the report finite).
pub const MIN_SCORE_DENOM: f32 = 1.0e-3;
/// Default number of clonal agents in a scenario.
pub const DEFAULT_EVAL_AGENTS: usize = 128;
/// Default scenario horizon.
pub const DEFAULT_EVAL_TICKS: u32 = 300;
/// Default world edge.
pub const DEFAULT_WORLD_DIM: usize = 64;
/// Default initial food density (matches `lab_world`).
pub const DEFAULT_FOOD_DENSITY: f32 = 0.35;
/// Default hazard multiplier for the variant scenario.
pub const DEFAULT_VARIANT_HAZARD_SCALE: f32 = 2.5;
/// Default food multiplier for the variant scenario.
pub const DEFAULT_VARIANT_FOOD_SCALE: f32 = 0.6;
/// Salt added to the baseline seed to derive the transfer world seed.
pub const NEW_SEED_SALT: u64 = 0x9e37_79b9_7f4a_7c15;

/// Golden-ratio stride used for deterministic agent placement.
const PLACEMENT_STRIDE: u64 = 0x9e37_79b9_7f4a_7c15;

const TRANSFER_MAGIC: [u8; 4] = *b"GMTF";
/// Version of the portable-mind envelope (independent of the artifact schema).
pub const TRANSFER_VERSION: u16 = 1;
/// Longest accepted provenance string.
pub const MAX_SOURCE_BYTES: usize = 128;
/// Upper bound on the serialised artifact inside the envelope.
pub const MAX_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;

/// Interface hash every lab-ready mind must carry.
pub fn lab_interface_hash() -> u64 {
    interface_hash_for(ARCH_MLP, MIND_SENSORS, MIND_ACTIONS)
}

// ---------------------------------------------------------------------------
// Portable envelope
// ---------------------------------------------------------------------------

/// A validated mind plus provenance, serialisable to a self-checking file.
#[derive(Clone, Debug, PartialEq)]
pub struct PortableMind {
    pub artifact: MindArtifact,
    /// Where the mind came from (`lab_genome`, `lab_core`, a file name, ...).
    /// Metadata only; never interpreted by the runtime.
    pub source: String,
}

impl PortableMind {
    /// Wrap an artifact after validation.
    pub fn new(artifact: MindArtifact, source: impl Into<String>) -> MindResult<Self> {
        let source = source.into();
        if source.len() > MAX_SOURCE_BYTES {
            return Err(MindError::Invalid(format!(
                "provenance string is {} bytes; at most {MAX_SOURCE_BYTES} are allowed",
                source.len()
            )));
        }
        artifact.validate()?;
        Ok(Self { artifact, source })
    }

    /// Export the mind expressed by a [`LabGenome`].
    pub fn from_genome(genome: &LabGenome, source: impl Into<String>) -> MindResult<Self> {
        Self::new(genome.to_mind()?, source)
    }

    /// Export the highest-energy live organism of a [`crate::lab_core::LabCore`].
    pub fn from_core_best(
        core: &crate::lab_core::LabCore,
        source: impl Into<String>,
    ) -> MindResult<Self> {
        let artifact = core
            .best_mind()
            .ok_or_else(|| MindError::Invalid("lab core has no live organisms".to_string()))?;
        Self::new(artifact, source)
    }

    /// Interface hash carried by the artifact.
    pub fn interface_hash(&self) -> u64 {
        self.artifact.interface_hash
    }

    /// Reconstruct a [`LabGenome`] for continued evolution.
    ///
    /// Heritable traits are read from the `trait.*` metrics emitted by
    /// [`LabGenome::to_mind`]; missing values become neutral.
    pub fn into_genome(self) -> MindResult<LabGenome> {
        genome_from_artifact(&self.artifact)
    }

    /// Serialise the envelope.
    pub fn to_bytes(&self) -> MindResult<Vec<u8>> {
        self.artifact.validate()?;
        if self.source.len() > MAX_SOURCE_BYTES {
            return Err(MindError::Invalid(format!(
                "provenance string is {} bytes; at most {MAX_SOURCE_BYTES} are allowed",
                self.source.len()
            )));
        }
        let artifact = self.artifact.to_bytes()?;
        if artifact.len() > MAX_ARTIFACT_BYTES {
            return Err(MindError::Invalid(format!(
                "serialised artifact is {} bytes; at most {MAX_ARTIFACT_BYTES} are allowed",
                artifact.len()
            )));
        }

        let mut out = Vec::with_capacity(4 + 2 + 2 + self.source.len() + 4 + artifact.len() + 8);
        out.extend_from_slice(&TRANSFER_MAGIC);
        out.extend_from_slice(&TRANSFER_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.source.len() as u16).to_le_bytes());
        out.extend_from_slice(self.source.as_bytes());
        out.extend_from_slice(&(artifact.len() as u32).to_le_bytes());
        out.extend_from_slice(&artifact);
        let checksum = fnv1a64(FNV_OFFSET, &out);
        out.extend_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    /// Parse an envelope produced by [`Self::to_bytes`].
    ///
    /// `expected_interface` is the hash the consumer implements. Any other
    /// interface is rejected before evaluation.
    pub fn from_bytes(bytes: &[u8], expected_interface: u64) -> MindResult<Self> {
        if bytes.len() < 4 + 2 + 2 + 4 + 8 {
            return Err(MindError::Format(
                "transfer envelope is truncated".to_string(),
            ));
        }
        if bytes[0..4] != TRANSFER_MAGIC {
            return Err(MindError::Format(
                "missing b\"GMTF\" magic; not a portable mind".to_string(),
            ));
        }
        let payload = &bytes[..bytes.len() - 8];
        let stored = u64::from_le_bytes(bytes[bytes.len() - 8..].try_into().unwrap());
        if fnv1a64(FNV_OFFSET, payload) != stored {
            return Err(MindError::Format(
                "transfer envelope checksum mismatch (corrupt or truncated)".to_string(),
            ));
        }

        let mut at = 4usize;
        let version = read_u16(bytes, &mut at)?;
        if version != TRANSFER_VERSION {
            return Err(MindError::Version {
                found: version,
                expected: TRANSFER_VERSION,
            });
        }
        let source_len = read_u16(bytes, &mut at)? as usize;
        if source_len > MAX_SOURCE_BYTES {
            return Err(MindError::Format(format!(
                "provenance string is {source_len} bytes; at most {MAX_SOURCE_BYTES} are allowed"
            )));
        }
        let source = std::str::from_utf8(read_slice(bytes, &mut at, source_len)?)
            .map_err(|e| MindError::Format(format!("provenance is not UTF-8: {e}")))?
            .to_string();
        let artifact_len = read_u32(bytes, &mut at)? as usize;
        if artifact_len > MAX_ARTIFACT_BYTES {
            return Err(MindError::Format(format!(
                "embedded artifact is {artifact_len} bytes; at most {MAX_ARTIFACT_BYTES} are allowed"
            )));
        }
        let artifact_bytes = read_slice(bytes, &mut at, artifact_len)?;
        if at != bytes.len() - 8 {
            return Err(MindError::Format(format!(
                "{} trailing bytes before the envelope checksum",
                bytes.len() - 8 - at
            )));
        }

        let artifact = MindArtifact::from_bytes(artifact_bytes)?;
        artifact.require_interface(expected_interface)?;
        Self::new(artifact, source)
    }

    /// Write the envelope to `path`.
    pub fn save(&self, path: impl AsRef<Path>) -> MindResult<()> {
        let path = path.as_ref();
        let bytes = self.to_bytes()?;
        std::fs::write(path, bytes)
            .map_err(|e| MindError::Io(format!("writing {}: {e}", path.display())))
    }

    /// Read and validate an envelope from `path`.
    pub fn load(path: impl AsRef<Path>, expected_interface: u64) -> MindResult<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|e| MindError::Io(format!("reading {}: {e}", path.display())))?;
        Self::from_bytes(&bytes, expected_interface)
    }
}

/// Export a genome as a portable file and return its preserved interface hash.
pub fn export_genome(genome: &LabGenome, source: &str, path: impl AsRef<Path>) -> MindResult<u64> {
    let portable = PortableMind::from_genome(genome, source)?;
    portable.save(path)?;
    Ok(portable.interface_hash())
}

/// Export an artifact as a portable file and return its preserved interface
/// hash.
pub fn export_mind(
    artifact: &MindArtifact,
    source: &str,
    path: impl AsRef<Path>,
) -> MindResult<u64> {
    let portable = PortableMind::new(artifact.clone(), source)?;
    portable.save(path)?;
    Ok(portable.interface_hash())
}

/// Import an artifact for a consumer expecting `expected_interface`.
pub fn import_mind(path: impl AsRef<Path>, expected_interface: u64) -> MindResult<MindArtifact> {
    Ok(PortableMind::load(path, expected_interface)?.artifact)
}

/// Rebuild a [`LabGenome`] from a validated, lab-compatible artifact.
///
/// The heritable `genome` field becomes the genome's weights (an artifact's
/// runtime `weights` may include plasticity that is not inherited).
pub fn genome_from_artifact(artifact: &MindArtifact) -> MindResult<LabGenome> {
    artifact.require_interface(lab_interface_hash())?;
    if artifact.recurrent() {
        return Err(MindError::Interface(format!(
            "architecture {:?} is recurrent; lab transfer expects {ARCH_MLP:?}",
            artifact.architecture
        )));
    }

    let mut values = [TRAIT_NEUTRAL; N_TRAITS];
    for (slot, name) in values.iter_mut().zip(TRAIT_NAMES) {
        if let Some(v) = metric(artifact, &format!("trait.{name}")) {
            *slot = v;
        }
    }
    let generation = metric(artifact, "generation")
        .map(|v| v.round().clamp(0.0, 4_000_000_000.0) as u32)
        .unwrap_or(0);

    Ok(LabGenome {
        id: artifact.lineage,
        generation,
        lineage: artifact.lineage,
        input: artifact.input,
        hidden: artifact.hidden,
        output: artifact.output,
        weights: artifact.genome.clone(),
        traits: LabTraits::from_array(values),
    })
}

/// Order of the trait metrics produced by [`LabGenome::to_mind`].
const TRAIT_NAMES: [&str; N_TRAITS] = [
    "speed",
    "sensor_range",
    "metabolism",
    "fertility",
    "aggression",
    "curiosity",
    "learning_rate",
];

fn metric(artifact: &MindArtifact, name: &str) -> Option<f32> {
    artifact
        .metrics
        .iter()
        .rev()
        .find(|(key, _)| key == name)
        .map(|(_, value)| *value)
}

// ---------------------------------------------------------------------------
// Scenario configuration
// ---------------------------------------------------------------------------

/// One cross-world evaluation scenario.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalConfig {
    pub seed: u64,
    /// Clonal cohort size before clamping.
    pub agents: usize,
    /// Horizon before clamping.
    pub ticks: u32,
    pub world_w: usize,
    pub world_h: usize,
    pub food_density: f32,
    /// Multiplier on both sensed hazard and hazard damage (`1.0` = world).
    pub hazard_scale: f32,
    /// Route batched inference through [`LabGpu`] (with CPU fallback).
    pub use_gpu: bool,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            seed: 7,
            agents: DEFAULT_EVAL_AGENTS,
            ticks: DEFAULT_EVAL_TICKS,
            world_w: DEFAULT_WORLD_DIM,
            world_h: DEFAULT_WORLD_DIM,
            food_density: DEFAULT_FOOD_DENSITY,
            hazard_scale: 1.0,
            use_gpu: true,
        }
    }
}

impl EvalConfig {
    /// Clamp every field into the documented bounds.
    ///
    /// The aggregate budget is enforced by shortening the horizon, so even a
    /// caller asking for `usize::MAX` agents and `u32::MAX` ticks gets a run
    /// that cannot exceed [`MAX_AGENT_TICKS`] agent-ticks.
    pub fn bounded(mut self) -> Self {
        self.agents = self.agents.clamp(1, MAX_EVAL_AGENTS);
        self.ticks = self.ticks.clamp(1, MAX_EVAL_TICKS);
        let budget_ticks = (MAX_AGENT_TICKS / self.agents.max(1) as u64).max(1);
        self.ticks = self
            .ticks
            .min(budget_ticks.min(u32::MAX as u64) as u32)
            .max(1);
        self.world_w = self.world_w.clamp(MIN_WORLD_DIM, MAX_WORLD_DIM);
        self.world_h = self.world_h.clamp(MIN_WORLD_DIM, MAX_WORLD_DIM);
        self.food_density = if self.food_density.is_finite() {
            self.food_density.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.hazard_scale = if self.hazard_scale.is_finite() {
            self.hazard_scale.clamp(0.0, MAX_HAZARD_SCALE)
        } else {
            0.0
        };
        self
    }
}

/// Which world a [`ScenarioResult`] describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScenarioKind {
    /// Baseline world seed and baseline food/hazard parameters.
    Baseline,
    /// Same parameters, different world seed.
    NewSeed,
    /// Same world seed, scarcer food and/or stronger hazards.
    Variant,
}

impl ScenarioKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::NewSeed => "new_seed",
            Self::Variant => "variant",
        }
    }
}

/// Measured outcome of one scenario.
#[derive(Clone, Debug, PartialEq)]
pub struct ScenarioResult {
    pub kind: ScenarioKind,
    pub seed: u64,
    pub agents: usize,
    pub ticks: u32,
    pub world_w: usize,
    pub world_h: usize,
    pub food_density: f32,
    pub hazard_scale: f32,
    pub survivors: usize,
    /// `survivors / agents`, in `0..=1`.
    pub survival: f32,
    /// Mean lifetime in ticks, in `0..=ticks`.
    pub mean_steps: f32,
    /// Mean final energy over the whole cohort, normalised to `0..=1`.
    pub mean_energy: f32,
    /// Successful eat actions / eat actions, in `0..=1`.
    pub accuracy: f32,
    pub eat_attempts: u64,
    pub successful_eats: u64,
    /// Food removed from the world by eating (bounded by world capacity).
    pub food_eaten: f32,
    pub route: LabRoute,
    pub gpu_available: bool,
}

impl ScenarioResult {
    /// Composite score in `0..=1`.
    pub fn score(&self) -> f32 {
        (SCORE_SURVIVAL * self.survival
            + SCORE_ENERGY * self.mean_energy
            + SCORE_ACCURACY * self.accuracy)
            .clamp(0.0, 1.0)
    }

    /// True when every reported number is finite and inside its bound.
    pub fn is_bounded(&self) -> bool {
        let finite = [
            self.survival,
            self.mean_steps,
            self.mean_energy,
            self.accuracy,
            self.food_eaten,
            self.score(),
        ]
        .iter()
        .all(|v| v.is_finite());
        finite
            && (0.0..=1.0).contains(&self.survival)
            && (0.0..=1.0).contains(&self.mean_energy)
            && (0.0..=1.0).contains(&self.accuracy)
            && (0.0..=1.0).contains(&self.score())
            && self.mean_steps >= 0.0
            && self.mean_steps <= self.ticks as f32
            && self.survivors <= self.agents
    }
}

/// Difference between a baseline score and a transferred score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoreGap {
    pub baseline: f32,
    pub transfer: f32,
    /// `baseline - transfer`; positive means degradation.
    pub absolute: f32,
    /// `absolute / max(baseline, MIN_SCORE_DENOM)`, clamped to `-1..=1`.
    pub relative: f32,
}

impl ScoreGap {
    pub fn between(baseline: f32, transfer: f32) -> Self {
        let baseline = sanitize_score(baseline);
        let transfer = sanitize_score(transfer);
        let absolute = baseline - transfer;
        let relative = if baseline.abs() > MIN_SCORE_DENOM {
            (absolute / baseline).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        Self {
            baseline,
            transfer,
            absolute,
            relative,
        }
    }
}

/// Baseline plus two transfer scenarios, with the resulting gaps.
#[derive(Clone, Debug, PartialEq)]
pub struct TransferReport {
    pub interface_hash: u64,
    pub baseline: ScenarioResult,
    pub new_seed: ScenarioResult,
    pub variant: ScenarioResult,
    pub new_seed_gap: ScoreGap,
    pub variant_gap: ScoreGap,
    /// Mean of the two relative gaps, in `-1..=1`.
    pub mean_relative_gap: f32,
}

impl TransferReport {
    pub fn new(
        interface_hash: u64,
        baseline: ScenarioResult,
        new_seed: ScenarioResult,
        variant: ScenarioResult,
    ) -> Self {
        let new_seed_gap = ScoreGap::between(baseline.score(), new_seed.score());
        let variant_gap = ScoreGap::between(baseline.score(), variant.score());
        let mean_relative_gap =
            ((new_seed_gap.relative + variant_gap.relative) * 0.5).clamp(-1.0, 1.0);
        Self {
            interface_hash,
            baseline,
            new_seed,
            variant,
            new_seed_gap,
            variant_gap,
            mean_relative_gap,
        }
    }

    /// All scenarios and gaps, for a compact CLI printout.
    pub fn scenarios(&self) -> [&ScenarioResult; 3] {
        [&self.baseline, &self.new_seed, &self.variant]
    }
}

/// Settings for the three-scenario transfer suite.
#[derive(Clone, Debug, PartialEq)]
pub struct SuiteConfig {
    pub eval: EvalConfig,
    /// Added to the baseline seed for the new-world scenario. `0` is treated
    /// as [`NEW_SEED_SALT`] so scenario (b) is always a different world.
    pub new_seed_salt: u64,
    /// Multiplier applied to baseline food density for the variant.
    pub variant_food_scale: f32,
    /// Multiplier applied to baseline hazard intensity for the variant.
    pub variant_hazard_scale: f32,
}

impl Default for SuiteConfig {
    fn default() -> Self {
        Self {
            eval: EvalConfig::default(),
            new_seed_salt: NEW_SEED_SALT,
            variant_food_scale: DEFAULT_VARIANT_FOOD_SCALE,
            variant_hazard_scale: DEFAULT_VARIANT_HAZARD_SCALE,
        }
    }
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct MindProfile {
    sensor_range: f32,
    speed: f32,
    metabolism: f32,
}

impl MindProfile {
    fn from_artifact(artifact: &MindArtifact) -> Self {
        let mut traits = [TRAIT_NEUTRAL; N_TRAITS];
        for (slot, name) in traits.iter_mut().zip(TRAIT_NAMES) {
            if let Some(v) = metric(artifact, &format!("trait.{name}")) {
                if v.is_finite() {
                    *slot = v.clamp(0.0, 1.0);
                }
            }
        }
        Self {
            sensor_range: 1.0 + 4.0 * traits[1],
            speed: 1.0 + traits[0],
            metabolism: BASE_METABOLISM + METABOLISM_SPREAD * traits[2],
        }
    }
}

#[derive(Clone, Debug)]
struct EvalAgent {
    x: i32,
    y: i32,
    heading: f32,
    energy: f32,
    age: u32,
    max_age: u32,
    lifetime: u32,
}

/// Run one mind in one world and return the measured scenario.
///
/// The artifact must implement [`lab_interface_hash`] (8 sensors, 5 actions,
/// non-recurrent). The configuration is clamped by [`EvalConfig::bounded`]
/// before any allocation, so this function has a hard work and memory ceiling.
pub fn evaluate_mind(mind: &MindArtifact, config: &EvalConfig) -> MindResult<ScenarioResult> {
    mind.require_interface(lab_interface_hash())?;
    if mind.recurrent() {
        return Err(MindError::Interface(format!(
            "architecture {:?} is recurrent; batched lab evaluation expects {ARCH_MLP:?}",
            mind.architecture
        )));
    }

    let config = config.clone().bounded();
    let profile = MindProfile::from_artifact(mind);
    let params = mind.param_count();
    let mut world = LabWorld::new(
        config.seed,
        config.world_w,
        config.world_h,
        config.food_density,
    );
    let mut agents = spawn_agents(config.seed, config.agents, config.world_w, config.world_h);
    let initial = agents.len();
    let mut total_steps = 0u64;
    let mut eat_attempts = 0u64;
    let mut successful_eats = 0u64;
    let mut food_eaten = 0.0f32;
    let mut route = LabRoute::Cpu;

    // One batched kernel for the whole cohort. Every agent has identical
    // weights; the batch still exercises the same upload/infer path used by a
    // heterogeneous population.
    let mut gpu = if config.use_gpu {
        let mut bridge = LabGpu::with_arch(MIND_SENSORS, mind.hidden, MIND_ACTIONS, config.agents);
        bridge.set_world(config.world_w as f32, config.world_h as f32);
        let _ = bridge.enable();
        let mut flat = Vec::with_capacity(config.agents.saturating_mul(params));
        for _ in 0..config.agents {
            flat.extend_from_slice(&mind.weights);
        }
        let uploaded = bridge.upload_genomes(&flat);
        Some((bridge, uploaded >= config.agents))
    } else {
        None
    };
    let mut gpu_available = gpu
        .as_ref()
        .map(|(bridge, _)| bridge.mind_available())
        .unwrap_or(false);

    let mut observations = Vec::with_capacity(config.agents * MIND_SENSORS);
    let mut hidden = vec![0.0f32; mind.hidden];
    let mut scores = vec![0.0f32; MIND_ACTIONS];

    for _ in 0..config.ticks {
        world.tick(REGROW_DT);
        let n = agents.len();
        if n == 0 {
            break;
        }

        observations.clear();
        for agent in &agents {
            let mut sensors = world.sense(agent.x, agent.y, agent.heading, profile.sensor_range);
            sensors[6] = (sensors[6] * config.hazard_scale).clamp(0.0, 1.0);
            observations.extend_from_slice(&sensors);
        }

        let actions = if gpu.as_ref().map(|(_, ready)| *ready).unwrap_or(false) {
            let (bridge, _) = gpu.as_mut().unwrap();
            let actions = bridge.infer_genomes(&observations, n);
            route = bridge.last_mind_route();
            gpu_available = bridge.mind_available();
            if actions.len() >= n {
                actions
            } else {
                route = LabRoute::Cpu;
                cpu_actions(
                    &mind.weights,
                    &observations,
                    n,
                    mind.hidden,
                    &mut hidden,
                    &mut scores,
                )
            }
        } else {
            route = LabRoute::Cpu;
            cpu_actions(
                &mind.weights,
                &observations,
                n,
                mind.hidden,
                &mut hidden,
                &mut scores,
            )
        };

        // Phase A: move, pay metabolism and hazard.
        for (i, action) in actions.iter().enumerate().take(n) {
            let action = (*action as usize).min(MIND_ACTIONS - 1);
            let agent = &mut agents[i];
            let mut energy = agent.energy - profile.metabolism;
            match action {
                0 => {
                    agent.heading = -FRAC_PI_2;
                    energy -= MOVE_COST;
                    let (nx, ny) =
                        world.step_agent_move(agent.x, agent.y, agent.heading, profile.speed);
                    agent.x = nx;
                    agent.y = ny;
                }
                1 => {
                    agent.heading = FRAC_PI_2;
                    energy -= MOVE_COST;
                    let (nx, ny) =
                        world.step_agent_move(agent.x, agent.y, agent.heading, profile.speed);
                    agent.x = nx;
                    agent.y = ny;
                }
                2 => {
                    agent.heading = 0.0;
                    energy -= MOVE_COST;
                    let (nx, ny) =
                        world.step_agent_move(agent.x, agent.y, agent.heading, profile.speed);
                    agent.x = nx;
                    agent.y = ny;
                }
                3 => {
                    agent.heading = PI;
                    energy -= MOVE_COST;
                    let (nx, ny) =
                        world.step_agent_move(agent.x, agent.y, agent.heading, profile.speed);
                    agent.x = nx;
                    agent.y = ny;
                }
                _ => {}
            }
            let hazard = world.hazard_at(agent.x, agent.y) * config.hazard_scale;
            energy -= hazard.max(0.0) * HAZARD_DAMAGE;
            agent.energy = if energy.is_finite() {
                energy.clamp(0.0, ENERGY_CAP)
            } else {
                0.0
            };
            agent.age = agent.age.saturating_add(1);
            agent.lifetime = agent.lifetime.saturating_add(1);
        }

        // Phase B: eat. `LabWorld::eat` is the only food source.
        for (i, action) in actions.iter().enumerate().take(n) {
            if *action as usize == MIND_ACTIONS - 1 {
                eat_attempts = eat_attempts.saturating_add(1);
                let (x, y) = (agents[i].x, agents[i].y);
                let eaten = world.eat(x, y);
                if eaten > 0.0 {
                    successful_eats = successful_eats.saturating_add(1);
                    food_eaten = (food_eaten + eaten).max(0.0);
                    agents[i].energy = (agents[i].energy + eaten * EAT_EFFICIENCY).min(ENERGY_CAP);
                }
            }
        }

        // Phase C: death. Retain the living; account for every lifetime.
        agents.retain(|agent| {
            let alive = agent.energy.is_finite() && agent.energy > 0.0 && agent.age < agent.max_age;
            if !alive {
                total_steps = total_steps.saturating_add(u64::from(agent.lifetime));
            }
            alive
        });
    }

    let survivors = agents.len();
    let mut final_energy = 0.0f64;
    for agent in &agents {
        final_energy += f64::from(agent.energy.max(0.0));
        total_steps = total_steps.saturating_add(u64::from(agent.lifetime));
    }
    let inv = 1.0 / initial.max(1) as f32;
    let survival = survivors as f32 * inv;
    let mean_steps = total_steps as f32 * inv;
    let mean_energy = ((final_energy as f32) * inv / ENERGY_CAP).clamp(0.0, 1.0);
    let accuracy = if eat_attempts > 0 {
        successful_eats as f32 / eat_attempts as f32
    } else {
        0.0
    };

    Ok(ScenarioResult {
        kind: ScenarioKind::Baseline,
        seed: config.seed,
        agents: config.agents,
        ticks: config.ticks,
        world_w: config.world_w,
        world_h: config.world_h,
        food_density: config.food_density,
        hazard_scale: config.hazard_scale,
        survivors,
        survival: survival.clamp(0.0, 1.0),
        mean_steps: mean_steps.clamp(0.0, config.ticks as f32),
        mean_energy,
        accuracy: accuracy.clamp(0.0, 1.0),
        eat_attempts,
        successful_eats,
        food_eaten: if food_eaten.is_finite() {
            food_eaten.max(0.0)
        } else {
            0.0
        },
        route,
        gpu_available,
    })
}

/// Run the baseline, new-seed and variant scenarios over the same mind.
pub fn evaluate_suite(mind: &MindArtifact, config: &SuiteConfig) -> MindResult<TransferReport> {
    let eval = config.eval.clone().bounded();

    let mut baseline = evaluate_mind(mind, &eval)?;
    baseline.kind = ScenarioKind::Baseline;

    let salt = if config.new_seed_salt == 0 {
        NEW_SEED_SALT
    } else {
        config.new_seed_salt
    };
    let mut new_seed_cfg = eval.clone();
    new_seed_cfg.seed = eval.seed.wrapping_add(salt);
    let mut new_seed = evaluate_mind(mind, &new_seed_cfg)?;
    new_seed.kind = ScenarioKind::NewSeed;

    let mut variant_cfg = eval.clone();
    let food_scale = if config.variant_food_scale.is_finite() {
        config.variant_food_scale.max(0.0)
    } else {
        1.0
    };
    let hazard_scale = if config.variant_hazard_scale.is_finite() {
        config.variant_hazard_scale.max(0.0)
    } else {
        1.0
    };
    variant_cfg.food_density = (eval.food_density * food_scale).clamp(0.0, 1.0);
    variant_cfg.hazard_scale = (eval.hazard_scale * hazard_scale).clamp(0.0, MAX_HAZARD_SCALE);
    let mut variant = evaluate_mind(mind, &variant_cfg)?;
    variant.kind = ScenarioKind::Variant;

    Ok(TransferReport::new(
        mind.interface_hash,
        baseline,
        new_seed,
        variant,
    ))
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn spawn_agents(seed: u64, n: usize, width: usize, height: usize) -> Vec<EvalAgent> {
    let w = width.max(1) as u64;
    let h = height.max(1) as u64;
    let mut agents = Vec::with_capacity(n);
    for index in 0..n {
        let key = mix64(
            seed ^ (index as u64)
                .wrapping_mul(PLACEMENT_STRIDE)
                .wrapping_add(0x51ed_2701),
        );
        let x = (key % w) as i32;
        let y = ((key >> 32) % h) as i32;
        let heading = ((key >> 16) & 0xffff) as f32 / 65_535.0 * TAU;
        let age = (mix64(key ^ 0xa5a5_5a5a) % u64::from(INITIAL_AGE_SPREAD)) as u32;
        let max_age = MAX_AGE_MIN + (mix64(key ^ 0x5a5a_a5a5) % u64::from(MAX_AGE_SPREAD)) as u32;
        agents.push(EvalAgent {
            x,
            y,
            heading,
            energy: START_ENERGY,
            age,
            max_age,
            lifetime: 0,
        });
    }
    agents
}

fn cpu_actions(
    weights: &[f32],
    observations: &[f32],
    n: usize,
    hidden: usize,
    hidden_buf: &mut [f32],
    scores: &mut [f32],
) -> Vec<u16> {
    let mut actions = Vec::with_capacity(n);
    for i in 0..n {
        let sensors = &observations[i * MIND_SENSORS..(i + 1) * MIND_SENSORS];
        actions.push(forward_into(weights, sensors, hidden, hidden_buf, scores));
    }
    actions
}

/// CPU reference for the lab MLP, matching `lab_core` and `gpu_mind` order.
fn forward_into(
    weights: &[f32],
    sensors: &[f32],
    hidden: usize,
    hidden_buf: &mut [f32],
    scores: &mut [f32],
) -> u16 {
    let input = MIND_SENSORS;
    let output = MIND_ACTIONS;
    let w1_len = hidden * input;
    let b1_off = w1_len;
    let w2_off = b1_off + hidden;
    let b2_off = w2_off + output * hidden;
    if weights.len() < b2_off + output || hidden_buf.len() < hidden || scores.len() < output {
        return 0;
    }

    for h in 0..hidden {
        let row = &weights[h * input..h * input + input];
        let mut sum = weights[b1_off + h];
        for (w, x) in row.iter().zip(sensors.iter()) {
            let x = if x.is_finite() {
                x.clamp(-INPUT_CLAMP, INPUT_CLAMP)
            } else {
                0.0
            };
            sum += w * x;
        }
        hidden_buf[h] = sum.tanh();
    }

    let mut best = 0usize;
    for o in 0..output {
        let row = &weights[w2_off + o * hidden..w2_off + (o + 1) * hidden];
        let mut sum = weights[b2_off + o];
        for (w, h) in row.iter().zip(hidden_buf.iter()) {
            sum += w * h;
        }
        scores[o] = sum;
        if o > 0 && sum > scores[best] {
            best = o;
        }
    }
    best as u16
}

#[inline]
fn sanitize_score(score: f32) -> f32 {
    if score.is_finite() {
        score.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv1a64(mut hash: u64, bytes: &[u8]) -> u64 {
    for b in bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn read_slice<'a>(bytes: &'a [u8], at: &mut usize, n: usize) -> MindResult<&'a [u8]> {
    let end = at
        .checked_add(n)
        .ok_or_else(|| MindError::Format("envelope offset overflow".to_string()))?;
    if end > bytes.len() {
        return Err(MindError::Format(
            "transfer envelope is truncated".to_string(),
        ));
    }
    let slice = &bytes[*at..end];
    *at = end;
    Ok(slice)
}

fn read_u16(bytes: &[u8], at: &mut usize) -> MindResult<u16> {
    let slice = read_slice(bytes, at, 2)?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32(bytes: &[u8], at: &mut usize) -> MindResult<u32> {
    let slice = read_slice(bytes, at, 4)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab_core::{CoreConfig, LabCore};
    use crate::lab_genome::LabArch;

    fn test_mind(seed: u64) -> MindArtifact {
        LabGenome::random(seed, LabArch::default())
            .to_mind()
            .expect("founder genome is valid")
    }

    fn small_eval() -> EvalConfig {
        EvalConfig {
            seed: 11,
            agents: 8,
            ticks: 48,
            world_w: 24,
            world_h: 24,
            food_density: 0.4,
            hazard_scale: 1.0,
            use_gpu: false,
        }
    }

    fn small_suite() -> SuiteConfig {
        SuiteConfig {
            eval: small_eval(),
            new_seed_salt: NEW_SEED_SALT,
            variant_food_scale: 0.5,
            variant_hazard_scale: 2.0,
        }
    }

    fn result(kind: ScenarioKind, survival: f32, energy: f32, accuracy: f32) -> ScenarioResult {
        ScenarioResult {
            kind,
            seed: 1,
            agents: 10,
            ticks: 100,
            world_w: 16,
            world_h: 16,
            food_density: 0.3,
            hazard_scale: 1.0,
            survivors: (survival * 10.0).round() as usize,
            survival,
            mean_steps: 100.0 * survival,
            mean_energy: energy,
            accuracy,
            eat_attempts: 10,
            successful_eats: (accuracy * 10.0).round() as u64,
            food_eaten: 1.0,
            route: LabRoute::Cpu,
            gpu_available: false,
        }
    }

    #[test]
    fn same_world_is_reproducible() {
        let mind = test_mind(3);
        let cfg = small_eval();
        let a = evaluate_mind(&mind, &cfg).unwrap();
        let b = evaluate_mind(&mind, &cfg).unwrap();
        assert_eq!(a, b, "same mind + same world must be bit-identical");
        assert!(a.is_bounded(), "scenario metrics left their bounds: {a:?}");
        assert_eq!(a.kind, ScenarioKind::Baseline);
        assert_eq!(a.seed, cfg.seed);
        assert!(a.mean_steps <= cfg.ticks as f32);
    }

    #[test]
    fn new_seed_transfer_is_finite_and_bounded() {
        let mind = test_mind(5);
        let mut cfg = small_eval();
        cfg.seed = cfg.seed.wrapping_add(NEW_SEED_SALT);
        let a = evaluate_mind(&mind, &small_eval()).unwrap();
        let b = evaluate_mind(&mind, &cfg).unwrap();
        assert!(a.is_bounded() && b.is_bounded());
        assert_eq!(b.seed, cfg.seed);
        // A different world is allowed to score differently, but the score is
        // still a proper probability and the cohort cannot grow.
        assert!((0.0..=1.0).contains(&b.score()));
        assert!(b.survivors <= b.agents);
    }

    #[test]
    fn suite_reports_bounded_gaps() {
        let mind = test_mind(9);
        let report = evaluate_suite(&mind, &small_suite()).unwrap();
        assert_eq!(report.interface_hash, lab_interface_hash());
        assert_eq!(report.baseline.kind, ScenarioKind::Baseline);
        assert_eq!(report.new_seed.kind, ScenarioKind::NewSeed);
        assert_eq!(report.variant.kind, ScenarioKind::Variant);
        assert_ne!(report.baseline.seed, report.new_seed.seed);
        for scenario in report.scenarios() {
            assert!(
                scenario.is_bounded(),
                "scenario escaped bounds: {scenario:?}"
            );
        }
        for gap in [report.new_seed_gap, report.variant_gap] {
            assert!((-1.0..=1.0).contains(&gap.absolute));
            assert!((-1.0..=1.0).contains(&gap.relative));
        }
        assert!((-1.0..=1.0).contains(&report.mean_relative_gap));
    }

    #[test]
    fn incompatible_interface_is_rejected() {
        let mind = test_mind(13);
        let expected = lab_interface_hash();
        assert_eq!(mind.interface_hash, expected);

        let bytes = PortableMind::new(mind.clone(), "test")
            .unwrap()
            .to_bytes()
            .unwrap();
        assert!(PortableMind::from_bytes(&bytes, expected).is_ok());

        let other_interface = interface_hash_for(ARCH_MLP, MIND_SENSORS + 1, MIND_ACTIONS);
        match PortableMind::from_bytes(&bytes, other_interface) {
            Err(MindError::Interface(_)) => {}
            other => panic!("expected interface rejection, got {other:?}"),
        }

        let mut widened = mind;
        widened.input = MIND_SENSORS + 1;
        widened.refresh_interface_hash();
        assert!(matches!(
            evaluate_mind(&widened, &small_eval()),
            Err(MindError::Invalid(_)) | Err(MindError::Interface(_))
        ));

        // A structurally valid artifact with a different interface must also
        // be refused before any world work starts.
        let other = LabGenome::random(19, LabArch::new(MIND_SENSORS + 1, 8, MIND_ACTIONS))
            .to_mind()
            .unwrap();
        assert!(matches!(
            evaluate_mind(&other, &small_eval()),
            Err(MindError::Interface(_))
        ));
    }

    #[test]
    fn report_gap_math_matches_weights() {
        let baseline = result(ScenarioKind::Baseline, 1.0, 0.5, 0.5);
        let transfer = result(ScenarioKind::NewSeed, 0.5, 0.25, 0.25);
        let b_score: f32 = SCORE_SURVIVAL * 1.0 + SCORE_ENERGY * 0.5 + SCORE_ACCURACY * 0.5;
        let t_score: f32 = SCORE_SURVIVAL * 0.5 + SCORE_ENERGY * 0.25 + SCORE_ACCURACY * 0.25;
        assert!((b_score - 0.75).abs() < 1e-6);
        assert!((t_score - 0.375).abs() < 1e-6);
        assert!((baseline.score() - b_score).abs() < 1e-6);
        assert!((transfer.score() - t_score).abs() < 1e-6);

        let gap = ScoreGap::between(baseline.score(), transfer.score());
        assert!((gap.baseline - 0.75).abs() < 1e-6);
        assert!((gap.transfer - 0.375).abs() < 1e-6);
        assert!((gap.absolute - 0.375).abs() < 1e-6);
        assert!((gap.relative - 0.5).abs() < 1e-6);

        let report = TransferReport::new(
            lab_interface_hash(),
            baseline,
            transfer.clone(),
            result(ScenarioKind::Variant, 0.0, 0.0, 0.0),
        );
        assert_eq!(report.new_seed_gap, gap);
        assert!((report.variant_gap.absolute - 0.75).abs() < 1e-6);
        assert!((report.variant_gap.relative - 1.0).abs() < 1e-6);
        assert!((report.mean_relative_gap - 0.75).abs() < 1e-6);

        // Zero baseline cannot divide by zero.
        let zero = ScoreGap::between(0.0, 0.0);
        assert_eq!(zero.relative, 0.0);
        assert!(zero.absolute.is_finite());
    }

    #[test]
    fn configuration_is_bounded_before_work() {
        let cfg = EvalConfig {
            seed: 2,
            agents: usize::MAX,
            ticks: u32::MAX,
            world_w: 0,
            world_h: usize::MAX,
            food_density: f32::NAN,
            hazard_scale: f32::INFINITY,
            use_gpu: false,
        }
        .bounded();
        assert_eq!(cfg.agents, MAX_EVAL_AGENTS);
        assert!(cfg.ticks <= MAX_EVAL_TICKS);
        assert!(u64::from(cfg.ticks) * cfg.agents as u64 <= MAX_AGENT_TICKS);
        assert_eq!(cfg.world_w, MIN_WORLD_DIM);
        assert_eq!(cfg.world_h, MAX_WORLD_DIM);
        assert_eq!(cfg.food_density, 0.0);
        assert_eq!(cfg.hazard_scale, 0.0);

        // A normal request is not distorted and the same request gives the
        // same clamped result.
        let normal = small_eval();
        assert_eq!(normal.clone().bounded(), normal);
    }

    #[test]
    fn artifact_roundtrip_preserves_interface_and_genes() {
        let genome = LabGenome::random(42, LabArch::default());
        let portable = PortableMind::from_genome(&genome, "lab_genome").unwrap();
        let bytes = portable.to_bytes().unwrap();
        let loaded = PortableMind::from_bytes(&bytes, lab_interface_hash()).unwrap();

        assert_eq!(
            loaded.interface_hash(),
            genome.to_mind().unwrap().interface_hash
        );
        assert_eq!(loaded.artifact.weights, genome.weights);
        assert_eq!(loaded.source, "lab_genome");

        let back = loaded.into_genome().unwrap();
        assert_eq!(back.weights, genome.weights);
        assert_eq!(back.traits, genome.traits);
        assert_eq!(back.lineage, genome.lineage);
        assert_eq!(back.generation, genome.generation);
    }

    #[test]
    fn file_export_import_preserves_interface() {
        let mind = test_mind(31);
        let path = std::env::temp_dir().join(format!(
            "mind_transfer_roundtrip_{}_{}.mind",
            std::process::id(),
            mind.lineage
        ));
        let hash = export_mind(&mind, "lab_genome", &path).unwrap();
        assert_eq!(hash, lab_interface_hash());
        let loaded = import_mind(&path, hash).unwrap();
        assert_eq!(loaded.interface_hash, mind.interface_hash);
        assert_eq!(loaded.weights, mind.weights);
        assert!(matches!(
            import_mind(
                &path,
                interface_hash_for(ARCH_MLP, MIND_SENSORS + 1, MIND_ACTIONS)
            ),
            Err(MindError::Interface(_))
        ));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn lab_core_best_mind_exports() {
        let core = LabCore::new(CoreConfig {
            seed: 17,
            agents: 4,
            ticks: 0,
            world_w: 24,
            world_h: 24,
            food_density: 0.3,
            mutation: 0.0,
            hidden: 8,
            use_gpu: false,
            report_every: 10,
        });
        let portable = PortableMind::from_core_best(&core, "lab_core").unwrap();
        assert_eq!(portable.interface_hash(), lab_interface_hash());
        let bytes = portable.to_bytes().unwrap();
        let loaded = PortableMind::from_bytes(&bytes, lab_interface_hash()).unwrap();
        assert_eq!(loaded.interface_hash(), lab_interface_hash());

        // Analysis can run immediately on the imported mind.
        let cfg = EvalConfig {
            agents: 4,
            ticks: 16,
            world_w: 16,
            world_h: 16,
            use_gpu: false,
            ..small_eval()
        };
        assert!(evaluate_mind(&loaded.artifact, &cfg).unwrap().is_bounded());
    }

    #[test]
    fn corrupted_envelope_is_rejected() {
        let mind = test_mind(21);
        let mut bytes = PortableMind::new(mind, "test").unwrap().to_bytes().unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        assert!(matches!(
            PortableMind::from_bytes(&bytes, lab_interface_hash()),
            Err(MindError::Format(_))
        ));
    }
}
