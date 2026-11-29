//! Deterministic outfit variation for humanoid sprites.
//!
//! The renderer asks this module for an [`OutfitVariant`] given a citizen's
//! stable id, age and the local environment. The variant is a pure function of
//! those inputs: no RNG state, no frame-to-frame flicker and no per-citizen
//! allocation. All atlas indices it produces live in a small, fixed tail of
//! the shared humanoid sheet (see `pixel_sprites`), so adding seasons and
//! disasters cannot grow the texture without bound.
//!
//! Scope is deliberately visual only. Nothing here mutates simulation state or
//! changes gameplay balance; it is purely a description of which garment,
//! age-shape and disaster layer to draw.

use std::collections::HashMap;

use crate::sim::planet::{Biome, Planet};

/// Number of age-stage overlays baked into the humanoid atlas.
pub const AGE_VARIANT_FRAMES: usize = 3;
/// Number of climate x season garment overlays baked into the atlas.
pub const GARMENT_VARIANT_FRAMES: usize = 4 * 4;
/// Number of disaster overlays baked into the atlas (clean = no draw).
pub const DISASTER_VARIANT_FRAMES: usize = 4;
/// Total additional humanoid-sheet frames this feature is allowed to consume.
pub const OUTFIT_ATLAS_FRAMES: usize =
    AGE_VARIANT_FRAMES + GARMENT_VARIANT_FRAMES + DISASTER_VARIANT_FRAMES;
/// Hard ceiling used by the atlas budget test. The real sheet has hundreds of
/// free cells; this guard keeps the feature from ever claiming a large slice.
pub const OUTFIT_ATLAS_FRAME_BUDGET: usize = 32;

/// Coarse life stage. Thresholds match the simulation's own child/elder logic
/// (children start working around day 12 and hair begins to grey at 170).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgeStage {
    Child,
    Adult,
    Elder,
}

impl AgeStage {
    pub const ALL: [AgeStage; 3] = [AgeStage::Child, AgeStage::Adult, AgeStage::Elder];

    #[inline]
    pub fn from_age_days(age_days: f32) -> Self {
        if !age_days.is_finite() {
            return AgeStage::Adult;
        }
        if age_days < 14.0 {
            AgeStage::Child
        } else if age_days < 170.0 {
            AgeStage::Adult
        } else {
            AgeStage::Elder
        }
    }

    #[inline]
    pub fn index(self) -> usize {
        match self {
            AgeStage::Child => 0,
            AgeStage::Adult => 1,
            AgeStage::Elder => 2,
        }
    }

    /// Vertical proportion of the rig. Children are compact; elders stoop
    /// slightly and wear longer garments.
    #[inline]
    pub fn height_scale(self) -> f32 {
        match self {
            AgeStage::Child => 0.78,
            AgeStage::Adult => 1.0,
            AgeStage::Elder => 0.94,
        }
    }

    /// Horizontal proportion of the rig.
    #[inline]
    pub fn width_scale(self) -> f32 {
        match self {
            AgeStage::Child => 0.86,
            AgeStage::Adult => 1.0,
            AgeStage::Elder => 0.97,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            AgeStage::Child => "child",
            AgeStage::Adult => "adult",
            AgeStage::Elder => "elder",
        }
    }
}

/// Region/climate palette family. Selected from the local biome, so a citizen
/// keeps the same palette as the ground they stand on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClimateBand {
    Desert,
    Temperate,
    Cold,
    Tropical,
}

impl ClimateBand {
    pub const ALL: [ClimateBand; 4] = [
        ClimateBand::Desert,
        ClimateBand::Temperate,
        ClimateBand::Cold,
        ClimateBand::Tropical,
    ];

    pub fn from_biome(biome: Biome) -> Self {
        match biome {
            Biome::Desert | Biome::Beach => ClimateBand::Desert,
            Biome::Taiga | Biome::Tundra | Biome::Mountain | Biome::SnowPeak => ClimateBand::Cold,
            Biome::Forest | Biome::Grassland => ClimateBand::Temperate,
            Biome::Savanna => ClimateBand::Tropical,
            Biome::DeepOcean | Biome::ShallowWater => ClimateBand::Temperate,
        }
    }

    #[inline]
    pub fn index(self) -> usize {
        match self {
            ClimateBand::Desert => 0,
            ClimateBand::Temperate => 1,
            ClimateBand::Cold => 2,
            ClimateBand::Tropical => 3,
        }
    }

    pub fn palette(self) -> GarmentPalette {
        match self {
            ClimateBand::Desert => GarmentPalette {
                primary: [206, 164, 92, 255],
                secondary: [142, 92, 54, 255],
                trim: [246, 220, 156, 255],
            },
            ClimateBand::Temperate => GarmentPalette {
                primary: [92, 138, 80, 255],
                secondary: [150, 106, 66, 255],
                trim: [214, 190, 112, 255],
            },
            ClimateBand::Cold => GarmentPalette {
                primary: [104, 136, 172, 255],
                secondary: [222, 232, 244, 255],
                trim: [64, 92, 132, 255],
            },
            ClimateBand::Tropical => GarmentPalette {
                primary: [48, 158, 130, 255],
                secondary: [226, 180, 72, 255],
                trim: [248, 242, 196, 255],
            },
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ClimateBand::Desert => "desert",
            ClimateBand::Temperate => "temperate",
            ClimateBand::Cold => "cold",
            ClimateBand::Tropical => "tropical",
        }
    }
}

/// Palette used to build a climate's garment overlay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GarmentPalette {
    pub primary: [u8; 4],
    pub secondary: [u8; 4],
    pub trim: [u8; 4],
}

/// Calendar season. `from_year_fraction` uses an even four-way split so the
/// mapping is trivial to test; `from_orbit_angle` converts the solar system's
/// *year* angle (one turn per orbit, ~365 days) into the same fraction.
///
/// Do not feed Earth's daily rotation angle here: that angle advances a full
/// turn every in-game day, so it would sweep all four seasons every day and
/// repaint every citizen's clothes several times per second.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Season {
    Spring,
    Summer,
    Autumn,
    Winter,
}

impl Season {
    pub const ALL: [Season; 4] = [
        Season::Spring,
        Season::Summer,
        Season::Autumn,
        Season::Winter,
    ];

    pub fn from_year_fraction(fraction: f32) -> Self {
        let f = if fraction.is_finite() {
            fraction.rem_euclid(1.0)
        } else {
            0.0
        };
        match (f * 4.0) as usize {
            0 => Season::Spring,
            1 => Season::Summer,
            2 => Season::Autumn,
            _ => Season::Winter,
        }
    }

    pub fn from_orbit_angle(angle_radians: f64) -> Self {
        let tau = std::f64::consts::TAU;
        let f = if angle_radians.is_finite() {
            angle_radians.rem_euclid(tau) / tau
        } else {
            0.0
        };
        Self::from_year_fraction(f as f32)
    }

    #[inline]
    pub fn index(self) -> usize {
        match self {
            Season::Spring => 0,
            Season::Summer => 1,
            Season::Autumn => 2,
            Season::Winter => 3,
        }
    }

    pub fn is_cold(self) -> bool {
        matches!(self, Season::Autumn | Season::Winter)
    }

    pub fn label(self) -> &'static str {
        match self {
            Season::Spring => "spring",
            Season::Summer => "summer",
            Season::Autumn => "autumn",
            Season::Winter => "winter",
        }
    }
}

/// Disaster residue drawn on top of the finished citizen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisasterOverlay {
    Clean,
    SootAsh,
    FloodMud,
    FireScorch,
    SnowstormGear,
}

impl DisasterOverlay {
    /// Only these four have atlas art; `Clean` intentionally draws nothing.
    pub const ACTIVE: [DisasterOverlay; 4] = [
        DisasterOverlay::SootAsh,
        DisasterOverlay::FloodMud,
        DisasterOverlay::FireScorch,
        DisasterOverlay::SnowstormGear,
    ];

    /// Atlas slot inside the disaster block, or `None` when the citizen is
    /// clean and the renderer should skip the layer entirely.
    #[inline]
    pub fn atlas_index(self) -> Option<usize> {
        match self {
            DisasterOverlay::Clean => None,
            DisasterOverlay::SootAsh => Some(0),
            DisasterOverlay::FloodMud => Some(1),
            DisasterOverlay::FireScorch => Some(2),
            DisasterOverlay::SnowstormGear => Some(3),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            DisasterOverlay::Clean => "clean",
            DisasterOverlay::SootAsh => "soot",
            DisasterOverlay::FloodMud => "flood mud",
            DisasterOverlay::FireScorch => "fire scorch",
            DisasterOverlay::SnowstormGear => "snowstorm gear",
        }
    }
}

/// Environmental sample used to classify the disaster layer. Kept as a plain
/// struct so tests and other callers can describe hazards without building a
/// `Planet`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DisasterSample {
    /// Local fire intensity, roughly 0..1.
    pub fire: f32,
    /// Local standing water depth, roughly 0..1.
    pub standing_water: f32,
    /// Local air temperature in Celsius.
    pub temperature_c: f32,
    /// Airborne ash/soot load, roughly 0..1.
    pub soot: f32,
}

impl DisasterOverlay {
    /// Priority: active fire > flood > blizzard > soot fall. The most
    /// immediately dangerous condition wins so a burning citizen is never
    /// drawn wearing snow gear.
    pub fn classify(sample: DisasterSample) -> Self {
        if sample.fire >= 0.55 {
            DisasterOverlay::FireScorch
        } else if sample.standing_water >= 0.35 {
            DisasterOverlay::FloodMud
        } else if sample.temperature_c <= -8.0 {
            DisasterOverlay::SnowstormGear
        } else if sample.fire >= 0.10 || sample.soot >= 0.20 {
            DisasterOverlay::SootAsh
        } else {
            DisasterOverlay::Clean
        }
    }
}

/// The complete quantised environment that drives one citizen's outfit.
///
/// Every field is discrete: climate comes from the (stable) biome, season from
/// the orbital *year* angle, and the disaster residue is a classified overlay.
/// Continuous simulation fields (fire, standing water, temperature) are only
/// sampled once, by [`OutfitEnvironment::sample_planet`], and must then be fed
/// through [`OutfitStabilizer`] so a value hovering on a threshold cannot
/// repaint the citizen from frame to frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutfitEnvironment {
    pub climate: ClimateBand,
    pub season: Season,
    pub disaster: DisasterOverlay,
}

impl OutfitEnvironment {
    /// Raw, unstabilised sample of the environment at a world position. Both
    /// the world renderer and the inspector portrait call this, so they sample
    /// the exact same tile.
    pub fn sample_planet(planet: &Planet, x: f32, y: f32, season: Season) -> Self {
        let tile = planet.idx_at(x + 0.5, y + 0.5);
        Self {
            climate: ClimateBand::from_biome(planet.biome[tile]),
            season,
            disaster: DisasterOverlay::classify(DisasterSample {
                fire: planet.fire[tile],
                standing_water: planet.standing_water[tile],
                temperature_c: planet.temp[tile],
                soot: 0.0,
            }),
        }
    }

    /// Pure outfit selection for this environment.
    #[inline]
    pub fn select(self, id: u64, age_days: f32) -> OutfitVariant {
        OutfitVariant::select(id, age_days, self.climate, self.season, self.disaster)
    }
}

/// Minimum in-game days between two outfit changes for one citizen. Even a
/// legitimate transition (season turn, disaster ending) is forced to hold for
/// this long, which absorbs the "last frame of the storm" flicker.
pub const OUTFIT_CHANGE_COOLDOWN_DAYS: f64 = 2.0;
/// A newly observed disaster layer must persist this many in-game days before
/// the citizen is drawn wearing it.
pub const DISASTER_HYSTERESIS_DAYS: f64 = 3.0;
/// Citizens unseen for this long are dropped from the stabiliser.
const OUTFIT_STATE_PRUNE_DAYS: f64 = 365.0;
/// Only bother pruning once the map grew past this many entries.
const OUTFIT_STATE_PRUNE_AT: usize = 8192;

#[derive(Clone, Copy, Debug)]
struct StableOutfit {
    env: OutfitEnvironment,
    changed_day: f64,
    candidate: DisasterOverlay,
    candidate_since: f64,
    last_seen_day: f64,
}

/// Per-citizen memory that turns a noisy environment sample into a stable
/// outfit. Resolution depends only on the being id, the in-game day and the
/// quantised environment: never on the frame counter or animation time.
#[derive(Debug, Default)]
pub struct OutfitStabilizer {
    states: HashMap<u64, StableOutfit>,
}

impl OutfitStabilizer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Resolve the outfit environment for `id` at in-game `day`.
    ///
    /// * A disaster overlay only appears once its raw classification has been
    ///   stable for [`DISASTER_HYSTERESIS_DAYS`].
    /// * No outfit at all changes twice inside
    ///   [`OUTFIT_CHANGE_COOLDOWN_DAYS`].
    /// * Repeated calls with the same inputs (any number of frames) return the
    ///   same environment.
    pub fn resolve(&mut self, id: u64, day: f64, raw: OutfitEnvironment) -> OutfitEnvironment {
        if !day.is_finite() {
            return raw;
        }
        if !self.states.contains_key(&id) {
            self.states.insert(
                id,
                StableOutfit {
                    env: raw,
                    changed_day: day,
                    candidate: raw.disaster,
                    candidate_since: day,
                    last_seen_day: day,
                },
            );
            return raw;
        }
        let st = self
            .states
            .get_mut(&id)
            .expect("outfit state inserted above");
        // A save reload can move the clock backwards; restart from the raw
        // environment instead of trusting stale timestamps.
        if day < st.changed_day || day < st.candidate_since {
            *st = StableOutfit {
                env: raw,
                changed_day: day,
                candidate: raw.disaster,
                candidate_since: day,
                last_seen_day: day,
            };
            return raw;
        }
        st.last_seen_day = day;

        // Hysteresis: track how long the *new* disaster classification has
        // been observed. Any interruption restarts the window.
        if raw.disaster != st.candidate {
            st.candidate = raw.disaster;
            st.candidate_since = day;
        }
        let disaster = if raw.disaster == st.env.disaster {
            st.env.disaster
        } else if day - st.candidate_since >= DISASTER_HYSTERESIS_DAYS {
            raw.disaster
        } else {
            st.env.disaster
        };
        let desired = OutfitEnvironment {
            climate: raw.climate,
            season: raw.season,
            disaster,
        };
        if desired == st.env {
            return st.env;
        }
        if day - st.changed_day < OUTFIT_CHANGE_COOLDOWN_DAYS {
            return st.env;
        }
        st.env = desired;
        st.changed_day = day;
        st.env
    }

    /// Drop state for citizens that have not been drawn for a long time. Keeps
    /// memory bounded across long simulations without touching active beings.
    pub fn prune(&mut self, day: f64) {
        if !day.is_finite() || self.states.len() < OUTFIT_STATE_PRUNE_AT {
            return;
        }
        self.states
            .retain(|_, st| day - st.last_seen_day <= OUTFIT_STATE_PRUNE_DAYS);
    }
}

/// The complete visual description the renderer needs for one citizen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutfitVariant {
    pub age: AgeStage,
    pub climate: ClimateBand,
    pub season: Season,
    pub disaster: DisasterOverlay,
    /// Index inside the age block of the humanoid sheet.
    pub age_frame: usize,
    /// Index inside the climate x season garment block.
    pub garment_frame: usize,
    /// Index inside the disaster block, or `None` for `Clean`.
    pub disaster_frame: Option<usize>,
    pub height_scale: f32,
    pub width_scale: f32,
    pub palette: GarmentPalette,
    /// Stable 0..255 micro-variation derived from the citizen seed. Used for
    /// tiny per-person trim differences without spawning extra atlas frames.
    pub variation: u8,
    /// Multiply tint applied to the garment layer (near-white, subtle).
    pub garment_tint: [u8; 4],
}

impl OutfitVariant {
    /// Deterministic selection API. The same arguments always produce the same
    /// variant; callers may use a citizen id as `seed`.
    pub fn select(
        seed: u64,
        age_days: f32,
        climate: ClimateBand,
        season: Season,
        disaster: DisasterOverlay,
    ) -> Self {
        let age = AgeStage::from_age_days(age_days);
        let palette = climate.palette();
        // Fold every context axis into the hash so two citizens in different
        // climates do not share the same trim jitter accidentally.
        let mixed = seed
            ^ (climate.index() as u64) << 40
            ^ (season.index() as u64) << 48
            ^ (age.index() as u64) << 56
            ^ disaster.atlas_index().unwrap_or(0) as u64;
        let variation = hash_u8(mixed);
        let j = (variation % 7) as i16 - 3;
        let garment_tint = [
            (248 + j).clamp(0, 255) as u8,
            (250 - j / 2).clamp(0, 255) as u8,
            (247 + j).clamp(0, 255) as u8,
            255,
        ];
        Self {
            age,
            climate,
            season,
            disaster,
            age_frame: age.index(),
            garment_frame: season.index() * ClimateBand::ALL.len() + climate.index(),
            disaster_frame: disaster.atlas_index(),
            height_scale: age.height_scale(),
            width_scale: age.width_scale(),
            palette,
            variation,
            garment_tint,
        }
    }

    /// Convenience for previews and tests: temperate spring, no disaster.
    pub fn select_default(seed: u64, age_days: f32) -> Self {
        Self::select(
            seed,
            age_days,
            ClimateBand::Temperate,
            Season::Spring,
            DisasterOverlay::Clean,
        )
    }
}

/// Small avalanche hash. Local copy keeps this module independent of the
/// sprite atlas and stable across builds.
#[inline]
fn hash_u8(mut x: u64) -> u8 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    ((x ^ (x >> 31)) & 0xFF) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn age_stages_follow_simulation_thresholds() {
        assert_eq!(AgeStage::from_age_days(0.0), AgeStage::Child);
        assert_eq!(AgeStage::from_age_days(13.9), AgeStage::Child);
        assert_eq!(AgeStage::from_age_days(14.0), AgeStage::Adult);
        assert_eq!(AgeStage::from_age_days(169.9), AgeStage::Adult);
        assert_eq!(AgeStage::from_age_days(170.0), AgeStage::Elder);
        assert!(AgeStage::Child.height_scale() < AgeStage::Adult.height_scale());
        assert!(AgeStage::Elder.height_scale() < AgeStage::Adult.height_scale());
    }

    #[test]
    fn climate_comes_from_biome_families() {
        assert_eq!(
            ClimateBand::from_biome(Biome::Desert),
            ClimateBand::Desert
        );
        assert_eq!(
            ClimateBand::from_biome(Biome::Forest),
            ClimateBand::Temperate
        );
        assert_eq!(ClimateBand::from_biome(Biome::Tundra), ClimateBand::Cold);
        assert_eq!(
            ClimateBand::from_biome(Biome::Savanna),
            ClimateBand::Tropical
        );
    }

    #[test]
    fn seasons_partition_the_year_deterministically() {
        let cases = [
            (0.0, Season::Spring),
            (0.24, Season::Spring),
            (0.25, Season::Summer),
            (0.50, Season::Autumn),
            (0.75, Season::Winter),
            (1.0, Season::Spring),
            (-0.25, Season::Winter),
        ];
        for (f, expected) in cases {
            assert_eq!(Season::from_year_fraction(f), expected, "fraction {f}");
        }
        // Orbit conversion agrees with the fractional form.
        let tau = std::f64::consts::TAU;
        for (angle, expected) in [
            (0.0, Season::Spring),
            (tau * 0.30, Season::Summer),
            (tau * 0.55, Season::Autumn),
            (tau * 0.80, Season::Winter),
        ] {
            assert_eq!(Season::from_orbit_angle(angle), expected);
        }
    }

    #[test]
    fn disaster_classification_is_priority_ordered() {
        let fire = DisasterSample {
            fire: 0.9,
            standing_water: 0.9,
            temperature_c: -40.0,
            soot: 0.9,
        };
        assert_eq!(
            DisasterOverlay::classify(fire),
            DisasterOverlay::FireScorch
        );

        let flood = DisasterSample {
            standing_water: 0.6,
            temperature_c: -40.0,
            ..Default::default()
        };
        assert_eq!(DisasterOverlay::classify(flood), DisasterOverlay::FloodMud);

        let blizzard = DisasterSample {
            temperature_c: -12.0,
            ..Default::default()
        };
        assert_eq!(
            DisasterOverlay::classify(blizzard),
            DisasterOverlay::SnowstormGear
        );

        let soot = DisasterSample {
            soot: 0.4,
            ..Default::default()
        };
        assert_eq!(DisasterOverlay::classify(soot), DisasterOverlay::SootAsh);

        assert_eq!(
            DisasterOverlay::classify(DisasterSample::default()),
            DisasterOverlay::Clean
        );
    }

    #[test]
    fn selection_is_deterministic_and_uses_bounded_indices() {
        for seed in [0u64, 1, 42, 0xDEAD_BEEF, u64::MAX] {
            for (age_days, age) in [
                (2.0, AgeStage::Child),
                (80.0, AgeStage::Adult),
                (400.0, AgeStage::Elder),
            ] {
                for climate in ClimateBand::ALL {
                    for season in Season::ALL {
                        for disaster in [
                            DisasterOverlay::Clean,
                            DisasterOverlay::SootAsh,
                            DisasterOverlay::FloodMud,
                            DisasterOverlay::FireScorch,
                            DisasterOverlay::SnowstormGear,
                        ] {
                            let a = OutfitVariant::select(
                                seed, age_days, climate, season, disaster,
                            );
                            let b = OutfitVariant::select(
                                seed, age_days, climate, season, disaster,
                            );
                            assert_eq!(a, b, "selection must be pure");
                            assert_eq!(a.age, age);
                            assert!(a.age_frame < AGE_VARIANT_FRAMES);
                            assert!(a.garment_frame < GARMENT_VARIANT_FRAMES);
                            assert_eq!(a.disaster_frame, disaster.atlas_index());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn garment_frame_distinguishes_every_climate_and_season() {
        let mut seen = std::collections::HashSet::new();
        for season in Season::ALL {
            for climate in ClimateBand::ALL {
                let v = OutfitVariant::select(7, 40.0, climate, season, DisasterOverlay::Clean);
                assert!(seen.insert(v.garment_frame), "frame reused: {v:?}");
            }
        }
        assert_eq!(seen.len(), GARMENT_VARIANT_FRAMES);
    }

    #[test]
    fn atlas_growth_stays_inside_the_feature_budget() {
        assert_eq!(OUTFIT_ATLAS_FRAMES, 23);
        assert!(OUTFIT_ATLAS_FRAMES <= OUTFIT_ATLAS_FRAME_BUDGET);
        // The disaster block only contains the four active overlays.
        assert_eq!(DisasterOverlay::ACTIVE.len(), DISASTER_VARIANT_FRAMES);
        assert!(DisasterOverlay::Clean.atlas_index().is_none());
        for (slot, overlay) in DisasterOverlay::ACTIVE.iter().enumerate() {
            assert_eq!(overlay.atlas_index(), Some(slot));
        }
    }

    #[test]
    fn garment_tint_is_stable_per_seed_and_context() {
        let a = OutfitVariant::select(99, 30.0, ClimateBand::Cold, Season::Winter, DisasterOverlay::Clean);
        let b = OutfitVariant::select(99, 30.0, ClimateBand::Cold, Season::Winter, DisasterOverlay::Clean);
        assert_eq!(a.garment_tint, b.garment_tint);
        assert_eq!(a.variation, b.variation);
        // Different people in the same place should not all be identical.
        let c = OutfitVariant::select(100, 30.0, ClimateBand::Cold, Season::Winter, DisasterOverlay::Clean);
        assert_ne!(a.variation, c.variation);
    }

    fn env(climate: ClimateBand, season: Season, disaster: DisasterOverlay) -> OutfitEnvironment {
        OutfitEnvironment {
            climate,
            season,
            disaster,
        }
    }

    #[test]
    fn same_environment_over_many_frames_yields_one_outfit() {
        let mut stab = OutfitStabilizer::new();
        let raw = env(ClimateBand::Cold, Season::Winter, DisasterOverlay::SootAsh);
        let first = stab.resolve(42, 10.0, raw);
        let first_outfit = first.select(42, 57.0);
        // 600 frames spread over half a day: all identical.
        for frame in 1..600 {
            let day = 10.0 + frame as f64 * (0.5 / 600.0);
            let resolved = stab.resolve(42, day, raw);
            assert_eq!(resolved, first, "frame {frame} changed the environment");
            assert_eq!(
                resolved.select(42, 57.0),
                first_outfit,
                "frame {frame} changed the outfit"
            );
        }
    }

    #[test]
    fn disaster_toggle_shorter_than_hysteresis_does_not_change_the_outfit() {
        let mut stab = OutfitStabilizer::new();
        let clean = env(ClimateBand::Temperate, Season::Summer, DisasterOverlay::Clean);
        let fire = env(ClimateBand::Temperate, Season::Summer, DisasterOverlay::FireScorch);
        assert_eq!(stab.resolve(7, 0.0, clean).disaster, DisasterOverlay::Clean);
        // Fire flickers on and off every half day for 10 days: hysteresis is
        // 3 days, so the raw candidate never survives long enough.
        let mut day = 0.0;
        for _ in 0..20 {
            day += 0.5;
            assert_eq!(
                stab.resolve(7, day, fire).disaster,
                DisasterOverlay::Clean,
                "flicker at day {day} reached the sprite"
            );
            day += 0.5;
            assert_eq!(stab.resolve(7, day, clean).disaster, DisasterOverlay::Clean);
        }
        // A sustained hazard does eventually change the clothes.
        let start = day;
        let mut changed_at = None;
        for _ in 0..80 {
            day += 0.25;
            if stab.resolve(7, day, fire).disaster == DisasterOverlay::FireScorch {
                changed_at = Some(day - start);
                break;
            }
        }
        let changed_at = changed_at.expect("sustained disaster never took effect");
        assert!(
            changed_at >= DISASTER_HYSTERESIS_DAYS,
            "disaster was worn after only {changed_at} days"
        );
    }

    #[test]
    fn outfit_transitions_respect_the_cooldown() {
        let mut stab = OutfitStabilizer::new();
        let spring = env(ClimateBand::Temperate, Season::Spring, DisasterOverlay::Clean);
        let summer = env(ClimateBand::Temperate, Season::Summer, DisasterOverlay::Clean);
        assert_eq!(stab.resolve(3, 5.0, spring).season, Season::Spring);
        // One day later the season flips: still too early to change clothes.
        assert_eq!(stab.resolve(3, 6.0, summer).season, Season::Spring);
        assert_eq!(stab.resolve(3, 6.9, summer).season, Season::Spring);
        // Once the cooldown elapsed the new season is worn.
        assert_eq!(stab.resolve(3, 7.0, summer).season, Season::Summer);
        // And the next flip cannot happen immediately either.
        assert_eq!(stab.resolve(3, 7.5, spring).season, Season::Summer);
        assert_eq!(stab.resolve(3, 9.0, spring).season, Season::Spring);
    }

    #[test]
    fn seasons_follow_the_orbital_year_not_the_daily_rotation() {
        use crate::sim::solar_system::SolarSystem;
        let mut sys = SolarSystem::new(1);
        let start_season = Season::from_orbit_angle(sys.earth_year_angle());
        // A quarter of an in-game day rotates the planet by ~90 degrees, but
        // barely moves it along its orbit, so the season must not budge.
        for _ in 0..8 {
            sys.step(0.03125);
            assert_eq!(
                Season::from_orbit_angle(sys.earth_year_angle()),
                start_season,
                "season changed within a single day"
            );
        }
        // The daily rotation does sweep all four quadrants, which is exactly
        // why it must never be used as the season input.
        assert!(
            (sys.earth_day_angle - 0.0).abs() > 0.1,
            "daily rotation should have advanced"
        );
        // A full orbit advances a full year of seasons.
        let start = sys.earth_year_angle();
        sys.step(365.25);
        assert!((sys.earth_year_angle() - start).abs() < 1e-6);
    }
}
