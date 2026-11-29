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

use crate::sim::planet::Biome;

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
/// radian angle into the same fraction.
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
}
