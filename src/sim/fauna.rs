use crate::sim::cohorts::{
    cohort_region_at, cohort_region_center, CohortSystem, FaunaTier, ACTIVE_REGION, COHORT_REGIONS,
};
use crate::sim::courtship::{CourtshipSystem, PairKind};
use crate::sim::planet::{Biome, Planet, GRID_H, GRID_W};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use std::time::Instant;

/// Wildlife species. The first seven values keep their historical save
/// encoding; the newer niche species are appended so old v1-v8 worlds still
/// load their animals unchanged.
///
/// Maximum smoothed steering turn, in radians per simulated day.  At the
/// fastest sub-step (0.45 days) this still caps a single tick at ~1.1 rad, so
/// an animal arcs into a new direction instead of snapping to it.
pub const MAX_TURN_RATE: f32 = 2.4;

/// `cos(heading)` must clear this deadband before the sprite mirror flips.
/// Heading jitter near straight up/down therefore cannot flip the sprite every
/// frame.
const FACING_DEADBAND: f32 = 0.20;

/// Distance (tiles) at which same-species herbivores feel herd cohesion.
const HERD_RADIUS: f32 = 12.0;
/// Weights that blend neighbour separation / cohesion into the desired walk
/// direction. Separation dominates so a herd never collapses into a stack.
const SEPARATION_WEIGHT: f32 = 1.7;
const COHESION_WEIGHT: f32 = 0.42;

/// Herbivores alternate between roaming and short grazing/resting windows.
/// The window is a pure function of age, so it is deterministic and survives
/// saves without extra state.
const REST_PERIOD_DAYS: f32 = 14.0;
const REST_WINDOW_DAYS: f32 = 3.0;

/// Hard overlap resolution: minimum centre distance as a fraction of the
/// species' personal-space radius, and the maximum correction per tick.
const HARD_SEPARATION_FRACTION: f32 = 0.7;
/// The largest body radius is `3.2 * 0.7 = 2.24`, so a 2.6-tile query covers
/// every meaningful overlap while the 4-tile cell keeps the 3x3 walk small.
const PUSH_QUERY_RADIUS: f32 = 2.6;
const MAX_PUSH_PER_TICK: f32 = 1.6;

/// Difference between two headings, wrapped into `[-PI, PI]`.
#[inline]
pub fn wrap_angle(a: f32) -> f32 {
    (a + PI).rem_euclid(TAU) - PI
}

#[inline]
fn ground_living(sp: Species) -> bool {
    !sp.is_aerial() && !sp.is_aquatic()
}

#[inline]
fn share_domain(a: Species, b: Species) -> bool {
    (ground_living(a) && ground_living(b))
        || (a.is_aquatic() && b.is_aquatic())
        || (a.is_aerial() && b.is_aerial())
}

#[inline]
fn position_valid(planet: &Planet, sp: Species, x: f32, y: f32) -> bool {
    if sp.is_aerial() {
        true
    } else if sp.is_aquatic() {
        planet.is_water_at(x, y)
    } else {
        !planet.is_water_at(x, y)
    }
}

/// Deterministic rest phase derived from id, so herd members do not all stop
/// at the same instant.
#[inline]
fn resting_phase(age_days: f32, id: u64) -> bool {
    let offset = ((id.wrapping_mul(0x9E37_79B1) >> 8) & 0xFFFF) as f32 / 65_536.0
        * REST_PERIOD_DAYS;
    (age_days + offset).rem_euclid(REST_PERIOD_DAYS) < REST_WINDOW_DAYS
}

/// Read-only pose hook: the render pass uses the same rest window as the
/// simulation without duplicating the constants.
#[inline]
pub fn resting_now(age_days: f32, id: u64) -> bool {
    if !age_days.is_finite() {
        return false;
    }
    resting_phase(age_days, id)
}

/// Stable direction used when two animals occupy the exact same point.
#[inline]
fn pair_angle(a: u64, b: u64) -> f32 {
    let h = a
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(17)
        ^ b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    ((h >> 11) & 0xFFFF) as f32 / 65_536.0 * TAU
}

/// Ecological diet trait. This is the species-level equivalent of a diet gene:
/// it decides whether an animal can digest carrion at all and how much of the
/// gross meat energy its gut extracts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DietClass {
    Carnivore,
    Scavenger,
    Omnivore,
    Herbivore,
    Aquatic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Species {
    // v1-v8 species (stable u8 codes 0..=6)
    Deer,
    Bison,
    Boar,
    Wolf,
    Bear,
    Eagle,
    Fish,
    // Deeper ecology species (v9)
    Hare,
    Elk,
    Fox,
    Cougar,
    Vulture,
    Seal,
    Crab,
}

impl Species {
    /// Every species in atlas order. Wildlife textures are addressed by
    /// `Species::index`, so this order is also the sprite-cell map.
    pub const ALL: [Species; 14] = [
        Species::Deer,
        Species::Bison,
        Species::Boar,
        Species::Wolf,
        Species::Bear,
        Species::Eagle,
        Species::Fish,
        Species::Hare,
        Species::Elk,
        Species::Fox,
        Species::Cougar,
        Species::Vulture,
        Species::Seal,
        Species::Crab,
    ];

    pub fn index(self) -> usize {
        match self {
            Species::Deer => 0,
            Species::Bison => 1,
            Species::Boar => 2,
            Species::Wolf => 3,
            Species::Bear => 4,
            Species::Eagle => 5,
            Species::Fish => 6,
            Species::Hare => 7,
            Species::Elk => 8,
            Species::Fox => 9,
            Species::Cougar => 10,
            Species::Vulture => 11,
            Species::Seal => 12,
            Species::Crab => 13,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Species::Deer => "Forest Deer (Herbivore)",
            Species::Bison => "Plains Bison (Herbivore)",
            Species::Boar => "Wild Boar (Omnivore)",
            Species::Wolf => "Timber Wolf (Pack Predator)",
            Species::Bear => "Grizzly Bear (Apex Predator)",
            Species::Eagle => "Sky Eagle (Aerial Fauna)",
            Species::Fish => "Ocean Fish (Marine Fauna)",
            Species::Hare => "Field Hare (Small Prey)",
            Species::Elk => "Highland Elk (Large Herbivore)",
            Species::Fox => "Red Fox (Mesopredator / Scavenger)",
            Species::Cougar => "Mountain Cougar (Apex Ambusher)",
            Species::Vulture => "Carrion Vulture (Aerial Scavenger)",
            Species::Seal => "Coastal Seal (Aquatic Predator)",
            Species::Crab => "Shore Crab (Aquatic Scavenger)",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Species::Deer => "Deer",
            Species::Bison => "Bison",
            Species::Boar => "Boar",
            Species::Wolf => "Wolf",
            Species::Bear => "Bear",
            Species::Eagle => "Eagle",
            Species::Fish => "Fish",
            Species::Hare => "Hare",
            Species::Elk => "Elk",
            Species::Fox => "Fox",
            Species::Cougar => "Cougar",
            Species::Vulture => "Vulture",
            Species::Seal => "Seal",
            Species::Crab => "Crab",
        }
    }

    pub fn common_name(self) -> &'static str {
        match self {
            Species::Deer => "Forest Deer",
            Species::Bison => "Plains Bison",
            Species::Boar => "Wild Boar",
            Species::Wolf => "Timber Wolf",
            Species::Bear => "Grizzly Bear",
            Species::Eagle => "Sky Eagle",
            Species::Fish => "Ocean Fish",
            Species::Hare => "Field Hare",
            Species::Elk => "Highland Elk",
            Species::Fox => "Red Fox",
            Species::Cougar => "Mountain Cougar",
            Species::Vulture => "Carrion Vulture",
            Species::Seal => "Coastal Seal",
            Species::Crab => "Shore Crab",
        }
    }

    pub fn diet_label(self) -> &'static str {
        match self {
            Species::Deer | Species::Bison | Species::Hare | Species::Elk => "Herbivore",
            Species::Boar => "Omnivore",
            Species::Wolf | Species::Fox | Species::Cougar | Species::Bear | Species::Seal => {
                "Carnivore"
            }
            Species::Eagle => "Carnivore (aerial)",
            Species::Vulture => "Scavenger (aerial)",
            Species::Fish => "Aquatic feeder",
            Species::Crab => "Scavenger (aquatic)",
        }
    }

    /// Diet trait used by the carrion model. It is deliberately separate from
    /// the display label so ecology code never parses UI strings.
    pub fn diet_class(self) -> DietClass {
        match self {
            Species::Deer | Species::Bison | Species::Hare | Species::Elk => DietClass::Herbivore,
            Species::Boar => DietClass::Omnivore,
            Species::Wolf | Species::Bear | Species::Cougar | Species::Eagle | Species::Seal => {
                DietClass::Carnivore
            }
            Species::Fox | Species::Vulture | Species::Crab => DietClass::Scavenger,
            Species::Fish => DietClass::Aquatic,
        }
    }

    /// Fraction of the gross energy in a bite of carrion that this diet can
    /// actually extract. Scavenger guts tolerate rot and bone-picking best;
    /// carnivores are efficient but lose more to decay; omnivores are
    /// generalists; herbivores cannot live on meat and get almost nothing.
    pub fn carrion_efficiency(self) -> f32 {
        match self.diet_class() {
            DietClass::Scavenger => 0.95,
            DietClass::Carnivore => 0.82,
            DietClass::Omnivore => 0.62,
            DietClass::Herbivore => 0.04,
            DietClass::Aquatic => 0.08,
        }
    }

    /// Whether this animal actively looks for carrion. Herbivores do not:
    /// their digestive trait makes it a starvation snack, not a food source.
    /// Humans are not part of this trait system: their existing hunt path
    /// already yields food and `BeingsWorld` has no butchery stage, so no
    /// human carrion route is invented here.
    pub fn seeks_carrion(self) -> bool {
        self.carrion_efficiency() >= 0.5
    }

    pub fn group_noun(self) -> &'static str {
        match self {
            Species::Deer | Species::Bison | Species::Boar | Species::Hare | Species::Elk => "Herd",
            Species::Wolf => "Pack",
            Species::Fox => "Skulk",
            Species::Cougar => "Cougar territory",
            Species::Bear => "Bear group",
            Species::Eagle => "Flock",
            Species::Vulture => "Wake",
            Species::Fish | Species::Seal => "School",
            Species::Crab => "Shoal",
        }
    }

    pub fn is_herbivore_prey(self) -> bool {
        matches!(
            self,
            Species::Deer | Species::Bison | Species::Boar | Species::Hare | Species::Elk
        )
    }

    /// True carnivores. Seals are aquatic but still occupy the predator tier.
    pub fn is_predator(self) -> bool {
        matches!(
            self,
            Species::Wolf | Species::Bear | Species::Fox | Species::Cougar | Species::Seal
        )
    }

    /// Everything that actively hunts (includes the fish-hunting eagle).
    pub fn is_hunter(self) -> bool {
        self.is_predator() || self == Species::Eagle
    }

    pub fn is_scavenger(self) -> bool {
        matches!(
            self,
            Species::Fox | Species::Bear | Species::Vulture | Species::Crab
        )
    }

    pub fn is_apex(self) -> bool {
        matches!(self, Species::Bear | Species::Cougar)
    }

    pub fn is_aquatic(self) -> bool {
        matches!(self, Species::Fish | Species::Seal | Species::Crab)
    }

    pub fn is_aerial(self) -> bool {
        matches!(self, Species::Eagle | Species::Vulture)
    }

    /// Can `self` attack `prey`? This is the real food web, not a binary
    /// herbivore/carnivore flag.
    pub fn can_hunt(self, prey: Species) -> bool {
        if !prey.is_herbivore_prey() && !prey.is_aquatic() {
            return false;
        }
        match self {
            Species::Wolf => matches!(
                prey,
                Species::Hare | Species::Deer | Species::Boar | Species::Elk | Species::Bison
            ),
            Species::Fox => matches!(prey, Species::Hare | Species::Boar),
            Species::Cougar => matches!(
                prey,
                Species::Hare | Species::Deer | Species::Boar | Species::Elk | Species::Bison
            ),
            Species::Bear => matches!(
                prey,
                Species::Hare
                    | Species::Deer
                    | Species::Boar
                    | Species::Elk
                    | Species::Bison
                    | Species::Fish
            ),
            Species::Seal => matches!(prey, Species::Fish | Species::Crab),
            Species::Eagle => matches!(prey, Species::Fish | Species::Hare | Species::Crab),
            _ => false,
        }
    }

    /// Medium compatibility for a chase. A wolf cannot swim after a fish, but
    /// an eagle or a shoreline bear can take one.
    pub fn shares_hunting_medium(self, prey: Species) -> bool {
        if prey.is_aquatic() {
            self.is_aquatic() || self.is_aerial() || self == Species::Bear
        } else {
            !self.is_aquatic()
        }
    }

    /// Target group size used when spawning and for leader-follow cohesion.
    /// 1 means solitary (no stored herd id).
    pub fn herd_size(self) -> usize {
        match self {
            Species::Deer => 8,
            Species::Bison => 10,
            Species::Boar => 5,
            Species::Hare => 7,
            Species::Elk => 6,
            Species::Wolf => 6,
            Species::Fox => 1,
            Species::Cougar => 1,
            Species::Bear => 1,
            Species::Eagle => 3,
            Species::Vulture => 3,
            Species::Fish => 10,
            Species::Seal => 4,
            Species::Crab => 5,
        }
    }

    pub fn forms_herd(self) -> bool {
        self.herd_size() > 1
    }

    pub fn max_health(self) -> f32 {
        match self {
            Species::Deer => 70.0,
            Species::Bison => 140.0,
            Species::Boar => 90.0,
            Species::Hare => 38.0,
            Species::Elk => 130.0,
            Species::Wolf => 82.0,
            Species::Fox => 44.0,
            Species::Cougar => 104.0,
            Species::Bear => 168.0,
            Species::Eagle => 38.0,
            Species::Vulture => 32.0,
            Species::Fish => 24.0,
            Species::Seal => 96.0,
            Species::Crab => 30.0,
        }
    }

    pub fn body_mass(self) -> f32 {
        match self {
            Species::Deer => 42.0,
            Species::Bison => 128.0,
            Species::Boar => 54.0,
            Species::Hare => 6.0,
            Species::Elk => 108.0,
            Species::Wolf => 32.0,
            Species::Fox => 8.0,
            Species::Cougar => 48.0,
            Species::Bear => 150.0,
            Species::Eagle => 3.0,
            Species::Vulture => 3.0,
            Species::Fish => 4.0,
            Species::Seal => 54.0,
            Species::Crab => 2.0,
        }
    }

    pub fn attack_power(self) -> f32 {
        match self {
            Species::Wolf => 16.0,
            Species::Fox => 6.0,
            Species::Cougar => 26.0,
            Species::Bear => 32.0,
            Species::Seal => 12.0,
            Species::Eagle => 4.0,
            _ => 0.0,
        }
    }

    /// How hard the prey fights back when a hunt fails.
    pub fn defense(self) -> f32 {
        match self {
            Species::Bison | Species::Elk => 0.26,
            Species::Boar => 0.15,
            Species::Deer => 0.07,
            Species::Seal => 0.10,
            Species::Crab => 0.04,
            Species::Hare | Species::Fish => 0.0,
            _ => 0.0,
        }
    }

    pub fn mature_age(self) -> f32 {
        match self {
            Species::Hare => 8.0,
            Species::Fish | Species::Crab | Species::Vulture => 14.0,
            Species::Fox => 14.0,
            Species::Deer | Species::Boar | Species::Eagle | Species::Seal => 20.0,
            Species::Wolf | Species::Cougar => 26.0,
            Species::Bison | Species::Elk => 30.0,
            Species::Bear => 40.0,
        }
    }

    pub fn max_age(self) -> f32 {
        match self {
            Species::Hare => 60.0,
            Species::Fish | Species::Crab => 90.0,
            Species::Vulture => 150.0,
            Species::Fox => 120.0,
            Species::Deer | Species::Boar => 190.0,
            Species::Eagle | Species::Seal => 200.0,
            Species::Wolf => 220.0,
            Species::Bison | Species::Elk => 240.0,
            Species::Cougar => 230.0,
            Species::Bear => 260.0,
        }
    }

    pub fn graze_rate(self) -> f32 {
        match self {
            Species::Hare => 0.72,
            Species::Deer => 1.0,
            Species::Bison => 1.05,
            Species::Elk => 1.12,
            Species::Boar => 1.2,
            _ => 1.0,
        }
    }

    /// Base movement speed in tiles/day. `pressed` covers hunting/fleeing.
    pub fn speed(self, pressed: bool) -> f32 {
        match (self, pressed) {
            (Species::Eagle, _) => 16.0,
            (Species::Vulture, _) => 13.0,
            (Species::Fish, _) => 7.0,
            (Species::Seal, true) => 12.0,
            (Species::Seal, false) => 8.0,
            (Species::Crab, _) => 3.0,
            (Species::Hare, true) => 16.0,
            (Species::Hare, false) => 9.0,
            (Species::Deer, true) => 14.0,
            (Species::Deer, false) => 8.0,
            (Species::Bison, true) => 11.0,
            (Species::Bison, false) => 6.0,
            (Species::Boar, true) => 11.5,
            (Species::Boar, false) => 7.0,
            (Species::Elk, true) => 12.5,
            (Species::Elk, false) => 7.0,
            (Species::Wolf, true) => 16.0,
            (Species::Wolf, false) => 9.0,
            (Species::Fox, true) => 14.0,
            (Species::Fox, false) => 8.0,
            (Species::Cougar, true) => 17.0,
            (Species::Cougar, false) => 8.5,
            (Species::Bear, true) => 12.5,
            (Species::Bear, false) => 7.0,
        }
    }

    /// LOD marker colour (r, g, b) and tile radius used below sprite zoom.
    pub fn lod_marker(self) -> ([u8; 3], f32) {
        match self {
            Species::Deer => ([205, 155, 92], 0.30),
            Species::Bison => ([138, 92, 56], 0.38),
            Species::Boar => ([156, 102, 82], 0.28),
            Species::Wolf => ([190, 200, 215], 0.32),
            Species::Bear => ([112, 68, 42], 0.40),
            Species::Eagle => ([240, 225, 180], 0.28),
            Species::Fish => ([90, 220, 235], 0.24),
            Species::Hare => ([214, 198, 168], 0.22),
            Species::Elk => ([158, 118, 74], 0.36),
            Species::Fox => ([232, 138, 66], 0.27),
            Species::Cougar => ([206, 168, 112], 0.34),
            Species::Vulture => ([132, 106, 88], 0.29),
            Species::Seal => ([150, 164, 176], 0.30),
            Species::Crab => ([226, 104, 72], 0.22),
        }
    }

    /// Spawn preference. Aerial species ignore it; aquatic species are gated by
    /// water first.
    pub fn prefers_biome(self, b: Biome) -> bool {
        match self {
            Species::Deer => matches!(
                b,
                Biome::Forest | Biome::Grassland | Biome::Taiga | Biome::Savanna
            ),
            Species::Bison => matches!(b, Biome::Grassland | Biome::Savanna | Biome::Beach),
            Species::Boar => matches!(
                b,
                Biome::Forest | Biome::Taiga | Biome::Grassland | Biome::Savanna
            ),
            Species::Hare => matches!(
                b,
                Biome::Grassland | Biome::Savanna | Biome::Beach | Biome::Forest
            ),
            Species::Elk => matches!(b, Biome::Forest | Biome::Taiga | Biome::Tundra | Biome::Mountain),
            Species::Wolf => matches!(
                b,
                Biome::Forest | Biome::Taiga | Biome::Tundra | Biome::Grassland | Biome::Mountain
            ),
            Species::Fox => matches!(
                b,
                Biome::Forest | Biome::Grassland | Biome::Taiga | Biome::Tundra | Biome::Beach
            ),
            Species::Cougar => matches!(b, Biome::Forest | Biome::Mountain | Biome::Taiga),
            Species::Bear => matches!(
                b,
                Biome::Taiga | Biome::Forest | Biome::Mountain | Biome::Tundra
            ),
            Species::Eagle | Species::Vulture => true,
            Species::Fish | Species::Seal | Species::Crab => b.is_water(),
        }
    }

    /// Personal-space radius in tiles. Used both for soft separation steering
    /// and, scaled down, for hard overlap resolution.
    pub fn personal_space(self) -> f32 {
        match self {
            Species::Bison | Species::Bear => 3.2,
            Species::Wolf => 2.4,
            Species::Eagle => 2.0,
            Species::Fish => 1.6,
            _ => 2.2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaunaState {
    Wandering,
    Foraging,
    Hunting,
    Fleeing,
    Soaring,
    Swimming,
    Herding,
}

impl FaunaState {
    pub fn name(self) -> &'static str {
        match self {
            FaunaState::Wandering => "Wandering",
            FaunaState::Foraging => "Foraging",
            FaunaState::Hunting => "Hunting",
            FaunaState::Fleeing => "Fleeing",
            FaunaState::Soaring => "Soaring",
            FaunaState::Swimming => "Swimming",
            FaunaState::Herding => "Moving with the herd",
        }
    }
}

/// A decaying carcass left by a successful hunt. Carcasses are a bounded
/// resource (see `MAX_CARCASSES`) that carrion eaters convert back into energy.
///
/// Only `x`, `y`, `biomass` and `decay_days` are persisted (v9+). The rot
/// stage and remaining meat energy are derived from those fields, so the
/// carcass remains fully save-compatible without a new version.
#[derive(Clone, Copy, Debug)]
pub struct Carcass {
    pub x: f32,
    pub y: f32,
    pub biomass: f32,
    /// Days of carrion lifetime remaining. Fresh animals start at
    /// [`CARCASS_LIFETIME_DAYS`]; loading clamps older, longer-lived saves.
    pub decay_days: f32,
}

/// Hard cap on standing carcasses. Old carcasses are recycled first, so memory
/// and per-tick scavenging cost stay flat no matter how long the world runs.
pub const MAX_CARCASSES: usize = 128;

/// Total lifetime of a carcass from fresh kill to bare bones. Predators and
/// scavengers can only extract meat while `freshness()` is positive.
pub const CARCASS_LIFETIME_DAYS: f32 = 9.0;
/// Gross energy per unit of perfectly fresh biomass. Diet efficiency is
/// applied on top of this, so a herbivore gains almost nothing. 3.2 preserves
/// the energy density the pre-diet scavenging model already used.
pub const CARCASS_ENERGY_PER_BIOMASS: f32 = 3.2;
/// Maximum biomass one animal strips from a carcass in one simulated day.
pub const CARCASS_BITE_BIOMASS_PER_DAY: f32 = 18.0;
/// Carcasses smaller than this are no longer worth tracking or drawing.
pub const CARCASS_MIN_BIOMASS: f32 = 0.4;
/// Passive mass loss (drying, insects, microbes) per simulated day.
pub const CARCASS_ROT_BIOMASS_PER_DAY: f32 = 0.02;
/// How far a hungry carrion eater can smell a carcass.
pub const CARCASS_SCENT_RADIUS: f32 = 90.0;
/// How close an animal must be to actually take a bite.
pub const CARCASS_FEED_RADIUS: f32 = 16.0;

/// Visible decay class. Fresh meat is worth the most, then turning, then
/// rotten; bones are a visual remnant with no food value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CarcassStage {
    Fresh,
    Turning,
    Rotten,
    Bones,
}

impl CarcassStage {
    /// Stage boundaries in days since death. NaNs are treated as fresh so a
    /// corrupt value cannot panic or make an edible carcass invisible.
    pub fn from_age(age_days: f32) -> Self {
        let age = if age_days.is_finite() {
            age_days.max(0.0)
        } else {
            0.0
        };
        if age < 1.5 {
            Self::Fresh
        } else if age < 4.5 {
            Self::Turning
        } else if age < 7.0 {
            Self::Rotten
        } else {
            Self::Bones
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Fresh => "fresh carcass",
            Self::Turning => "turning carcass",
            Self::Rotten => "rotten carcass",
            Self::Bones => "bones",
        }
    }
}

impl Carcass {
    /// Days since death, clamped to the current carcass lifetime. The clamp
    /// migrates old saves that stored a 90-day decay budget: they load as
    /// fresh carrion instead of staying edible for months.
    pub fn age_days(&self) -> f32 {
        let decay = if self.decay_days.is_finite() {
            self.decay_days
        } else {
            0.0
        };
        (CARCASS_LIFETIME_DAYS - decay).clamp(0.0, CARCASS_LIFETIME_DAYS)
    }

    pub fn stage(&self) -> CarcassStage {
        CarcassStage::from_age(self.age_days())
    }

    /// Fraction of fresh meat energy still available. It stays at 1.0 for the
    /// first day and a half, falls to 0.65 while turning, then to zero when
    /// only bones remain.
    pub fn freshness(&self) -> f32 {
        let age = self.age_days();
        if age < 1.5 {
            1.0
        } else if age < 4.5 {
            1.0 - 0.35 * ((age - 1.5) / 3.0)
        } else if age < 7.0 {
            0.65 - 0.65 * ((age - 4.5) / 2.5)
        } else {
            0.0
        }
    }

    /// Gross edible energy left in the carcass at its current decay stage.
    pub fn meat_energy(&self) -> f32 {
        self.biomass.max(0.0) * CARCASS_ENERGY_PER_BIOMASS * self.freshness()
    }

    /// True while the carcass can still feed something. Bones are kept for
    /// their visual decay stage but yield no free food.
    pub fn is_edible(&self) -> bool {
        self.meat_energy() >= 0.5
    }

    /// True when the carcass has rotted or been stripped away entirely.
    pub fn is_gone(&self) -> bool {
        self.biomass <= CARCASS_MIN_BIOMASS || !(self.decay_days > 0.0)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Neighbor {
    pub idx: usize,
    pub dx: f32,
    pub dy: f32,
    pub d2: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HerdNeighbors {
    /// Nearest member of the same stored herd.
    pub nearest: Option<Neighbor>,
    /// Nearest same-herd member with a lower id. This is the leader under the
    /// deterministic "lowest id leads" rule.
    pub leader: Option<Neighbor>,
    /// Nearest opposite-sex conspecific, used for breeding.
    pub mate: Option<Neighbor>,
}

/// Zero-allocation Spatial Hash Grid for O(1) neighbor queries across thousands of agents.
pub struct SpatialGrid {
    pub cell_size: f32,
    pub cols: usize,
    pub rows: usize,
    pub heads: Vec<i32>,
    pub next: Vec<i32>,
}

impl SpatialGrid {
    pub fn new(world_w: usize, world_h: usize, cell_size: f32) -> Self {
        let cols = ((world_w as f32) / cell_size).ceil() as usize;
        let rows = ((world_h as f32) / cell_size).ceil() as usize;
        Self {
            cell_size,
            cols,
            rows,
            heads: vec![-1; cols * rows],
            next: Vec::new(),
        }
    }

    pub fn rebuild(&mut self, xs: &[f32], ys: &[f32]) {
        self.heads.fill(-1);
        self.next.resize(xs.len(), -1);
        self.next.fill(-1);

        for i in 0..xs.len() {
            let cx =
                ((xs[i] / self.cell_size).floor() as i32).rem_euclid(self.cols as i32) as usize;
            let cy =
                ((ys[i] / self.cell_size).floor() as i32).clamp(0, (self.rows - 1) as i32) as usize;
            let cell = cy * self.cols + cx;
            self.next[i] = self.heads[cell];
            self.heads[cell] = i as i32;
        }
    }

    #[inline]
    pub fn wrapped_dx(x1: f32, x2: f32) -> f32 {
        let mut dx = x2 - x1;
        let half = GRID_W as f32 * 0.5;
        if dx > half {
            dx -= GRID_W as f32;
        } else if dx < -half {
            dx += GRID_W as f32;
        }
        dx
    }

    /// Nearest animal that can actually hunt `prey`.
    pub fn query_threat(
        &self,
        self_idx: usize,
        qx: f32,
        qy: f32,
        radius: f32,
        xs: &[f32],
        ys: &[f32],
        species: &[Species],
        prey: Species,
    ) -> Option<(usize, f32, f32, f32)> {
        let cell_r = (radius / self.cell_size).ceil() as i32;
        let cx0 = (qx / self.cell_size).floor() as i32;
        let cy0 = (qy / self.cell_size).floor() as i32;
        let r2 = radius * radius;
        let mut best: Option<(usize, f32, f32, f32)> = None;
        let mut best_d2 = r2;

        for dy in -cell_r..=cell_r {
            let cy = cy0 + dy;
            if cy < 0 || cy >= self.rows as i32 {
                continue;
            }
            for dx in -cell_r..=cell_r {
                let cx = (cx0 + dx).rem_euclid(self.cols as i32) as usize;
                let mut cur = self.heads[(cy as usize) * self.cols + cx];
                while cur >= 0 {
                    let idx = cur as usize;
                    cur = self.next[idx];
                    if idx == self_idx {
                        continue;
                    }
                    let hunter = species[idx];
                    if !hunter.is_hunter()
                        || !hunter.can_hunt(prey)
                        || !hunter.shares_hunting_medium(prey)
                    {
                        continue;
                    }
                    let ddx = Self::wrapped_dx(qx, xs[idx]);
                    let ddy = ys[idx] - qy;
                    let d2 = ddx * ddx + ddy * ddy;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best = Some((idx, ddx, ddy, d2));
                    }
                }
            }
        }
        best
    }

    /// Legacy neighbor query kept for the human foraging/hunting brain:
    /// `want_predator == false` finds herbivore prey, `true` finds any hunter.
    #[allow(clippy::too_many_arguments)]
    pub fn query_nearest_prey(
        &self,
        self_idx: usize,
        qx: f32,
        qy: f32,
        radius: f32,
        xs: &[f32],
        ys: &[f32],
        species: &[Species],
        want_predator: bool,
    ) -> Option<(usize, f32, f32, f32)> {
        let cell_r = (radius / self.cell_size).ceil() as i32;
        let cx0 = (qx / self.cell_size).floor() as i32;
        let cy0 = (qy / self.cell_size).floor() as i32;
        let r2 = radius * radius;
        let mut best: Option<(usize, f32, f32, f32)> = None;
        let mut best_d2 = r2;
        for dy in -cell_r..=cell_r {
            let cy = cy0 + dy;
            if cy < 0 || cy >= self.rows as i32 {
                continue;
            }
            for dx in -cell_r..=cell_r {
                let cx = (cx0 + dx).rem_euclid(self.cols as i32) as usize;
                let mut cur = self.heads[(cy as usize) * self.cols + cx];
                while cur >= 0 {
                    let idx = cur as usize;
                    cur = self.next[idx];
                    if idx == self_idx {
                        continue;
                    }
                    let matches = if want_predator {
                        species[idx].is_hunter()
                    } else {
                        species[idx].is_herbivore_prey()
                    };
                    if !matches {
                        continue;
                    }
                    let ddx = Self::wrapped_dx(qx, xs[idx]);
                    let ddy = ys[idx] - qy;
                    let d2 = ddx * ddx + ddy * ddy;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best = Some((idx, ddx, ddy, d2));
                    }
                }
            }
        }
        best
    }

    /// Best prey for `hunter`. Distance is weighted by prey health, so injured
    /// animals are selected first, exactly as real predators cull the weak.
    #[allow(clippy::too_many_arguments)]
    pub fn query_prey_for(
        &self,
        self_idx: usize,
        qx: f32,
        qy: f32,
        radius: f32,
        xs: &[f32],
        ys: &[f32],
        species: &[Species],
        health: &[f32],
        max_health: &[f32],
        hunter: Species,
    ) -> Option<(usize, f32, f32, f32)> {
        let cell_r = (radius / self.cell_size).ceil() as i32;
        let cx0 = (qx / self.cell_size).floor() as i32;
        let cy0 = (qy / self.cell_size).floor() as i32;
        let r2 = radius * radius;
        let mut best: Option<(usize, f32, f32, f32)> = None;
        let mut best_score = f32::MAX;

        for dy in -cell_r..=cell_r {
            let cy = cy0 + dy;
            if cy < 0 || cy >= self.rows as i32 {
                continue;
            }
            for dx in -cell_r..=cell_r {
                let cx = (cx0 + dx).rem_euclid(self.cols as i32) as usize;
                let mut cur = self.heads[(cy as usize) * self.cols + cx];
                while cur >= 0 {
                    let idx = cur as usize;
                    cur = self.next[idx];
                    if idx == self_idx {
                        continue;
                    }
                    let prey = species[idx];
                    if !hunter.can_hunt(prey) || !hunter.shares_hunting_medium(prey) {
                        continue;
                    }
                    if health.get(idx).copied().unwrap_or(0.0) <= 0.0 {
                        continue;
                    }
                    let ddx = Self::wrapped_dx(qx, xs[idx]);
                    let ddy = ys[idx] - qy;
                    let d2 = ddx * ddx + ddy * ddy;
                    if d2 > r2 {
                        continue;
                    }
                    let hp = (health[idx] / max_health.get(idx).copied().unwrap_or(1.0).max(0.001))
                        .clamp(0.0, 1.0);
                    let score = d2 * (0.55 + 0.95 * hp);
                    if score < best_score {
                        best_score = score;
                        best = Some((idx, ddx, ddy, d2));
                    }
                }
            }
        }
        best
    }

    /// Visit every cached neighbour within `radius` of `(qx, qy)`.
    ///
    /// The callback receives `(index, dx, dy, d2)` with world-wrapped `dx`.
    /// Iteration order is the deterministic grid/cell/chain order used by
    /// `rebuild`, so steering sums are reproducible frame to frame.
    pub fn for_each_neighbor<F>(
        &self,
        self_idx: usize,
        qx: f32,
        qy: f32,
        radius: f32,
        xs: &[f32],
        ys: &[f32],
        mut visit: F,
    ) where
        F: FnMut(usize, f32, f32, f32),
    {
        let cell_r = (radius / self.cell_size).ceil() as i32;
        let cx0 = (qx / self.cell_size).floor() as i32;
        let cy0 = (qy / self.cell_size).floor() as i32;
        let r2 = radius * radius;
        let cols = self.cols as i32;
        for dy in -cell_r..=cell_r {
            let cy = cy0 + dy;
            if cy < 0 || cy >= self.rows as i32 {
                continue;
            }
            for dx in -cell_r..=cell_r {
                let cx = (cx0 + dx).rem_euclid(cols) as usize;
                let mut cur = self.heads[(cy as usize) * self.cols + cx];
                while cur >= 0 {
                    let idx = cur as usize;
                    cur = self.next[idx];
                    if idx == self_idx {
                        continue;
                    }
                    let ddx = Self::wrapped_dx(qx, xs[idx]);
                    let ddy = ys[idx] - qy;
                    let d2 = ddx * ddx + ddy * ddy;
                    if d2 <= r2 {
                        visit(idx, ddx, ddy, d2);
                    }
                }
            }
        }
    }

    /// Stored-herd lookup used for leader-follow cohesion plus nearest
    /// opposite-sex conspecific for breeding.
    #[allow(clippy::too_many_arguments)]
    pub fn query_herd_neighbors(
        &self,
        self_idx: usize,
        qx: f32,
        qy: f32,
        radius: f32,
        xs: &[f32],
        ys: &[f32],
        species: &[Species],
        ids: &[u64],
        herd_ids: &[u32],
        sexes: &[u8],
        self_species: Species,
        self_herd: u32,
        self_sex: u8,
    ) -> HerdNeighbors {
        let cell_r = (radius / self.cell_size).ceil() as i32;
        let cx0 = (qx / self.cell_size).floor() as i32;
        let cy0 = (qy / self.cell_size).floor() as i32;
        let r2 = radius * radius;
        let mut out = HerdNeighbors::default();
        let mut best_near = r2;
        let mut best_leader = r2;
        let mut best_mate = r2;

        for dy in -cell_r..=cell_r {
            let cy = cy0 + dy;
            if cy < 0 || cy >= self.rows as i32 {
                continue;
            }
            for dx in -cell_r..=cell_r {
                let cx = (cx0 + dx).rem_euclid(self.cols as i32) as usize;
                let mut cur = self.heads[(cy as usize) * self.cols + cx];
                while cur >= 0 {
                    let idx = cur as usize;
                    cur = self.next[idx];
                    if idx == self_idx || species[idx] != self_species {
                        continue;
                    }
                    let ddx = Self::wrapped_dx(qx, xs[idx]);
                    let ddy = ys[idx] - qy;
                    let d2 = ddx * ddx + ddy * ddy;
                    if d2 > r2 {
                        continue;
                    }
                    if self_herd != 0 && herd_ids[idx] == self_herd {
                        if d2 < best_near {
                            best_near = d2;
                            out.nearest = Some(Neighbor {
                                idx,
                                dx: ddx,
                                dy: ddy,
                                d2,
                            });
                        }
                        if ids[idx] < ids[self_idx] && d2 < best_leader {
                            best_leader = d2;
                            out.leader = Some(Neighbor {
                                idx,
                                dx: ddx,
                                dy: ddy,
                                d2,
                            });
                        }
                    }
                    if sexes[idx] != self_sex && d2 < best_mate {
                        best_mate = d2;
                        out.mate = Some(Neighbor {
                            idx,
                            dx: ddx,
                            dy: ddy,
                            d2,
                        });
                    }
                }
            }
        }
        out
    }

    /// First agent within `radius` matching `predicate`. Used for carcass
    /// feeding without scanning every agent.
    pub fn first_within<F: Fn(usize) -> bool>(
        &self,
        px: f32,
        py: f32,
        radius: f32,
        xs: &[f32],
        ys: &[f32],
        predicate: F,
    ) -> Option<usize> {
        let cell_r = (radius / self.cell_size).ceil() as i32;
        let cx0 = (px / self.cell_size).floor() as i32;
        let cy0 = (py / self.cell_size).floor() as i32;
        let r2 = radius * radius;
        for dy in -cell_r..=cell_r {
            let cy = cy0 + dy;
            if cy < 0 || cy >= self.rows as i32 {
                continue;
            }
            for dx in -cell_r..=cell_r {
                let cx = (cx0 + dx).rem_euclid(self.cols as i32) as usize;
                let mut cur = self.heads[(cy as usize) * self.cols + cx];
                while cur >= 0 {
                    let idx = cur as usize;
                    cur = self.next[idx];
                    if !predicate(idx) {
                        continue;
                    }
                    let ddx = Self::wrapped_dx(px, xs[idx]);
                    let ddy = ys[idx] - py;
                    if ddx * ddx + ddy * ddy <= r2 {
                        return Some(idx);
                    }
                }
            }
        }
        None
    }
}

#[derive(Clone, Debug)]
pub struct FaunaSnapshot {
    pub id: u64,
    pub species: Species,
    pub x: f32,
    pub y: f32,
    pub energy: f32,
    pub max_energy: f32,
    pub health: f32,
    pub max_health: f32,
    pub hunger: f32,
    pub sex: u8,
    pub herd_id: u32,
    pub disease: f32,
    pub age_days: f32,
    pub generation: u32,
    pub state: FaunaState,
}

struct AgentDecision {
    /// Desired unit direction after terrain avoidance, before smoothing.
    dir_x: f32,
    dir_y: f32,
    state: FaunaState,
    prey_target: Option<usize>,
    mate_target: Option<usize>,
    packed: bool,
    /// Grazing/resting: hold heading and speed, do not advance the gait.
    idle: bool,
}

macro_rules! fauna_rows_swap {
    ($s:expr, $a:expr, $b:expr) => {{
        $s.ids.swap($a, $b);
        $s.species.swap($a, $b);
        $s.x.swap($a, $b);
        $s.y.swap($a, $b);
        $s.vx.swap($a, $b);
        $s.vy.swap($a, $b);
        $s.energy.swap($a, $b);
        $s.max_energy.swap($a, $b);
        $s.health.swap($a, $b);
        $s.max_health.swap($a, $b);
        $s.hunger.swap($a, $b);
        $s.sex.swap($a, $b);
        $s.herd_id.swap($a, $b);
        $s.disease.swap($a, $b);
        $s.age_days.swap($a, $b);
        $s.generation.swap($a, $b);
        $s.state.swap($a, $b);
        $s.heading.swap($a, $b);
        $s.facing.swap($a, $b);
        $s.walk_phase.swap($a, $b);
        $s.moving.swap($a, $b);
        $s.cohort_region.swap($a, $b);
    }};
}

macro_rules! fauna_rows_pop {
    ($s:expr) => {{
        let _ = $s.ids.pop();
        let _ = $s.species.pop();
        let _ = $s.x.pop();
        let _ = $s.y.pop();
        let _ = $s.vx.pop();
        let _ = $s.vy.pop();
        let _ = $s.energy.pop();
        let _ = $s.max_energy.pop();
        let _ = $s.health.pop();
        let _ = $s.max_health.pop();
        let _ = $s.hunger.pop();
        let _ = $s.sex.pop();
        let _ = $s.herd_id.pop();
        let _ = $s.disease.pop();
        let _ = $s.age_days.pop();
        let _ = $s.generation.pop();
        let _ = $s.state.pop();
        let _ = $s.heading.pop();
        let _ = $s.facing.pop();
        let _ = $s.walk_phase.pop();
        let _ = $s.moving.pop();
        let _ = $s.cohort_region.pop();
    }};
}

pub struct FaunaWorld {
    pub ids: Vec<u64>,
    pub species: Vec<Species>,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub vx: Vec<f32>,
    pub vy: Vec<f32>,
    pub energy: Vec<f32>,
    pub max_energy: Vec<f32>,
    /// Injury/vitality pool, deliberately separate from energy. Energy is
    /// fuel; health is tissue. An animal can be starving but unhurt, or full
    /// of energy and bleeding out from a failed hunt.
    pub health: Vec<f32>,
    pub max_health: Vec<f32>,
    /// 0 = satiated, 1 = starving. Mirrors energy but is persisted and shown
    /// as its own need.
    pub hunger: Vec<f32>,
    /// 0 = female, 1 = male. Breeding needs both, not one well-fed animal.
    pub sex: Vec<u8>,
    /// Stored herd/pack/school id, 0 for solitary animals. The lowest id in a
    /// group is the leader; followers steer toward that stored group.
    pub herd_id: Vec<u32>,
    /// 0..1 parasite/disease burden. Crowding and starvation raise it; it
    /// drains health independently of food.
    pub disease: Vec<f32>,
    pub age_days: Vec<f32>,
    pub generation: Vec<u32>,
    pub state: Vec<FaunaState>,

    /// Bounded carrion pool shared by vultures, foxes, crabs and bears.
    pub carcasses: Vec<Carcass>,
    /// Smoothed heading (radians). Only updated while the animal is actually
    /// steering; idle animals keep the last heading instead of jittering.
    pub heading: Vec<f32>,
    /// Sprite mirror with hysteresis: `-1` faces left, `+1` faces right.
    pub facing: Vec<i8>,
    /// Gait phase; advances only with real displacement.
    pub walk_phase: Vec<f32>,
    /// True when the animal displaced this tick (drives the gait / bob).
    pub moving: Vec<bool>,

    pub spatial: SpatialGrid,
    /// Fine separation grid. The main 16-tile grid is right for sight and
    /// hunting, but a body-radius push only needs nearby rows; reusing the
    /// coarse grid made every dense herd scan hundreds of distant animals.
    separation: SpatialGrid,
    decisions: Vec<AgentDecision>,

    pub next_id: u64,
    pub next_herd_id: u32,
    rng: StdRng,

    pub herbivore_count: usize,
    pub predator_count: usize,
    pub aquatic_aerial_count: usize,
    pub scavenger_count: usize,
    pub total_births: u64,
    pub total_deaths: u64,
    pub total_predation_kills: u64,
    pub total_scavenge_events: u64,
    pub total_disease_deaths: u64,
    pub last_step_ms: f32,

    /// Test/authoring hook. Real games keep the last-resort founder rescue on
    /// so a random extinction cannot wipe a niche permanently; controlled
    /// experiments turn it off to measure predation honestly.
    pub founder_rescue: bool,
    /// Number of animals injected by the last-resort founder rescue. A
    /// long-run report counts these so a green run cannot hide free spawn.
    pub founder_rescues: u64,

    /// LOD state per agent: `ACTIVE_REGION` for a fully simulated row,
    /// otherwise the coarse region it is parked in.
    pub cohort_region: Vec<u16>,
    pub active_count: usize,
    pub cohort_transition_budget: usize,
    pub cohort_reconcile_budget: usize,
    pub cohort_revision_seen: u64,
    pub cohort_births: u64,
    pub cohort_deaths: u64,
    pub cohort_lod_enabled: bool,
    /// Hard ceiling on fully simulated animals. `0` means unlimited (the
    /// historical camera-only LOD). A live large world can keep both kingdoms
    /// inside a bounded cognition budget regardless of zoom.
    pub max_active_cognition: usize,
}

impl FaunaWorld {
    pub fn new(
        seed: u64,
        planet: &Planet,
        initial_herbivores: usize,
        initial_predators: usize,
    ) -> Self {
        let mut world = Self {
            ids: Vec::with_capacity(12000),
            species: Vec::with_capacity(12000),
            x: Vec::with_capacity(12000),
            y: Vec::with_capacity(12000),
            vx: Vec::with_capacity(12000),
            vy: Vec::with_capacity(12000),
            energy: Vec::with_capacity(12000),
            max_energy: Vec::with_capacity(12000),
            health: Vec::with_capacity(12000),
            max_health: Vec::with_capacity(12000),
            hunger: Vec::with_capacity(12000),
            sex: Vec::with_capacity(12000),
            herd_id: Vec::with_capacity(12000),
            disease: Vec::with_capacity(12000),
            age_days: Vec::with_capacity(12000),
            generation: Vec::with_capacity(12000),
            state: Vec::with_capacity(12000),
            carcasses: Vec::with_capacity(MAX_CARCASSES),
            heading: Vec::with_capacity(12000),
            facing: Vec::with_capacity(12000),
            walk_phase: Vec::with_capacity(12000),
            moving: Vec::with_capacity(12000),
            spatial: SpatialGrid::new(GRID_W, GRID_H, 16.0),
            separation: SpatialGrid::new(GRID_W, GRID_H, 4.0),
            decisions: Vec::with_capacity(12000),
            next_id: 1,
            next_herd_id: 1,
            rng: StdRng::seed_from_u64(seed ^ 0xF00D_CAFE),
            herbivore_count: 0,
            predator_count: 0,
            aquatic_aerial_count: 0,
            scavenger_count: 0,
            total_births: 0,
            total_deaths: 0,
            total_predation_kills: 0,
            total_scavenge_events: 0,
            total_disease_deaths: 0,
            last_step_ms: 0.0,
            founder_rescue: true,
            founder_rescues: 0,
            cohort_region: Vec::with_capacity(12000),
            active_count: 0,
            cohort_transition_budget: 256,
            cohort_reconcile_budget: 1_024,
            cohort_revision_seen: 0,
            cohort_births: 0,
            cohort_deaths: 0,
            cohort_lod_enabled: true,
            max_active_cognition: 0,
        };

        // Herd sizes differ per species; keep the mix broad but bounded.
        world.spawn_batch(planet, Species::Deer, initial_herbivores * 35 / 100);
        world.spawn_batch(planet, Species::Bison, initial_herbivores * 20 / 100);
        world.spawn_batch(planet, Species::Boar, initial_herbivores * 12 / 100);
        world.spawn_batch(planet, Species::Hare, initial_herbivores * 20 / 100);
        world.spawn_batch(planet, Species::Elk, initial_herbivores * 13 / 100);
        world.spawn_batch(planet, Species::Wolf, initial_predators * 42 / 100);
        world.spawn_batch(planet, Species::Bear, initial_predators * 14 / 100);
        world.spawn_batch(planet, Species::Fox, initial_predators * 22 / 100);
        world.spawn_batch(planet, Species::Cougar, initial_predators * 12 / 100);
        world.spawn_batch(planet, Species::Seal, initial_predators * 10 / 100);
        world.spawn_batch(planet, Species::Eagle, 100);
        world.spawn_batch(planet, Species::Vulture, 48);
        world.spawn_batch(planet, Species::Fish, 300);
        world.spawn_batch(planet, Species::Crab, 64);
        world.recount();
        world
    }

    /// Spawn `count` animals of one species in real groups. Members of a herd
    /// are placed around a shared anchor and store the same herd id, so the
    /// cohesion/leader logic has genuine structure from tick zero.
    pub fn spawn_batch(&mut self, planet: &Planet, sp: Species, count: usize) {
        let herd_size = sp.herd_size().max(1);
        let mut spawned = 0usize;
        let mut attempts = 0usize;
        let max_attempts = count.saturating_mul(40).saturating_add(600);
        let mut group_left = 0usize;
        let mut anchor = (0.0f32, 0.0f32);
        let mut herd_id = 0u32;

        while spawned < count && attempts < max_attempts {
            attempts += 1;
            if group_left == 0 {
                let px = self.rng.gen_range(0.0..GRID_W as f32);
                let py = self.rng.gen_range(16.0..(GRID_H as f32 - 16.0));
                let relaxed = attempts > count.saturating_mul(15);
                if !spawn_ok(planet, sp, px, py, relaxed) {
                    continue;
                }
                anchor = (px, py);
                group_left = herd_size;
                herd_id = if sp.forms_herd() {
                    let id = self.next_herd_id;
                    self.next_herd_id = self.next_herd_id.wrapping_add(1).max(1);
                    id
                } else {
                    0
                };
            }

            let (px, py) = if group_left == herd_size {
                anchor
            } else {
                let spread = (herd_size as f32).sqrt() * 3.2;
                let ox = self.rng.gen_range(-spread..spread);
                let oy = self.rng.gen_range(-spread..spread);
                let cx = (anchor.0 + ox).rem_euclid(GRID_W as f32);
                let cy = (anchor.1 + oy).clamp(6.0, (GRID_H - 7) as f32);
                if spawn_ok(planet, sp, cx, cy, true) {
                    (cx, cy)
                } else {
                    anchor
                }
            };

            let angle = self.rng.gen_range(0.0..std::f32::consts::TAU);
            let max_e = match sp {
                Species::Bison | Species::Bear | Species::Elk => 170.0,
                Species::Cougar => 150.0,
                Species::Wolf => 140.0,
                Species::Seal => 125.0,
                Species::Fox | Species::Hare | Species::Crab => 95.0,
                Species::Fish | Species::Eagle | Species::Vulture => 110.0,
                _ => 105.0,
            };
            let e = self.rng.gen_range(max_e * 0.5..max_e * 0.85);
            let sex = u8::from(self.rng.gen::<bool>());
            self.push_agent(
                sp,
                px,
                py,
                angle.cos(),
                angle.sin(),
                e,
                max_e,
                1,
                sex,
                herd_id,
            );
            spawned += 1;
            group_left -= 1;
        }
        self.recount();
    }

    #[allow(clippy::too_many_arguments)]
    fn push_agent(
        &mut self,
        sp: Species,
        px: f32,
        py: f32,
        vx: f32,
        vy: f32,
        energy: f32,
        max_energy: f32,
        generation: u32,
        sex: u8,
        herd_id: u32,
    ) {
        let id = self.next_id;
        self.next_id += 1;
        self.ids.push(id);
        self.species.push(sp);
        self.x.push(px);
        self.y.push(py);
        self.vx.push(vx);
        self.vy.push(vy);
        self.energy.push(energy);
        self.max_energy.push(max_energy);
        let hp = sp.max_health();
        self.health.push(hp);
        self.max_health.push(hp);
        self.hunger
            .push((1.0 - energy / max_energy.max(0.001)).clamp(0.0, 1.0));
        self.sex.push(sex & 1);
        self.herd_id.push(herd_id);
        self.disease.push(0.0);
        self.age_days.push(0.0);
        self.generation.push(generation);
        self.heading.push(vy.atan2(vx));
        self.facing.push(if vx < 0.0 { -1 } else { 1 });
        self.walk_phase.push(0.0);
        self.moving.push(false);
        let init_state = if sp.is_aerial() {
            FaunaState::Soaring
        } else if sp.is_aquatic() {
            FaunaState::Swimming
        } else {
            FaunaState::Wandering
        };
        self.state.push(init_state);
        self.cohort_region.push(ACTIVE_REGION);
        let new_idx = self.ids.len() - 1;
        let active = self.active_count.min(new_idx);
        if new_idx != active {
            fauna_rows_swap!(self, new_idx, active);
        }
        self.active_count = active + 1;
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn active_len(&self) -> usize {
        self.active_count.min(self.ids.len())
    }

    #[inline]
    pub fn cohort_len(&self) -> usize {
        self.ids.len().saturating_sub(self.active_len())
    }

    /// Repartition rows so every fully simulated agent precedes every parked
    /// agent. Returns `true` when LOD metadata had to be rebuilt (a loaded
    /// save has no cohort metadata, so every animal simply becomes active).
    pub fn ensure_lod_layout(&mut self) -> bool {
        let n = self.ids.len();
        if n == 0 {
            self.cohort_region.clear();
            self.active_count = 0;
            return false;
        }
        let rebuilt = self.cohort_region.len() != n;
        if rebuilt {
            self.cohort_region = vec![ACTIVE_REGION; n];
        }
        let mut a = 0usize;
        let mut b = n;
        while a < b {
            if self.cohort_region[a] == ACTIVE_REGION {
                a += 1;
            } else if self.cohort_region[b - 1] != ACTIVE_REGION {
                b -= 1;
            } else {
                fauna_rows_swap!(self, a, b - 1);
                a += 1;
                b -= 1;
            }
        }
        self.active_count = a;
        rebuilt
    }

    #[inline]
    fn swap_rows(&mut self, a: usize, b: usize) {
        if a != b {
            fauna_rows_swap!(self, a, b);
        }
    }

    fn tier_of(&self, i: usize) -> FaunaTier {
        let sp = self.species[i];
        if sp.is_herbivore_prey() {
            FaunaTier::Herbivore
        } else if sp.is_predator() {
            FaunaTier::Predator
        } else {
            FaunaTier::Other
        }
    }

    fn retire_agent(&mut self, i: usize, cohorts: &mut CohortSystem) {
        let region = cohort_region_at(self.x[i], self.y[i]);
        let tier = self.tier_of(i);
        let energy = (self.energy[i] / self.max_energy[i].max(0.001)).clamp(0.0, 1.0);
        let health = (self.health[i] / self.max_health[i].max(0.001)).clamp(0.0, 1.0);
        let age = self.age_days[i];
        let active = self.active_len();
        let target = active - 1;
        self.swap_rows(i, target);
        self.cohort_region[target] = region as u16;
        self.active_count = active - 1;
        cohorts.admit_fauna(tier, region, energy.min(health), age);
    }

    fn activate_agent(&mut self, i: usize, planet: &Planet, cohorts: &mut CohortSystem) {
        let region = self.cohort_region[i] as usize;
        if region >= COHORT_REGIONS {
            return;
        }
        let tier = self.tier_of(i);
        let cell = cohorts.fauna_layer(tier).cells[region].clone();
        cohorts.release_fauna(tier, region);
        let active = self.active_len();
        if i != active {
            self.swap_rows(i, active);
        }
        self.cohort_region[active] = ACTIVE_REGION;
        self.active_count = active + 1;

        let sp = self.species[active];
        if let Some((sx, sy)) = fauna_spawn_position(planet, region, sp, &mut self.rng) {
            self.x[active] = sx;
            self.y[active] = sy;
        }
        let frac = (0.30 + 0.55 * cell.energy).clamp(0.30, 0.90);
        self.energy[active] =
            (self.max_energy[active] * frac).max(self.energy[active].min(self.max_energy[active]));
        self.age_days[active] = self.age_days[active].max(cell.age).min(sp.max_age());
        self.health[active] = (self.max_health[active] * (0.55 + 0.40 * cell.energy))
            .min(self.max_health[active]);
        self.hunger[active] =
            (1.0 - self.energy[active] / self.max_energy[active].max(0.001)).clamp(0.0, 1.0);
        self.disease[active] = 0.0;
    }

    /// Switch agents between the full spatial simulation and regional
    /// statistical cohorts.  Bounded by `budget` transitions per call.
    pub fn sync_cohort_lod(
        &mut self,
        planet: &Planet,
        cohorts: &mut CohortSystem,
        focus: (f32, f32, f32),
        budget: usize,
    ) -> usize {
        let rebuilt = self.ensure_lod_layout();
        if rebuilt {
            cohorts.fauna_herbivores.clear();
            cohorts.fauna_predators.clear();
            cohorts.fauna_other.clear();
            self.cohort_revision_seen = cohorts
                .fauna_herbivores
                .demography_revision
                .wrapping_add(cohorts.fauna_predators.demography_revision)
                .wrapping_add(cohorts.fauna_other.demography_revision);
        }
        if !self.cohort_lod_enabled || !focus.0.is_finite() || !focus.1.is_finite() {
            return 0;
        }
        let (fx, fy, radius) = focus;
        let budget = budget.max(1);
        let cap = if self.max_active_cognition == 0 {
            usize::MAX
        } else {
            self.max_active_cognition.max(1)
        };
        let mut converted = 0usize;

        let far_radius = (radius.max(0.0) + 160.0).max(48.0);
        let far_r2 = far_radius * far_radius;
        if radius < 100_000.0 {
            let mut i = 0usize;
            while i < self.active_len() && converted < budget {
                let dx = SpatialGrid::wrapped_dx(self.x[i], fx);
                let dy = self.y[i] - fy;
                if dx * dx + dy * dy > far_r2 {
                    self.retire_agent(i, cohorts);
                    converted += 1;
                } else {
                    i += 1;
                }
            }
        }

        // Hard cognition cap: park the farthest animals first. This keeps a
        // 10k world's fauna simulation bounded when the whole map is visible.
        if self.active_len() > cap {
            let active = self.active_len();
            let park = active - cap;
            let mut ranked: Vec<(f32, usize)> = (0..active)
                .map(|i| {
                    let dx = SpatialGrid::wrapped_dx(self.x[i], fx);
                    let dy = self.y[i] - fy;
                    (dx * dx + dy * dy, i)
                })
                .collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut retire = vec![false; active];
            for &(_, i) in ranked.iter().take(park) {
                retire[i] = true;
            }
            let mut i = 0usize;
            while i < self.active_len() {
                if retire[i] {
                    self.retire_agent(i, cohorts);
                    retire[i] = retire[self.active_len()];
                    converted += 1;
                } else {
                    i += 1;
                }
            }
        }

        let near_radius = if radius <= 0.0 {
            0.0
        } else {
            (radius + 32.0).max(24.0)
        };
        let near_r2 = near_radius * near_radius;
        let wake_all = radius >= 100_000.0;
        let mut near_region = [false; COHORT_REGIONS];
        if !wake_all {
            for (region, near) in near_region.iter_mut().enumerate() {
                let (rx, ry) = cohort_region_center(region);
                let dx = SpatialGrid::wrapped_dx(rx, fx);
                let dy = ry - fy;
                *near = dx * dx + dy * dy <= near_r2;
            }
        }
        if self.active_len() < cap {
            let mut i = self.active_len();
            while i < self.ids.len() && converted < budget && self.active_len() < cap {
                let region = self.cohort_region[i] as usize;
                if region >= COHORT_REGIONS {
                    self.activate_agent(i, planet, cohorts);
                    converted += 1;
                    i = i.max(self.active_len());
                    continue;
                }
                if !wake_all && !near_region[region] {
                    i += 1;
                    continue;
                }
                self.activate_agent(i, planet, cohorts);
                converted += 1;
                i = i.max(self.active_len());
            }
        }
        converted
    }

    /// Reconcile dormant fauna rows with the authoritative cohort targets.
    pub fn reconcile_cohorts(
        &mut self,
        planet: &Planet,
        cohorts: &mut CohortSystem,
        max_population: usize,
    ) -> (usize, usize) {
        self.ensure_lod_layout();
        let revision = cohorts
            .fauna_herbivores
            .demography_revision
            .wrapping_add(cohorts.fauna_predators.demography_revision)
            .wrapping_add(cohorts.fauna_other.demography_revision);
        if revision == self.cohort_revision_seen {
            return (0, 0);
        }

        let mut actual = [[0u32; COHORT_REGIONS]; 3];
        for i in self.active_len()..self.ids.len() {
            let region = self.cohort_region[i] as usize;
            if region < COHORT_REGIONS {
                actual[tier_index(self.tier_of(i))][region] += 1;
            }
        }

        let mut removed = 0usize;
        let budget = self.cohort_reconcile_budget.max(1);
        let mut ops = 0usize;
        let mut complete = true;
        let mut i = self.active_len();
        while i < self.ids.len() {
            if ops >= budget {
                complete = false;
                break;
            }
            let region = self.cohort_region[i] as usize;
            let tier = self.tier_of(i);
            let ti = tier_index(tier);
            let target = cohorts
                .fauna_layer(tier)
                .cells
                .get(region)
                .map(|c| c.population)
                .unwrap_or(0);
            if region < COHORT_REGIONS && actual[ti][region] > target {
                actual[ti][region] -= 1;
                self.remove_at(i);
                removed += 1;
                ops += 1;
            } else {
                i += 1;
            }
        }

        let mut spawned = 0usize;
        if complete {
            'tiers: for tier in [FaunaTier::Herbivore, FaunaTier::Predator, FaunaTier::Other] {
                let ti = tier_index(tier);
                for region in 0..COHORT_REGIONS {
                    let target = cohorts.fauna_layer(tier).cells[region].population;
                    while actual[ti][region] < target {
                        if ops >= budget {
                            complete = false;
                            break 'tiers;
                        }
                        if self.ids.len() >= max_population {
                            cohorts
                                .fauna_layer_mut(tier)
                                .align_population(region, actual[ti][region]);
                            break;
                        }
                        if self.spawn_cohort_newborn(planet, tier, region, cohorts) {
                            actual[ti][region] += 1;
                            spawned += 1;
                            ops += 1;
                        } else {
                            cohorts
                                .fauna_layer_mut(tier)
                                .align_population(region, actual[ti][region]);
                            break;
                        }
                    }
                }
            }
        }

        self.cohort_births = self.cohort_births.saturating_add(spawned as u64);
        self.cohort_deaths = self.cohort_deaths.saturating_add(removed as u64);
        self.total_births = self.total_births.saturating_add(spawned as u64);
        self.total_deaths = self.total_deaths.saturating_add(removed as u64);
        if complete {
            self.cohort_revision_seen = revision;
        }
        (spawned, removed)
    }

    fn spawn_cohort_newborn(
        &mut self,
        planet: &Planet,
        tier: FaunaTier,
        region: usize,
        cohorts: &CohortSystem,
    ) -> bool {
        let (cx, cy) = cohort_region_center(region);
        let biome = planet.biome[planet.idx_at(cx, cy)];
        let water = biome.is_water();
        let sp = match tier {
            FaunaTier::Herbivore => match (biome, self.next_id % 5) {
                (Biome::Forest | Biome::Taiga, 0) => Species::Elk,
                (Biome::Grassland | Biome::Savanna | Biome::Beach, 1) => Species::Hare,
                (_, 0) => Species::Deer,
                (_, 1) => Species::Hare,
                (_, 2) => Species::Elk,
                (_, 3) => Species::Boar,
                _ => Species::Deer,
            },
            FaunaTier::Predator => {
                if water {
                    Species::Seal
                } else {
                    match self.next_id % 8 {
                        0 => Species::Bear,
                        1 | 2 => Species::Fox,
                        3 => Species::Cougar,
                        _ => Species::Wolf,
                    }
                }
            }
            FaunaTier::Other => {
                if water {
                    if self.next_id % 3 == 0 {
                        Species::Crab
                    } else {
                        Species::Fish
                    }
                } else if matches!(biome, Biome::Desert | Biome::Savanna) && self.next_id % 2 == 0 {
                    Species::Vulture
                } else {
                    Species::Eagle
                }
            }
        };
        let Some((px, py)) = fauna_spawn_position(planet, region, sp, &mut self.rng) else {
            return false;
        };
        let max_e = match sp {
            Species::Bison | Species::Bear | Species::Elk => 170.0,
            Species::Cougar => 150.0,
            Species::Wolf => 140.0,
            Species::Seal => 125.0,
            Species::Fox | Species::Hare | Species::Crab => 95.0,
            Species::Fish | Species::Eagle | Species::Vulture => 110.0,
            _ => 105.0,
        };
        let energy = max_e * 0.55;
        let sex = u8::from(self.rng.gen::<bool>());
        let herd_id = if sp.forms_herd() {
            let id = self.next_herd_id;
            self.next_herd_id = self.next_herd_id.wrapping_add(1).max(1);
            id
        } else {
            0
        };
        self.push_agent(sp, px, py, -1.0, 0.0, energy, max_e, 1, sex, herd_id);
        let idx = self.active_len() - 1;
        self.cohort_region[idx] = region as u16;
        self.active_count = idx;
        let cell = &cohorts.fauna_layer(tier).cells[region];
        self.age_days[idx] = cell.age.max(0.0).min(sp.max_age());
        true
    }

    pub fn step(
        &mut self,
        planet: &mut Planet,
        dt_days: f32,
        max_population: usize,
        courtship: &mut CourtshipSystem,
    ) {
        self.step_internal(planet, dt_days, max_population, courtship);
    }

    /// Cohort-aware fauna tick used by `Simulation::advance`.
    pub fn step_lod(
        &mut self,
        planet: &mut Planet,
        dt_days: f32,
        max_population: usize,
        cohorts: &mut CohortSystem,
        focus: (f32, f32, f32),
        transition_budget: usize,
        courtship: &mut CourtshipSystem,
    ) {
        self.sync_cohort_lod(planet, cohorts, focus, transition_budget);
        self.reconcile_cohorts(planet, cohorts, max_population);
        self.step_internal(planet, dt_days, max_population, courtship);
    }

    fn step_internal(
        &mut self,
        planet: &mut Planet,
        dt_days: f32,
        max_population: usize,
        courtship: &mut CourtshipSystem,
    ) {
        self.ensure_lod_layout();
        let t0 = Instant::now();
        #[cfg(test)]
        let mut phase = t0;
        let n = self.active_len();
        if n == 0 {
            // No visible animals: clear their celebrations so no heart can
            // float over empty ground.
            courtship.follow_animals(&[], &[], &[]);
            self.last_step_ms = 0.0;
            return;
        }
        if dt_days <= 0.0 {
            self.last_step_ms = 0.0;
            return;
        }

        let sim_dt = dt_days.min(0.6);
        self.spatial.rebuild(&self.x[..n], &self.y[..n]);

        let spatial = &self.spatial;
        let xs = &self.x;
        let ys = &self.y;
        let vxs = &self.vx;
        let vys = &self.vy;
        let sps = &self.species;
        let energies = &self.energy;
        let max_energies = &self.max_energy;
        let healths = &self.health;
        let max_healths = &self.max_health;
        let ids = &self.ids;
        let herd_ids = &self.herd_id;
        let sexes = &self.sex;
        let ages = &self.age_days;
        let carcasses = &self.carcasses;
        let planet_ref: &Planet = planet;
        #[cfg(test)]
        crate::sim::perf_probe::lap("fauna.sync", &mut phase);

        self.decisions.clear();
        (0..n)
            .into_par_iter()
            .map(|i| {
                let sp = sps[i];
                let qx = xs[i];
                let qy = ys[i];
                let hp_frac =
                    (healths[i] / max_healths[i].max(0.001)).clamp(0.0, 1.0);
                let mut dvx = vxs[i];
                let mut dvy = vys[i];
                let mut state = if sp.is_aquatic() {
                    FaunaState::Swimming
                } else if sp.is_aerial() {
                    FaunaState::Soaring
                } else {
                    FaunaState::Wandering
                };
                let base_state = state;
                let mut prey_target = None;
                let mut mate_target = None;
                let mut packed = false;

                if sp.is_herbivore_prey() {
                    if let Some((_, pdx, pdy, _)) =
                        spatial.query_threat(i, qx, qy, 26.0, xs, ys, sps, sp)
                    {
                        let len = (pdx * pdx + pdy * pdy).sqrt().max(0.001);
                        dvx = -pdx / len;
                        dvy = -pdy / len;
                        state = FaunaState::Fleeing;
                    } else if energies[i] < max_energies[i] * 0.78 {
                        let mut best_bio = planet_ref.biomass[planet_ref.idx_at(qx, qy)];
                        let mut best_dir = (dvx, dvy);
                        for &(ox, oy) in &[
                            (2.8, 0.0),
                            (-2.8, 0.0),
                            (0.0, 2.8),
                            (0.0, -2.8),
                            (2.0, 2.0),
                            (-2.0, 2.0),
                            (2.0, -2.0),
                            (-2.0, -2.0),
                        ] {
                            let tx = (qx + ox).rem_euclid(GRID_W as f32);
                            let ty = (qy + oy).clamp(4.0, (GRID_H - 5) as f32);
                            if !planet_ref.is_water_at(tx, ty) {
                                let b = planet_ref.biomass[planet_ref.idx_at(tx, ty)];
                                if b > best_bio + 0.02 {
                                    best_bio = b;
                                    let len = (ox * ox + oy * oy).sqrt();
                                    best_dir = (ox / len, oy / len);
                                }
                            }
                        }
                        dvx = best_dir.0;
                        dvy = best_dir.1;
                        state = FaunaState::Foraging;
                    }
                } else if sp.is_hunter() || sp.is_scavenger() {
                    // Carrion already on the ground beats a chase when the
                    // animal is hungry. Satiated predators ignore it and hunt
                    // normally, leaving the remains to dedicated scavengers.
                    let carrion_hunger = if sp.is_scavenger() { 0.82 } else { 0.62 };
                    let mut carrion_bound = false;
                    if sp.seeks_carrion() && energies[i] < max_energies[i] * carrion_hunger {
                        if let Some((c_dx, c_dy)) = nearest_carcass(
                            planet_ref,
                            carcasses,
                            sp,
                            qx,
                            qy,
                            CARCASS_SCENT_RADIUS,
                        ) {
                            let len = (c_dx * c_dx + c_dy * c_dy).sqrt().max(0.001);
                            dvx = c_dx / len;
                            dvy = c_dy / len;
                            state = FaunaState::Foraging;
                            carrion_bound = true;
                        }
                    }

                    let mut hunting = false;
                    if !carrion_bound && sp.is_hunter() {
                        let hunt_r = if sp == Species::Wolf {
                            38.0
                        } else if sp == Species::Cougar {
                            42.0
                        } else if sp == Species::Eagle {
                            34.0
                        } else {
                            30.0
                        };
                        if let Some((h_idx, hdx, hdy, d2)) = spatial.query_prey_for(
                            i,
                            qx,
                            qy,
                            hunt_r,
                            xs,
                            ys,
                            sps,
                            healths,
                            max_healths,
                            sp,
                        ) {
                            let len = d2.sqrt().max(0.001);
                            dvx = hdx / len;
                            dvy = hdy / len;
                            state = FaunaState::Hunting;
                            hunting = true;
                            let reach = match sp {
                                Species::Cougar => 7.0,
                                Species::Bear => 6.0,
                                Species::Wolf => 6.0,
                                _ => 5.0,
                            };
                            if d2 < reach * reach {
                                prey_target = Some(h_idx);
                            }
                        }
                    }

                    // Scavengers still patrol towards nearby remains when no
                    // hunt presented itself; this keeps vultures circling a
                    // kill instead of wandering off before it is stripped.
                    if !carrion_bound && !hunting && sp.is_scavenger() {
                        if let Some((c_dx, c_dy)) = nearest_carcass(
                            planet_ref,
                            carcasses,
                            sp,
                            qx,
                            qy,
                            CARCASS_SCENT_RADIUS,
                        ) {
                            let len = (c_dx * c_dx + c_dy * c_dy).sqrt().max(0.001);
                            dvx = c_dx / len;
                            dvy = c_dy / len;
                            state = FaunaState::Foraging;
                        }
                    }
                }

                // Stored-herd leader-follow, breeding partner search and
                // ground separation share one neighbor pass below. The herd
                // radius (18-30 tiles) is a superset of the 12-tile
                // separation radius, and the callback visits cells in the
                // same order the two separate passes used, so every sum and
                // tie-break stays identical.
                let mate_ready = sp.is_herbivore_prey()
                    || sp.is_predator()
                    || sp == Species::Eagle;
                let wants_mate = mate_ready
                    && energies[i] > max_energies[i] * 0.72
                    && ages[i] > sp.mature_age() * 0.5
                    && hp_frac > 0.55;
                let herd_requested = (sp.forms_herd() && herd_ids[i] != 0) || wants_mate;
                let herd_r = if sp.is_aquatic() {
                    18.0
                } else if sp.is_aerial() {
                    30.0
                } else {
                    28.0
                };
                let ground = ground_living(sp);
                let personal = sp.personal_space();
                let personal2 = personal * personal;
                let herd_r2 = herd_r * herd_r;
                let self_herd = herd_ids[i];
                let self_sex = sexes[i];
                let mut sep_x = 0.0f32;
                let mut sep_y = 0.0f32;
                let mut coh_x = 0.0f32;
                let mut coh_y = 0.0f32;
                let mut crowding = false;
                let mut nb_nearest: Option<Neighbor> = None;
                let mut nb_leader: Option<Neighbor> = None;
                let mut nb_mate: Option<Neighbor> = None;
                let mut best_near = herd_r2;
                let mut best_leader = herd_r2;
                let mut best_mate = herd_r2;
                if ground || herd_requested {
                    let radius = if herd_requested { herd_r } else { HERD_RADIUS };
                    spatial.for_each_neighbor(
                        i,
                        qx,
                        qy,
                        radius,
                        xs,
                        ys,
                        |j, ndx, ndy, nd2| {
                            if ground && ground_living(sps[j]) && nd2 <= HERD_RADIUS * HERD_RADIUS
                            {
                                let d = nd2.sqrt().max(1e-3);
                                let ux = ndx / d;
                                let uy = ndy / d;
                                if nd2 < personal2 {
                                    let w = 1.0 - d / personal;
                                    sep_x -= ux * w;
                                    sep_y -= uy * w;
                                    crowding = true;
                                }
                                if sps[j] == sp && !sp.is_predator() {
                                    // Pull toward same-species herd mates, with
                                    // distance weighting so close animals are
                                    // held apart by separation, not stacked.
                                    let w = (d / HERD_RADIUS).clamp(0.0, 1.0);
                                    coh_x += ux * w;
                                    coh_y += uy * w;
                                }
                            }
                            if herd_requested && sps[j] == sp && nd2 <= herd_r2 {
                                if self_herd != 0 && herd_ids[j] == self_herd {
                                    if nd2 < best_near {
                                        best_near = nd2;
                                        nb_nearest = Some(Neighbor {
                                            idx: j,
                                            dx: ndx,
                                            dy: ndy,
                                            d2: nd2,
                                        });
                                    }
                                    if ids[j] < ids[i] && nd2 < best_leader {
                                        best_leader = nd2;
                                        nb_leader = Some(Neighbor {
                                            idx: j,
                                            dx: ndx,
                                            dy: ndy,
                                            d2: nd2,
                                        });
                                    }
                                }
                                if sexes[j] != self_sex && nd2 < best_mate {
                                    best_mate = nd2;
                                    nb_mate = Some(Neighbor {
                                        idx: j,
                                        dx: ndx,
                                        dy: ndy,
                                        d2: nd2,
                                    });
                                }
                            }
                        },
                    );
                }
                if ground {
                    let sl = (sep_x * sep_x + sep_y * sep_y).sqrt();
                    if sl > 1e-3 {
                        sep_x /= sl;
                        sep_y /= sl;
                    }
                    let cl = (coh_x * coh_x + coh_y * coh_y).sqrt();
                    if cl > 1e-3 {
                        coh_x /= cl;
                        coh_y /= cl;
                    }
                }

                mate_target = nb_mate.map(|m| m.idx);
                if sp.forms_herd() && herd_ids[i] != 0 {
                    if let Some(lead) = nb_leader {
                        let len = lead.d2.sqrt().max(0.001);
                        let (lx, ly) = (lead.dx / len, lead.dy / len);
                        let w = if state == FaunaState::Fleeing {
                            0.18
                        } else if state == FaunaState::Hunting {
                            0.22
                        } else {
                            0.45
                        };
                        dvx = dvx * (1.0 - w) + lx * w;
                        dvy = dvy * (1.0 - w) + ly * w;
                        packed = true;
                        if base_state == FaunaState::Wandering
                            && state == FaunaState::Wandering
                        {
                            state = FaunaState::Herding;
                        }
                    } else if let Some(near) = nb_nearest {
                        let dist = near.d2.sqrt();
                        if dist > 10.0 {
                            let len = dist.max(0.001);
                            let (nx, ny) = (near.dx / len, near.dy / len);
                            dvx = dvx * 0.55 + nx * 0.45;
                            dvy = dvy * 0.55 + ny * 0.45;
                            packed = true;
                            if base_state == FaunaState::Wandering
                                && state == FaunaState::Wandering
                            {
                                state = FaunaState::Herding;
                            }
                        } else if dist < 2.5 && dist > 0.001 {
                            // Separation keeps the herd from collapsing
                            // into a single point.
                            dvx -= near.dx / dist * 0.35;
                            dvy -= near.dy / dist * 0.35;
                        }
                    }
                }

                // Slowly varying wander noise.  It depends on age (a smooth
                // clock) rather than on energy bits, so the desired direction
                // never changes discontinuously tick to tick.
                let phase = ((ids[i].wrapping_mul(2_654_435_761) >> 8) & 1023) as f32
                    / 1024.0
                    * TAU;
                let j_angle = (ages[i] * 0.9 + phase).sin()
                    * if sp.is_aerial() { 0.30 } else { 0.42 };
                let (sin_a, cos_a) = j_angle.sin_cos();
                let mut rx = dvx * cos_a - dvy * sin_a;
                let mut ry = dvx * sin_a + dvy * cos_a;

                if qy < 10.0 {
                    ry = ry.abs() + 0.45;
                } else if qy > (GRID_H as f32 - 11.0) {
                    ry = -ry.abs() - 0.45;
                }

                if !sp.is_aerial() {
                    let probe_x = (qx + rx * 2.2).rem_euclid(GRID_W as f32);
                    let probe_y = (qy + ry * 2.2).clamp(4.0, (GRID_H - 5) as f32);
                    let bad_tile = if sp.is_aquatic() {
                        !planet_ref.is_water_at(probe_x, probe_y)
                    } else {
                        planet_ref.is_water_at(probe_x, probe_y)
                    };
                    if bad_tile {
                        for &rot in &[0.8_f32, -0.8, 1.6, -1.6, 2.4, -2.4, std::f32::consts::PI] {
                            let (s, c) = rot.sin_cos();
                            let tx_dir = rx * c - ry * s;
                            let ty_dir = rx * s + ry * c;
                            let px = (qx + tx_dir * 2.2).rem_euclid(GRID_W as f32);
                            let py = (qy + ty_dir * 2.2).clamp(4.0, (GRID_H - 5) as f32);
                            let ok = if sp.is_aquatic() {
                                planet_ref.is_water_at(px, py)
                            } else {
                                !planet_ref.is_water_at(px, py)
                            };
                            if ok {
                                rx = tx_dir;
                                ry = ty_dir;
                                break;
                            }
                        }
                    }
                }

                // Personal-space and cohesion sums were accumulated in the
                // single neighbor pass above; they are normalised there too.
                let jlen = (rx * rx + ry * ry).sqrt().max(0.001);
                let mut steer_x = rx / jlen + sep_x * SEPARATION_WEIGHT + coh_x * COHESION_WEIGHT;
                let mut steer_y = ry / jlen + sep_y * SEPARATION_WEIGHT + coh_y * COHESION_WEIGHT;
                if qy < 10.0 {
                    steer_y = steer_y.abs() + 0.45;
                } else if qy > (GRID_H as f32 - 11.0) {
                    steer_y = -steer_y.abs() - 0.45;
                }
                let slen = (steer_x * steer_x + steer_y * steer_y).sqrt().max(0.001);
                steer_x /= slen;
                steer_y /= slen;

                // Grazing / resting herbivores hold their heading and gait.
                // Crowding wakes them so personal space is still enforced.
                let idle = sp.is_herbivore_prey()
                    && state == FaunaState::Wandering
                    && !crowding
                    && resting_phase(ages[i], ids[i]);

                AgentDecision {
                    dir_x: steer_x,
                    dir_y: steer_y,
                    state,
                    prey_target,
                    mate_target,
                    packed,
                    idle,
                }
            })
            .collect_into_vec(&mut self.decisions);
        #[cfg(test)]
        crate::sim::perf_probe::lap("fauna.decisions", &mut phase);

        let mut killed = vec![false; n];
        let mut newborns: Vec<(Species, f32, f32, f32, f32, f32, f32, u32, u8, u32)> =
            Vec::new();
        let herbivore_cap = (max_population as f32 * 0.68) as usize;
        let predator_cap = (max_population as f32 * 0.20) as usize;
        let other_cap = (max_population as f32 * 0.14) as usize;
        let mut cur_herb = self.herbivore_count;
        let mut cur_pred = self.predator_count;
        let mut cur_other = self.aquatic_aerial_count;

        for i in 0..n {
            if killed[i] {
                continue;
            }
            let (dec_dir_x, dec_dir_y, dec_state, prey_target, mate_target, packed, idle) = {
                let dec = &self.decisions[i];
                (
                    dec.dir_x,
                    dec.dir_y,
                    dec.state,
                    dec.prey_target,
                    dec.mate_target,
                    dec.packed,
                    dec.idle,
                )
            };
            self.state[i] = dec_state;

            let sp = self.species[i];
            let hp_frac = (self.health[i] / self.max_health[i].max(0.001)).clamp(0.0, 1.0);
            let pressed = matches!(
                dec_state,
                FaunaState::Hunting | FaunaState::Fleeing
            );
            let speed = sp.speed(pressed) * (0.55 + 0.45 * hp_frac);
            // Standing flood water slows land animals; aquatic species are
            // unaffected because their normal habitat is already water.
            let flood = planet.standing_water[planet.idx_at(self.x[i], self.y[i])];
            let speed = if !sp.is_aquatic() && flood.is_finite() && flood > 0.10 {
                speed * (1.0 - ((flood - 0.10) * 0.55).clamp(0.0, 0.42))
            } else {
                speed
            };

            // Turn the stored heading toward the desired direction at a
            // bounded rate.  The old code derived velocity straight from the
            // (jittering) target and could flip 180 degrees in one tick.
            let mut moved = 0.0f32;
            if !idle {
                let desired = dec_dir_y.atan2(dec_dir_x);
                let max_turn = MAX_TURN_RATE * sim_dt;
                let turn = wrap_angle(desired - self.heading[i]).clamp(-max_turn, max_turn);
                self.heading[i] = wrap_angle(self.heading[i] + turn);
                let hx = self.heading[i].cos();
                let hy = self.heading[i].sin();
                self.vx[i] = hx;
                self.vy[i] = hy;

                let step = speed * sim_dt;
                let nx = (self.x[i] + hx * step).rem_euclid(GRID_W as f32);
                let ny = (self.y[i] + hy * step).clamp(6.0, (GRID_H - 7) as f32);
                if position_valid(planet, sp, nx, ny) {
                    self.x[i] = nx;
                    self.y[i] = ny;
                    moved = step;
                } else {
                    // Slide along whichever axis keeps the animal on legal
                    // ground.  Never reflect the heading; the steering probe
                    // will turn it away over the next few ticks instead.
                    let sx = (self.x[i] + hx * step).rem_euclid(GRID_W as f32);
                    if position_valid(planet, sp, sx, self.y[i]) {
                        self.x[i] = sx;
                        moved = (hx * step).abs();
                    }
                    let sy = (self.y[i] + hy * step).clamp(6.0, (GRID_H - 7) as f32);
                    if position_valid(planet, sp, self.x[i], sy) {
                        self.y[i] = sy;
                        moved = moved.max((hy * step).abs());
                    }
                }
            }

            if moved > 1e-4 {
                self.walk_phase[i] = (self.walk_phase[i] + moved * 1.1).rem_euclid(TAU);
                self.moving[i] = true;
            } else {
                self.moving[i] = false;
            }

            // Sprite mirror hysteresis: only flip once the smoothed heading
            // clearly points the other way.
            let hx = self.heading[i].cos();
            if hx > FACING_DEADBAND {
                self.facing[i] = 1;
            } else if hx < -FACING_DEADBAND {
                self.facing[i] = -1;
            }

            self.age_days[i] += sim_dt;
            let meta_cost = if sp.is_predator() {
                3.6 * sim_dt
            } else if sp.is_aerial() || sp.is_aquatic() {
                1.6 * sim_dt
            } else {
                3.1 * sim_dt
            };
            self.energy[i] -= meta_cost;

            if sp.is_herbivore_prey() {
                if self.energy[i] < self.max_energy[i] * 0.92 {
                    let eaten = planet.graze_at(
                        self.x[i],
                        self.y[i],
                        0.16 * sp.graze_rate() * sim_dt,
                    );
                    self.energy[i] = (self.energy[i] + eaten * 98.0).min(self.max_energy[i]);
                }
            } else if sp.is_hunter() {
                if let Some(t) = prey_target {
                    if t < n && !killed[t] && self.health[t] > 0.0 {
                        // Attack resolution is probabilistic but fully driven
                        // by the world RNG, so replays stay deterministic.
                        let prey_sp = self.species[t];
                        let prey_hp = (self.health[t] / self.max_health[t].max(0.001))
                            .clamp(0.0, 1.0);
                        let pack_bonus = if packed { 0.12 } else { 0.0 };
                        let chance = (0.46 + 0.30 * (1.0 - prey_hp) + pack_bonus
                            - prey_sp.defense())
                        .clamp(0.06, 0.96);
                        if self.rng.gen::<f32>() < chance {
                            let dmg = sp.attack_power()
                                * self.rng.gen_range(0.75..1.25)
                                * (1.0 + if packed { 0.18 } else { 0.0 });
                            self.health[t] = (self.health[t] - dmg).max(0.0);
                            self.energy[i] =
                                (self.energy[i] + 8.0).min(self.max_energy[i]);
                            if self.health[t] <= 0.0 {
                                killed[t] = true;
                                self.total_predation_kills =
                                    self.total_predation_kills.saturating_add(1);
                                let mass = prey_sp.body_mass();
                                let meal = (mass * 1.1).min(self.max_energy[i]);
                                self.energy[i] = (self.energy[i] + meal).min(self.max_energy[i]);
                                self.health[i] =
                                    (self.health[i] + 6.0).min(self.max_health[i]);
                                let cx = self.x[t];
                                let cy = self.y[t];
                                self.spawn_carcass(cx, cy, mass * 0.45);
                            }
                        } else {
                            // Failed hunt: large prey fights back and the
                            // predator carries a real injury.
                            let kick = prey_sp.defense();
                            if kick > 0.0 {
                                let hurt = self.rng.gen_range(2.0..(2.0 + kick * 36.0));
                                self.health[i] =
                                    (self.health[i] - hurt).max(0.0);
                            }
                            self.energy[i] = (self.energy[i] - 2.0).max(0.0);
                        }
                    }
                }
            } else if sp == Species::Fish {
                self.energy[i] = (self.energy[i] + 2.2 * sim_dt).min(self.max_energy[i]);
            }

            // Hunger is its own persisted need, not just a view of energy.
            let max_e = self.max_energy[i].max(0.001);
            let hunger = (1.0 - self.energy[i] / max_e).clamp(0.0, 1.0);
            self.hunger[i] = hunger;

            // Disease burden: crowding/starvation incubate it, it drains
            // health, and it slowly clears in a well-fed animal.
            if self.disease[i] > 0.0 {
                self.disease[i] = (self.disease[i] - 0.025 * sim_dt).max(0.0);
            }
            if hunger > 0.78 && self.rng.gen::<f32>() < (0.02 * sim_dt).clamp(0.0, 0.02) {
                self.disease[i] = (self.disease[i] + 0.12).min(1.0);
            }
            if let Some(m) = mate_target {
                if m < n
                    && !killed[m]
                    && self.species[m] == sp
                    && self.herd_id[i] != 0
                    && self.herd_id[m] == self.herd_id[i]
                    && self.disease[m] > 0.35
                    && self.disease[i] < 0.5
                    && self.rng.gen::<f32>() < (0.012 * sim_dt).clamp(0.0, 0.012)
                {
                    self.disease[i] = (self.disease[i] + 0.18).min(1.0);
                }
            }

            // Health pool dynamics, independent of energy.
            if self.disease[i] > 0.35 {
                self.health[i] -= 1.6 * self.disease[i] * sim_dt;
            }
            if hunger > 0.85 {
                self.health[i] -= (hunger - 0.85) * 14.0 * sim_dt;
            } else if hunger < 0.55 && self.disease[i] < 0.2 {
                self.health[i] += (0.9 - hunger) * 1.7 * sim_dt;
            }
            self.health[i] = self.health[i].clamp(0.0, self.max_health[i]);

            // Reproduction requires two sexes, a mature animal, condition and
            // a real nearby mate.
            let can_birth = self.sex[i] == 0
                && self.health[i] > self.max_health[i] * 0.55
                && self.age_days[i] > sp.mature_age();
            let mate_ok = mate_target
                .filter(|&m| {
                    m < n
                        && !killed[m]
                        && self.species[m] == sp
                        && self.sex[m] == 1
                        && self.health[m] > self.max_health[m] * 0.45
                })
                .is_some();
            if can_birth && mate_ok {
                if sp.is_herbivore_prey()
                    && self.energy[i] > self.max_energy[i] * 0.84
                    && cur_herb < herbivore_cap
                    && self.ids.len() + newborns.len() < max_population
                {
                    self.energy[i] *= 0.52;
                    let ox = (self.x[i] + self.rng.gen_range(-1.2..1.2)).rem_euclid(GRID_W as f32);
                    let oy =
                        (self.y[i] + self.rng.gen_range(-1.2..1.2)).clamp(6.0, (GRID_H - 7) as f32);
                    let (bx, by) = if !planet.is_water_at(ox, oy) {
                        (ox, oy)
                    } else {
                        (self.x[i], self.y[i])
                    };
                    cur_herb += 1;
                    let child_sex = u8::from(self.rng.gen::<bool>());
                    let hid = self.child_herd_id(i, sp);
                    self.record_birth_courtship(courtship, i, bx, by);
                    newborns.push((
                        sp,
                        bx,
                        by,
                        -self.vx[i],
                        -self.vy[i],
                        self.max_energy[i] * 0.45,
                        self.max_energy[i],
                        self.generation[i] + 1,
                        child_sex,
                        hid,
                    ));
                } else if sp.is_predator()
                    && self.energy[i] > self.max_energy[i] * 0.84
                    && cur_pred < predator_cap
                    && self.ids.len() + newborns.len() < max_population
                {
                    self.energy[i] *= 0.50;
                    let ox = (self.x[i] + self.rng.gen_range(-1.2..1.2)).rem_euclid(GRID_W as f32);
                    let oy =
                        (self.y[i] + self.rng.gen_range(-1.2..1.2)).clamp(6.0, (GRID_H - 7) as f32);
                    let (bx, by) = if sp.is_aquatic() || !planet.is_water_at(ox, oy) {
                        if sp.is_aquatic() && !planet.is_water_at(ox, oy) {
                            (self.x[i], self.y[i])
                        } else {
                            (ox, oy)
                        }
                    } else {
                        (self.x[i], self.y[i])
                    };
                    cur_pred += 1;
                    let child_sex = u8::from(self.rng.gen::<bool>());
                    let hid = self.child_herd_id(i, sp);
                    self.record_birth_courtship(courtship, i, bx, by);
                    newborns.push((
                        sp,
                        bx,
                        by,
                        -self.vx[i],
                        -self.vy[i],
                        self.max_energy[i] * 0.45,
                        self.max_energy[i],
                        self.generation[i] + 1,
                        child_sex,
                        hid,
                    ));
                } else if !sp.is_herbivore_prey()
                    && !sp.is_predator()
                    && self.energy[i] > self.max_energy[i] * 0.90
                    && cur_other < other_cap
                    && self.ids.len() + newborns.len() < max_population
                    && self.rng.gen_bool(0.08)
                {
                    self.energy[i] *= 0.55;
                    cur_other += 1;
                    let child_sex = u8::from(self.rng.gen::<bool>());
                    let hid = self.child_herd_id(i, sp);
                    self.record_birth_courtship(courtship, i, self.x[i], self.y[i]);
                    newborns.push((
                        sp,
                        self.x[i],
                        self.y[i],
                        -self.vx[i],
                        -self.vy[i],
                        self.max_energy[i] * 0.5,
                        self.max_energy[i],
                        self.generation[i] + 1,
                        child_sex,
                        hid,
                    ));
                }
            }

            // Old age and accumulated damage.
            let max_age = sp.max_age();
            if self.age_days[i] > max_age {
                self.health[i] = 0.0;
            }
            if self.health[i] <= 0.0 {
                if self.disease[i] > 0.35 && self.hunger[i] < 0.6 {
                    self.total_disease_deaths = self.total_disease_deaths.saturating_add(1);
                }
                killed[i] = true;
            }
        }

        #[cfg(test)]
        crate::sim::perf_probe::lap("fauna.apply", &mut phase);
        // Carrion eaters get first claim on fresh remains before rows are
        // removed. The returned energy is bounded by the meat actually eaten.
        let _scavenged_energy = self.feed_scavengers(planet, sim_dt, &killed, n);

        for i in (0..n).rev() {
            if killed[i] && i < self.active_len() {
                self.remove_at(i);
                self.total_deaths += 1;
            }
        }

        for (sp, px, py, vx, vy, e, max_e, gen, sex, hid) in newborns {
            self.push_agent(sp, px, py, vx, vy, e, max_e, gen, sex, hid);
            self.total_births += 1;
        }

        // Family celebrations follow the real herd. If a parent died or left
        // the active cohort, the marker is removed instead of floating over
        // empty ground.
        let tracked = self.active_len();
        courtship.follow_animals(
            &self.ids[..tracked],
            &self.x[..tracked],
            &self.y[..tracked],
        );

        // Deterministic one-pass overlap resolution over the existing grid:
        // two animals may never occupy the same point.
        let active_now = self.active_len();
        self.resolve_overlaps(active_now, planet);
        #[cfg(test)]
        crate::sim::perf_probe::lap("fauna.separation", &mut phase);

        self.recount();
        if self.founder_rescue {
            if self.herbivore_count < 160 && self.len() + 120 < max_population {
                let before = self.len();
                self.spawn_batch(planet, Species::Deer, 30);
                self.spawn_batch(planet, Species::Hare, 30);
                self.spawn_batch(planet, Species::Bison, 20);
                self.spawn_batch(planet, Species::Elk, 10);
                self.spawn_batch(planet, Species::Boar, 20);
                self.founder_rescues = self
                    .founder_rescues
                    .saturating_add((self.len() - before) as u64);
            }
            // Last-resort founder pair(s): prevent a total predator extinction
            // before human hunting and prey cycles can shape the niche.
            if self.predator_count < 24 && self.len() + 6 < max_population {
                let before = self.len();
                self.spawn_batch(planet, Species::Wolf, 4);
                self.spawn_batch(planet, Species::Fox, 2);
                self.founder_rescues = self
                    .founder_rescues
                    .saturating_add((self.len() - before) as u64);
            }
        }

        #[cfg(test)]
        crate::sim::perf_probe::lap("fauna.tail", &mut phase);
        self.last_step_ms = t0.elapsed().as_secs_f32() * 1000.0;
    }

    fn child_herd_id(&mut self, i: usize, sp: Species) -> u32 {
        if self.herd_id[i] != 0 {
            self.herd_id[i]
        } else if sp.forms_herd() {
            let id = self.next_herd_id;
            self.next_herd_id = self.next_herd_id.wrapping_add(1).max(1);
            id
        } else {
            0
        }
    }

    fn spawn_carcass(&mut self, x: f32, y: f32, biomass: f32) {
        if biomass <= 0.1 {
            return;
        }
        if self.carcasses.len() >= MAX_CARCASSES {
            self.carcasses.remove(0);
        }
        self.carcasses.push(Carcass {
            x,
            y,
            biomass,
            decay_days: CARCASS_LIFETIME_DAYS,
        });
    }

    /// Let carrion eaters strip carcasses. Cost is bounded by
    /// `MAX_CARCASSES`; each carcass does at most one grid query. A feeder can
    /// take one bite per tick, so a dense pile cannot refill a predator
    /// instantly. Returns the energy actually transferred into animals.
    fn feed_scavengers(
        &mut self,
        planet: &Planet,
        sim_dt: f32,
        killed: &[bool],
        n: usize,
    ) -> f32 {
        if self.carcasses.is_empty() || !(sim_dt > 0.0) {
            return 0.0;
        }
        let species = &self.species;
        let active = n.min(self.active_len());
        let xs = &self.x;
        let ys = &self.y;
        // Snapshot who is actually hungry. The spatial predicate then cannot
        // hand every carcass to the same already-full animal.
        let hungry: Vec<bool> = (0..active)
            .map(|idx| self.energy[idx] < self.max_energy[idx] * 0.995)
            .collect();
        let mut fed = vec![false; active];
        let mut kept: Vec<Carcass> = Vec::with_capacity(self.carcasses.len());
        let carrion = std::mem::take(&mut self.carcasses);
        let mut returned = 0.0f32;
        for mut c in carrion {
            let water = planet.is_water_at(c.x, c.y);
            let feeder = if c.is_edible() {
                self.spatial
                    .first_within(c.x, c.y, CARCASS_FEED_RADIUS, xs, ys, |idx| {
                        idx < active
                            && !killed.get(idx).copied().unwrap_or(false)
                            && !fed[idx]
                            && hungry[idx]
                            && species[idx].seeks_carrion()
                            && can_reach_carcass(species[idx], water)
                    })
            } else {
                None
            };
            if let Some(fi) = feeder {
                let efficiency = species[fi].carrion_efficiency();
                let energy_per_biomass =
                    CARCASS_ENERGY_PER_BIOMASS * c.freshness() * efficiency;
                if energy_per_biomass > 0.01 {
                    let appetite = (self.max_energy[fi] - self.energy[fi]).max(0.0);
                    let bite = c
                        .biomass
                        .min(CARCASS_BITE_BIOMASS_PER_DAY * sim_dt)
                        .min(appetite / energy_per_biomass);
                    if bite > 0.001 {
                        let gained = bite * energy_per_biomass;
                        self.energy[fi] = (self.energy[fi] + gained).min(self.max_energy[fi]);
                        // Meat also repairs a little tissue, never more than
                        // the bite's physical mass can justify.
                        self.health[fi] =
                            (self.health[fi] + bite * 0.06).min(self.max_health[fi]);
                        c.biomass -= bite;
                        fed[fi] = true;
                        returned += gained;
                        self.total_scavenge_events =
                            self.total_scavenge_events.saturating_add(1);
                    }
                }
            }
            // Rot continues independently of feeding: meat dries and decays
            // even if no animal ever finds it.
            c.biomass *= (1.0 - CARCASS_ROT_BIOMASS_PER_DAY * sim_dt).clamp(0.0, 1.0);
            c.decay_days -= sim_dt;
            if !c.is_gone() {
                kept.push(c);
            }
        }
        self.carcasses = kept;
        returned
    }
    /// One deterministic push-apart pass for exact overlaps.
    ///
    /// Neighbour pairs are found through the (rebuilt) spatial grid, so the
    /// cost stays O(n) in the number of active agents.  Corrections are
    /// symmetric, capped per tick, and terrain-checked: an animal is never
    /// pushed into water it cannot inhabit.
    fn resolve_overlaps(&mut self, n: usize, planet: &Planet) {
        if n < 2 {
            return;
        }
        self.separation.rebuild(&self.x[..n], &self.y[..n]);
        // Push vectors are accumulated per animal from one frozen snapshot and
        // then applied in row order. Each animal's neighbours are independent,
        // so the scans run in parallel while the floating-point result stays
        // deterministic.
        let pushes: Vec<(f32, f32)> = {
            let spatial = &self.separation;
            let xs = &self.x;
            let ys = &self.y;
            let ids = &self.ids;
            let sps = &self.species;
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let min_i = sps[i].personal_space() * HARD_SEPARATION_FRACTION;
                    let mut px = 0.0f32;
                    let mut py = 0.0f32;
                    spatial.for_each_neighbor(
                        i,
                        xs[i],
                        ys[i],
                        PUSH_QUERY_RADIUS,
                        xs,
                        ys,
                        |j, dx, dy, d2| {
                            if j == i || !share_domain(sps[i], sps[j]) {
                                return;
                            }
                            let min_sep =
                                (min_i + sps[j].personal_space() * HARD_SEPARATION_FRACTION) * 0.5;
                            if d2 >= min_sep * min_sep {
                                return;
                            }
                            let d = d2.sqrt();
                            let (ux, uy) = if d > 1e-3 {
                                (dx / d, dy / d)
                            } else if j > i {
                                // Identical points: deterministic pair direction.
                                let a = pair_angle(ids[i], ids[j]);
                                (a.cos(), a.sin())
                            } else {
                                let a = pair_angle(ids[j], ids[i]);
                                (-a.cos(), -a.sin())
                            };
                            let half = (min_sep - d).max(0.0) * 0.5;
                            px -= ux * half;
                            py -= uy * half;
                        },
                    );
                    (px, py)
                })
                .collect()
        };
        for i in 0..n {
            let (px, py) = pushes[i];
            if px.abs() < 1e-5 && py.abs() < 1e-5 {
                continue;
            }
            let len = (px * px + py * py).sqrt();
            let scale = if len > MAX_PUSH_PER_TICK {
                MAX_PUSH_PER_TICK / len
            } else {
                1.0
            };
            let nx = (self.x[i] + px * scale).rem_euclid(GRID_W as f32);
            let ny = (self.y[i] + py * scale).clamp(6.0, (GRID_H - 7) as f32);
            if position_valid(planet, self.species[i], nx, ny) {
                self.x[i] = nx;
                self.y[i] = ny;
                self.walk_phase[i] =
                    (self.walk_phase[i] + len * scale * 1.1).rem_euclid(TAU);
                self.moving[i] = true;
            }
        }
    }
    /// Record the courtship that leads to a juvenile at a real breeding event.
    /// Partner is the nearest same-species adult; a lone parent pairs with
    /// itself so the animation still reads as family life.
    fn record_birth_courtship(
        &self,
        courtship: &mut CourtshipSystem,
        i: usize,
        bx: f32,
        by: f32,
    ) {
        if i >= self.ids.len() {
            return;
        }
        let partner = self.nearest_same_species_adult(i, 12.0);
        // The newborn already exists at (bx, by): show the real birth now,
        // anchored to that point. The pair below is only a short celebration
        // that follows the live animals.
        courtship.birth_burst(bx, by, PairKind::Animal(self.species[i]));
        courtship.record_animal(self.ids[i], partner, self.species[i], bx, by);
    }

    fn nearest_same_species_adult(&self, i: usize, radius: f32) -> u64 {
        let sp = self.species[i];
        let mut best = self.ids[i];
        let mut best_d2 = radius * radius;
        let x = self.x[i];
        let y = self.y[i];
        let half_w = GRID_W as f32 * 0.5;
        for j in 0..self.active_len() {
            if j == i || self.species[j] != sp || self.age_days[j] < 6.0 {
                continue;
            }
            let mut dx = (self.x[j] - x).abs();
            if dx > half_w {
                dx = GRID_W as f32 - dx;
            }
            let dy = self.y[j] - y;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best = self.ids[j];
            }
        }
        best
    }

    pub fn remove_at(&mut self, i: usize) {
        if i >= self.ids.len() {
            return;
        }
        let active = self.active_len();
        if i < active {
            let last = self.ids.len() - 1;
            self.swap_rows(i, active - 1);
            if active - 1 != last {
                self.swap_rows(active - 1, last);
            }
            fauna_rows_pop!(self);
            self.active_count = active - 1;
        } else {
            let last = self.ids.len() - 1;
            if i != last {
                self.swap_rows(i, last);
            }
            fauna_rows_pop!(self);
        }
    }

    pub fn recount(&mut self) {
        let mut h = 0;
        let mut p = 0;
        let mut o = 0;
        let mut s = 0;
        for &sp in &self.species {
            if sp.is_herbivore_prey() {
                h += 1;
            } else if sp.is_predator() {
                p += 1;
            } else {
                o += 1;
            }
            if sp.is_scavenger() {
                s += 1;
            }
        }
        self.herbivore_count = h;
        self.predator_count = p;
        self.aquatic_aerial_count = o;
        self.scavenger_count = s;
    }

    pub fn find_closest_at(&self, px: f32, py: f32, max_dist: f32) -> Option<usize> {
        let mut best = None;
        let mut best_d2 = max_dist * max_dist;
        for i in 0..self.ids.len() {
            let dx = SpatialGrid::wrapped_dx(px, self.x[i]);
            let dy = self.y[i] - py;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best = Some(i);
            }
        }
        best
    }

    pub fn snapshot_by_id(&self, id: u64) -> Option<FaunaSnapshot> {
        let idx = self.ids.iter().position(|&x| x == id)?;
        Some(FaunaSnapshot {
            id: self.ids[idx],
            species: self.species[idx],
            x: self.x[idx],
            y: self.y[idx],
            energy: self.energy[idx],
            max_energy: self.max_energy[idx],
            health: self.health[idx],
            max_health: self.max_health[idx],
            hunger: self.hunger[idx],
            sex: self.sex[idx],
            herd_id: self.herd_id[idx],
            disease: self.disease[idx],
            age_days: self.age_days[idx],
            generation: self.generation[idx],
            state: self.state[idx],
        })
    }
}

fn tier_index(tier: FaunaTier) -> usize {
    match tier {
        FaunaTier::Herbivore => 0,
        FaunaTier::Predator => 1,
        FaunaTier::Other => 2,
    }
}

/// True when `(x, y)` is a legal spawn tile for `sp`. `relaxed` drops the
/// biome preference after many failed attempts so a species can still appear
/// on a world that happens to lack its favourite biome.
fn spawn_ok(planet: &Planet, sp: Species, x: f32, y: f32, relaxed: bool) -> bool {
    if x < 0.0 || x >= GRID_W as f32 || y < 4.0 || y >= (GRID_H - 4) as f32 {
        return false;
    }
    let b = planet.biome[planet.idx_at(x, y)];
    if sp.is_aquatic() {
        return b.is_water();
    }
    if sp.is_aerial() {
        return true;
    }
    if b.is_water() {
        return false;
    }
    relaxed || sp.prefers_biome(b)
}

/// Can `sp` physically reach a carcass lying in water (`aquatic == true`) or
/// on land? Aerial scavengers can drop onto either; a bear can wade to a
/// shoreline fish; land animals cannot eat a carcass underwater.
fn can_reach_carcass(sp: Species, aquatic: bool) -> bool {
    if sp.is_aerial() {
        true
    } else if aquatic {
        sp.is_aquatic() || sp == Species::Bear
    } else {
        !sp.is_aquatic()
    }
}

/// Nearest carcass in `(dx, dy)` form that `sp` can actually eat. Empty,
/// rotted and inaccessible remains are ignored, so a predator never chases
/// free scenery.
fn nearest_carcass(
    planet: &Planet,
    carcasses: &[Carcass],
    sp: Species,
    qx: f32,
    qy: f32,
    radius: f32,
) -> Option<(f32, f32)> {
    let r2 = radius * radius;
    let mut best: Option<(f32, f32)> = None;
    let mut best_d2 = r2;
    for c in carcasses {
        if !c.is_edible() || !can_reach_carcass(sp, planet.is_water_at(c.x, c.y)) {
            continue;
        }
        let dx = SpatialGrid::wrapped_dx(qx, c.x);
        let dy = c.y - qy;
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            best = Some((dx, dy));
        }
    }
    best
}

fn fauna_spawn_position(
    planet: &Planet,
    region: usize,
    species: Species,
    rng: &mut StdRng,
) -> Option<(f32, f32)> {
    let cx = region % crate::sim::cohorts::COHORT_COLS;
    let cy = (region / crate::sim::cohorts::COHORT_COLS).min(crate::sim::cohorts::COHORT_ROWS - 1);
    let x0 = (cx * crate::sim::cohorts::REGION_TILE_W) as f32;
    let y0 = (cy * crate::sim::cohorts::REGION_TILE_H) as f32;
    let w = crate::sim::cohorts::REGION_TILE_W as f32;
    let h = crate::sim::cohorts::REGION_TILE_H as f32;
    for _ in 0..32 {
        let px = rng.gen_range(x0..(x0 + w)).rem_euclid(GRID_W as f32);
        let py = rng.gen_range(y0..(y0 + h)).clamp(6.0, (GRID_H - 7) as f32);
        if spawn_ok(planet, species, px, py, true) {
            return Some((px, py));
        }
    }
    let mut y = y0 as usize;
    while y < (y0 as usize + crate::sim::cohorts::REGION_TILE_H).min(GRID_H) {
        let mut x = x0 as usize;
        while x < (x0 as usize + crate::sim::cohorts::REGION_TILE_W).min(GRID_W) {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            if spawn_ok(planet, species, px, py, true) {
                return Some((px, py));
            }
            x += 4;
        }
        y += 4;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A world with no animals, for tightly controlled ecology experiments.
    fn empty_world(seed: u64) -> (FaunaWorld, Planet) {
        let planet = Planet::generate(seed);
        let mut world = FaunaWorld::new(seed, &planet, 8, 4);
        while world.len() > 0 {
            world.remove_at(0);
        }
        world.active_count = 0;
        world.carcasses.clear();
        world.founder_rescue = false;
        world.recount();
        (world, planet)
    }

    /// A generously wide land tile so test animals never bounce off water.
    fn land_point(planet: &Planet) -> (f32, f32) {
        let mut best = (GRID_W as f32 * 0.5, GRID_H as f32 * 0.5);
        for y in (20..GRID_H - 20).step_by(8) {
            for x in (20..GRID_W - 20).step_by(8) {
                let mut clear = true;
                for dy in -6..=6 {
                    for dx in -6..=6 {
                        if planet.is_water_at((x as f32 + dx as f32 * 4.0), (y as f32 + dy as f32 * 4.0)) {
                            clear = false;
                            break;
                        }
                    }
                    if !clear {
                        break;
                    }
                }
                if clear {
                    return (x as f32, y as f32);
                }
                best = (x as f32, y as f32);
            }
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn add(
        world: &mut FaunaWorld,
        sp: Species,
        x: f32,
        y: f32,
        sex: u8,
        herd: u32,
        energy: f32,
        health: f32,
        age: f32,
    ) -> usize {
        let max_e = match sp {
            Species::Bison | Species::Bear | Species::Elk => 170.0,
            Species::Wolf | Species::Cougar => 150.0,
            Species::Seal => 125.0,
            Species::Fox | Species::Hare | Species::Crab => 95.0,
            Species::Fish | Species::Eagle | Species::Vulture => 110.0,
            _ => 105.0,
        };
        world.push_agent(sp, x, y, 1.0, 0.0, energy.min(max_e), max_e, 1, sex, herd);
        let i = world.active_len() - 1;
        world.health[i] = health.min(sp.max_health());
        world.max_health[i] = sp.max_health();
        world.age_days[i] = age;
        i
    }

    #[test]
    fn health_is_a_separate_pool_from_energy() {
        let (mut world, mut planet) = empty_world(0xE0A1);
        let mut courtship = CourtshipSystem::new(0xE0A1);
        let (x, y) = land_point(&planet);
        // Same species, same energy, very different tissue health.
        let a = add(&mut world, Species::Deer, x, y, 0, 0, 100.0, 6.0, 5.0);
        let b = add(&mut world, Species::Deer, x + 2.0, y, 1, 0, 100.0, 70.0, 5.0);
        for _ in 0..30 {
            world.step(&mut planet, 0.1, 10_000, &mut courtship);
        }
        assert!(
            world.health[a] > 6.0,
            "injured animal should regenerate health while fed (got {})",
            world.health[a]
        );
        assert!(
            (world.health[b] - 70.0).abs() < 0.01,
            "healthy animal must stay at its cap, got {}",
            world.health[b]
        );
        assert!(
            world.energy[a] > world.health[a],
            "energy and health must remain independent values ({} vs {})",
            world.energy[a],
            world.health[a]
        );
        assert!(
            world.hunger[a] < 0.5,
            "fed animal should not be starving, hunger {}",
            world.hunger[a]
        );
    }

    #[test]
    fn stored_herd_keeps_cohesion_around_its_leader() {
        let (mut world, mut planet) = empty_world(0x4E4D);
        let mut courtship = CourtshipSystem::new(0x4E4D);
        let (cx, cy) = land_point(&planet);
        let mut herd = Vec::new();
        for k in 0..7 {
            let ox = (k as f32 - 3.0) * 2.2;
            let oy = ((k * 3) % 5) as f32 - 2.0;
            herd.push(add(
                &mut world,
                Species::Hare,
                cx + ox,
                cy + oy,
                0,
                77,
                85.0,
                38.0,
                20.0,
            ));
        }
        // Solitary control outside the herd should not be dragged in.
        let lone = add(
            &mut world,
            Species::Hare,
            cx + 120.0,
            cy,
            1,
            0,
            85.0,
            38.0,
            20.0,
        );
        for _ in 0..80 {
            world.step(&mut planet, 0.1, 10_000, &mut courtship);
        }
        let lx = world.x[herd[0]];
        let ly = world.y[herd[0]];
        let mut mean = 0.0f32;
        let mut max = 0.0f32;
        for &i in &herd {
            assert_eq!(world.herd_id[i], 77, "stored herd id must survive ticks");
            let dx = SpatialGrid::wrapped_dx(world.x[i], lx);
            let dy = world.y[i] - ly;
            let d = (dx * dx + dy * dy).sqrt();
            mean += d;
            max = max.max(d);
        }
        mean /= herd.len() as f32;
        // Smoothed steering and hard personal-space separation keep the herd
        // looser than the old instant-velocity model while it still follows
        // the leader; allow for that personal space.
        assert!(
            mean < 18.0,
            "herd should stay cohesive; mean distance to leader {mean:.2}, max {max:.2}"
        );
        assert!(
            max < 26.0,
            "a herd member drifted too far from the leader ({max:.2})"
        );
        assert_eq!(world.herd_id[lone], 0);
    }

    #[test]
    fn predation_reduces_prey_population_and_leaves_carrion() {
        let (mut world, mut planet) = empty_world(0xB10D);
        let mut courtship = CourtshipSystem::new(0xB10D);
        let (cx, cy) = land_point(&planet);
        let initial;
        {
            // 100 injured hares (slow, no breeding age) vs 10 wolves at their
            // heels. This is the population effect the shallow model lacked.
            for k in 0..100 {
                let x = cx + ((k % 10) as f32 - 5.0) * 1.4;
                let y = cy + ((k / 10) as f32 - 5.0) * 1.4;
                add(&mut world, Species::Hare, x, y, 0, 1, 70.0, 12.0, 1.0);
            }
            for k in 0..10 {
                let x = cx + ((k % 5) as f32 - 2.0) * 1.2;
                let y = cy + ((k / 5) as f32 - 1.0) * 1.2;
                add(&mut world, Species::Wolf, x, y, 1, 2, 140.0, 82.0, 1.0);
            }
            world.recount();
            initial = world.herbivore_count;
        }
        for _ in 0..160 {
            world.step(&mut planet, 0.2, 5_000, &mut courtship);
        }
        assert!(
            world.total_predation_kills > 0,
            "predators never killed prey over 32 simulated days"
        );
        assert!(
            world.herbivore_count < initial,
            "predation did not reduce the prey population ({} -> {})",
            initial,
            world.herbivore_count
        );
        assert!(world.total_births == 0, "test prey must not breed");
    }

    #[test]
    fn scavengers_convert_carrion_into_energy() {
        let (mut world, mut planet) = empty_world(0x5CA7);
        let mut courtship = CourtshipSystem::new(0x5CA7);
        let (x, y) = land_point(&planet);
        world.spawn_carcass(x, y, 40.0);
        let v = add(&mut world, Species::Vulture, x + 2.0, y, 0, 0, 30.0, 32.0, 30.0);
        let before_energy = world.energy[v];
        let before_mass = world.carcasses[0].biomass;
        for _ in 0..10 {
            world.step(&mut planet, 0.5, 5_000, &mut courtship);
        }
        assert!(
            world.total_scavenge_events > 0,
            "vulture never fed on the carcass"
        );
        assert!(
            world.energy[v] > before_energy,
            "scavenging should return energy ({before_energy} -> {})",
            world.energy[v]
        );
        assert!(
            world.carcasses.first().map(|c| c.biomass).unwrap_or(0.0) < before_mass,
            "carrion biomass should fall as it is eaten"
        );
    }

    #[test]
    fn carcass_decays_fresh_to_bones_and_vanishes() {
        let (mut world, planet) = empty_world(0xC4A5);
        let (x, y) = land_point(&planet);
        world.spawn_carcass(x, y, 40.0);
        world.spatial.rebuild(&[], &[]);

        let fresh = world.carcasses[0];
        assert_eq!(fresh.stage(), CarcassStage::Fresh);
        assert!((fresh.freshness() - 1.0).abs() < 1e-6);
        let fresh_energy = fresh.meat_energy();
        assert!(fresh_energy > 100.0, "a 40 kg carcass must be real food");

        // Rot proceeds even when no animal is near.
        let _ = world.feed_scavengers(&planet, 0.5, &[], 0);
        let decayed = world.carcasses[0];
        assert!(decayed.biomass < fresh.biomass);
        assert!(decayed.meat_energy() < fresh_energy);
        assert!(decayed.decay_days < CARCASS_LIFETIME_DAYS);

        // Turning -> rotten -> bones, with strictly falling food value.
        world.carcasses[0].decay_days = 4.0; // age 5.0 days
        let rotten = world.carcasses[0];
        assert_eq!(rotten.stage(), CarcassStage::Rotten);
        assert!(rotten.meat_energy() < fresh_energy * 0.6);
        assert!(rotten.is_edible());

        world.carcasses[0].decay_days = 0.2; // age 8.8 days
        let bones = world.carcasses[0];
        assert_eq!(bones.stage(), CarcassStage::Bones);
        assert_eq!(bones.meat_energy(), 0.0);
        assert!(!bones.is_edible(), "bones must not be free food");

        let _ = world.feed_scavengers(&planet, 0.5, &[], 0);
        assert!(
            world.carcasses.is_empty(),
            "spent carrion must leave the bounded pool"
        );

        // v9-v13 saves could carry a 90-day decay budget. The derived age
        // clamps it to a fresh carcass instead of months of free meat.
        let legacy = Carcass {
            x,
            y,
            biomass: 12.0,
            decay_days: 90.0,
        };
        assert_eq!(legacy.age_days(), 0.0);
        assert_eq!(legacy.stage(), CarcassStage::Fresh);
    }

    #[test]
    fn carcass_diet_efficiency_orders_scavenger_carnivore_omnivore_herbivore() {
        let scavenger = Species::Vulture.carrion_efficiency();
        let carnivore = Species::Wolf.carrion_efficiency();
        let omnivore = Species::Boar.carrion_efficiency();
        let herbivore = Species::Deer.carrion_efficiency();
        assert!(scavenger > carnivore, "scavengers must digest rot best");
        assert!(carnivore > omnivore);
        assert!(omnivore > herbivore);
        assert!(herbivore < 0.1);
        assert!(!Species::Deer.seeks_carrion());
        assert!(Species::Wolf.seeks_carrion());
        assert!(Species::Boar.seeks_carrion());

        // The trait must change what a real feeding event returns, not just a
        // label: same fresh carcass, same starting energy, different gut.
        let feed_once = |sp: Species, seed: u64| -> (f32, f32, f32) {
            let (mut world, planet) = empty_world(seed);
            let (x, y) = land_point(&planet);
            world.spawn_carcass(x, y, 40.0);
            let i = add(
                &mut world,
                sp,
                x + 1.5,
                y,
                0,
                0,
                20.0,
                sp.max_health(),
                30.0,
            );
            let n = world.active_len();
            world.spatial.rebuild(&world.x[..n], &world.y[..n]);
            let before_energy = world.energy[i];
            let before_mass = world.carcasses[0].biomass;
            let returned = world.feed_scavengers(&planet, 0.5, &[], n);
            (
                returned,
                world.energy[i] - before_energy,
                before_mass - world.carcasses[0].biomass,
            )
        };

        let (vulture_gain, vulture_delta, vulture_mass) = feed_once(Species::Vulture, 0xD1E7);
        let (wolf_gain, wolf_delta, wolf_mass) = feed_once(Species::Wolf, 0xD1E8);
        let (boar_gain, boar_delta, boar_mass) = feed_once(Species::Boar, 0xD1E9);
        let (deer_gain, deer_delta, _) = feed_once(Species::Deer, 0xD1EA);

        assert!(vulture_gain > 0.0 && wolf_gain > 0.0 && boar_gain > 0.0);
        assert!(
            vulture_gain > wolf_gain && wolf_gain > boar_gain,
            "digestion order broken: {vulture_gain} / {wolf_gain} / {boar_gain}"
        );
        assert!((vulture_delta - vulture_gain).abs() < 1e-4);
        assert!((wolf_delta - wolf_gain).abs() < 1e-4);
        assert!((boar_delta - boar_gain).abs() < 1e-4);
        assert_eq!(deer_gain, 0.0, "herbivores must not gain meat energy");
        assert_eq!(deer_delta, 0.0);

        // Energy transferred is bounded by the meat removed times its gross
        // energy density. No hidden multiplier can create food.
        let gross = |mass: f32| mass * CARCASS_ENERGY_PER_BIOMASS;
        assert!(vulture_gain <= gross(vulture_mass) + 1e-3);
        assert!(wolf_gain <= gross(wolf_mass) + 1e-3);
        assert!(boar_gain <= gross(boar_mass) + 1e-3);
    }

    #[test]
    fn empty_carcass_pool_and_bones_give_no_free_food() {
        let (mut world, mut planet) = empty_world(0xE0F0);
        let mut courtship = CourtshipSystem::new(0xE0F0);
        let (x, y) = land_point(&planet);
        let v = add(&mut world, Species::Vulture, x, y, 0, 0, 30.0, 32.0, 30.0);
        let before = world.energy[v];
        for _ in 0..10 {
            world.step(&mut planet, 0.5, 5_000, &mut courtship);
        }
        assert_eq!(world.total_scavenge_events, 0);
        assert!(world.energy[v] <= before, "empty world must not feed anyone");

        // A skeleton in the same spot is scenery, not a meal.
        world.spawn_carcass(x + 1.0, y, 12.0);
        world.carcasses[0].decay_days = 0.2;
        let before_bones = world.energy[v];
        let _ = world.feed_scavengers(&planet, 0.5, &[], world.active_len());
        assert_eq!(world.energy[v], before_bones);
        assert_eq!(world.total_scavenge_events, 0);
    }

    #[test]
    fn carcass_pool_is_capped_and_deterministic() {
        fn build(seed: u64) -> FaunaWorld {
            let (mut world, _planet) = empty_world(seed);
            for k in 0..(MAX_CARCASSES + 20) {
                let x = (k % 50) as f32 + 10.0;
                let y = (k / 50) as f32 + 20.0;
                world.spawn_carcass(x, y, 1.0 + k as f32 * 0.25);
            }
            world
        }
        let a = build(0xCA9A);
        let b = build(0xCA9A);
        assert_eq!(a.carcasses.len(), MAX_CARCASSES);
        assert_eq!(b.carcasses.len(), MAX_CARCASSES);
        for (ca, cb) in a.carcasses.iter().zip(b.carcasses.iter()) {
            assert_eq!(
                (ca.x, ca.y, ca.biomass, ca.decay_days),
                (cb.x, cb.y, cb.biomass, cb.decay_days)
            );
            assert_eq!(ca.decay_days, CARCASS_LIFETIME_DAYS);
        }
        // FIFO eviction: the first twenty spawned were recycled.
        let first = &a.carcasses[0];
        assert_eq!((first.x, first.y), (30.0, 20.0));
    }

    #[test]
    fn carcass_hungry_predator_prefers_carrion_over_a_chase() {
        let (mut world, mut planet) = empty_world(0xC0DE);
        let mut courtship = CourtshipSystem::new(0xC0DE);
        let (x, y) = land_point(&planet);
        let corpse_x = x + 16.0;
        world.spawn_carcass(corpse_x, y, 40.0);
        // Live prey is nearby, but a hungry wolf should take the free meal.
        add(&mut world, Species::Hare, x - 8.0, y, 0, 0, 70.0, 38.0, 10.0);
        let wolf = add(&mut world, Species::Wolf, x, y, 1, 0, 60.0, 82.0, 30.0);
        world.step(&mut planet, 0.1, 5_000, &mut courtship);
        assert_eq!(
            world.state[wolf],
            FaunaState::Foraging,
            "hungry predator ignored the carcass"
        );
        assert_eq!(world.total_predation_kills, 0);
    }
}
