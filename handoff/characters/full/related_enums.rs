//! Real enums used by the humanoid generator, copied verbatim from the
//! repository at the handoff base commit.
//!
//! Paths:
//!   TechEra        -> src/sim/tech.rs              (lines ~17-85)
//!   CultureStyle   -> src/sim/civilization.rs      (lines ~37-65)
//!   CitizenRole    -> src/sim/civilization.rs      (lines ~136-152)
//!   WealthTier     -> src/ui/pixel_sprites.rs      (lines ~200-255)
//!
//! Imports used by the originals: `std::fmt` (TechEra Display) and
//! `crate::sim::planet::Biome` (CultureStyle::from_biome). The skill/era
//! helper `Discovery` is only needed by the `#[cfg(test)]` constructor and is
//! deliberately omitted here.

// ---- src/sim/tech.rs -------------------------------------------------------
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

impl fmt::Display for TechEra {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }

// ---- src/sim/civilization.rs ----------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CultureStyle {
    Timberland,
    Sunstone,
    Verdant,
    Highland,
}

impl CultureStyle {
    pub fn name(self) -> &'static str {
        match self {
            CultureStyle::Timberland => "Timberland",
            CultureStyle::Sunstone => "Sunstone",
            CultureStyle::Verdant => "Verdant",
            CultureStyle::Highland => "Highland",
        }
    }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CitizenRole {
    Forager,
    Builder,
    Scholar,
    Healer,
}

impl CitizenRole {
    pub fn name(self) -> &'static str {
        match self {
            CitizenRole::Forager => "Forager",
            CitizenRole::Builder => "Builder",
            CitizenRole::Scholar => "Scholar",
            CitizenRole::Healer => "Healer",
        }
    }

// ---- src/ui/pixel_sprites.rs ----------------------------------------------
/// Coarse prosperity band used to pick richer trims, extra windows, awnings,
/// gardens and machinery without adding per-building economy state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum WealthTier {
    Humble = 0,
    Comfortable = 1,
    Wealthy = 2,
}

impl WealthTier {
    pub const ALL: [WealthTier; 3] = [
        WealthTier::Humble,
        WealthTier::Comfortable,
        WealthTier::Wealthy,
    ];

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    #[allow(dead_code)]
    pub fn name(self) -> &'static str {
        match self {
            WealthTier::Humble => "Humble",
            WealthTier::Comfortable => "Comfortable",
            WealthTier::Wealthy => "Wealthy",
        }
    }
