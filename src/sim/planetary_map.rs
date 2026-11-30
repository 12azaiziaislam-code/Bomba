//! Procedural surfaces for every landable body in the solar system.
//!
//! The Earth keeps its high-resolution `Planet` map. This module gives every
//! other planet and moon a real tile map with terrain, temperature, ice,
//! resource deposits, hazard zones, habitability and surveyed landing sites.
//! Maps are deterministic from the world seed and the body name, and they are
//! regenerated (not serialized) when a world is loaded.

use crate::sim::planet::{fbm3, hash3, lerp_u8};
use crate::sim::solar_system::{BodyKind, CelestialBody};
use std::cmp::Ordering;
use std::f32::consts::PI;

pub const PLANETARY_W: usize = 320;
pub const PLANETARY_H: usize = 160;
pub const PLANETARY_TEX_W: usize = PLANETARY_W * 2;
pub const PLANETARY_TEX_H: usize = PLANETARY_H * 2;
/// Upper bound on surveyed pads per body. The UI and save format stay small.
pub const MAX_LANDING_SITES: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    Iron,
    Silicates,
    WaterIce,
    Carbon,
    RareMetals,
    Helium3,
    Hydrogen,
    Sulfur,
    Organics,
    Uranium,
}

impl ResourceKind {
    pub const ALL: [ResourceKind; 10] = [
        ResourceKind::Iron,
        ResourceKind::Silicates,
        ResourceKind::WaterIce,
        ResourceKind::Carbon,
        ResourceKind::RareMetals,
        ResourceKind::Helium3,
        ResourceKind::Hydrogen,
        ResourceKind::Sulfur,
        ResourceKind::Organics,
        ResourceKind::Uranium,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ResourceKind::Iron => "Iron",
            ResourceKind::Silicates => "Silicates",
            ResourceKind::WaterIce => "Water Ice",
            ResourceKind::Carbon => "Carbon",
            ResourceKind::RareMetals => "Rare Metals",
            ResourceKind::Helium3 => "Helium-3",
            ResourceKind::Hydrogen => "Hydrogen",
            ResourceKind::Sulfur => "Sulfur",
            ResourceKind::Organics => "Organics",
            ResourceKind::Uranium => "Uranium",
        }
    }

    pub fn color(self) -> [u8; 3] {
        match self {
            ResourceKind::Iron => [158, 92, 62],
            ResourceKind::Silicates => [184, 176, 158],
            ResourceKind::WaterIce => [150, 214, 244],
            ResourceKind::Carbon => [78, 78, 88],
            ResourceKind::RareMetals => [224, 184, 70],
            ResourceKind::Helium3 => [120, 238, 255],
            ResourceKind::Hydrogen => [188, 174, 255],
            ResourceKind::Sulfur => [230, 210, 78],
            ResourceKind::Organics => [94, 178, 96],
            ResourceKind::Uranium => [120, 235, 120],
        }
    }

    pub fn is_volatile(self) -> bool {
        matches!(
            self,
            ResourceKind::WaterIce | ResourceKind::Helium3 | ResourceKind::Hydrogen
        )
    }

    fn index(self) -> usize {
        match self {
            ResourceKind::Iron => 0,
            ResourceKind::Silicates => 1,
            ResourceKind::WaterIce => 2,
            ResourceKind::Carbon => 3,
            ResourceKind::RareMetals => 4,
            ResourceKind::Helium3 => 5,
            ResourceKind::Hydrogen => 6,
            ResourceKind::Sulfur => 7,
            ResourceKind::Organics => 8,
            ResourceKind::Uranium => 9,
        }
    }

    fn from_u8(v: u8) -> Self {
        ResourceKind::ALL
            .get(v as usize)
            .copied()
            .unwrap_or(ResourceKind::Silicates)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HazardKind {
    Vacuum,
    Radiation,
    ExtremeHeat,
    ExtremeCold,
    ToxicAtmosphere,
    AcidRain,
    HighPressure,
    DustStorms,
    MeteorImpacts,
    Hurricane,
}

impl HazardKind {
    pub const ALL: [HazardKind; 10] = [
        HazardKind::Vacuum,
        HazardKind::Radiation,
        HazardKind::ExtremeHeat,
        HazardKind::ExtremeCold,
        HazardKind::ToxicAtmosphere,
        HazardKind::AcidRain,
        HazardKind::HighPressure,
        HazardKind::DustStorms,
        HazardKind::MeteorImpacts,
        HazardKind::Hurricane,
    ];

    pub fn name(self) -> &'static str {
        match self {
            HazardKind::Vacuum => "Vacuum",
            HazardKind::Radiation => "Solar Radiation",
            HazardKind::ExtremeHeat => "Extreme Heat",
            HazardKind::ExtremeCold => "Extreme Cold",
            HazardKind::ToxicAtmosphere => "Toxic Atmosphere",
            HazardKind::AcidRain => "Acid Rain",
            HazardKind::HighPressure => "Crushing Pressure",
            HazardKind::DustStorms => "Dust Storms",
            HazardKind::MeteorImpacts => "Meteor Impacts",
            HazardKind::Hurricane => "Supersonic Storms",
        }
    }

    pub fn color(self) -> [u8; 3] {
        match self {
            HazardKind::Vacuum => [180, 200, 230],
            HazardKind::Radiation => [220, 120, 255],
            HazardKind::ExtremeHeat => [255, 92, 52],
            HazardKind::ExtremeCold => [110, 190, 255],
            HazardKind::ToxicAtmosphere => [190, 210, 60],
            HazardKind::AcidRain => [170, 230, 80],
            HazardKind::HighPressure => [240, 150, 70],
            HazardKind::DustStorms => [210, 160, 100],
            HazardKind::MeteorImpacts => [240, 80, 80],
            HazardKind::Hurricane => [120, 180, 255],
        }
    }

    fn index(self) -> usize {
        match self {
            HazardKind::Vacuum => 0,
            HazardKind::Radiation => 1,
            HazardKind::ExtremeHeat => 2,
            HazardKind::ExtremeCold => 3,
            HazardKind::ToxicAtmosphere => 4,
            HazardKind::AcidRain => 5,
            HazardKind::HighPressure => 6,
            HazardKind::DustStorms => 7,
            HazardKind::MeteorImpacts => 8,
            HazardKind::Hurricane => 9,
        }
    }

    fn from_u8(v: u8) -> Self {
        HazardKind::ALL
            .get(v as usize)
            .copied()
            .unwrap_or(HazardKind::Vacuum)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceClass {
    Rocky,
    Ocean,
    GasGiant,
}

impl SurfaceClass {
    pub fn name(self) -> &'static str {
        match self {
            SurfaceClass::Rocky => "Rocky Surface",
            SurfaceClass::Ocean => "Ocean World",
            SurfaceClass::GasGiant => "Cloud Deck / Aerostat",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LandingSiteType {
    Ground,
    Polar,
    Aerostat,
    Subsurface,
}

impl LandingSiteType {
    pub fn name(self) -> &'static str {
        match self {
            LandingSiteType::Ground => "Ground",
            LandingSiteType::Polar => "Polar",
            LandingSiteType::Aerostat => "Aerostat",
            LandingSiteType::Subsurface => "Subsurface",
        }
    }
}

#[derive(Clone, Debug)]
pub struct LandingSite {
    pub id: usize,
    pub name: String,
    pub x: usize,
    pub y: usize,
    pub site_type: LandingSiteType,
    /// 0..1 survey score: flat, safe, habitable, resource-rich ground.
    pub quality: f32,
    pub hazard: f32,
    pub habitability: f32,
    pub resource_richness: f32,
    pub mean_temp_c: f32,
    pub resources: Vec<ResourceKind>,
}

#[derive(Clone, Debug)]
pub struct ResourceDepositSummary {
    pub kind: ResourceKind,
    pub tiles: u32,
    pub avg_richness: f32,
    pub max_richness: f32,
    pub total_units: f64,
}

#[derive(Clone, Debug)]
pub struct HazardSummary {
    pub kind: HazardKind,
    pub coverage: f32,
    pub mean_severity: f32,
}

#[derive(Clone, Debug)]
pub struct BiomeSummary {
    pub kind: BiomeKind,
    pub coverage: f32,
}

#[derive(Clone, Debug)]
pub struct SurfaceSummary {
    pub body_idx: usize,
    pub body_name: &'static str,
    pub class: SurfaceClass,
    pub mean_habitability: f32,
    pub mean_hazard: f32,
    pub water_coverage: f32,
    pub landing_site_count: usize,
    pub total_resource_units: f64,
    pub resources: Vec<ResourceDepositSummary>,
    pub hazards: Vec<HazardSummary>,
    pub biomes: Vec<BiomeSummary>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceOverlay {
    Terrain,
    Biome,
    Resources,
    Hazards,
    Habitability,
}

impl SurfaceOverlay {
    pub const ALL: [SurfaceOverlay; 5] = [
        SurfaceOverlay::Terrain,
        SurfaceOverlay::Biome,
        SurfaceOverlay::Resources,
        SurfaceOverlay::Hazards,
        SurfaceOverlay::Habitability,
    ];

    pub fn name(self) -> &'static str {
        match self {
            SurfaceOverlay::Terrain => "Terrain",
            SurfaceOverlay::Biome => "Biomes",
            SurfaceOverlay::Resources => "Resources",
            SurfaceOverlay::Hazards => "Hazards",
            SurfaceOverlay::Habitability => "Habitability",
        }
    }
}

/// Biome class derived from terrain, temperature, ice and the body's real
/// surface chemistry. This is a presentation/legibility layer over the same
/// generated tiles; it adds no independent simulation state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiomeKind {
    Ocean,
    Coast,
    Grassland,
    Desert,
    Tundra,
    IceCap,
    Regolith,
    Highland,
    Basin,
    Volcanic,
    CryoPlain,
    OrganicFlat,
    CloudBand,
    StormBand,
    MetalField,
    SulfurPlain,
}

impl BiomeKind {
    pub const ALL: [BiomeKind; 16] = [
        BiomeKind::Ocean,
        BiomeKind::Coast,
        BiomeKind::Grassland,
        BiomeKind::Desert,
        BiomeKind::Tundra,
        BiomeKind::IceCap,
        BiomeKind::Regolith,
        BiomeKind::Highland,
        BiomeKind::Basin,
        BiomeKind::Volcanic,
        BiomeKind::CryoPlain,
        BiomeKind::OrganicFlat,
        BiomeKind::CloudBand,
        BiomeKind::StormBand,
        BiomeKind::MetalField,
        BiomeKind::SulfurPlain,
    ];

    pub fn name(self) -> &'static str {
        match self {
            BiomeKind::Ocean => "Ocean",
            BiomeKind::Coast => "Coast",
            BiomeKind::Grassland => "Grassland",
            BiomeKind::Desert => "Desert",
            BiomeKind::Tundra => "Tundra",
            BiomeKind::IceCap => "Polar Ice Cap",
            BiomeKind::Regolith => "Regolith Plain",
            BiomeKind::Highland => "Highland",
            BiomeKind::Basin => "Basin",
            BiomeKind::Volcanic => "Volcanic Terrain",
            BiomeKind::CryoPlain => "Cryogenic Ice Plain",
            BiomeKind::OrganicFlat => "Organic Flat",
            BiomeKind::CloudBand => "Cloud Band",
            BiomeKind::StormBand => "Storm Band",
            BiomeKind::MetalField => "Metal-Rich Field",
            BiomeKind::SulfurPlain => "Sulfur Plain",
        }
    }

    pub fn color(self) -> [u8; 3] {
        match self {
            BiomeKind::Ocean => [28, 72, 128],
            BiomeKind::Coast => [86, 148, 164],
            BiomeKind::Grassland => [72, 132, 68],
            BiomeKind::Desert => [196, 142, 82],
            BiomeKind::Tundra => [132, 146, 132],
            BiomeKind::IceCap => [224, 238, 248],
            BiomeKind::Regolith => [136, 132, 126],
            BiomeKind::Highland => [176, 170, 158],
            BiomeKind::Basin => [82, 78, 76],
            BiomeKind::Volcanic => [178, 72, 42],
            BiomeKind::CryoPlain => [150, 196, 226],
            BiomeKind::OrganicFlat => [122, 128, 68],
            BiomeKind::CloudBand => [218, 196, 156],
            BiomeKind::StormBand => [192, 132, 82],
            BiomeKind::MetalField => [112, 120, 132],
            BiomeKind::SulfurPlain => [214, 194, 82],
        }
    }

    fn index(self) -> usize {
        match self {
            BiomeKind::Ocean => 0,
            BiomeKind::Coast => 1,
            BiomeKind::Grassland => 2,
            BiomeKind::Desert => 3,
            BiomeKind::Tundra => 4,
            BiomeKind::IceCap => 5,
            BiomeKind::Regolith => 6,
            BiomeKind::Highland => 7,
            BiomeKind::Basin => 8,
            BiomeKind::Volcanic => 9,
            BiomeKind::CryoPlain => 10,
            BiomeKind::OrganicFlat => 11,
            BiomeKind::CloudBand => 12,
            BiomeKind::StormBand => 13,
            BiomeKind::MetalField => 14,
            BiomeKind::SulfurPlain => 15,
        }
    }

    fn from_u8(v: u8) -> Self {
        BiomeKind::ALL
            .get(v as usize)
            .copied()
            .unwrap_or(BiomeKind::Regolith)
    }
}

#[derive(Clone, Debug)]
pub struct SurfaceTileInfo {
    pub body_idx: usize,
    pub x: usize,
    pub y: usize,
    pub elevation: f32,
    pub temperature_c: f32,
    pub ice: f32,
    pub habitability: f32,
    pub hazard: f32,
    pub hazard_kind: HazardKind,
    pub primary_resource: ResourceKind,
    pub secondary_resource: ResourceKind,
    pub resource_richness: f32,
    pub near_landing_site: Option<usize>,
    pub biome: BiomeKind,
}

#[derive(Clone, Copy)]
struct SurfaceProfile {
    class: SurfaceClass,
    resources: &'static [ResourceKind],
    hazards: &'static [HazardKind],
    palette: [[u8; 3]; 3],
    lat_swing: f32,
    lapse_rate: f32,
    crater_count: usize,
    water_ice: bool,
    band_frequency: f32,
}

const MERCURY_RES: [ResourceKind; 6] = [
    ResourceKind::Iron,
    ResourceKind::Silicates,
    ResourceKind::Sulfur,
    ResourceKind::RareMetals,
    ResourceKind::WaterIce,
    ResourceKind::Uranium,
];
const MERCURY_HAZ: [HazardKind; 5] = [
    HazardKind::Vacuum,
    HazardKind::Radiation,
    HazardKind::ExtremeHeat,
    HazardKind::ExtremeCold,
    HazardKind::MeteorImpacts,
];

const VENUS_RES: [ResourceKind; 4] = [
    ResourceKind::Sulfur,
    ResourceKind::Carbon,
    ResourceKind::Silicates,
    ResourceKind::RareMetals,
];
const VENUS_HAZ: [HazardKind; 4] = [
    HazardKind::ToxicAtmosphere,
    HazardKind::ExtremeHeat,
    HazardKind::HighPressure,
    HazardKind::AcidRain,
];

const MOON_RES: [ResourceKind; 5] = [
    ResourceKind::Silicates,
    ResourceKind::Iron,
    ResourceKind::WaterIce,
    ResourceKind::Helium3,
    ResourceKind::RareMetals,
];
const MOON_HAZ: [HazardKind; 4] = [
    HazardKind::Vacuum,
    HazardKind::Radiation,
    HazardKind::ExtremeCold,
    HazardKind::MeteorImpacts,
];

const IO_RES: [ResourceKind; 5] = [
    ResourceKind::Sulfur,
    ResourceKind::Silicates,
    ResourceKind::Iron,
    ResourceKind::RareMetals,
    ResourceKind::Helium3,
];
const IO_HAZ: [HazardKind; 4] = [
    HazardKind::ToxicAtmosphere,
    HazardKind::Radiation,
    HazardKind::ExtremeCold,
    HazardKind::MeteorImpacts,
];

const EUROPA_RES: [ResourceKind; 5] = [
    ResourceKind::WaterIce,
    ResourceKind::Silicates,
    ResourceKind::Organics,
    ResourceKind::Sulfur,
    ResourceKind::Helium3,
];
const EUROPA_HAZ: [HazardKind; 4] = [
    HazardKind::Vacuum,
    HazardKind::Radiation,
    HazardKind::ExtremeCold,
    HazardKind::MeteorImpacts,
];

const GANYMEDE_RES: [ResourceKind; 5] = [
    ResourceKind::WaterIce,
    ResourceKind::Iron,
    ResourceKind::Silicates,
    ResourceKind::RareMetals,
    ResourceKind::Helium3,
];
const GANYMEDE_HAZ: [HazardKind; 4] = [
    HazardKind::Vacuum,
    HazardKind::Radiation,
    HazardKind::ExtremeCold,
    HazardKind::MeteorImpacts,
];

const CALLISTO_RES: [ResourceKind; 5] = [
    ResourceKind::WaterIce,
    ResourceKind::Iron,
    ResourceKind::Silicates,
    ResourceKind::RareMetals,
    ResourceKind::Helium3,
];
const CALLISTO_HAZ: [HazardKind; 4] = [
    HazardKind::Vacuum,
    HazardKind::ExtremeCold,
    HazardKind::Radiation,
    HazardKind::MeteorImpacts,
];

const TITAN_RES: [ResourceKind; 5] = [
    ResourceKind::Organics,
    ResourceKind::Carbon,
    ResourceKind::WaterIce,
    ResourceKind::Helium3,
    ResourceKind::Silicates,
];
const TITAN_HAZ: [HazardKind; 4] = [
    HazardKind::ToxicAtmosphere,
    HazardKind::ExtremeCold,
    HazardKind::Hurricane,
    HazardKind::HighPressure,
];

const RHEA_RES: [ResourceKind; 4] = [
    ResourceKind::WaterIce,
    ResourceKind::Silicates,
    ResourceKind::Helium3,
    ResourceKind::Iron,
];
const RHEA_HAZ: [HazardKind; 4] = [
    HazardKind::Vacuum,
    HazardKind::ExtremeCold,
    HazardKind::Radiation,
    HazardKind::MeteorImpacts,
];

const BELT_RES: [ResourceKind; 5] = [
    ResourceKind::Iron,
    ResourceKind::RareMetals,
    ResourceKind::Silicates,
    ResourceKind::Uranium,
    ResourceKind::WaterIce,
];
const BELT_HAZ: [HazardKind; 3] = [
    HazardKind::Vacuum,
    HazardKind::Radiation,
    HazardKind::MeteorImpacts,
];

const MARS_RES: [ResourceKind; 6] = [
    ResourceKind::Iron,
    ResourceKind::Silicates,
    ResourceKind::WaterIce,
    ResourceKind::Carbon,
    ResourceKind::RareMetals,
    ResourceKind::Sulfur,
];
const MARS_HAZ: [HazardKind; 4] = [
    HazardKind::DustStorms,
    HazardKind::ExtremeCold,
    HazardKind::Radiation,
    HazardKind::MeteorImpacts,
];

const JUPITER_RES: [ResourceKind; 4] = [
    ResourceKind::Hydrogen,
    ResourceKind::Helium3,
    ResourceKind::Organics,
    ResourceKind::Silicates,
];
const JUPITER_HAZ: [HazardKind; 4] = [
    HazardKind::HighPressure,
    HazardKind::Radiation,
    HazardKind::Hurricane,
    HazardKind::ExtremeCold,
];

const SATURN_RES: [ResourceKind; 4] = [
    ResourceKind::Hydrogen,
    ResourceKind::Helium3,
    ResourceKind::WaterIce,
    ResourceKind::Organics,
];
const SATURN_HAZ: [HazardKind; 4] = [
    HazardKind::ExtremeCold,
    HazardKind::Hurricane,
    HazardKind::HighPressure,
    HazardKind::Radiation,
];

const EARTH_RES: [ResourceKind; 6] = [
    ResourceKind::Silicates,
    ResourceKind::Iron,
    ResourceKind::WaterIce,
    ResourceKind::Organics,
    ResourceKind::Carbon,
    ResourceKind::Uranium,
];
const EARTH_HAZ: [HazardKind; 3] = [
    HazardKind::Hurricane,
    HazardKind::DustStorms,
    HazardKind::ExtremeCold,
];

fn profile_for(body: &CelestialBody) -> SurfaceProfile {
    match body.name {
        "Mercury" => SurfaceProfile {
            class: SurfaceClass::Rocky,
            resources: &MERCURY_RES,
            hazards: &MERCURY_HAZ,
            palette: [[92, 88, 84], [146, 140, 134], [196, 190, 184]],
            lat_swing: 190.0,
            lapse_rate: 55.0,
            crater_count: 42,
            water_ice: true,
            band_frequency: 0.0,
        },
        "Venus" => SurfaceProfile {
            class: SurfaceClass::Rocky,
            resources: &VENUS_RES,
            hazards: &VENUS_HAZ,
            palette: [[142, 92, 44], [208, 152, 78], [238, 204, 144]],
            lat_swing: 32.0,
            lapse_rate: 32.0,
            crater_count: 10,
            water_ice: false,
            band_frequency: 0.0,
        },
        "Moon" => SurfaceProfile {
            class: SurfaceClass::Rocky,
            resources: &MOON_RES,
            hazards: &MOON_HAZ,
            palette: [[82, 86, 96], [144, 148, 158], [202, 206, 214]],
            lat_swing: 78.0,
            lapse_rate: 35.0,
            crater_count: 52,
            water_ice: true,
            band_frequency: 0.0,
        },
        "Io" => SurfaceProfile {
            class: SurfaceClass::Rocky,
            resources: &IO_RES,
            hazards: &IO_HAZ,
            palette: [[128, 98, 44], [206, 178, 78], [244, 224, 132]],
            lat_swing: 34.0,
            lapse_rate: 24.0,
            crater_count: 4,
            water_ice: false,
            band_frequency: 0.0,
        },
        "Europa" => SurfaceProfile {
            class: SurfaceClass::Rocky,
            resources: &EUROPA_RES,
            hazards: &EUROPA_HAZ,
            palette: [[116, 148, 178], [184, 210, 234], [238, 246, 252]],
            lat_swing: 20.0,
            lapse_rate: 10.0,
            crater_count: 7,
            water_ice: true,
            band_frequency: 0.0,
        },
        "Ganymede" => SurfaceProfile {
            class: SurfaceClass::Rocky,
            resources: &GANYMEDE_RES,
            hazards: &GANYMEDE_HAZ,
            palette: [[86, 78, 70], [142, 132, 118], [198, 190, 176]],
            lat_swing: 24.0,
            lapse_rate: 14.0,
            crater_count: 46,
            water_ice: true,
            band_frequency: 0.0,
        },
        "Callisto" => SurfaceProfile {
            class: SurfaceClass::Rocky,
            resources: &CALLISTO_RES,
            hazards: &CALLISTO_HAZ,
            palette: [[52, 48, 46], [98, 90, 84], [158, 148, 136]],
            lat_swing: 18.0,
            lapse_rate: 12.0,
            crater_count: 84,
            water_ice: true,
            band_frequency: 0.0,
        },
        "Titan" => SurfaceProfile {
            class: SurfaceClass::Rocky,
            resources: &TITAN_RES,
            hazards: &TITAN_HAZ,
            palette: [[128, 76, 30], [198, 138, 58], [240, 196, 116]],
            lat_swing: 9.0,
            lapse_rate: 7.0,
            crater_count: 5,
            water_ice: true,
            band_frequency: 0.0,
        },
        "Rhea" => SurfaceProfile {
            class: SurfaceClass::Rocky,
            resources: &RHEA_RES,
            hazards: &RHEA_HAZ,
            palette: [[108, 112, 120], [178, 184, 194], [232, 238, 244]],
            lat_swing: 16.0,
            lapse_rate: 9.0,
            crater_count: 96,
            water_ice: true,
            band_frequency: 0.0,
        },
        "Mars" => SurfaceProfile {
            class: SurfaceClass::Rocky,
            resources: &MARS_RES,
            hazards: &MARS_HAZ,
            palette: [[104, 52, 36], [188, 92, 58], [226, 154, 106]],
            lat_swing: 38.0,
            lapse_rate: 40.0,
            crater_count: 32,
            water_ice: true,
            band_frequency: 0.0,
        },
        "Jupiter" => SurfaceProfile {
            class: SurfaceClass::GasGiant,
            resources: &JUPITER_RES,
            hazards: &JUPITER_HAZ,
            palette: [[122, 82, 56], [206, 162, 116], [244, 222, 186]],
            lat_swing: 6.0,
            lapse_rate: 0.0,
            crater_count: 0,
            water_ice: false,
            band_frequency: 10.0,
        },
        "Saturn" => SurfaceProfile {
            class: SurfaceClass::GasGiant,
            resources: &SATURN_RES,
            hazards: &SATURN_HAZ,
            palette: [[146, 124, 82], [214, 190, 138], [246, 232, 196]],
            lat_swing: 5.0,
            lapse_rate: 0.0,
            crater_count: 0,
            water_ice: false,
            band_frequency: 8.0,
        },
        "Earth" => SurfaceProfile {
            class: SurfaceClass::Ocean,
            resources: &EARTH_RES,
            hazards: &EARTH_HAZ,
            palette: [[40, 104, 54], [88, 158, 70], [184, 176, 112]],
            lat_swing: 22.0,
            lapse_rate: 28.0,
            crater_count: 0,
            water_ice: true,
            band_frequency: 0.0,
        },
        _ if body.kind == BodyKind::AsteroidBelt => SurfaceProfile {
            class: SurfaceClass::Rocky,
            resources: &BELT_RES,
            hazards: &BELT_HAZ,
            palette: [[70, 68, 64], [118, 112, 104], [168, 160, 148]],
            lat_swing: 18.0,
            lapse_rate: 8.0,
            crater_count: 36,
            water_ice: false,
            band_frequency: 0.0,
        },
        _ => SurfaceProfile {
            class: if body.kind == BodyKind::GasGiant {
                SurfaceClass::GasGiant
            } else {
                SurfaceClass::Rocky
            },
            resources: &MARS_RES,
            hazards: &MARS_HAZ,
            palette: [[110, 108, 104], [164, 160, 152], [214, 210, 202]],
            lat_swing: 30.0,
            lapse_rate: 30.0,
            crater_count: 18,
            water_ice: true,
            band_frequency: 6.0,
        },
    }
}

pub struct PlanetaryMap {
    pub body_idx: usize,
    pub body_name: &'static str,
    pub class: SurfaceClass,
    pub base_habitability: f32,
    pub body_color: [u8; 3],
    pub elevation: Vec<f32>,
    pub hillshade: Vec<f32>,
    pub temperature_c: Vec<f32>,
    pub ice: Vec<f32>,
    pub habitability: Vec<f32>,
    pub hazard: Vec<f32>,
    pub resource_richness: Vec<f32>,
    pub biome: Vec<u8>,
    pub primary_resource: Vec<u8>,
    pub secondary_resource: Vec<u8>,
    pub hazard_kind: Vec<u8>,
    pub landing_sites: Vec<LandingSite>,
    pub summary: SurfaceSummary,
    band_frequency: f32,
    palette: [[u8; 3]; 3],
}

impl PlanetaryMap {
    pub fn generate(seed: u64, body_idx: usize, body: &CelestialBody) -> Self {
        let profile = profile_for(body);
        let s = seed
            ^ stable_hash(body.name)
            ^ (body_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let len = PLANETARY_W * PLANETARY_H;
        let mut elevation = vec![0.0_f32; len];
        let mut temperature_c = vec![0.0_f32; len];
        let mut ice = vec![0.0_f32; len];
        let mut habitability = vec![0.0_f32; len];
        let mut hazard = vec![0.0_f32; len];
        let mut resource_richness = vec![0.0_f32; len];
        let mut biome = vec![0_u8; len];
        let mut primary_resource = vec![0_u8; len];
        let mut secondary_resource = vec![0_u8; len];
        let mut hazard_kind = vec![0_u8; len];

        for y in 0..PLANETARY_H {
            let lat = (y as f32 / (PLANETARY_H - 1) as f32) * 2.0 - 1.0;
            let lat_abs = lat.abs();
            for x in 0..PLANETARY_W {
                let idx = y * PLANETARY_W + x;
                let angle = (x as f32 / PLANETARY_W as f32) * 2.0 * PI;
                let nx = angle.cos() * 2.0;
                let nz = angle.sin() * 2.0;
                let ny = lat * 2.0;

                let e = if profile.class == SurfaceClass::GasGiant {
                    let turbulence = fbm3(nx * 1.5, ny * 2.4, nz * 1.5, s ^ 0xB4B4, 2);
                    let band = ((lat * profile.band_frequency
                        + turbulence * 2.4)
                        .sin()
                        * 0.5
                        + 0.5)
                        .clamp(0.0, 1.0);
                    (band * 0.66 + fbm3(nx * 4.0, ny * 6.0, nz * 4.0, s ^ 0x5151, 1) * 0.34)
                        .clamp(0.0, 1.0)
                } else {
                    let base = fbm3(nx, ny, nz, s, 4);
                    let ridge =
                        1.0 - (fbm3(nx * 3.1 + 1.7, ny * 3.1 - 2.3, nz * 3.1, s ^ 0xD15A, 2)
                            * 2.0
                            - 1.0)
                            .abs();
                    let fine = fbm3(nx * 8.0, ny * 8.0, nz * 8.0, s ^ 0xA11C, 1);
                    (base * 0.66 + ridge * 0.24 + fine * 0.10).clamp(0.0, 1.0)
                };
                elevation[idx] = e;

                let temp = body.mean_temp_c
                    + (1.0 - lat_abs) * profile.lat_swing
                    - (e - 0.45).max(0.0) * profile.lapse_rate;
                temperature_c[idx] = temp;

                let ice_noise = fbm3(nx * 7.0, ny * 7.0, nz * 7.0, s ^ 0x1CE, 1);
                let polar = lat_abs > 0.79 - ice_noise * 0.07;
                let cold_trap = temp < -8.0 && e < 0.45 && ice_noise > 0.54;
                let ice_val = if profile.water_ice && (polar || cold_trap) {
                    (0.28 + ice_noise * 0.72).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                ice[idx] = ice_val;

                let mx = fbm3(nx * 4.3 + 3.1, ny * 4.3 - 1.9, nz * 4.3, s ^ 0x4E5, 2);
                let mut best = f32::MIN;
                let mut best_kind = profile.resources[0];
                let mut second = f32::MIN;
                let mut second_kind = profile.resources[0];
                for (ri, kind) in profile.resources.iter().copied().enumerate() {
                    let suit = resource_suitability(kind, e, lat_abs, ice_val, temp, profile.class);
                    let score =
                        suit + hash3(x as i32, y as i32, ri as i32, s ^ 0x5EED) * 0.32 + mx * 0.18;
                    if score > best {
                        second = best;
                        second_kind = best_kind;
                        best = score;
                        best_kind = kind;
                    } else if score > second {
                        second = score;
                        second_kind = kind;
                    }
                }
                let richness = (0.12 + mx * 0.88)
                    * if best_kind == ResourceKind::WaterIce {
                        0.25 + ice_val * 0.75
                    } else {
                        1.0
                    };
                primary_resource[idx] = best_kind.index() as u8;
                secondary_resource[idx] = second_kind.index() as u8;
                resource_richness[idx] = richness.clamp(0.02, 1.0);

                let (hk, base_hazard) =
                    hazard_for_tile(body, profile, x, y, lat_abs, e, temp, s);
                hazard_kind[idx] = hk.index() as u8;
                let h = (base_hazard
                    + hash3(x as i32, y as i32, 17, s ^ 0x4A2) * 0.30)
                    .clamp(0.0, 1.0);
                hazard[idx] = h;
                biome[idx] = biome_for_tile(
                    body,
                    profile.class,
                    e,
                    lat_abs,
                    temp,
                    ice_val,
                    h,
                    best_kind,
                )
                .index() as u8;

                let temp_comfort = (1.0 - ((temp - 15.0).abs() / 125.0)).clamp(0.0, 1.0);
                let hab = if profile.class == SurfaceClass::GasGiant {
                    0.0
                } else {
                    (body.habitability * 0.55
                        + temp_comfort * 0.16
                        + ice_val * 0.10
                        + (1.0 - h) * 0.10
                        + richness * 0.06
                        - 0.05)
                        .clamp(0.0, 1.0)
                };
                habitability[idx] = hab;
            }
        }

        if profile.crater_count > 0 {
            stamp_craters(&mut elevation, profile.crater_count, s);
        }

        let mut hillshade = vec![1.0_f32; len];
        for y in 1..(PLANETARY_H - 1) {
            for x in 0..PLANETARY_W {
                let xl = (x as i32 - 1).rem_euclid(PLANETARY_W as i32) as usize;
                let xr = (x as i32 + 1).rem_euclid(PLANETARY_W as i32) as usize;
                let dx = elevation[y * PLANETARY_W + xr] - elevation[y * PLANETARY_W + xl];
                let dy = elevation[(y + 1) * PLANETARY_W + x] - elevation[(y - 1) * PLANETARY_W + x];
                hillshade[y * PLANETARY_W + x] = (1.0 - (dx + dy) * 3.2).clamp(0.58, 1.30);
            }
        }

        let landing_sites = survey_landing_sites(
            body,
            &profile,
            &elevation,
            &hillshade,
            &temperature_c,
            &ice,
            &habitability,
            &hazard,
            &resource_richness,
            &primary_resource,
            &secondary_resource,
        );

        let mut map = Self {
            body_idx,
            body_name: body.name,
            class: profile.class,
            base_habitability: body.habitability,
            body_color: body.color,
            elevation,
            hillshade,
            temperature_c,
            ice,
            habitability,
            hazard,
            resource_richness,
            biome,
            primary_resource,
            secondary_resource,
            hazard_kind,
            landing_sites,
            summary: SurfaceSummary {
                body_idx,
                body_name: body.name,
                class: profile.class,
                mean_habitability: 0.0,
                mean_hazard: 0.0,
                water_coverage: 0.0,
                landing_site_count: 0,
                total_resource_units: 0.0,
                resources: Vec::new(),
                hazards: Vec::new(),
                biomes: Vec::new(),
            },
            band_frequency: profile.band_frequency,
            palette: profile.palette,
        };
        map.rebuild_summary();
        map
    }

    fn rebuild_summary(&mut self) {
        let mut res_tiles = [0_u32; 10];
        let mut res_sum = [0.0_f64; 10];
        let mut res_max = [0.0_f32; 10];
        let mut haz_tiles = [0_u32; 10];
        let mut haz_sum = [0.0_f64; 10];
        let mut biome_tiles = [0_u32; BiomeKind::ALL.len()];
        let mut hab_sum = 0.0_f64;
        let mut haz_all = 0.0_f64;
        let mut water = 0_usize;

        for idx in 0..self.elevation.len() {
            let pk = self.primary_resource[idx] as usize;
            let sk = self.secondary_resource[idx] as usize;
            let r = self.resource_richness[idx];
            res_tiles[pk] += 1;
            res_sum[pk] += r as f64;
            res_max[pk] = res_max[pk].max(r);
            if sk != pk {
                res_tiles[sk] += 1;
                res_sum[sk] += r as f64 * 0.45;
                res_max[sk] = res_max[sk].max(r * 0.45);
            }
            let hk = self.hazard_kind[idx] as usize;
            let h = self.hazard[idx];
            haz_tiles[hk] += 1;
            haz_sum[hk] += h as f64;
            let bk = self.biome[idx] as usize;
            if let Some(slot) = biome_tiles.get_mut(bk) {
                *slot += 1;
            }
            hab_sum += self.habitability[idx] as f64;
            haz_all += h as f64;
            if self.ice[idx] > 0.2 {
                water += 1;
            }
        }

        let len = self.elevation.len().max(1) as f64;
        let mut resources = Vec::new();
        for (i, kind) in ResourceKind::ALL.iter().copied().enumerate() {
            if res_tiles[i] == 0 {
                continue;
            }
            resources.push(ResourceDepositSummary {
                kind,
                tiles: res_tiles[i],
                avg_richness: (res_sum[i] / res_tiles[i] as f64) as f32,
                max_richness: res_max[i],
                total_units: res_sum[i] * 100.0,
            });
        }
        resources.sort_by(|a, b| {
            b.total_units
                .partial_cmp(&a.total_units)
                .unwrap_or(Ordering::Equal)
        });

        let mut hazards = Vec::new();
        for (i, kind) in HazardKind::ALL.iter().copied().enumerate() {
            if haz_tiles[i] == 0 {
                continue;
            }
            hazards.push(HazardSummary {
                kind,
                coverage: haz_tiles[i] as f32 / self.elevation.len().max(1) as f32,
                mean_severity: (haz_sum[i] / haz_tiles[i] as f64) as f32,
            });
        }
        hazards.sort_by(|a, b| {
            b.coverage
                .partial_cmp(&a.coverage)
                .unwrap_or(Ordering::Equal)
        });

        let mut biomes = Vec::new();
        let tile_count = self.elevation.len().max(1) as f32;
        for (i, kind) in BiomeKind::ALL.iter().copied().enumerate() {
            if biome_tiles[i] == 0 {
                continue;
            }
            biomes.push(BiomeSummary {
                kind,
                coverage: biome_tiles[i] as f32 / tile_count,
            });
        }
        biomes.sort_by(|a, b| {
            b.coverage
                .partial_cmp(&a.coverage)
                .unwrap_or(Ordering::Equal)
        });

        self.summary.mean_habitability = (hab_sum / len) as f32;
        self.summary.mean_hazard = (haz_all / len) as f32;
        self.summary.water_coverage = water as f32 / self.elevation.len().max(1) as f32;
        self.summary.landing_site_count = self.landing_sites.len();
        self.summary.total_resource_units = resources.iter().map(|r| r.total_units).sum();
        self.summary.resources = resources;
        self.summary.hazards = hazards;
        self.summary.biomes = biomes;
    }

    pub fn resources(&self) -> &[ResourceDepositSummary] {
        &self.summary.resources
    }

    pub fn hazards(&self) -> &[HazardSummary] {
        &self.summary.hazards
    }

    pub fn best_landing_site_index(&self) -> Option<usize> {
        self.landing_sites
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                a.quality
                    .partial_cmp(&b.quality)
                    .unwrap_or(Ordering::Equal)
            })
            .map(|(i, _)| i)
    }

    pub fn best_landing_site(&self) -> Option<&LandingSite> {
        self.best_landing_site_index()
            .and_then(|i| self.landing_sites.get(i))
    }

    pub fn tile_info(&self, x: usize, y: usize) -> Option<SurfaceTileInfo> {
        if x >= PLANETARY_W || y >= PLANETARY_H {
            return None;
        }
        let idx = y * PLANETARY_W + x;
        let near = self.landing_sites.iter().find_map(|s| {
            let dx = (s.x as i32 - x as i32).abs();
            let dy = (s.y as i32 - y as i32).abs();
            if dx + dy <= 5 {
                Some(s.id)
            } else {
                None
            }
        });
        Some(SurfaceTileInfo {
            body_idx: self.body_idx,
            x,
            y,
            elevation: self.elevation[idx],
            temperature_c: self.temperature_c[idx],
            ice: self.ice[idx],
            habitability: self.habitability[idx],
            hazard: self.hazard[idx],
            hazard_kind: HazardKind::from_u8(self.hazard_kind[idx]),
            primary_resource: ResourceKind::from_u8(self.primary_resource[idx]),
            secondary_resource: ResourceKind::from_u8(self.secondary_resource[idx]),
            resource_richness: self.resource_richness[idx],
            near_landing_site: near,
            biome: BiomeKind::from_u8(self.biome[idx]),
        })
    }

    pub fn resource_kind_at(&self, x: usize, y: usize) -> Option<(ResourceKind, ResourceKind, f32)> {
        if x >= PLANETARY_W || y >= PLANETARY_H {
            return None;
        }
        let idx = y * PLANETARY_W + x;
        Some((
            ResourceKind::from_u8(self.primary_resource[idx]),
            ResourceKind::from_u8(self.secondary_resource[idx]),
            self.resource_richness[idx],
        ))
    }

    pub fn biome_at(&self, x: usize, y: usize) -> Option<BiomeKind> {
        if x >= PLANETARY_W || y >= PLANETARY_H {
            return None;
        }
        Some(BiomeKind::from_u8(self.biome[y * PLANETARY_W + x]))
    }

    pub fn redraw_overlay(&self, overlay: SurfaceOverlay, terraforming: f32) -> Vec<u8> {
        let mut out = vec![255_u8; PLANETARY_TEX_W * PLANETARY_TEX_H * 4];
        let tf = terraforming.clamp(0.0, 1.0);
        for y in 0..PLANETARY_H {
            let lat = (y as f32 / (PLANETARY_H - 1) as f32) * 2.0 - 1.0;
            for x in 0..PLANETARY_W {
                let idx = y * PLANETARY_W + x;
                let e = self.elevation[idx];
                let shade = self.hillshade[idx];
                let grain = (hash3(x as i32, y as i32, 9, 0x999) - 0.5) * 14.0;
                let mut base = match overlay {
                    SurfaceOverlay::Terrain => self.terrain_color(idx, e, lat, tf),
                    SurfaceOverlay::Biome => {
                        let biome = BiomeKind::from_u8(self.biome[idx]).color();
                        lerp_rgb(biome, [0, 0, 0], (1.0 - self.hillshade[idx]) * 0.18)
                    }
                    SurfaceOverlay::Resources => {
                        let kind = ResourceKind::from_u8(self.primary_resource[idx]);
                        let rc = kind.color();
                        let k = (0.18 + self.resource_richness[idx] * 0.82).clamp(0.0, 1.0);
                        let base = self.terrain_color(idx, e, lat, tf);
                        [
                            lerp_u8(base[0], rc[0], k),
                            lerp_u8(base[1], rc[1], k),
                            lerp_u8(base[2], rc[2], k),
                        ]
                    }
                    SurfaceOverlay::Hazards => {
                        let h = self.hazard[idx];
                        let color = [235, 64, 40];
                        [
                            lerp_u8(38, color[0], h),
                            lerp_u8(76, color[1], h),
                            lerp_u8(52, color[2], h),
                        ]
                    }
                    SurfaceOverlay::Habitability => {
                        let h = self.habitability[idx];
                        [
                            lerp_u8(28, 56, h),
                            lerp_u8(42, 200, h),
                            lerp_u8(54, 112, h),
                        ]
                    }
                };

                let shade_amt = if overlay == SurfaceOverlay::Terrain {
                    shade
                } else {
                    1.0
                };
                base[0] = (base[0] as f32 * shade_amt + grain).clamp(0.0, 255.0) as u8;
                base[1] = (base[1] as f32 * shade_amt + grain).clamp(0.0, 255.0) as u8;
                base[2] = (base[2] as f32 * shade_amt + grain).clamp(0.0, 255.0) as u8;

                for sy in 0..2_usize {
                    let py = y * 2 + sy;
                    for sx in 0..2_usize {
                        let px = x * 2 + sx;
                        let sh = ((px * 29 + py * 41) ^ (px * py)) & 15;
                        let mut rgb = base;
                        if sh < 3 {
                            rgb[0] = rgb[0].saturating_add(6);
                            rgb[1] = rgb[1].saturating_add(6);
                            rgb[2] = rgb[2].saturating_add(6);
                        } else if sh > 12 {
                            rgb[0] = rgb[0].saturating_sub(6);
                            rgb[1] = rgb[1].saturating_sub(6);
                            rgb[2] = rgb[2].saturating_sub(6);
                        }
                        let p = (py * PLANETARY_TEX_W + px) * 4;
                        out[p] = rgb[0];
                        out[p + 1] = rgb[1];
                        out[p + 2] = rgb[2];
                        out[p + 3] = 255;
                    }
                }
            }
        }
        out
    }

    pub fn render_overlay(&self, overlay: SurfaceOverlay, terraforming: f32) -> Vec<u8> {
        self.redraw_overlay(overlay, terraforming)
    }

    pub fn render_rgba(&self, terraforming: f32) -> Vec<u8> {
        self.redraw_overlay(SurfaceOverlay::Terrain, terraforming)
    }

    fn terrain_color(&self, idx: usize, e: f32, lat: f32, tf: f32) -> [u8; 3] {
        let p = self.palette;
        let mut base = match self.class {
            SurfaceClass::Ocean => {
                if e < 0.40 {
                    [16, 48, 102]
                } else if e < 0.47 {
                    [36, 108, 174]
                } else if e > 0.78 {
                    [224, 224, 216]
                } else if e > 0.68 {
                    p[2]
                } else if lat.abs() > 0.82 {
                    [214, 222, 226]
                } else {
                    p[1]
                }
            }
            SurfaceClass::GasGiant => {
                let band = ((lat * self.band_frequency).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
                let k = (e * 0.65 + band * 0.35).clamp(0.0, 1.0);
                if k < 0.5 {
                    lerp_rgb(p[0], p[1], k * 2.0)
                } else {
                    lerp_rgb(p[1], p[2], (k - 0.5) * 2.0)
                }
            }
            SurfaceClass::Rocky => {
                let base = if e < 0.38 {
                    p[0]
                } else if e < 0.66 {
                    p[1]
                } else {
                    p[2]
                };
                if self.ice[idx] > 0.28 {
                    let k = (self.ice[idx] * 0.85).clamp(0.0, 0.9);
                    lerp_rgb(base, [232, 240, 248], k)
                } else {
                    base
                }
            }
        };

        if self.class != SurfaceClass::GasGiant && tf > 0.10 {
            if e < 0.34 + tf * 0.16 {
                let k = ((tf - 0.10) * 1.2).clamp(0.0, 0.85);
                base = lerp_rgb(base, [38, 118, 186], k);
            } else if e < 0.58 + tf * 0.16 {
                let k = ((tf - 0.18) * 0.9).clamp(0.0, 0.65);
                base = lerp_rgb(base, [66, 148, 76], k);
            }
        }
        base
    }
}

fn biome_for_tile(
    body: &CelestialBody,
    class: SurfaceClass,
    e: f32,
    lat_abs: f32,
    temp: f32,
    ice: f32,
    hazard: f32,
    primary: ResourceKind,
) -> BiomeKind {
    match class {
        SurfaceClass::GasGiant => {
            if hazard > 0.68 {
                BiomeKind::StormBand
            } else {
                BiomeKind::CloudBand
            }
        }
        SurfaceClass::Ocean => {
            if ice > 0.55 || lat_abs > 0.82 {
                BiomeKind::IceCap
            } else if e < 0.40 {
                BiomeKind::Ocean
            } else if e < 0.47 {
                BiomeKind::Coast
            } else if e > 0.72 {
                BiomeKind::Highland
            } else if temp < 0.0 {
                BiomeKind::Tundra
            } else {
                BiomeKind::Grassland
            }
        }
        SurfaceClass::Rocky => {
            if ice > 0.55 {
                return BiomeKind::IceCap;
            }
            if body.kind == BodyKind::AsteroidBelt {
                return if matches!(
                    primary,
                    ResourceKind::Iron | ResourceKind::RareMetals | ResourceKind::Uranium
                ) && e > 0.55
                {
                    BiomeKind::MetalField
                } else {
                    BiomeKind::Regolith
                };
            }
            match body.name {
                "Mars" => {
                    if e < 0.30 {
                        BiomeKind::Basin
                    } else if e > 0.72 {
                        BiomeKind::Highland
                    } else {
                        BiomeKind::Desert
                    }
                }
                "Moon" => {
                    if e < 0.35 {
                        BiomeKind::Basin
                    } else {
                        BiomeKind::Regolith
                    }
                }
                "Mercury" => {
                    if e > 0.72 {
                        BiomeKind::Highland
                    } else {
                        BiomeKind::Regolith
                    }
                }
                "Venus" => {
                    if e > 0.62 {
                        BiomeKind::Volcanic
                    } else {
                        BiomeKind::Basin
                    }
                }
                "Io" => {
                    if e < 0.30 {
                        BiomeKind::Volcanic
                    } else {
                        BiomeKind::SulfurPlain
                    }
                }
                "Europa" | "Rhea" => {
                    if e > 0.70 {
                        BiomeKind::Highland
                    } else {
                        BiomeKind::CryoPlain
                    }
                }
                "Ganymede" | "Callisto" => {
                    if e < 0.30 {
                        BiomeKind::Basin
                    } else if e > 0.70 {
                        BiomeKind::Highland
                    } else {
                        BiomeKind::Regolith
                    }
                }
                "Titan" => {
                    if e < 0.38 {
                        BiomeKind::OrganicFlat
                    } else if e > 0.76 {
                        BiomeKind::Highland
                    } else {
                        BiomeKind::Tundra
                    }
                }
                _ => {
                    if e < 0.30 {
                        BiomeKind::Basin
                    } else if e > 0.72 {
                        BiomeKind::Highland
                    } else if temp < -40.0 {
                        BiomeKind::CryoPlain
                    } else {
                        BiomeKind::Regolith
                    }
                }
            }
        }
    }
}

fn resource_suitability(
    kind: ResourceKind,
    e: f32,
    lat_abs: f32,
    ice: f32,
    temp: f32,
    class: SurfaceClass,
) -> f32 {
    match kind {
        ResourceKind::Iron => 0.22 + e * 0.68,
        ResourceKind::Silicates => 0.44 + (1.0 - e) * 0.26,
        ResourceKind::WaterIce => {
            if ice > 0.1 {
                0.70 + ice * 0.30
            } else if lat_abs > 0.78 {
                0.38
            } else {
                0.04
            }
        }
        ResourceKind::Carbon => 0.36 + (1.0 - e) * 0.22,
        ResourceKind::RareMetals => {
            if e > 0.62 {
                0.52 + (e - 0.62) * 1.4
            } else {
                0.06
            }
        }
        ResourceKind::Helium3 => {
            if class == SurfaceClass::GasGiant {
                0.86
            } else if ice > 0.25 {
                0.48
            } else {
                0.03
            }
        }
        ResourceKind::Hydrogen => {
            if class == SurfaceClass::GasGiant {
                0.90
            } else {
                0.04
            }
        }
        ResourceKind::Sulfur => {
            if temp > 120.0 || e < 0.42 {
                0.52
            } else {
                0.12
            }
        }
        ResourceKind::Organics => {
            if class == SurfaceClass::Ocean {
                0.72
            } else if ice > 0.15 || (temp > 0.0 && e < 0.48) {
                0.38
            } else {
                0.04
            }
        }
        ResourceKind::Uranium => {
            if e > 0.70 {
                0.58 + (e - 0.70) * 1.2
            } else {
                0.03
            }
        }
    }
}

fn hazard_for_tile(
    body: &CelestialBody,
    profile: SurfaceProfile,
    x: usize,
    y: usize,
    lat_abs: f32,
    elevation: f32,
    temp: f32,
    seed: u64,
) -> (HazardKind, f32) {
    let r = hash3(x as i32, y as i32, 23, seed ^ 0xF00D);
    match profile.class {
        SurfaceClass::GasGiant => {
            if r < 0.45 {
                (HazardKind::HighPressure, 0.78)
            } else if r < 0.76 {
                (HazardKind::Hurricane, 0.62 + lat_abs * 0.16)
            } else if r < 0.92 {
                (HazardKind::Radiation, 0.58)
            } else {
                (HazardKind::ExtremeCold, 0.50)
            }
        }
        _ => {
            if body.name == "Venus" {
                match r {
                    v if v < 0.50 => (HazardKind::ToxicAtmosphere, 0.88),
                    v if v < 0.76 => (HazardKind::HighPressure, 0.78),
                    v if v < 0.92 => (HazardKind::ExtremeHeat, 0.72),
                    _ => (HazardKind::AcidRain, 0.66),
                }
            } else if matches!(
                body.name,
                "Io" | "Europa" | "Ganymede" | "Callisto" | "Titan" | "Rhea"
            ) {
                let kind = profile.hazards[(r * profile.hazards.len() as f32) as usize
                    % profile.hazards.len()];
                (kind, hazard_base(kind))
            } else if temp > 110.0 {
                (HazardKind::ExtremeHeat, 0.82)
            } else if temp < -95.0 {
                (HazardKind::ExtremeCold, 0.62)
            } else if body.name == "Moon" || body.name == "Mercury" {
                match r {
                    v if v < 0.55 => (HazardKind::Vacuum, 0.74),
                    v if v < 0.78 => (HazardKind::Radiation, 0.58),
                    v if v < 0.92 => (HazardKind::ExtremeCold, 0.52),
                    _ => (HazardKind::MeteorImpacts, 0.34 + elevation * 0.20),
                }
            } else if body.name == "Mars" {
                match r {
                    v if v < 0.55 => (HazardKind::DustStorms, 0.55),
                    v if v < 0.78 => (HazardKind::ExtremeCold, 0.52),
                    v if v < 0.92 => (HazardKind::Radiation, 0.46),
                    _ => (HazardKind::MeteorImpacts, 0.32),
                }
            } else {
                let kind = profile.hazards[(r * profile.hazards.len() as f32) as usize
                    % profile.hazards.len()];
                (kind, hazard_base(kind))
            }
        }
    }
}

fn hazard_base(kind: HazardKind) -> f32 {
    match kind {
        HazardKind::Hurricane => 0.44,
        HazardKind::DustStorms => 0.34,
        HazardKind::ExtremeCold => 0.48,
        HazardKind::Vacuum => 0.62,
        HazardKind::Radiation => 0.46,
        HazardKind::ExtremeHeat => 0.62,
        HazardKind::ToxicAtmosphere => 0.72,
        HazardKind::AcidRain => 0.54,
        HazardKind::HighPressure => 0.68,
        HazardKind::MeteorImpacts => 0.30,
    }
}

fn stamp_craters(elevation: &mut [f32], count: usize, s: u64) {
    for c in 0..count {
        let cx = (hash3(c as i32, 1, 2, s) * PLANETARY_W as f32) as i32;
        let cy = (15.0 + hash3(c as i32, 3, 4, s) * (PLANETARY_H - 30) as f32) as i32;
        let r = (4.0 + hash3(c as i32, 5, 6, s) * 13.0) as i32;
        for oy in -r..=r {
            let ty = (cy + oy).clamp(1, PLANETARY_H as i32 - 2) as usize;
            for ox in -r..=r {
                let d = ((ox * ox + oy * oy) as f32).sqrt();
                if d <= r as f32 {
                    let tx = (cx + ox).rem_euclid(PLANETARY_W as i32) as usize;
                    let idx = ty * PLANETARY_W + tx;
                    let norm = d / r as f32;
                    if norm > 0.78 {
                        elevation[idx] = (elevation[idx] + 0.14).min(1.0);
                    } else {
                        elevation[idx] = (elevation[idx] - 0.17 * (1.0 - norm)).max(0.0);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn survey_landing_sites(
    body: &CelestialBody,
    profile: &SurfaceProfile,
    elevation: &[f32],
    hillshade: &[f32],
    temperature: &[f32],
    ice: &[f32],
    habitability: &[f32],
    hazard: &[f32],
    richness: &[f32],
    primary: &[u8],
    secondary: &[u8],
) -> Vec<LandingSite> {
    let mut candidates: Vec<(f32, usize)> = Vec::with_capacity(elevation.len());
    for y in 1..(PLANETARY_H - 1) {
        for x in 0..PLANETARY_W {
            let idx = y * PLANETARY_W + x;
            let xl = (x as i32 - 1).rem_euclid(PLANETARY_W as i32) as usize;
            let xr = (x as i32 + 1).rem_euclid(PLANETARY_W as i32) as usize;
            let dx = (elevation[y * PLANETARY_W + xr]
                - elevation[y * PLANETARY_W + xl])
                .abs();
            let dy = (elevation[(y + 1) * PLANETARY_W + x]
                - elevation[(y - 1) * PLANETARY_W + x])
                .abs();
            let slope = ((dx + dy) * 7.5).clamp(0.0, 1.0);
            let shade = hillshade[idx].clamp(0.0, 1.5);
            let score = 0.34 * (1.0 - hazard[idx])
                + 0.30 * (1.0 - slope)
                + 0.20 * habitability[idx]
                + 0.10 * richness[idx]
                + 0.06 * (shade - 0.6).clamp(0.0, 0.5);
            candidates.push((score, idx));
        }
    }
    candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));

    let min_dx = (PLANETARY_W as f32 * 0.16) as i32;
    let min_dy = (PLANETARY_H as f32 * 0.20) as i32;
    let mut chosen: Vec<usize> = Vec::new();
    for (_, idx) in &candidates {
        let x = (idx % PLANETARY_W) as i32;
        let y = (idx / PLANETARY_W) as i32;
        if chosen.iter().any(|c| {
            let cx = (c % PLANETARY_W) as i32;
            let cy = (c / PLANETARY_W) as i32;
            (x - cx).abs() < min_dx && (y - cy).abs() < min_dy
        }) {
            continue;
        }
        chosen.push(*idx);
        if chosen.len() >= MAX_LANDING_SITES {
            break;
        }
    }
    if chosen.is_empty() {
        chosen.push(candidates[0].1);
    }

    let suffixes = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"];
    let mut sites = Vec::with_capacity(chosen.len());
    for (id, idx) in chosen.into_iter().enumerate() {
        let x = idx % PLANETARY_W;
        let y = idx / PLANETARY_W;
        let (score, _) = candidates
            .iter()
            .find(|(_, i)| *i == idx)
            .copied()
            .unwrap_or((0.0, idx));
        let site_type = if profile.class == SurfaceClass::GasGiant {
            LandingSiteType::Aerostat
        } else if ice[idx] > 0.52 {
            LandingSiteType::Polar
        } else if elevation[idx] < 0.24 {
            LandingSiteType::Subsurface
        } else {
            LandingSiteType::Ground
        };
        let pk = ResourceKind::from_u8(primary[idx]);
        let sk = ResourceKind::from_u8(secondary[idx]);
        let mut resources = vec![pk];
        if sk != pk {
            resources.push(sk);
        }
        sites.push(LandingSite {
            id,
            name: format!("{} {}", body.name, suffixes[id.min(suffixes.len() - 1)]),
            x,
            y,
            site_type,
            quality: score.clamp(0.0, 1.0),
            hazard: hazard[idx],
            habitability: habitability[idx],
            resource_richness: richness[idx],
            mean_temp_c: temperature[idx],
            resources,
        });
    }
    sites
}

fn stable_hash(s: &str) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x1000_0000_01B3);
    }
    h
}

fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        lerp_u8(a[0], b[0], t),
        lerp_u8(a[1], b[1], t),
        lerp_u8(a[2], b[2], t),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::solar_system::SolarSystem;

    fn test_maps() -> (SolarSystem, Vec<PlanetaryMap>) {
        let solar = SolarSystem::new(0x51A7_2026);
        let maps = solar
            .bodies
            .iter()
            .enumerate()
            .filter(|(_, b)| b.kind != BodyKind::Star)
            .map(|(i, b)| PlanetaryMap::generate(0x51A7_2026, i, b))
            .collect();
        (solar, maps)
    }

    #[test]
    fn all_planets_and_moons_get_complete_surface_maps() {
        let (solar, maps) = test_maps();
        assert_eq!(maps.len(), solar.bodies.len() - 1);
        for (i, body) in solar.bodies.iter().enumerate().filter(|(_, b)| b.kind != BodyKind::Star)
        {
            let map = maps.iter().find(|m| m.body_idx == i).expect("map for body");
            assert_eq!(map.elevation.len(), PLANETARY_W * PLANETARY_H);
            assert_eq!(map.habitability.len(), map.elevation.len());
            assert!(!map.resources().is_empty(), "{} has no resources", body.name);
            assert!(!map.hazards().is_empty(), "{} has no hazards", body.name);
            assert!(!map.landing_sites.is_empty(), "{} has no landing sites", body.name);
            assert_eq!(map.summary.landing_site_count, map.landing_sites.len());
            if map.class == SurfaceClass::GasGiant {
                assert!(
                    map.resources()
                        .iter()
                        .any(|r| r.kind == ResourceKind::Helium3),
                    "{} should have helium-3",
                    body.name
                );
            }
            assert!(map.summary.mean_habitability >= 0.0);
            assert!(map.summary.mean_habitability <= 1.0);
            for site in &map.landing_sites {
                assert!(site.x < PLANETARY_W && site.y < PLANETARY_H);
                assert!(site.quality > 0.0);
            }
        }
    }

    #[test]
    fn surface_maps_are_deterministic_and_body_specific() {
        let solar = SolarSystem::new(77);
        let moon = &solar.bodies[4];
        let mars = &solar.bodies[5];
        let a = PlanetaryMap::generate(77, 4, moon);
        let b = PlanetaryMap::generate(77, 4, moon);
        let c = PlanetaryMap::generate(77, 5, mars);
        assert_eq!(a.elevation, b.elevation);
        assert_eq!(a.resource_richness, b.resource_richness);
        assert_eq!(a.landing_sites.len(), b.landing_sites.len());
        assert_ne!(a.elevation[100], c.elevation[100]);
        assert!(a.resources().iter().any(|r| r.kind == ResourceKind::WaterIce));
        assert!(c.resources().iter().any(|r| r.kind == ResourceKind::Iron));
    }

    #[test]
    fn every_destination_has_a_distinct_real_surface_and_biome_map() {
        let (solar, maps) = test_maps();
        assert!(maps.len() >= 11);
        for map in &maps {
            assert_eq!(map.biome.len(), PLANETARY_W * PLANETARY_H);
            assert!(map.biome.iter().all(|b| (*b as usize) < BiomeKind::ALL.len()));
            let coverage: f32 = map.summary.biomes.iter().map(|b| b.coverage).sum();
            assert!(
                (coverage - 1.0).abs() < 0.01,
                "{} biome coverage {coverage}",
                map.body_name
            );
            assert!(!map.summary.biomes.is_empty());
        }

        // No two bodies may fall back to the same generated terrain.
        for i in 0..maps.len() {
            for j in (i + 1)..maps.len() {
                assert_ne!(
                    maps[i].elevation, maps[j].elevation,
                    "{} and {} share terrain",
                    maps[i].body_name, maps[j].body_name
                );
            }
        }

        // Biomes are body-specific, not one generic palette.
        let mars = maps.iter().find(|m| m.body_name == "Mars").expect("Mars");
        let moon = maps.iter().find(|m| m.body_name == "Moon").expect("Moon");
        let io = maps.iter().find(|m| m.body_name == "Io").expect("Io");
        assert!(mars.biome != moon.biome);
        assert!(io.biome != moon.biome);
        assert!(matches!(
            solar.bodies[mars.body_idx].kind,
            BodyKind::Terrestrial
        ));
    }

    #[test]
    fn terrain_palettes_are_body_specific() {
        let (_, maps) = test_maps();
        for i in 0..maps.len() {
            for j in (i + 1)..maps.len() {
                assert_ne!(
                    maps[i].palette, maps[j].palette,
                    "{} and {} share a terrain palette",
                    maps[i].body_name, maps[j].body_name
                );
            }
        }
        let mars = maps.iter().find(|m| m.body_name == "Mars").expect("Mars");
        assert!(
            mars.palette[1][0] > mars.palette[1][2] + 80,
            "Mars must read as rust, not a generic grey map"
        );
        let europa = maps.iter().find(|m| m.body_name == "Europa").expect("Europa");
        assert!(
            europa.palette[1][2] > europa.palette[1][0],
            "Europa must read as an ice moon"
        );
    }

    #[test]
    fn landing_sites_are_tied_to_the_generated_tiles() {
        let (_, maps) = test_maps();
        for map in &maps {
            assert!(!map.landing_sites.is_empty(), "{}", map.body_name);
            assert!(map.landing_sites.len() <= MAX_LANDING_SITES);
            for site in &map.landing_sites {
                let idx = site.y * PLANETARY_W + site.x;
                assert_eq!(site.hazard, map.hazard[idx]);
                assert_eq!(site.habitability, map.habitability[idx]);
                assert_eq!(site.resource_richness, map.resource_richness[idx]);
                assert_eq!(site.mean_temp_c, map.temperature_c[idx]);
                assert!((0.0..=1.0).contains(&site.quality));
                assert_eq!(
                    Some(site.resources[0]),
                    Some(ResourceKind::from_u8(map.primary_resource[idx]))
                );
                assert_eq!(
                    map.biome_at(site.x, site.y),
                    Some(BiomeKind::from_u8(map.biome[idx]))
                );
            }
        }
    }

    #[test]
    fn resource_overlay_and_tile_inspection_are_bounded() {
        let (_, maps) = test_maps();
        for map in &maps {
            let info = map.tile_info(0, 0).unwrap();
            assert_eq!(info.body_idx, map.body_idx);
            assert!(map.tile_info(PLANETARY_W, 0).is_none());
            let rgba = map.redraw_overlay(SurfaceOverlay::Resources, 0.0);
            assert_eq!(rgba.len(), PLANETARY_TEX_W * PLANETARY_TEX_H * 4);
            let hazardous = map.redraw_overlay(SurfaceOverlay::Hazards, 0.0);
            assert_eq!(hazardous.len(), rgba.len());
            let biomes = map.redraw_overlay(SurfaceOverlay::Biome, 0.0);
            assert_eq!(biomes.len(), rgba.len());
            assert!(biomes.chunks_exact(4).all(|p| p[3] == 255));
        }
    }

    #[test]
    fn landing_sites_avoid_the_worst_terrain() {
        let (_, maps) = test_maps();
        for map in &maps {
            let best = map.best_landing_site().expect("best site");
            let mean_hazard =
                map.hazard.iter().copied().sum::<f32>() / map.hazard.len().max(1) as f32;
            assert!(
                best.hazard <= mean_hazard + 0.18,
                "{} best site is not relatively safe",
                map.body_name
            );
        }
    }
}
