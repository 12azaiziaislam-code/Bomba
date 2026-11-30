//! Real crop and livestock simulation.
//!
//! This module replaces the old `farms -> food` counter with persistent fields
//! that have a crop, a growth stage, soil nutrients, moisture, pests and a
//! rotation history. Livestock are likewise persistent herds with a breed,
//! feed demand, health, disease and concrete products (milk, meat, wool, eggs,
//! hides). Production is buffered in barns where grain spoils.
//!
//! The rest of the simulation owns only a single [`Agriculture`] value. Each
//! tick the civilization passes a lightweight [`TribeAgriInput`] per village
//! and receives an [`AgriOutput`] per tribe. Agriculture mutates the planet
//! directly for irrigation, soil depletion/recovery and grazing pressure.

use crate::sim::planet::{soil_capacity, Biome, Planet, GRID_H, GRID_W};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::{BTreeMap, VecDeque};

// ---------------------------------------------------------------------------
// Seasons
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Season {
    Spring,
    Summer,
    Autumn,
    Winter,
}

impl Season {
    pub fn of_day(day: f64) -> Self {
        let doy = day.rem_euclid(365.25);
        if doy < 91.3 {
            Season::Spring
        } else if doy < 182.6 {
            Season::Summer
        } else if doy < 273.9 {
            Season::Autumn
        } else {
            Season::Winter
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Season::Spring => "Spring",
            Season::Summer => "Summer",
            Season::Autumn => "Autumn",
            Season::Winter => "Winter",
        }
    }

    /// Coarse photosynthesis window. Winter is not zero because some crops
    /// overwinter, but growth is strongly suppressed.
    pub fn growth_factor(self) -> f32 {
        match self {
            Season::Spring => 1.0,
            Season::Summer => 1.1,
            Season::Autumn => 0.72,
            Season::Winter => 0.22,
        }
    }
}

// ---------------------------------------------------------------------------
// Crops
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CropKind {
    Wheat,
    Rice,
    Maize,
    Potato,
    Beans,
    Vegetables,
    Cotton,
    Flax,
}

impl CropKind {
    pub const ALL: [CropKind; 8] = [
        CropKind::Wheat,
        CropKind::Rice,
        CropKind::Maize,
        CropKind::Potato,
        CropKind::Beans,
        CropKind::Vegetables,
        CropKind::Cotton,
        CropKind::Flax,
    ];

    pub fn name(self) -> &'static str {
        match self {
            CropKind::Wheat => "Wheat",
            CropKind::Rice => "Rice",
            CropKind::Maize => "Maize",
            CropKind::Potato => "Potato",
            CropKind::Beans => "Beans",
            CropKind::Vegetables => "Vegetables",
            CropKind::Cotton => "Cotton",
            CropKind::Flax => "Flax",
        }
    }

    /// Days from sowing to a mature crop in good conditions.
    pub fn growing_days(self) -> f32 {
        match self {
            CropKind::Wheat => 90.0,
            CropKind::Rice => 105.0,
            CropKind::Maize => 85.0,
            CropKind::Potato => 70.0,
            CropKind::Beans => 60.0,
            CropKind::Vegetables => 50.0,
            CropKind::Cotton => 115.0,
            CropKind::Flax => 75.0,
        }
    }

    pub fn ideal_temp(self) -> f32 {
        match self {
            CropKind::Wheat => 18.0,
            CropKind::Rice => 24.0,
            CropKind::Maize => 22.0,
            CropKind::Potato => 16.0,
            CropKind::Beans => 18.0,
            CropKind::Vegetables => 17.0,
            CropKind::Cotton => 25.0,
            CropKind::Flax => 15.0,
        }
    }

    /// Normalized plant-available water target (0..1).
    pub fn water_need(self) -> f32 {
        match self {
            CropKind::Wheat => 0.55,
            CropKind::Rice => 0.90,
            CropKind::Maize => 0.70,
            CropKind::Potato => 0.60,
            CropKind::Beans => 0.50,
            CropKind::Vegetables => 0.65,
            CropKind::Cotton => 0.75,
            CropKind::Flax => 0.55,
        }
    }

    /// Food or fibre units per mature field in ideal conditions.
    pub fn base_yield(self) -> f32 {
        match self {
            CropKind::Wheat => 120.0,
            CropKind::Rice => 150.0,
            CropKind::Maize => 160.0,
            CropKind::Potato => 145.0,
            CropKind::Beans => 75.0,
            CropKind::Vegetables => 95.0,
            CropKind::Cotton => 65.0,
            CropKind::Flax => 58.0,
        }
    }

    /// Nitrogen, phosphorus, potassium removed per harvest.
    pub fn nutrient_draw(self) -> [f32; 3] {
        match self {
            CropKind::Wheat => [0.085, 0.030, 0.040],
            CropKind::Rice => [0.090, 0.032, 0.055],
            CropKind::Maize => [0.110, 0.036, 0.045],
            CropKind::Potato => [0.075, 0.028, 0.070],
            CropKind::Beans => [0.012, 0.022, 0.028],
            CropKind::Vegetables => [0.055, 0.018, 0.030],
            CropKind::Cotton => [0.095, 0.034, 0.050],
            CropKind::Flax => [0.060, 0.024, 0.036],
        }
    }

    pub fn fixes_nitrogen(self) -> bool {
        matches!(self, CropKind::Beans)
    }

    pub fn is_fibre(self) -> bool {
        matches!(self, CropKind::Cotton | CropKind::Flax)
    }

    pub fn is_food(self) -> bool {
        !self.is_fibre()
    }

    pub fn can_sow(self, season: Season) -> bool {
        match self {
            CropKind::Wheat => matches!(season, Season::Spring | Season::Autumn),
            CropKind::Rice => matches!(season, Season::Spring | Season::Summer),
            CropKind::Maize => matches!(season, Season::Spring | Season::Summer),
            CropKind::Potato => matches!(season, Season::Spring | Season::Autumn),
            CropKind::Beans => matches!(season, Season::Spring),
            CropKind::Vegetables => matches!(season, Season::Spring | Season::Summer),
            CropKind::Cotton => matches!(season, Season::Spring),
            CropKind::Flax => matches!(season, Season::Spring),
        }
    }

    /// Broad agro-ecological suitability of a biome for this crop.
    pub fn biome_factor(self, biome: Biome) -> f32 {
        let wet = matches!(self, CropKind::Rice);
        let dry = matches!(self, CropKind::Cotton | CropKind::Wheat | CropKind::Potato);
        match biome {
            Biome::DeepOcean | Biome::ShallowWater | Biome::SnowPeak => 0.0,
            Biome::Desert => {
                if wet {
                    0.05
                } else if dry {
                    0.22
                } else {
                    0.18
                }
            }
            Biome::Mountain => 0.35,
            Biome::Tundra => 0.30,
            Biome::Beach => 0.45,
            Biome::Taiga => 0.58,
            Biome::Savanna => {
                if wet {
                    0.35
                } else {
                    0.82
                }
            }
            Biome::Grassland => {
                if wet {
                    0.55
                } else {
                    1.0
                }
            }
            Biome::Forest => 0.84,
        }
    }
}

// ---------------------------------------------------------------------------
// Soil
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoilNutrients {
    pub nitrogen: f32,
    pub phosphorus: f32,
    pub potassium: f32,
}

impl Default for SoilNutrients {
    fn default() -> Self {
        Self {
            nitrogen: 0.55,
            phosphorus: 0.35,
            potassium: 0.50,
        }
    }
}

impl SoilNutrients {
    pub fn quality(&self) -> f32 {
        let n = (self.nitrogen / 0.55).clamp(0.0, 1.0);
        let p = (self.phosphorus / 0.35).clamp(0.0, 1.0);
        let k = (self.potassium / 0.50).clamp(0.0, 1.0);
        (0.45 * n + 0.30 * p + 0.25 * k).clamp(0.0, 1.0)
    }

    pub fn add(&mut self, n: f32, p: f32, k: f32) {
        self.nitrogen = (self.nitrogen + n).clamp(0.0, 1.0);
        self.phosphorus = (self.phosphorus + p).clamp(0.0, 1.0);
        self.potassium = (self.potassium + k).clamp(0.0, 1.0);
    }

    pub fn remove(&mut self, n: f32, p: f32, k: f32) {
        self.nitrogen = (self.nitrogen - n).max(0.0);
        self.phosphorus = (self.phosphorus - p).max(0.0);
        self.potassium = (self.potassium - k).max(0.0);
    }
}

// ---------------------------------------------------------------------------
// Fields
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrowthStage {
    Fallow,
    Sown,
    Growing,
    Ripening,
    Ready,
    Harvested,
    Failed,
}

impl GrowthStage {
    pub fn name(self) -> &'static str {
        match self {
            GrowthStage::Fallow => "fallow",
            GrowthStage::Sown => "sown",
            GrowthStage::Growing => "growing",
            GrowthStage::Ripening => "ripening",
            GrowthStage::Ready => "ready",
            GrowthStage::Harvested => "harvested",
            GrowthStage::Failed => "failed",
        }
    }

    pub fn is_cropped(self) -> bool {
        matches!(
            self,
            GrowthStage::Sown | GrowthStage::Growing | GrowthStage::Ripening | GrowthStage::Ready
        )
    }
}

/// A physical field created from one finished `FarmPlot` building. `site_id`
/// is the building id, so the field follows the structure through save/load.
#[derive(Clone, Copy, Debug)]
pub struct FarmSite {
    pub id: u32,
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Debug)]
pub struct Field {
    pub id: u32,
    pub site_id: u32,
    pub tribe_id: u32,
    pub x: f32,
    pub y: f32,
    pub area: f32,
    pub crop: Option<CropKind>,
    pub stage: GrowthStage,
    pub growth: f32,
    pub health: f32,
    pub yield_potential: f32,
    pub soil: SoilNutrients,
    pub organic_matter: f32,
    pub moisture: f32,
    pub irrigation: f32,
    pub pest: f32,
    pub disease: f32,
    pub drought_days: f32,
    pub rest_days: f32,
    pub last_crop: Option<CropKind>,
    pub same_crop_streak: u8,
    pub rotation_bonus: f32,
    pub biome_factor: f32,
    pub auto_plant: bool,
    pub harvests: u32,
    pub last_yield: f32,
}

impl Field {
    fn new(id: u32, tribe_id: u32, site: FarmSite, planet: &Planet) -> Self {
        let idx = planet.idx_at(site.x, site.y);
        let cap = soil_capacity(planet.biome[idx], planet.river[idx]).max(0.05);
        let ambient = (planet.soil_moisture[idx] / cap).clamp(0.0, 1.0);
        let biome_factor = planet.biome[idx]
            .carrying_capacity()
            .max(0.12)
            .clamp(0.12, 1.0);
        Self {
            id,
            site_id: site.id,
            tribe_id,
            x: site.x,
            y: site.y,
            area: 9.0,
            crop: None,
            stage: GrowthStage::Fallow,
            growth: 0.0,
            health: 1.0,
            yield_potential: 1.0,
            soil: SoilNutrients::default(),
            organic_matter: 0.4,
            moisture: ambient,
            irrigation: if planet.river[idx] { 0.35 } else { 0.0 },
            pest: 0.0,
            disease: 0.0,
            drought_days: 0.0,
            rest_days: 0.0,
            last_crop: None,
            same_crop_streak: 0,
            rotation_bonus: 1.0,
            biome_factor,
            auto_plant: true,
            harvests: 0,
            last_yield: 0.0,
        }
    }

    pub fn nutrient_factor(&self) -> f32 {
        (0.25 + 0.75 * self.soil.quality()).clamp(0.25, 1.0)
    }

    pub fn soil_quality(&self) -> f32 {
        (self.soil.quality() * 0.82 + self.organic_matter.clamp(0.0, 1.0) * 0.18).clamp(0.0, 1.0)
    }

    pub fn water_ratio(&self) -> f32 {
        match self.crop {
            Some(c) => (self.moisture / c.water_need().max(0.05)).clamp(0.0, 2.0),
            None => 1.0,
        }
    }

    pub fn is_cropped(&self) -> bool {
        self.stage.is_cropped()
    }

    /// Choose a rotation-aware crop that can be sown in the current season.
    fn choose_next_crop(&self, season: Season) -> Option<CropKind> {
        let mut options: Vec<CropKind> = CropKind::ALL
            .iter()
            .copied()
            .filter(|c| c.can_sow(season))
            .collect();
        if options.is_empty() {
            return None;
        }
        if let Some(last) = self.last_crop {
            if options.len() > 1 {
                options.retain(|c| *c != last);
            }
        }
        let idx = (self.id as usize + self.harvests as usize) % options.len();
        Some(options[idx])
    }
}

// ---------------------------------------------------------------------------
// Livestock
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LivestockKind {
    Cattle,
    Sheep,
    Goat,
    Pig,
    Chicken,
}

impl LivestockKind {
    pub fn name(self) -> &'static str {
        match self {
            LivestockKind::Cattle => "Cattle",
            LivestockKind::Sheep => "Sheep",
            LivestockKind::Goat => "Goat",
            LivestockKind::Pig => "Pig",
            LivestockKind::Chicken => "Chicken",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Breed {
    pub id: u16,
    pub name: &'static str,
    pub kind: LivestockKind,
    pub mature_days: f32,
    /// Grain/feed units per head per day.
    pub feed_per_day: f32,
    pub milk_per_day: f32,
    pub meat_yield: f32,
    pub wool_per_day: f32,
    pub egg_per_day: f32,
    pub hide_yield: f32,
    pub hardiness: f32,
    pub birth_rate: f32,
}

fn default_breeds() -> Vec<Breed> {
    vec![
        Breed {
            id: 0,
            name: "Aurochs cattle",
            kind: LivestockKind::Cattle,
            mature_days: 730.0,
            feed_per_day: 0.10,
            milk_per_day: 0.060,
            meat_yield: 90.0,
            wool_per_day: 0.0,
            egg_per_day: 0.0,
            hide_yield: 1.0,
            hardiness: 0.85,
            birth_rate: 0.0012,
        },
        Breed {
            id: 1,
            name: "Merino sheep",
            kind: LivestockKind::Sheep,
            mature_days: 365.0,
            feed_per_day: 0.040,
            milk_per_day: 0.015,
            meat_yield: 25.0,
            wool_per_day: 0.030,
            egg_per_day: 0.0,
            hide_yield: 0.8,
            hardiness: 0.78,
            birth_rate: 0.0030,
        },
        Breed {
            id: 2,
            name: "Mountain goat",
            kind: LivestockKind::Goat,
            mature_days: 365.0,
            feed_per_day: 0.035,
            milk_per_day: 0.030,
            meat_yield: 18.0,
            wool_per_day: 0.004,
            egg_per_day: 0.0,
            hide_yield: 0.5,
            hardiness: 0.92,
            birth_rate: 0.0026,
        },
        Breed {
            id: 3,
            name: "Forest pig",
            kind: LivestockKind::Pig,
            mature_days: 300.0,
            feed_per_day: 0.070,
            milk_per_day: 0.0,
            meat_yield: 40.0,
            wool_per_day: 0.0,
            egg_per_day: 0.0,
            hide_yield: 0.9,
            hardiness: 0.70,
            birth_rate: 0.0034,
        },
        Breed {
            id: 4,
            name: "Jungle fowl",
            kind: LivestockKind::Chicken,
            mature_days: 120.0,
            feed_per_day: 0.015,
            milk_per_day: 0.0,
            meat_yield: 2.0,
            wool_per_day: 0.0,
            egg_per_day: 0.100,
            hide_yield: 0.0,
            hardiness: 0.62,
            birth_rate: 0.0060,
        },
    ]
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LivestockProducts {
    pub milk: f32,
    pub meat: f32,
    pub wool: f32,
    pub eggs: f32,
    pub hides: f32,
}

impl LivestockProducts {
    pub fn add(&mut self, other: LivestockProducts) {
        self.milk += other.milk;
        self.meat += other.meat;
        self.wool += other.wool;
        self.eggs += other.eggs;
        self.hides += other.hides;
    }

    pub fn food(&self) -> f32 {
        self.milk + self.meat + self.eggs
    }
}

#[derive(Clone, Debug)]
pub struct Herd {
    pub id: u32,
    pub tribe_id: u32,
    pub breed_id: u16,
    pub x: f32,
    pub y: f32,
    pub adults: u32,
    pub young: u32,
    pub health: f32,
    pub hunger: f32,
    pub disease: f32,
    pub age_days: f32,
    birth_accum: f32,
    mature_accum: f32,
    death_accum: f32,
    /// Products generated during the most recent step.
    pub last_products: LivestockProducts,
}

impl Herd {
    pub fn head(&self) -> u32 {
        self.adults + self.young
    }

    /// Rebuild a herd row from a save. Sub-day production accumulators restart
    /// at zero; they are not observable and refill within one simulated day.
    pub(crate) fn restore(
        id: u32,
        tribe_id: u32,
        breed_id: u16,
        x: f32,
        y: f32,
        adults: u32,
        young: u32,
        health: f32,
        hunger: f32,
        disease: f32,
        age_days: f32,
        last_products: LivestockProducts,
    ) -> Self {
        Self {
            id,
            tribe_id,
            breed_id,
            x,
            y,
            adults,
            young,
            health,
            hunger,
            disease,
            age_days,
            birth_accum: 0.0,
            mature_accum: 0.0,
            death_accum: 0.0,
            last_products,
        }
    }
}

// ---------------------------------------------------------------------------
// Barns / storage
// ---------------------------------------------------------------------------

/// Grain kept in the barn even when no herd is currently listed. This is the
/// village's seed/feed buffer, not a spawned resource: it is grain that was
/// harvested and deliberately not released to the larder. Without it every
/// fast-forward frame emptied the barn and the first herd had no feed until
/// the next harvest.
const MIN_BARN_GRAIN: f32 = 45.0;

#[derive(Clone, Debug)]
pub struct Barn {
    pub tribe_id: u32,
    pub capacity: f32,
    pub grain: f32,
    pub feed: f32,
    pub fibre: f32,
    pub stored_wool: f32,
    pub stored_hides: f32,
    pub spoiled_total: f32,
}

impl Barn {
    fn new(tribe_id: u32) -> Self {
        Self {
            tribe_id,
            capacity: 250.0,
            grain: 0.0,
            feed: 0.0,
            fibre: 0.0,
            stored_wool: 0.0,
            stored_hides: 0.0,
            spoiled_total: 0.0,
        }
    }

    fn free_capacity(&self) -> f32 {
        (self.capacity - self.grain).max(0.0)
    }
}

// ---------------------------------------------------------------------------
// Inputs / outputs
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct TribeAgriInput {
    pub tribe_id: u32,
    pub center_x: f32,
    pub center_y: f32,
    pub population: u32,
    pub era: u8,
    pub has_agriculture: bool,
    /// Finished farm plots, as building id + centre.
    pub farms: Vec<FarmSite>,
    /// Finished barns. Each barn adds dry storage capacity and cuts spoilage.
    pub barns: u16,
    pub food_stock: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AgriOutput {
    pub tribe_id: u32,
    pub food: f32,
    pub fibre: f32,
    pub wool: f32,
    pub hides: f32,
    pub harvest: f32,
    pub milk: f32,
    pub meat: f32,
    pub eggs: f32,
    pub feed_used: f32,
    /// Food taken from the tribe larder to cover a pasture/stored-feed
    /// deficit. This is real competition with the human larder, not a spawn.
    pub feed_from_larder: f32,
    pub spoiled: f32,
    pub drought_loss: f32,
    pub fields_harvested: u32,
    pub crop_failures: u32,
    pub herd_heads: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgriEventKind {
    Harvest,
    CropFailed,
    Drought,
    Spoilage,
    Disease,
    Birth,
    Slaughter,
}

#[derive(Clone, Debug)]
pub struct AgriEvent {
    pub year: f64,
    pub tribe_id: u32,
    pub kind: AgriEventKind,
    pub message: String,
}

#[derive(Clone, Debug, Default)]
pub struct AgriReport {
    pub outputs: Vec<AgriOutput>,
    pub events: Vec<AgriEvent>,
}

impl AgriReport {
    pub fn output(&self, tribe_id: u32) -> Option<&AgriOutput> {
        self.outputs.iter().find(|o| o.tribe_id == tribe_id)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AgricultureStats {
    pub total_harvest: f32,
    pub total_spoiled: f32,
    pub total_milk: f32,
    pub total_meat: f32,
    pub total_wool: f32,
    pub total_eggs: f32,
    pub total_hides: f32,
    pub drought_loss: f32,
    pub crop_failures: u32,
    pub irrigated_fields: u32,
}

// ---------------------------------------------------------------------------
// Agriculture system
// ---------------------------------------------------------------------------

pub struct Agriculture {
    pub fields: Vec<Field>,
    pub herds: Vec<Herd>,
    pub breeds: Vec<Breed>,
    pub barns: BTreeMap<u32, Barn>,
    pub stats: AgricultureStats,
    pub log: VecDeque<String>,
    next_field_id: u32,
    next_herd_id: u32,
    rng: StdRng,
}

impl Agriculture {
    pub fn new(seed: u64) -> Self {
        Self {
            fields: Vec::new(),
            herds: Vec::new(),
            breeds: default_breeds(),
            barns: BTreeMap::new(),
            stats: AgricultureStats::default(),
            log: VecDeque::with_capacity(40),
            next_field_id: 1,
            next_herd_id: 1,
            rng: StdRng::seed_from_u64(seed ^ 0xA6C1_C0DE),
        }
    }

    /// Install persisted farmland. `breeds` stays the built-in catalogue, and
    /// id counters are raised past every restored row so new fields/herds
    /// cannot collide with loaded ones.
    pub(crate) fn restore_state(
        &mut self,
        fields: Vec<Field>,
        herds: Vec<Herd>,
        barns: BTreeMap<u32, Barn>,
        next_field_id: u32,
        next_herd_id: u32,
        stats: AgricultureStats,
    ) {
        let max_field = fields.iter().map(|f| f.id).max().unwrap_or(0);
        let max_herd = herds.iter().map(|h| h.id).max().unwrap_or(0);
        self.fields = fields;
        self.herds = herds;
        self.barns = barns;
        self.next_field_id = next_field_id.max(max_field.saturating_add(1)).max(1);
        self.next_herd_id = next_herd_id.max(max_herd.saturating_add(1)).max(1);
        self.stats = stats;
        self.log.clear();
    }

    pub fn field(&self, id: u32) -> Option<&Field> {
        self.fields.iter().find(|f| f.id == id)
    }

    pub(crate) fn next_field_id(&self) -> u32 {
        self.next_field_id
    }

    pub(crate) fn next_herd_id(&self) -> u32 {
        self.next_herd_id
    }

    pub fn field_mut(&mut self, id: u32) -> Option<&mut Field> {
        self.fields.iter_mut().find(|f| f.id == id)
    }

    pub fn herd(&self, id: u32) -> Option<&Herd> {
        self.herds.iter().find(|h| h.id == id)
    }

    pub fn barn(&self, tribe_id: u32) -> Option<&Barn> {
        self.barns.get(&tribe_id)
    }

    pub fn breed_for_kind(&self, kind: LivestockKind) -> Option<u16> {
        self.breeds.iter().find(|b| b.kind == kind).map(|b| b.id)
    }

    pub fn total_heads(&self) -> u32 {
        self.herds.iter().map(|h| h.head()).sum()
    }

    /// Sow a crop by hand. Returns false when the field is still resting, is
    /// underwater, or already has a crop.
    pub fn plant_crop(&mut self, field_id: u32, crop: CropKind) -> bool {
        let Some(field) = self.fields.iter_mut().find(|f| f.id == field_id) else {
            return false;
        };
        if field.is_cropped() || field.rest_days > 0.0 {
            return false;
        }
        if field.biome_factor <= 0.0 {
            return false;
        }
        field.same_crop_streak = if field.last_crop == Some(crop) {
            field.same_crop_streak.saturating_add(1)
        } else {
            1
        };
        field.rotation_bonus = match field.last_crop {
            None => 1.0,
            Some(prev) if prev == crop => {
                (1.0 - 0.08 * field.same_crop_streak.saturating_sub(1) as f32).max(0.65)
            }
            Some(_) => 1.06,
        };
        field.crop = Some(crop);
        field.stage = GrowthStage::Sown;
        field.growth = 0.0;
        field.health = 1.0;
        field.yield_potential = 1.0;
        field.pest = 0.01;
        field.disease = 0.0;
        field.drought_days = 0.0;
        true
    }

    /// Harvest a field immediately into its tribe's barn.
    pub fn harvest_field(&mut self, field_id: u32) -> Option<f32> {
        let field = self.fields.iter().find(|f| f.id == field_id)?;
        if !matches!(field.stage, GrowthStage::Ready | GrowthStage::Ripening) {
            return None;
        }
        let tribe_id = field.tribe_id;
        let harvest = compute_harvest(field);
        if let Some(field) = self.fields.iter_mut().find(|f| f.id == field_id) {
            finish_harvest(field, harvest.crop, harvest.food + harvest.fibre);
        }
        let barn = self
            .barns
            .entry(tribe_id)
            .or_insert_with(|| Barn::new(tribe_id));
        let amount = harvest.food + harvest.fibre;
        let accepted = amount.min(barn.free_capacity());
        if harvest.fibre > 0.0 {
            barn.fibre += harvest.fibre.min(accepted);
        } else {
            barn.grain += harvest.food.min(accepted);
        }
        self.stats.total_harvest += accepted;
        Some(accepted)
    }

    /// Add a herd of the given breed/kind. Returns the herd id.
    pub fn add_herd(
        &mut self,
        tribe_id: u32,
        kind: LivestockKind,
        adults: u32,
        x: f32,
        y: f32,
    ) -> Option<u32> {
        let breed_id = self.breed_for_kind(kind)?;
        let id = self.next_herd_id;
        self.next_herd_id += 1;
        self.herds.push(Herd {
            id,
            tribe_id,
            breed_id,
            x,
            y,
            adults: adults.max(1),
            young: 0,
            health: 0.85,
            hunger: 0.05,
            disease: 0.0,
            age_days: 0.0,
            birth_accum: 0.0,
            mature_accum: 0.0,
            death_accum: 0.0,
            last_products: LivestockProducts::default(),
        });
        Some(id)
    }

    /// Slaughter up to `count` adult animals. Returns the meat/hides.
    pub fn slaughter(&mut self, herd_id: u32, count: u32) -> LivestockProducts {
        let Some(herd) = self.herds.iter_mut().find(|h| h.id == herd_id) else {
            return LivestockProducts::default();
        };
        let breed = self.breeds.get(herd.breed_id as usize);
        let Some(breed) = breed else {
            return LivestockProducts::default();
        };
        let n = count.min(herd.adults);
        herd.adults -= n;
        let products = LivestockProducts {
            meat: n as f32 * breed.meat_yield,
            hides: n as f32 * breed.hide_yield,
            ..Default::default()
        };
        self.stats.total_meat += products.meat;
        self.stats.total_hides += products.hides;
        products
    }

    // -- reconciliation -----------------------------------------------------

    fn sync_tribe(&mut self, input: &TribeAgriInput, planet: &Planet) {
        // Fields follow their farm buildings.
        self.fields.retain(|f| {
            f.tribe_id != input.tribe_id || input.farms.iter().any(|s| s.id == f.site_id)
        });
        for site in &input.farms {
            if self
                .fields
                .iter()
                .any(|f| f.tribe_id == input.tribe_id && f.site_id == site.id)
            {
                continue;
            }
            let id = self.next_field_id;
            self.next_field_id += 1;
            let field = Field::new(id, input.tribe_id, *site, planet);
            self.fields.push(field);
        }

        // Barn capacity is physical: a roofed barn holds much more and dries
        // grain, while open field stacks are small and damp.
        let capacity = 160.0 + input.barns as f32 * 260.0 + input.farms.len() as f32 * 25.0;
        let barn = self
            .barns
            .entry(input.tribe_id)
            .or_insert_with(|| Barn::new(input.tribe_id));
        barn.capacity = capacity.max(120.0);

        // Herds are created once a village practices agriculture and has real
        // farm land. Creating them on the strength of a technology alone put
        // the first herd on bare village ground with no pasture or barn grain,
        // and it starved before the first harvest. Additional breeds appear as
        // the era advances.
        if input.has_agriculture
            && !input.farms.is_empty()
            && !self.herds.iter().any(|h| h.tribe_id == input.tribe_id)
        {
            let kinds: &[LivestockKind] = if input.era >= 3 {
                &[
                    LivestockKind::Cattle,
                    LivestockKind::Sheep,
                    LivestockKind::Pig,
                    LivestockKind::Chicken,
                ]
            } else if input.era >= 1 {
                &[LivestockKind::Cattle, LivestockKind::Sheep, LivestockKind::Goat]
            } else {
                &[LivestockKind::Goat]
            };
            let kind = kinds[(input.tribe_id as usize) % kinds.len()];
            let breed_id = self.breed_for_kind(kind).unwrap_or(0);
            let id = self.next_herd_id;
            self.next_herd_id += 1;
            let (hx, hy) = best_pasture_near(planet, input.center_x, input.center_y);
            self.herds.push(Herd {
                id,
                tribe_id: input.tribe_id,
                breed_id,
                x: hx,
                y: hy,
                adults: 8,
                young: 2,
                health: 0.8,
                hunger: 0.1,
                disease: 0.0,
                age_days: 0.0,
                birth_accum: 0.0,
                mature_accum: 0.0,
                death_accum: 0.0,
                last_products: LivestockProducts::default(),
            });
        }
    }

    // -- main step ----------------------------------------------------------

    /// Advance every field and herd, then release stored products to tribes.
    ///
    /// `year` is the same fractional year the civilization uses. The function
    /// is deterministic for a fixed seed and input sequence.
    pub fn step(
        &mut self,
        planet: &mut Planet,
        dt_days: f32,
        year: f64,
        inputs: &[TribeAgriInput],
    ) -> AgriReport {
        let dt = dt_days.clamp(0.0, 366.0);
        if dt <= 0.0 || inputs.is_empty() {
            return AgriReport::default();
        }

        for input in inputs {
            self.sync_tribe(input, planet);
        }
        let live: Vec<u32> = inputs.iter().map(|i| i.tribe_id).collect();
        self.fields.retain(|f| live.contains(&f.tribe_id));
        self.herds.retain(|h| live.contains(&h.tribe_id));
        self.barns.retain(|id, _| live.contains(id));

        let mut outputs: BTreeMap<u32, AgriOutput> = BTreeMap::new();
        for input in inputs {
            let mut out = AgriOutput {
                tribe_id: input.tribe_id,
                ..Default::default()
            };
            out.herd_heads = self
                .herds
                .iter()
                .filter(|h| h.tribe_id == input.tribe_id)
                .map(|h| h.head())
                .sum();
            outputs.insert(input.tribe_id, out);
        }

        // Substeps keep long frames stable without making each day expensive.
        // A fast-forward frame can legitimately cover a whole year, so process
        // every elapsed day (bounded by the clamp above) instead of silently
        // advancing only the first 12 days of the frame.
        let substeps = (dt / 1.0).ceil().clamp(1.0, 366.0) as usize;
        let sub_dt = dt / substeps as f32;

        let mut new_events: Vec<AgriEvent> = Vec::new();
        // Per-tribe larder budget for this frame. Livestock may draw from it
        // only after pasture and stored feed are exhausted; every unit taken
        // is subtracted from the same food the people eat.
        let mut larder_left: BTreeMap<u32, f32> = inputs
            .iter()
            .map(|i| (i.tribe_id, i.food_stock.max(0.0)))
            .collect();

        for substep in 0..substeps {
            let day = year * 365.25 + (substep as f64 + 0.5) * sub_dt as f64;
            let season = Season::of_day(day);

            let fields = &mut self.fields;
            let barns = &mut self.barns;
            for field in fields.iter_mut() {
                let mut out = outputs
                    .get_mut(&field.tribe_id)
                    .expect("input exists for every field");
                if let Some(result) = step_field(field, planet, sub_dt, season, &mut self.rng) {
                    match result {
                        FieldStep::Harvested(h) => {
                            let barn = barns
                                .entry(field.tribe_id)
                                .or_insert_with(|| Barn::new(field.tribe_id));
                            let amount = h.food + h.fibre;
                            let accepted = amount.min(barn.free_capacity());
                            if h.fibre > 0.0 {
                                barn.fibre += h.fibre.min(accepted);
                            } else {
                                barn.grain += h.food.min(accepted);
                            }
                            self.stats.total_harvest += accepted;
                            out.harvest += accepted;
                            out.fields_harvested += 1;
                            if accepted + 0.001 < amount {
                                new_events.push(AgriEvent {
                                    year,
                                    tribe_id: field.tribe_id,
                                    kind: AgriEventKind::Spoilage,
                                    message: format!(
                                        "{}: {:.0} units of {} overflowed the barn",
                                        field.tribe_id,
                                        amount - accepted,
                                        h.crop.name()
                                    ),
                                });
                            }
                        }
                        FieldStep::Failed { lost, crop } => {
                            self.stats.crop_failures += 1;
                            self.stats.drought_loss += lost;
                            out.crop_failures += 1;
                            out.drought_loss += lost;
                            new_events.push(AgriEvent {
                                year,
                                tribe_id: field.tribe_id,
                                kind: AgriEventKind::CropFailed,
                                message: format!(
                                    "{}: {} failed ({:.0} units lost)",
                                    field.tribe_id,
                                    crop.name(),
                                    lost
                                ),
                            });
                        }
                        FieldStep::Drought { lost } => {
                            out.drought_loss += lost;
                        }
                    }
                }
            }

            let breeds = &self.breeds;
            let herds = &mut self.herds;
            let barns = &mut self.barns;
            for herd in herds.iter_mut() {
                let Some(breed) = breeds.get(herd.breed_id as usize) else {
                    continue;
                };
                let input = inputs
                    .iter()
                    .find(|i| i.tribe_id == herd.tribe_id)
                    .expect("herd belongs to an input tribe");
                let barn = barns
                    .entry(herd.tribe_id)
                    .or_insert_with(|| Barn::new(herd.tribe_id));
                let larder_available = larder_left
                    .get(&herd.tribe_id)
                    .copied()
                    .unwrap_or(0.0);
                let (products, feed, larder_feed, event) = step_herd(
                    herd,
                    breed,
                    barn,
                    planet,
                    sub_dt,
                    &mut self.rng,
                    larder_available,
                    input.food_stock,
                    input.population,
                );
                if larder_feed > 0.0 {
                    if let Some(left) = larder_left.get_mut(&herd.tribe_id) {
                        *left = (*left - larder_feed).max(0.0);
                    }
                }
                let out = outputs
                    .get_mut(&herd.tribe_id)
                    .expect("input exists for every herd");
                out.milk += products.milk;
                out.eggs += products.eggs;
                out.meat += products.meat;
                out.wool += products.wool;
                out.hides += products.hides;
                out.feed_used += feed;
                out.feed_from_larder += larder_feed;
                if let Some(kind) = event {
                    new_events.push(AgriEvent {
                        year,
                        tribe_id: herd.tribe_id,
                        kind,
                        message: format!("{}: herd #{} {}", herd.tribe_id, herd.id, kind_name(kind)),
                    });
                }
            }
        }

        // Release stored food/fibre and apply storage losses.
        for input in inputs {
            let out = outputs
                .get_mut(&input.tribe_id)
                .expect("output exists for every input");
            let barn = self
                .barns
                .entry(input.tribe_id)
                .or_insert_with(|| Barn::new(input.tribe_id));

            let spoilage_rate = if input.barns > 0 { 0.0006 } else { 0.0040 };
            let spoiled = (barn.grain * spoilage_rate * dt).max(0.0);
            barn.grain = (barn.grain - spoiled).max(0.0);
            barn.spoiled_total += spoiled;
            self.stats.total_spoiled += spoiled;
            out.spoiled += spoiled;
            if spoiled > 0.5 {
                new_events.push(AgriEvent {
                    year,
                    tribe_id: input.tribe_id,
                    kind: AgriEventKind::Spoilage,
                    message: format!("{:.0} units of grain spoiled in storage", spoiled),
                });
            }

            // Daily release to the village larder (the tribe's `food_stock`
            // remains the household-level buffer; the barn is the farm buffer).
            // Scale by elapsed days: a 1-year fast-forward frame must release a
            // year of stored grain, not one day's worth. The larder target is
            // this frame's draw plus a short buffer, so an already-fed village
            // does not drain the barn that the herd needs.
            let daily_draw = input.population as f32 * 0.55 + 4.0;
            let larder_target = daily_draw * dt + input.population as f32 * 2.0 + 8.0;
            let larder_room = (larder_target - input.food_stock).max(0.0);
            // Keep a working feed reserve in the barn. Releasing every last
            // grain unit to the larder at the end of a fast-forward frame is
            // how a herd started the next season with an empty manger.
            let feed_reserve: f32 = self
                .herds
                .iter()
                .filter(|h| h.tribe_id == input.tribe_id)
                .map(|h| {
                    let per_day = self
                        .breeds
                        .get(h.breed_id as usize)
                        .map(|b| b.feed_per_day)
                        .unwrap_or(0.0);
                    h.head() as f32 * per_day
                })
                .sum::<f32>()
                * dt.min(120.0);
            let releasable =
                (barn.grain - feed_reserve.max(MIN_BARN_GRAIN)).max(0.0);
            let release = releasable.min(daily_draw * dt).min(larder_room);
            barn.grain -= release;
            out.food += release;

            let fibre_release = barn.fibre.min(2.0);
            barn.fibre -= fibre_release;
            out.fibre += fibre_release;

            out.food += out.milk + out.eggs + out.meat;
            self.stats.total_milk += out.milk;
            self.stats.total_eggs += out.eggs;
            self.stats.total_meat += out.meat;
            self.stats.total_wool += out.wool;
            self.stats.total_hides += out.hides;
        }

        // Record events and keep a bounded human-readable log.
        for e in &new_events {
            if self.log.len() >= 60 {
                self.log.pop_front();
            }
            self.log.push_back(format!("[Yr {:.1}] {}", e.year, e.message));
        }

        self.stats.irrigated_fields = self.fields.iter().filter(|f| f.irrigation > 0.0).count() as u32;
        AgriReport {
            outputs: outputs.into_values().collect(),
            events: new_events,
        }
    }
}

fn kind_name(kind: AgriEventKind) -> &'static str {
    match kind {
        AgriEventKind::Harvest => "harvested",
        AgriEventKind::CropFailed => "crop failed",
        AgriEventKind::Drought => "suffered drought",
        AgriEventKind::Spoilage => "spoilage",
        AgriEventKind::Disease => "disease outbreak",
        AgriEventKind::Birth => "births",
        AgriEventKind::Slaughter => "animals slaughtered",
    }
}

// ---------------------------------------------------------------------------
// Field simulation
// ---------------------------------------------------------------------------

enum FieldStep {
    Harvested(Harvest),
    Failed { lost: f32, crop: CropKind },
    Drought { lost: f32 },
}

#[derive(Clone, Copy)]
struct Harvest {
    crop: CropKind,
    food: f32,
    fibre: f32,
}

fn step_field(
    field: &mut Field,
    planet: &mut Planet,
    dt: f32,
    season: Season,
    rng: &mut StdRng,
) -> Option<FieldStep> {
    let idx = planet.idx_at(field.x, field.y);
    let cap = soil_capacity(planet.biome[idx], planet.river[idx]).max(0.05);

    if field.stage == GrowthStage::Failed || field.stage == GrowthStage::Harvested {
        field.rest_days = (field.rest_days - dt).max(0.0);
        recover_soil(field, planet, idx, cap, dt);
        field.stage = if field.rest_days <= 0.0 {
            GrowthStage::Fallow
        } else {
            field.stage
        };
        if field.stage == GrowthStage::Fallow && field.auto_plant {
            if let Some(crop) = field.choose_next_crop(season) {
                let _ = plant_into_field(field, crop);
            }
        }
        return None;
    }

    if field.crop.is_none() {
        recover_soil(field, planet, idx, cap, dt);
        if field.rest_days <= 0.0 && field.auto_plant {
            if let Some(crop) = field.choose_next_crop(season) {
                let _ = plant_into_field(field, crop);
            }
        }
        return None;
    }

    let crop = field.crop.unwrap();

    // Water balance: ambient soil water + rain + irrigation minus
    // evapotranspiration. Irrigation also raises the planet's soil moisture.
    let ambient = (planet.soil_moisture[idx] / cap).clamp(0.0, 1.0);
    let rain = planet.rainfall[idx].clamp(0.0, 1.5);
    let irrigation_gain = field.irrigation * 0.20 * dt;
    field.moisture = (field.moisture * (1.0 - 0.08 * dt)
        + ambient * 0.08 * dt
        + rain * 0.03 * dt
        + irrigation_gain
        - 0.020 * dt)
        .clamp(0.0, 1.2);
    if field.irrigation > 0.0 {
        planet.soil_moisture[idx] = (planet.soil_moisture[idx] + 0.012 * dt).min(cap);
    }

    let water_ratio = (field.moisture / crop.water_need().max(0.05)).clamp(0.0, 2.5);
    let mut water_factor = if water_ratio < 1.0 {
        (0.12 + 0.88 * water_ratio).clamp(0.05, 1.0)
    } else {
        (1.0 - (water_ratio - 1.0) * 0.30).clamp(0.45, 1.0)
    };
    if rain > 0.75 {
        water_factor *= 0.92;
    }

    let mut drought_step = false;
    if water_ratio < 0.35 {
        field.drought_days += dt;
        water_factor *= 0.55;
        field.health = (field.health - 0.004 * dt).max(0.0);
        field.yield_potential = (field.yield_potential - 0.0025 * dt).max(0.0);
        drought_step = true;
    } else {
        field.drought_days = (field.drought_days - 0.5 * dt).max(0.0);
    }

    if field.drought_days > 24.0 && field.growth < 0.55 {
        let lost = crop.base_yield() * field.yield_potential.max(0.05) * 0.5;
        field.stage = GrowthStage::Failed;
        field.crop = None;
        field.rest_days = 3.0;
        field.last_crop = Some(crop);
        field.same_crop_streak = field.same_crop_streak.saturating_add(1);
        planet.soil_fertility[idx] = (planet.soil_fertility[idx] - 0.01).max(0.02);
        return Some(FieldStep::Failed { lost, crop });
    }

    let temp = planet.temp[idx];
    let temp_factor = (1.0 - ((temp - crop.ideal_temp()).abs() / 28.0)).clamp(0.05, 1.05);
    if temp < 2.0 {
        field.health = (field.health - 0.006 * dt).max(0.0);
        field.yield_potential = (field.yield_potential - 0.0018 * dt).max(0.0);
    }

    // Pests build up under monoculture and heat; disease under humidity.
    let crowding = field.same_crop_streak as f32;
    field.pest = (field.pest
        + dt * (0.0012 * (1.0 + crowding * 0.45) + (temp - crop.ideal_temp()).max(0.0) * 0.0004))
        .clamp(0.0, 1.0)
        * (1.0 - 0.020 * dt).max(0.0);
    field.disease = (field.disease
        + dt * (0.0006 * (1.0 + crowding * 0.30) + field.moisture * 0.0009))
        .clamp(0.0, 1.0)
        * (1.0 - 0.015 * dt).max(0.0);
    field.health =
        (field.health - (field.pest * 0.003 + field.disease * 0.004) * dt).clamp(0.0, 1.0);
    field.yield_potential = (field.yield_potential
        - (field.pest * 0.0005 + field.disease * 0.0008) * dt)
        .clamp(0.0, 1.0);
    if field.disease > 0.55 && rng.gen::<f32>() < 0.02 * dt {
        field.health = (field.health - 0.05).max(0.0);
    }

    let nutrient = field.nutrient_factor();
    let health_factor = (0.35 + 0.65 * field.health).clamp(0.1, 1.0);
    // Calibrated so an ideal field matures in roughly `growing_days`; each
    // limiting factor (cold, drought, poor soil, disease) slows it down.
    let condition = temp_factor * water_factor * nutrient * health_factor;
    let rate = (1.0 / crop.growing_days())
        * (condition / 0.72).clamp(0.10, 1.30)
        * season.growth_factor()
        * (0.55 + 0.45 * field.biome_factor)
        * dt;
    field.growth = (field.growth + rate).clamp(0.0, 1.5);

    field.stage = if field.growth >= 1.0 {
        GrowthStage::Ready
    } else if field.growth >= 0.72 {
        GrowthStage::Ripening
    } else if field.growth >= 0.12 {
        GrowthStage::Growing
    } else {
        GrowthStage::Sown
    };

    // Crop water use depletes topsoil and slowly mines fertility. This is the
    // link to the planet's terraforming fields.
    planet.soil_moisture[idx] = (planet.soil_moisture[idx] - 0.00035 * dt).max(0.0);
    planet.soil_fertility[idx] = (planet.soil_fertility[idx] - 0.00004 * dt).max(0.02);

    if field.stage == GrowthStage::Ready {
        let harvest = compute_harvest(field);
        finish_harvest(field, harvest.crop, harvest.food + harvest.fibre);
        return Some(FieldStep::Harvested(harvest));
    }

    if drought_step && field.drought_days > 10.0 {
        let lost = crop.base_yield() * (1.0 - field.yield_potential).max(0.0) * 0.02 * dt;
        if lost > 0.001 {
            return Some(FieldStep::Drought { lost });
        }
    }
    None
}

fn plant_into_field(field: &mut Field, crop: CropKind) -> bool {
    if field.rest_days > 0.0 || field.biome_factor <= 0.0 {
        return false;
    }
    field.same_crop_streak = if field.last_crop == Some(crop) {
        field.same_crop_streak.saturating_add(1)
    } else {
        1
    };
    field.rotation_bonus = match field.last_crop {
        None => 1.0,
        Some(prev) if prev == crop => {
            (1.0 - 0.08 * field.same_crop_streak.saturating_sub(1) as f32).max(0.65)
        }
        Some(_) => 1.06,
    };
    field.crop = Some(crop);
    field.stage = GrowthStage::Sown;
    field.growth = 0.0;
    field.health = 1.0;
    field.yield_potential = 1.0;
    field.pest = 0.01;
    field.disease = 0.0;
    field.drought_days = 0.0;
    true
}

fn compute_harvest(field: &Field) -> Harvest {
    let crop = field.crop.unwrap_or(CropKind::Wheat);
    let quality = (0.55 + 0.45 * field.soil_quality()).clamp(0.0, 1.0);
    let health = field.health.clamp(0.0, 1.0).sqrt();
    let amount = crop.base_yield()
        * field.area / 9.0
        * field.yield_potential.clamp(0.0, 1.0)
        * quality
        * field.rotation_bonus
        * health
        * (0.65 + 0.35 * field.biome_factor);
    if crop.is_fibre() {
        Harvest {
            crop,
            food: 0.0,
            fibre: amount.max(0.0),
        }
    } else {
        Harvest {
            crop,
            food: amount.max(0.0),
            fibre: 0.0,
        }
    }
}

fn finish_harvest(field: &mut Field, crop: CropKind, amount: f32) {
    let draw = crop.nutrient_draw();
    field.soil.remove(draw[0], draw[1], draw[2]);
    field.last_crop = Some(crop);
    field.crop = None;
    field.stage = GrowthStage::Harvested;
    field.rest_days = 2.0;
    field.organic_matter = (field.organic_matter
        + if crop.fixes_nitrogen() { 0.055 } else { 0.020 })
    .clamp(0.0, 1.0);
    if crop.fixes_nitrogen() {
        field.soil.add(0.020, 0.004, 0.004);
    }
    field.harvests += 1;
    field.last_yield = amount;
}

fn recover_soil(field: &mut Field, planet: &mut Planet, idx: usize, cap: f32, dt: f32) {
    let legume_residue = field.last_crop.map(|c| c.fixes_nitrogen()).unwrap_or(false);
    field.soil.nitrogen = (field.soil.nitrogen
        + dt * if legume_residue { 0.0030 } else { 0.0008 })
    .min(1.0);
    field.soil.phosphorus = (field.soil.phosphorus + dt * 0.00030).min(1.0);
    field.soil.potassium = (field.soil.potassium + dt * 0.00045).min(1.0);
    field.organic_matter = (field.organic_matter + dt * 0.0004).min(1.0);
    field.pest = (field.pest - 0.004 * dt).max(0.0);
    field.disease = (field.disease - 0.004 * dt).max(0.0);
    field.health = (field.health + 0.003 * dt).min(1.0);
    planet.soil_fertility[idx] = (planet.soil_fertility[idx] + 0.00003 * dt).min(1.0);
    planet.soil_moisture[idx] = (planet.soil_moisture[idx] + 0.001 * dt).min(cap);
    planet.biomass[idx] = (planet.biomass[idx] + 0.002 * dt).min(1.0);
}

// ---------------------------------------------------------------------------
// Herd simulation
// ---------------------------------------------------------------------------

/// Sum of biomass over the 3x3 grazing patch centred on `(cx, cy)`. Water
/// contributes nothing; a herd needs a patch of grass, not one lucky tile.
fn pasture_score(planet: &Planet, cx: f32, cy: f32) -> f32 {
    let mut score = 0.0;
    for oy in -1..=1 {
        for ox in -1..=1 {
            let x = (cx + ox as f32).rem_euclid(GRID_W as f32);
            let y = (cy + oy as f32).clamp(0.0, (GRID_H - 1) as f32);
            if !planet.is_water_at(x, y) {
                score += planet.biomass[planet.idx_at(x, y)];
            }
        }
    }
    score
}

/// Best nearby pasture patch for a herd. This is placement, not a resource:
/// the tile is ordinary planet biomass and the herd still consumes it through
/// the normal grazing path. A village founded on bare ground would otherwise
/// create its first herd on zero grass and starve it within days.
fn best_pasture_near(planet: &Planet, cx: f32, cy: f32) -> (f32, f32) {
    let mut best = (cx, cy, pasture_score(planet, cx, cy));
    for radius in [6.0_f32, 14.0, 24.0, 36.0] {
        for k in 0..8 {
            let angle = k as f32 * std::f32::consts::TAU / 8.0;
            let x = (cx + angle.cos() * radius).rem_euclid(GRID_W as f32);
            let y = (cy + angle.sin() * radius).clamp(6.0, (GRID_H - 7) as f32);
            if planet.is_water_at(x, y) {
                continue;
            }
            let score = pasture_score(planet, x, y);
            if score > best.2 {
                best = (x, y, score);
            }
        }
        if best.2 > 2.4 {
            break;
        }
    }
    if best.2 < 0.10 {
        (cx.clamp(0.0, (GRID_W - 1) as f32), cy.clamp(6.0, (GRID_H - 7) as f32))
    } else {
        (best.0, best.1)
    }
}

fn take_feed(barn: &mut Barn, amount: f32) -> f32 {
    let mut taken = barn.feed.min(amount).max(0.0);
    barn.feed -= taken;
    let remaining = (amount - taken).max(0.0);
    let grain = barn.grain.min(remaining).max(0.0);
    barn.grain -= grain;
    taken += grain;
    taken
}

fn step_herd(
    herd: &mut Herd,
    breed: &Breed,
    barn: &mut Barn,
    planet: &mut Planet,
    dt: f32,
    rng: &mut StdRng,
    larder_available: f32,
    tribe_food: f32,
    population: u32,
) -> (LivestockProducts, f32, f32, Option<AgriEventKind>) {
    let head = herd.head();
    let mut products = LivestockProducts::default();
    if head == 0 {
        herd.last_products = products;
        return (products, 0.0, 0.0, None);
    }
    herd.age_days += dt;

    let feed_need = head as f32 * breed.feed_per_day * dt;

    // Pasture first: a herd walks toward the best grass within a short radius
    // instead of grazing one exhausted patch forever. The scan is deterministic
    // and reads the same planet biomass field the rest of the ecology uses; no
    // feed is created, the animals simply reach fresh growth. Movement is
    // bounded to a slow walk so a herd cannot teleport across the map.
    let current_bio = pasture_score(planet, herd.x, herd.y);
    let mut best = (herd.x, herd.y, current_bio);
    if current_bio < 2.4 {
        let (bx, by) = best_pasture_near(planet, herd.x, herd.y);
        let score = pasture_score(planet, bx, by);
        if score > current_bio + 0.05 {
            best = (bx, by, score);
        }
    }
    if best.2 > current_bio + 0.05 {
        let mut dx = best.0 - herd.x;
        if dx > GRID_W as f32 * 0.5 {
            dx -= GRID_W as f32;
        } else if dx < -(GRID_W as f32) * 0.5 {
            dx += GRID_W as f32;
        }
        let dy = best.1 - herd.y;
        let dist = (dx * dx + dy * dy).sqrt().max(1e-3);
        let step = (1.4 * dt).min(dist);
        let nx = (herd.x + dx / dist * step).rem_euclid(GRID_W as f32);
        let ny = (herd.y + dy / dist * step).clamp(6.0, (GRID_H - 7) as f32);
        if !planet.is_water_at(nx, ny) {
            herd.x = nx;
            herd.y = ny;
        }
    }

    let mut eaten = 0.0;
    let bite = (head as f32 * 0.020 * dt).max(0.0);
    for oy in -2..=2 {
        for ox in -2..=2 {
            let gx = (herd.x + ox as f32).rem_euclid(GRID_W as f32);
            let gy = (herd.y + oy as f32).clamp(0.0, (GRID_H - 1) as f32);
            eaten += planet.graze_at(gx, gy, bite / 25.0);
        }
    }
    let pasture_feed = (eaten * 6.0).min(feed_need);
    let deficit = (feed_need - pasture_feed).max(0.0);
    let stored = take_feed(barn, deficit);
    // The larder is a last resort. Take at most a tenth of what remains per
    // day, so a well-fed village can carry its herd through a poor pasture
    // season without eating the humans' entire reserve in one tick.
    let larder_feed = (deficit - stored)
        .max(0.0)
        .min(larder_available.max(0.0) * 0.10 * dt);
    let supplied = pasture_feed + stored + larder_feed;
    let satisfaction = if feed_need > 1e-4 {
        (supplied / feed_need).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let feed_used = supplied;

    if satisfaction < 0.98 {
        herd.hunger = (herd.hunger + (1.0 - satisfaction) * 0.55 * dt).clamp(0.0, 1.0);
    } else {
        herd.hunger = (herd.hunger - 0.06 * dt).max(0.0);
    }

    // Disease pressure rises with hunger and true crowding; hardiness resists
    // it. Crowding is quadratic around a herd-scale reference, not a raw
    // head/5000 term: ten cattle on open pasture are not a crowded feedlot,
    // and the old linear term gave every herd a death sentence within a year.
    let crowding = (head as f32 / 200.0).powi(2) * 0.0012;
    herd.disease = (herd.disease
        + dt * (0.00025 + herd.hunger * 0.0020 + crowding - breed.hardiness * 0.0006))
        .clamp(0.0, 1.0);
    let mut event = None;
    if herd.disease > 0.55 && rng.gen::<f32>() < 0.015 * dt {
        herd.health = (herd.health - 0.04).max(0.01);
        event = Some(AgriEventKind::Disease);
    }

    let health_target = (1.0 - herd.hunger * 0.55 - herd.disease * 0.45
        + breed.hardiness * 0.10)
        .clamp(0.02, 1.0);
    herd.health = (herd.health + (health_target - herd.health) * 0.035 * dt).clamp(0.01, 1.0);
    let condition = (herd.health * (1.0 - herd.hunger * 0.65)).clamp(0.0, 1.0);

    // Products are produced by adult animals only.
    if herd.adults > 0 {
        products.milk += herd.adults as f32 * breed.milk_per_day * condition * dt;
        products.wool += herd.adults as f32 * breed.wool_per_day * condition * dt;
        products.eggs += herd.adults as f32 * breed.egg_per_day * condition * dt;
    }

    // Births.
    if herd.hunger < 0.40 && herd.health > 0.58 && head < 240 {
        herd.birth_accum +=
            head as f32 * breed.birth_rate * herd.health * (1.0 - herd.hunger) * dt;
        let births = herd.birth_accum.floor() as u32;
        if births > 0 {
            herd.young += births;
            herd.birth_accum -= births as f32;
            event = Some(AgriEventKind::Birth);
        }
    }

    // Juveniles mature.
    if herd.young > 0 {
        herd.mature_accum += herd.young as f32 * dt / breed.mature_days.max(1.0);
        let mature = herd.mature_accum.floor() as u32;
        if mature > 0 {
            let m = mature.min(herd.young);
            herd.young -= m;
            herd.adults += m;
            herd.mature_accum -= m as f32;
        }
    }

    // Hunger and disease kill animals.
    let deaths = head as f32
        * dt
        * (herd.disease * 0.010 + (herd.hunger - 0.82).max(0.0) * 0.060);
    herd.death_accum += deaths;
    let dead = herd.death_accum.floor() as u32;
    if dead > 0 {
        let d_young = dead.min(herd.young);
        herd.young -= d_young;
        let d_adult = (dead - d_young).min(herd.adults);
        herd.adults -= d_adult;
        herd.death_accum -= (d_young + d_adult) as f32;
    }

    // Emergency slaughter keeps the herd from starving and feeds a hungry
    // village. Normal herds are only culled when they exceed barn capacity.
    let starving = tribe_food < population as f32 * 0.40;
    let over_capacity = head > 80;
    if (starving && head > 8) || over_capacity {
        let n = ((head as f32 * 0.05).ceil() as u32)
            .max(1)
            .min(herd.adults);
        if n > 0 {
            herd.adults -= n;
            products.meat += n as f32 * breed.meat_yield;
            products.hides += n as f32 * breed.hide_yield;
            event = Some(AgriEventKind::Slaughter);
        }
    }

    herd.last_products = products;
    (products, feed_used, larder_feed, event)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn input(farms: Vec<FarmSite>) -> TribeAgriInput {
        TribeAgriInput {
            tribe_id: 1,
            center_x: 40.0,
            center_y: 40.0,
            population: 20,
            era: 2,
            has_agriculture: true,
            farms,
            barns: 1,
            food_stock: 80.0,
        }
    }

    fn site(id: u32, x: f32, y: f32) -> FarmSite {
        FarmSite { id, x, y }
    }

    /// Create the field through a real sync step, then clear the automatic
    /// sowing so a test can control the crop and rotation directly.
    fn synced_field(
        agri: &mut Agriculture,
        planet: &mut Planet,
        tribe: &TribeAgriInput,
    ) -> u32 {
        agri.step(planet, 1.0, 0.01, std::slice::from_ref(tribe));
        let id = agri.fields[0].id;
        for f in &mut agri.fields {
            f.auto_plant = false;
            f.crop = None;
            f.stage = GrowthStage::Fallow;
            f.growth = 0.0;
            f.rest_days = 0.0;
            f.health = 1.0;
            f.yield_potential = 1.0;
        }
        id
    }

    fn step_days(
        agri: &mut Agriculture,
        planet: &mut Planet,
        days: u32,
        tribe: &TribeAgriInput,
    ) -> AgriReport {
        let mut report = AgriReport::default();
        for d in 0..days {
            let r = agri.step(
                planet,
                1.0,
                (d as f64 + 1.0) / 365.25,
                std::slice::from_ref(tribe),
            );
            report.events.extend(r.events);
            for o in r.outputs {
                if let Some(existing) = report
                    .outputs
                    .iter_mut()
                    .find(|e| e.tribe_id == o.tribe_id)
                {
                    existing.food += o.food;
                    existing.fibre += o.fibre;
                    existing.wool += o.wool;
                    existing.hides += o.hides;
                    existing.harvest += o.harvest;
                    existing.milk += o.milk;
                    existing.meat += o.meat;
                    existing.eggs += o.eggs;
                    existing.feed_used += o.feed_used;
                    existing.feed_from_larder += o.feed_from_larder;
                    existing.spoiled += o.spoiled;
                    existing.drought_loss += o.drought_loss;
                    existing.fields_harvested += o.fields_harvested;
                    existing.crop_failures += o.crop_failures;
                    existing.herd_heads = o.herd_heads;
                } else {
                    report.outputs.push(o);
                }
            }
        }
        report
    }

    #[test]
    fn crop_cycle_sows_grows_and_harvests() {
        let mut planet = Planet::flat_test();
        let mut agri = Agriculture::new(11);
        let tribe = input(vec![site(1, 40.0, 40.0)]);
        let fid = synced_field(&mut agri, &mut planet, &tribe);
        assert!(agri.plant_crop(fid, CropKind::Wheat));
        assert_eq!(agri.fields[0].stage, GrowthStage::Sown);

        let report = step_days(&mut agri, &mut planet, 160, &tribe);
        let field = &agri.fields[0];
        assert!(
            field.harvests >= 1,
            "field should have harvested at least once, stage {:?} growth {}",
            field.stage,
            field.growth
        );
        assert!(agri.stats.total_harvest > 10.0);
        assert!(report.outputs[0].food > 0.0);
    }

    #[test]
    fn soil_depletes_with_cropping_and_recovers_when_fallow() {
        let mut planet = Planet::flat_test();
        let mut agri = Agriculture::new(3);
        let tribe = input(vec![site(7, 30.0, 30.0)]);
        let fid = synced_field(&mut agri, &mut planet, &tribe);
        let initial_n = agri.fields[0].soil.nitrogen;
        let initial_quality = agri.fields[0].soil.quality();

        // Three wheat crops back-to-back.
        for _ in 0..3 {
            assert!(agri.plant_crop(fid, CropKind::Wheat));
            for d in 0..150 {
                agri.step(
                    &mut planet,
                    1.0,
                    (d as f64 + 1.0) / 365.25,
                    std::slice::from_ref(&tribe),
                );
                if agri.fields[0].harvests > 0 && !agri.fields[0].is_cropped() {
                    break;
                }
            }
            // Clear rest so the next manual planting is allowed.
            agri.fields[0].rest_days = 0.0;
            agri.fields[0].stage = GrowthStage::Fallow;
        }
        let depleted_n = agri.fields[0].soil.nitrogen;
        let depleted_quality = agri.fields[0].soil.quality();
        assert!(
            depleted_n < initial_n - 0.15,
            "nitrogen should be depleted: {} -> {} (harvests {})",
            initial_n,
            depleted_n,
            agri.fields[0].harvests
        );
        assert!(depleted_quality < initial_quality);

        // Fallow recovery, with legume residue.
        agri.fields[0].last_crop = Some(CropKind::Beans);
        agri.fields[0].stage = GrowthStage::Fallow;
        agri.fields[0].rest_days = 0.0;
        for d in 0..260 {
            agri.step(
                &mut planet,
                1.0,
                (d as f64 + 1.0) / 365.25,
                std::slice::from_ref(&tribe),
            );
        }
        let recovered_n = agri.fields[0].soil.nitrogen;
        assert!(
            recovered_n > depleted_n + 0.10,
            "fallow should recover nitrogen: {} -> {}",
            depleted_n,
            recovered_n
        );
        assert!(recovered_n <= 1.0);
    }

    #[test]
    fn drought_causes_crop_failure_and_reported_loss() {
        let mut planet = Planet::flat_test();
        // Desert-dry topsoil and no rain.
        for v in planet.soil_moisture.iter_mut() {
            *v = 0.0;
        }
        for v in planet.rainfall.iter_mut() {
            *v = 0.0;
        }
        let mut agri = Agriculture::new(5);
        let tribe = input(vec![site(2, 60.0, 60.0)]);
        let fid = synced_field(&mut agri, &mut planet, &tribe);
        agri.fields[0].moisture = 0.0;
        agri.fields[0].irrigation = 0.0;
        assert!(agri.plant_crop(fid, CropKind::Wheat));

        let report = step_days(&mut agri, &mut planet, 60, &tribe);
        assert!(agri.stats.crop_failures > 0);
        assert!(agri.stats.drought_loss > 0.0);
        assert!(report
            .events
            .iter()
            .any(|e| matches!(e.kind, AgriEventKind::CropFailed)));
    }

    #[test]
    fn livestock_produce_milk_eggs_wool_meat_and_hides() {
        let mut planet = Planet::flat_test();
        let mut agri = Agriculture::new(9);
        let tribe = input(vec![site(1, 40.0, 40.0)]);
        synced_field(&mut agri, &mut planet, &tribe);
        // Remove the auto-created herd so product totals are controlled.
        agri.herds.clear();
        let cattle = agri.add_herd(1, LivestockKind::Cattle, 10, 40.0, 40.0).unwrap();
        agri.add_herd(1, LivestockKind::Sheep, 10, 41.0, 40.0).unwrap();
        agri.add_herd(1, LivestockKind::Chicken, 20, 42.0, 40.0).unwrap();

        let report = step_days(&mut agri, &mut planet, 20, &tribe);
        let out = report.outputs[0];
        assert!(out.milk > 0.0, "cattle should give milk: {:?}", out);
        assert!(out.eggs > 0.0, "chickens should lay eggs: {:?}", out);
        assert!(out.wool > 0.0, "sheep should give wool: {:?}", out);
        assert!(out.food > 0.0);

        let heads_before = agri.total_heads();
        let products = agri.slaughter(cattle, 1);
        assert!(products.meat > 0.0);
        assert!(products.hides > 0.0);
        assert_eq!(agri.total_heads(), heads_before - 1);
        assert!(agri.stats.total_meat >= products.meat);
    }

    #[test]
    fn stored_grain_spoils_without_barns_and_food_chain_closes() {
        let mut planet = Planet::flat_test();
        let mut agri = Agriculture::new(13);
        let mut tribe = input(vec![site(1, 20.0, 20.0), site(2, 24.0, 20.0)]);
        tribe.population = 0; // keep grain in the barn so spoilage is visible
        tribe.food_stock = 0.0; // an empty larder makes the release observable
        tribe.barns = 0;
        synced_field(&mut agri, &mut planet, &tribe);
        let ids: Vec<u32> = agri.fields.iter().map(|f| f.id).collect();
        for id in ids {
            assert!(agri.plant_crop(id, CropKind::Wheat));
        }
        let report = step_days(&mut agri, &mut planet, 130, &tribe);
        assert!(agri.stats.total_harvest > 0.0);
        assert!(agri.stats.total_spoiled > 0.0, "open storage should spoil");
        assert!(report.outputs[0].food > 0.0);

        // With a populated village and cattle the chain is crop -> feed ->
        // milk/meat, and a real barn cuts spoilage.
        tribe.population = 30;
        tribe.barns = 3;
        tribe.has_agriculture = true;
        agri.add_herd(1, LivestockKind::Cattle, 6, 22.0, 22.0);
        let before = agri.stats.total_spoiled;
        let report = step_days(&mut agri, &mut planet, 30, &tribe);
        assert!(report.outputs[0].food > 0.0);
        assert!(agri.stats.total_milk + report.outputs[0].milk > 0.0);
        let spoilage_since = agri.stats.total_spoiled - before;
        assert!(spoilage_since < 10.0, "barns should limit spoilage");
    }

    #[test]
    fn grain_reserve_feeds_a_herd_when_pasture_is_gone() {
        let mut planet = Planet::flat_test();
        planet.biomass.fill(0.0);
        planet.soil_moisture.fill(0.0);
        let mut agri = Agriculture::new(17);
        let tribe = input(Vec::new());
        // Create the barn through the real sync path, then stock it with grain.
        agri.step(&mut planet, 1.0, 0.01, std::slice::from_ref(&tribe));
        agri.herds.clear();
        agri.add_herd(1, LivestockKind::Cattle, 8, 40.0, 40.0)
            .expect("cattle breed");
        if let Some(barn) = agri.barns.get_mut(&1) {
            barn.grain = 220.0;
            barn.feed = 0.0;
        }

        let report = step_days(&mut agri, &mut planet, 90, &tribe);
        let herd = &agri.herds[0];
        let grain_left = agri.barns.get(&1).map(|b| b.grain).unwrap_or(0.0);
        assert!(
            grain_left < 200.0,
            "stored grain must be consumed as feed when pasture is bare (left {grain_left:.1})"
        );
        assert!(
            herd.head() >= 8,
            "a fed herd must not lose animals on bare pasture: {} -> {}",
            8,
            herd.head()
        );
        assert!(
            herd.hunger < 0.5,
            "a grain-fed herd should not starve (hunger {:.2})",
            herd.hunger
        );
        assert!(
            herd.disease < 0.25,
            "open pasture and feed should keep disease low, got {:.2}",
            herd.disease
        );
        assert!(report.outputs[0].feed_used > 0.0);
    }

    #[test]
    fn larder_feed_keeps_a_herd_alive_when_the_barn_is_empty() {
        let mut planet = Planet::flat_test();
        planet.biomass.fill(0.0);
        planet.soil_moisture.fill(0.0);
        let mut agri = Agriculture::new(19);
        let mut tribe = input(Vec::new());
        tribe.food_stock = 500.0;
        agri.step(&mut planet, 1.0, 0.01, std::slice::from_ref(&tribe));
        agri.herds.clear();
        agri.add_herd(1, LivestockKind::Cattle, 8, 40.0, 40.0)
            .expect("cattle breed");
        if let Some(barn) = agri.barns.get_mut(&1) {
            barn.grain = 0.0;
            barn.feed = 0.0;
        }

        let report = step_days(&mut agri, &mut planet, 30, &tribe);
        let herd = &agri.herds[0];
        assert!(
            herd.head() >= 8,
            "a herd fed from the larder must not lose animals: {}",
            herd.head()
        );
        assert!(
            report.outputs[0].feed_from_larder > 0.0,
            "the empty barn should have drawn from the tribe larder"
        );
        assert!(
            herd.hunger < 0.5,
            "larder-fed herd is still hungry ({:.2})",
            herd.hunger
        );
    }

    #[test]
    fn large_agriculture_stays_fast() {
        let mut planet = Planet::flat_test();
        let mut agri = Agriculture::new(21);
        let farms: Vec<FarmSite> = (0..100)
            .map(|i| site(i + 1, 10.0 + (i % 20) as f32 * 2.0, 10.0 + (i / 20) as f32 * 2.0))
            .collect();
        let mut tribe = input(farms);
        tribe.population = 400;
        tribe.barns = 6;
        agri.step(&mut planet, 1.0, 0.01, std::slice::from_ref(&tribe));
        for kind in [
            LivestockKind::Cattle,
            LivestockKind::Sheep,
            LivestockKind::Goat,
            LivestockKind::Pig,
            LivestockKind::Chicken,
        ] {
            agri.add_herd(1, kind, 40, 20.0, 20.0);
        }
        let start = Instant::now();
        let report = step_days(&mut agri, &mut planet, 365, &tribe);
        let elapsed = start.elapsed();
        assert!(
            elapsed.as_secs_f32() < 5.0,
            "365 days with 100 fields took {:?}",
            elapsed
        );
        assert!(agri.stats.total_harvest > 100.0);
        assert!(report.outputs[0].food > 0.0);
        assert!(agri.fields.iter().all(|f| f.soil.nitrogen.is_finite()));
    }
}
