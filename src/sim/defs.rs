//! Data-driven content definitions.
//!
//! All long-lived content tables (goods, recipes, buildings, technologies,
//! crops, animals and biomes) live in `assets/data/*.json`. The files are
//! embedded into the binary so a release build is self-contained, but the
//! loader also prefers a mutable directory at runtime when one is present.
//!
//! Design rules:
//! * ids are deterministic: they are the zero-based position of an entry in
//!   its source file. Reordering a file changes ids, so append instead.
//! * every cross reference is validated while loading. A broken content pack
//!   therefore fails with a precise error instead of silently falling back.
//! * the registries are immutable after construction and shared through a
//!   [`OnceLock`]. Lookups by key are cheap integer map lookups.

use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const GOODS_FILE: &str = "goods.json";
pub const RECIPES_FILE: &str = "recipes.json";
pub const BUILDINGS_FILE: &str = "buildings.json";
pub const TECH_FILE: &str = "tech.json";
pub const CROPS_FILE: &str = "crops.json";
pub const ANIMALS_FILE: &str = "animals.json";
pub const BIOMES_FILE: &str = "biomes.json";

pub const EMBEDDED_GOODS: &str = include_str!("../../assets/data/goods.json");
pub const EMBEDDED_RECIPES: &str = include_str!("../../assets/data/recipes.json");
pub const EMBEDDED_BUILDINGS: &str = include_str!("../../assets/data/buildings.json");
pub const EMBEDDED_TECH: &str = include_str!("../../assets/data/tech.json");
pub const EMBEDDED_CROPS: &str = include_str!("../../assets/data/crops.json");
pub const EMBEDDED_ANIMALS: &str = include_str!("../../assets/data/animals.json");
pub const EMBEDDED_BIOMES: &str = include_str!("../../assets/data/biomes.json");

/// Engine keys that the simulation itself depends on. Content packs may add
/// entries, but these keys must exist.
pub const REQUIRED_GOODS: [&str; 5] = ["food", "wood", "ore", "goods", "tools"];
pub const REQUIRED_RECIPES: [&str; 5] = [
    "grow_food",
    "cut_wood",
    "mine_ore",
    "craft_goods",
    "make_tools",
];
pub const REQUIRED_BUILDINGS: [&str; 11] = [
    "hearth",
    "hut",
    "house",
    "estate",
    "farm_plot",
    "clinic",
    "academy",
    "workshop",
    "lab",
    "market",
    "launchpad",
];
pub const REQUIRED_TECH: [&str; 14] = [
    "fire",
    "flint_tools",
    "shelter_craft",
    "agriculture",
    "herbalism",
    "masonry",
    "smelting",
    "writing",
    "architecture",
    "engineering",
    "electricity",
    "computing",
    "chemistry",
    "rocketry",
];

/// The order must match [`crate::sim::planet::Biome`], whose dense enum
/// discriminants are used as indices into this table.
pub const REQUIRED_BIOMES: [&str; 11] = [
    "deep_ocean",
    "shallow_water",
    "beach",
    "desert",
    "savanna",
    "grassland",
    "forest",
    "taiga",
    "tundra",
    "mountain",
    "snow_peak",
];

pub const VALID_RARITIES: [&str; 4] = ["common", "uncommon", "rare", "legendary"];
pub const VALID_GOOD_CLASSES: [&str; 4] = ["food", "raw_material", "manufactured", "capital"];
pub const VALID_DIETS: [&str; 5] = ["herbivore", "carnivore", "omnivore", "aquatic", "aerial"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidationError {
    pub file: &'static str,
    pub key: String,
    pub message: String,
}

impl ValidationError {
    pub fn new(file: &'static str, key: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            file,
            key: key.into(),
            message: message.into(),
        }
    }
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.key.is_empty() {
            write!(f, "{}: {}", self.file, self.message)
        } else {
            write!(f, "{} [{}]: {}", self.file, self.key, self.message)
        }
    }
}

impl std::error::Error for ValidationError {}

/// A tiny immutable registry. `id` is the index in `entries`, and keys are
/// unique. Both properties are enforced by [`Registry::new`].
#[derive(Clone, Debug)]
pub struct Registry<T> {
    entries: Vec<T>,
    by_key: BTreeMap<String, usize>,
}

pub trait RegistryEntry {
    fn key(&self) -> &str;
    fn id(&self) -> u16;
}

impl<T: RegistryEntry> Registry<T> {
    fn new(file: &'static str, entries: Vec<T>, errors: &mut Vec<ValidationError>) -> Self {
        let mut by_key = BTreeMap::new();
        for (idx, entry) in entries.iter().enumerate() {
            if entry.id() as usize != idx {
                errors.push(ValidationError::new(
                    file,
                    entry.key(),
                    format!(
                        "id {} is not its deterministic position {}",
                        entry.id(),
                        idx
                    ),
                ));
            }
            if entry.key().trim().is_empty() {
                errors.push(ValidationError::new(
                    file,
                    "",
                    format!("entry {idx} has an empty key"),
                ));
            }
            if let Some(previous) = by_key.insert(entry.key().to_string(), idx) {
                errors.push(ValidationError::new(
                    file,
                    entry.key(),
                    format!("duplicate key (entries {previous} and {idx})"),
                ));
            }
        }
        Self { entries, by_key }
    }

    pub fn entries(&self) -> &[T] {
        &self.entries
    }

    pub fn get(&self, key: &str) -> Option<&T> {
        self.by_key.get(key).map(|idx| &self.entries[*idx])
    }

    pub fn by_id(&self, id: u16) -> Option<&T> {
        self.entries.get(id as usize)
    }

    pub fn id_of(&self, key: &str) -> Option<u16> {
        self.by_key.get(key).map(|idx| *idx as u16)
    }

    pub fn contains(&self, key: &str) -> bool {
        self.by_key.contains_key(key)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(RegistryEntry::key)
    }
}

// ---------------------------------------------------------------------------
// Public definitions
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct GoodDef {
    pub id: u16,
    pub key: String,
    pub name: String,
    pub class: String,
    pub base_price: f32,
    pub perishable: bool,
    pub rarity: String,
}

#[derive(Clone, Debug)]
pub struct RecipeInputDef {
    pub good: String,
    pub qty: f32,
}

#[derive(Clone, Debug)]
pub struct RecipeDef {
    pub id: u16,
    pub key: String,
    pub name: String,
    pub output: String,
    pub output_qty: f32,
    pub inputs: Vec<RecipeInputDef>,
    pub labor_days: f32,
}

#[derive(Clone, Debug)]
pub struct BuildingDef {
    pub id: u16,
    pub key: String,
    pub name: String,
    pub category: String,
    pub cost: f32,
    pub build_days: f32,
    pub footprint: f32,
    pub home_capacity: u32,
    pub workplace_capacity: u32,
    pub upgrade_to: Option<String>,
    pub upgrade_cost: f32,
    pub tech: Option<String>,
}

#[derive(Clone, Debug)]
pub struct TechDef {
    pub id: u16,
    pub key: String,
    pub name: String,
    pub era: u8,
    pub prerequisites: Vec<String>,
    pub cost: f32,
}

#[derive(Clone, Debug)]
pub struct CropDef {
    pub id: u16,
    pub key: String,
    pub name: String,
    pub biomes: Vec<String>,
    pub good: String,
    pub rarity: String,
    pub growth_days: f32,
    pub yield_per_day: f32,
    pub water_need: f32,
}

#[derive(Clone, Debug)]
pub struct AnimalDef {
    pub id: u16,
    pub key: String,
    pub name: String,
    pub biomes: Vec<String>,
    pub diet: String,
    pub domesticable: bool,
    pub good: Option<String>,
    pub rarity: String,
    pub yield_per_day: f32,
}

#[derive(Clone, Debug)]
pub struct BiomeDef {
    pub id: u16,
    pub key: String,
    pub name: String,
    pub carrying_capacity: f32,
    pub color: [u8; 3],
    pub water: bool,
}

macro_rules! impl_entry {
    ($ty:ty) => {
        impl RegistryEntry for $ty {
            fn key(&self) -> &str {
                &self.key
            }
            fn id(&self) -> u16 {
                self.id
            }
        }
    };
}
impl_entry!(GoodDef);
impl_entry!(RecipeDef);
impl_entry!(BuildingDef);
impl_entry!(TechDef);
impl_entry!(CropDef);
impl_entry!(AnimalDef);
impl_entry!(BiomeDef);

/// The complete, immutable content database.
#[derive(Clone, Debug)]
pub struct ContentDb {
    pub goods: Registry<GoodDef>,
    pub recipes: Registry<RecipeDef>,
    pub buildings: Registry<BuildingDef>,
    pub tech: Registry<TechDef>,
    pub crops: Registry<CropDef>,
    pub animals: Registry<AnimalDef>,
    pub biomes: Registry<BiomeDef>,
}

/// Raw JSON sources. Tests and mods use this to validate arbitrary packs.
#[derive(Clone, Copy, Debug)]
pub struct DataSources<'a> {
    pub goods: &'a str,
    pub recipes: &'a str,
    pub buildings: &'a str,
    pub tech: &'a str,
    pub crops: &'a str,
    pub animals: &'a str,
    pub biomes: &'a str,
}

pub const EMBEDDED_SOURCES: DataSources<'static> = DataSources {
    goods: EMBEDDED_GOODS,
    recipes: EMBEDDED_RECIPES,
    buildings: EMBEDDED_BUILDINGS,
    tech: EMBEDDED_TECH,
    crops: EMBEDDED_CROPS,
    animals: EMBEDDED_ANIMALS,
    biomes: EMBEDDED_BIOMES,
};

// ---------------------------------------------------------------------------
// Raw serde shapes
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGood {
    key: String,
    name: String,
    class: String,
    base_price: f32,
    perishable: bool,
    rarity: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRecipeInput {
    good: String,
    qty: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRecipe {
    key: String,
    name: String,
    output: String,
    output_qty: f32,
    #[serde(default)]
    inputs: Vec<RawRecipeInput>,
    labor_days: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBuilding {
    key: String,
    name: String,
    category: String,
    cost: f32,
    build_days: f32,
    footprint: f32,
    #[serde(default)]
    home_capacity: u32,
    #[serde(default)]
    workplace_capacity: u32,
    #[serde(default)]
    upgrade_to: Option<String>,
    #[serde(default)]
    upgrade_cost: f32,
    #[serde(default)]
    tech: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTech {
    key: String,
    name: String,
    era: u8,
    #[serde(default)]
    prerequisites: Vec<String>,
    cost: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCrop {
    key: String,
    name: String,
    biomes: Vec<String>,
    good: String,
    rarity: String,
    growth_days: f32,
    yield_per_day: f32,
    water_need: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawAnimal {
    key: String,
    name: String,
    biomes: Vec<String>,
    diet: String,
    domesticable: bool,
    #[serde(default)]
    good: Option<String>,
    rarity: String,
    yield_per_day: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBiome {
    key: String,
    name: String,
    carrying_capacity: f32,
    color: [u8; 3],
    water: bool,
}

fn parse_file<T: for<'de> Deserialize<'de>>(
    file: &'static str,
    source: &str,
    errors: &mut Vec<ValidationError>,
) -> Vec<T> {
    match serde_json::from_str(source) {
        Ok(value) => value,
        Err(err) => {
            errors.push(ValidationError::new(
                file,
                "",
                format!("invalid JSON: {err}"),
            ));
            Vec::new()
        }
    }
}

fn finite_in_range(
    file: &'static str,
    key: &str,
    field: &str,
    value: f32,
    min: f32,
    max: f32,
    errors: &mut Vec<ValidationError>,
) {
    if !value.is_finite() || value < min || value > max {
        errors.push(ValidationError::new(
            file,
            key,
            format!("{field}={value} is not finite or outside [{min}, {max}]"),
        ));
    }
}

fn require_key(
    file: &'static str,
    key: &str,
    registry: &Registry<impl RegistryEntry>,
    expected: &str,
    errors: &mut Vec<ValidationError>,
) {
    if !registry.contains(expected) {
        errors.push(ValidationError::new(
            file,
            key,
            format!("missing required reference '{expected}'"),
        ));
    }
}

fn require_all(
    file: &'static str,
    registry: &Registry<impl RegistryEntry>,
    required: &[&str],
    errors: &mut Vec<ValidationError>,
) {
    for key in required {
        if !registry.contains(key) {
            errors.push(ValidationError::new(
                file,
                "",
                format!("required engine entry '{key}' is missing"),
            ));
        }
    }
}

impl ContentDb {
    /// Validate and construct a database from in-memory sources.
    pub fn load_sources(sources: DataSources<'_>) -> Result<Self, Vec<ValidationError>> {
        let mut errors = Vec::new();

        let goods = parse_file::<RawGood>(GOODS_FILE, sources.goods, &mut errors)
            .into_iter()
            .enumerate()
            .map(|(id, raw)| GoodDef {
                id: id as u16,
                key: raw.key,
                name: raw.name,
                class: raw.class,
                base_price: raw.base_price,
                perishable: raw.perishable,
                rarity: raw.rarity,
            })
            .collect();
        let goods = Registry::new(GOODS_FILE, goods, &mut errors);

        let recipes = parse_file::<RawRecipe>(RECIPES_FILE, sources.recipes, &mut errors)
            .into_iter()
            .enumerate()
            .map(|(id, raw)| RecipeDef {
                id: id as u16,
                key: raw.key,
                name: raw.name,
                output: raw.output,
                output_qty: raw.output_qty,
                inputs: raw
                    .inputs
                    .into_iter()
                    .map(|input| RecipeInputDef {
                        good: input.good,
                        qty: input.qty,
                    })
                    .collect(),
                labor_days: raw.labor_days,
            })
            .collect();
        let recipes = Registry::new(RECIPES_FILE, recipes, &mut errors);

        let buildings = parse_file::<RawBuilding>(BUILDINGS_FILE, sources.buildings, &mut errors)
            .into_iter()
            .enumerate()
            .map(|(id, raw)| BuildingDef {
                id: id as u16,
                key: raw.key,
                name: raw.name,
                category: raw.category,
                cost: raw.cost,
                build_days: raw.build_days,
                footprint: raw.footprint,
                home_capacity: raw.home_capacity,
                workplace_capacity: raw.workplace_capacity,
                upgrade_to: raw.upgrade_to,
                upgrade_cost: raw.upgrade_cost,
                tech: raw.tech,
            })
            .collect();
        let buildings = Registry::new(BUILDINGS_FILE, buildings, &mut errors);

        let tech = parse_file::<RawTech>(TECH_FILE, sources.tech, &mut errors)
            .into_iter()
            .enumerate()
            .map(|(id, raw)| TechDef {
                id: id as u16,
                key: raw.key,
                name: raw.name,
                era: raw.era,
                prerequisites: raw.prerequisites,
                cost: raw.cost,
            })
            .collect();
        let tech = Registry::new(TECH_FILE, tech, &mut errors);

        let crops = parse_file::<RawCrop>(CROPS_FILE, sources.crops, &mut errors)
            .into_iter()
            .enumerate()
            .map(|(id, raw)| CropDef {
                id: id as u16,
                key: raw.key,
                name: raw.name,
                biomes: raw.biomes,
                good: raw.good,
                rarity: raw.rarity,
                growth_days: raw.growth_days,
                yield_per_day: raw.yield_per_day,
                water_need: raw.water_need,
            })
            .collect();
        let crops = Registry::new(CROPS_FILE, crops, &mut errors);

        let animals = parse_file::<RawAnimal>(ANIMALS_FILE, sources.animals, &mut errors)
            .into_iter()
            .enumerate()
            .map(|(id, raw)| AnimalDef {
                id: id as u16,
                key: raw.key,
                name: raw.name,
                biomes: raw.biomes,
                diet: raw.diet,
                domesticable: raw.domesticable,
                good: raw.good,
                rarity: raw.rarity,
                yield_per_day: raw.yield_per_day,
            })
            .collect();
        let animals = Registry::new(ANIMALS_FILE, animals, &mut errors);

        let biomes = parse_file::<RawBiome>(BIOMES_FILE, sources.biomes, &mut errors)
            .into_iter()
            .enumerate()
            .map(|(id, raw)| BiomeDef {
                id: id as u16,
                key: raw.key,
                name: raw.name,
                carrying_capacity: raw.carrying_capacity,
                color: raw.color,
                water: raw.water,
            })
            .collect();
        let biomes = Registry::new(BIOMES_FILE, biomes, &mut errors);

        let db = Self {
            goods,
            recipes,
            buildings,
            tech,
            crops,
            animals,
            biomes,
        };
        db.validate(&mut errors);
        if errors.is_empty() {
            Ok(db)
        } else {
            Err(errors)
        }
    }

    fn validate(&self, errors: &mut Vec<ValidationError>) {
        require_all(GOODS_FILE, &self.goods, &REQUIRED_GOODS, errors);
        require_all(RECIPES_FILE, &self.recipes, &REQUIRED_RECIPES, errors);
        require_all(BUILDINGS_FILE, &self.buildings, &REQUIRED_BUILDINGS, errors);
        require_all(TECH_FILE, &self.tech, &REQUIRED_TECH, errors);

        // Goods ------------------------------------------------------------
        for good in self.goods.entries() {
            finite_in_range(
                GOODS_FILE,
                &good.key,
                "base_price",
                good.base_price,
                0.0,
                f32::MAX,
                errors,
            );
            if !VALID_GOOD_CLASSES.contains(&good.class.as_str()) {
                errors.push(ValidationError::new(
                    GOODS_FILE,
                    &good.key,
                    format!("unknown class '{}'", good.class),
                ));
            }
            if !VALID_RARITIES.contains(&good.rarity.as_str()) {
                errors.push(ValidationError::new(
                    GOODS_FILE,
                    &good.key,
                    format!("unknown rarity '{}'", good.rarity),
                ));
            }
        }

        // Recipes ----------------------------------------------------------
        let mut produced_by: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (idx, recipe) in self.recipes.entries().iter().enumerate() {
            require_key(
                RECIPES_FILE,
                &recipe.key,
                &self.goods,
                &recipe.output,
                errors,
            );
            finite_in_range(
                RECIPES_FILE,
                &recipe.key,
                "output_qty",
                recipe.output_qty,
                0.0,
                f32::MAX,
                errors,
            );
            finite_in_range(
                RECIPES_FILE,
                &recipe.key,
                "labor_days",
                recipe.labor_days,
                f32::MIN_POSITIVE,
                f32::MAX,
                errors,
            );
            let mut seen = BTreeSet::new();
            for input in &recipe.inputs {
                require_key(RECIPES_FILE, &recipe.key, &self.goods, &input.good, errors);
                if !seen.insert(input.good.as_str()) {
                    errors.push(ValidationError::new(
                        RECIPES_FILE,
                        &recipe.key,
                        format!("duplicate input '{}'", input.good),
                    ));
                }
                finite_in_range(
                    RECIPES_FILE,
                    &recipe.key,
                    "input.qty",
                    input.qty,
                    f32::MIN_POSITIVE,
                    f32::MAX,
                    errors,
                );
            }
            produced_by
                .entry(recipe.output.as_str())
                .or_default()
                .push(idx);
        }
        detect_recipe_cycles(self, &produced_by, errors);

        // Buildings --------------------------------------------------------
        for building in self.buildings.entries() {
            finite_in_range(
                BUILDINGS_FILE,
                &building.key,
                "cost",
                building.cost,
                0.0,
                f32::MAX,
                errors,
            );
            finite_in_range(
                BUILDINGS_FILE,
                &building.key,
                "build_days",
                building.build_days,
                f32::MIN_POSITIVE,
                f32::MAX,
                errors,
            );
            finite_in_range(
                BUILDINGS_FILE,
                &building.key,
                "footprint",
                building.footprint,
                f32::MIN_POSITIVE,
                f32::MAX,
                errors,
            );
            if let Some(next) = &building.upgrade_to {
                if !self.buildings.contains(next) {
                    errors.push(ValidationError::new(
                        BUILDINGS_FILE,
                        &building.key,
                        format!("upgrade target '{next}' does not exist"),
                    ));
                }
                if next == &building.key {
                    errors.push(ValidationError::new(
                        BUILDINGS_FILE,
                        &building.key,
                        "building cannot upgrade to itself",
                    ));
                }
                finite_in_range(
                    BUILDINGS_FILE,
                    &building.key,
                    "upgrade_cost",
                    building.upgrade_cost,
                    f32::MIN_POSITIVE,
                    f32::MAX,
                    errors,
                );
            } else if building.upgrade_cost != 0.0 {
                errors.push(ValidationError::new(
                    BUILDINGS_FILE,
                    &building.key,
                    "upgrade_cost is set but upgrade_to is null",
                ));
            }
            if let Some(tech) = &building.tech {
                if !self.tech.contains(tech) {
                    errors.push(ValidationError::new(
                        BUILDINGS_FILE,
                        &building.key,
                        format!("unknown tech '{tech}'"),
                    ));
                }
            }
        }
        detect_building_cycles(self, errors);

        // Tech -------------------------------------------------------------
        for tech in self.tech.entries() {
            finite_in_range(
                TECH_FILE,
                &tech.key,
                "cost",
                tech.cost,
                0.0,
                f32::MAX,
                errors,
            );
            if tech.era > 7 {
                errors.push(ValidationError::new(
                    TECH_FILE,
                    &tech.key,
                    format!("era {} is outside 0..=7", tech.era),
                ));
            }
            let mut seen = BTreeSet::new();
            for prerequisite in &tech.prerequisites {
                if !self.tech.contains(prerequisite) {
                    errors.push(ValidationError::new(
                        TECH_FILE,
                        &tech.key,
                        format!("unknown prerequisite '{prerequisite}'"),
                    ));
                }
                if !seen.insert(prerequisite.as_str()) {
                    errors.push(ValidationError::new(
                        TECH_FILE,
                        &tech.key,
                        format!("duplicate prerequisite '{prerequisite}'"),
                    ));
                }
            }
        }
        detect_tech_cycles(self, errors);

        // Crops and animals ------------------------------------------------
        for crop in self.crops.entries() {
            require_key(CROPS_FILE, &crop.key, &self.goods, &crop.good, errors);
            if !VALID_RARITIES.contains(&crop.rarity.as_str()) {
                errors.push(ValidationError::new(
                    CROPS_FILE,
                    &crop.key,
                    format!("unknown rarity '{}'", crop.rarity),
                ));
            }
            finite_in_range(
                CROPS_FILE,
                &crop.key,
                "growth_days",
                crop.growth_days,
                f32::MIN_POSITIVE,
                f32::MAX,
                errors,
            );
            finite_in_range(
                CROPS_FILE,
                &crop.key,
                "yield_per_day",
                crop.yield_per_day,
                f32::MIN_POSITIVE,
                f32::MAX,
                errors,
            );
            finite_in_range(
                CROPS_FILE,
                &crop.key,
                "water_need",
                crop.water_need,
                0.0,
                1.0,
                errors,
            );
            validate_biome_refs(CROPS_FILE, &crop.key, &crop.biomes, self, errors);
        }
        for animal in self.animals.entries() {
            if let Some(good) = &animal.good {
                require_key(ANIMALS_FILE, &animal.key, &self.goods, good, errors);
            }
            if !VALID_DIETS.contains(&animal.diet.as_str()) {
                errors.push(ValidationError::new(
                    ANIMALS_FILE,
                    &animal.key,
                    format!("unknown diet '{}'", animal.diet),
                ));
            }
            if !VALID_RARITIES.contains(&animal.rarity.as_str()) {
                errors.push(ValidationError::new(
                    ANIMALS_FILE,
                    &animal.key,
                    format!("unknown rarity '{}'", animal.rarity),
                ));
            }
            finite_in_range(
                ANIMALS_FILE,
                &animal.key,
                "yield_per_day",
                animal.yield_per_day,
                0.0,
                f32::MAX,
                errors,
            );
            validate_biome_refs(ANIMALS_FILE, &animal.key, &animal.biomes, self, errors);
        }

        // Biomes -----------------------------------------------------------
        if self.biomes.len() < REQUIRED_BIOMES.len() {
            errors.push(ValidationError::new(
                BIOMES_FILE,
                "",
                format!(
                    "expected at least {} biomes, found {}",
                    REQUIRED_BIOMES.len(),
                    self.biomes.len()
                ),
            ));
        }
        for (idx, expected) in REQUIRED_BIOMES.iter().enumerate() {
            match self.biomes.entries().get(idx) {
                Some(biome) if biome.key == *expected => {}
                Some(biome) => errors.push(ValidationError::new(
                    BIOMES_FILE,
                    &biome.key,
                    format!("biome at position {idx} must be '{expected}'"),
                )),
                None => errors.push(ValidationError::new(
                    BIOMES_FILE,
                    "",
                    format!("missing required biome '{expected}' at position {idx}"),
                )),
            }
        }
        for biome in self.biomes.entries() {
            finite_in_range(
                BIOMES_FILE,
                &biome.key,
                "carrying_capacity",
                biome.carrying_capacity,
                0.0,
                1.0,
                errors,
            );
            if biome.name.trim().is_empty() {
                errors.push(ValidationError::new(
                    BIOMES_FILE,
                    &biome.key,
                    "name is empty",
                ));
            }
        }
    }

    pub fn load_embedded() -> Result<Self, Vec<ValidationError>> {
        Self::load_sources(EMBEDDED_SOURCES)
    }

    /// Load from a directory. All seven files must be present; otherwise the
    /// embedded pack is used instead by [`load`].
    pub fn load_from_dir(dir: &Path) -> Result<Self, Vec<ValidationError>> {
        let mut errors = Vec::new();
        let mut read = |file: &'static str| -> String {
            let path = dir.join(file);
            match std::fs::read_to_string(&path) {
                Ok(text) => text,
                Err(err) => {
                    errors.push(ValidationError::new(
                        file,
                        "",
                        format!("cannot read {}: {err}", path.display()),
                    ));
                    String::new()
                }
            }
        };
        let goods = read(GOODS_FILE);
        let recipes = read(RECIPES_FILE);
        let buildings = read(BUILDINGS_FILE);
        let tech = read(TECH_FILE);
        let crops = read(CROPS_FILE);
        let animals = read(ANIMALS_FILE);
        let biomes = read(BIOMES_FILE);
        if !errors.is_empty() {
            return Err(errors);
        }
        Self::load_sources(DataSources {
            goods: &goods,
            recipes: &recipes,
            buildings: &buildings,
            tech: &tech,
            crops: &crops,
            animals: &animals,
            biomes: &biomes,
        })
    }

    /// Best-effort runtime load: an explicit `GENESIS_DATA_DIR`, then
    /// `assets/data` relative to the working directory, then the pack next to
    /// the executable. Falls back to the embedded pack.
    pub fn load() -> Result<Self, Vec<ValidationError>> {
        if let Ok(dir) = std::env::var("GENESIS_DATA_DIR") {
            return Self::load_from_dir(Path::new(&dir));
        }
        let mut candidates: Vec<PathBuf> = vec![PathBuf::from("assets/data")];
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                candidates.push(parent.join("assets/data"));
            }
        }
        for dir in candidates {
            if dir.join(GOODS_FILE).is_file() {
                return Self::load_from_dir(&dir);
            }
        }
        Self::load_embedded()
    }

    pub fn biome(&self, ordinal: usize) -> Option<&BiomeDef> {
        self.biomes.entries().get(ordinal)
    }
}

fn validate_biome_refs(
    file: &'static str,
    key: &str,
    biomes: &[String],
    db: &ContentDb,
    errors: &mut Vec<ValidationError>,
) {
    if biomes.is_empty() {
        errors.push(ValidationError::new(file, key, "no biomes listed"));
    }
    let mut seen = BTreeSet::new();
    for biome in biomes {
        if !db.biomes.contains(biome) {
            errors.push(ValidationError::new(
                file,
                key,
                format!("unknown biome '{biome}'"),
            ));
        }
        if !seen.insert(biome.as_str()) {
            errors.push(ValidationError::new(
                file,
                key,
                format!("duplicate biome '{biome}'"),
            ));
        }
    }
}

fn detect_recipe_cycles(
    db: &ContentDb,
    produced_by: &BTreeMap<&str, Vec<usize>>,
    errors: &mut Vec<ValidationError>,
) {
    let mut state = vec![0u8; db.recipes.len()];
    fn visit(
        idx: usize,
        db: &ContentDb,
        produced_by: &BTreeMap<&str, Vec<usize>>,
        state: &mut [u8],
    ) -> bool {
        match state[idx] {
            1 => return true,
            2 => return false,
            _ => {}
        }
        state[idx] = 1;
        for input in &db.recipes.entries()[idx].inputs {
            if let Some(producers) = produced_by.get(input.good.as_str()) {
                for producer in producers {
                    if state[*producer] == 1 || visit(*producer, db, produced_by, state) {
                        state[idx] = 2;
                        return true;
                    }
                }
            }
        }
        state[idx] = 2;
        false
    }

    for idx in 0..db.recipes.len() {
        if visit(idx, db, produced_by, &mut state) {
            let key = db.recipes.entries()[idx].key.clone();
            errors.push(ValidationError::new(
                RECIPES_FILE,
                key,
                "recipe dependency cycle",
            ));
        }
    }
}

fn detect_tech_cycles(db: &ContentDb, errors: &mut Vec<ValidationError>) {
    fn visit(key: &str, db: &ContentDb, state: &mut BTreeMap<String, u8>) -> bool {
        match state.get(key).copied().unwrap_or(0) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        state.insert(key.to_string(), 1);
        if let Some(tech) = db.tech.get(key) {
            for prerequisite in &tech.prerequisites {
                if visit(prerequisite, db, state) {
                    return true;
                }
            }
        }
        state.insert(key.to_string(), 2);
        false
    }
    let mut state = BTreeMap::new();
    for tech in db.tech.entries() {
        if visit(&tech.key, db, &mut state) {
            errors.push(ValidationError::new(
                TECH_FILE,
                &tech.key,
                "technology prerequisite cycle",
            ));
        }
    }
}

fn detect_building_cycles(db: &ContentDb, errors: &mut Vec<ValidationError>) {
    for start in db.buildings.entries() {
        let mut seen = BTreeSet::new();
        let mut current = start.upgrade_to.as_deref();
        let mut cycle = false;
        while let Some(key) = current {
            if key == start.key {
                cycle = true;
                break;
            }
            if !seen.insert(key.to_string()) {
                cycle = true;
                break;
            }
            current = db
                .buildings
                .get(key)
                .and_then(|building| building.upgrade_to.as_deref());
        }
        if cycle {
            errors.push(ValidationError::new(
                BUILDINGS_FILE,
                &start.key,
                "building upgrade cycle",
            ));
        }
    }
}

static CONTENT: OnceLock<ContentDb> = OnceLock::new();

/// The process-wide content database. Invalid content panics at first use; the
/// validation tests catch this before release.
pub fn content() -> &'static ContentDb {
    CONTENT.get_or_init(|| {
        ContentDb::load().unwrap_or_else(|errors| {
            let details = errors
                .iter()
                .map(|error| error.to_string())
                .collect::<Vec<_>>()
                .join("\n  ");
            panic!("invalid game content:\n  {details}");
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sources_with(file: &'static str, needle: &str, replacement: &str) -> DataSources<'static> {
        fn replace<'a>(source: &'a str, needle: &str, replacement: &str) -> String {
            // Fixtures are written with LF; checkouts on Windows may hand us
            // CRLF. Normalize so the assertions are line-ending independent.
            let source = source.replace("\r\n", "\n");
            assert!(
                source.contains(needle),
                "fixture does not contain {needle:?}"
            );
            source.replacen(needle, replacement, 1)
        }
        let mut sources = EMBEDDED_SOURCES;
        match file {
            GOODS_FILE => {
                sources.goods =
                    Box::leak(replace(sources.goods, needle, replacement).into_boxed_str())
            }
            RECIPES_FILE => {
                sources.recipes =
                    Box::leak(replace(sources.recipes, needle, replacement).into_boxed_str())
            }
            BUILDINGS_FILE => {
                sources.buildings =
                    Box::leak(replace(sources.buildings, needle, replacement).into_boxed_str())
            }
            TECH_FILE => {
                sources.tech =
                    Box::leak(replace(sources.tech, needle, replacement).into_boxed_str())
            }
            CROPS_FILE => {
                sources.crops =
                    Box::leak(replace(sources.crops, needle, replacement).into_boxed_str())
            }
            ANIMALS_FILE => {
                sources.animals =
                    Box::leak(replace(sources.animals, needle, replacement).into_boxed_str())
            }
            BIOMES_FILE => {
                sources.biomes =
                    Box::leak(replace(sources.biomes, needle, replacement).into_boxed_str())
            }
            other => panic!("unknown data file {other}"),
        }
        sources
    }

    fn errors_for(sources: DataSources<'static>) -> Vec<ValidationError> {
        ContentDb::load_sources(sources).expect_err("content should be rejected")
    }

    #[test]
    fn embedded_content_loads_and_is_valid() {
        let db = ContentDb::load_embedded().expect("embedded content is valid");
        assert_eq!(db.goods.len(), 5);
        assert_eq!(db.recipes.len(), 5);
        assert_eq!(db.buildings.len(), 12);
        assert_eq!(db.tech.len(), 14);
        assert_eq!(db.crops.len(), 5);
        assert_eq!(db.animals.len(), 7);
        assert_eq!(db.biomes.len(), 11);
        assert_eq!(db.goods.get("food").unwrap().id, 0);
        assert_eq!(db.recipes.get("grow_food").unwrap().id, 0);
        assert_eq!(db.biomes.get("forest").unwrap().carrying_capacity, 1.0);
    }

    #[test]
    fn ids_are_deterministic_and_follow_file_order() {
        let first = ContentDb::load_embedded().unwrap();
        let second = ContentDb::load_embedded().unwrap();
        for (a, b) in first.goods.entries().iter().zip(second.goods.entries()) {
            assert_eq!(a.key, b.key);
            assert_eq!(a.id, b.id);
        }
        for (expected, entry) in REQUIRED_GOODS.iter().zip(first.goods.entries()) {
            assert_eq!(entry.key, *expected);
            assert_eq!(
                entry.id as usize,
                first
                    .goods
                    .entries()
                    .iter()
                    .position(|g| g.key == *expected)
                    .unwrap()
            );
        }
        assert_eq!(first.biomes.id_of("forest"), Some(6));
        assert_eq!(first.tech.id_of("rocketry"), Some(13));
    }

    #[test]
    fn missing_recipe_output_is_rejected() {
        let sources = sources_with(
            RECIPES_FILE,
            "\"output\": \"ore\"",
            "\"output\": \"mithril\"",
        );
        let errors = errors_for(sources);
        assert!(errors.iter().any(|error| error.file == RECIPES_FILE
            && error.key == "mine_ore"
            && error.message.contains("mithril")));
    }

    #[test]
    fn missing_animal_good_and_building_tech_are_rejected() {
        let animal = errors_for(sources_with(
            ANIMALS_FILE,
            "\"good\": \"food\"",
            "\"good\": \"venison\"",
        ));
        assert!(animal.iter().any(|error| error.file == ANIMALS_FILE
            && error.key == "deer"
            && error.message.contains("venison")));

        let building = errors_for(sources_with(
            BUILDINGS_FILE,
            "\"tech\": \"shelter_craft\"",
            "\"tech\": \"woodcraft\"",
        ));
        assert!(building.iter().any(|error| error.file == BUILDINGS_FILE
            && error.key == "hut"
            && error.message.contains("woodcraft")));
    }

    #[test]
    fn missing_content_directory_is_reported() {
        let dir = std::env::temp_dir().join(format!(
            "genesis_missing_content_pack_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let errors = ContentDb::load_from_dir(&dir).expect_err("directory does not exist");
        assert!(!errors.is_empty());
        assert!(errors
            .iter()
            .any(|error| error.message.contains("cannot read")));
    }

    #[test]
    fn missing_crop_biome_is_rejected() {
        let sources = sources_with(
            CROPS_FILE,
            "\"biomes\": [\"grassland\", \"savanna\"]",
            "\"biomes\": [\"moon\"]",
        );
        let errors = errors_for(sources);
        assert!(errors.iter().any(|error| error.file == CROPS_FILE
            && error.key == "wheat"
            && error.message.contains("moon")));
    }

    #[test]
    fn recipe_cycles_are_rejected() {
        let sources = sources_with(
            RECIPES_FILE,
            "\"output\": \"ore\",\n    \"output_qty\": 2.0,\n    \"inputs\": [],",
            "\"output\": \"ore\",\n    \"output_qty\": 2.0,\n    \"inputs\": [{ \"good\": \"tools\", \"qty\": 1.0 }],",
        );
        let errors = errors_for(sources);
        assert!(errors
            .iter()
            .any(|error| error.file == RECIPES_FILE && error.message.contains("cycle")));
    }

    #[test]
    fn tech_cycles_are_rejected() {
        let sources = sources_with(
            TECH_FILE,
            "\"key\": \"fire\",\n    \"name\": \"Fire\",\n    \"era\": 0,\n    \"prerequisites\": [],",
            "\"key\": \"fire\",\n    \"name\": \"Fire\",\n    \"era\": 0,\n    \"prerequisites\": [\"rocketry\"],",
        );
        let errors = errors_for(sources);
        assert!(errors
            .iter()
            .any(|error| error.file == TECH_FILE && error.message.contains("cycle")));
    }

    #[test]
    fn building_upgrade_cycle_is_rejected() {
        // Add estate -> hut to close a loop.
        let modified = sources_with(
            BUILDINGS_FILE,
            "\"key\": \"estate\",\n    \"name\": \"Estate\",\n    \"category\": \"housing\",\n    \"cost\": 12.0,\n    \"build_days\": 4.0,\n    \"footprint\": 3.0,\n    \"home_capacity\": 8,\n    \"workplace_capacity\": 0,\n    \"upgrade_to\": null,",
            "\"key\": \"estate\",\n    \"name\": \"Estate\",\n    \"category\": \"housing\",\n    \"cost\": 12.0,\n    \"build_days\": 4.0,\n    \"footprint\": 3.0,\n    \"home_capacity\": 8,\n    \"workplace_capacity\": 0,\n    \"upgrade_to\": \"hut\",",
        );
        let errors = errors_for(modified);
        assert!(errors
            .iter()
            .any(|error| error.file == BUILDINGS_FILE && error.message.contains("cycle")));
    }

    #[test]
    fn invalid_rarity_negative_cost_and_bad_era_are_rejected() {
        let rarity = errors_for(sources_with(
            GOODS_FILE,
            "\"rarity\": \"common\"",
            "\"rarity\": \"mythic\"",
        ));
        assert!(rarity.iter().any(|error| error.message.contains("mythic")));

        let cost = errors_for(sources_with(
            BUILDINGS_FILE,
            "\"cost\": 16.0",
            "\"cost\": -1.0",
        ));
        assert!(cost
            .iter()
            .any(|error| error.key == "farm_plot" && error.message.contains("cost")));

        let era = errors_for(sources_with(TECH_FILE, "\"era\": 7", "\"era\": 9"));
        assert!(era
            .iter()
            .any(|error| error.key == "rocketry" && error.message.contains("era")));
    }

    #[test]
    fn missing_required_entry_is_rejected() {
        let sources = sources_with(
            GOODS_FILE,
            "  {\n    \"key\": \"tools\",",
            "  {\n    \"key\": \"replacement_tools\",",
        );
        let errors = errors_for(sources);
        assert!(errors
            .iter()
            .any(|error| error.file == GOODS_FILE && error.message.contains("'tools'")));
    }

    #[test]
    fn directory_loading_reads_the_same_pack() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/data");
        let db = ContentDb::load_from_dir(&dir).expect("assets/data loads from disk");
        assert_eq!(db.goods.get("food").unwrap().name, "Food");
        assert_eq!(db.animals.get("wolf").unwrap().diet, "carnivore");
    }
}
