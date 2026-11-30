//! Data-driven content definitions.
//!
//! All long-lived content tables (goods, recipes, buildings, technologies,
//! crops, animals and biomes) live in `assets/data/*.json`. The files are
//! embedded into the binary so a release build is self-contained, but the
//! loader also prefers a mutable directory at runtime when one is present.
//!
//! On top of the base pack, `mods/<pack>/data/*.json` content packs are
//! appended. Each pack is optional and may contain any subset of the seven
//! files; its arrays are appended to the base arrays in deterministic pack-name
//! order. A pack that does not validate is rejected as a whole and reported,
//! while the base game keeps running. See `mods/README.md` for the format.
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

use super::mod_pack::{self, DisabledPack};
pub use super::mod_pack::ModSelection;

pub const GOODS_FILE: &str = "goods.json";
pub const RECIPES_FILE: &str = "recipes.json";
pub const BUILDINGS_FILE: &str = "buildings.json";
pub const TECH_FILE: &str = "tech.json";
pub const CROPS_FILE: &str = "crops.json";
pub const ANIMALS_FILE: &str = "animals.json";
pub const BIOMES_FILE: &str = "biomes.json";

/// Every data file the loader understands, in report order.
pub const CONTENT_FILES: [&str; 7] = [
    GOODS_FILE,
    RECIPES_FILE,
    BUILDINGS_FILE,
    TECH_FILE,
    CROPS_FILE,
    ANIMALS_FILE,
    BIOMES_FILE,
];

/// Environment override for the mods directory (`--mods` sets the same value
/// programmatically through [`set_mods_dir`]).
pub const MODS_DIR_ENV: &str = "GENESIS_MODS_DIR";
/// Default directory scanned for content packs, relative to the working dir.
pub const MODS_DIR: &str = "mods";
/// Directory inside a pack that holds the JSON data.
pub const PACK_DATA_DIR: &str = "data";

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
// Content report
// ---------------------------------------------------------------------------

/// One successfully loaded `mods/<pack>` content pack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedPackReport {
    /// Manifest id, or the synthesised legacy id for a pack without `mod.json`.
    pub id: String,
    pub name: String,
    pub version: String,
    pub path: PathBuf,
    /// True when the pack had no `mod.json` and received a legacy manifest.
    pub legacy: bool,
    /// Number of entries this pack appended per file. Files it did not
    /// contribute to are absent.
    pub added: BTreeMap<&'static str, usize>,
}

impl LoadedPackReport {
    pub fn entries_added(&self) -> usize {
        self.added.values().sum()
    }
}

/// One content pack that failed validation and was skipped as a whole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RejectedPackReport {
    pub name: String,
    pub path: PathBuf,
    pub reasons: Vec<String>,
}

/// Human- and machine-readable summary of a content load.
///
/// Rejected packs never abort startup: they are listed here with the exact
/// validation errors while the game continues with the base pack plus the
/// packs that did validate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContentReport {
    /// "embedded", or the base data directory that was read.
    pub base_source: String,
    /// Directory that was scanned for packs, if any.
    pub mods_dir: Option<PathBuf>,
    /// Whether [`Self::mods_dir`] actually existed when loading.
    pub mods_dir_found: bool,
    /// Set when the mods directory exists but could not be read.
    pub mods_dir_error: Option<String>,
    /// False when settings disable content packs entirely.
    pub mods_enabled: bool,
    /// Valid packs skipped because settings disable them.
    pub disabled: Vec<DisabledPack>,
    pub packs: Vec<LoadedPackReport>,
    pub rejected: Vec<RejectedPackReport>,
    /// Final entry count per registry.
    pub entries: BTreeMap<&'static str, usize>,
}

impl Default for ContentReport {
    fn default() -> Self {
        Self {
            base_source: String::new(),
            mods_dir: None,
            mods_dir_found: false,
            mods_dir_error: None,
            mods_enabled: true,
            disabled: Vec::new(),
            packs: Vec::new(),
            rejected: Vec::new(),
            entries: BTreeMap::new(),
        }
    }
}

impl ContentReport {
    pub fn total_entries(&self) -> usize {
        self.entries.values().sum()
    }

    /// `true` when at least one pack was rejected.
    pub fn has_rejections(&self) -> bool {
        !self.rejected.is_empty()
    }
}

impl std::fmt::Display for ContentReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "content source: {}", self.base_source)?;
        if !self.mods_enabled {
            writeln!(f, "mods directory: disabled by settings")?;
        } else {
            match &self.mods_dir {
                Some(dir) if self.mods_dir_found => writeln!(
                    f,
                    "mods directory: {} ({} packs loaded, {} rejected, {} disabled)",
                    dir.display(),
                    self.packs.len(),
                    self.rejected.len(),
                    self.disabled.len()
                )?,
                Some(dir) => writeln!(f, "mods directory: {} (not present)", dir.display())?,
                None => writeln!(f, "mods directory: disabled")?,
            }
        }
        if let Some(error) = &self.mods_dir_error {
            writeln!(f, "mods directory error: {error}")?;
        }
        for pack in &self.packs {
            write!(
                f,
                "  loaded {} [id {} v{} at {}]{}:",
                pack.name,
                pack.id,
                pack.version,
                pack.path.display(),
                if pack.legacy { " (legacy)" } else { "" }
            )?;
            let mut any = false;
            for file in CONTENT_FILES {
                if let Some(count) = pack.added.get(file) {
                    write!(f, " {file}+{count}")?;
                    any = true;
                }
            }
            if !any {
                write!(f, " no entries")?;
            }
            writeln!(f)?;
        }
        for pack in &self.rejected {
            writeln!(f, "  rejected {} [{}]:", pack.name, pack.path.display())?;
            for reason in &pack.reasons {
                writeln!(f, "    - {reason}")?;
            }
        }
        for pack in &self.disabled {
            writeln!(
                f,
                "  disabled {} (id {}) [{}]",
                pack.name,
                pack.id,
                pack.path.display()
            )?;
        }
        write!(f, "entries:")?;
        for file in CONTENT_FILES {
            if let Some(count) = self.entries.get(file) {
                write!(f, " {}={count}", file.trim_end_matches(".json"))?;
            }
        }
        writeln!(f)
    }
}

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

/// Owned copy of the seven JSON texts, used to append packs incrementally.
#[derive(Clone, Debug, Default)]
struct OwnedSources {
    goods: String,
    recipes: String,
    buildings: String,
    tech: String,
    crops: String,
    animals: String,
    biomes: String,
}

impl OwnedSources {
    fn from_sources(sources: DataSources<'_>) -> Self {
        Self {
            goods: sources.goods.to_string(),
            recipes: sources.recipes.to_string(),
            buildings: sources.buildings.to_string(),
            tech: sources.tech.to_string(),
            crops: sources.crops.to_string(),
            animals: sources.animals.to_string(),
            biomes: sources.biomes.to_string(),
        }
    }

    fn as_sources(&self) -> DataSources<'_> {
        DataSources {
            goods: &self.goods,
            recipes: &self.recipes,
            buildings: &self.buildings,
            tech: &self.tech,
            crops: &self.crops,
            animals: &self.animals,
            biomes: &self.biomes,
        }
    }

    fn slot_mut(&mut self, file: &'static str) -> &mut String {
        match file {
            GOODS_FILE => &mut self.goods,
            RECIPES_FILE => &mut self.recipes,
            BUILDINGS_FILE => &mut self.buildings,
            TECH_FILE => &mut self.tech,
            CROPS_FILE => &mut self.crops,
            ANIMALS_FILE => &mut self.animals,
            BIOMES_FILE => &mut self.biomes,
            other => panic!("unknown content file {other}"),
        }
    }

    /// Append raw JSON entries to one registry source. Returns how many
    /// entries were added.
    fn append_values(
        &mut self,
        file: &'static str,
        values: Vec<serde_json::Value>,
    ) -> Result<usize, String> {
        let slot = self.slot_mut(file);
        let mut array: Vec<serde_json::Value> = serde_json::from_str(slot)
            .map_err(|err| format!("{file}: cannot re-read base content: {err}"))?;
        let added = values.len();
        array.extend(values);
        *slot = serde_json::to_string(&array)
            .map_err(|err| format!("{file}: cannot serialize merged content: {err}"))?;
        Ok(added)
    }
}

fn registry_counts(db: &ContentDb) -> BTreeMap<&'static str, usize> {
    BTreeMap::from([
        (GOODS_FILE, db.goods.len()),
        (RECIPES_FILE, db.recipes.len()),
        (BUILDINGS_FILE, db.buildings.len()),
        (TECH_FILE, db.tech.len()),
        (CROPS_FILE, db.crops.len()),
        (ANIMALS_FILE, db.animals.len()),
        (BIOMES_FILE, db.biomes.len()),
    ])
}

fn read_owned_sources(dir: &Path) -> Result<OwnedSources, Vec<ValidationError>> {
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
    let sources = OwnedSources {
        goods: read(GOODS_FILE),
        recipes: read(RECIPES_FILE),
        buildings: read(BUILDINGS_FILE),
        tech: read(TECH_FILE),
        crops: read(CROPS_FILE),
        animals: read(ANIMALS_FILE),
        biomes: read(BIOMES_FILE),
    };
    if errors.is_empty() {
        Ok(sources)
    } else {
        Err(errors)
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
    /// embedded pack is used instead by [`load`]. This does not scan mods.
    pub fn load_from_dir(dir: &Path) -> Result<Self, Vec<ValidationError>> {
        let sources = read_owned_sources(dir)?;
        Self::load_sources(sources.as_sources())
    }

    /// Load a base directory plus the content packs in `mods_dir`.
    pub fn load_dir_with_mods(
        dir: &Path,
        mods_dir: Option<&Path>,
    ) -> Result<(Self, ContentReport), Vec<ValidationError>> {
        let sources = read_owned_sources(dir)?;
        Self::load_sources_with_mods(
            sources.as_sources(),
            &format!("dir: {}", dir.display()),
            mods_dir,
        )
    }

    /// Validate base sources, then append every pack under `mods_dir`.
    ///
    /// Packs are processed in deterministic load order (dependencies first,
    /// then the persisted order list, then id). A pack is validated against the
    /// base plus all previously accepted packs; if it fails it is rolled back
    /// and reported in [`ContentReport::rejected`], so one broken mod cannot
    /// stop the game or corrupt ids from earlier packs.
    pub fn load_sources_with_mods(
        sources: DataSources<'_>,
        base_source: &str,
        mods_dir: Option<&Path>,
    ) -> Result<(Self, ContentReport), Vec<ValidationError>> {
        Self::load_sources_with_selection(
            sources,
            base_source,
            mods_dir,
            &ModSelection::all_enabled(),
        )
    }

    /// Like [`Self::load_sources_with_mods`], with explicit enable/disable and
    /// preferred load order. Used by the runtime settings and by tests.
    pub fn load_sources_with_selection(
        sources: DataSources<'_>,
        base_source: &str,
        mods_dir: Option<&Path>,
        selection: &ModSelection,
    ) -> Result<(Self, ContentReport), Vec<ValidationError>> {
        // A broken base pack is fatal: there is no safe fallback.
        let base = Self::load_sources(sources)?;
        let mut combined = OwnedSources::from_sources(sources);
        let mut db = base;

        let mut report = ContentReport {
            base_source: base_source.to_string(),
            mods_dir: mods_dir.map(Path::to_path_buf),
            mods_enabled: selection.enabled,
            ..ContentReport::default()
        };

        if let Some(dir) = mods_dir {
            if selection.enabled && dir.is_dir() {
                report.mods_dir_found = true;
            }
            match mod_pack::load_packs(dir, selection) {
                Ok(discovery) => {
                    report.mods_enabled = discovery.mods_enabled;
                    report.disabled = discovery.disabled;
                    for rejection in discovery.rejected {
                        report.rejected.push(RejectedPackReport {
                            name: rejection.name,
                            path: rejection.path,
                            reasons: rejection.reasons,
                        });
                    }
                    for candidate in discovery.candidates {
                        let name = candidate.manifest.name.clone();
                        let mut next = combined.clone();
                        let mut added = BTreeMap::new();
                        let mut append_error = None;
                        for (file, values) in candidate.files {
                            match next.append_values(file, values) {
                                Ok(count) => {
                                    if count > 0 {
                                        added.insert(file, count);
                                    }
                                }
                                Err(error) => {
                                    append_error = Some(error);
                                    break;
                                }
                            }
                        }
                        if let Some(error) = append_error {
                            report.rejected.push(RejectedPackReport {
                                name,
                                path: candidate.path,
                                reasons: vec![error],
                            });
                            continue;
                        }

                        match Self::load_sources(next.as_sources()) {
                            Ok(candidate_db) => {
                                combined = next;
                                db = candidate_db;
                                report.packs.push(LoadedPackReport {
                                    id: candidate.manifest.id,
                                    name,
                                    version: candidate.manifest.version,
                                    path: candidate.path,
                                    legacy: candidate.legacy,
                                    added,
                                });
                            }
                            Err(errors) => report.rejected.push(RejectedPackReport {
                                name,
                                path: candidate.path,
                                reasons: errors.iter().map(|e| e.to_string()).collect(),
                            }),
                        }
                    }
                }
                Err(error) => report.mods_dir_error = Some(error),
            }
        }

        report.entries = registry_counts(&db);
        Ok((db, report))
    }

    /// Best-effort runtime load: an explicit `GENESIS_DATA_DIR`, then
    /// `assets/data` relative to the working directory, then the pack next to
    /// the executable. Falls back to the embedded pack. Content packs from the
    /// mods directory are appended on top when present.
    pub fn load() -> Result<Self, Vec<ValidationError>> {
        Self::load_with_mods(active_mods_dir().as_deref()).map(|(db, _)| db)
    }

    /// Like [`load`] but returns the content report as well.
    pub fn load_with_mods(
        mods_dir: Option<&Path>,
    ) -> Result<(Self, ContentReport), Vec<ValidationError>> {
        Self::load_with_selection(mods_dir, &active_mod_selection())
    }

    /// Runtime load with an explicit pack selection.
    pub fn load_with_selection(
        mods_dir: Option<&Path>,
        selection: &ModSelection,
    ) -> Result<(Self, ContentReport), Vec<ValidationError>> {
        let (base_source, sources) = discover_base_sources()?;
        Self::load_sources_with_selection(
            sources.as_sources(),
            &base_source,
            mods_dir,
            selection,
        )
    }

    pub fn biome(&self, ordinal: usize) -> Option<&BiomeDef> {
        self.biomes.entries().get(ordinal)
    }
}

/// Locate the base pack in the documented precedence order.
fn discover_base_sources() -> Result<(String, OwnedSources), Vec<ValidationError>> {
    if let Ok(dir) = std::env::var("GENESIS_DATA_DIR") {
        let dir = PathBuf::from(dir);
        return read_owned_sources(&dir)
            .map(|sources| (format!("{} (GENESIS_DATA_DIR)", dir.display()), sources));
    }
    let mut candidates: Vec<PathBuf> = vec![PathBuf::from("assets/data")];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.join("assets/data"));
        }
    }
    for dir in candidates {
        if dir.join(GOODS_FILE).is_file() {
            return read_owned_sources(&dir)
                .map(|sources| (format!("dir: {}", dir.display()), sources));
        }
    }
    Ok((
        "embedded".to_string(),
        OwnedSources::from_sources(EMBEDDED_SOURCES),
    ))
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
static CONTENT_REPORT: OnceLock<ContentReport> = OnceLock::new();
static MODS_DIR_OVERRIDE: OnceLock<PathBuf> = OnceLock::new();
static MODS_SELECTION: OnceLock<ModSelection> = OnceLock::new();

/// Override the mods directory before content is first loaded.
///
/// Used by the `--mods <dir>` command-line flag. Returns the attempted path if
/// content was already initialized or another override was set first.
pub fn set_mods_dir(dir: impl Into<PathBuf>) -> Result<(), PathBuf> {
    MODS_DIR_OVERRIDE.set(dir.into())
}

/// Set the persisted enable/disable and load-order choices before content is
/// first initialized. Returns the effective value if content already loaded or
/// another selection was installed first.
pub fn set_mod_selection(selection: ModSelection) -> Result<(), ModSelection> {
    MODS_SELECTION.set(selection.normalized())
}

fn active_mod_selection() -> ModSelection {
    MODS_SELECTION
        .get()
        .cloned()
        .unwrap_or_else(ModSelection::all_enabled)
}

fn active_mods_dir() -> Option<PathBuf> {
    if let Some(dir) = MODS_DIR_OVERRIDE.get() {
        return Some(dir.clone());
    }
    match std::env::var(MODS_DIR_ENV) {
        Ok(dir) if !dir.trim().is_empty() => Some(PathBuf::from(dir)),
        _ => Some(PathBuf::from(MODS_DIR)),
    }
}

/// The process-wide content database. Invalid base content panics at first
/// use; rejected mod packs never panic and are listed by [`content_report`].
pub fn content() -> &'static ContentDb {
    CONTENT.get_or_init(|| {
        let (db, report) =
            ContentDb::load_with_mods(active_mods_dir().as_deref()).unwrap_or_else(|errors| {
                let details = errors
                    .iter()
                    .map(|error| error.to_string())
                    .collect::<Vec<_>>()
                    .join("\n  ");
                panic!("invalid game content:\n  {details}");
            });
        let _ = CONTENT_REPORT.set(report);
        db
    })
}

/// Content report for the process-wide database: base source, mods directory,
/// loaded packs with appended entry counts, final registry sizes and every
/// rejected pack with its reasons.
pub fn content_report() -> &'static ContentReport {
    let _ = content();
    CONTENT_REPORT
        .get()
        .expect("content() must initialize the content report")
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

    fn mods_fixture_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "genesis_mods_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_pack(root: &Path, name: &str, files: &[(&str, &str)]) {
        let data = root.join(name).join(PACK_DATA_DIR);
        std::fs::create_dir_all(&data).unwrap();
        for (file, contents) in files {
            std::fs::write(data.join(file), contents).unwrap();
        }
    }

    fn good_entry(key: &str, name: &str) -> String {
        format!(
            r#"{{"key":"{key}","name":"{name}","class":"raw_material","base_price":1.0,"perishable":false,"rarity":"common"}}"#
        )
    }

    fn load_mods(root: &Path) -> (ContentDb, ContentReport) {
        ContentDb::load_sources_with_mods(EMBEDDED_SOURCES, "embedded", Some(root))
            .expect("base content is valid")
    }

    fn load_mods_with(root: &Path, selection: &ModSelection) -> (ContentDb, ContentReport) {
        ContentDb::load_sources_with_selection(
            EMBEDDED_SOURCES,
            "embedded",
            Some(root),
            selection,
        )
        .expect("base content is valid")
    }

    fn write_manifest_pack(
        root: &Path,
        folder: &str,
        manifest: &str,
        files: &[(&str, &str)],
    ) {
        let base = root.join(folder);
        std::fs::create_dir_all(base.join(PACK_DATA_DIR)).unwrap();
        std::fs::write(base.join(mod_pack::MOD_MANIFEST_FILE), manifest).unwrap();
        for (file, contents) in files {
            std::fs::write(base.join(PACK_DATA_DIR).join(file), contents).unwrap();
        }
    }

    fn manifest(id: &str, extra: &str) -> String {
        format!(
            r#"{{"id":"{id}","name":"{id} pack","version":"1.0.0","format":1{extra}}}"#
        )
    }

    fn repo_mods_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(MODS_DIR)
    }

    #[test]
    fn example_mod_pack_loads_and_appends_entries() {
        let (db, report) = load_mods(&repo_mods_root());

        let example = report
            .packs
            .iter()
            .find(|pack| pack.id == "example")
            .expect("example pack is loaded");
        assert_eq!(example.name, "Example Clayworks");
        assert_eq!(example.version, "1.0.0");
        assert!(!example.legacy);
        assert_eq!(example.added.get(GOODS_FILE), Some(&2));
        assert_eq!(example.added.get(RECIPES_FILE), Some(&1));
        assert_eq!(example.added.get(BUILDINGS_FILE), Some(&1));
        assert!(report.rejected.is_empty(), "{report}");

        // Appended after the five base goods, in pack-file order.
        assert_eq!(db.goods.get("clay").unwrap().id, 5);
        assert_eq!(db.goods.get("bricks").unwrap().id, 6);
        assert_eq!(db.recipes.get("fire_bricks").unwrap().id, 5);
        assert_eq!(db.buildings.get("kiln").unwrap().id, 12);
        assert_eq!(
            db.recipes.get("fire_bricks").unwrap().inputs[0].good,
            "clay"
        );
        assert_eq!(
            db.buildings.get("kiln").unwrap().tech.as_deref(),
            Some("masonry")
        );

        let text = report.to_string();
        assert!(text.contains("loaded Example Clayworks"), "{text}");
        assert!(text.contains("id example v1.0.0"), "{text}");
    }

    #[test]
    fn second_example_pack_adds_a_full_production_chain() {
        let (db, report) = load_mods(&repo_mods_root());
        let glass = report
            .packs
            .iter()
            .find(|pack| pack.id == "glassworks")
            .expect("glassworks pack is loaded");
        assert_eq!(glass.added.get(GOODS_FILE), Some(&3));
        assert_eq!(glass.added.get(RECIPES_FILE), Some(&2));
        assert_eq!(glass.added.get(BUILDINGS_FILE), Some(&1));
        assert!(report.rejected.is_empty(), "{report}");
        assert!(db.goods.contains("sand"));
        assert!(db.goods.contains("glass"));
        assert!(db.goods.contains("lenses"));
        assert!(db.recipes.contains("melt_glass"));
        assert!(db.recipes.contains("grind_lenses"));
        assert_eq!(
            db.buildings.get("glassworks").unwrap().workplace_capacity,
            3
        );
    }

    #[test]
    fn bad_pack_is_rejected_without_breaking_base_or_later_packs() {
        let root = mods_fixture_root("bad_pack");
        write_pack(
            &root,
            "a_broken",
            &[(
                RECIPES_FILE,
                r#"[{"key":"bad_recipe","name":"Bad","output":"mithril","output_qty":1.0,"inputs":[],"labor_days":1.0}]"#,
            )],
        );
        let silver = format!("[{}]", good_entry("silver", "Silver"));
        write_pack(&root, "b_good", &[(GOODS_FILE, silver.as_str())]);

        let (db, report) = load_mods(&root);
        assert_eq!(report.rejected.len(), 1, "{report}");
        assert_eq!(report.rejected[0].name, "a_broken");
        assert!(
            report.rejected[0]
                .reasons
                .iter()
                .any(|reason| reason.contains("mithril")),
            "{report}"
        );
        assert_eq!(report.packs.len(), 1);
        assert_eq!(report.packs[0].name, "b_good");

        // Rejected entries are rolled back; the late pack still applies.
        assert!(!db.recipes.contains("bad_recipe"));
        assert!(db.goods.contains("food"));
        assert!(db.goods.contains("silver"));
        assert_eq!(db.goods.get("silver").unwrap().id, 5);
        assert!(report.to_string().contains("rejected a_broken"));
    }

    #[test]
    fn duplicate_keys_and_cycles_reject_whole_packs() {
        let root = mods_fixture_root("duplicates");
        let food = format!("[{}]", good_entry("food", "Food"));
        write_pack(&root, "a_duplicate", &[(GOODS_FILE, food.as_str())]);
        write_pack(
            &root,
            "b_cycle",
            &[(
                TECH_FILE,
                r#"[
                    {"key":"mod_alpha","name":"Alpha","era":1,"prerequisites":["mod_beta"],"cost":1.0},
                    {"key":"mod_beta","name":"Beta","era":1,"prerequisites":["mod_alpha"],"cost":1.0}
                ]"#,
            )],
        );
        let silver = format!("[{}]", good_entry("silver", "Silver"));
        write_pack(&root, "c_good", &[(GOODS_FILE, silver.as_str())]);

        let (db, report) = load_mods(&root);
        assert_eq!(report.rejected.len(), 2, "{report}");
        assert_eq!(report.rejected[0].name, "a_duplicate");
        assert!(
            report.rejected[0]
                .reasons
                .iter()
                .any(|reason| reason.contains("duplicate key")),
            "{report}"
        );
        assert_eq!(report.rejected[1].name, "b_cycle");
        assert!(
            report.rejected[1]
                .reasons
                .iter()
                .any(|reason| reason.contains("cycle")),
            "{report}"
        );

        assert!(!db.tech.contains("mod_alpha"));
        assert!(!db.tech.contains("mod_beta"));
        assert!(db.goods.contains("food"));
        assert!(db.goods.contains("silver"));
        assert_eq!(report.packs.len(), 1);
        assert_eq!(report.packs[0].name, "c_good");
    }

    #[test]
    fn pack_order_and_ids_are_deterministic() {
        let root = mods_fixture_root("deterministic");
        // Create in reverse order; the loader sorts by directory name.
        let silver = format!("[{}]", good_entry("silver", "Silver"));
        let clay = format!("[{}]", good_entry("clay", "Clay"));
        write_pack(&root, "beta", &[(GOODS_FILE, silver.as_str())]);
        write_pack(&root, "alpha", &[(GOODS_FILE, clay.as_str())]);

        let (first, report) = load_mods(&root);
        let (second, _) = load_mods(&root);
        assert_eq!(
            report
                .packs
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>(),
            vec!["alpha", "beta"]
        );
        assert_eq!(first.goods.get("clay").unwrap().id, 5);
        assert_eq!(first.goods.get("silver").unwrap().id, 6);
        assert_eq!(first.goods.len(), 7);
        for key in ["clay", "silver"] {
            assert_eq!(first.goods.id_of(key), second.goods.id_of(key));
            assert_eq!(
                first.goods.get(key).unwrap().id,
                second.goods.get(key).unwrap().id
            );
        }
        assert_eq!(report.packs[0].added.get(GOODS_FILE), Some(&1));
        assert_eq!(report.packs[1].added.get(GOODS_FILE), Some(&1));
    }

    #[test]
    fn folder_mod_pack_with_manifest_loads() {
        let root = mods_fixture_root("manifest_folder");
        write_manifest_pack(
            &root,
            "a_pack",
            &manifest("a_pack", ""),
            &[(GOODS_FILE, &format!("[{}]", good_entry("silver", "Silver")))],
        );
        let (db, report) = load_mods(&root);
        assert!(report.rejected.is_empty(), "{report}");
        assert_eq!(report.packs.len(), 1);
        assert_eq!(report.packs[0].id, "a_pack");
        assert_eq!(report.packs[0].version, "1.0.0");
        assert_eq!(db.goods.get("silver").unwrap().id, 5);
    }

    #[test]
    fn legacy_mod_pack_without_manifest_still_loads() {
        let root = mods_fixture_root("legacy_folder");
        write_pack(
            &root,
            "legacy",
            &[(GOODS_FILE, &format!("[{}]", good_entry("silver", "Silver")))],
        );
        let (db, report) = load_mods(&root);
        assert!(report.rejected.is_empty(), "{report}");
        assert_eq!(report.packs[0].id, "legacy");
        assert!(report.packs[0].legacy);
        assert!(db.goods.contains("silver"));
        assert!(report.to_string().contains("(legacy)"));
    }

    #[test]
    fn zip_mod_pack_loads_and_appends_entries() {
        let root = mods_fixture_root("zip_pack");
        let goods = format!("[{}]", good_entry("silver", "Silver"));
        let zip = zip_bytes(&[
            (mod_pack::MOD_MANIFEST_FILE, &manifest("zip_pack", "")),
            ("data/goods.json", &goods),
        ]);
        std::fs::write(root.join("zip_pack.zip"), zip).unwrap();
        let (db, report) = load_mods(&root);
        assert!(report.rejected.is_empty(), "{report}");
        assert_eq!(report.packs.len(), 1);
        assert_eq!(report.packs[0].id, "zip_pack");
        assert!(db.goods.contains("silver"));
        assert_eq!(db.goods.get("silver").unwrap().id, 5);
    }

    #[test]
    fn deflate_zip_mod_pack_with_wrapper_folder_loads() {
        let root = mods_fixture_root("zip_deflate");
        let goods = format!("[{}]", good_entry("silver", "Silver"));
        let zip = zip_bytes_deflate(&[
            ("README.txt", "Glassworks pack"),
            ("pack/", ""),
            ("pack/mod.json", &manifest("zip_deflate", "")),
            ("pack/data/", ""),
            ("pack/data/goods.json", &goods),
        ]);
        std::fs::write(root.join("wrapped.zip"), zip).unwrap();
        let (db, report) = load_mods(&root);
        assert!(report.rejected.is_empty(), "{report}");
        assert_eq!(report.packs[0].id, "zip_deflate");
        assert!(db.goods.contains("silver"));
    }

    #[test]
    fn zip_mod_path_traversal_is_rejected() {
        let root = mods_fixture_root("zip_traversal");
        let goods = format!("[{}]", good_entry("silver", "Silver"));
        let zip = zip_bytes(&[
            (mod_pack::MOD_MANIFEST_FILE, &manifest("traversal", "")),
            ("data/../evil/goods.json", &goods),
        ]);
        std::fs::write(root.join("traversal.zip"), zip).unwrap();
        let (db, report) = load_mods(&root);
        assert_eq!(report.packs.len(), 0);
        assert_eq!(report.rejected.len(), 1);
        assert!(
            report.rejected[0]
                .reasons
                .iter()
                .any(|reason| reason.contains("path traversal")),
            "{report}"
        );
        assert_eq!(db.goods.len(), 5);
    }

    #[test]
    fn conflicting_mod_definitions_reject_the_later_pack() {
        let root = mods_fixture_root("conflict");
        let silver = format!("[{}]", good_entry("silver", "Silver"));
        write_manifest_pack(&root, "a_good", &manifest("a_good", ""), &[(GOODS_FILE, &silver)]);
        write_manifest_pack(&root, "b_good", &manifest("b_good", ""), &[(GOODS_FILE, &silver)]);
        let (db, report) = load_mods(&root);
        assert_eq!(report.packs.len(), 1, "{report}");
        assert_eq!(report.packs[0].id, "a_good");
        assert_eq!(report.rejected.len(), 1, "{report}");
        assert_eq!(report.rejected[0].name, "b_good pack");
        assert!(report.rejected[0]
            .reasons
            .iter()
            .any(|reason| reason.contains("duplicate key")));
        assert_eq!(db.goods.get("silver").unwrap().id, 5);
        assert_eq!(db.goods.len(), 6);
    }

    #[test]
    fn duplicate_mod_manifest_ids_reject_the_group() {
        let root = mods_fixture_root("duplicate_ids");
        let silver = format!("[{}]", good_entry("silver", "Silver"));
        let clay = format!("[{}]", good_entry("clay", "Clay"));
        write_manifest_pack(&root, "first", &manifest("same_id", ""), &[(GOODS_FILE, &silver)]);
        write_manifest_pack(&root, "second", &manifest("same_id", ""), &[(GOODS_FILE, &clay)]);
        let (db, report) = load_mods(&root);
        assert_eq!(report.packs.len(), 0);
        assert_eq!(report.rejected.len(), 2, "{report}");
        assert!(report
            .rejected
            .iter()
            .all(|pack| pack.reasons.iter().any(|reason| reason.contains("duplicate pack id"))));
        assert_eq!(db.goods.len(), 5);
    }

    #[test]
    fn incompatible_mod_manifest_format_and_game_version_are_rejected() {
        let root = mods_fixture_root("incompatible");
        let goods = format!("[{}]", good_entry("silver", "Silver"));
        write_manifest_pack(
            &root,
            "a_format",
            r#"{"id":"a_format","name":"A","version":"1.0.0","format":99}"#,
            &[(GOODS_FILE, &goods)],
        );
        write_manifest_pack(
            &root,
            "b_game",
            r#"{"id":"b_game","name":"B","version":"1.0.0","format":1,"game_version":"99.0.0"}"#,
            &[(GOODS_FILE, &goods)],
        );
        let (db, report) = load_mods(&root);
        assert_eq!(report.packs.len(), 0);
        assert_eq!(report.rejected.len(), 2, "{report}");
        assert!(report.rejected.iter().any(|pack| pack
            .reasons
            .iter()
            .any(|reason| reason.contains("format 99"))));
        assert!(report.rejected.iter().any(|pack| pack
            .reasons
            .iter()
            .any(|reason| reason.contains("game version"))));
        assert_eq!(db.goods.len(), 5);
    }

    #[test]
    fn malformed_mod_manifest_and_bad_id_are_rejected_readably() {
        let root = mods_fixture_root("bad_manifest");
        let goods = format!("[{}]", good_entry("silver", "Silver"));
        write_manifest_pack(&root, "a_json", "{not json", &[(GOODS_FILE, &goods)]);
        write_manifest_pack(
            &root,
            "b_id",
            &manifest("bad id", ""),
            &[(GOODS_FILE, &goods)],
        );
        let (db, report) = load_mods(&root);
        assert_eq!(report.packs.len(), 0);
        assert_eq!(report.rejected.len(), 2, "{report}");
        let text = report.to_string();
        assert!(text.contains("invalid JSON"), "{text}");
        assert!(text.contains("may only contain"), "{text}");
        assert_eq!(db.goods.len(), 5);
    }

    #[test]
    fn mod_dependencies_order_packs_and_missing_deps_are_rejected() {
        let root = mods_fixture_root("dependencies");
        let silver = format!("[{}]", good_entry("silver", "Silver"));
        let clay = format!("[{}]", good_entry("clay", "Clay"));
        write_manifest_pack(
            &root,
            "a_user",
            &manifest("a_user", r#","dependencies":["b_library"]"#),
            &[(GOODS_FILE, &clay)],
        );
        write_manifest_pack(
            &root,
            "b_library",
            &manifest("b_library", ""),
            &[(GOODS_FILE, &silver)],
        );
        write_manifest_pack(
            &root,
            "c_orphan",
            &manifest("c_orphan", r#","dependencies":["ghost"]"#),
            &[(GOODS_FILE, &format!("[{}]", good_entry("tin", "Tin")))],
        );

        let selection = ModSelection::all_enabled();
        let (db, report) = load_mods_with(&root, &selection);
        assert_eq!(report.rejected.len(), 1, "{report}");
        assert_eq!(report.rejected[0].name, "c_orphan pack");
        assert!(report.rejected[0]
            .reasons
            .iter()
            .any(|reason| reason.contains("ghost")));
        let order: Vec<&str> = report.packs.iter().map(|pack| pack.id.as_str()).collect();
        assert_eq!(order, vec!["b_library", "a_user"]);
        assert_eq!(db.goods.get("silver").unwrap().id, 5);
        assert_eq!(db.goods.get("clay").unwrap().id, 6);

        // A required dependency that is not enabled rejects the dependent.
        let selection = ModSelection::with_disabled(["b_library"]);
        let (_, report) = load_mods_with(&root, &selection);
        assert!(report.packs.is_empty(), "{report}");
        assert!(report
            .rejected
            .iter()
            .any(|pack| pack.reasons.iter().any(|reason| reason.contains("disabled"))));
    }

    #[test]
    fn optional_missing_mod_dependency_is_ignored() {
        let root = mods_fixture_root("optional_missing");
        write_manifest_pack(
            &root,
            "solo",
            &manifest("solo", r#","optional_dependencies":["not_installed"]"#),
            &[(GOODS_FILE, &format!("[{}]", good_entry("silver", "Silver")))],
        );
        let (db, report) = load_mods(&root);
        assert!(report.rejected.is_empty(), "{report}");
        assert_eq!(report.packs.len(), 1);
        assert_eq!(report.packs[0].id, "solo");
        assert!(db.goods.contains("silver"));
    }

    #[test]
    fn disabled_mod_pack_has_no_effect_and_is_reported() {
        let root = mods_fixture_root("disabled");
        let silver = format!("[{}]", good_entry("silver", "Silver"));
        write_manifest_pack(&root, "optional", &manifest("optional", ""), &[(GOODS_FILE, &silver)]);
        let selection = ModSelection::with_disabled(["optional"]);
        let (db, report) = load_mods_with(&root, &selection);
        assert!(db.goods.contains("food"));
        assert!(!db.goods.contains("silver"));
        assert_eq!(db.goods.len(), 5);
        assert!(report.packs.is_empty());
        assert_eq!(report.disabled.len(), 1);
        assert_eq!(report.disabled[0].id, "optional");
        assert!(report.to_string().contains("disabled optional"));
    }

    #[test]
    fn disabling_all_mods_keeps_base_content_identical() {
        let root = mods_fixture_root("all_disabled");
        write_manifest_pack(
            &root,
            "optional",
            &manifest("optional", ""),
            &[(GOODS_FILE, &format!("[{}]", good_entry("silver", "Silver")))],
        );
        let mut selection = ModSelection::all_enabled();
        selection.enabled = false;
        let (disabled_db, report) = load_mods_with(&root, &selection);
        let base = ContentDb::load_embedded().unwrap();
        assert!(!report.mods_enabled);
        assert!(report.packs.is_empty());
        assert_eq!(disabled_db.goods.len(), base.goods.len());
        assert_eq!(disabled_db.recipes.len(), base.recipes.len());
        assert_eq!(disabled_db.buildings.len(), base.buildings.len());
    }

    #[test]
    fn missing_or_empty_mods_directory_matches_embedded_content() {
        let base = ContentDb::load_embedded().unwrap();
        let missing = std::env::temp_dir().join(format!(
            "genesis_no_mods_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let (db, report) = load_mods(&missing);
        assert!(!report.mods_dir_found);
        assert!(report.packs.is_empty());
        assert!(report.rejected.is_empty());
        for (a, b) in db.goods.entries().iter().zip(base.goods.entries()) {
            assert_eq!(a.key, b.key);
            assert_eq!(a.id, b.id);
        }
        assert_eq!(db.recipes.len(), base.recipes.len());
        assert_eq!(db.buildings.len(), base.buildings.len());
        assert_eq!(db.tech.len(), base.tech.len());
    }

    #[test]
    fn modded_goods_recipes_and_building_reach_the_economy() {
        use crate::sim::economy::{default_recipes_from, Inventory, ItemRegistry};

        let (db, report) = load_mods(&repo_mods_root());
        assert!(report.rejected.is_empty(), "{report}");
        let registry = ItemRegistry::from_content(&db);
        let sand = db.goods.id_of("sand").expect("modded sand good");
        let glass = db.goods.id_of("glass").expect("modded glass good");
        assert_eq!(registry.get(crate::sim::economy::ItemId(sand)).name, "Sand");
        assert_eq!(
            registry.get(crate::sim::economy::ItemId(glass)).base_price,
            2.0
        );

        let recipes = default_recipes_from(&db);
        let melt = recipes
            .iter()
            .find(|recipe| recipe.name == "Melt glass")
            .expect("modded recipe enters the economy table");
        let mut inventory = Inventory::default();
        inventory.add(crate::sim::economy::ItemId(sand), 6.0);
        let produced = melt.execute(&mut inventory, 2.0);
        assert_eq!(produced, 2.0);
        assert_eq!(inventory.amount(crate::sim::economy::ItemId(glass)), 2.0);

        let building = db
            .buildings
            .get("glassworks")
            .expect("modded building is in the content registry");
        assert_eq!(building.workplace_capacity, 3);
        assert_eq!(building.tech.as_deref(), Some("masonry"));
    }

    #[test]
    fn mod_order_prefers_saved_order_then_id() {
        let root = mods_fixture_root("saved_order");
        let silver = format!("[{}]", good_entry("silver", "Silver"));
        let clay = format!("[{}]", good_entry("clay", "Clay"));
        write_manifest_pack(&root, "alpha", &manifest("alpha", ""), &[(GOODS_FILE, &silver)]);
        write_manifest_pack(&root, "beta", &manifest("beta", ""), &[(GOODS_FILE, &clay)]);
        let mut selection = ModSelection::all_enabled();
        selection.order = vec!["beta".to_string(), "alpha".to_string()];
        let (db, report) = load_mods_with(&root, &selection);
        let order: Vec<&str> = report.packs.iter().map(|pack| pack.id.as_str()).collect();
        assert_eq!(order, vec!["beta", "alpha"]);
        assert_eq!(db.goods.get("clay").unwrap().id, 5);
        assert_eq!(db.goods.get("silver").unwrap().id, 6);
    }

    // --- Minimal ZIP writer for the tests ---------------------------------

    fn push_u16(out: &mut Vec<u8>, value: u16) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn push_u32(out: &mut Vec<u8>, value: u32) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn zip_bytes(entries: &[(&str, &str)]) -> Vec<u8> {
        zip_bytes_with(entries, false)
    }

    fn zip_bytes_deflate(entries: &[(&str, &str)]) -> Vec<u8> {
        zip_bytes_with(entries, true)
    }

    fn zip_bytes_with(entries: &[(&str, &str)], deflate: bool) -> Vec<u8> {
        use std::io::Write;
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, contents) in entries {
            let name_bytes = name.as_bytes();
            let crc = crc32fast::hash(contents.as_bytes());
            let (method, data) = if deflate {
                let mut encoder =
                    flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
                encoder.write_all(contents.as_bytes()).unwrap();
                (8u16, encoder.finish().unwrap())
            } else {
                (0u16, contents.as_bytes().to_vec())
            };
            let offset = out.len() as u32;
            push_u32(&mut out, 0x0403_4b50);
            push_u16(&mut out, 20);
            push_u16(&mut out, 0);
            push_u16(&mut out, method);
            push_u16(&mut out, 0);
            push_u16(&mut out, 0);
            push_u32(&mut out, crc);
            push_u32(&mut out, data.len() as u32);
            push_u32(&mut out, contents.len() as u32);
            push_u16(&mut out, name_bytes.len() as u16);
            push_u16(&mut out, 0);
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(&data);

            push_u32(&mut central, 0x0201_4b50);
            push_u16(&mut central, 20);
            push_u16(&mut central, 20);
            push_u16(&mut central, 0);
            push_u16(&mut central, method);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u32(&mut central, crc);
            push_u32(&mut central, data.len() as u32);
            push_u32(&mut central, contents.len() as u32);
            push_u16(&mut central, name_bytes.len() as u16);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u32(&mut central, 0);
            push_u32(&mut central, offset);
            central.extend_from_slice(name_bytes);
        }
        let central_offset = out.len() as u32;
        let central_size = central.len() as u32;
        out.extend_from_slice(&central);
        push_u32(&mut out, 0x0605_4b50);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        push_u16(&mut out, entries.len() as u16);
        push_u16(&mut out, entries.len() as u16);
        push_u32(&mut out, central_size);
        push_u32(&mut out, central_offset);
        push_u16(&mut out, 0);
        out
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
