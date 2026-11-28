use crate::sim::civilization::{BuildingKind, CitizenRole, CultureStyle, TechEra};
use crate::sim::fauna::Species;
use crate::ui::outfit_variants::{
    AgeStage, ClimateBand, DisasterOverlay, OutfitVariant, Season, AGE_VARIANT_FRAMES,
    DISASTER_VARIANT_FRAMES, GARMENT_VARIANT_FRAMES,
};
use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};

/// Helper raw RGBA pixel canvas for authoring crisp outlined pixel-art sprites.
pub struct PixelCanvas {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl PixelCanvas {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![0; w * h * 4],
        }
    }

    #[inline]
    pub fn set(&mut self, x: i32, y: i32, c: [u8; 4]) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let i = ((y as usize) * self.w + (x as usize)) * 4;
            self.data[i] = c[0];
            self.data[i + 1] = c[1];
            self.data[i + 2] = c[2];
            self.data[i + 3] = c[3];
        }
    }

    pub fn fill_rect(&mut self, x: i32, y: i32, rw: i32, rh: i32, c: [u8; 4]) {
        for py in y..(y + rh) {
            for px in x..(x + rw) {
                self.set(px, py, c);
            }
        }
    }

    /// Source-over alpha blend. Used for translucent greenhouse glass, snow
    /// and soot that must reveal the pixels already painted beneath them.
    pub fn blend(&mut self, x: i32, y: i32, c: [u8; 4]) {
        if x < 0 || y < 0 || (x as usize) >= self.w || (y as usize) >= self.h {
            return;
        }
        let sa = c[3] as u32;
        if sa == 0 {
            return;
        }
        if sa >= 255 {
            self.set(x, y, c);
            return;
        }
        let i = ((y as usize) * self.w + (x as usize)) * 4;
        let da = self.data[i + 3] as u32;
        let out_a = sa + da * (255 - sa) / 255;
        if out_a == 0 {
            return;
        }
        for k in 0..3 {
            let s = c[k] as u32;
            let d = self.data[i + k] as u32;
            self.data[i + k] = ((s * sa + d * da * (255 - sa) / 255) / out_a) as u8;
        }
        self.data[i + 3] = out_a as u8;
    }

    #[allow(dead_code)]
    pub fn opaque_count(&self) -> usize {
        self.data.chunks_exact(4).filter(|p| p[3] > 0).count()
    }

    /// Inclusive one-pixel horizontal run. Compact sprites read better when
    /// authored as spans than as many single-pixel `set` calls.
    pub fn hline(&mut self, x0: i32, x1: i32, y: i32, c: [u8; 4]) {
        for x in x0..=x1 {
            self.set(x, y, c);
        }
    }

    /// Bounding box `(min_x, min_y, max_x, max_y)` of every non-transparent
    /// pixel, or `None` for an empty canvas.
    pub fn content_bounds(&self) -> Option<(usize, usize, usize, usize)> {
        let mut min_x = usize::MAX;
        let mut min_y = usize::MAX;
        let mut max_x = 0usize;
        let mut max_y = 0usize;
        let mut any = false;
        for y in 0..self.h {
            for x in 0..self.w {
                if self.data[(y * self.w + x) * 4 + 3] == 0 {
                    continue;
                }
                any = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
        any.then_some((min_x, min_y, max_x, max_y))
    }

    /// Shift the opaque content so its bounding box is centred in the canvas,
    /// using whole-pixel offsets. Returns the new bounds.
    ///
    /// Portrait-ready wildlife and citizen textures are drawn at 4-8x in the
    /// inspector, where a silhouette sitting one pixel off-centre reads as
    /// visibly lopsided. Centring also equalises the transparent ring that
    /// keeps NEAREST sampling from clipping the warm outline.
    pub fn center_content(&mut self) -> Option<(usize, usize, usize, usize)> {
        let (min_x, min_y, max_x, max_y) = self.content_bounds()?;
        // Signed offset: content can sit high/right of centre and needs to
        // move back, so clamping subtraction would silently fail to centre it.
        let dx = ((self.w - 1) as i32 - max_x as i32 - min_x as i32).div_euclid(2);
        let dy = ((self.h - 1) as i32 - max_y as i32 - min_y as i32).div_euclid(2);
        if dx != 0 || dy != 0 {
            let orig = self.data.clone();
            self.data.fill(0);
            for y in 0..self.h {
                for x in 0..self.w {
                    let i = (y * self.w + x) * 4;
                    if orig[i + 3] == 0 {
                        continue;
                    }
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < self.w && (ny as usize) < self.h {
                        let di = ((ny as usize) * self.w + nx as usize) * 4;
                        self.data[di..di + 4].copy_from_slice(&orig[i..i + 4]);
                    }
                }
            }
        }
        self.content_bounds()
    }

    pub fn fill_circle(&mut self, cx: i32, cy: i32, r: i32, c: [u8; 4]) {
        let r2 = r * r;
        for py in (cy - r)..=(cy + r) {
            for px in (cx - r)..=(cx + r) {
                if (px - cx) * (px - cx) + (py - cy) * (py - cy) <= r2 {
                    self.set(px, py, c);
                }
            }
        }
    }

    /// Adds crisp 1-pixel dark outline around opaque pixels — signature of clean pixel art!
    pub fn apply_outline(&mut self, outline_col: [u8; 4]) {
        let orig = self.data.clone();
        let uw = self.w;
        let w = uw as i32;
        let h = self.h as i32;
        let alpha_at = |x: i32, y: i32| -> u8 {
            if x >= 0 && y >= 0 && x < w && y < h {
                orig[((y as usize) * uw + (x as usize)) * 4 + 3]
            } else {
                0
            }
        };
        for y in 0..h {
            for x in 0..w {
                if alpha_at(x, y) == 0 {
                    let has_neighbor = alpha_at(x - 1, y) > 0
                        || alpha_at(x + 1, y) > 0
                        || alpha_at(x, y - 1) > 0
                        || alpha_at(x, y + 1) > 0;
                    if has_neighbor {
                        self.set(x, y, outline_col);
                    }
                }
            }
        }
    }

    pub fn to_texture(&self, ctx: &egui::Context, name: &str) -> TextureHandle {
        let img = ColorImage::from_rgba_unmultiplied([self.w, self.h], &self.data);
        ctx.load_texture(name, img, TextureOptions::NEAREST)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReactionEmote {
    None,
    Alert,     // ! Predator or Disaster spotted
    Discovery, // 💡 Invented or learned new tech!
    Love,      // ♥ Partner / Home birth
    Build,     // ⚒ Constructing / Crafting
    Sick,      // 🤒 Infected
    Harvest,   // 🌾 Gathering / Farming
    Trade,     // 💰 Barter / Trade Deal
    Study,     // 📖 Studying at Academy
}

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

    /// Tribal stock per citizen. Thresholds are deliberately forgiving: the
    /// visual tier is a flavour layer, not an economic rule.
    pub fn from_tribe_score(score: f32) -> Self {
        if score >= 26.0 {
            WealthTier::Wealthy
        } else if score >= 8.0 {
            WealthTier::Comfortable
        } else {
            WealthTier::Humble
        }
    }

    /// Personal wealth accumulates in much smaller increments (trade, gifts,
    /// inheritance), so it gets its own thresholds.
    pub fn from_personal_wealth(wealth: f32) -> Self {
        if wealth >= 20.0 {
            WealthTier::Wealthy
        } else if wealth >= 5.0 {
            WealthTier::Comfortable
        } else {
            WealthTier::Humble
        }
    }
}

/// Construction material family. Era selects a sensible default and wealth
/// can upgrade it by one step. Explicit materials are also supported so the
/// sprite sheet can be previewed and tested across the whole matrix.
/// Construction material family, ordered from the most primitive to the most
/// advanced. The ordering matters: renderer helpers compare indices to decide
/// whether a silhouette may have glazing, masonry chimneys or industrial roofs.
///
/// `Hide` and `Wattle` are not "materials" in the economy sense — they are the
/// architecture families of the Stone & Fire and Agriculture eras. Keeping
/// them in this ordered family gives the packed atlas a real primitive row and
/// makes "primitive eras never select a modern frame" a structural guarantee
/// instead of a per-kind special case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BuildingMaterial {
    Hide = 0,
    Wattle = 1,
    Thatch = 2,
    Timber = 3,
    Stone = 4,
    Brick = 5,
    Concrete = 6,
    SteelGlass = 7,
}

impl BuildingMaterial {
    pub const ALL: [BuildingMaterial; 8] = [
        BuildingMaterial::Hide,
        BuildingMaterial::Wattle,
        BuildingMaterial::Thatch,
        BuildingMaterial::Timber,
        BuildingMaterial::Stone,
        BuildingMaterial::Brick,
        BuildingMaterial::Concrete,
        BuildingMaterial::SteelGlass,
    ];

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    #[allow(dead_code)]
    pub fn name(self) -> &'static str {
        match self {
            BuildingMaterial::Hide => "Hide & Bones",
            BuildingMaterial::Wattle => "Wattle & Daub",
            BuildingMaterial::Thatch => "Thatch",
            BuildingMaterial::Timber => "Timber",
            BuildingMaterial::Stone => "Stone",
            BuildingMaterial::Brick => "Brick",
            BuildingMaterial::Concrete => "Concrete",
            BuildingMaterial::SteelGlass => "Steel & Glass",
        }
    }

    /// Stone & Fire / Agriculture architecture. No glazing, masonry chimney,
    /// plaster or framed modern roof is legal in this family.
    #[inline]
    pub fn is_primitive(self) -> bool {
        matches!(self, BuildingMaterial::Hide | BuildingMaterial::Wattle)
    }

    /// Only the hide/cloth family is pre-agricultural.
    #[inline]
    pub fn is_stone_age(self) -> bool {
        self == BuildingMaterial::Hide
    }

    /// Glazed openings require fired brick or better. Primitive shelters get
    /// smoke holes and hide flaps, never glass panes.
    #[inline]
    pub fn has_glazing(self) -> bool {
        self.index() >= BuildingMaterial::Brick.index()
    }

    /// Masonry smoke stacks appear with timber-framed hearths, not before.
    #[inline]
    pub fn has_chimney(self) -> bool {
        matches!(
            self,
            BuildingMaterial::Timber | BuildingMaterial::Brick | BuildingMaterial::Stone
        )
    }

    /// Sawtooth/factory roofs belong to masonry and industrial construction.
    #[inline]
    pub fn has_industrial_roof(self) -> bool {
        self.index() >= BuildingMaterial::Brick.index()
    }

    fn from_index(index: usize) -> Self {
        match index {
            0 => BuildingMaterial::Hide,
            1 => BuildingMaterial::Wattle,
            2 => BuildingMaterial::Thatch,
            3 => BuildingMaterial::Timber,
            4 => BuildingMaterial::Stone,
            5 => BuildingMaterial::Brick,
            6 => BuildingMaterial::Concrete,
            _ => BuildingMaterial::SteelGlass,
        }
    }

    /// Era selects the architecture family. Wealth adds one step of finish but
    /// can never lift a settlement out of its era: Stone & Fire always gets
    /// hide shelters and Agriculture always gets wattle-and-daub, no matter how
    /// prosperous the tribe is. Later eras progress through timber framing,
    /// brick, stone masonry, concrete and finally steel-and-glass.
    pub fn for_era(era: TechEra, wealth: WealthTier) -> Self {
        let w = wealth.index();
        match era {
            TechEra::StoneAndFire => BuildingMaterial::Hide,
            TechEra::Agriculture => BuildingMaterial::Wattle,
            TechEra::Medicine => {
                if w >= 2 {
                    BuildingMaterial::Timber
                } else {
                    BuildingMaterial::Wattle
                }
            }
            TechEra::Metallurgy => {
                if w >= 2 {
                    BuildingMaterial::Stone
                } else {
                    BuildingMaterial::Timber
                }
            }
            TechEra::WritingAndSchools => {
                if w >= 1 {
                    BuildingMaterial::Brick
                } else {
                    BuildingMaterial::Stone
                }
            }
            TechEra::Engineering => {
                if w >= 1 {
                    BuildingMaterial::Concrete
                } else {
                    BuildingMaterial::Brick
                }
            }
            TechEra::Computing => {
                if w >= 2 {
                    BuildingMaterial::SteelGlass
                } else {
                    BuildingMaterial::Concrete
                }
            }
            TechEra::Aerospace => BuildingMaterial::SteelGlass,
        }
    }

    /// Building-specific correction on top of the era/wealth base material.
    ///
    /// Primitive eras are returned *before* any per-kind correction. This is
    /// the single source of truth that stops a Stone Age lab, clinic or estate
    /// from borrowing a concrete/glass sheet frame: the variant selector can
    /// only ever reach a primitive row of the atlas for era 0 and era 1.
    pub fn for_building(kind: BuildingKind, era: TechEra, wealth: WealthTier) -> Self {
        if matches!(era, TechEra::StoneAndFire | TechEra::Agriculture) {
            return Self::for_era(era, wealth);
        }
        let base = Self::for_era(era, wealth).index();
        let idx = match kind {
            // A hearth is always a stone ring; huts stay low-tech longer.
            BuildingKind::Hearth => BuildingMaterial::Stone.index(),
            BuildingKind::Hut => base.min(BuildingMaterial::Thatch.index()),
            // Fields evolve with the era: open plots and barns give way to
            // silos, irrigation works and greenhouses. The art reads the same
            // material progression as the rest of the settlement.
            BuildingKind::FarmPlot => base,
            BuildingKind::Market => base.min(BuildingMaterial::Brick.index()),
            BuildingKind::Barn => base.min(BuildingMaterial::Brick.index()),
            BuildingKind::Clinic => base.clamp(
                BuildingMaterial::Stone.index(),
                BuildingMaterial::Concrete.index(),
            ),
            BuildingKind::Academy => base.clamp(
                BuildingMaterial::Stone.index(),
                BuildingMaterial::Concrete.index(),
            ),
            // Workshops start as timber forges and grow into masonry factories,
            // mine works, warehouses and power stations.
            BuildingKind::Workshop => base,
            BuildingKind::Lab => base.max(BuildingMaterial::Concrete.index()),
            BuildingKind::Launchpad => {
                if base >= BuildingMaterial::SteelGlass.index() {
                    BuildingMaterial::SteelGlass.index()
                } else {
                    BuildingMaterial::Concrete.index()
                }
            }
            BuildingKind::Estate => (base + 1).min(BuildingMaterial::SteelGlass.index()),
            BuildingKind::House => base,
        };
        Self::from_index(idx)
    }
}

/// Industrial silhouettes used by workshops as materials and wealth improve.
/// The simulation still has one `Workshop` kind; the art reads as a forge, a
/// factory, a quarry/mine works, a warehouse or a power station without adding
/// simulation variants or atlas memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IndustrialArchetype {
    Workshop,
    Factory,
    Mine,
    Warehouse,
    PowerPlant,
}

#[allow(dead_code)]
impl IndustrialArchetype {
    const ALL: [IndustrialArchetype; 5] = [
        IndustrialArchetype::Workshop,
        IndustrialArchetype::Factory,
        IndustrialArchetype::Mine,
        IndustrialArchetype::Warehouse,
        IndustrialArchetype::PowerPlant,
    ];

    fn index(self) -> usize {
        self as usize
    }

    fn label(self) -> &'static str {
        match self {
            IndustrialArchetype::Workshop => "workshop",
            IndustrialArchetype::Factory => "factory",
            IndustrialArchetype::Mine => "mine works",
            IndustrialArchetype::Warehouse => "warehouse",
            IndustrialArchetype::PowerPlant => "power station",
        }
    }

    /// Deterministic visual evolution. Every archetype is reachable in the
    /// material × wealth matrix so the gallery and tests cover all of them.
    fn for_variant(material: BuildingMaterial, _wealth: WealthTier) -> Self {
        use BuildingMaterial::*;
        match material {
            Hide | Wattle | Thatch | Timber => IndustrialArchetype::Workshop,
            Stone => IndustrialArchetype::Mine,
            Brick => IndustrialArchetype::Factory,
            Concrete => IndustrialArchetype::Warehouse,
            SteelGlass => IndustrialArchetype::PowerPlant,
        }
    }
}

/// Agricultural silhouettes layered over the same crop plot: open fields,
/// barns, silos, irrigation works and greenhouses. Crop rows stay visible in
/// every variant so the plot still reads as farmland at map zoom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FarmArchetype {
    OpenField,
    Barn,
    Silo,
    Irrigation,
    Greenhouse,
}

#[allow(dead_code)]
impl FarmArchetype {
    const ALL: [FarmArchetype; 5] = [
        FarmArchetype::OpenField,
        FarmArchetype::Barn,
        FarmArchetype::Silo,
        FarmArchetype::Irrigation,
        FarmArchetype::Greenhouse,
    ];

    fn index(self) -> usize {
        self as usize
    }

    fn label(self) -> &'static str {
        match self {
            FarmArchetype::OpenField => "open field",
            FarmArchetype::Barn => "barn",
            FarmArchetype::Silo => "silo",
            FarmArchetype::Irrigation => "irrigation",
            FarmArchetype::Greenhouse => "greenhouse",
        }
    }

    fn for_variant(material: BuildingMaterial, wealth: WealthTier) -> Self {
        use BuildingMaterial::*;
        match material {
            Hide => FarmArchetype::OpenField,
            Wattle => {
                if wealth == WealthTier::Wealthy {
                    FarmArchetype::Barn
                } else {
                    FarmArchetype::OpenField
                }
            }
            Thatch => {
                if wealth == WealthTier::Humble {
                    FarmArchetype::OpenField
                } else {
                    FarmArchetype::Barn
                }
            }
            Timber => FarmArchetype::Barn,
            Brick => FarmArchetype::Silo,
            Stone => FarmArchetype::Irrigation,
            Concrete | SteelGlass => FarmArchetype::Greenhouse,
        }
    }
}

/// Small transparent sprites drawn above a completed building. They provide
/// construction stages, war damage and cheap climate/season flavour without
/// baking those states into every composite frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildingOverlay {
    ScaffoldLow = 0,
    ScaffoldMid,
    ScaffoldHigh,
    Crane,
    DamageCracks,
    DamageRoof,
    DamageSoot,
    Rubble,
    SnowCap,
    DustFilm,
    Moss,
    Flowers,
}

impl BuildingOverlay {
    pub const ALL: [BuildingOverlay; 12] = [
        BuildingOverlay::ScaffoldLow,
        BuildingOverlay::ScaffoldMid,
        BuildingOverlay::ScaffoldHigh,
        BuildingOverlay::Crane,
        BuildingOverlay::DamageCracks,
        BuildingOverlay::DamageRoof,
        BuildingOverlay::DamageSoot,
        BuildingOverlay::Rubble,
        BuildingOverlay::SnowCap,
        BuildingOverlay::DustFilm,
        BuildingOverlay::Moss,
        BuildingOverlay::Flowers,
    ];

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    #[allow(dead_code)]
    pub fn is_construction(self) -> bool {
        matches!(
            self,
            BuildingOverlay::ScaffoldLow
                | BuildingOverlay::ScaffoldMid
                | BuildingOverlay::ScaffoldHigh
                | BuildingOverlay::Crane
        )
    }
}

/// Visible construction phase of a building. The renderer maps simulation
/// progress (0.0..=1.0) onto these stages and draws the matching frame inside
/// the building's fixed footprint.
///
/// `Complete` is not stored as stage art: it delegates to the existing
/// material/culture/wealth building variant so a finished house is pixel
/// identical to the one drawn by `building_variant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BuildingStage {
    /// Surveyed/cleared plot: stakes, string outline and spoil.
    Plot = 0,
    /// Trench and footing: rubble, block course or rebar pad.
    Foundation,
    /// Posts, beams and rafters with light scaffolding.
    Frame,
    /// Partial walls up to the eaves with door/window openings.
    Walls,
    /// Finished walls plus a partially laid / scaffolded roof.
    Roof,
    /// Finished building frame (delegates to `building_variant_explicit`).
    Complete,
}

impl BuildingStage {
    pub const ALL: [BuildingStage; 6] = [
        BuildingStage::Plot,
        BuildingStage::Foundation,
        BuildingStage::Frame,
        BuildingStage::Walls,
        BuildingStage::Roof,
        BuildingStage::Complete,
    ];

    /// Number of stages with dedicated art. `Complete` reuses the finished
    /// building sheet instead of consuming a stage cell.
    pub const ART_STAGES: usize = 5;

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    #[allow(dead_code)]
    pub fn name(self) -> &'static str {
        match self {
            BuildingStage::Plot => "Plot",
            BuildingStage::Foundation => "Foundation",
            BuildingStage::Frame => "Frame",
            BuildingStage::Walls => "Walls",
            BuildingStage::Roof => "Roof",
            BuildingStage::Complete => "Complete",
        }
    }

    /// Thresholds are deliberately front-loaded: the plot/foundation phases
    /// take the first quarter of progress, framing and walls the middle, and
    /// the roof only wraps up in the last 20%.
    pub fn from_progress(p: f32) -> BuildingStage {
        // NaN has no meaningful stage; clamp infinities instead of punting them
        // to the plot, so an over-complete progress value lands on Complete.
        let p = if p.is_nan() { 0.0 } else { p.clamp(0.0, 1.0) };
        if p < 0.08 {
            BuildingStage::Plot
        } else if p < 0.25 {
            BuildingStage::Foundation
        } else if p < 0.50 {
            BuildingStage::Frame
        } else if p < 0.75 {
            BuildingStage::Walls
        } else if p < 0.95 {
            BuildingStage::Roof
        } else {
            BuildingStage::Complete
        }
    }
}

/// Cheap 16x20 ground/vegetation details. Tree snow frames line up exactly
/// with the existing 16x20 tree sprites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroundDetail {
    TreeSnowOak = 0,
    TreeSnowPine,
    TreeSnowPalm,
    FlowersRed,
    FlowersBlue,
    FlowersYellow,
    FlowersWhite,
    GrassTuftA,
    GrassTuftB,
    GrassDry,
    GrassLush,
    RockSmall,
    RockMossy,
    Reeds,
    LilyPad,
    Cactus,
    DesertShrub,
    MushroomRed,
    MushroomBrown,
    Wheat,
    Corn,
    Pumpkin,
    BerryBush,
}

impl GroundDetail {
    pub const ALL: [GroundDetail; 23] = [
        GroundDetail::TreeSnowOak,
        GroundDetail::TreeSnowPine,
        GroundDetail::TreeSnowPalm,
        GroundDetail::FlowersRed,
        GroundDetail::FlowersBlue,
        GroundDetail::FlowersYellow,
        GroundDetail::FlowersWhite,
        GroundDetail::GrassTuftA,
        GroundDetail::GrassTuftB,
        GroundDetail::GrassDry,
        GroundDetail::GrassLush,
        GroundDetail::RockSmall,
        GroundDetail::RockMossy,
        GroundDetail::Reeds,
        GroundDetail::LilyPad,
        GroundDetail::Cactus,
        GroundDetail::DesertShrub,
        GroundDetail::MushroomRed,
        GroundDetail::MushroomBrown,
        GroundDetail::Wheat,
        GroundDetail::Corn,
        GroundDetail::Pumpkin,
        GroundDetail::BerryBush,
    ];

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }
}

/// Borrowed view into a packed sprite sheet. Keeping UVs in the atlas lets
/// hundreds of procedural variants share a handful of GPU textures.
#[derive(Clone, Copy)]
pub struct SpriteFrame<'a> {
    pub texture: &'a TextureHandle,
    pub uv: egui::Rect,
}

/// The three outfit layers for one citizen, resolved in a single call.
pub struct OutfitFrames<'a> {
    pub age: SpriteFrame<'a>,
    pub garment: SpriteFrame<'a>,
    pub disaster: Option<SpriteFrame<'a>>,
}

/// A single GPU texture containing a regular grid of equally sized frames.
/// Every frame has transparent margins, so NEAREST sampling cannot bleed
/// neighbouring sprites when the camera zooms.
pub struct SpriteSheet {
    pub texture: TextureHandle,
    pub cell_w: usize,
    pub cell_h: usize,
    pub cols: usize,
    pub rows: usize,
}

impl SpriteSheet {
    pub fn new(
        texture: TextureHandle,
        cell_w: usize,
        cell_h: usize,
        cols: usize,
        rows: usize,
    ) -> Self {
        Self {
            texture,
            cell_w,
            cell_h,
            cols,
            rows,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cols * self.rows
    }

    pub fn frame(&self, index: usize) -> SpriteFrame<'_> {
        SpriteFrame {
            texture: &self.texture,
            uv: packed_frame_uv(self.cols, self.rows, self.cell_w, self.cell_h, index),
        }
    }
}

/// UV rect of one cell in a regular packed grid. Kept public to the crate so
/// tests can prove a layer samples its own cell instead of the whole atlas.
pub(crate) fn packed_frame_uv(
    cols: usize,
    rows: usize,
    cell_w: usize,
    cell_h: usize,
    index: usize,
) -> egui::Rect {
    let index = index.min(cols.saturating_mul(rows).saturating_sub(1));
    let col = index % cols;
    let row = index / cols;
    let width = (cols * cell_w) as f32;
    let height = (rows * cell_h) as f32;
    // Quarter-texel inset protects against linear/nearest edge sampling and
    // against GPU UV rounding bleeding a neighbouring cell in at high zoom.
    let inset = 0.25;
    let x0 = (col * cell_w) as f32;
    let y0 = (row * cell_h) as f32;
    egui::Rect::from_min_max(
        egui::pos2((x0 + inset) / width, (y0 + inset) / height),
        egui::pos2(
            (x0 + cell_w as f32 - inset) / width,
            (y0 + cell_h as f32 - inset) / height,
        ),
    )
}

// --- Packed sheet budget ----------------------------------------------------
// Building composites: 11 kinds x 8 material families x 4 cultures x 3 wealth
// = 1056 frames, plus 12 overlay/state frames in the unused tail of the same
// sheet. The two new families are `Hide` (Stone & Fire) and `Wattle`
// (Agriculture), which give primitive architecture its own atlas rows instead
// of reusing a modern material. 32 x 36 = 1152 cells leaves 84 spare cells.
// Construction stages get a small dedicated sheet (5 stages x 8 materials x 4
// cultures = 160 frames) rather than multiplying the 1056-frame building grid
// by six. The stage sheet is only 512 x 352 (176 cells, 16 spare), and
// `Complete` borrows the finished building frame so no cell is wasted on it.
// Humanoids: 384 body/outfit frames (192 outfits x 2 walk frames) + 12 heads
// + 8 hairs + 64 tools + 8 hats, plus a bounded 23-frame tail for age
// proportions (3), climate x season garments (16) and disaster residue (4).
// Details: 23 ground/vegetation frames. Four new textures in total.
pub const BUILDING_VARIANT_FRAMES: usize = 11 * 8 * 4 * 3;
pub const BUILDING_OVERLAY_FRAMES: usize = 12;
pub const BUILDING_OVERLAY_BASE: usize = BUILDING_VARIANT_FRAMES;
pub const BUILDING_SHEET_COLS: usize = 32;
pub const BUILDING_SHEET_ROWS: usize = 36;
pub const BUILDING_SHEET_FRAMES: usize = BUILDING_SHEET_COLS * BUILDING_SHEET_ROWS;
pub const BUILDING_CELL: usize = 32;

// Construction-stage sheet: 5 art stages x 8 material families x 4 culture
// tints. Stage art is intentionally generic over `BuildingKind` (it only needs
// to read as "something is being built here"); the fixed footprint matches the
// building cell so stage frames and the finished frame line up exactly.
pub const CONSTRUCTION_STAGES: usize = BuildingStage::ART_STAGES;
pub const CONSTRUCTION_STAGE_FRAMES: usize = CONSTRUCTION_STAGES * 8 * 4;
pub const CONSTRUCTION_SHEET_COLS: usize = 16;
pub const CONSTRUCTION_SHEET_ROWS: usize = 11;
pub const CONSTRUCTION_SHEET_FRAMES: usize = CONSTRUCTION_SHEET_COLS * CONSTRUCTION_SHEET_ROWS;


// Clothing/outfit matrix. Era tier x region/culture x role x wealth gives 192
// deterministic outfits, each with its own cut, palette and detailing. The
// body sheet stores two walk frames per outfit.
pub const OUTFIT_ERA_TIERS: usize = 4;
pub const OUTFIT_CULTURES: usize = 4;
pub const OUTFIT_ROLES: usize = 4;
pub const OUTFIT_WEALTH_TIERS: usize = 3;
pub const OUTFIT_VARIANTS: usize =
    OUTFIT_ERA_TIERS * OUTFIT_CULTURES * OUTFIT_ROLES * OUTFIT_WEALTH_TIERS;

pub const HUMAN_BODY_FRAMES: usize = OUTFIT_VARIANTS * 2;
pub const HUMAN_HEAD_BASE: usize = HUMAN_BODY_FRAMES;
/// Four face shapes x three facial-hair levels (clean, moustache/stubble,
/// full beard).
pub const HUMAN_HEAD_FRAMES: usize = 12;
pub const HUMAN_HAIR_BASE: usize = HUMAN_HEAD_BASE + HUMAN_HEAD_FRAMES;
pub const HUMAN_HAIR_FRAMES: usize = 8;
pub const HUMAN_TOOL_BASE: usize = HUMAN_HAIR_BASE + HUMAN_HAIR_FRAMES;
pub const HUMAN_TOOL_FRAMES: usize = 4 * 4 * 2 * 2;
pub const HUMAN_HAT_BASE: usize = HUMAN_TOOL_BASE + HUMAN_TOOL_FRAMES;
pub const HUMAN_HAT_FRAMES: usize = 8;
/// Age-proportion overlays: child, adult, elder.
pub const HUMAN_AGE_BASE: usize = HUMAN_HAT_BASE + HUMAN_HAT_FRAMES;
pub const HUMAN_AGE_FRAMES: usize = AGE_VARIANT_FRAMES;
/// Climate x season garments, season-major: season * 4 + climate.
pub const HUMAN_GARMENT_BASE: usize = HUMAN_AGE_BASE + HUMAN_AGE_FRAMES;
pub const HUMAN_GARMENT_FRAMES: usize = GARMENT_VARIANT_FRAMES;
/// Disaster residue: soot, flood mud, fire scorch, snowstorm gear.
pub const HUMAN_DISASTER_BASE: usize = HUMAN_GARMENT_BASE + HUMAN_GARMENT_FRAMES;
pub const HUMAN_DISASTER_FRAMES: usize = DISASTER_VARIANT_FRAMES;
pub const HUMAN_SHEET_FRAMES: usize = HUMAN_DISASTER_BASE + HUMAN_DISASTER_FRAMES;
/// Bounded-growth guard for the whole outfit tail.
pub const HUMAN_OUTFIT_TAIL_FRAMES: usize = HUMAN_SHEET_FRAMES - HUMAN_HAT_BASE - HUMAN_HAT_FRAMES;
pub const HUMAN_CELL_W: usize = 20;
pub const HUMAN_CELL_H: usize = 24;
pub const HUMAN_SHEET_COLS: usize = 51;
pub const HUMAN_SHEET_ROWS: usize = 16;

pub const DETAIL_CELL_W: usize = 16;
pub const DETAIL_CELL_H: usize = 20;
pub const DETAIL_SHEET_COLS: usize = 16;
pub const DETAIL_SHEET_ROWS: usize = 4;
pub const DETAIL_SHEET_FRAMES: usize = DETAIL_SHEET_COLS * DETAIL_SHEET_ROWS;

#[inline]
fn culture_index(cult: CultureStyle) -> usize {
    cult as usize
}

#[inline]
fn building_kind_index(kind: BuildingKind) -> usize {
    match kind {
        BuildingKind::Hearth => 0,
        BuildingKind::Hut => 1,
        BuildingKind::House => 2,
        BuildingKind::Estate => 3,
        BuildingKind::FarmPlot => 4,
        BuildingKind::Barn => 4,
        BuildingKind::Clinic => 5,
        BuildingKind::Academy => 6,
        BuildingKind::Workshop => 7,
        BuildingKind::Lab => 8,
        BuildingKind::Launchpad => 9,
        BuildingKind::Market => 10,
    }
}

#[inline]
fn building_frame_index(
    kind: BuildingKind,
    material: BuildingMaterial,
    cult: CultureStyle,
    wealth: WealthTier,
) -> usize {
    ((building_kind_index(kind) * BuildingMaterial::ALL.len() + material.index()) * 4
        + culture_index(cult))
        * 3
        + wealth.index()
}

/// Stage art is indexed by stage x material x culture. Kind and wealth are
/// deliberately not part of the key: a shared construction footprint serves
/// every building, and the finished frame (which *is* kind/wealth aware) takes
/// over at `Complete`.
#[inline]
fn construction_frame_index(
    stage: BuildingStage,
    material: BuildingMaterial,
    cult: CultureStyle,
) -> usize {
    debug_assert!(stage != BuildingStage::Complete);
    (stage.index() * BuildingMaterial::ALL.len() + material.index()) * 4 + culture_index(cult)
}


#[inline]
fn era_visual_tier(era: TechEra) -> usize {
    match era {
        TechEra::StoneAndFire => 0,
        TechEra::Agriculture | TechEra::Medicine => 1,
        TechEra::Metallurgy | TechEra::WritingAndSchools => 2,
        TechEra::Engineering | TechEra::Computing | TechEra::Aerospace => 3,
    }
}

#[inline]
fn role_index(role: CitizenRole) -> usize {
    role as usize
}

#[inline]
fn humanoid_body_index(
    tier: usize,
    cult: CultureStyle,
    role: CitizenRole,
    wealth: WealthTier,
    frame: usize,
) -> usize {
    ((((tier.min(3) * 4 + culture_index(cult)) * 4 + role_index(role)) * 3 + wealth.index()) * 2)
        + (frame & 1)
}

#[inline]
fn humanoid_tool_index(tier: usize, role: CitizenRole, has_tool: bool, frame: usize) -> usize {
    (((tier.min(3) * 4 + role_index(role)) * 2 + usize::from(has_tool)) * 2) + (frame & 1)
}

#[inline]
fn humanoid_garment_index(climate: ClimateBand, season: Season) -> usize {
    season.index() * ClimateBand::ALL.len() + climate.index()
}

fn humanoid_hat_index(era: TechEra, role: CitizenRole, wealth: WealthTier) -> Option<usize> {
    let tier = era_visual_tier(era);
    match role {
        CitizenRole::Builder => {
            if tier >= 3 {
                Some(0)
            } else if tier >= 1 {
                Some(1)
            } else {
                None
            }
        }
        CitizenRole::Forager => {
            if tier >= 1 {
                Some(if wealth == WealthTier::Wealthy { 7 } else { 2 })
            } else {
                None
            }
        }
        CitizenRole::Scholar => {
            if tier >= 2 {
                Some(3)
            } else if tier >= 1 {
                Some(4)
            } else {
                None
            }
        }
        CitizenRole::Healer => {
            if tier >= 3 {
                Some(5)
            } else {
                Some(4)
            }
        }
    }
}

/// Silhouette family of a garment. Profession and era pick the cut, culture
/// and wealth pick the fabric, trim and detailing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GarmentKind {
    /// Stone-age hide/pelt wrap, often baring one shoulder.
    Pelt,
    /// Simple woven tunic with a belt.
    Tunic,
    /// Work apron and tool loops over a shirt.
    Apron,
    /// Long robe with a stole and wide sleeves.
    Robe,
    /// Tailored coat/jacket with lapels and pockets.
    Coat,
}

impl GarmentKind {
    pub fn name(self) -> &'static str {
        match self {
            GarmentKind::Pelt => "Pelt Wrap",
            GarmentKind::Tunic => "Woven Tunic",
            GarmentKind::Apron => "Work Apron",
            GarmentKind::Robe => "Long Robe",
            GarmentKind::Coat => "Tailored Coat",
        }
    }
}

/// Fully-derived deterministic outfit recipe. The same era/culture/role/
/// wealth inputs always produce the same recipe, and every distinct recipe
/// owns its own cell in the packed humanoid sheet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutfitSpec {
    pub index: usize,
    pub era_tier: usize,
    pub culture: CultureStyle,
    pub role: CitizenRole,
    pub garment: GarmentKind,
    pub base: [u8; 4],
    pub accent: [u8; 4],
    pub trim: [u8; 4],
    pub lower: [u8; 4],
    pub boots: [u8; 4],
    pub skin: [u8; 4],
    /// Lowest row covered by the garment skirt/coat tails.
    pub hem: i32,
    /// Deterministic sub-style in 0..4 used for stripes, patches and trim.
    pub detail: usize,
    pub long_sleeve: bool,
    pub cape: bool,
    pub pauldron: bool,
    pub sash: bool,
    pub satchel: bool,
    pub apron: bool,
    pub high_collar: bool,
    pub insignia: Option<[u8; 4]>,
}

impl OutfitSpec {
    /// Stable, human-readable descriptor. Kept as a `String` because it mixes
    /// the era-independent garment name with culture/wealth qualifiers.
    pub fn descriptor(&self) -> String {
        format!(
            "{} {} {} ({}, {})",
            self.culture.name(),
            self.role.name(),
            self.garment.name(),
            ["Humble", "Comfortable", "Wealthy"][self.index % 3],
            ["stone", "woven", "crafted", "modern"][self.era_tier % 4]
        )
    }
}

/// Deterministic outfit selection used by the renderer, previews and tests.
pub fn select_outfit(
    era: TechEra,
    cult: CultureStyle,
    role: CitizenRole,
    wealth: WealthTier,
) -> OutfitSpec {
    outfit_spec(era_visual_tier(era), cult, role, wealth)
}

/// Exposed outfit index (0..OUTFIT_VARIANTS) for callers that need a stable
/// catalog id. The two walk frames of an outfit share this index; use
/// `humanoid_body_index` when a specific packed-sheet frame is required.
#[inline]
pub fn outfit_index(
    era: TechEra,
    cult: CultureStyle,
    role: CitizenRole,
    wealth: WealthTier,
) -> usize {
    humanoid_body_index(era_visual_tier(era), cult, role, wealth, 0) / 2
}

fn clothing_culture_palette(
    cult: CultureStyle,
) -> ([u8; 4], [u8; 4], [u8; 4]) {
    // (main cloth, accent cloth, exposed skin)
    match cult {
        CultureStyle::Timberland => (
            rgba(86, 132, 78),
            rgba(174, 132, 74),
            rgba(222, 178, 144),
        ),
        CultureStyle::Sunstone => (
            rgba(208, 164, 92),
            rgba(198, 88, 58),
            rgba(186, 128, 86),
        ),
        CultureStyle::Verdant => (
            rgba(96, 158, 104),
            rgba(222, 190, 78),
            rgba(206, 154, 114),
        ),
        CultureStyle::Highland => (
            rgba(94, 126, 166),
            rgba(224, 214, 196),
            rgba(236, 202, 180),
        ),
    }
}

fn outfit_spec(
    tier: usize,
    cult: CultureStyle,
    role: CitizenRole,
    wealth: WealthTier,
) -> OutfitSpec {
    let tier = tier.min(OUTFIT_ERA_TIERS - 1);
    let wealth_i = wealth.index();
    let index = ((tier * OUTFIT_CULTURES + culture_index(cult)) * OUTFIT_ROLES
        + role_index(role))
        * OUTFIT_WEALTH_TIERS
        + wealth_i;
    let combo_key = index as u64;
    let detail = (variant_hash(combo_key) & 3) as usize;

    let (culture_cloth, culture_accent, skin) = clothing_culture_palette(cult);

    // Era and role drive the garment cut.
    let garment = match (tier, role) {
        (0, _) => GarmentKind::Pelt,
        (1, CitizenRole::Builder) => GarmentKind::Apron,
        (1, _) => GarmentKind::Tunic,
        (2, CitizenRole::Builder) => GarmentKind::Apron,
        (2, CitizenRole::Scholar | CitizenRole::Healer) => GarmentKind::Robe,
        (2, _) => GarmentKind::Tunic,
        (_, CitizenRole::Builder) => GarmentKind::Coat,
        (_, CitizenRole::Forager) => GarmentKind::Coat,
        (_, CitizenRole::Scholar | CitizenRole::Healer) => GarmentKind::Robe,
    };

    // Role tints the base fabric so a forager, builder, scholar and healer
    // remain readable as silhouettes even when wealth/culture match.
    let role_tint = match role {
        CitizenRole::Forager => rgba(108, 146, 76),
        CitizenRole::Builder => rgba(154, 108, 66),
        CitizenRole::Scholar => rgba(72, 96, 154),
        CitizenRole::Healer => rgba(226, 234, 228),
    };
    let role_mix = match role {
        CitizenRole::Forager => 0.26,
        CitizenRole::Builder => 0.34,
        CitizenRole::Scholar => 0.46,
        CitizenRole::Healer => 0.62,
    };
    let mut base = mix(culture_cloth, role_tint, role_mix);
    let mut accent = mix(culture_accent, role_tint, 0.18);
    if tier == 0 {
        // Rough hide dominates the stone age; culture survives in the trim.
        base = mix(rgba(150, 106, 66), culture_cloth, 0.22);
        accent = mix(rgba(98, 68, 46), culture_accent, 0.20);
    } else if tier >= 3 {
        // Modern garments are slightly desaturated, like dyed technical cloth.
        base = mix(base, rgba(196, 202, 210), 0.10);
        accent = mix(accent, rgba(226, 234, 240), 0.12);
    }
    // Wealth changes the fabric lustre and the amount of trim.
    base = match wealth {
        WealthTier::Humble => shade(base, 0.9),
        WealthTier::Comfortable => base,
        WealthTier::Wealthy => mix(base, rgba(246, 234, 196), 0.12),
    };
    let trim = match wealth {
        WealthTier::Humble => shade(accent, 0.74),
        WealthTier::Comfortable => rgba(212, 178, 92),
        WealthTier::Wealthy => rgba(248, 216, 112),
    };
    let lower = match tier {
        0 => rgba(132, 94, 62),
        1 => rgba(104, 88, 68),
        2 => rgba(80, 78, 90),
        _ => rgba(70, 84, 104),
    };
    let boots = match tier {
        0 => rgba(100, 70, 46),
        1 => rgba(88, 64, 44),
        _ => rgba(58, 54, 60),
    };
    let insignia = match role {
        CitizenRole::Healer => Some(rgba(206, 66, 76)),
        CitizenRole::Scholar => Some(if tier >= 2 {
            rgba(78, 178, 214)
        } else {
            rgba(218, 184, 88)
        }),
        CitizenRole::Builder => (tier >= 2).then_some(rgba(230, 158, 58)),
        CitizenRole::Forager => (tier >= 2).then_some(rgba(112, 196, 120)),
    };
    let hem = match garment {
        GarmentKind::Pelt => 14 + (index % 2) as i32,
        GarmentKind::Tunic => 15,
        GarmentKind::Apron => 16,
        GarmentKind::Coat => 17,
        GarmentKind::Robe => 18 + (tier >= 2) as i32,
    };

    OutfitSpec {
        index,
        era_tier: tier,
        culture: cult,
        role,
        garment,
        base,
        accent,
        trim,
        lower,
        boots,
        skin,
        hem,
        detail,
        long_sleeve: matches!(garment, GarmentKind::Robe | GarmentKind::Coat)
            || matches!(role, CitizenRole::Scholar | CitizenRole::Healer),
        cape: wealth == WealthTier::Wealthy
            && (tier >= 1 || cult == CultureStyle::Highland),
        pauldron: role == CitizenRole::Builder && tier >= 2,
        sash: matches!(cult, CultureStyle::Sunstone | CultureStyle::Verdant),
        satchel: matches!(role, CitizenRole::Forager | CitizenRole::Healer),
        apron: garment == GarmentKind::Apron,
        high_collar: matches!(garment, GarmentKind::Coat | GarmentKind::Robe),
        insignia,
    }
}

/// Stable small hash for per-building/per-citizen visual choices.
pub fn variant_hash(seed: u64) -> u32 {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    (x ^ (x >> 31)) as u32
}

pub struct SpriteAtlas {
    // Wildlife 2-frame sprites [species_idx][frame]
    pub wildlife: Vec<[TextureHandle; 2]>,
    // Humanoid base sprites [era_tier 0..5][culture 0..4][frame 0..2]
    pub humanoids: Vec<Vec<[TextureHandle; 2]>>,
    // Buildings [building_kind 0..11][culture 0..4]
    pub buildings: Vec<Vec<TextureHandle>>,
    // Trees [0=oak, 1=pine, 2=palm]
    pub trees: [TextureHandle; 3],
    // Emotes [0=!, 1=idea, 2=love, 3=build, 4=sick, 5=harvest, 6=trade, 7=study]
    pub emotes: [TextureHandle; 8],
    // Trade Caravan Wagon [frame 0..2]
    pub caravan: [TextureHandle; 2],
    /// Haulers that are not carts: porters, travois, pack animals, trucks.
    /// Indexed by [`SpriteAtlas::hauler_index`], two walk frames each.
    pub haulers: [[TextureHandle; 2]; 4],
    // Rockets [0=earth_rocket, 1=space_ship]
    pub rockets: [TextureHandle; 2],
    // Planet pixel-art sprites [body_idx 0..8]
    pub planets: Vec<TextureHandle>,
    pub mars_terra_overlay: TextureHandle,

    // Packed procedural variants. These four sheets replace what would
    // otherwise be over a thousand individual GPU textures.
    pub building_variants: SpriteSheet,
    pub construction_stages: SpriteSheet,
    pub humanoid_parts: SpriteSheet,
    pub ground_details: SpriteSheet,
}

impl SpriteAtlas {
    /// Texture row in `haulers` for a caravan mode, or `None` for a cart,
    /// which keeps its own sprite.
    pub fn hauler_index(mode: crate::sim::transport_tech::HaulStage) -> Option<usize> {
        use crate::sim::transport_tech::HaulStage;
        match mode {
            HaulStage::Carry => Some(0),
            HaulStage::Travois => Some(1),
            HaulStage::PackAnimal => Some(2),
            HaulStage::Truck => Some(3),
            _ => None,
        }
    }

    pub fn build(ctx: &egui::Context) -> Self {
        debug_assert_eq!(BUILDING_VARIANT_FRAMES, 1056);
        debug_assert!(BUILDING_VARIANT_FRAMES + BUILDING_OVERLAY_FRAMES <= BUILDING_SHEET_FRAMES);
        debug_assert_eq!(CONSTRUCTION_STAGE_FRAMES, 160);
        debug_assert!(CONSTRUCTION_STAGE_FRAMES <= CONSTRUCTION_SHEET_FRAMES);
        debug_assert!(HUMAN_SHEET_FRAMES <= HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS);
        debug_assert_eq!(
            HUMAN_OUTFIT_TAIL_FRAMES,
            crate::ui::outfit_variants::OUTFIT_ATLAS_FRAMES
        );
        debug_assert!(
            HUMAN_OUTFIT_TAIL_FRAMES
                <= crate::ui::outfit_variants::OUTFIT_ATLAS_FRAME_BUDGET
        );
        debug_assert!(GroundDetail::ALL.len() <= DETAIL_SHEET_FRAMES);

        let outline = [18, 16, 22, 255];
        // Creatures use a warm, hue-shifted ink instead of near-black. At the
        // 8-14 px on-screen sizes a pure black 1 px ring eats the silhouette
        // and turns small fauna/citizens into dark blobs.
        let creature_outline = [54, 42, 42, 255];

        // 1. Wildlife 18x16 sprites (2 animation frames each).
        // Bounded atlas cells, indexed by `Species::index()`:
        //   0 Deer, 1 Bison, 2 Boar, 3 Wolf, 4 Bear, 5 Eagle, 6 Fish,
        //   7 Hare, 8 Elk, 9 Fox, 10 Cougar, 11 Vulture, 12 Seal, 13 Crab.
        // Every cell is one 18x16 canvas with frame 0 and frame 1.
        let species_list = Species::ALL;
        let mut wildlife = Vec::with_capacity(species_list.len());
        for (si, &sp) in species_list.iter().enumerate() {
            let f0 = make_animal_sprite(sp, 0, creature_outline)
                .to_texture(ctx, &format!("w_{}_0", si));
            let f1 = make_animal_sprite(sp, 1, creature_outline)
                .to_texture(ctx, &format!("w_{}_1", si));
            wildlife.push([f0, f1]);
        }

        // 2. Humanoid 16x22 sprites across 5 visual outfit tiers x 4 cultures x 2 walk frames
        let cultures = [
            CultureStyle::Timberland,
            CultureStyle::Sunstone,
            CultureStyle::Verdant,
            CultureStyle::Highland,
        ];
        let mut humanoids = Vec::with_capacity(5);
        for tier in 0..5 {
            let mut cult_vec = Vec::with_capacity(4);
            for (ci, &cult) in cultures.iter().enumerate() {
                let h0 = make_humanoid_sprite(tier, cult, 0, creature_outline)
                    .to_texture(ctx, &format!("hum_{}_{}_0", tier, ci));
                let h1 = make_humanoid_sprite(tier, cult, 1, creature_outline)
                    .to_texture(ctx, &format!("hum_{}_{}_1", tier, ci));
                cult_vec.push([h0, h1]);
            }
            humanoids.push(cult_vec);
        }

        // 3. Buildings 24x24 / 32x32 pixel-art sprites across 10 kinds x 4 cultures
        let b_kinds = [
            BuildingKind::Hearth,
            BuildingKind::Hut,
            BuildingKind::House,
            BuildingKind::Estate,
            BuildingKind::FarmPlot,
            BuildingKind::Clinic,
            BuildingKind::Academy,
            BuildingKind::Workshop,
            BuildingKind::Lab,
            BuildingKind::Launchpad,
            BuildingKind::Market,
        ];
        let mut buildings = Vec::with_capacity(b_kinds.len());
        for (bi, &bk) in b_kinds.iter().enumerate() {
            let mut cvec = Vec::with_capacity(4);
            for (ci, &cult) in cultures.iter().enumerate() {
                let tex = make_building_sprite(bk, cult, outline)
                    .to_texture(ctx, &format!("bld_{}_{}", bi, ci));
                cvec.push(tex);
            }
            buildings.push(cvec);
        }

        // 4. Trees (Oak, Pine, Palm) 16x20
        let trees = [
            make_tree_sprite(0, outline).to_texture(ctx, "tree_oak"),
            make_tree_sprite(1, outline).to_texture(ctx, "tree_pine"),
            make_tree_sprite(2, outline).to_texture(ctx, "tree_palm"),
        ];

        // 5. Reaction Emotes 10x10
        let emotes = [
            make_emote_sprite(0).to_texture(ctx, "em_alert"),
            make_emote_sprite(1).to_texture(ctx, "em_idea"),
            make_emote_sprite(2).to_texture(ctx, "em_love"),
            make_emote_sprite(3).to_texture(ctx, "em_build"),
            make_emote_sprite(4).to_texture(ctx, "em_sick"),
            make_emote_sprite(5).to_texture(ctx, "em_harvest"),
            make_emote_sprite(6).to_texture(ctx, "em_trade"),
            make_emote_sprite(7).to_texture(ctx, "em_study"),
        ];

        // 6. Trade Caravan Wagons 20x16
        let caravan = [
            make_caravan_sprite(0, outline).to_texture(ctx, "caravan_0"),
            make_caravan_sprite(1, outline).to_texture(ctx, "caravan_1"),
        ];
        let haulers = [
            [
                make_hauler_sprite(0, 0, outline).to_texture(ctx, "hauler_porter_0"),
                make_hauler_sprite(0, 1, outline).to_texture(ctx, "hauler_porter_1"),
            ],
            [
                make_hauler_sprite(1, 0, outline).to_texture(ctx, "hauler_travois_0"),
                make_hauler_sprite(1, 1, outline).to_texture(ctx, "hauler_travois_1"),
            ],
            [
                make_hauler_sprite(2, 0, outline).to_texture(ctx, "hauler_pack_0"),
                make_hauler_sprite(2, 1, outline).to_texture(ctx, "hauler_pack_1"),
            ],
            [
                make_hauler_sprite(3, 0, outline).to_texture(ctx, "hauler_truck_0"),
                make_hauler_sprite(3, 1, outline).to_texture(ctx, "hauler_truck_1"),
            ],
        ];

        // 7. Rockets 16x24
        let rockets = [
            make_rocket_sprite(true, outline).to_texture(ctx, "rocket_liftoff"),
            make_rocket_sprite(false, outline).to_texture(ctx, "rocket_space"),
        ];

        // 8. Pixel-Art Celestial Bodies (48x48)
        let mut planets = Vec::with_capacity(8);
        for bi in 0..8 {
            planets.push(make_planet_sprite(bi).to_texture(ctx, &format!("planet_px_{}", bi)));
        }
        let mars_terra_overlay = make_mars_terra_sprite().to_texture(ctx, "mars_terra_px");

        // 9. Packed procedural variant sheets: all new era/culture/wealth/
        // material and construction-stage art lives in four textures instead
        // of hundreds.
        let building_variants = build_building_variant_sheet(ctx, outline);
        let construction_stages = build_construction_stage_sheet(ctx, outline);
        let humanoid_parts = build_humanoid_part_sheet(ctx, creature_outline);
        let ground_details = build_ground_detail_sheet(ctx, outline);

        Self {
            wildlife,
            humanoids,
            buildings,
            trees,
            emotes,
            caravan,
            haulers,
            rockets,
            planets,
            mars_terra_overlay,
            building_variants,
            construction_stages,
            humanoid_parts,
            ground_details,
        }
    }

    pub fn wildlife_tex(&self, sp: Species, frame: usize) -> &TextureHandle {
        let idx = sp.index();
        debug_assert!(idx < self.wildlife.len(), "wildlife atlas cell out of range");
        &self.wildlife[idx.min(self.wildlife.len() - 1)][frame % 2]
    }

    pub fn humanoid_tex(&self, era: TechEra, cult: CultureStyle, frame: usize) -> &TextureHandle {
        let tier = era_visual_tier(era);
        let ci = culture_index(cult);
        &self.humanoids[tier][ci][frame % 2]
    }

    pub fn astronaut_tex(&self, frame: usize) -> &TextureHandle {
        &self.humanoids[4][3][frame % 2]
    }

    /// Legacy single-texture API. Kept so menu dioramas and external callers
    /// continue to work unchanged.
    pub fn building_tex(&self, kind: BuildingKind, cult: CultureStyle) -> &TextureHandle {
        &self.buildings[building_kind_index(kind)][culture_index(cult)]
    }

    /// Era/culture/wealth-aware building frame. Material is derived from the
    /// era and wealth, then corrected per building kind (hearths are stone,
    /// farms are timber/greenhouses, labs are concrete/steel-glass, ...).
    pub fn building_variant(
        &self,
        kind: BuildingKind,
        era: TechEra,
        cult: CultureStyle,
        wealth: WealthTier,
    ) -> SpriteFrame<'_> {
        let material = BuildingMaterial::for_building(kind, era, wealth);
        self.building_variant_explicit(kind, material, cult, wealth)
    }

    /// Explicit material override for previews/tests and future biomes where
    /// a settlement imports stone or glass regardless of its own era.
    pub fn building_variant_explicit(
        &self,
        kind: BuildingKind,
        material: BuildingMaterial,
        cult: CultureStyle,
        wealth: WealthTier,
    ) -> SpriteFrame<'_> {
        self.building_variants
            .frame(building_frame_index(kind, material, cult, wealth))
    }

    #[allow(dead_code)]
    pub fn building_material(
        &self,
        kind: BuildingKind,
        era: TechEra,
        wealth: WealthTier,
    ) -> BuildingMaterial {
        BuildingMaterial::for_building(kind, era, wealth)
    }

    pub fn building_overlay(&self, overlay: BuildingOverlay) -> SpriteFrame<'_> {
        self.building_variants
            .frame(BUILDING_OVERLAY_BASE + overlay.index())
    }

    /// Low/mid/high scaffold + crane selection from real construction progress.
    pub fn construction_overlay(&self, progress: f32) -> SpriteFrame<'_> {
        let overlay = if progress < 0.25 {
            BuildingOverlay::Crane
        } else if progress < 0.50 {
            BuildingOverlay::ScaffoldLow
        } else if progress < 0.80 {
            BuildingOverlay::ScaffoldMid
        } else {
            BuildingOverlay::ScaffoldHigh
        };
        self.building_overlay(overlay)
    }

    /// Art for one progressive construction stage inside the building's fixed
    /// footprint. `culture`/`wealth` are plain indices (as stored by the
    /// simulation); out-of-range values wrap defensively. `Complete` delegates
    /// to the existing finished building selector, so the last frame matches
    /// `building_variant_explicit` pixel for pixel.
    pub fn construction_frame(
        &self,
        kind: BuildingKind,
        material: BuildingMaterial,
        culture: usize,
        wealth: usize,
        stage: BuildingStage,
    ) -> SpriteFrame<'_> {
        let cult = ALL_CULTURES[culture % ALL_CULTURES.len()];
        let wealth = WealthTier::ALL[wealth % WealthTier::ALL.len()];
        match stage {
            BuildingStage::Complete => {
                self.building_variant_explicit(kind, material, cult, wealth)
            }
            _ => self
                .construction_stages
                .frame(construction_frame_index(stage, material, cult)),
        }
    }

    /// Headless outfit layer: era tier x culture x role x wealth x walk frame.
    pub fn humanoid_body(
        &self,
        era: TechEra,
        cult: CultureStyle,
        role: CitizenRole,
        wealth: WealthTier,
        frame: usize,
    ) -> SpriteFrame<'_> {
        self.humanoid_parts.frame(humanoid_body_index(
            era_visual_tier(era),
            cult,
            role,
            wealth,
            frame,
        ))
    }

    /// Deterministic outfit recipe behind a body layer. Callers that need
    /// labels or palette chips (previews, tooltips) can share the exact same
    /// selection the renderer uses.
    pub fn humanoid_outfit(
        &self,
        era: TechEra,
        cult: CultureStyle,
        role: CitizenRole,
        wealth: WealthTier,
    ) -> OutfitSpec {
        select_outfit(era, cult, role, wealth)
    }

    /// Grayscale head with baked eyes/brows/mouth. Tint with the citizen's
    /// genome skin tone: dark facial pixels stay dark under multiply tint.
    pub fn humanoid_head(&self, style: usize) -> SpriteFrame<'_> {
        self.humanoid_parts
            .frame(HUMAN_HEAD_BASE + style % HUMAN_HEAD_FRAMES)
    }

    /// Grayscale hair. Tint with the citizen's genome hair colour (blended
    /// toward grey with age).
    pub fn humanoid_hair(&self, style: usize) -> SpriteFrame<'_> {
        self.humanoid_parts
            .frame(HUMAN_HAIR_BASE + style % HUMAN_HAIR_FRAMES)
    }

    pub fn humanoid_tool(
        &self,
        era: TechEra,
        role: CitizenRole,
        has_tool: bool,
        frame: usize,
    ) -> SpriteFrame<'_> {
        self.humanoid_parts.frame(
            HUMAN_TOOL_BASE + humanoid_tool_index(era_visual_tier(era), role, has_tool, frame),
        )
    }

    /// Role/era headwear. Returns None for stone-age or uncovered roles.
    pub fn humanoid_hat(
        &self,
        era: TechEra,
        role: CitizenRole,
        wealth: WealthTier,
    ) -> Option<SpriteFrame<'_>> {
        let hat = humanoid_hat_index(era, role, wealth)?;
        Some(
            self.humanoid_parts
                .frame(HUMAN_HAT_BASE + hat % HUMAN_HAT_FRAMES),
        )
    }

    /// Age-proportion overlay (child overalls, adult belt, elder shawl/robe).
    pub fn humanoid_age(&self, stage: AgeStage) -> SpriteFrame<'_> {
        self.humanoid_parts
            .frame(HUMAN_AGE_BASE + stage.index().min(HUMAN_AGE_FRAMES - 1))
    }

    /// Climate palette x season garment (coat, cloak, shawl or light vest).
    pub fn humanoid_garment(
        &self,
        climate: ClimateBand,
        season: Season,
    ) -> SpriteFrame<'_> {
        self.humanoid_parts.frame(
            HUMAN_GARMENT_BASE + humanoid_garment_index(climate, season).min(HUMAN_GARMENT_FRAMES - 1),
        )
    }

    /// Disaster residue; `Clean` returns `None` so no extra quad is submitted.
    pub fn humanoid_disaster(&self, overlay: DisasterOverlay) -> Option<SpriteFrame<'_>> {
        overlay.atlas_index().map(|slot| {
            self.humanoid_parts
                .frame(HUMAN_DISASTER_BASE + slot.min(HUMAN_DISASTER_FRAMES - 1))
        })
    }

    /// Resolve every outfit layer for a deterministic [`OutfitVariant`].
    pub fn outfit_frames(&self, variant: &OutfitVariant) -> OutfitFrames<'_> {
        OutfitFrames {
            age: self.humanoid_age(variant.age),
            garment: self.humanoid_garment(variant.climate, variant.season),
            disaster: self.humanoid_disaster(variant.disaster),
        }
    }

    pub fn ground_detail(&self, detail: GroundDetail) -> SpriteFrame<'_> {
        self.ground_details.frame(detail.index())
    }

    /// Snow overlay aligned with the legacy 16x20 tree sprites.
    pub fn tree_snow(&self, tree_kind: usize) -> SpriteFrame<'_> {
        let detail = match tree_kind {
            1 => GroundDetail::TreeSnowPine,
            2 => GroundDetail::TreeSnowPalm,
            _ => GroundDetail::TreeSnowOak,
        };
        self.ground_detail(detail)
    }

    /// Debug contact sheet. It is intentionally not wired into normal play;
    /// any future Art/Preview window can call this directly.
    #[allow(dead_code)]
    pub fn preview_gallery(&self, ui: &mut egui::Ui) {
        let (rect, _) = ui.allocate_exact_size(egui::Vec2::new(880.0, 560.0), egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(14, 18, 24));
        painter.text(
            rect.left_top() + egui::Vec2::new(10.0, 8.0),
            egui::Align2::LEFT_TOP,
            "PROCEDURAL SPRITE GALLERY  -  buildings by kind x material (wealthy, Timberland), humanoid layers, ground details",
            egui::FontId::proportional(10.0),
            egui::Color32::from_rgb(168, 196, 224),
        );

        let kinds = ALL_BUILDING_KINDS;
        let cell = 38.0;
        let x0 = rect.left() + 78.0;
        let y0 = rect.top() + 30.0;
        for (mi, &mat) in BuildingMaterial::ALL.iter().enumerate() {
            painter.text(
                egui::Pos2::new(x0 + mi as f32 * cell + cell * 0.5, y0 - 3.0),
                egui::Align2::CENTER_BOTTOM,
                mat.name(),
                egui::FontId::proportional(8.0),
                egui::Color32::from_gray(190),
            );
        }
        for (ki, &kind) in kinds.iter().enumerate() {
            painter.text(
                egui::Pos2::new(x0 - 6.0, y0 + ki as f32 * cell + cell * 0.5),
                egui::Align2::RIGHT_CENTER,
                building_label(kind),
                egui::FontId::proportional(8.5),
                egui::Color32::from_gray(205),
            );
            for (mi, &mat) in BuildingMaterial::ALL.iter().enumerate() {
                let frame = self.building_variant_explicit(
                    kind,
                    mat,
                    CultureStyle::Timberland,
                    WealthTier::Wealthy,
                );
                painter.image(
                    frame.texture.id(),
                    egui::Rect::from_center_size(
                        egui::Pos2::new(
                            x0 + mi as f32 * cell + cell * 0.5,
                            y0 + ki as f32 * cell + cell * 0.5,
                        ),
                        egui::Vec2::splat(34.0),
                    ),
                    frame.uv,
                    egui::Color32::WHITE,
                );
            }
        }

        // Humanoids: four era tiers x four roles x three wealth bands.
        let hx = rect.left() + 340.0;
        let hy = rect.top() + 42.0;
        let mut n = 0;
        for era in [
            TechEra::StoneAndFire,
            TechEra::Agriculture,
            TechEra::Metallurgy,
            TechEra::Engineering,
        ] {
            for role in [
                CitizenRole::Forager,
                CitizenRole::Builder,
                CitizenRole::Scholar,
                CitizenRole::Healer,
            ] {
                for wealth in WealthTier::ALL {
                    let col = n % 12;
                    let row = n / 12;
                    n += 1;
                    let p = egui::Pos2::new(
                        hx + col as f32 * 44.0 + 18.0,
                        hy + row as f32 * 78.0 + 30.0,
                    );
                    let size = egui::Vec2::new(20.0, 28.0);
                    let r = egui::Rect::from_center_size(p, size);
                    let body = self.humanoid_body(era, CultureStyle::Timberland, role, wealth, 0);
                    painter.image(body.texture.id(), r, body.uv, egui::Color32::WHITE);
                    let head = self.humanoid_head(0);
                    painter.image(
                        head.texture.id(),
                        r,
                        head.uv,
                        egui::Color32::from_rgb(222, 178, 144),
                    );
                    if let Some(hat) = self.humanoid_hat(era, role, wealth) {
                        painter.image(hat.texture.id(), r, hat.uv, egui::Color32::WHITE);
                    } else {
                        let hair = self.humanoid_hair((n % 8) as usize);
                        painter.image(
                            hair.texture.id(),
                            r,
                            hair.uv,
                            egui::Color32::from_rgb(78, 48, 30),
                        );
                    }
                    let tool = self.humanoid_tool(era, role, wealth != WealthTier::Humble, 0);
                    painter.image(tool.texture.id(), r, tool.uv, egui::Color32::WHITE);
                }
            }
        }

        // Ground detail strip.
        let dx = rect.left() + 12.0;
        let dy = rect.bottom() - 38.0;
        for (i, &detail) in GroundDetail::ALL.iter().enumerate() {
            let frame = self.ground_detail(detail);
            painter.image(
                frame.texture.id(),
                egui::Rect::from_center_size(
                    egui::Pos2::new(dx + i as f32 * 22.0 + 8.0, dy),
                    egui::Vec2::new(16.0, 20.0),
                ),
                frame.uv,
                egui::Color32::WHITE,
            );
        }
    }

    pub fn emote_tex(&self, em: ReactionEmote) -> Option<&TextureHandle> {
        match em {
            ReactionEmote::None => None,
            ReactionEmote::Alert => Some(&self.emotes[0]),
            ReactionEmote::Discovery => Some(&self.emotes[1]),
            ReactionEmote::Love => Some(&self.emotes[2]),
            ReactionEmote::Build => Some(&self.emotes[3]),
            ReactionEmote::Sick => Some(&self.emotes[4]),
            ReactionEmote::Harvest => Some(&self.emotes[5]),
            ReactionEmote::Trade => Some(&self.emotes[6]),
            ReactionEmote::Study => Some(&self.emotes[7]),
        }
    }
}

#[allow(dead_code)]
fn building_label(kind: BuildingKind) -> &'static str {
    match kind {
        BuildingKind::Hearth => "Hearth",
        BuildingKind::Hut => "Hut",
        BuildingKind::House => "House",
        BuildingKind::Estate => "Estate",
        BuildingKind::FarmPlot => "Farm",
        BuildingKind::Barn => "Barn",
        BuildingKind::Clinic => "Clinic",
        BuildingKind::Academy => "Academy",
        BuildingKind::Workshop => "Workshop",
        BuildingKind::Lab => "Lab",
        BuildingKind::Launchpad => "Launchpad",
        BuildingKind::Market => "Market",
    }
}

/// Wildlife sprites are authored at 18x16 and keep a transparent ring so the
/// NEAREST-sampled texture never clips the silhouette. Every species gets a
/// bright dorsal rim, a shaded underside and species-specific reads (antlers,
/// hump, tusks, bushy tail, hooked beak, forked tail) so it stays legible at
/// ~8 px and holds up when the inspector draws it 4-8x larger as a portrait.
/// All silhouettes are centred by `PixelCanvas::center_content` after the
/// outline pass, so the transparent margin is even on every side.
fn make_animal_sprite(sp: Species, frame: usize, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(18, 16);
    let step = (frame & 1) as i32;
    match sp {
        Species::Deer => {
            let fur = rgba(196, 138, 78);
            let hi = rgba(230, 176, 116);
            let rim = rgba(248, 216, 168);
            let dk = rgba(142, 92, 50);
            let belly = rgba(250, 238, 214);
            let hoof = rgba(74, 50, 36);
            let eye = rgba(38, 28, 22);
            // Slender legs: a lit leading shank and a dark trailing one.
            c.fill_rect(4, 10, 1, 3, dk);
            c.set(4, 13, hoof);
            c.fill_rect(5, 10, 1, 2, shade(dk, 0.86));
            c.fill_rect(9 - step, 10, 1, 3, dk);
            c.set(9 - step, 13, hoof);
            c.fill_rect(10 - step, 10, 1, 2, shade(dk, 0.86));
            // Rounded rump/body.
            c.hline(3, 8, 7, fur);
            c.hline(2, 9, 8, fur);
            c.hline(2, 9, 9, fur);
            c.hline(3, 8, 10, fur);
            // Sunlit back line and warm belly.
            c.hline(4, 8, 7, rim);
            c.hline(4, 8, 10, hi);
            // Chest and neck carry the eye toward the head.
            c.fill_rect(9, 5, 2, 4, fur);
            c.set(10, 5, hi);
            c.set(9, 5, rim);
            // Head, muzzle, ear and eye.
            c.fill_rect(11, 4, 3, 3, fur);
            c.set(11, 4, hi);
            c.set(12, 4, hi);
            c.set(11, 3, dk);
            c.hline(13, 14, 5, hi);
            c.set(14, 5, eye);
            c.set(12, 5, eye);
            // Pale antler beams with three tines.
            c.set(10, 3, belly);
            c.set(13, 3, belly);
            c.set(10, 2, belly);
            c.set(12, 2, belly);
            c.set(14, 2, belly);
            c.set(9, 2, shade(belly, 0.92));
            c.set(15, 2, shade(belly, 0.92));
            // White rump patch and stubby tail.
            c.set(2, 8, belly);
            c.set(2, 7, belly);
            c.set(3, 7, belly);
        }
        Species::Bison => {
            let fur = rgba(126, 84, 52);
            let dk = rgba(80, 50, 32);
            let hi = rgba(180, 128, 78);
            let rim = rgba(220, 166, 104);
            let belly = rgba(154, 106, 66);
            let horn = rgba(246, 238, 214);
            let eye = rgba(32, 24, 20);
            // Short, heavy legs.
            c.fill_rect(3, 10, 2, 3, dk);
            c.fill_rect(9 - step, 10, 2, 3, dk);
            c.hline(3, 4, 13, shade(dk, 0.7));
            c.hline(9 - step, 10 - step, 13, shade(dk, 0.7));
            // Massive barrel body.
            c.hline(2, 11, 7, fur);
            c.hline(2, 12, 8, fur);
            c.hline(2, 12, 9, fur);
            c.hline(3, 11, 10, belly);
            // Shoulder hump and shaggy mane, rim-lit on top.
            c.hline(3, 9, 6, dk);
            c.hline(4, 8, 5, dk);
            c.hline(4, 8, 5, rim);
            // Head hanging low at the right.
            c.fill_rect(11, 6, 3, 4, dk);
            c.hline(11, 13, 6, hi);
            c.hline(14, 15, 9, belly);
            c.set(15, 9, eye);
            c.set(12, 7, eye);
            c.set(12, 10, shade(dk, 0.8));
            // Horns curving out and up.
            c.set(10, 5, horn);
            c.set(9, 5, horn);
            c.set(9, 4, horn);
            c.set(14, 5, horn);
            c.set(15, 5, horn);
            c.set(15, 4, horn);
            // Tail.
            c.set(2, 7, dk);
            c.set(2, 8, dk);
        }
        Species::Boar => {
            let fur = rgba(154, 108, 82);
            let hi = rgba(198, 144, 110);
            let rim = rgba(232, 182, 142);
            let dk = rgba(94, 60, 46);
            let snout = rgba(226, 162, 150);
            let tusk = rgba(250, 244, 226);
            let eye = rgba(34, 24, 20);
            let hoof = rgba(64, 44, 34);
            // Stubby legs.
            c.fill_rect(3 + step, 11, 2, 2, dk);
            c.fill_rect(8 - step, 11, 2, 2, dk);
            c.hline(3 + step, 4 + step, 12, hoof);
            c.hline(8 - step, 9 - step, 12, hoof);
            // Low barrel body, deliberately short so the head reads.
            c.hline(2, 8, 8, fur);
            c.hline(2, 9, 9, fur);
            c.hline(3, 9, 10, shade(fur, 0.92));
            c.hline(2, 8, 7, rim);
            // Bristled spine: alternating tall dark spikes.
            for x in [2, 4, 6, 8] {
                c.set(x, 5, dk);
                c.set(x, 4, dk);
                c.set(x + 1, 6, shade(dk, 0.7));
            }
            c.hline(3, 8, 6, dk);
            // Big head held low, ear flap and long snout.
            c.fill_rect(10, 6, 3, 4, fur);
            c.hline(10, 12, 6, hi);
            c.set(10, 5, dk);
            c.set(11, 5, dk);
            c.hline(13, 15, 8, snout);
            c.hline(13, 15, 9, snout);
            c.set(15, 9, shade(snout, 0.74));
            c.set(12, 7, eye);
            c.set(12, 8, tusk);
            c.set(13, 10, tusk);
            c.set(14, 10, tusk);
            // Curly tail.
            c.set(2, 8, hi);
            c.set(2, 7, dk);
        }
        Species::Wolf => {
            let fur = rgba(150, 158, 172);
            let dk = rgba(96, 104, 120);
            let hi = rgba(200, 208, 222);
            let rim = rgba(238, 244, 252);
            let belly = rgba(250, 252, 255);
            let paw = rgba(56, 56, 66);
            let eye = rgba(252, 208, 72);
            let nose = rgba(32, 30, 34);
            // Long legs with dark paws.
            c.fill_rect(3 + step, 10, 1, 3, dk);
            c.set(3 + step, 13, paw);
            c.fill_rect(4 + step, 10, 1, 2, shade(dk, 0.86));
            c.fill_rect(9 - step, 10, 1, 3, dk);
            c.set(9 - step, 13, paw);
            c.fill_rect(8 - step, 10, 1, 2, shade(dk, 0.86));
            // Lean body, bright dorsal rim and white chest.
            c.hline(3, 9, 8, fur);
            c.hline(2, 9, 9, fur);
            c.hline(3, 8, 7, rim);
            c.hline(3, 8, 10, belly);
            c.set(9, 7, belly);
            // Neck and pointed-eared head.
            c.fill_rect(9, 5, 2, 3, fur);
            c.set(10, 5, hi);
            c.fill_rect(11, 4, 3, 3, fur);
            c.hline(11, 13, 4, hi);
            c.set(11, 3, dk);
            c.set(13, 3, dk);
            c.hline(14, 15, 5, belly);
            c.set(15, 5, nose);
            c.set(12, 5, eye);
            // Bushy tail angled up.
            c.fill_rect(2, 5, 2, 3, fur);
            c.set(2, 5, rim);
            c.set(2, 4, fur);
            c.set(2, 7, dk);
        }
        Species::Bear => {
            let fur = rgba(146, 98, 60);
            let dk = rgba(92, 58, 36);
            let hi = rgba(190, 134, 86);
            let rim = rgba(226, 172, 116);
            let belly = rgba(170, 118, 76);
            let muzzle = rgba(202, 152, 106);
            let eye = rgba(30, 22, 18);
            // Thick legs and broad paws.
            c.fill_rect(3, 10, 2, 3, dk);
            c.fill_rect(9 - step, 10, 2, 3, dk);
            c.hline(3, 4, 13, shade(dk, 0.7));
            c.hline(9 - step, 10 - step, 13, shade(dk, 0.7));
            // Bulky body and shoulder hump.
            c.hline(2, 10, 7, fur);
            c.hline(2, 11, 8, fur);
            c.hline(2, 11, 9, fur);
            c.hline(3, 10, 10, belly);
            c.hline(4, 9, 6, fur);
            c.hline(4, 9, 5, dk);
            c.hline(4, 9, 5, rim);
            // Round head with two small ears.
            c.fill_rect(11, 5, 3, 4, fur);
            c.hline(11, 13, 5, hi);
            c.set(11, 4, dk);
            c.set(13, 4, dk);
            c.set(11, 3, dk);
            c.set(13, 3, dk);
            c.hline(14, 15, 7, muzzle);
            c.set(15, 8, muzzle);
            c.set(15, 8, eye);
            c.set(12, 6, eye);
        }
        Species::Eagle => {
            let body = rgba(118, 74, 42);
            let wing = rgba(168, 114, 64);
            let dk = rgba(74, 44, 24);
            let hi = rgba(216, 166, 102);
            let white = rgba(250, 248, 240);
            let gold = rgba(246, 200, 56);
            let eye = rgba(32, 26, 22);
            // Long white tail fan behind the body.
            c.hline(2, 6, 8, white);
            c.hline(2, 6, 9, white);
            c.hline(3, 5, 10, shade(white, 0.88));
            c.set(2, 9, dk);
            c.set(6, 9, dk);
            c.set(3, 10, dk);
            // Brown body, lighter along the back.
            c.hline(7, 11, 7, body);
            c.hline(7, 11, 8, body);
            c.hline(8, 10, 9, body);
            c.hline(7, 11, 7, hi);
            // White head and gold hooked beak.
            c.fill_rect(12, 6, 3, 3, white);
            c.set(12, 6, [255, 255, 255, 255]);
            c.set(13, 7, eye);
            c.set(15, 7, gold);
            c.set(15, 8, shade(gold, 0.8));
            c.set(14, 8, gold);
            // Two-frame wing beat: raised above the back vs. downstroke.
            if frame == 0 {
                c.hline(4, 5, 2, wing);
                c.hline(3, 6, 3, wing);
                c.hline(3, 7, 4, wing);
                c.hline(4, 8, 5, wing);
                c.hline(5, 9, 6, wing);
                c.hline(3, 6, 3, hi);
                c.hline(4, 7, 4, hi);
                c.set(3, 2, dk);
                c.set(6, 3, dk);
                c.set(8, 5, dk);
                c.set(4, 5, dk);
            } else {
                c.hline(4, 8, 9, wing);
                c.hline(3, 7, 10, wing);
                c.hline(3, 6, 11, wing);
                c.hline(4, 5, 12, wing);
                c.hline(3, 7, 10, hi);
                c.hline(4, 6, 11, hi);
                c.set(4, 12, dk);
                c.set(7, 11, dk);
                c.set(3, 10, dk);
                c.set(8, 9, dk);
            }
            // Gold talons tucked under the body.
            c.set(9, 10, gold);
            c.set(10, 10, gold);
        }
        Species::Fish => {
            let body = rgba(74, 188, 224);
            let hi = rgba(140, 230, 246);
            let rim = rgba(206, 248, 255);
            let dk = rgba(40, 118, 162);
            let fin = rgba(116, 222, 240);
            let belly = rgba(238, 252, 255);
            let eye = rgba(22, 26, 40);
            // Forked tail shifts with the swim cycle.
            c.set(3, 5 + step, fin);
            c.set(2, 4 + step, dk);
            c.set(2, 6 + step, fin);
            c.set(3, 7 + step, fin);
            c.set(2, 8 + step, fin);
            c.set(2, 9 + step, dk);
            c.set(4, 6 + step, fin);
            c.set(4, 8 + step, fin);
            // Round body, bright back and pale belly.
            c.hline(5, 11, 6, body);
            c.hline(4, 12, 7, body);
            c.hline(4, 12, 8, body);
            c.hline(5, 11, 9, body);
            c.hline(5, 11, 6, rim);
            c.hline(4, 11, 9, belly);
            c.set(4, 7, dk);
            c.set(4, 8, dk);
            // Dorsal and belly fins.
            c.hline(7, 9, 5, fin);
            c.set(7, 4, hi);
            c.hline(7, 9, 10, fin);
            c.set(8, 11, fin);
            // Head, gill, eye and mouth.
            c.hline(12, 13, 7, hi);
            c.set(12, 7, dk);
            c.set(10, 7, eye);
            c.set(10, 6, [255, 255, 255, 255]);
            c.set(13, 8, shade(dk, 0.8));
            // Scale sparkle and pectoral fin.
            for (x, y) in [(6, 7), (8, 8), (10, 8), (7, 9)] {
                c.set(x, y, hi);
            }
            c.set(8, 9, fin);
            c.set(9, 9, fin);
        }
        Species::Hare => {
            let fur = rgba(186, 166, 132);
            let hi = rgba(228, 210, 174);
            let rim = rgba(248, 236, 202);
            let dk = rgba(122, 100, 74);
            let belly = rgba(252, 246, 228);
            let eye = rgba(38, 30, 24);
            let nose = rgba(214, 144, 132);
            // Powerful hind legs and small front paws.
            c.fill_rect(3 + step, 10, 2, 3, dk);
            c.set(3 + step, 13, shade(dk, 0.72));
            c.fill_rect(9 - step, 10, 1, 3, shade(dk, 0.9));
            c.set(9 - step, 13, shade(dk, 0.72));
            // Low crouched body with a sunlit back and pale flank.
            c.hline(3, 9, 8, fur);
            c.hline(2, 10, 9, fur);
            c.hline(3, 9, 10, belly);
            c.hline(3, 8, 7, rim);
            c.set(2, 8, hi);
            // Rounded head and muzzle.
            c.fill_rect(10, 5, 3, 4, fur);
            c.hline(10, 12, 5, hi);
            c.set(13, 7, nose);
            c.set(12, 6, eye);
            // Two tall ears with dark outer edges.
            c.fill_rect(9, 2, 1, 4, dk);
            c.fill_rect(9, 2, 1, 3, rim);
            c.fill_rect(11, 2, 1, 4, dk);
            c.fill_rect(11, 2, 1, 3, rim);
            c.set(12, 3, hi);
            // Cotton tail.
            c.set(2, 7, belly);
            c.set(2, 8, belly);
            c.set(3, 7, belly);
            c.set(2, 9, shade(belly, 0.9));
        }
        Species::Elk => {
            let fur = rgba(150, 104, 62);
            let hi = rgba(200, 152, 98);
            let rim = rgba(236, 192, 138);
            let dk = rgba(96, 60, 36);
            let belly = rgba(184, 138, 92);
            let horn = rgba(240, 228, 194);
            let eye = rgba(34, 26, 20);
            // Heavy legs.
            c.fill_rect(3, 10, 2, 3, dk);
            c.fill_rect(9 - step, 10, 2, 3, dk);
            c.hline(3, 4, 13, shade(dk, 0.68));
            c.hline(9 - step, 10 - step, 13, shade(dk, 0.68));
            // Tall barrel body and shoulder hump.
            c.hline(2, 11, 7, fur);
            c.hline(2, 12, 8, fur);
            c.hline(2, 12, 9, fur);
            c.hline(3, 11, 10, belly);
            c.hline(4, 9, 6, fur);
            c.hline(4, 9, 5, dk);
            c.hline(5, 9, 5, rim);
            // Long neck and lowered head.
            c.fill_rect(11, 5, 2, 4, fur);
            c.hline(12, 14, 5, hi);
            c.fill_rect(13, 5, 2, 3, fur);
            c.hline(14, 15, 7, hi);
            c.set(15, 7, eye);
            c.set(12, 6, eye);
            // Sweeping multi-tine antlers.
            c.hline(8, 12, 3, horn);
            c.set(8, 2, horn);
            c.set(10, 2, horn);
            c.set(12, 2, horn);
            c.set(13, 2, horn);
            c.set(7, 4, horn);
            c.set(15, 3, horn);
            c.set(14, 4, horn);
            c.set(9, 4, shade(horn, 0.9));
            // Pale rump and short tail.
            c.set(2, 8, rim);
            c.set(2, 7, rim);
            c.set(2, 9, shade(rim, 0.9));
        }
        Species::Fox => {
            let fur = rgba(226, 130, 62);
            let hi = rgba(250, 178, 98);
            let rim = rgba(255, 218, 156);
            let dk = rgba(148, 70, 34);
            let belly = rgba(252, 246, 234);
            let paw = rgba(48, 38, 34);
            let eye = rgba(36, 28, 22);
            let nose = rgba(30, 26, 24);
            // Slim black-stockinged legs.
            c.fill_rect(3 + step, 10, 1, 3, paw);
            c.fill_rect(9 - step, 10, 1, 3, paw);
            c.set(4 + step, 12, dk);
            // Lean body with white chest.
            c.hline(3, 9, 8, fur);
            c.hline(2, 10, 9, fur);
            c.hline(3, 8, 7, rim);
            c.hline(3, 8, 10, belly);
            c.set(9, 7, belly);
            // Pointed head, black nose and tall triangular ears.
            c.fill_rect(10, 5, 3, 3, fur);
            c.hline(10, 12, 5, hi);
            c.set(13, 6, nose);
            c.set(12, 6, eye);
            c.set(10, 3, dk);
            c.set(10, 4, hi);
            c.set(12, 3, dk);
            c.set(12, 4, hi);
            c.hline(13, 15, 7, hi);
            // Huge brush tail with a white tip.
            c.fill_rect(2, 5, 2, 4, fur);
            c.set(3, 5, hi);
            c.set(2, 4, rim);
            c.set(3, 4, rim);
            c.set(2, 9, belly);
            c.set(3, 9, belly);
            c.set(3, 8, belly);
        }
        Species::Cougar => {
            let fur = rgba(198, 158, 104);
            let hi = rgba(234, 198, 142);
            let rim = rgba(252, 228, 184);
            let dk = rgba(132, 96, 58);
            let belly = rgba(238, 214, 174);
            let eye = rgba(72, 150, 96);
            let nose = rgba(72, 48, 40);
            // Muscular legs.
            c.fill_rect(4 + step, 10, 2, 3, dk);
            c.fill_rect(9 - step, 10, 2, 3, dk);
            c.hline(4 + step, 5 + step, 13, shade(dk, 0.7));
            // Long low body.
            c.hline(3, 10, 8, fur);
            c.hline(2, 11, 9, fur);
            c.hline(3, 10, 7, rim);
            c.hline(3, 10, 10, belly);
            // Broad head with small round ears.
            c.fill_rect(11, 5, 3, 4, fur);
            c.hline(11, 13, 5, hi);
            c.set(11, 4, dk);
            c.set(13, 4, dk);
            c.hline(14, 15, 7, hi);
            c.set(15, 7, nose);
            c.set(12, 6, eye);
            // Long curving tail.
            c.set(3, 7, fur);
            c.set(2, 6, fur);
            c.set(2, 5, hi);
            c.set(3, 4, rim);
            c.set(4, 4, rim);
            c.set(2, 8, dk);
        }
        Species::Vulture => {
            let body = rgba(104, 78, 58);
            let wing = rgba(134, 104, 76);
            let dk = rgba(62, 46, 36);
            let hi = rgba(176, 142, 106);
            let skin = rgba(220, 148, 126);
            let ruff = rgba(246, 234, 212);
            let beak = rgba(238, 214, 168);
            let eye = rgba(32, 26, 22);
            // Pale ruff behind the bare head.
            c.hline(10, 12, 6, ruff);
            c.hline(10, 12, 7, ruff);
            c.set(9, 7, shade(ruff, 0.85));
            // Heavy body.
            c.hline(7, 11, 8, body);
            c.hline(7, 11, 9, body);
            c.hline(8, 10, 10, body);
            c.hline(7, 11, 8, hi);
            // Bald pink head with a hooked beak.
            c.fill_rect(12, 6, 3, 3, skin);
            c.set(12, 6, [250, 200, 182, 255]);
            c.set(13, 7, eye);
            c.set(15, 7, beak);
            c.set(15, 8, shade(beak, 0.8));
            // Broad two-frame wing beat.
            if frame == 0 {
                c.hline(3, 6, 2, wing);
                c.hline(2, 7, 3, wing);
                c.hline(2, 8, 4, wing);
                c.hline(3, 9, 5, wing);
                c.hline(4, 9, 6, wing);
                c.hline(3, 6, 2, hi);
                c.hline(3, 8, 3, hi);
                c.set(2, 2, dk);
                c.set(5, 3, dk);
                c.set(8, 5, dk);
            } else {
                c.hline(3, 8, 9, wing);
                c.hline(2, 7, 10, wing);
                c.hline(3, 6, 11, wing);
                c.hline(4, 5, 12, wing);
                c.hline(3, 8, 9, hi);
                c.hline(4, 7, 10, hi);
                c.set(3, 12, dk);
                c.set(6, 11, dk);
                c.set(8, 9, dk);
            }
            // Pale talons.
            c.set(9, 10, beak);
            c.set(10, 11, beak);
        }
        Species::Seal => {
            let body = rgba(138, 156, 172);
            let hi = rgba(186, 204, 216);
            let rim = rgba(228, 240, 248);
            let dk = rgba(84, 100, 118);
            let belly = rgba(216, 230, 238);
            let eye = rgba(22, 28, 38);
            let whisker = rgba(250, 250, 250);
            // Rear flippers shift with the stroke.
            c.set(4, 5 + step, dk);
            c.set(3, 4 + step, dk);
            c.set(3, 7 + step, dk);
            c.set(2, 8 + step, dk);
            c.set(4, 9, body);
            // Sleek torpedo body with a bright dorsal line.
            c.hline(4, 11, 6, body);
            c.hline(3, 12, 7, body);
            c.hline(3, 12, 8, body);
            c.hline(4, 11, 9, body);
            c.hline(5, 11, 6, rim);
            c.hline(4, 11, 9, belly);
            // Round whiskered head.
            c.fill_rect(12, 5, 3, 4, body);
            c.hline(12, 14, 5, hi);
            c.set(13, 6, eye);
            c.set(15, 8, dk);
            c.set(14, 9, whisker);
            c.set(15, 9, whisker);
            // Front flipper.
            c.set(9, 10, dk);
            c.set(10, 10, dk);
            c.set(9, 11, hi);
            // Wet highlight.
            c.set(6, 7, rim);
            c.set(8, 7, hi);
        }
        Species::Crab => {
            let shell = rgba(226, 96, 52);
            let hi = rgba(250, 152, 92);
            let rim = rgba(255, 198, 142);
            let dk = rgba(150, 52, 30);
            let belly = rgba(248, 194, 136);
            let eye = rgba(30, 24, 20);
            let claw = rgba(242, 124, 72);
            // Eight jointed legs.
            for x in [4, 6, 9, 11] {
                c.set(x, 10, dk);
                c.set(x, 11, shade(dk, 0.85));
            }
            // Wide domed shell.
            c.hline(4, 11, 6, shell);
            c.hline(3, 12, 7, shell);
            c.hline(3, 12, 8, shade(shell, 0.92));
            c.hline(4, 11, 9, belly);
            c.hline(4, 10, 6, rim);
            c.set(5, 5, hi);
            c.set(6, 5, hi);
            c.set(8, 5, hi);
            c.set(9, 5, hi);
            // Eye stalks.
            c.set(5, 4, dk);
            c.set(5, 3, eye);
            c.set(10, 4, dk);
            c.set(10, 3, eye);
            // Big claws, one raised on the second frame.
            c.set(3, 6, claw);
            c.set(2, 6, claw);
            c.set(2, 5 - step, claw);
            c.set(13, 6, claw);
            c.set(14, 6, claw);
            c.set(15, 6 - step, claw);
            c.set(3, 7, dk);
            c.set(14, 7, dk);
            // Mouth parts.
            c.set(7, 10, dk);
            c.set(8, 10, dk);
        }
    }
    c.apply_outline(outline);
    c.center_content();
    c
}

fn make_humanoid_sprite(
    tier: usize,
    cult: CultureStyle,
    frame: usize,
    outline: [u8; 4],
) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    // Neutral white-tinted base head/body that works cleanly with tint or direct pixel-art palette!
    let skin = match cult {
        CultureStyle::Sunstone => [186, 128, 86, 255],
        CultureStyle::Highland => [236, 202, 180, 255],
        CultureStyle::Timberland => [222, 178, 144, 255],
        CultureStyle::Verdant => [206, 154, 114, 255],
    };
    let hair = match cult {
        CultureStyle::Sunstone => [36, 26, 22, 255],
        CultureStyle::Highland => [146, 98, 52, 255],
        CultureStyle::Timberland => [78, 48, 30, 255],
        CultureStyle::Verdant => [48, 34, 26, 255],
    };

    let (tunic, trim, hat) = match (tier, cult) {
        (0, _) => ([168, 114, 68, 255], [120, 76, 42, 255], None), // Stone age pelts
        (1, CultureStyle::Sunstone) => (
            [226, 188, 118, 255],
            [198, 110, 52, 255],
            Some([240, 232, 205, 255]),
        ),
        (1, CultureStyle::Timberland) => ([88, 148, 78, 255], [134, 88, 48, 255], None),
        (1, CultureStyle::Highland) => ([116, 132, 148, 255], [178, 152, 112, 255], None),
        (1, CultureStyle::Verdant) => ([92, 174, 108, 255], [225, 192, 85, 255], None),
        (2, CultureStyle::Sunstone) => (
            [206, 86, 62, 255],
            [242, 204, 92, 255],
            Some([216, 186, 112, 255]),
        ),
        (2, _) => (
            [145, 156, 174, 255],
            [96, 128, 198, 255],
            Some([172, 182, 198, 255]),
        ), // Armor / Scholar trim
        (3, CultureStyle::Timberland) => (
            [54, 118, 86, 255],
            [220, 175, 75, 255],
            Some([64, 48, 36, 255]),
        ),
        (3, CultureStyle::Sunstone) => (
            [182, 74, 58, 255],
            [242, 202, 92, 255],
            Some([195, 155, 88, 255]),
        ),
        (3, CultureStyle::Verdant) => (
            [56, 116, 156, 255],
            [112, 228, 175, 255],
            Some([52, 68, 88, 255]),
        ),
        (3, _) => (
            [68, 88, 136, 255],
            [218, 182, 82, 255],
            Some([48, 56, 72, 255]),
        ),
        (_, _) => (
            [234, 240, 248, 255],
            [64, 205, 240, 255],
            Some([235, 242, 250, 255]),
        ), // Offworld Exo-suit!
    };

    let step = if frame == 0 { 0 } else { 1 };
    // Trousers stay clearly lighter than the outline at tiny sizes; the old
    // near-black legs merged with the shadow under the sprite.
    let pants = match tier {
        0 => [128, 92, 62, 255],
        1 => [108, 90, 70, 255],
        2 => [82, 80, 92, 255],
        3 => [74, 88, 106, 255],
        _ => [212, 222, 236, 255],
    };
    let boots = if tier == 4 {
        [178, 190, 208, 255]
    } else {
        [74, 58, 48, 255]
    };

    // Legs (animated walk). A lit leading thigh, a shaded knee and a
    // highlighted boot keep the stride legible when the portrait is upscaled.
    c.fill_rect(5 + step, 15, 2, 5, pants);
    c.fill_rect(9 - step, 15, 2, 5, pants);
    c.set(5 + step, 15, shade(pants, 1.18));
    c.set(9 - step, 15, shade(pants, 0.9));
    c.set(5 + step, 17, shade(pants, 0.78));
    c.set(9 - step, 17, shade(pants, 0.78));
    c.set(5 + step, 19, boots);
    c.set(6 + step, 19, boots);
    c.set(9 - step, 19, boots);
    c.set(10 - step, 19, boots);
    c.set(5 + step, 18, shade(boots, 1.25));
    c.set(9 - step, 18, shade(boots, 1.25));

    // Torso with a clear shoulder line, belt buckle and hem shadow.
    c.fill_rect(4, 9, 8, 6, tunic);
    c.fill_rect(4, 12, 8, 1, trim);
    c.set(7, 12, shade(trim, 1.3));
    c.set(8, 12, shade(trim, 0.8));
    c.set(7, 13, tunic);
    c.set(6, 13, shade(tunic, 0.9));
    c.set(9, 13, shade(tunic, 0.9));
    c.set(4, 9, shade(tunic, 1.22));
    c.set(11, 9, shade(tunic, 1.22));
    c.set(5, 10, shade(tunic, 1.1));
    c.set(10, 10, shade(tunic, 0.86));
    c.set(6, 14, shade(tunic, 0.82));
    c.set(9, 14, shade(tunic, 0.82));

    // Collar V.
    c.set(6, 9, trim);
    c.set(9, 9, trim);
    c.set(7, 10, trim);
    c.set(8, 10, trim);

    // Arms (animated swing). The far arm is shaded so the near arm reads in
    // front at large sizes; hands and cuffs get their own pixels.
    c.fill_rect(2, 10 + step, 2, 4, skin);
    c.fill_rect(12, 10 + (1 - step), 2, 4, skin);
    c.set(2, 10 + step, shade(skin, 1.12));
    c.set(12, 10 + (1 - step), shade(skin, 0.82));
    c.set(3, 13 + step, shade(skin, 0.9));
    c.set(12, 13 + (1 - step), shade(skin, 0.9));
    c.set(3, 14 + step, shade(skin, 1.05));
    c.set(12, 14 + (1 - step), shade(skin, 1.05));

    // Head with a tapered jaw, lit forehead, cheek shading, brows, eyes,
    // nose and a single-pixel mouth. Details stay 1 px so they enlarge
    // into crisp portrait features instead of blurring into a dark smear.
    c.fill_rect(5, 3, 6, 5, skin);
    c.fill_rect(6, 8, 4, 1, skin);
    c.set(6, 8, shade(skin, 0.9));
    c.set(9, 8, shade(skin, 0.9));
    c.fill_rect(5, 3, 6, 1, shade(skin, 1.12));
    c.set(6, 3, shade(skin, 1.2));
    c.set(9, 3, shade(skin, 1.16));
    c.set(5, 4, shade(skin, 0.92));
    c.set(10, 4, shade(skin, 0.92));
    c.set(5, 6, shade(skin, 0.9));
    c.set(10, 6, shade(skin, 0.9));
    c.set(5, 7, shade(skin, 0.92));
    c.set(10, 7, shade(skin, 1.06));
    c.set(6, 5, shade(skin, 0.68));
    c.set(9, 5, shade(skin, 0.68));
    c.set(6, 6, rgba(25, 25, 30));
    c.set(9, 6, rgba(25, 25, 30));
    c.set(7, 7, shade(skin, 1.16));
    c.set(8, 7, shade(skin, 1.08));
    c.set(7, 8, shade(skin, 0.82));
    c.set(8, 8, shade(skin, 0.86));
    c.set(6, 7, shade(skin, 1.12));
    c.set(9, 7, shade(skin, 1.04));

    // Hair, hat or aerospace visor. All three keep the head silhouette and
    // add a lit top edge so the portrait reads against dark inspector panels.
    if tier == 4 {
        // Space Helmet + Cyan Visor.
        c.fill_rect(4, 2, 8, 7, rgba(236, 242, 250));
        c.fill_rect(5, 4, 6, 3, rgba(64, 212, 245));
        c.set(6, 4, rgba(185, 248, 255));
        c.set(5, 3, shade(rgba(236, 242, 250), 0.9));
        c.set(4, 7, rgba(178, 190, 208));
        c.set(11, 7, rgba(178, 190, 208));
    } else if let Some(hcol) = hat {
        c.fill_rect(4, 2, 8, 3, hcol);
        c.set(5, 2, shade(hcol, 1.18));
        c.set(6, 2, shade(hcol, 1.1));
        c.set(4, 4, shade(hcol, 0.8));
        c.set(11, 4, shade(hcol, 0.8));
        c.set(4, 2, shade(hcol, 1.05));
        c.set(11, 2, shade(hcol, 0.9));
        c.set(7, 4, shade(hcol, 1.3));
        if cult == CultureStyle::Sunstone && tier == 1 {
            c.fill_rect(5, 2, 6, 2, hcol);
            c.set(6, 2, shade(hcol, 1.16));
        }
    } else {
        c.fill_rect(5, 2, 6, 2, hair);
        c.fill_rect(4, 2, 1, 2, hair);
        c.fill_rect(11, 2, 1, 2, hair);
        c.set(6, 2, shade(hair, 1.4));
        c.set(5, 2, shade(hair, 1.2));
        c.set(4, 3, shade(hair, 0.9));
        c.set(11, 3, shade(hair, 0.9));
        c.set(5, 3, shade(hair, 1.12));
        c.set(10, 3, shade(hair, 1.08));
    }

    c.apply_outline(outline);
    c.center_content();
    c
}

fn make_building_sprite(kind: BuildingKind, cult: CultureStyle, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(28, 28);
    let (wall, roof, roof_hi) = match cult {
        CultureStyle::Timberland => ([138, 92, 54, 255], [96, 56, 32, 255], [142, 88, 52, 255]),
        CultureStyle::Sunstone => (
            [226, 202, 152, 255],
            [204, 152, 82, 255],
            [238, 198, 128, 255],
        ),
        CultureStyle::Verdant => (
            [168, 134, 88, 255],
            [164, 146, 66, 255],
            [202, 184, 92, 255],
        ),
        CultureStyle::Highland => (
            [138, 144, 154, 255],
            [76, 88, 108, 255],
            [114, 128, 152, 255],
        ),
    };

    match kind {
        BuildingKind::Hearth => {
            c.fill_circle(14, 16, 7, [76, 68, 60, 255]);
            c.fill_rect(9, 15, 10, 3, [104, 62, 34, 255]);
            c.fill_circle(14, 13, 4, [245, 118, 32, 255]);
            c.fill_circle(14, 12, 2, [255, 224, 92, 255]);
        }
        BuildingKind::Hut => {
            // Cozy round cultural hut with straw/dome roof & wooden door
            c.fill_rect(7, 14, 14, 9, wall);
            for dy in 0..7 {
                let hw = 3 + dy;
                c.fill_rect(14 - hw, 7 + dy, hw * 2, 2, roof);
            }
            c.fill_rect(11, 7, 6, 2, roof_hi);
            c.fill_rect(12, 17, 4, 6, [72, 46, 26, 255]); // Door
        }
        BuildingKind::House => {
            // Detailed 2-story Village House with chimney & glowing windows!
            c.fill_rect(5, 12, 18, 12, wall);
            c.fill_rect(18, 5, 3, 7, [108, 96, 92, 255]); // Stone chimney
            for dy in 0..7 {
                let hw = 4 + dy;
                c.fill_rect(14 - hw, 6 + dy, hw * 2, 2, roof);
            }
            c.fill_rect(6, 11, 16, 2, roof_hi);
            c.fill_rect(12, 18, 4, 6, [78, 48, 28, 255]); // Door
            c.fill_rect(7, 15, 3, 3, [255, 225, 120, 255]); // Lit window
            c.fill_rect(18, 15, 3, 3, [255, 225, 120, 255]); // Lit window
        }
        BuildingKind::Estate => {
            // Large Multi-Wing Manor / Advanced City Residence
            c.fill_rect(3, 10, 22, 14, [186, 194, 206, 255]);
            c.fill_rect(7, 5, 14, 7, roof);
            c.fill_rect(3, 9, 22, 3, roof_hi);
            c.fill_rect(12, 18, 4, 6, [62, 86, 128, 255]);
            for wx in [5, 9, 17, 21] {
                c.fill_rect(wx, 13, 2, 3, [120, 215, 250, 255]);
                c.fill_rect(wx, 18, 2, 3, [255, 228, 135, 255]);
            }
        }
        BuildingKind::FarmPlot => {
            c.fill_rect(3, 5, 22, 18, [102, 74, 42, 255]);
            for row in 0..5 {
                let y = 7 + row * 3;
                c.fill_rect(5, y, 18, 2, [92, 186, 64, 255]);
                for gx in (5..22).step_by(3) {
                    c.set(gx, y, [215, 210, 82, 255]); // Golden wheat tips
                }
            }
        }
        BuildingKind::Barn => {
            c.fill_rect(3, 8, 22, 15, [150, 104, 60, 255]);
            c.fill_rect(2, 5, 24, 5, [112, 64, 38, 255]);
            c.fill_rect(11, 14, 6, 9, [72, 46, 26, 255]); // Barn door
            c.fill_rect(4, 10, 5, 4, [228, 206, 132, 255]); // Hay bales
        }
        BuildingKind::Clinic => {
            c.fill_rect(5, 9, 18, 15, [238, 242, 248, 255]);
            c.fill_rect(4, 7, 20, 4, [64, 148, 208, 255]);
            // Crisp Red Cross
            c.fill_rect(12, 12, 4, 8, [225, 52, 62, 255]);
            c.fill_rect(10, 14, 8, 4, [225, 52, 62, 255]);
        }
        BuildingKind::Academy => {
            c.fill_rect(4, 11, 20, 13, [218, 206, 182, 255]);
            c.fill_circle(14, 9, 6, [66, 118, 192, 255]);
            c.fill_rect(13, 2, 2, 3, [245, 210, 75, 255]); // Spire
            for px in [6, 10, 17, 21] {
                c.fill_rect(px, 13, 2, 11, [242, 236, 224, 255]); // Pillars
            }
        }
        BuildingKind::Workshop => {
            c.fill_rect(4, 11, 20, 13, [118, 114, 112, 255]);
            c.fill_rect(6, 5, 4, 7, [78, 74, 74, 255]); // Smokestack
            c.fill_rect(4, 9, 20, 3, [164, 88, 52, 255]);
            c.fill_circle(14, 17, 3, [245, 165, 60, 255]); // Forge glow
        }
        BuildingKind::Lab => {
            c.fill_rect(4, 12, 20, 12, [175, 190, 208, 255]);
            c.fill_circle(14, 11, 7, [72, 208, 236, 255]);
            c.fill_circle(12, 9, 2, [195, 248, 255, 255]);
            c.fill_rect(11, 18, 6, 6, [44, 68, 98, 255]);
        }
        BuildingKind::Launchpad => {
            // Heavy Concrete Pad + Steel Gantry + Tall White/Red Rocket!
            c.fill_rect(3, 19, 22, 6, [82, 88, 98, 255]);
            c.fill_rect(5, 6, 3, 14, [156, 164, 178, 255]); // Gantry tower
            c.fill_rect(8, 8, 5, 2, [156, 164, 178, 255]);
            c.fill_rect(13, 5, 4, 14, [238, 244, 250, 255]); // Rocket body
            c.fill_rect(13, 2, 4, 3, [232, 68, 58, 255]); // Nose cone
            c.fill_rect(11, 16, 2, 3, [232, 68, 58, 255]); // Fin L
            c.fill_rect(17, 16, 2, 3, [232, 68, 58, 255]); // Fin R
        }
        BuildingKind::Market => {
            // Colorful Merchant Bazaar Stall with striped awning & crates!
            c.fill_rect(5, 13, 18, 10, wall);
            for stripe in 0..5 {
                let sc = if stripe % 2 == 0 {
                    [225, 78, 65, 255]
                } else {
                    [244, 232, 185, 255]
                };
                c.fill_rect(4 + stripe * 4, 7, 4, 6, sc);
            }
            c.fill_rect(7, 17, 4, 4, [168, 118, 62, 255]); // Crate 1
            c.fill_rect(16, 17, 4, 4, [235, 195, 72, 255]); // Gold/Goods Crate
        }
    }
    add_architecture_details(&mut c, kind, wall, roof);
    c.apply_outline(outline);
    c
}

/// Shared architectural language: foundation, eaves, door casing, window
/// sills, chimney caps, field fences and pad markings. This is the first pass
/// of the architectural art layer; era/wealth/material variants build on it.
fn add_architecture_details(c: &mut PixelCanvas, kind: BuildingKind, wall: [u8; 4], roof: [u8; 4]) {
    let stone = [82, 80, 76, 255];
    let wood = [76, 50, 30, 255];
    let dark_roof = [
        (roof[0] as u16 * 2 / 3) as u8,
        (roof[1] as u16 * 2 / 3) as u8,
        (roof[2] as u16 * 2 / 3) as u8,
        255,
    ];
    let lit = [255, 224, 130, 255];

    if !matches!(
        kind,
        BuildingKind::Hearth | BuildingKind::FarmPlot | BuildingKind::Launchpad
    ) {
        c.fill_rect(3, 25, 22, 2, stone);
        c.fill_rect(4, 11, 20, 1, dark_roof);
    }
    if matches!(
        kind,
        BuildingKind::Hut | BuildingKind::House | BuildingKind::Estate
    ) {
        c.fill_rect(11, 17, 1, 7, wood);
        c.fill_rect(16, 17, 1, 7, wood);
        c.set(15, 20, lit);
    }
    if matches!(
        kind,
        BuildingKind::House
            | BuildingKind::Estate
            | BuildingKind::Clinic
            | BuildingKind::Academy
            | BuildingKind::Lab
    ) {
        for x in [6, 17] {
            c.fill_rect(x, 19, 4, 1, stone);
            c.fill_rect(x, 15, 3, 1, [220, 230, 240, 255]);
        }
    }
    if matches!(kind, BuildingKind::House | BuildingKind::Workshop) {
        c.fill_rect(17, 3, 5, 1, [60, 60, 60, 255]);
    }
    if kind == BuildingKind::FarmPlot {
        for x in (3..24).step_by(5) {
            c.fill_rect(x, 4, 1, 20, [126, 94, 52, 255]);
        }
        c.fill_rect(3, 4, 22, 1, [126, 94, 52, 255]);
    }
    if kind == BuildingKind::Launchpad {
        for x in (4..24).step_by(4) {
            c.fill_rect(x, 21, 2, 2, [240, 190, 60, 255]);
        }
    }
    if kind == BuildingKind::Market {
        c.fill_rect(4, 12, 20, 1, [86, 62, 40, 255]);
    }
    let _ = wall;
}

fn make_tree_sprite(kind: usize, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 20);
    let trunk = [92, 58, 34, 255];
    match kind {
        0 => {
            // Lush Oak
            c.fill_rect(7, 12, 2, 6, trunk);
            c.fill_circle(8, 8, 5, [34, 114, 44, 255]);
            c.fill_circle(6, 7, 3, [76, 162, 68, 255]);
        }
        1 => {
            // Layered Taiga Pine
            c.fill_rect(7, 13, 2, 5, trunk);
            for y in 0..10 {
                let hw = 1 + y / 2;
                c.fill_rect(8 - hw, 4 + y, hw * 2, 1, [26, 84, 54, 255]);
            }
            c.fill_rect(7, 5, 2, 3, [58, 128, 78, 255]);
        }
        _ => {
            // Beach/Savanna Palm
            c.fill_rect(7, 8, 2, 10, [132, 92, 52, 255]);
            c.fill_rect(3, 6, 10, 2, [64, 158, 58, 255]);
            c.fill_rect(5, 4, 6, 2, [96, 192, 76, 255]);
        }
    }
    c.apply_outline(outline);
    c
}

fn make_emote_sprite(kind: usize) -> PixelCanvas {
    let mut c = PixelCanvas::new(10, 10);
    // White speech badge background
    c.fill_rect(1, 1, 8, 7, [248, 248, 248, 245]);
    c.set(4, 8, [248, 248, 248, 245]);
    match kind {
        0 => {
            // Red ! Alert
            c.fill_rect(4, 2, 2, 4, [235, 45, 55, 255]);
            c.fill_rect(4, 7, 2, 1, [235, 45, 55, 255]);
        }
        1 => {
            // Golden Idea Bulb
            c.fill_rect(3, 2, 4, 3, [255, 200, 35, 255]);
            c.fill_rect(4, 5, 2, 2, [160, 160, 175, 255]);
        }
        2 => {
            // Pink Heart
            c.set(3, 3, [245, 65, 130, 255]);
            c.set(6, 3, [245, 65, 130, 255]);
            c.fill_rect(2, 4, 6, 2, [245, 65, 130, 255]);
            c.fill_rect(3, 6, 4, 1, [245, 65, 130, 255]);
        }
        3 => {
            // Hammer
            c.fill_rect(2, 2, 6, 2, [95, 110, 130, 255]);
            c.fill_rect(4, 4, 2, 4, [156, 102, 54, 255]);
        }
        4 => {
            // Sick Biohazard
            c.fill_circle(5, 4, 2, [195, 45, 175, 255]);
        }
        5 => {
            // Harvest leaf
            c.fill_rect(3, 3, 4, 4, [65, 190, 75, 255]);
        }
        6 => {
            // Trade Deal (Golden Coin!)
            c.fill_circle(5, 4, 2, [245, 195, 45, 255]);
            c.set(5, 4, [255, 245, 175, 255]);
        }
        _ => {
            // Study / School (Open Book!)
            c.fill_rect(2, 3, 3, 4, [75, 145, 230, 255]);
            c.fill_rect(5, 3, 3, 4, [105, 175, 245, 255]);
        }
    }
    c.apply_outline([24, 24, 32, 255]);
    c
}

fn make_caravan_sprite(frame: usize, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(20, 16);
    let bob = if frame == 0 { 0 } else { 1 };
    // Cargo wagon bed & striped canvas cover
    c.fill_rect(3, 7 + bob, 11, 4, [146, 94, 52, 255]);
    c.fill_rect(4, 3 + bob, 9, 4, [236, 224, 196, 255]);
    c.fill_rect(7, 3 + bob, 3, 4, [215, 92, 68, 255]);
    // Pack animal / ox pulling ahead
    c.fill_rect(14, 7 + bob, 4, 4, [118, 82, 54, 255]);
    c.set(17, 6 + bob, [235, 230, 215, 255]); // Horn
                                              // Wheels
    c.fill_circle(5, 12, 2, [82, 52, 32, 255]);
    c.fill_circle(11, 12, 2, [82, 52, 32, 255]);
    c.apply_outline(outline);
    c
}

/// Non-cart haulers. `kind`: 0 porter with a back load, 1 person dragging a
/// travois, 2 pack animal with panniers, 3 motor truck.
fn make_hauler_sprite(kind: usize, frame: usize, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(20, 16);
    let step = if frame == 0 { 0 } else { 1 };
    let skin = [196, 150, 112, 255];
    let cloth = [96, 120, 78, 255];
    let wood = [128, 88, 52, 255];
    let hide = [150, 108, 70, 255];
    match kind {
        0 => {
            // Porter bent under a bundle strapped to the back.
            c.fill_rect(8, 3 + step, 3, 3, skin);
            c.fill_rect(8, 6 + step, 3, 5, cloth);
            c.fill_rect(4, 4 + step, 5, 6, hide);
            c.set(5, 5 + step, [215, 92, 68, 255]);
            c.fill_rect(8, 11, 1, 3 - step, skin);
            c.fill_rect(10, 11, 1, 2 + step, skin);
        }
        1 => {
            // Person leaning forward, two poles trailing behind with a load.
            c.fill_rect(12, 3 + step, 3, 3, skin);
            c.fill_rect(12, 6 + step, 3, 5, cloth);
            c.fill_rect(12, 11, 1, 3 - step, skin);
            c.fill_rect(14, 11, 1, 2 + step, skin);
            c.fill_rect(2, 12, 11, 1, wood);
            c.fill_rect(2, 14, 11, 1, wood);
            c.fill_rect(4, 10, 6, 3, hide);
        }
        2 => {
            // Led pack animal with two panniers.
            c.fill_rect(5, 6 + step, 9, 4, hide);
            c.fill_rect(13, 4 + step, 4, 3, hide);
            c.set(16, 4 + step, [235, 230, 215, 255]);
            c.fill_rect(6, 10, 1, 4 - step, [96, 66, 42, 255]);
            c.fill_rect(12, 10, 1, 3 + step, [96, 66, 42, 255]);
            c.fill_rect(7, 7 + step, 5, 3, [215, 92, 68, 255]);
            c.fill_rect(5, 9 + step, 2, 3, wood);
            c.fill_rect(12, 9 + step, 2, 3, wood);
        }
        _ => {
            // Motor truck: cab, load bed, wheels.
            c.fill_rect(2, 5, 10, 6, [198, 168, 74, 255]);
            c.fill_rect(12, 6, 5, 5, [64, 118, 176, 255]);
            c.fill_rect(14, 7, 2, 2, [190, 226, 244, 255]);
            c.fill_rect(2, 11, 15, 1, [58, 58, 64, 255]);
            c.fill_circle(5, 12 + step.min(0), 2, [32, 32, 36, 255]);
            c.fill_circle(14, 12, 2, [32, 32, 36, 255]);
        }
    }
    c.apply_outline(outline);
    c
}

fn make_rocket_sprite(with_flame: bool, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 24);
    c.fill_rect(6, 5, 4, 10, [238, 242, 248, 255]);
    c.fill_rect(6, 2, 4, 3, [232, 65, 58, 255]);
    c.fill_rect(7, 7, 2, 3, [64, 195, 240, 255]); // Cockpit window
    c.fill_rect(4, 12, 2, 3, [232, 65, 58, 255]);
    c.fill_rect(10, 12, 2, 3, [232, 65, 58, 255]);
    if with_flame {
        c.fill_rect(6, 15, 4, 3, [255, 145, 35, 255]);
        c.fill_rect(7, 18, 2, 3, [255, 232, 85, 255]);
    }
    c.apply_outline(outline);
    c
}

fn make_planet_sprite(body_idx: usize) -> PixelCanvas {
    let size = 48_i32;
    let mut c = PixelCanvas::new(size as usize, size as usize);
    let half = size / 2;
    let r = 20_i32;
    for y in 0..size {
        for x in 0..size {
            let dx = x - half;
            let dy = y - half;
            let d2 = dx * dx + dy * dy;
            if d2 > r * r {
                continue;
            }
            // Spherical pixel lighting from top-left
            let light = (0.85 - (dx as f32 * 0.018 + dy as f32 * 0.018)).clamp(0.42, 1.18);
            let n = (((x * 37 + y * 17) ^ (x * y * 7 + body_idx as i32 * 53)) & 15) as f32 / 15.0;
            let base: [u8; 3] = match body_idx {
                0 => {
                    // Sun: swirling solar plasma!
                    if n > 0.72 {
                        [255, 242, 145]
                    } else if n > 0.3 {
                        [255, 195, 55]
                    } else {
                        [248, 138, 32]
                    }
                }
                1 => {
                    // Mercury: cratered grey rock
                    if (dx + 6).pow(2) + (dy - 4).pow(2) < 16 {
                        [118, 112, 108]
                    } else {
                        [164, 156, 148]
                    }
                }
                2 => {
                    // Venus: swirling golden-amber cloud bands
                    let band = (y as f32 * 0.45 + n * 1.4).sin() * 0.5 + 0.5;
                    if band > 0.55 {
                        [238, 204, 134]
                    } else {
                        [204, 158, 86]
                    }
                }
                3 => {
                    // Earth: blue oceans + green/tan continents + white cloud wisps!
                    let cont = ((dx as f32 * 0.22 + dy as f32 * 0.14).sin()
                        + (dy as f32 * 0.28).cos())
                        * 0.5;
                    let cloud = ((x as f32 * 0.32 - y as f32 * 0.2).sin() + n) > 1.32;
                    if dy.abs() > 16 {
                        [236, 244, 250] // Polar ice
                    } else if cloud {
                        [242, 248, 255]
                    } else if cont > 0.12 {
                        if n > 0.7 {
                            [152, 178, 82]
                        } else {
                            [54, 146, 62]
                        }
                    } else {
                        [34, 102, 184]
                    }
                }
                4 => {
                    // Moon: craters & Maria
                    let mare = (dx + 4).pow(2) + (dy + 3).pow(2) < 60;
                    let crater = (dx - 6).pow(2) + (dy - 5).pow(2) < 14;
                    if crater {
                        [126, 128, 134]
                    } else if mare {
                        [154, 158, 166]
                    } else {
                        [204, 208, 216]
                    }
                }
                5 => {
                    // Mars: rusty canyons + polar ice caps + craters
                    if dy.abs() > 16 {
                        [238, 240, 245]
                    } else if (dx - 5).pow(2) + (dy - 4).pow(2) < 18 {
                        [152, 68, 44]
                    } else if n > 0.6 {
                        [216, 108, 66]
                    } else {
                        [188, 82, 48]
                    }
                }
                6 => {
                    // Jupiter: storm bands + Great Red Spot
                    let spot = (dx - 6).pow(2) + (dy - 5).pow(2) < 16;
                    if spot {
                        [214, 92, 64]
                    } else if (y / 3) % 2 == 0 {
                        [224, 192, 152]
                    } else {
                        [184, 132, 94]
                    }
                }
                _ => {
                    // Saturn: golden cream bands
                    if (y / 3) % 2 == 0 {
                        [232, 212, 162]
                    } else {
                        [202, 178, 124]
                    }
                }
            };

            let lit = if body_idx == 0 { 1.0 } else { light };
            c.set(
                x,
                y,
                [
                    (base[0] as f32 * lit).clamp(0.0, 255.0) as u8,
                    (base[1] as f32 * lit).clamp(0.0, 255.0) as u8,
                    (base[2] as f32 * lit).clamp(0.0, 255.0) as u8,
                    255,
                ],
            );
        }
    }
    if body_idx != 0 {
        c.apply_outline([16, 20, 32, 220]);
    }
    c
}

fn make_mars_terra_sprite() -> PixelCanvas {
    let size = 48_i32;
    let mut c = PixelCanvas::new(size as usize, size as usize);
    let half = size / 2;
    let r = 20_i32;
    for y in 0..size {
        for x in 0..size {
            let dx = x - half;
            let dy = y - half;
            if dx * dx + dy * dy <= r * r && dy.abs() <= 16 {
                let ocean = ((dx as f32 * 0.25).sin() + (dy as f32 * 0.25).cos()) < -0.25;
                if ocean {
                    c.set(x, y, [38, 128, 210, 215]);
                } else {
                    c.set(x, y, [62, 168, 72, 195]);
                }
            }
        }
    }
    c
}

// ===========================================================================
// Packed procedural variant art
// ===========================================================================

const ALL_BUILDING_KINDS: [BuildingKind; 11] = [
    BuildingKind::Hearth,
    BuildingKind::Hut,
    BuildingKind::House,
    BuildingKind::Estate,
    BuildingKind::FarmPlot,
    BuildingKind::Clinic,
    BuildingKind::Academy,
    BuildingKind::Workshop,
    BuildingKind::Lab,
    BuildingKind::Launchpad,
    BuildingKind::Market,
];

const ALL_CULTURES: [CultureStyle; 4] = [
    CultureStyle::Timberland,
    CultureStyle::Sunstone,
    CultureStyle::Verdant,
    CultureStyle::Highland,
];

#[inline]
fn rgba(r: u8, g: u8, b: u8) -> [u8; 4] {
    [r, g, b, 255]
}

#[inline]
fn shade(c: [u8; 4], f: f32) -> [u8; 4] {
    [
        (c[0] as f32 * f).clamp(0.0, 255.0) as u8,
        (c[1] as f32 * f).clamp(0.0, 255.0) as u8,
        (c[2] as f32 * f).clamp(0.0, 255.0) as u8,
        c[3],
    ]
}

#[inline]
fn mix(a: [u8; 4], b: [u8; 4], t: f32) -> [u8; 4] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t) as u8,
        (a[3] as f32 + (b[3] as f32 - a[3] as f32) * t) as u8,
    ]
}

/// Bresenham line. Used by scaffolding, string outlines and exposed rafters;
/// pixel art needs hard 1-px diagonals rather than antialiased geometry.
fn draw_line(c: &mut PixelCanvas, x0: i32, y0: i32, x1: i32, y1: i32, col: [u8; 4]) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let (mut x, mut y) = (x0, y0);
    loop {
        c.set(x, y, col);
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

fn blit_cell(
    dst: &mut [u8],
    sheet_w: usize,
    sheet_h: usize,
    index: usize,
    cell_w: usize,
    cell_h: usize,
    src: &PixelCanvas,
) {
    let cols = sheet_w / cell_w;
    let rows = sheet_h / cell_h;
    if index >= cols * rows {
        return;
    }
    let cx = (index % cols) * cell_w;
    let cy = (index / cols) * cell_h;
    let ox = cx + (cell_w.saturating_sub(src.w)) / 2;
    let oy = cy + (cell_h.saturating_sub(src.h)) / 2;
    for y in 0..src.h {
        for x in 0..src.w {
            let si = (y * src.w + x) * 4;
            if src.data[si + 3] == 0 {
                continue;
            }
            let dx = ox + x;
            let dy = oy + y;
            if dx >= sheet_w || dy >= sheet_h {
                continue;
            }
            let di = (dy * sheet_w + dx) * 4;
            dst[di..di + 4].copy_from_slice(&src.data[si..si + 4]);
        }
    }
}

fn build_building_variant_sheet(ctx: &egui::Context, outline: [u8; 4]) -> SpriteSheet {
    let width = BUILDING_SHEET_COLS * BUILDING_CELL;
    let height = BUILDING_SHEET_ROWS * BUILDING_CELL;
    let mut data = vec![0_u8; width * height * 4];

    for &kind in &ALL_BUILDING_KINDS {
        for &material in &BuildingMaterial::ALL {
            for &cult in &ALL_CULTURES {
                for &wealth in &WealthTier::ALL {
                    let idx = building_frame_index(kind, material, cult, wealth);
                    let canvas = make_building_variant(kind, material, cult, wealth, outline);
                    blit_cell(
                        &mut data,
                        width,
                        height,
                        idx,
                        BUILDING_CELL,
                        BUILDING_CELL,
                        &canvas,
                    );
                }
            }
        }
    }
    for &overlay in &BuildingOverlay::ALL {
        let canvas = make_building_overlay_sprite(overlay);
        blit_cell(
            &mut data,
            width,
            height,
            BUILDING_OVERLAY_BASE + overlay.index(),
            BUILDING_CELL,
            BUILDING_CELL,
            &canvas,
        );
    }

    let texture = ctx.load_texture(
        "packed_building_variants",
        ColorImage::from_rgba_unmultiplied([width, height], &data),
        TextureOptions::NEAREST,
    );
    SpriteSheet::new(
        texture,
        BUILDING_CELL,
        BUILDING_CELL,
        BUILDING_SHEET_COLS,
        BUILDING_SHEET_ROWS,
    )
}

/// Builds the dedicated construction-stage sheet. Only the five art stages are
/// packed; `Complete` reads from the finished building sheet.
fn build_construction_stage_sheet(ctx: &egui::Context, outline: [u8; 4]) -> SpriteSheet {
    let width = CONSTRUCTION_SHEET_COLS * BUILDING_CELL;
    let height = CONSTRUCTION_SHEET_ROWS * BUILDING_CELL;
    let mut data = vec![0_u8; width * height * 4];

    for stage in [
        BuildingStage::Plot,
        BuildingStage::Foundation,
        BuildingStage::Frame,
        BuildingStage::Walls,
        BuildingStage::Roof,
    ] {
        for &material in &BuildingMaterial::ALL {
            for &cult in &ALL_CULTURES {
                let idx = construction_frame_index(stage, material, cult);
                let canvas = make_construction_stage(stage, material, cult, outline);
                blit_cell(
                    &mut data,
                    width,
                    height,
                    idx,
                    BUILDING_CELL,
                    BUILDING_CELL,
                    &canvas,
                );
            }
        }
    }

    let texture = ctx.load_texture(
        "packed_construction_stages",
        ColorImage::from_rgba_unmultiplied([width, height], &data),
        TextureOptions::NEAREST,
    );
    SpriteSheet::new(
        texture,
        BUILDING_CELL,
        BUILDING_CELL,
        CONSTRUCTION_SHEET_COLS,
        CONSTRUCTION_SHEET_ROWS,
    )
}

fn build_humanoid_part_data(outline: [u8; 4]) -> (Vec<u8>, usize, usize) {
    let width = HUMAN_SHEET_COLS * HUMAN_CELL_W;
    let height = HUMAN_SHEET_ROWS * HUMAN_CELL_H;
    let mut data = vec![0_u8; width * height * 4];

    for tier in 0..4 {
        for &cult in &ALL_CULTURES {
            for role in [
                CitizenRole::Forager,
                CitizenRole::Builder,
                CitizenRole::Scholar,
                CitizenRole::Healer,
            ] {
                for &wealth in &WealthTier::ALL {
                    for frame in 0..2 {
                        let idx = humanoid_body_index(tier, cult, role, wealth, frame);
                        let canvas =
                            make_humanoid_body_layer(tier, cult, role, wealth, frame, outline);
                        blit_cell(
                            &mut data,
                            width,
                            height,
                            idx,
                            HUMAN_CELL_W,
                            HUMAN_CELL_H,
                            &canvas,
                        );
                    }
                }
            }
        }
    }
    for style in 0..HUMAN_HEAD_FRAMES {
        let canvas = make_humanoid_head_layer(style, outline);
        blit_cell(
            &mut data,
            width,
            height,
            HUMAN_HEAD_BASE + style,
            HUMAN_CELL_W,
            HUMAN_CELL_H,
            &canvas,
        );
    }
    for style in 0..HUMAN_HAIR_FRAMES {
        let canvas = make_humanoid_hair_layer(style);
        blit_cell(
            &mut data,
            width,
            height,
            HUMAN_HAIR_BASE + style,
            HUMAN_CELL_W,
            HUMAN_CELL_H,
            &canvas,
        );
    }
    for tier in 0..4 {
        for role in [
            CitizenRole::Forager,
            CitizenRole::Builder,
            CitizenRole::Scholar,
            CitizenRole::Healer,
        ] {
            for has_tool in [false, true] {
                for frame in 0..2 {
                    let idx = HUMAN_TOOL_BASE + humanoid_tool_index(tier, role, has_tool, frame);
                    let canvas = make_humanoid_tool_layer(tier, role, has_tool, frame, outline);
                    blit_cell(
                        &mut data,
                        width,
                        height,
                        idx,
                        HUMAN_CELL_W,
                        HUMAN_CELL_H,
                        &canvas,
                    );
                }
            }
        }
    }
    for hat in 0..HUMAN_HAT_FRAMES {
        let canvas = make_humanoid_hat_layer(hat, outline);
        blit_cell(
            &mut data,
            width,
            height,
            HUMAN_HAT_BASE + hat,
            HUMAN_CELL_W,
            HUMAN_CELL_H,
            &canvas,
        );
    }
    for stage in AgeStage::ALL {
        let canvas = make_humanoid_age_layer(stage, outline);
        blit_cell(
            &mut data,
            width,
            height,
            HUMAN_AGE_BASE + stage.index(),
            HUMAN_CELL_W,
            HUMAN_CELL_H,
            &canvas,
        );
    }
    for season in Season::ALL {
        for climate in ClimateBand::ALL {
            let canvas = make_humanoid_garment_layer(season, climate, outline);
            blit_cell(
                &mut data,
                width,
                height,
                HUMAN_GARMENT_BASE + humanoid_garment_index(climate, season),
                HUMAN_CELL_W,
                HUMAN_CELL_H,
                &canvas,
            );
        }
    }
    for overlay in DisasterOverlay::ACTIVE {
        let canvas = make_humanoid_disaster_layer(overlay, outline);
        blit_cell(
            &mut data,
            width,
            height,
            HUMAN_DISASTER_BASE + overlay.atlas_index().unwrap(),
            HUMAN_CELL_W,
            HUMAN_CELL_H,
            &canvas,
        );
    }
    (data, width, height)
}

fn build_humanoid_part_sheet(ctx: &egui::Context, outline: [u8; 4]) -> SpriteSheet {
    let (data, width, height) = build_humanoid_part_data(outline);
    let texture = ctx.load_texture(
        "packed_humanoid_parts",
        ColorImage::from_rgba_unmultiplied([width, height], &data),
        TextureOptions::NEAREST,
    );
    SpriteSheet::new(
        texture,
        HUMAN_CELL_W,
        HUMAN_CELL_H,
        HUMAN_SHEET_COLS,
        HUMAN_SHEET_ROWS,
    )
}

fn build_ground_detail_sheet(ctx: &egui::Context, outline: [u8; 4]) -> SpriteSheet {
    let width = DETAIL_SHEET_COLS * DETAIL_CELL_W;
    let height = DETAIL_SHEET_ROWS * DETAIL_CELL_H;
    let mut data = vec![0_u8; width * height * 4];
    for &detail in &GroundDetail::ALL {
        let canvas = make_ground_detail_sprite(detail, outline);
        blit_cell(
            &mut data,
            width,
            height,
            detail.index(),
            DETAIL_CELL_W,
            DETAIL_CELL_H,
            &canvas,
        );
    }
    let texture = ctx.load_texture(
        "packed_ground_details",
        ColorImage::from_rgba_unmultiplied([width, height], &data),
        TextureOptions::NEAREST,
    );
    SpriteSheet::new(
        texture,
        DETAIL_CELL_W,
        DETAIL_CELL_H,
        DETAIL_SHEET_COLS,
        DETAIL_SHEET_ROWS,
    )
}

// --- Palettes and shared cladding ------------------------------------------

struct BuildingPalette {
    wall: [u8; 4],
    wall_dark: [u8; 4],
    wall_light: [u8; 4],
    roof: [u8; 4],
    roof_dark: [u8; 4],
    roof_hi: [u8; 4],
    wood: [u8; 4],
    wood_dark: [u8; 4],
    stone: [u8; 4],
    metal: [u8; 4],
    glass: [u8; 4],
    glass_hi: [u8; 4],
    trim: [u8; 4],
    accent: [u8; 4],
    lit: [u8; 4],
    soil: [u8; 4],
    crop_a: [u8; 4],
    crop_b: [u8; 4],
    leaf: [u8; 4],
}

fn building_palette(
    material: BuildingMaterial,
    cult: CultureStyle,
    wealth: WealthTier,
) -> BuildingPalette {
    let culture_wall = match cult {
        CultureStyle::Timberland => rgba(150, 106, 64),
        CultureStyle::Sunstone => rgba(222, 190, 136),
        CultureStyle::Verdant => rgba(172, 142, 94),
        CultureStyle::Highland => rgba(146, 148, 152),
    };
    let culture_roof = match cult {
        CultureStyle::Timberland => rgba(92, 64, 42),
        CultureStyle::Sunstone => rgba(196, 136, 76),
        CultureStyle::Verdant => rgba(128, 138, 62),
        CultureStyle::Highland => rgba(80, 96, 118),
    };
    let accent = match cult {
        CultureStyle::Timberland => rgba(76, 150, 92),
        CultureStyle::Sunstone => rgba(224, 92, 64),
        CultureStyle::Verdant => rgba(220, 190, 70),
        CultureStyle::Highland => rgba(84, 132, 200),
    };

    let (wall, wall_dark, wall_light) = match material {
        BuildingMaterial::Hide => (
            mix(rgba(206, 178, 138), culture_wall, 0.10),
            rgba(126, 96, 68),
            rgba(238, 220, 184),
        ),
        BuildingMaterial::Wattle => (
            mix(culture_wall, rgba(156, 116, 74), 0.52),
            rgba(96, 70, 48),
            mix(culture_wall, rgba(196, 164, 118), 0.45),
        ),
        BuildingMaterial::Thatch => (
            mix(culture_wall, rgba(168, 122, 68), 0.25),
            shade(culture_wall, 0.62),
            mix(culture_wall, rgba(240, 220, 172), 0.42),
        ),
        BuildingMaterial::Timber => (rgba(224, 208, 176), rgba(96, 62, 38), rgba(246, 236, 210)),
        BuildingMaterial::Brick => (
            mix(rgba(158, 84, 60), culture_wall, 0.12),
            rgba(108, 52, 42),
            rgba(192, 116, 84),
        ),
        BuildingMaterial::Stone => (
            mix(rgba(136, 138, 142), culture_wall, 0.13),
            rgba(90, 92, 98),
            rgba(176, 178, 182),
        ),
        BuildingMaterial::Concrete => (
            mix(rgba(176, 178, 180), culture_wall, 0.10),
            rgba(128, 130, 134),
            rgba(208, 210, 212),
        ),
        BuildingMaterial::SteelGlass => (rgba(92, 106, 120), rgba(54, 64, 78), rgba(128, 180, 198)),
    };
    let roof = match material {
        BuildingMaterial::Hide => rgba(158, 122, 84),
        BuildingMaterial::Wattle => rgba(182, 148, 84),
        BuildingMaterial::Thatch => rgba(178, 146, 84),
        BuildingMaterial::Timber => culture_roof,
        BuildingMaterial::Brick => mix(culture_roof, rgba(164, 84, 60), 0.48),
        BuildingMaterial::Stone => mix(culture_roof, rgba(102, 106, 114), 0.38),
        BuildingMaterial::Concrete => rgba(150, 152, 156),
        BuildingMaterial::SteelGlass => rgba(74, 90, 108),
    };

    BuildingPalette {
        wall,
        wall_dark,
        wall_light,
        roof,
        roof_dark: shade(roof, 0.62),
        roof_hi: mix(
            roof,
            rgba(246, 240, 224),
            0.22 + wealth.index() as f32 * 0.05,
        ),
        wood: rgba(104, 68, 42),
        wood_dark: rgba(68, 44, 28),
        stone: rgba(118, 118, 120),
        metal: rgba(118, 130, 144),
        // Primitive shelters have no panes at all. These dark smoke-hole
        // colours keep any shared helper from leaking cyan glass into era 0/1.
        glass: if material.is_primitive() {
            rgba(52, 42, 34)
        } else {
            rgba(102, 188, 216)
        },
        glass_hi: if material.is_primitive() {
            rgba(86, 68, 50)
        } else {
            rgba(190, 244, 255)
        },
        trim: match wealth {
            WealthTier::Humble => shade(wall_dark, 0.92),
            WealthTier::Comfortable => rgba(214, 180, 92),
            WealthTier::Wealthy => rgba(248, 214, 108),
        },
        accent,
        lit: rgba(255, 220, 120),
        soil: rgba(104, 76, 46),
        crop_a: rgba(88, 170, 64),
        crop_b: rgba(226, 196, 76),
        leaf: rgba(68, 148, 72),
    }
}

/// Recolour only pixels matching the wall mask. This lets every silhouette
/// share one cladding pass while staying neatly clipped to its own geometry.
fn clad_walls(
    c: &mut PixelCanvas,
    wall: [u8; 4],
    pal: &BuildingPalette,
    material: BuildingMaterial,
    seed: u32,
) {
    let mut changes: Vec<(usize, [u8; 4])> = Vec::new();
    for y in 0..c.h {
        for x in 0..c.w {
            let i = (y * c.w + x) * 4;
            if c.data[i..i + 4] != wall {
                continue;
            }
            let (xi, yi) = (x as i32, y as i32);
            let h = (x as u32)
                .wrapping_mul(7)
                .wrapping_add((y as u32).wrapping_mul(13))
                .wrapping_add(seed);
            let col = match material {
                BuildingMaterial::Hide => {
                    // Stretched hide: pale panels, sinew seams and small
                    // stitch holes rather than masonry courses.
                    if xi % 5 == 0 {
                        pal.wood_dark
                    } else if yi % 4 == 0 {
                        pal.wall_dark
                    } else if h % 19 == 0 {
                        pal.wall_light
                    } else {
                        wall
                    }
                }
                BuildingMaterial::Wattle => {
                    // Mud daub over woven wattle: irregular daub blobs with a
                    // visible weave line every few rows.
                    if yi % 6 == 3 {
                        pal.wall_dark
                    } else if (xi + (yi / 2) * 3) % 7 == 0 {
                        pal.wood_dark
                    } else if h % 17 == 0 {
                        pal.wall_light
                    } else {
                        wall
                    }
                }
                BuildingMaterial::Thatch => {
                    if yi % 3 == 0 {
                        pal.wall_dark
                    } else if (xi + yi / 2) % 7 == 0 {
                        pal.wall_light
                    } else {
                        wall
                    }
                }
                BuildingMaterial::Timber => {
                    if xi % 6 == 0 || yi == 12 || yi == 23 || (xi + yi) % 13 == 0 {
                        pal.wood_dark
                    } else if yi == 13 || xi % 6 == 1 {
                        pal.wall_light
                    } else {
                        wall
                    }
                }
                BuildingMaterial::Brick => {
                    if yi % 3 == 0 {
                        pal.wall_dark
                    } else if (xi + ((yi / 3) % 2) * 2) % 4 == 0 {
                        pal.wall_light
                    } else {
                        wall
                    }
                }
                BuildingMaterial::Stone => {
                    if yi % 5 == 0 || (xi + ((yi / 5) % 2) * 3) % 6 == 0 {
                        pal.wall_dark
                    } else if h % 23 == 0 {
                        pal.wall_light
                    } else {
                        wall
                    }
                }
                BuildingMaterial::Concrete => {
                    if yi % 7 == 0 {
                        pal.wall_dark
                    } else if h % 31 == 0 {
                        pal.wall_light
                    } else {
                        wall
                    }
                }
                BuildingMaterial::SteelGlass => {
                    if xi % 5 == 0 || yi % 5 == 0 {
                        pal.metal
                    } else if xi % 5 == 2 && yi % 5 == 2 {
                        pal.glass_hi
                    } else {
                        pal.glass
                    }
                }
            };
            if col != wall {
                changes.push((i, col));
            }
        }
    }
    for (i, col) in changes {
        c.data[i..i + 4].copy_from_slice(&col);
    }
}

fn clad_roof(
    c: &mut PixelCanvas,
    roof: [u8; 4],
    pal: &BuildingPalette,
    material: BuildingMaterial,
) {
    let mut changes: Vec<(usize, [u8; 4])> = Vec::new();
    for y in 0..c.h {
        for x in 0..c.w {
            let i = (y * c.w + x) * 4;
            if c.data[i..i + 4] != roof {
                continue;
            }
            let (xi, yi) = (x as i32, y as i32);
            let col = match material {
                BuildingMaterial::Hide => {
                    if yi % 5 == 2 {
                        pal.roof_dark
                    } else if xi % 6 == 0 {
                        pal.wall_light
                    } else {
                        roof
                    }
                }
                BuildingMaterial::Wattle => {
                    // Shaggy thatch bundles: alternating straw bands.
                    if yi % 3 == 0 {
                        pal.roof_dark
                    } else if (xi + (yi / 3)) % 3 == 0 {
                        pal.roof_hi
                    } else {
                        roof
                    }
                }
                BuildingMaterial::Thatch => {
                    if yi % 2 == 0 {
                        pal.roof_dark
                    } else if xi % 4 == 0 {
                        pal.roof_hi
                    } else {
                        roof
                    }
                }
                BuildingMaterial::Timber | BuildingMaterial::Brick | BuildingMaterial::Stone => {
                    if yi % 3 == 2 {
                        pal.roof_dark
                    } else if (xi + ((yi / 3) % 2) * 2) % 4 == 0 {
                        pal.roof_hi
                    } else {
                        roof
                    }
                }
                BuildingMaterial::Concrete => {
                    if yi % 4 == 0 {
                        pal.roof_dark
                    } else if xi % 9 == 0 {
                        pal.roof_hi
                    } else {
                        roof
                    }
                }
                BuildingMaterial::SteelGlass => {
                    if xi % 5 == 0 || yi % 4 == 0 {
                        pal.metal
                    } else if xi % 5 == 2 && yi % 4 == 1 {
                        pal.glass_hi
                    } else {
                        pal.glass
                    }
                }
            };
            if col != roof {
                changes.push((i, col));
            }
        }
    }
    for (i, col) in changes {
        c.data[i..i + 4].copy_from_slice(&col);
    }
}

fn draw_window(
    c: &mut PixelCanvas,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    pal: &BuildingPalette,
    wealth: WealthTier,
    seed: u32,
) {
    let frame = shade(pal.wood_dark, 0.86);
    c.fill_rect(x - 1, y - 1, w + 2, h + 2, frame);
    let lit = (seed.wrapping_add((x * 7 + y * 13) as u32) & 3) != 0;
    let glass = if lit { pal.lit } else { pal.glass };
    c.fill_rect(x, y, w, h, glass);
    if w >= 3 && h >= 3 {
        c.set(
            x + 1,
            y + 1,
            if lit {
                rgba(255, 248, 196)
            } else {
                pal.glass_hi
            },
        );
    }
    c.fill_rect(x, y + h, w, 1, shade(pal.stone, 0.9));
    if wealth >= WealthTier::Comfortable && w >= 3 {
        c.fill_rect(x, y + h + 1, w, 1, pal.wood_dark);
        for fx in 0..w {
            if (fx + x as i32) % 2 == 0 {
                c.set(x + fx, y + h + 1, pal.leaf);
            }
        }
        c.set(x + w / 2, y + h, pal.accent);
    }
}

fn draw_door(c: &mut PixelCanvas, x: i32, y: i32, w: i32, h: i32, pal: &BuildingPalette) {
    c.fill_rect(x - 1, y - 1, w + 2, h + 1, pal.wood_dark);
    c.fill_rect(x, y, w, h, shade(pal.wood, 0.9));
    c.fill_rect(x + w / 2, y, 1, h, pal.wood_dark);
    c.set(x + w - 2, y + h / 2, pal.trim);
    c.fill_rect(x - 1, y + h, w + 2, 1, shade(pal.stone, 0.82));
}

fn draw_banner(c: &mut PixelCanvas, x: i32, y: i32, pal: &BuildingPalette) {
    c.fill_rect(x, y, 1, 8, pal.wood_dark);
    c.fill_rect(x + 1, y, 4, 3, pal.accent);
    c.set(x + 1, y + 3, pal.accent);
    c.set(x + 3, y + 3, pal.accent);
    c.set(x + 2, y + 1, pal.trim);
}

// --- Industrial / agricultural silhouettes ----------------------------------

fn draw_chimney(c: &mut PixelCanvas, x: i32, y: i32, w: i32, h: i32, pal: &BuildingPalette) {
    c.fill_rect(x, y, w, h, pal.wall_dark);
    c.fill_rect(x + 1, y, (w - 2).max(1), h, shade(pal.wall_dark, 1.14));
    c.fill_rect(x - 1, y, w + 2, 1, shade(pal.stone, 0.74));
    c.fill_rect(x - 1, y + 1, 1, 2, shade(pal.stone, 0.66));
    c.fill_rect(x + w, y + 1, 1, 2, shade(pal.stone, 0.66));
    c.fill_rect(x, y + h / 2, w, 1, pal.trim);
    c.set(x + w / 2, y - 1, rgba(214, 112, 60));
}

fn draw_sawtooth_roof(c: &mut PixelCanvas, x: i32, y: i32, w: i32, h: i32, pal: &BuildingPalette) {
    let tooth_w = 6;
    let teeth = (w / tooth_w).max(1);
    for t in 0..teeth {
        let tx = x + t * tooth_w;
        c.fill_rect(tx, y + 3, tooth_w, h - 3, pal.roof);
        c.fill_rect(tx, y + 3, tooth_w, 1, pal.roof_dark);
        // North-light glazing catches the sky on each tooth.
        c.fill_rect(tx + 4, y + 1, 2, h - 1, pal.roof_hi);
        c.fill_rect(tx + 4, y + 1, 1, h - 1, pal.glass_hi);
        c.set(tx + 5, y + h - 1, pal.metal);
    }
}

fn draw_pipe_run(c: &mut PixelCanvas, x: i32, y: i32, len: i32, pal: &BuildingPalette) {
    c.fill_rect(x, y, len, 2, pal.metal);
    c.fill_rect(x, y, len, 1, shade(pal.metal, 1.24));
    c.fill_rect(x, y + 2, len, 1, shade(pal.metal, 0.66));
    for bx in (x + 2..x + len).step_by(5) {
        c.fill_rect(bx, y - 1, 1, 3, shade(pal.metal, 0.72));
    }
    c.fill_rect(x + len / 2 - 1, y - 1, 2, 2, pal.trim);
}

fn draw_silo(c: &mut PixelCanvas, x: i32, y: i32, w: i32, h: i32, pal: &BuildingPalette) {
    let body = mix(pal.wall_light, pal.metal, 0.35);
    c.fill_rect(x + 1, y + 2, w - 2, h - 2, body);
    c.fill_rect(x, y + 2, 1, h - 2, shade(body, 0.78));
    c.fill_rect(x + w - 1, y + 2, 1, h - 2, shade(body, 0.64));
    c.fill_rect(x + 2, y + 2, 1, h - 2, shade(body, 1.16));
    c.fill_rect(x + 1, y + 1, w - 2, 2, pal.roof_dark);
    c.fill_rect(x + 2, y, w - 4, 1, pal.roof);
    c.set(x + w / 2, y - 1, pal.roof_hi);
    for band in [y + h / 3, y + (h * 2) / 3] {
        c.fill_rect(x + 1, band, w - 2, 1, shade(pal.metal, 0.82));
    }
    // Ladder and grain auger make the cylinder read as a silo, not a tank.
    c.fill_rect(x + w - 2, y + 3, 1, h - 5, pal.wood_dark);
    for ry in (y + 4..y + h - 2).step_by(2) {
        c.set(x + w - 3, ry, pal.wood);
    }
    c.fill_rect(x + w, y + h - 5, 3, 1, pal.metal);
    c.set(x + w + 2, y + h - 4, pal.metal);
}

fn draw_barn(c: &mut PixelCanvas, x: i32, y: i32, w: i32, h: i32, pal: &BuildingPalette) {
    let barn_roof = mix(pal.roof, pal.wood_dark, 0.52);
    let barn_roof_hi = mix(barn_roof, rgba(246, 236, 210), 0.28);
    c.fill_rect(x, y + 5, w, h - 5, pal.wall);
    c.fill_rect(x - 1, y + 5, w + 2, 2, shade(barn_roof, 0.78));
    // Gambrel profile: steep upper slope, flared lower eaves.
    for i in 0..3 {
        c.fill_rect(x + 2 + i, y + 2 + i, w - 4 - i * 2, 1, barn_roof);
    }
    c.fill_rect(x - 1, y + 6, w + 2, 1, barn_roof_hi);
    // Hayloft cupola.
    c.fill_rect(x + w / 2 - 2, y, 4, 3, pal.wall);
    c.fill_rect(x + w / 2 - 3, y - 1, 6, 1, barn_roof);
    c.set(x + w / 2, y + 1, pal.lit);
    // Big braced doors with pale trim.
    c.fill_rect(x + 2, y + 8, w - 4, h - 8, pal.wood_dark);
    c.fill_rect(x + 3, y + 9, w - 6, h - 10, pal.wood);
    let trim = mix(pal.wall_light, rgba(250, 246, 232), 0.45);
    c.fill_rect(x + 3, y + 9, w - 6, 1, trim);
    for k in 0..(w - 7).max(1) {
        c.set(x + 3 + k, y + 9 + k.min(h - 11), trim);
        c.set(x + w - 4 - k, y + 9 + k.min(h - 11), trim);
    }
    c.fill_rect(x + w / 2, y + 8, 1, h - 8, pal.wood_dark);
    c.fill_rect(x + 2, y + 8, 1, h - 8, pal.wall_light);
    c.fill_rect(x + w - 3, y + 8, 1, h - 8, shade(pal.wall, 0.72));
}

fn draw_cooling_tower(c: &mut PixelCanvas, x: i32, y: i32, w: i32, h: i32, pal: &BuildingPalette) {
    // Hyperboloid waist: wide base, pinched middle, flared rim.
    for i in 0..h {
        let t = i as f32 / (h - 1).max(1) as f32;
        let waist = (t * std::f32::consts::PI).sin() * 0.30;
        let half = (w as f32 * 0.5 * (1.0 - waist)).round() as i32;
        let cx = x + w / 2;
        c.fill_rect(cx - half, y + i, half * 2, 1, mix(pal.wall_light, pal.metal, 0.22));
    }
    c.fill_rect(x + 1, y, w - 2, 1, shade(pal.wall_light, 1.10));
    c.fill_rect(x + 2, y + h - 1, w - 4, 1, shade(pal.stone, 0.74));
    c.fill_rect(x + w / 2 - 1, y + 2, 1, h - 4, shade(pal.wall, 0.84));
    for (sx, sy) in [(2, 0), (-3, 2), (1, 4)] {
        c.fill_circle(x + w / 2 + sx, y - 2 - sy, 2, rgba(216, 222, 232));
        c.set(x + w / 2 + sx, y - 4 - sy, rgba(238, 242, 248));
    }
}

fn draw_power_pylon(c: &mut PixelCanvas, x: i32, y: i32, pal: &BuildingPalette) {
    let metal = shade(pal.metal, 0.86);
    c.fill_rect(x, y + 3, 1, 12, metal);
    c.fill_rect(x + 5, y + 3, 1, 12, metal);
    for i in 0..4 {
        c.set(x + 1 + i, y + 5 + i * 3, metal);
        c.set(x + 4 - i, y + 5 + i * 3, metal);
    }
    c.fill_rect(x - 1, y + 3, 8, 1, metal);
    c.fill_rect(x + 1, y + 1, 3, 2, metal);
    c.set(x + 2, y, rgba(230, 92, 70));
    c.fill_rect(x - 2, y + 4, 2, 1, metal);
    c.fill_rect(x + 5, y + 4, 2, 1, metal);
    c.set(x - 3, y + 5, rgba(240, 220, 120));
    c.set(x + 7, y + 5, rgba(240, 220, 120));
}

fn draw_mine_headframe(c: &mut PixelCanvas, x: i32, y: i32, pal: &BuildingPalette) {
    let beam = pal.wood_dark;
    // Thick A-frame legs with pale cross-braces.
    for i in 0..13 {
        let yy = y + 13 - i;
        c.fill_rect(x + i / 2, yy, 2, 1, beam);
        c.fill_rect(x + 12 - i / 2, yy, 2, 1, beam);
        if i % 4 == 0 {
            c.fill_rect(x + 1 + i / 2, yy, 11 - i, 1, shade(beam, 1.24));
        }
    }
    // Winding wheel, hub and cable dropping into the adit.
    c.fill_circle(x + 6, y + 1, 2, shade(pal.metal, 0.8));
    c.fill_circle(x + 6, y + 1, 1, pal.wood_dark);
    c.set(x + 5, y - 1, shade(pal.metal, 1.3));
    c.set(x + 7, y + 3, shade(pal.metal, 0.7));
    c.fill_rect(x + 6, y + 4, 1, 9, shade(pal.metal, 0.9));
    c.set(x + 6, y + 13, rgba(255, 196, 86));
}

fn draw_ore_cart(c: &mut PixelCanvas, x: i32, y: i32, pal: &BuildingPalette) {
    c.fill_rect(x, y, 5, 3, pal.metal);
    c.fill_rect(x + 1, y - 1, 3, 1, shade(pal.metal, 0.78));
    c.set(x + 1, y - 2, rgba(188, 126, 74));
    c.set(x + 3, y - 2, rgba(144, 154, 168));
    c.set(x + 1, y + 3, pal.wood_dark);
    c.set(x + 4, y + 3, pal.wood_dark);
}

fn draw_greenhouse_frame(c: &mut PixelCanvas, pal: &BuildingPalette) {
    c.fill_rect(3, 4, 22, 1, pal.metal);
    for bx in (4..25).step_by(5) {
        c.fill_rect(bx, 4, 1, 19, pal.metal);
        c.set(bx, 3, pal.metal);
    }
    for y in 5..23 {
        for x in 4..24 {
            if x % 5 == 0 {
                continue;
            }
            if y % 6 == 0 {
                c.blend(x, y, [86, 130, 148, 190]);
            } else {
                c.blend(x, y, [126, 216, 238, 62]);
            }
        }
    }
    c.fill_rect(4, 3, 20, 1, pal.glass_hi);
    // Roof vents.
    for vx in [7, 16] {
        c.fill_rect(vx, 2, 3, 2, pal.glass_hi);
        c.set(vx + 1, 1, pal.metal);
    }
}

// --- Building composites ----------------------------------------------------

// --- Primitive architecture -------------------------------------------------
// Stone & Fire and Agriculture have their own atlas rows (`Hide` and
// `Wattle`). Both route through this section before any modern draw helper is
// reached, so a tent can never accidentally inherit plaster, glazing or a
// masonry chimney from the shared cottage code.

/// Bresenham line used by pole frames, guy ropes and wattle sticks.
fn px_line(c: &mut PixelCanvas, x0: i32, y0: i32, x1: i32, y1: i32, col: [u8; 4]) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let (mut x, mut y) = (x0, y0);
    loop {
        c.set(x, y, col);
        if x == x1 && y == y1 {
            break;
        }
        let e2 = err * 2;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

/// Conical hide tent with crossed poles, guy ropes and a folded entrance flap.
fn draw_hide_tent(
    c: &mut PixelCanvas,
    cx: i32,
    base_y: i32,
    half_w: i32,
    height: i32,
    pal: &BuildingPalette,
    _seed: u32,
    flap_open: bool,
) {
    let hide = pal.wall;
    let dark = pal.wall_dark;
    let light = pal.wall_light;
    let apex_y = base_y - height;

    // Poles first so their tips read above the canopy.
    px_line(c, cx, apex_y - 4, cx - half_w - 3, base_y + 1, pal.wood_dark);
    px_line(c, cx, apex_y - 4, cx + half_w + 3, base_y + 1, pal.wood_dark);

    for i in 0..height {
        let y = apex_y + i;
        let half = ((i as f32 / height.max(1) as f32) * half_w as f32).round() as i32;
        for x in (cx - half)..=(cx + half) {
            let body = if x < cx - half / 2 {
                light
            } else if x > cx + half / 2 {
                dark
            } else {
                hide
            };
            let col = if (x + y * 3) % 11 == 0 { dark } else { body };
            c.set(x, y, col);
        }
    }

    // Ragged hide hem and ground pegs.
    for x in (cx - half_w)..=(cx + half_w) {
        if x % 3 == 0 {
            c.set(x, base_y + 1, shade(hide, 0.82));
        }
    }
    for x in [cx - half_w - 3, cx + half_w + 3] {
        c.set(x, base_y + 1, pal.wood_dark);
        px_line(c, cx, apex_y + 2, x, base_y, shade(pal.wood, 0.86));
    }
    // Smoke hole.
    c.fill_rect(cx - 1, apex_y, 2, 1, rgba(48, 38, 30));
    c.set(cx + 2, apex_y - 1, dark);

    if flap_open {
        let dh = (height as f32 * 0.42) as i32;
        for i in 0..dh {
            let half = (i as f32 / dh.max(1) as f32 * 2.4) as i32;
            c.fill_rect(cx - half, base_y - dh + i, half * 2 + 1, 1, rgba(44, 34, 28));
        }
        c.fill_rect(cx + 2, base_y - dh, 2, 3, light);
    }
}

/// Rounded brush/twig dome shelter.
fn draw_brush_hut(c: &mut PixelCanvas, cx: i32, base_y: i32, r: i32, h: i32, pal: &BuildingPalette) {
    for i in 0..h {
        let t = (i as f32 + 1.0) / h.max(1) as f32;
        let half = (r as f32 * (t * std::f32::consts::FRAC_PI_2).sin()).round() as i32;
        let y = base_y - h + i;
        let body = if i % 3 == 0 { pal.wall_dark } else { pal.wall };
        c.fill_rect(cx - half, y, half * 2 + 1, 1, body);
    }
    for k in [-5, -2, 1, 4] {
        px_line(c, cx + k, base_y, cx + k / 2, base_y - h + 2, pal.wood_dark);
    }
    c.fill_rect(cx - 2, base_y - 4, 4, 4, rgba(44, 34, 28));
    c.set(cx - 1, base_y - 5, pal.wood);
}

/// Slanted hide lean-to braced on two forked poles.
fn draw_lean_to(c: &mut PixelCanvas, cx: i32, base_y: i32, w: i32, h: i32, pal: &BuildingPalette) {
    let left = cx - w / 2;
    for i in 0..h {
        let x = left - i / 3;
        let y = base_y - h + i;
        let col = if i % 4 == 0 { pal.wall_dark } else { pal.wall };
        c.fill_rect(x, y, w, 1, col);
    }
    let top_x = left - (h - 1) / 3;
    px_line(c, top_x, base_y - h, left + 1, base_y, pal.wood_dark);
    px_line(c, top_x + w - 1, base_y - h, left + w, base_y, pal.wood_dark);
    c.fill_rect(top_x - 1, base_y - h - 1, 3, 1, pal.wood);
    c.fill_rect(top_x + w - 2, base_y - h - 1, 3, 1, pal.wood);
    // Pegged windward edge.
    for x in (top_x..top_x + w).step_by(4) {
        c.set(x, base_y - h + 1, pal.wall_light);
    }
    c.set(left + w - 2, base_y + 1, pal.wood_dark);
}

/// Sunken earth lodge / dugout with a stone kerb and low entry.
fn draw_dugout(c: &mut PixelCanvas, cx: i32, base_y: i32, pal: &BuildingPalette) {
    for i in 0..7 {
        let half = 9 - (i * i) / 12;
        let y = base_y - 7 + i;
        c.fill_rect(cx - half, y, half * 2 + 1, 1, shade(pal.wall, 0.88 - i as f32 * 0.02));
    }
    for x in (cx - 9..cx + 10).step_by(2) {
        c.set(x, base_y, pal.stone);
    }
    c.fill_rect(cx - 3, base_y - 4, 6, 4, rgba(40, 32, 26));
    c.fill_rect(cx - 2, base_y - 3, 4, 1, rgba(64, 50, 40));
}

/// Stone-ringed cooking fire. The oldest and most legible Stone Age marker.
fn draw_fire_pit(c: &mut PixelCanvas, cx: i32, base_y: i32, pal: &BuildingPalette, big: bool) {
    let r = if big { 6 } else { 4 };
    for i in 0..12 {
        let a = i as f32 / 12.0 * std::f32::consts::TAU;
        let x = cx + (a.cos() * r as f32) as i32;
        let y = base_y + (a.sin() * (r as f32 * 0.55)) as i32;
        c.set(x, y, if i % 2 == 0 { pal.stone } else { shade(pal.stone, 0.74) });
    }
    c.fill_rect(cx - r + 1, base_y - 1, r * 2 - 1, 2, rgba(64, 50, 40));
    c.fill_rect(cx - 4, base_y - 2, 9, 1, pal.wood);
    c.fill_rect(cx - 2, base_y - 3, 5, 1, pal.wood_dark);
    c.fill_circle(cx, base_y - 4, if big { 3 } else { 2 }, rgba(236, 104, 36));
    c.fill_circle(cx, base_y - 5, if big { 2 } else { 1 }, rgba(255, 206, 78));
    c.set(cx, base_y - 8, rgba(255, 246, 172));
    c.set(cx + 2, base_y - 7, rgba(238, 112, 34));
}

/// Frame of poles with hanging meat strips or herb bundles.
fn draw_drying_rack(
    c: &mut PixelCanvas,
    x: i32,
    base_y: i32,
    w: i32,
    h: i32,
    pal: &BuildingPalette,
    herbs: bool,
) {
    c.fill_rect(x, base_y - h, 1, h, pal.wood_dark);
    c.fill_rect(x + w, base_y - h, 1, h, pal.wood_dark);
    c.fill_rect(x, base_y - h, w + 1, 1, pal.wood);
    for k in 0..(w / 3).max(1) {
        let sx = x + 2 + k * 3;
        let col = if herbs {
            pal.leaf
        } else {
            rgba(154, 72, 58)
        };
        c.fill_rect(sx, base_y - h + 1, 2, 4 + (k % 2) as i32, col);
        if herbs {
            c.set(sx, base_y - h + 6 + (k % 2) as i32, shade(col, 1.2));
        }
    }
    c.fill_rect(x, base_y, w + 1, 1, shade(pal.stone, 0.8));
}

/// Low brush fence used around fields, huts and stock.
fn draw_fence(c: &mut PixelCanvas, x: i32, base_y: i32, w: i32, pal: &BuildingPalette) {
    for px in (x..=x + w).step_by(4) {
        c.fill_rect(px, base_y - 4, 1, 4, pal.wood_dark);
        c.set(px, base_y - 5, pal.wood);
    }
    c.fill_rect(x, base_y - 3, w + 1, 1, pal.wood);
    c.fill_rect(x, base_y - 1, w + 1, 1, shade(pal.wood, 0.84));
}

/// Ring of fieldstones, optionally ringed tightly around a fire.
fn draw_stone_ring(c: &mut PixelCanvas, cx: i32, cy: i32, r: i32, pal: &BuildingPalette) {
    for i in 0..14 {
        let a = i as f32 / 14.0 * std::f32::consts::TAU;
        let x = cx + (a.cos() * r as f32) as i32;
        let y = cy + (a.sin() * (r as f32 * 0.5)) as i32;
        c.fill_rect(x, y, 2, 1, if i % 3 == 0 { shade(pal.stone, 1.1) } else { pal.stone });
    }
}

/// Painted clan totem / calendar pole.
fn draw_totem(c: &mut PixelCanvas, x: i32, base_y: i32, pal: &BuildingPalette, tall: bool) {
    let h = if tall { 16 } else { 11 };
    c.fill_rect(x, base_y - h, 2, h, pal.wood);
    c.fill_rect(x, base_y - h, 1, h, shade(pal.wood, 1.14));
    for (k, col) in [pal.accent, pal.trim, pal.accent].iter().enumerate() {
        c.fill_rect(x, base_y - h + 2 + k as i32 * 4, 2, 2, *col);
    }
    c.fill_rect(x - 1, base_y - h - 1, 4, 2, pal.wood_dark);
    c.set(x, base_y - h, pal.lit);
}

/// Stacked stone cairn used as a trail marker or signal platform.
fn draw_cairn(c: &mut PixelCanvas, cx: i32, base_y: i32, pal: &BuildingPalette) {
    for row in 0..4 {
        let half = 5 - row;
        let y = base_y - 2 - row * 2;
        c.fill_rect(cx - half, y, half * 2 + 1, 2, if row % 2 == 0 { pal.stone } else { shade(pal.stone, 0.84) });
    }
    c.fill_rect(cx - 1, base_y - 11, 3, 1, pal.stone);
}

/// Knapping boulder, antler hammer and a scatter of flint flakes.
fn draw_knapping_stone(c: &mut PixelCanvas, x: i32, base_y: i32, pal: &BuildingPalette) {
    c.fill_circle(x, base_y - 2, 3, shade(pal.stone, 0.92));
    c.fill_circle(x - 1, base_y - 3, 2, shade(pal.stone, 1.08));
    c.set(x + 2, base_y - 4, pal.wood);
    c.set(x + 3, base_y - 5, pal.wall_light);
    for (dx, dy) in [(-5, 0), (-4, -1), (4, 0), (6, -1), (1, 1)] {
        c.set(x + dx, base_y + dy, rgba(214, 214, 206));
    }
}

/// Clan charm/bone pole beside a seer's tent.
fn draw_charm_pole(c: &mut PixelCanvas, x: i32, base_y: i32, pal: &BuildingPalette) {
    c.fill_rect(x, base_y - 13, 1, 13, pal.wood_dark);
    c.fill_rect(x, base_y - 14, 3, 1, pal.wood);
    for k in 0..3 {
        let y = base_y - 11 + k * 3;
        c.fill_rect(x + 1, y, 2, 1, pal.wall_light);
        c.set(x + 2, y + 1, pal.accent);
    }
    c.set(x, base_y - 15, pal.trim);
}

/// Hide awning on four poles: the first market / meeting shelter.
fn draw_hide_awning(c: &mut PixelCanvas, cx: i32, base_y: i32, w: i32, h: i32, pal: &BuildingPalette) {
    let left = cx - w / 2;
    c.fill_rect(left, base_y - 3, 1, 3, pal.wood_dark);
    c.fill_rect(left + w - 1, base_y - 3, 1, 3, pal.wood_dark);
    c.fill_rect(left + 1, base_y - h, 1, h - 2, pal.wood_dark);
    c.fill_rect(left + w - 2, base_y - h, 1, h - 2, pal.wood_dark);
    for i in 0..4 {
        c.fill_rect(left + i, base_y - h - 1 + i, w - i * 2, 1, if i % 2 == 0 { pal.wall } else { pal.wall_dark });
    }
    for k in 0..(w / 4).max(1) {
        c.fill_rect(left + 2 + k * 4, base_y - h + 4, 2, 3, pal.accent);
    }
}

/// Woven basket / grain bundle.
fn draw_basket(c: &mut PixelCanvas, x: i32, base_y: i32, pal: &BuildingPalette) {
    c.fill_rect(x, base_y - 4, 5, 4, pal.wood);
    c.fill_rect(x, base_y - 4, 5, 1, pal.wood_dark);
    c.fill_rect(x + 1, base_y - 5, 3, 1, pal.crop_b);
    c.set(x + 2, base_y - 6, pal.crop_b);
    for k in 0..3 {
        c.set(x + k, base_y - 3, shade(pal.wood, 1.2));
    }
}

/// Bundled hides / butchered meat hung from a tripod.
fn draw_hide_bundle(c: &mut PixelCanvas, cx: i32, base_y: i32, pal: &BuildingPalette) {
    px_line(c, cx - 4, base_y, cx, base_y - 9, pal.wood_dark);
    px_line(c, cx + 4, base_y, cx, base_y - 9, pal.wood_dark);
    c.fill_rect(cx - 3, base_y - 8, 6, 2, pal.wall);
    c.fill_rect(cx - 2, base_y - 6, 4, 3, rgba(150, 70, 58));
    c.fill_rect(cx - 2, base_y - 6, 4, 1, rgba(190, 96, 74));
}

/// Small cultivated plot with earth rows, sprouts and a brush fence.
fn draw_primitive_field(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    wealth: WealthTier,
    _seed: u32,
    fence: bool,
) {
    c.fill_rect(3, 10, 22, 14, shade(pal.soil, 0.78));
    c.fill_rect(4, 11, 20, 12, pal.soil);
    for row in 0..4 {
        let y = 12 + row * 3;
        c.fill_rect(5, y + 1, 18, 1, shade(pal.soil, 0.6));
        let crop = if (row + wealth.index() as i32) % 2 == 0 {
            pal.crop_a
        } else {
            pal.crop_b
        };
        c.fill_rect(5, y, 18, 2, crop);
        for gx in (5..22).step_by(3) {
            c.set(gx, y, shade(crop, 1.2));
            c.set(gx + 1, y + 1, pal.leaf);
        }
    }
    if fence {
        draw_fence(c, 3, 9, 21, pal);
        draw_fence(c, 3, 25, 21, pal);
    } else {
        for x in (4..25).step_by(6) {
            c.set(x, 24, pal.stone);
        }
    }
    // Digging stick and a seed basket keep it visibly worked land.
    c.fill_rect(24, 8, 1, 8, pal.wood_dark);
    c.set(24, 7, pal.stone);
    draw_basket(c, 2, 20, pal);
}

/// Round wattle-and-daub hut with a conical thatch roof.
fn draw_wattle_hut(
    c: &mut PixelCanvas,
    cx: i32,
    base_y: i32,
    half_w: i32,
    wall_h: i32,
    roof_h: i32,
    pal: &BuildingPalette,
    seed: u32,
    door: bool,
) {
    let material = BuildingMaterial::Wattle;
    for i in 0..wall_h {
        let t = (i as f32 + 1.0) / wall_h.max(1) as f32;
        let half = if t < 0.3 {
            (half_w as f32 * (0.72 + 0.28 * t / 0.3)).round() as i32
        } else {
            half_w
        };
        c.fill_rect(cx - half, base_y - wall_h + i, half * 2 + 1, 1, pal.wall);
    }
    clad_walls(c, pal.wall, pal, material, seed);
    // Dark base course of packed earth.
    c.fill_rect(cx - half_w, base_y - 1, half_w * 2 + 1, 1, shade(pal.stone, 0.78));

    let eave_y = base_y - wall_h + 1;
    for i in 0..roof_h {
        let t = i as f32 / (roof_h.max(1) - 1) as f32;
        let half = ((half_w as f32 + 2.5) * (1.0 - t * 0.88)).round() as i32;
        c.fill_rect(cx - half, eave_y - roof_h + i, half * 2 + 1, 1, pal.roof);
    }
    clad_roof(c, pal.roof, pal, material);
    // Ragged thatch hem.
    for x in (cx - half_w - 2)..=(cx + half_w + 2) {
        if x % 2 == 0 {
            c.set(x, eave_y + 1, pal.roof_dark);
        }
    }
    c.fill_rect(cx - 1, eave_y - roof_h, 2, 1, rgba(48, 38, 30));
    c.set(cx + 2, eave_y - roof_h - 1, pal.roof_hi);

    if door {
        c.fill_rect(cx - 2, base_y - 5, 5, 5, rgba(44, 34, 28));
        c.fill_rect(cx - 1, base_y - 4, 3, 3, rgba(30, 24, 20));
        c.fill_rect(cx + 3, base_y - 5, 1, 5, pal.wood);
    }
}

/// Raised granary on stilts with a conical cap and a ladder.
fn draw_granary(c: &mut PixelCanvas, x: i32, base_y: i32, w: i32, h: i32, pal: &BuildingPalette) {
    for sx in [x + 2, x + w - 2] {
        c.fill_rect(sx, base_y - 5, 1, 5, pal.wood_dark);
    }
    c.fill_rect(x, base_y - h, w, h - 5, pal.wall);
    c.fill_rect(x - 1, base_y - h + 2, w + 2, 1, pal.wall_dark);
    c.fill_rect(x - 1, base_y - 6, w + 2, 1, pal.wood);
    for i in 0..4 {
        let half = w / 2 + 2 - i;
        c.fill_rect(x + w / 2 - half, base_y - h - 4 + i, half * 2, 1, pal.roof);
    }
    c.set(x + w / 2, base_y - h - 5, pal.roof_hi);
    c.fill_rect(x + w, base_y - h + 2, 1, h - 2, pal.wood);
    for ry in (base_y - h + 3..base_y - 2).step_by(2) {
        c.set(x + w - 1, ry, pal.wood_dark);
    }
}

/// Stone-lined well with a tiny thatch gable and a bucket rope.
fn draw_well(c: &mut PixelCanvas, x: i32, base_y: i32, pal: &BuildingPalette) {
    c.fill_rect(x, base_y - 5, 7, 5, pal.stone);
    c.fill_rect(x + 1, base_y - 6, 5, 1, shade(pal.stone, 1.12));
    c.fill_rect(x + 1, base_y - 4, 5, 2, rgba(52, 60, 66));
    c.fill_rect(x + 1, base_y - 4, 5, 1, rgba(96, 132, 146));
    c.fill_rect(x, base_y - 11, 1, 6, pal.wood_dark);
    c.fill_rect(x + 6, base_y - 11, 1, 6, pal.wood_dark);
    c.fill_rect(x - 1, base_y - 12, 9, 2, pal.roof);
    c.fill_rect(x, base_y - 13, 7, 1, pal.roof_dark);
    c.fill_rect(x + 3, base_y - 10, 1, 3, pal.wood);
    c.set(x + 3, base_y - 7, pal.wood);
}

/// Thatched market stall with a plank counter and produce baskets.
fn draw_market_stall(c: &mut PixelCanvas, x: i32, base_y: i32, w: i32, pal: &BuildingPalette, thatch: bool) {
    c.fill_rect(x, base_y - 7, 1, 7, pal.wood_dark);
    c.fill_rect(x + w, base_y - 7, 1, 7, pal.wood_dark);
    let roof = if thatch { pal.roof } else { pal.wall };
    for i in 0..3 {
        c.fill_rect(x - 1 + i, base_y - 11 + i, w + 3 - i * 2, 1, if i % 2 == 0 { roof } else { shade(roof, 0.86) });
    }
    c.fill_rect(x, base_y - 4, w + 1, 1, pal.wood);
    c.fill_rect(x + 1, base_y - 3, w - 1, 3, shade(pal.wood, 0.86));
    draw_basket(c, x + 2, base_y - 4, pal);
    draw_basket(c, x + w - 4, base_y - 4, pal);
}

/// Open thatch pavilion: posts, a gable roof and stone seats. Used for the
/// Agriculture-era academy and council ground.
fn draw_open_pavilion(c: &mut PixelCanvas, pal: &BuildingPalette) {
    for x in [4, 8, 19, 23] {
        c.fill_rect(x, 13, 1, 11, pal.wood_dark);
        c.fill_rect(x - 1, 23, 3, 1, pal.stone);
    }
    c.fill_rect(3, 12, 22, 1, pal.wood);
    for i in 0..5 {
        let half = 13 - i;
        c.fill_rect(14 - half, 7 + i, half * 2, 1, pal.roof);
    }
    clad_roof(c, pal.roof, pal, BuildingMaterial::Wattle);
    c.fill_rect(8, 4, 12, 1, pal.roof_hi);
    c.fill_rect(13, 3, 2, 1, pal.roof_dark);
    // Stone seats and a teaching board of stretched hide.
    c.fill_rect(6, 22, 5, 2, pal.stone);
    c.fill_rect(17, 22, 5, 2, pal.stone);
    c.fill_rect(12, 15, 5, 5, pal.wall);
    c.fill_rect(13, 16, 3, 1, pal.wood_dark);
    c.fill_rect(13, 18, 3, 1, pal.wood_dark);
    draw_totem(c, 2, 24, pal, false);
}

/// Pottery kiln under a lean-to: the first real workshop.
fn draw_kiln_shed(c: &mut PixelCanvas, pal: &BuildingPalette) {
    // Open shed: four posts and a thatch awning.
    for x in [3, 21] {
        c.fill_rect(x, 11, 1, 13, pal.wood_dark);
    }
    c.fill_rect(3, 10, 20, 1, pal.wood);
    for i in 0..4 {
        c.fill_rect(2 + i, 7 + i, 22 - i * 2, 1, pal.roof);
    }
    clad_roof(c, pal.roof, pal, BuildingMaterial::Wattle);
    // Dome kiln with a stoke hole and smoke.
    c.fill_circle(11, 19, 5, pal.wall);
    c.fill_circle(11, 18, 4, shade(pal.wall, 1.06));
    c.fill_rect(9, 20, 4, 3, rgba(40, 32, 26));
    c.fill_rect(10, 20, 2, 2, rgba(236, 126, 46));
    c.set(11, 13, rgba(150, 150, 150));
    c.set(12, 12, rgba(180, 180, 180));
    // Green pots drying beside the kiln.
    for (px, py) in [(19, 20), (22, 21), (20, 23)] {
        c.fill_rect(px, py, 2, 2, rgba(166, 98, 62));
        c.set(px, py - 1, rgba(198, 126, 82));
    }
}

/// Longhouse: rectangular wattle walls under a thatched gable.
fn draw_longhouse(c: &mut PixelCanvas, pal: &BuildingPalette, seed: u32) {
    c.fill_rect(3, 14, 22, 10, pal.wall);
    clad_walls(c, pal.wall, pal, BuildingMaterial::Wattle, seed);
    // Gable roof.
    for i in 0..6 {
        let half = 13 - i;
        c.fill_rect(14 - half, 8 + i, half * 2, 1, pal.roof);
    }
    clad_roof(c, pal.roof, pal, BuildingMaterial::Wattle);
    c.fill_rect(2, 13, 24, 1, pal.roof_hi);
    c.fill_rect(2, 23, 24, 1, shade(pal.stone, 0.78));
    // Door and shuttered smoke openings (no glass).
    c.fill_rect(12, 18, 5, 6, rgba(44, 34, 28));
    c.fill_rect(13, 19, 3, 4, rgba(30, 24, 20));
    for x in [6, 20] {
        c.fill_rect(x, 16, 3, 2, rgba(54, 42, 32));
        c.fill_rect(x, 16, 3, 1, pal.wood_dark);
    }
    // Gable-end posts.
    c.fill_rect(3, 14, 1, 10, pal.wood_dark);
    c.fill_rect(24, 14, 1, 10, pal.wood_dark);
}

fn draw_stone_age_building(
    c: &mut PixelCanvas,
    kind: BuildingKind,
    pal: &BuildingPalette,
    wealth: WealthTier,
    seed: u32,
) {
    let base_y = 24;
    match kind {
        BuildingKind::Hearth => draw_fire_pit(c, 14, 22, pal, true),
        BuildingKind::Hut => {
            match (seed.wrapping_add(wealth.index() as u32)) % 4 {
                0 => draw_hide_tent(c, 14, base_y, 8, 15, pal, seed, true),
                1 => draw_lean_to(c, 14, base_y, 17, 14, pal),
                2 => {
                    draw_brush_hut(c, 13, base_y, 8, 9, pal);
                    draw_fire_pit(c, 22, 24, pal, false);
                }
                _ => {
                    draw_dugout(c, 14, base_y, pal);
                    draw_fire_pit(c, 23, 25, pal, false);
                }
            }
            if wealth >= WealthTier::Comfortable {
                draw_drying_rack(c, 2, base_y, 7, 9, pal, false);
            }
        }
        BuildingKind::House => {
            draw_hide_tent(c, 11, base_y, 9, 17, pal, seed, true);
            draw_lean_to(c, 22, base_y, 9, 9, pal);
            if wealth >= WealthTier::Comfortable {
                draw_fence(c, 2, 26, 8, pal);
            }
        }
        BuildingKind::Estate => {
            draw_hide_tent(c, 14, base_y, 10, 18, pal, seed, true);
            draw_hide_tent(c, 4, base_y, 4, 8, pal, seed + 3, false);
            draw_hide_tent(c, 24, base_y, 4, 8, pal, seed + 7, false);
            draw_banner(c, 26, 6, pal);
        }
        BuildingKind::FarmPlot => draw_primitive_field(c, pal, wealth, seed, true),
        BuildingKind::Barn => {
            draw_drying_rack(c, 4, base_y, 12, 12, pal, false);
            draw_hide_bundle(c, 21, base_y, pal);
            draw_basket(c, 2, 24, pal);
        }
        BuildingKind::Clinic => {
            draw_hide_tent(c, 9, base_y, 6, 12, pal, seed, true);
            draw_drying_rack(c, 17, base_y, 8, 10, pal, true);
            draw_fire_pit(c, 22, 25, pal, false);
        }
        BuildingKind::Academy => {
            draw_stone_ring(c, 14, 22, 8, pal);
            draw_fire_pit(c, 14, 22, pal, true);
            draw_totem(c, 5, base_y, pal, true);
            c.fill_rect(20, 22, 4, 2, pal.stone);
        }
        BuildingKind::Workshop => {
            draw_lean_to(c, 12, base_y, 15, 13, pal);
            draw_knapping_stone(c, 21, 25, pal);
        }
        BuildingKind::Lab => {
            draw_hide_tent(c, 11, base_y, 7, 14, pal, seed, true);
            draw_charm_pole(c, 21, base_y, pal);
            draw_fire_pit(c, 23, 25, pal, false);
        }
        BuildingKind::Launchpad => {
            draw_stone_ring(c, 14, 24, 10, pal);
            draw_cairn(c, 14, base_y, pal);
            draw_fire_pit(c, 14, 15, pal, true);
            draw_totem(c, 22, base_y, pal, true);
        }
        BuildingKind::Market => {
            draw_hide_awning(c, 13, base_y, 18, 12, pal);
            draw_basket(c, 6, 25, pal);
            draw_basket(c, 20, 25, pal);
            draw_hide_bundle(c, 13, 25, pal);
        }
    }
}

fn draw_agriculture_building(
    c: &mut PixelCanvas,
    kind: BuildingKind,
    pal: &BuildingPalette,
    wealth: WealthTier,
    seed: u32,
) {
    let base_y = 25;
    match kind {
        BuildingKind::Hearth => {
            draw_fire_pit(c, 13, 22, pal, true);
            draw_basket(c, 19, 25, pal);
        }
        BuildingKind::Hut => draw_wattle_hut(c, 14, base_y, 7, 9, 8, pal, seed, true),
        BuildingKind::House => {
            draw_wattle_hut(c, 10, base_y, 9, 10, 9, pal, seed, true);
            draw_well(c, 21, base_y, pal);
            draw_fence(c, 2, 26, 7, pal);
        }
        BuildingKind::Estate => {
            draw_longhouse(c, pal, seed);
            draw_fence(c, 2, 27, 24, pal);
            draw_banner(c, 26, 5, pal);
        }
        BuildingKind::FarmPlot => {
            draw_primitive_field(c, pal, wealth, seed, true);
            draw_granary(c, 4, 13, 6, 7, pal);
        }
        BuildingKind::Barn => {
            draw_granary(c, 6, base_y, 9, 12, pal);
            draw_basket(c, 18, base_y, pal);
            draw_basket(c, 23, base_y, pal);
            draw_fence(c, 17, 26, 8, pal);
        }
        BuildingKind::Clinic => {
            draw_wattle_hut(c, 8, base_y, 6, 8, 7, pal, seed, true);
            draw_drying_rack(c, 16, base_y, 8, 11, pal, true);
            draw_basket(c, 24, base_y, pal);
        }
        BuildingKind::Academy => draw_open_pavilion(c, pal),
        BuildingKind::Workshop => draw_kiln_shed(c, pal),
        BuildingKind::Lab => {
            draw_wattle_hut(c, 18, base_y, 6, 8, 7, pal, seed, true);
            draw_stone_ring(c, 7, 22, 5, pal);
            draw_totem(c, 3, base_y, pal, false);
            draw_drying_rack(c, 22, base_y, 5, 9, pal, true);
        }
        BuildingKind::Launchpad => {
            draw_stone_ring(c, 14, 24, 10, pal);
            draw_fire_pit(c, 14, 22, pal, true);
            draw_totem(c, 23, base_y, pal, true);
            draw_cairn(c, 5, base_y, pal);
        }
        BuildingKind::Market => {
            draw_market_stall(c, 1, base_y, 10, pal, true);
            draw_market_stall(c, 15, base_y, 10, pal, false);
            draw_basket(c, 13, base_y, pal);
        }
    }
}

fn draw_primitive_building(
    c: &mut PixelCanvas,
    kind: BuildingKind,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
    seed: u32,
) {
    if material.is_stone_age() {
        draw_stone_age_building(c, kind, pal, wealth, seed);
    } else {
        draw_agriculture_building(c, kind, pal, wealth, seed);
    }
}

fn make_building_variant(
    kind: BuildingKind,
    material: BuildingMaterial,
    cult: CultureStyle,
    wealth: WealthTier,
    outline: [u8; 4],
) -> PixelCanvas {
    let mut c = PixelCanvas::new(28, 28);
    let pal = building_palette(material, cult, wealth);
    let seed = (building_kind_index(kind) as u32)
        .wrapping_mul(131)
        .wrapping_add(material.index() as u32 * 37)
        .wrapping_add(culture_index(cult) as u32 * 17)
        .wrapping_add(wealth.index() as u32 * 7);

    // Primitive eras take their own art path. No shared modern helper can leak
    // plaster, glazing, chimneys or framed roofs into these frames.
    if material.is_primitive() {
        draw_primitive_building(&mut c, kind, &pal, material, wealth, seed);
        c.apply_outline(outline);
        return c;
    }

    match kind {
        BuildingKind::Hearth => draw_hearth_building(&mut c, &pal, material, wealth, seed),
        BuildingKind::Hut => draw_hut_building(&mut c, &pal, material, wealth, seed),
        BuildingKind::House => draw_house_building(&mut c, &pal, material, wealth, seed),
        BuildingKind::Estate => draw_estate_building(&mut c, &pal, material, wealth, seed),
        BuildingKind::FarmPlot => draw_farm_building(&mut c, &pal, material, wealth, seed),
        BuildingKind::Barn => draw_farm_building(&mut c, &pal, material, wealth, seed),
        BuildingKind::Clinic => draw_clinic_building(&mut c, &pal, material, wealth, seed),
        BuildingKind::Academy => draw_academy_building(&mut c, &pal, material, wealth, seed),
        BuildingKind::Workshop => draw_workshop_building(&mut c, &pal, material, wealth, seed),
        BuildingKind::Lab => draw_lab_building(&mut c, &pal, material, wealth, seed),
        BuildingKind::Launchpad => draw_launchpad_building(&mut c, &pal, material, wealth, seed),
        BuildingKind::Market => draw_market_building(&mut c, &pal, material, wealth, seed),
    }
    c.apply_outline(outline);
    c
}

// ===========================================================================
// Progressive construction stages
// ===========================================================================

/// Structural family drives which skeleton the stage frames show. Material
/// families still share one silhouette so a settlement's buildings visibly
/// grow through the same phases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstructionFamily {
    Wood,
    Masonry,
    Steel,
}

#[inline]
fn construction_family(material: BuildingMaterial) -> ConstructionFamily {
    match material {
        BuildingMaterial::Hide
        | BuildingMaterial::Wattle
        | BuildingMaterial::Thatch
        | BuildingMaterial::Timber => ConstructionFamily::Wood,
        BuildingMaterial::Stone | BuildingMaterial::Brick | BuildingMaterial::Concrete => {
            ConstructionFamily::Masonry
        }
        BuildingMaterial::SteelGlass => ConstructionFamily::Steel,
    }
}

/// Ground, survey and scaffold colours shared by every stage. The string and
/// flag take the culture accent from the material palette so the four cultures
/// stay readable even before a wall exists.
struct StageColors {
    dirt: [u8; 4],
    dirt_dark: [u8; 4],
    dirt_light: [u8; 4],
    string: [u8; 4],
    stake: [u8; 4],
    stake_light: [u8; 4],
    stake_dark: [u8; 4],
    scaffold: [u8; 4],
    scaffold_dark: [u8; 4],
    rust: [u8; 4],
}

fn stage_colors(pal: &BuildingPalette, material: BuildingMaterial) -> StageColors {
    let (stake, stake_light, stake_dark) = match construction_family(material) {
        ConstructionFamily::Wood => (
            pal.wood,
            mix(pal.wood, rgba(220, 176, 118), 0.45),
            pal.wood_dark,
        ),
        ConstructionFamily::Masonry => (
            pal.stone,
            shade(pal.stone, 1.16),
            shade(pal.stone, 0.68),
        ),
        ConstructionFamily::Steel => (
            pal.metal,
            shade(pal.metal, 1.18),
            shade(pal.metal, 0.66),
        ),
    };
    let (scaffold, scaffold_dark) = if construction_family(material) == ConstructionFamily::Steel {
        (pal.metal, shade(pal.metal, 0.62))
    } else {
        (rgba(150, 110, 64), rgba(98, 70, 40))
    };
    StageColors {
        dirt: rgba(108, 82, 54),
        dirt_dark: rgba(70, 52, 36),
        dirt_light: rgba(142, 112, 76),
        string: mix(pal.accent, rgba(238, 226, 190), 0.42),
        stake,
        stake_light,
        stake_dark,
        scaffold,
        scaffold_dark,
        rust: rgba(156, 88, 52),
    }
}

/// One 28x28 stage canvas, matching the size of `make_building_variant` so the
/// finished frame and every construction frame share the same footprint.
fn make_construction_stage(
    stage: BuildingStage,
    material: BuildingMaterial,
    cult: CultureStyle,
    outline: [u8; 4],
) -> PixelCanvas {
    let mut c = PixelCanvas::new(28, 28);
    let pal = building_palette(material, cult, WealthTier::Humble);
    let sc = stage_colors(&pal, material);
    match stage {
        BuildingStage::Plot => draw_construction_plot(&mut c, &pal, material, &sc),
        BuildingStage::Foundation => draw_construction_foundation(&mut c, &pal, material, &sc),
        BuildingStage::Frame => draw_construction_frame(&mut c, &pal, material, &sc),
        BuildingStage::Walls => draw_construction_walls(&mut c, &pal, material, &sc),
        BuildingStage::Roof => draw_construction_roof(&mut c, &pal, material, &sc),
        // Complete is served by the finished building sheet.
        BuildingStage::Complete => {}
    }
    c.apply_outline(outline);
    c
}

fn draw_stake(c: &mut PixelCanvas, x: i32, y: i32, h: i32, sc: &StageColors) {
    c.fill_rect(x, y, 1, h, sc.stake_dark);
    c.set(x, y, sc.stake_light);
    c.set(x, y + 1, sc.stake);
}

fn draw_ground_contact(c: &mut PixelCanvas, sc: &StageColors) {
    c.fill_rect(2, 24, 24, 2, sc.dirt_dark);
    c.fill_rect(3, 24, 22, 1, sc.dirt);
}

fn draw_stage_sill(c: &mut PixelCanvas, pal: &BuildingPalette, material: BuildingMaterial) {
    match construction_family(material) {
        ConstructionFamily::Wood => {
            c.fill_rect(5, 23, 18, 2, pal.wood_dark);
            c.fill_rect(5, 23, 18, 1, pal.wood);
        }
        ConstructionFamily::Masonry => {
            c.fill_rect(5, 23, 18, 2, pal.stone);
            c.fill_rect(5, 23, 18, 1, shade(pal.stone, 1.14));
        }
        ConstructionFamily::Steel => {
            c.fill_rect(5, 23, 18, 2, pal.metal);
            c.fill_rect(5, 23, 18, 1, pal.wall_light);
        }
    }
}

/// Door and window holes are painted as dark interiors, not holes, so the
/// stage reads as a building under construction rather than lace.
fn draw_stage_openings(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    door_top: i32,
) {
    let interior = rgba(38, 33, 30);
    let casing = if construction_family(material) == ConstructionFamily::Steel {
        pal.metal
    } else {
        pal.wood_dark
    };
    let window_y = door_top - 5;
    c.fill_rect(7, window_y, 4, 3, interior);
    c.fill_rect(7, window_y - 1, 4, 1, casing);
    c.set(9, window_y + 1, casing);
    c.fill_rect(11, door_top, 5, 24 - door_top, interior);
    c.fill_rect(10, door_top - 1, 1, 25 - door_top, casing);
    c.fill_rect(16, door_top - 1, 1, 25 - door_top, casing);
    c.fill_rect(10, door_top - 1, 7, 1, casing);
}

/// Stage 0: surveyed ground plot. Cleared dirt, stakes, string outline and a
/// culture-accent flag. No structure yet, so the frame stays low in the cell.
fn draw_construction_plot(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    sc: &StageColors,
) {
    if material.is_primitive() {
        draw_primitive_plot(c, pal, sc);
        return;
    }
    // Footprint widens toward the viewer like a raked building pad.
    for (y, x, w) in [
        (18, 9, 10),
        (19, 8, 12),
        (20, 6, 16),
        (21, 5, 18),
        (22, 4, 20),
        (23, 4, 20),
        (24, 5, 18),
    ] {
        c.fill_rect(x, y, w, 1, sc.dirt);
    }
    // Rake marks, turned soil and a lighter sunlit edge.
    c.fill_rect(5, 21, 18, 1, sc.dirt_light);
    for x in [8, 12, 17, 21] {
        c.fill_rect(x, 22, 1, 1, sc.dirt_dark);
    }
    for (x, y) in [(9, 23), (15, 20), (19, 23), (11, 19), (22, 20)] {
        c.set(x, y, sc.dirt_light);
    }
    // Spoil pile and cut stubble at the corners.
    c.fill_rect(2, 22, 3, 2, sc.dirt_dark);
    c.set(3, 21, sc.dirt_light);
    for (x, y) in [(2, 19), (26, 21), (26, 25), (1, 25)] {
        c.set(x, y, sc.dirt_dark);
    }
    // Corner stakes and the string outline between them.
    draw_stake(c, 6, 15, 4, sc);
    draw_stake(c, 21, 12, 7, sc);
    draw_stake(c, 3, 21, 4, sc);
    draw_stake(c, 24, 21, 4, sc);
    draw_line(c, 6, 16, 21, 16, sc.string);
    draw_line(c, 3, 22, 24, 22, sc.string);
    draw_line(c, 6, 16, 3, 22, sc.string);
    draw_line(c, 21, 16, 24, 22, sc.string);
    // Surveyor flag in the culture accent.
    c.fill_rect(22, 12, 4, 2, pal.accent);
    c.set(25, 13, shade(pal.accent, 0.72));
}

/// Stage 1: trench and footing. Fieldstone plus a timber sill for organic
/// families, staggered masonry courses for stone/brick/concrete, and a rebar
/// pad for steel-and-glass.
fn draw_construction_foundation(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    sc: &StageColors,
) {
    if material.is_primitive() {
        draw_primitive_foundation(c, pal, sc);
        return;
    }
    draw_ground_contact(c, sc);
    // Open trench with a darker floor.
    c.fill_rect(5, 20, 18, 4, sc.dirt_dark);
    c.fill_rect(6, 21, 16, 3, shade(sc.dirt_dark, 0.74));

    match construction_family(material) {
        ConstructionFamily::Wood => {
            // Rough fieldstone footing.
            for i in 0..6 {
                let x = 5 + i * 3;
                c.fill_rect(x, 21, 3, 3, mix(pal.stone, sc.dirt, 0.18));
                c.set(x, 21, shade(pal.stone, 1.12));
            }
            // Timber sill laid on the stones, ends proud of the footprint.
            c.fill_rect(4, 19, 20, 2, pal.wood);
            c.fill_rect(4, 19, 20, 1, mix(pal.wood, rgba(214, 170, 112), 0.35));
            c.fill_rect(4, 20, 20, 1, pal.wood_dark);
            // Corner post stubs (the frame stage grows out of these).
            c.fill_rect(6, 16, 2, 3, pal.wood_dark);
            c.fill_rect(20, 16, 2, 3, pal.wood_dark);
            c.set(6, 16, pal.wood);
            c.set(20, 16, pal.wood);
            // Spoil heap.
            c.fill_rect(22, 22, 3, 2, sc.dirt_dark);
            c.set(23, 21, sc.dirt_light);
        }
        ConstructionFamily::Masonry => {
            // Dressed block footing with staggered joints.
            c.fill_rect(5, 20, 18, 4, pal.wall);
            c.fill_rect(5, 20, 18, 1, pal.wall_light);
            c.fill_rect(5, 23, 18, 1, pal.wall_dark);
            for x in [9, 14, 19] {
                c.fill_rect(x, 20, 1, 2, pal.wall_dark);
            }
            for x in [7, 12, 17, 21] {
                c.fill_rect(x, 22, 1, 1, pal.wall_dark);
            }
            // First courses rising at both corners.
            c.fill_rect(5, 17, 3, 3, pal.wall);
            c.fill_rect(20, 17, 3, 3, pal.wall);
            c.fill_rect(5, 17, 3, 1, pal.wall_light);
            c.fill_rect(20, 17, 3, 1, pal.wall_light);
            c.fill_rect(5, 19, 3, 1, pal.wall_dark);
            c.fill_rect(20, 19, 3, 1, pal.wall_dark);
            // Mortar board and a few loose blocks.
            c.fill_rect(12, 16, 4, 1, pal.wood);
            c.fill_rect(23, 22, 2, 1, pal.wall_dark);
            c.set(24, 21, pal.wall_light);
        }
        ConstructionFamily::Steel => {
            // Concrete pad with formwork joints.
            c.fill_rect(4, 20, 20, 4, pal.wall);
            c.fill_rect(4, 20, 20, 1, pal.wall_light);
            c.fill_rect(4, 23, 20, 1, pal.wall_dark);
            for x in [8, 13, 18] {
                c.fill_rect(x, 20, 1, 3, pal.wall_dark);
            }
            // Rebar cage and anchor plates.
            for x in [7, 11, 15, 19] {
                c.fill_rect(x, 15, 1, 5, sc.rust);
                c.set(x, 15, shade(sc.rust, 1.2));
            }
            c.fill_rect(6, 17, 15, 1, sc.rust);
            for x in [6, 10, 14, 18] {
                c.fill_rect(x, 19, 3, 1, pal.metal);
            }
        }
    }
}

/// Stage 2: skeleton. Posts and top plate plus rafters, with light scaffolding
/// outside the footprint. Wood shows braced timber, masonry shows stone piers
/// under a timber plate, steel shows columns and truss diagonals.
fn draw_construction_frame(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    sc: &StageColors,
) {
    if material.is_primitive() {
        draw_primitive_frame(c, pal, sc);
        return;
    }
    draw_ground_contact(c, sc);
    let fam = construction_family(material);
    let rafter = if fam == ConstructionFamily::Steel {
        pal.metal
    } else {
        pal.wood_dark
    };
    let plate = if fam == ConstructionFamily::Masonry {
        pal.wood_dark
    } else {
        rafter
    };

    // Rafters first so the plate and posts sit in front of them.
    draw_line(c, 14, 2, 4, 8, rafter);
    draw_line(c, 14, 2, 8, 8, rafter);
    draw_line(c, 14, 2, 20, 8, rafter);
    draw_line(c, 14, 2, 24, 8, rafter);
    c.fill_rect(13, 2, 3, 1, rafter);
    // King post and ridge tie.
    c.fill_rect(14, 3, 1, 4, plate);

    match fam {
        ConstructionFamily::Wood => {
            for x in [6, 11, 17, 21] {
                c.fill_rect(x, 8, 2, 15, pal.wood_dark);
                c.fill_rect(x, 8, 1, 15, pal.wood);
            }
            // Diagonal braces from the corner posts to the plate.
            draw_line(c, 8, 14, 12, 9, pal.wood_dark);
            draw_line(c, 20, 14, 16, 9, pal.wood_dark);
            // Plate.
            c.fill_rect(5, 6, 18, 2, pal.wood_dark);
            c.fill_rect(5, 6, 18, 1, mix(pal.wood, rgba(218, 178, 118), 0.30));
            // Lumber stack.
            c.fill_rect(22, 22, 4, 1, pal.wood);
            c.fill_rect(22, 21, 3, 1, pal.wood_dark);
        }
        ConstructionFamily::Masonry => {
            for x in [5, 20] {
                c.fill_rect(x, 8, 3, 15, pal.stone);
                c.fill_rect(x, 8, 1, 15, shade(pal.stone, 1.12));
                for y in [12, 16, 20] {
                    c.fill_rect(x, y, 3, 1, shade(pal.stone, 0.76));
                }
            }
            // Intermediate brick/stone piers keep the frame from reading empty.
            for x in [11, 16] {
                c.fill_rect(x, 12, 2, 11, pal.wall);
                c.fill_rect(x, 12, 1, 11, pal.wall_light);
            }
            // Timber lintel/plate over the piers.
            c.fill_rect(4, 6, 20, 2, plate);
            c.fill_rect(4, 6, 20, 1, mix(plate, rgba(206, 168, 110), 0.28));
            // Brick stack.
            c.fill_rect(22, 22, 4, 1, pal.wall);
            c.fill_rect(23, 21, 2, 1, pal.wall_light);
        }
        ConstructionFamily::Steel => {
            for x in [6, 20] {
                c.fill_rect(x, 7, 2, 16, pal.metal);
                c.fill_rect(x, 7, 1, 16, pal.wall_light);
                // I-beam flanges.
                c.fill_rect(x - 1, 12, 4, 1, pal.metal);
                c.fill_rect(x - 1, 19, 4, 1, pal.metal);
            }
            // Steel plate and truss diagonals.
            c.fill_rect(4, 6, 20, 2, pal.metal);
            c.fill_rect(4, 6, 20, 1, pal.wall_light);
            draw_line(c, 8, 8, 12, 5, pal.metal);
            draw_line(c, 20, 8, 16, 5, pal.metal);
            // Stacked beams.
            c.fill_rect(21, 22, 5, 1, pal.metal);
            c.fill_rect(22, 21, 3, 1, pal.wall_light);
        }
    }

    // Scaffolding outside the footprint, plus a ladder to the plate.
    draw_stage_scaffold(c, sc, 8, 2, 25, 24);
    draw_line(c, 24, 9, 24, 8, sc.scaffold_dark);
    for y in (10..23).step_by(2) {
        c.set(23, y, sc.scaffold_dark);
    }
}

fn draw_stage_scaffold(
    c: &mut PixelCanvas,
    sc: &StageColors,
    top_y: i32,
    left: i32,
    right: i32,
    bottom: i32,
) {
    for x in [left, right] {
        c.fill_rect(x, top_y, 2, bottom - top_y, sc.scaffold_dark);
        c.fill_rect(x, top_y, 1, bottom - top_y, sc.scaffold);
        c.fill_rect(x - 1, bottom, 3, 1, sc.scaffold_dark);
    }
    for y in [top_y + 3, top_y + 9] {
        c.fill_rect(left, y, right - left + 2, 1, sc.scaffold);
        c.fill_rect(left, y + 1, right - left + 2, 1, sc.scaffold_dark);
    }
    draw_line(c, left + 1, top_y + 8, right, top_y + 2, sc.scaffold_dark);
}

/// Stage 3: partial walls. Left bay rises to the eaves, right bay is still
/// short, with exposed studs above it. Door and window openings are roughed in.
fn draw_construction_walls(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    sc: &StageColors,
) {
    if material.is_primitive() {
        draw_primitive_walls(c, pal, material, sc);
        return;
    }
    draw_ground_contact(c, sc);
    draw_stage_sill(c, pal, material);

    // Main wall bay and the unfinished right-hand return.
    c.fill_rect(6, 9, 10, 14, pal.wall);
    c.fill_rect(16, 13, 6, 10, pal.wall);
    let seed = material.index() as u32 * 131;
    clad_walls(c, pal.wall, pal, material, seed);

    draw_stage_openings(c, pal, material, 17);

    // Exposed studs / rebar over the unfinished bay and the eaves plate.
    let exposed = if construction_family(material) == ConstructionFamily::Steel {
        pal.metal
    } else {
        rgba(150, 110, 66)
    };
    for x in [17, 19, 21] {
        c.fill_rect(x, 9, 1, 4, exposed);
    }
    c.fill_rect(15, 8, 7, 1, exposed);
    c.fill_rect(6, 8, 10, 1, exposed);

    // Culture-tinted trim chip on the wall plate.
    c.set(7, 8, pal.accent);
    c.set(13, 8, pal.accent);
}

/// Stage 4: full walls plus a half-laid roof. The left slope is shingled, the
/// right slope is still open rafters with a scaffold walk-board.
fn draw_construction_roof(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    sc: &StageColors,
) {
    if material.is_primitive() {
        draw_primitive_roof(c, pal, material, sc);
        return;
    }
    draw_ground_contact(c, sc);
    draw_stage_sill(c, pal, material);

    // Complete wall box up to the eaves.
    c.fill_rect(6, 11, 16, 12, pal.wall);
    let seed = material.index() as u32 * 131 + 7;
    clad_walls(c, pal.wall, pal, material, seed);
    draw_stage_openings(c, pal, material, 18);

    let fam = construction_family(material);
    let rafter = if fam == ConstructionFamily::Steel {
        pal.metal
    } else {
        pal.wood_dark
    };
    // Exposed rafters on both slopes.
    draw_line(c, 14, 2, 4, 10, rafter);
    draw_line(c, 14, 2, 9, 10, rafter);
    draw_line(c, 14, 2, 19, 10, rafter);
    draw_line(c, 14, 2, 24, 10, rafter);
    c.fill_rect(13, 2, 3, 1, rafter);
    c.fill_rect(14, 3, 1, 3, rafter);

    // Left slope: shingles laid ridge-to-eaves.
    for y in 3..=10 {
        let span = (y - 2) * 10 / 9;
        let x0 = 14 - span;
        c.fill_rect(x0, y, span, 1, if y % 2 == 0 { pal.roof_dark } else { pal.roof });
        c.set(x0, y, pal.roof_hi);
    }
    // Right slope: only the first two courses are on.
    for y in 3..=4 {
        let span = (y - 2) * 10 / 9;
        c.fill_rect(15, y, span, 1, pal.roof);
        c.set(14 + span, y, pal.roof_hi);
    }
    // Ridge cap.
    c.fill_rect(13, 2, 3, 1, pal.roof_hi);

    // Scaffold tower and roof walk-board on the unfinished slope.
    draw_stage_scaffold(c, sc, 6, 25, 26, 24);
    c.fill_rect(17, 8, 8, 1, sc.scaffold);
    c.fill_rect(17, 9, 8, 1, sc.scaffold_dark);
    c.fill_rect(20, 7, 2, 1, pal.roof);
    // Tiles/bucket waiting on the ground.
    c.fill_rect(22, 22, 3, 2, pal.roof_dark);
    c.set(23, 21, pal.roof_hi);
}

// --- Primitive round-hut staging ------------------------------------------
// Stone & Fire and Agriculture finish as round tents/huts, so their stages
// use a circular plan instead of the rectangular frame used by later eras.
// That keeps the hand-off to `Complete` coherent.

fn ring_points(cx: i32, cy: i32, rx: i32, ry: i32, n: usize) -> Vec<(i32, i32)> {
    (0..n)
        .map(|i| {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            (
                cx + (a.cos() * rx as f32).round() as i32,
                cy + (a.sin() * ry as f32).round() as i32,
            )
        })
        .collect()
}

fn draw_ring_string(c: &mut PixelCanvas, ring: &[(i32, i32)], col: [u8; 4]) {
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        draw_line(c, a.0, a.1, b.0, b.1, col);
    }
}

fn draw_primitive_plot(c: &mut PixelCanvas, pal: &BuildingPalette, sc: &StageColors) {
    // Round cleared pad with raked rings of turned soil.
    c.fill_circle(14, 21, 8, sc.dirt_dark);
    c.fill_circle(14, 20, 7, sc.dirt);
    c.fill_circle(14, 20, 5, mix(sc.dirt, sc.dirt_light, 0.32));
    for (x, y) in [(9, 22), (11, 24), (18, 21), (19, 18), (14, 25), (13, 17)] {
        c.set(x, y, sc.dirt_dark);
    }
    // Stakes on the circle, string ring, culture flag at the back.
    let ring = ring_points(14, 20, 8, 4, 8);
    for (i, &(x, y)) in ring.iter().enumerate() {
        if i % 2 == 0 {
            draw_stake(c, x, y - 3, 4, sc);
        } else {
            c.set(x, y, sc.stake_dark);
        }
    }
    draw_ring_string(c, &ring, sc.string);
    c.fill_rect(18, 12, 4, 2, pal.accent);
    c.set(21, 13, shade(pal.accent, 0.72));
    // Spoil heap beyond the ring.
    c.fill_rect(23, 22, 3, 2, sc.dirt_dark);
    c.set(24, 21, sc.dirt_light);
}

fn draw_primitive_foundation(c: &mut PixelCanvas, pal: &BuildingPalette, sc: &StageColors) {
    draw_ground_contact(c, sc);
    // Circular trench and floor.
    c.fill_circle(14, 21, 8, sc.dirt_dark);
    c.fill_circle(14, 21, 6, shade(sc.dirt_dark, 0.72));
    // Fieldstone ring.
    let stones = ring_points(14, 20, 7, 3, 14);
    for (i, &(x, y)) in stones.iter().enumerate() {
        let col = if i % 3 == 0 {
            shade(pal.stone, 1.12)
        } else {
            pal.stone
        };
        c.fill_rect(x - 1, y - 1, 2, 2, col);
        c.set(x - 1, y - 1, shade(col, 1.1));
    }
    // Timber sill ring laid inside the stones.
    let sill = ring_points(14, 20, 6, 2, 12);
    draw_ring_string(c, &sill, pal.wood);
    // Side wall stubs and a rubble heap.
    c.fill_rect(7, 15, 1, 3, pal.wood_dark);
    c.fill_rect(20, 15, 1, 3, pal.wood_dark);
    c.set(7, 15, pal.wood);
    c.set(20, 15, pal.wood);
    c.fill_rect(22, 22, 3, 2, sc.dirt_dark);
    c.set(23, 21, sc.dirt_light);
}

fn draw_primitive_frame(c: &mut PixelCanvas, pal: &BuildingPalette, sc: &StageColors) {
    draw_ground_contact(c, sc);
    let eaves = ring_points(14, 18, 7, 3, 10);
    // Conical rafter crown from the apex to the eave ring.
    for &(x, y) in &eaves {
        draw_line(c, 14, 2, x, y, pal.wood_dark);
    }
    // Ring beam and the posts that carry it.
    draw_ring_string(c, &eaves, pal.wood);
    for (i, &(x, y)) in eaves.iter().enumerate() {
        if i % 2 == 0 {
            c.fill_rect(x, y, 1, 24 - y, pal.wood_dark);
            c.set(x, y, pal.wood);
        }
    }
    // Lashed apex and a couple of brace poles.
    c.fill_rect(13, 2, 3, 2, pal.wood_dark);
    c.set(14, 2, mix(pal.wood, rgba(224, 186, 128), 0.4));
    draw_line(c, 7, 21, 11, 17, pal.wood_dark);
    draw_line(c, 21, 21, 17, 17, pal.wood_dark);
    // Lean-poles instead of a full scaffold cage, so the cone stays readable.
    draw_line(c, 3, 24, 8, 11, sc.scaffold_dark);
    draw_line(c, 24, 24, 19, 11, sc.scaffold_dark);
    c.fill_rect(2, 20, 2, 1, sc.scaffold);
    c.fill_rect(23, 20, 2, 1, sc.scaffold);
    // Lumber stack.
    c.fill_rect(22, 22, 4, 1, pal.wood);
    c.fill_rect(22, 21, 3, 1, pal.wood_dark);
}

fn draw_primitive_drum(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    top: i32,
) {
    for y in top..=24 {
        let hw = 5 + ((y - top) * 3) / (24 - top).max(1);
        c.fill_rect(14 - hw, y, hw * 2, 1, pal.wall);
    }
    let seed = material.index() as u32 * 131 + 3;
    clad_walls(c, pal.wall, pal, material, seed);
    // Curved rim keeps the drum from reading as a rectangular wall box.
    draw_ring_string(c, &ring_points(14, top, 5, 1, 10), shade(pal.wall_light, 0.94));
}

fn draw_primitive_walls(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    sc: &StageColors,
) {
    draw_ground_contact(c, sc);
    draw_primitive_drum(c, pal, material, 11);
    let interior = rgba(38, 33, 30);
    // Hide flap / wattle door at the front and one smoke window.
    c.fill_rect(11, 18, 5, 6, interior);
    c.fill_rect(10, 17, 7, 1, pal.wood_dark);
    c.fill_rect(8, 14, 3, 3, interior);
    c.fill_rect(8, 13, 3, 1, pal.wood_dark);
    // Exposed roof poles above the unfinished rim.
    for x in [9, 12, 16, 19] {
        c.fill_rect(x, 8, 1, 4, rgba(150, 110, 66));
    }
    c.fill_rect(8, 8, 5, 1, mix(pal.wood, rgba(214, 180, 124), 0.35));
    c.set(10, 10, pal.accent);
    c.set(17, 10, pal.accent);
}

fn draw_primitive_roof(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    sc: &StageColors,
) {
    draw_ground_contact(c, sc);
    draw_primitive_drum(c, pal, material, 11);
    let interior = rgba(38, 33, 30);
    c.fill_rect(11, 19, 5, 5, interior);
    c.fill_rect(10, 18, 7, 1, pal.wood_dark);
    c.fill_rect(8, 15, 3, 3, interior);
    c.fill_rect(8, 14, 3, 1, pal.wood_dark);

    // Exposed cone rafters.
    for &(x, y) in &ring_points(14, 11, 8, 1, 10) {
        draw_line(c, 14, 2, x, y, pal.wood_dark);
    }
    // Left half thatched, right half still open (plus two ridge courses).
    for y in 3..=11 {
        let span = (y - 2) * 8 / 9;
        let x0 = 14 - span;
        c.fill_rect(
            x0,
            y,
            span,
            1,
            if y % 2 == 0 {
                pal.roof_dark
            } else {
                pal.roof
            },
        );
        c.set(x0, y, pal.roof_hi);
    }
    for y in 3..=4 {
        let span = (y - 2) * 8 / 9;
        c.fill_rect(15, y, span, 1, pal.roof);
        c.set(14 + span, y, pal.roof_hi);
    }
    c.fill_rect(13, 2, 3, 1, pal.roof_hi);

    // Single ladder pole and a thatch walk-board on the open slope.
    c.fill_rect(25, 6, 2, 19, sc.scaffold_dark);
    c.fill_rect(25, 6, 1, 19, sc.scaffold);
    for y in (8..24).step_by(3) {
        c.fill_rect(24, y, 3, 1, sc.scaffold_dark);
    }
    c.fill_rect(18, 8, 7, 1, sc.scaffold);
    c.fill_rect(18, 9, 7, 1, sc.scaffold_dark);
    c.fill_rect(22, 22, 3, 2, pal.roof_dark);
    c.set(23, 21, pal.roof_hi);
}

fn draw_hearth_building(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
    _seed: u32,
) {
    let dirt = rgba(86, 70, 50);
    let ring = match material {
        BuildingMaterial::Thatch | BuildingMaterial::Timber => pal.stone,
        BuildingMaterial::SteelGlass => pal.metal,
        _ => pal.wall,
    };
    c.fill_circle(14, 20, 9, shade(dirt, 0.82));
    c.fill_circle(14, 20, 8, dirt);
    for i in 0..12 {
        let a = i as f32 / 12.0 * std::f32::consts::TAU;
        let x = 14 + (a.cos() * 6.6) as i32;
        let y = 20 + (a.sin() * 6.6) as i32;
        c.fill_rect(
            x - 1,
            y - 1,
            2,
            2,
            if i % 3 == 0 { ring } else { shade(ring, 0.82) },
        );
    }
    c.fill_circle(14, 20, 4, rgba(52, 42, 36));
    c.fill_circle(14, 20, 3, rgba(82, 46, 28));
    c.fill_rect(10, 20, 9, 1, pal.wood);
    c.fill_rect(12, 17, 1, 5, pal.wood_dark);
    c.fill_circle(14, 19, 3, rgba(238, 104, 34));
    c.fill_circle(14, 18, 2, rgba(255, 206, 78));
    c.set(14, 17, rgba(255, 246, 172));
    c.set(13, 16, rgba(255, 186, 52));
    c.set(15, 15, rgba(238, 112, 34));
    if wealth >= WealthTier::Comfortable {
        c.fill_rect(9, 15, 1, 5, pal.metal);
        c.fill_rect(19, 15, 1, 5, pal.metal);
        c.fill_rect(9, 14, 11, 1, shade(pal.metal, 0.82));
        c.fill_rect(12, 16, 5, 3, rgba(56, 52, 50));
        c.fill_rect(13, 16, 3, 1, rgba(96, 90, 84));
        c.set(16, 17, pal.trim);
    }
    if wealth == WealthTier::Wealthy {
        c.fill_rect(4, 20, 3, 2, pal.wood);
        c.fill_rect(22, 18, 2, 4, pal.wood_dark);
        c.set(3, 19, pal.trim);
    }
}

fn draw_hut_building(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
    seed: u32,
) {
    c.fill_rect(8, 13, 12, 11, pal.wall);
    clad_walls(c, pal.wall, pal, material, seed);
    c.fill_rect(7, 24, 14, 2, shade(pal.stone, 0.78));
    if wealth >= WealthTier::Comfortable {
        draw_window(c, 9, 15, 3, 3, pal, wealth, seed);
    }
    draw_door(c, 12, 18, 4, 6, pal);

    for i in 0..9 {
        let hw = 2 + i;
        c.fill_rect(14 - hw, 5 + i, hw * 2, 1, pal.roof);
    }
    clad_roof(c, pal.roof, pal, material);
    c.fill_rect(11, 5, 6, 1, pal.roof_hi);
    if wealth >= WealthTier::Comfortable {
        c.fill_rect(18, 7, 3, 5, pal.stone);
        c.fill_rect(17, 6, 5, 1, shade(pal.stone, 0.72));
        c.set(18, 5, rgba(236, 120, 54));
    }
    if wealth >= WealthTier::Wealthy {
        c.fill_rect(8, 22, 12, 1, pal.wood_dark);
        c.fill_rect(9, 21, 1, 3, pal.wood);
        c.fill_rect(18, 21, 1, 3, pal.wood);
        draw_banner(c, 23, 8, pal);
    }
    if wealth >= WealthTier::Comfortable {
        c.fill_rect(19, 21, 3, 2, pal.wood);
        c.set(20, 20, pal.leaf);
        c.set(21, 20, pal.accent);
    }
}

fn draw_house_building(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
    seed: u32,
) {
    let modern = material.index() >= BuildingMaterial::Concrete.index();
    c.fill_rect(5, 12, 18, 12, pal.wall);
    clad_walls(c, pal.wall, pal, material, seed);
    c.fill_rect(4, 25, 20, 2, shade(pal.stone, 0.82));
    c.fill_rect(5, 26, 18, 1, shade(pal.stone, 0.66));

    if modern {
        c.fill_rect(4, 10, 20, 2, pal.roof);
        clad_roof(c, pal.roof, pal, material);
        c.fill_rect(4, 9, 20, 1, pal.metal);
        for x in (6..23).step_by(3) {
            c.set(x, 8, pal.metal);
        }
        c.fill_rect(6, 8, 5, 1, pal.glass);
        c.fill_rect(18, 8, 4, 1, pal.glass_hi);
        c.fill_rect(19, 3, 3, 5, pal.metal);
        c.fill_rect(18, 2, 5, 1, shade(pal.metal, 0.72));
        draw_window(c, 6, 14, 5, 4, pal, wealth, seed);
        draw_window(c, 17, 14, 5, 4, pal, wealth, seed);
        c.fill_rect(12, 19, 4, 5, shade(pal.glass, 0.72));
        c.fill_rect(12, 19, 4, 1, pal.metal);
    } else {
        for i in 0..7 {
            let hw = 4 + i;
            c.fill_rect(14 - hw, 5 + i, hw * 2, 1, pal.roof);
        }
        clad_roof(c, pal.roof, pal, material);
        c.fill_rect(6, 11, 16, 1, pal.roof_hi);
        c.fill_rect(18, 3, 3, 7, pal.stone);
        c.fill_rect(17, 2, 5, 1, shade(pal.stone, 0.72));
        c.set(18, 1, rgba(228, 122, 60));
        draw_window(c, 7, 15, 3, 3, pal, wealth, seed);
        draw_window(c, 18, 15, 3, 3, pal, wealth, seed);
        draw_door(c, 12, 18, 4, 6, pal);
        if wealth >= WealthTier::Comfortable {
            c.fill_rect(12, 17, 4, 1, pal.accent);
            c.fill_rect(6, 18, 2, 1, pal.wood_dark);
            c.fill_rect(20, 18, 2, 1, pal.wood_dark);
            c.set(7, 18, pal.leaf);
            c.set(21, 18, pal.leaf);
        }
        if wealth >= WealthTier::Wealthy {
            c.fill_rect(8, 7, 4, 3, pal.wall_light);
            c.fill_rect(7, 6, 6, 1, pal.roof);
            c.fill_rect(9, 8, 2, 1, pal.lit);
            draw_banner(c, 4, 7, pal);
        }
    }
}

fn draw_estate_building(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
    seed: u32,
) {
    let modern = material.index() >= BuildingMaterial::Concrete.index();
    if modern {
        c.fill_rect(3, 10, 22, 14, pal.wall);
        clad_walls(c, pal.wall, pal, material, seed);
        c.fill_rect(2, 9, 24, 2, pal.roof);
        clad_roof(c, pal.roof, pal, material);
        c.fill_rect(2, 8, 24, 1, pal.metal);
        c.fill_rect(10, 4, 8, 7, pal.glass);
        c.fill_rect(10, 4, 8, 1, pal.metal);
        c.fill_rect(13, 4, 1, 7, pal.metal);
        c.fill_rect(10, 7, 8, 1, pal.metal);
        for x in (5..22).step_by(4) {
            c.set(x, 7, pal.metal);
        }
        c.fill_rect(5, 8, 5, 1, pal.glass_hi);
        c.fill_rect(17, 8, 4, 1, pal.glass_hi);
        draw_window(c, 5, 15, 4, 4, pal, wealth, seed);
        draw_window(c, 19, 15, 4, 4, pal, wealth, seed);
        c.fill_rect(12, 18, 4, 6, shade(pal.glass, 0.64));
        c.fill_rect(12, 18, 4, 1, pal.metal);
    } else {
        c.fill_rect(3, 12, 22, 12, pal.wall);
        c.fill_rect(9, 7, 10, 6, pal.wall);
        clad_walls(c, pal.wall, pal, material, seed);
        for i in 0..5 {
            let hw = 5 + i;
            c.fill_rect(14 - hw, 3 + i, hw * 2, 1, pal.roof);
        }
        c.fill_rect(3, 10, 22, 2, pal.roof);
        clad_roof(c, pal.roof, pal, material);
        c.fill_rect(2, 9, 24, 1, pal.roof_hi);
        c.fill_rect(3, 11, 5, 2, pal.roof);
        c.fill_rect(20, 11, 5, 2, pal.roof);
        for x in [5, 8, 19, 22] {
            c.fill_rect(x, 16, 1, 8, pal.wall_light);
            c.fill_rect(x - 1, 15, 3, 1, pal.stone);
        }
        draw_window(c, 5, 14, 3, 3, pal, wealth, seed);
        draw_window(c, 20, 14, 3, 3, pal, wealth, seed);
        draw_window(c, 11, 13, 2, 2, pal, wealth, seed);
        draw_window(c, 16, 13, 2, 2, pal, wealth, seed);
        draw_door(c, 12, 18, 4, 6, pal);
    }
    c.fill_rect(2, 25, 24, 1, shade(pal.stone, 0.82));
    c.fill_rect(2, 26, 24, 1, shade(pal.stone, 0.66));
    if wealth >= WealthTier::Comfortable {
        c.fill_rect(4, 23, 2, 2, pal.leaf);
        c.fill_rect(22, 23, 2, 2, pal.leaf);
        c.set(4, 22, pal.accent);
        c.set(23, 22, pal.accent);
    }
    if wealth == WealthTier::Wealthy {
        draw_banner(c, 25, 5, pal);
        c.fill_rect(12, 2, 1, 2, pal.metal);
        c.fill_rect(13, 2, 3, 2, pal.accent);
        c.set(12, 1, pal.trim);
    }
}

fn draw_farm_building(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
    seed: u32,
) {
    let arch = FarmArchetype::for_variant(material, wealth);
    draw_farm_archetype(c, arch, pal, material, wealth, seed);
}

fn draw_farm_archetype(
    c: &mut PixelCanvas,
    arch: FarmArchetype,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
    seed: u32,
) {
    // Shared crop bed. Architecture is layered on top, but a strip of rows
    // always stays visible so every farm variant reads as worked land.
    c.fill_rect(3, 4, 22, 21, shade(pal.soil, 0.78));
    c.fill_rect(4, 5, 20, 19, pal.soil);
    for row in 0..6 {
        let y = 6 + row * 3;
        c.fill_rect(5, y + 1, 18, 1, shade(pal.soil, 0.62));
        let crop = match (wealth, row % 3) {
            (WealthTier::Humble, _) => pal.crop_b,
            (WealthTier::Comfortable, 0) | (WealthTier::Comfortable, 2) => pal.crop_a,
            (WealthTier::Comfortable, _) => pal.crop_b,
            (WealthTier::Wealthy, 0) => pal.leaf,
            (WealthTier::Wealthy, 1) => pal.crop_b,
            (WealthTier::Wealthy, _) => pal.crop_a,
        };
        c.fill_rect(5, y, 18, 2, crop);
        for gx in (5..22).step_by(3) {
            c.set(gx, y, shade(crop, 1.18));
            if wealth >= WealthTier::Comfortable && (gx + row) % 5 == 0 {
                c.set(gx + 1, y + 1, pal.trim);
            }
        }
    }

    match arch {
        FarmArchetype::OpenField => {
            // Fence, scarecrow and a windpump.
            for x in (3..26).step_by(4) {
                c.fill_rect(x, 3, 1, 4, pal.wood_dark);
                c.fill_rect(x, 23, 1, 3, pal.wood_dark);
            }
            c.fill_rect(3, 4, 22, 1, pal.wood);
            c.fill_rect(3, 24, 22, 1, pal.wood);
            c.fill_rect(8, 8, 1, 6, pal.wood_dark);
            c.fill_rect(6, 9, 6, 1, pal.wood);
            c.set(6, 8, pal.wood_dark);
            c.set(11, 8, pal.wood_dark);
            c.fill_rect(7, 5, 4, 1, pal.wood);
            c.fill_rect(8, 4, 2, 1, pal.wood_dark);
            c.fill_rect(7, 6, 3, 3, pal.wall_light);
            c.set(7, 7, rgba(30, 26, 24));
            c.set(9, 7, rgba(30, 26, 24));
            c.fill_rect(7, 10, 3, 3, pal.accent);
            c.set(8, 11, pal.trim);
            c.fill_rect(8, 13, 1, 3, pal.wood_dark);
            draw_small_tree(c, 21, 8, pal, seed);
            c.fill_rect(20, 19, 1, 4, pal.wood_dark);
            c.fill_rect(18, 18, 5, 1, pal.wood);
        }
        FarmArchetype::Barn => {
            draw_barn(c, 11, 7, 14, 16, pal);
            c.fill_rect(4, 19, 6, 5, pal.crop_a);
            c.fill_rect(4, 22, 6, 1, pal.crop_b);
            for gx in (4..10).step_by(3) {
                c.set(gx, 19, shade(pal.crop_a, 1.2));
            }
            c.fill_rect(3, 24, 22, 1, pal.wood);
            // Hay bales by the doors.
            c.fill_rect(5, 22, 3, 2, pal.crop_b);
            c.fill_rect(6, 21, 2, 1, shade(pal.crop_b, 0.84));
            c.set(4, 24, pal.wood_dark);
        }
        FarmArchetype::Silo => {
            draw_silo(c, 17, 4, 7, 20, pal);
            c.fill_rect(3, 3, 14, 1, pal.metal);
            c.fill_rect(3, 4, 1, 20, pal.metal);
            c.fill_rect(18, 15, 2, 1, pal.metal);
            // Grain auger angling into a waiting cart.
            c.fill_rect(4, 21, 9, 2, pal.wood);
            c.fill_rect(5, 19, 6, 2, pal.crop_b);
            c.fill_rect(6, 18, 4, 1, shade(pal.crop_b, 1.12));
            c.set(3, 23, pal.wood_dark);
            c.set(13, 23, pal.wood_dark);
            draw_small_tree(c, 6, 8, pal, seed);
        }
        FarmArchetype::Irrigation => {
            // Stone-lined channel with a sluice gate.
            c.fill_rect(3, 18, 22, 5, rgba(58, 96, 122));
            c.fill_rect(3, 18, 22, 4, rgba(72, 144, 208));
            c.fill_rect(3, 18, 22, 1, rgba(142, 206, 240));
            c.fill_rect(3, 22, 22, 1, pal.stone);
            for x in (5..24).step_by(6) {
                c.fill_rect(x, 16, 1, 3, pal.wood_dark);
                c.fill_rect(x - 1, 16, 3, 1, pal.wood);
            }
            c.fill_rect(3, 20, 1, 2, shade(pal.stone, 1.12));
            c.fill_rect(14, 15, 4, 2, pal.metal);
            c.fill_rect(15, 17, 2, 2, pal.metal);
            // Windpump lifts water into the channel.
            c.fill_rect(7, 6, 1, 10, pal.wood_dark);
            c.fill_rect(3, 6, 9, 1, pal.wood);
            c.fill_rect(5, 4, 5, 2, pal.metal);
            c.set(7, 3, pal.trim);
            c.set(4, 7, pal.trim);
            c.set(10, 7, pal.trim);
            c.fill_rect(8, 14, 2, 1, pal.metal);
            draw_small_tree(c, 21, 7, pal, seed);
        }
        FarmArchetype::Greenhouse => {
            draw_greenhouse_frame(c, pal);
            // Visible planting benches under the glass.
            for row in [7, 13, 19] {
                c.fill_rect(6, row, 16, 2, shade(pal.soil, 0.74));
                for gx in (7..21).step_by(2) {
                    c.set(gx, row, pal.crop_a);
                    c.set(gx, row + 1, pal.leaf);
                }
            }
            draw_tank(c, 24, 15, 3, 5, pal);
            c.fill_rect(24, 14, 3, 1, pal.metal);
            c.set(25, 13, pal.trim);
            if material == BuildingMaterial::SteelGlass {
                c.fill_rect(4, 22, 5, 2, pal.glass_hi);
                c.fill_rect(4, 21, 5, 1, pal.metal);
            } else {
                c.fill_rect(4, 21, 3, 2, pal.metal);
                c.fill_rect(4, 20, 3, 1, pal.glass_hi);
            }
        }
    }
}



fn draw_clinic_building(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
    seed: u32,
) {
    c.fill_rect(5, 11, 18, 13, pal.wall);
    clad_walls(c, pal.wall, pal, material, seed);
    c.fill_rect(4, 24, 20, 2, shade(pal.stone, 0.82));
    c.fill_rect(4, 9, 20, 2, pal.roof);
    clad_roof(c, pal.roof, pal, material);
    c.fill_rect(3, 8, 22, 1, pal.roof_hi);
    // Clean clinical band across the facade.
    c.fill_rect(5, 12, 18, 2, rgba(238, 242, 246));
    c.fill_rect(5, 12, 18, 1, rgba(255, 255, 255));

    c.fill_rect(8, 16, 12, 1, rgba(224, 70, 70));
    c.fill_rect(10, 15, 2, 1, rgba(224, 70, 70));
    c.fill_rect(16, 15, 2, 1, rgba(224, 70, 70));
    // Red cross over the entrance.
    c.fill_rect(12, 14, 4, 6, rgba(226, 52, 62));
    c.fill_rect(11, 15, 6, 4, rgba(226, 52, 62));
    c.fill_rect(12, 14, 4, 1, rgba(255, 130, 132));

    draw_window(c, 6, 16, 3, 3, pal, wealth, seed);
    draw_window(c, 19, 16, 3, 3, pal, wealth, seed);
    draw_door(c, 13, 19, 3, 5, pal);
    if wealth >= WealthTier::Comfortable {
        c.fill_rect(5, 22, 3, 2, pal.leaf);
        c.fill_rect(20, 22, 3, 2, pal.leaf);
        c.set(6, 21, rgba(220, 92, 112));
        c.set(21, 21, rgba(240, 220, 120));
    }
    if wealth == WealthTier::Wealthy {
        // Small ambulance parked by the clinic.
        c.fill_rect(20, 18, 5, 3, rgba(242, 246, 248));
        c.fill_rect(21, 17, 3, 2, rgba(242, 246, 248));
        c.fill_rect(22, 19, 1, 1, rgba(224, 52, 62));
        c.set(21, 21, rgba(34, 32, 30));
        c.set(24, 21, rgba(34, 32, 30));
    }
    // Rooftop sign post.
    c.fill_rect(3, 6, 1, 3, pal.metal);
    c.fill_rect(2, 5, 4, 2, rgba(238, 244, 248));
    c.fill_rect(3, 5, 2, 1, rgba(224, 52, 62));
    if wealth >= WealthTier::Comfortable {
        // Civic hospital wing and entrance canopy.
        c.fill_rect(2, 15, 3, 9, pal.wall_light);
        c.fill_rect(1, 13, 5, 2, pal.roof);
        c.fill_rect(2, 14, 3, 1, pal.roof_hi);
        draw_window(c, 2, 17, 2, 2, pal, wealth, seed);
        c.fill_rect(2, 24, 3, 1, shade(pal.stone, 0.82));
        c.fill_rect(10, 18, 8, 1, pal.accent);
        c.fill_rect(10, 19, 1, 1, pal.metal);
        c.fill_rect(17, 19, 1, 1, pal.metal);
    }
    if wealth == WealthTier::Wealthy && material.index() >= BuildingMaterial::Concrete.index() {
        // Helicopter landing circle for a modern hospital.
        c.fill_circle(20, 6, 3, shade(pal.stone, 0.72));
        c.fill_circle(20, 6, 2, rgba(238, 222, 122));
        c.fill_rect(19, 5, 1, 3, rgba(52, 52, 58));
        c.fill_rect(21, 5, 1, 3, rgba(52, 52, 58));
        c.fill_rect(20, 6, 1, 1, rgba(52, 52, 58));
    }
}

fn draw_academy_building(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
    seed: u32,
) {
    let modern = material.index() >= BuildingMaterial::Concrete.index();
    c.fill_rect(1, 15, 7, 9, pal.wall);
    c.fill_rect(4, 12, 20, 12, pal.wall);
    clad_walls(c, pal.wall, pal, material, seed);
    c.fill_rect(1, 24, 26, 2, shade(pal.stone, 0.82));

    if modern {
        c.fill_rect(2, 10, 24, 2, pal.roof);
        clad_roof(c, pal.roof, pal, material);
        c.fill_rect(2, 9, 24, 1, pal.metal);
        c.fill_rect(10, 4, 8, 7, pal.glass);
        c.fill_rect(10, 4, 8, 1, pal.metal);
        c.fill_rect(13, 4, 1, 7, pal.metal);
        c.fill_rect(16, 5, 1, 6, pal.metal);
    } else {
        c.fill_rect(2, 10, 24, 2, pal.roof_hi);
        for i in 0..5 {
            let hw = 5 + i;
            c.fill_rect(14 - hw, 5 + i, hw * 2, 1, pal.roof);
        }
        clad_roof(c, pal.roof, pal, material);
        c.fill_rect(3, 9, 22, 1, pal.roof_hi);
        // Classical pillars.
        for x in [5, 8, 19, 22] {
            c.fill_rect(x, 16, 1, 8, pal.wall_light);
            c.fill_rect(x - 1, 15, 3, 1, pal.stone);
        }
    }

    // Bell / library tower.
    c.fill_rect(17, 3, 5, 10, pal.wall);
    clad_walls(c, pal.wall, pal, material, seed + 9);
    c.fill_rect(16, 2, 7, 1, pal.roof_hi);
    c.fill_rect(17, 1, 5, 1, pal.roof);
    c.fill_rect(18, 6, 3, 3, rgba(48, 42, 36));
    c.fill_rect(19, 6, 1, 3, pal.trim);
    c.set(19, 8, rgba(255, 224, 120));
    if modern {
        c.fill_rect(18, 5, 3, 3, pal.glass_hi);
        c.fill_rect(19, 6, 1, 1, rgba(240, 252, 255));
    } else if wealth >= WealthTier::Comfortable {
        // Civic clock in the bell tower.
        c.fill_circle(19, 7, 2, rgba(246, 242, 226));
        c.set(19, 7, rgba(50, 44, 38));
        c.set(19, 6, rgba(50, 44, 38));
        c.set(20, 7, rgba(50, 44, 38));
        c.set(18, 7, pal.trim);
    }

    draw_window(c, 3, 17, 3, 3, pal, wealth, seed);
    draw_window(c, 10, 15, 2, 3, pal, wealth, seed);
    c.fill_rect(12, 18, 4, 6, shade(pal.glass, 0.66));
    c.fill_rect(12, 18, 4, 1, pal.metal);
    // Open book sign above the entrance.
    c.fill_rect(10, 17, 8, 3, rgba(244, 240, 226));
    c.fill_rect(11, 17, 2, 2, rgba(72, 138, 220));
    c.fill_rect(15, 17, 2, 2, rgba(104, 166, 236));
    c.fill_rect(14, 17, 1, 3, rgba(230, 220, 196));

    if wealth >= WealthTier::Comfortable {
        draw_window(c, 2, 18, 2, 2, pal, wealth, seed);
        c.fill_rect(20, 21, 3, 3, pal.wood);
        c.fill_rect(20, 21, 3, 1, pal.trim);
    }
    if wealth == WealthTier::Wealthy {
        // Observatory dome on the library wing.
        c.fill_circle(4, 12, 3, pal.metal);
        c.fill_circle(3, 11, 1, pal.glass_hi);
        c.fill_rect(4, 8, 1, 4, pal.metal);
        draw_banner(c, 24, 5, pal);
    }
}

fn draw_workshop_building(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
    seed: u32,
) {
    let arch = IndustrialArchetype::for_variant(material, wealth);
    draw_industrial_archetype(c, arch, pal, wealth, seed);
}

fn draw_industrial_archetype(
    c: &mut PixelCanvas,
    arch: IndustrialArchetype,
    pal: &BuildingPalette,
    wealth: WealthTier,
    seed: u32,
) {
    match arch {
        IndustrialArchetype::Workshop => draw_industrial_workshop(c, pal, wealth, seed),
        IndustrialArchetype::Factory => draw_industrial_factory(c, pal, wealth, seed),
        IndustrialArchetype::Mine => draw_industrial_mine(c, pal, wealth, seed),
        IndustrialArchetype::Warehouse => draw_industrial_warehouse(c, pal, wealth, seed),
        IndustrialArchetype::PowerPlant => draw_industrial_power(c, pal, wealth, seed),
    }
}

fn draw_industrial_workshop(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    wealth: WealthTier,
    seed: u32,
) {
    let material = BuildingMaterial::Timber;
    c.fill_rect(7, 13, 14, 11, pal.wall);
    clad_walls(c, pal.wall, pal, material, seed);
    c.fill_rect(6, 24, 16, 2, shade(pal.stone, 0.82));

    for i in 0..6 {
        let hw = 3 + i;
        c.fill_rect(14 - hw, 7 + i, hw * 2, 1, pal.roof);
    }
    clad_roof(c, pal.roof, pal, material);
    c.fill_rect(9, 7, 10, 1, pal.roof_hi);
    draw_chimney(c, 20, 4, 3, 8, pal);

    // Waterwheel on the millrace.
    c.fill_circle(4, 20, 3, pal.wood_dark);
    c.fill_circle(4, 20, 2, pal.wood);
    for (dx, dy) in [(0, -3), (0, 3), (-3, 0), (3, 0)] {
        c.set(4 + dx, 20 + dy, pal.metal);
    }
    c.fill_rect(2, 24, 5, 1, rgba(72, 144, 208));
    c.set(3, 23, rgba(142, 206, 240));

    draw_door(c, 12, 18, 4, 6, pal);
    draw_window(c, 8, 16, 3, 3, pal, wealth, seed);
    c.fill_rect(17, 17, 3, 3, rgba(252, 146, 42));
    c.fill_rect(18, 18, 1, 1, rgba(255, 232, 116));
    c.fill_circle(10, 21, 2, pal.metal);
    c.fill_circle(10, 21, 1, pal.wood_dark);
    c.fill_rect(18, 22, 4, 2, pal.wood);
    c.fill_rect(18, 22, 4, 1, shade(pal.wood, 1.18));

    if wealth >= WealthTier::Comfortable {
        c.fill_rect(7, 3, 2, 4, pal.stone);
        c.fill_rect(7, 2, 3, 1, shade(pal.stone, 0.72));
        c.set(8, 1, rgba(214, 112, 60));
    }
    if wealth == WealthTier::Wealthy {
        draw_banner(c, 23, 4, pal);
        c.fill_rect(21, 18, 4, 2, pal.metal);
        c.fill_rect(21, 18, 4, 1, shade(pal.metal, 1.24));
    }
}

fn draw_industrial_factory(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    wealth: WealthTier,
    seed: u32,
) {
    let material = BuildingMaterial::Brick;
    c.fill_rect(3, 12, 22, 12, pal.wall);
    clad_walls(c, pal.wall, pal, material, seed);
    c.fill_rect(2, 24, 24, 2, shade(pal.stone, 0.8));
    draw_sawtooth_roof(c, 3, 8, 22, 5, pal);

    // Twin stacks with banding and heat caps.
    draw_chimney(c, 5, 2, 3, 10, pal);
    draw_chimney(c, 20, 4, 3, 8, pal);
    c.set(6, 0, rgba(226, 226, 232));
    c.set(21, 2, rgba(226, 226, 232));

    // Pipe run and valve manifold across the facade.
    draw_pipe_run(c, 4, 18, 12, pal);
    c.fill_rect(17, 18, 1, 2, pal.metal);
    c.fill_rect(16, 20, 3, 1, pal.metal);

    // Roller shutter and vented windows.
    c.fill_rect(19, 16, 5, 8, pal.metal);
    for y in (17..23).step_by(2) {
        c.fill_rect(19, y, 5, 1, shade(pal.metal, 0.72));
    }
    draw_window(c, 4, 14, 3, 3, pal, wealth, seed);
    draw_window(c, 10, 14, 3, 3, pal, wealth, seed);
    c.fill_rect(14, 14, 3, 3, rgba(252, 146, 42));
    c.set(15, 15, rgba(255, 232, 116));
    if wealth >= WealthTier::Comfortable {
        c.fill_rect(4, 21, 3, 1, pal.trim);
        c.fill_rect(9, 21, 6, 1, pal.trim);
        c.fill_rect(2, 26, 24, 1, shade(pal.stone, 0.62));
    }
    if wealth == WealthTier::Wealthy {
        draw_banner(c, 23, 6, pal);
        c.fill_rect(17, 12, 2, 4, pal.metal);
        c.set(18, 11, rgba(255, 220, 120));
    }
}

fn draw_industrial_mine(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    wealth: WealthTier,
    seed: u32,
) {
    let material = BuildingMaterial::Stone;
    // Rocky bench the works are cut into.
    c.fill_rect(2, 22, 24, 4, shade(pal.stone, 0.86));
    c.fill_rect(2, 22, 24, 1, shade(pal.stone, 1.06));
    c.set(2, 23, shade(pal.stone, 1.18));
    c.set(25, 24, shade(pal.stone, 0.62));

    // Processing shed.
    c.fill_rect(4, 14, 9, 8, pal.wall);
    clad_walls(c, pal.wall, pal, material, seed);
    for i in 0..4 {
        c.fill_rect(3, 10 + i, 11, 1, pal.roof);
    }
    clad_roof(c, pal.roof, pal, material);
    c.fill_rect(5, 17, 2, 2, rgba(252, 178, 74));
    draw_door(c, 7, 17, 4, 5, pal);

    // Adit and timber portal.
    c.fill_rect(15, 16, 10, 6, shade(pal.stone, 0.92));
    c.fill_rect(17, 17, 6, 5, rgba(32, 28, 26));
    c.fill_rect(16, 16, 1, 6, pal.wood_dark);
    c.fill_rect(23, 16, 1, 6, pal.wood_dark);
    c.fill_rect(16, 15, 8, 1, pal.wood);
    c.set(19, 20, rgba(255, 196, 86));
    c.set(20, 20, rgba(255, 196, 86));

    draw_mine_headframe(c, 13, 4, pal);
    draw_ore_cart(c, 5, 22, pal);
    // Spoil pile and tram rails in front of the adit.
    c.fill_rect(15, 22, 6, 2, shade(pal.stone, 0.72));
    c.set(16, 22, rgba(188, 126, 74));
    c.set(18, 22, rgba(144, 154, 168));
    c.set(20, 23, rgba(188, 126, 74));
    c.fill_rect(3, 25, 22, 1, pal.wood_dark);
    for rx in (3..24).step_by(4) {
        c.set(rx, 26, pal.metal);
    }
    c.set(21, 16, rgba(255, 196, 86));
    if wealth >= WealthTier::Comfortable {
        draw_pipe_run(c, 15, 13, 9, pal);
        c.fill_rect(21, 20, 2, 1, pal.trim);
    }
    if wealth == WealthTier::Wealthy {
        draw_silo(c, 23, 10, 4, 8, pal);
        draw_banner(c, 2, 8, pal);
    }
}

fn draw_industrial_warehouse(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    wealth: WealthTier,
    seed: u32,
) {
    let material = BuildingMaterial::Concrete;
    c.fill_rect(2, 13, 24, 11, pal.wall);
    clad_walls(c, pal.wall, pal, material, seed);
    c.fill_rect(1, 24, 26, 2, shade(pal.stone, 0.78));
    c.fill_rect(1, 10, 26, 3, pal.roof);
    clad_roof(c, pal.roof, pal, material);
    c.fill_rect(1, 9, 26, 1, pal.metal);
    for x in (4..26).step_by(7) {
        c.set(x, 8, pal.metal);
        c.fill_rect(x - 1, 7, 3, 1, pal.roof_hi);
    }
    // Loading bays with roller shutters and dock bumpers.
    for bx in [4, 12, 20] {
        c.fill_rect(bx, 16, 5, 8, pal.metal);
        for y in (17..23).step_by(2) {
            c.fill_rect(bx, y, 5, 1, shade(pal.metal, 0.7));
        }
        c.fill_rect(bx, 24, 5, 1, pal.trim);
    }
    c.fill_rect(2, 22, 24, 1, shade(pal.wall, 0.72));
    draw_crate(c, 22, 20, 4, 4, pal, pal.crop_b);
    draw_crate(c, 3, 20, 3, 3, pal, pal.crop_a);
    draw_window(c, 4, 12, 3, 2, pal, wealth, seed);
    c.fill_rect(17, 11, 5, 1, pal.glass_hi);
    if wealth >= WealthTier::Comfortable {
        c.fill_rect(3, 3, 2, 5, pal.metal);
        c.fill_rect(3, 2, 8, 1, pal.metal);
        c.fill_rect(10, 3, 1, 2, pal.metal);
        c.set(10, 5, pal.trim);
        c.fill_rect(12, 3, 3, 2, pal.trim);
    }
    if wealth == WealthTier::Wealthy {
        draw_banner(c, 23, 6, pal);
        c.fill_rect(10, 25, 8, 1, pal.trim);
    }
}

fn draw_industrial_power(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    wealth: WealthTier,
    seed: u32,
) {
    let material = BuildingMaterial::SteelGlass;
    c.fill_rect(9, 14, 16, 10, pal.wall);
    clad_walls(c, pal.wall, pal, material, seed);
    c.fill_rect(8, 24, 18, 2, shade(pal.stone, 0.78));
    c.fill_rect(8, 12, 18, 2, pal.roof);
    clad_roof(c, pal.roof, pal, material);
    c.fill_rect(8, 11, 18, 1, pal.metal);
    draw_cooling_tower(c, 1, 8, 8, 17, pal);
    draw_chimney(c, 22, 6, 3, 9, pal);
    // Glazed turbine hall.
    for x in (10..24).step_by(4) {
        c.fill_rect(x, 15, 3, 4, pal.glass);
        c.fill_rect(x, 15, 3, 1, pal.glass_hi);
    }
    draw_pipe_run(c, 9, 21, 15, pal);
    c.fill_rect(12, 18, 4, 5, shade(pal.glass, 0.66));
    c.fill_rect(12, 18, 4, 1, pal.metal);
    draw_power_pylon(c, 20, 3, pal);
    // Transformer bank.
    c.fill_rect(10, 20, 2, 2, pal.metal);
    c.fill_rect(14, 20, 2, 2, pal.metal);
    if wealth >= WealthTier::Comfortable {
        c.fill_rect(2, 2, 5, 1, rgba(226, 226, 232));
        c.set(6, 4, rgba(226, 226, 232));
        c.fill_rect(9, 8, 2, 2, pal.trim);
    }
    if wealth == WealthTier::Wealthy {
        c.fill_rect(2, 21, 5, 2, pal.metal);
        c.fill_rect(3, 20, 1, 1, pal.trim);
        c.fill_rect(5, 20, 1, 1, pal.trim);
        draw_banner(c, 10, 13, pal);
    }
}


fn draw_lab_building(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
    seed: u32,
) {
    c.fill_rect(4, 13, 20, 11, pal.wall);
    clad_walls(c, pal.wall, pal, material, seed);
    c.fill_rect(3, 24, 22, 2, shade(pal.stone, 0.82));
    c.fill_circle(14, 12, 7, pal.metal);
    c.fill_rect(6, 11, 16, 2, pal.metal);
    c.fill_circle(12, 10, 2, pal.glass_hi);
    c.set(11, 9, rgba(240, 252, 255));
    c.fill_rect(7, 12, 14, 1, shade(pal.metal, 0.7));

    draw_window(c, 6, 16, 5, 3, pal, wealth, seed);
    draw_window(c, 17, 16, 5, 3, pal, wealth, seed);
    c.fill_rect(12, 18, 4, 6, shade(pal.glass, 0.64));
    c.fill_rect(12, 18, 4, 1, pal.metal);
    c.fill_rect(13, 19, 2, 1, pal.glass_hi);

    // Antenna and status light.
    c.fill_rect(21, 4, 1, 8, pal.metal);
    c.set(21, 3, rgba(240, 82, 74));
    c.fill_rect(20, 10, 3, 1, pal.metal);
    // Solar panel / dish.
    c.fill_rect(18, 8, 5, 1, pal.glass_hi);
    c.fill_rect(18, 9, 1, 2, pal.metal);
    c.fill_rect(22, 9, 1, 2, pal.metal);
    c.fill_circle(3, 8, 3, shade(pal.metal, 0.82));
    c.fill_circle(3, 8, 2, pal.glass);
    c.fill_rect(3, 8, 1, 5, pal.metal);
    // Flask sign.
    c.fill_rect(8, 19, 2, 2, rgba(226, 244, 250));
    c.fill_rect(8, 21, 2, 2, rgba(84, 196, 224));
    c.set(7, 18, rgba(226, 244, 250));
    c.set(10, 18, rgba(226, 244, 250));

    if wealth >= WealthTier::Comfortable {
        c.fill_rect(5, 10, 3, 1, pal.glass_hi);
        c.fill_rect(5, 9, 3, 1, pal.metal);
        c.fill_rect(19, 4, 2, 1, pal.metal);
        c.set(20, 3, pal.trim);
    }
    if wealth == WealthTier::Wealthy {
        c.fill_circle(21, 12, 2, pal.metal);
        c.fill_circle(20, 11, 1, pal.glass_hi);
        draw_banner(c, 3, 14, pal);
    }
}

fn draw_launchpad_building(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
    _seed: u32,
) {
    let modern = material.index() >= BuildingMaterial::Concrete.index();
    let pad = match material {
        BuildingMaterial::Hide
        | BuildingMaterial::Wattle
        | BuildingMaterial::Thatch
        | BuildingMaterial::Timber => mix(pal.wall, pal.stone, 0.55),
        BuildingMaterial::Brick => pal.wall,
        BuildingMaterial::Stone => pal.stone,
        BuildingMaterial::Concrete | BuildingMaterial::SteelGlass => pal.wall,
    };
    let gantry = if material.index() <= BuildingMaterial::Timber.index() {
        pal.wood
    } else {
        pal.metal
    };
    // Launch pad and hazard markings inherit the material family.
    c.fill_rect(2, 21, 24, 5, pad);
    c.fill_rect(2, 21, 24, 1, shade(pad, 1.2));
    c.fill_rect(2, 25, 24, 1, shade(pad, 0.68));
    for x in (3..25).step_by(4) {
        c.fill_rect(x, 24, 2, 1, pal.trim);
    }
    c.fill_circle(14, 23, 4, shade(pad, 0.8));
    c.fill_circle(14, 23, 3, shade(pad, 0.62));

    // Gantry tower and service arm.
    c.fill_rect(4, 4, 4, 17, gantry);
    c.fill_rect(5, 5, 2, 15, shade(gantry, 0.66));
    for y in (7..20).step_by(4) {
        c.fill_rect(4, y, 4, 1, pal.trim);
    }
    c.fill_rect(8, 8, 6, 1, gantry);
    c.fill_rect(8, 7, 1, 3, gantry);
    c.set(12, 9, pal.trim);
    if modern {
        c.fill_rect(4, 10, 1, 8, pal.glass);
        c.set(5, 11, pal.glass_hi);
    }

    // Rocket.
    c.fill_rect(14, 5, 5, 15, rgba(238, 244, 250));
    c.fill_rect(14, 2, 5, 3, rgba(230, 68, 58));
    c.set(16, 1, rgba(230, 68, 58));
    c.fill_rect(15, 7, 3, 3, rgba(66, 190, 236));
    c.fill_rect(15, 7, 2, 1, rgba(190, 246, 255));
    c.fill_rect(14, 11, 5, 1, pal.accent);
    c.fill_rect(12, 17, 2, 4, rgba(230, 68, 58));
    c.fill_rect(19, 17, 2, 4, rgba(230, 68, 58));
    c.fill_rect(14, 19, 5, 2, rgba(58, 60, 68));
    c.fill_rect(15, 19, 3, 1, rgba(126, 130, 140));
    if wealth >= WealthTier::Comfortable {
        c.fill_rect(14, 14, 5, 1, rgba(238, 244, 250));
        c.fill_rect(14, 15, 5, 1, rgba(230, 68, 58));
    }

    // Fuel tanks.
    draw_tank(c, 22, 17, 3, 4, pal);
    if wealth >= WealthTier::Comfortable {
        draw_tank(c, 22, 12, 3, 3, pal);
    }
    // Console.
    c.fill_rect(9, 19, 3, 2, pal.metal);
    c.fill_rect(9, 18, 3, 1, pal.glass_hi);
    c.set(10, 18, rgba(255, 220, 100));
    // Satellite dish.
    c.fill_rect(24, 7, 1, 4, pal.metal);
    c.fill_circle(24, 6, 2, shade(pal.metal, 0.84));
    c.fill_circle(24, 6, 1, pal.glass);
    if wealth == WealthTier::Wealthy {
        c.fill_rect(20, 4, 4, 1, pal.metal);
        c.fill_rect(21, 3, 2, 1, pal.glass_hi);
        draw_banner(c, 2, 5, pal);
    }
}

fn draw_market_building(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
    seed: u32,
) {
    c.fill_rect(5, 14, 18, 10, pal.wall);
    clad_walls(c, pal.wall, pal, material, seed);
    c.fill_rect(4, 25, 20, 1, shade(pal.stone, 0.82));
    let modern = material.index() >= BuildingMaterial::Concrete.index();
    let post = if modern {
        pal.metal
    } else if matches!(material, BuildingMaterial::Brick | BuildingMaterial::Stone) {
        pal.stone
    } else {
        pal.wood
    };
    let cream = if material == BuildingMaterial::SteelGlass {
        pal.glass_hi
    } else {
        rgba(244, 232, 185)
    };
    for stripe in 0..5 {
        let x = 4 + stripe * 4;
        let col = if stripe % 2 == 0 { pal.accent } else { cream };
        c.fill_rect(x, 7, 4, 6, col);
        c.fill_rect(x + 1, 13, 2, 1, shade(col, 0.86));
    }
    c.fill_rect(4, 6, 20, 1, pal.roof_hi);
    c.fill_rect(5, 13, 18, 1, pal.wood_dark);
    c.fill_rect(5, 12, 1, 13, post);
    c.fill_rect(22, 12, 1, 13, post);
    if material.index() >= BuildingMaterial::Brick.index() {
        // A permanent market hall grows over the bazaar: civic roof and crest.
        for i in 0..3 {
            c.fill_rect(6 + i, 3 + i, 16 - i * 2, 1, pal.roof);
        }
        c.fill_rect(4, 5, 20, 1, pal.roof_hi);
        c.fill_rect(13, 3, 2, 2, pal.accent);
        c.set(14, 4, pal.trim);
        c.fill_rect(6, 6, 16, 1, pal.roof_dark);
    }
    // Public notice board beside the stall.
    c.fill_rect(2, 19, 1, 6, pal.wood_dark);
    c.fill_rect(1, 20, 3, 3, pal.wood);
    c.set(2, 21, cream);
    c.set(3, 21, pal.accent);
    c.set(2, 22, shade(cream, 0.86));
    if modern {
        c.fill_rect(6, 14, 2, 9, pal.glass);
        c.fill_rect(6, 14, 2, 1, pal.glass_hi);
        c.fill_rect(20, 14, 2, 9, pal.glass);
        c.fill_rect(20, 14, 2, 1, pal.glass_hi);
    }

    // Counter and crates.
    c.fill_rect(6, 20, 16, 1, post);
    draw_crate(c, 7, 16, 4, 4, pal, pal.crop_b);
    draw_crate(c, 16, 16, 4, 4, pal, pal.crop_a);
    if wealth >= WealthTier::Comfortable {
        draw_crate(c, 19, 19, 3, 3, pal, rgba(214, 102, 74));
        c.set(8, 15, rgba(228, 92, 62));
        c.set(9, 15, rgba(236, 194, 74));
        c.set(18, 15, rgba(226, 92, 70));
        c.set(19, 15, rgba(98, 180, 78));
    }
    // Brass scale.
    c.fill_rect(13, 15, 1, 5, pal.trim);
    c.fill_rect(11, 15, 5, 1, pal.trim);
    c.set(10, 15, shade(pal.trim, 0.72));
    c.set(16, 15, shade(pal.trim, 0.72));
    c.set(10, 16, pal.metal);
    c.set(16, 16, pal.metal);
    // Lanterns.
    c.fill_rect(7, 13, 1, 2, pal.wood_dark);
    c.set(7, 15, rgba(255, 220, 100));
    c.fill_rect(20, 13, 1, 2, pal.wood_dark);
    c.set(20, 15, rgba(255, 220, 100));

    if wealth >= WealthTier::Comfortable {
        draw_banner(c, 24, 7, pal);
        c.fill_rect(6, 22, 3, 1, pal.trim);
    }
    if wealth == WealthTier::Wealthy {
        c.fill_rect(14, 5, 4, 1, pal.trim);
        c.fill_rect(15, 4, 2, 1, pal.lit);
        c.set(13, 4, pal.accent);
    }
}

// --- Small prop helpers -----------------------------------------------------

fn draw_crate(
    c: &mut PixelCanvas,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    pal: &BuildingPalette,
    produce: [u8; 4],
) {
    c.fill_rect(x, y, w, h, pal.wood);
    c.fill_rect(x, y, w, 1, shade(pal.wood, 1.24));
    c.fill_rect(x, y + h - 1, w, 1, pal.wood_dark);
    c.fill_rect(x, y, 1, h, pal.wood_dark);
    c.fill_rect(x + w - 1, y, 1, h, pal.wood_dark);
    c.set(x + 1, y + 1, produce);
    c.set(x + w - 2, y + 1, produce);
    c.set(x + 1, y + h - 2, shade(produce, 0.82));
}

fn draw_tank(c: &mut PixelCanvas, x: i32, y: i32, w: i32, h: i32, pal: &BuildingPalette) {
    c.fill_rect(x, y, w, h, rgba(238, 242, 246));
    c.fill_rect(x, y, w, 1, rgba(255, 255, 255));
    c.fill_rect(x, y + h - 1, w, 1, shade(pal.metal, 0.74));
    c.fill_rect(x, y + h / 2, w, 1, rgba(224, 68, 58));
    c.fill_rect(x + w / 2, y, 1, h, shade(rgba(238, 242, 246), 0.86));
}

fn draw_small_tree(c: &mut PixelCanvas, x: i32, y: i32, pal: &BuildingPalette, seed: u32) {
    c.fill_rect(x, y + 4, 1, 4, pal.wood_dark);
    let leaf = if seed & 1 == 0 {
        pal.leaf
    } else {
        shade(pal.leaf, 1.16)
    };
    c.fill_circle(x, y + 2, 2, leaf);
    c.set(x - 1, y + 1, shade(leaf, 1.24));
    c.set(x + 1, y + 2, shade(leaf, 0.86));
}

// --- Construction / damage / climate overlays -------------------------------

fn make_building_overlay_sprite(overlay: BuildingOverlay) -> PixelCanvas {
    let mut c = PixelCanvas::new(28, 28);
    let wood = rgba(146, 102, 58);
    let wood_dark = rgba(92, 62, 36);
    let wood_hi = rgba(188, 142, 86);
    let steel = rgba(150, 158, 168);
    match overlay {
        BuildingOverlay::ScaffoldLow => {
            for x in [4, 22] {
                c.fill_rect(x, 10, 2, 16, wood_dark);
                c.fill_rect(x, 10, 1, 16, wood);
            }
            for y in [15, 21] {
                c.fill_rect(3, y, 22, 1, wood);
                c.fill_rect(3, y + 1, 22, 1, wood_dark);
            }
            c.fill_rect(3, 13, 1, 9, wood_hi);
            c.fill_rect(24, 13, 1, 9, wood_hi);
        }
        BuildingOverlay::ScaffoldMid => {
            for x in [3, 23] {
                c.fill_rect(x, 5, 2, 21, wood_dark);
                c.fill_rect(x, 5, 1, 21, wood);
            }
            for y in [8, 14, 20] {
                c.fill_rect(2, y, 24, 1, wood);
                c.fill_rect(2, y + 1, 24, 1, wood_dark);
            }
            for i in 0..5 {
                c.set(4 + i, 16 + i, wood_hi);
                c.set(23 - i, 16 + i, wood_hi);
            }
            c.fill_rect(8, 4, 12, 1, wood);
            c.fill_rect(13, 2, 2, 3, wood_dark);
        }
        BuildingOverlay::ScaffoldHigh => {
            for x in [2, 24] {
                c.fill_rect(x, 2, 2, 24, wood_dark);
                c.fill_rect(x, 2, 1, 24, wood);
            }
            for y in [5, 11, 17, 23] {
                c.fill_rect(1, y, 26, 1, wood);
                c.fill_rect(1, y + 1, 26, 1, wood_dark);
            }
            for i in 0..7 {
                c.set(3 + i, 6 + i, wood_hi);
                c.set(24 - i, 12 + i, wood_hi);
            }
            c.fill_rect(8, 3, 12, 1, wood);
            c.fill_rect(13, 1, 2, 3, wood_dark);
            c.fill_rect(19, 1, 6, 1, wood);
            c.fill_rect(24, 2, 1, 2, steel);
        }
        BuildingOverlay::Crane => {
            c.fill_rect(22, 2, 2, 22, wood_dark);
            c.fill_rect(22, 2, 1, 22, wood);
            for y in (5..22).step_by(4) {
                c.fill_rect(22, y, 2, 1, wood_hi);
            }
            c.fill_rect(12, 2, 12, 1, wood);
            c.fill_rect(12, 3, 1, 6, wood_dark);
            c.fill_rect(15, 3, 1, 10, steel);
            c.fill_rect(14, 13, 3, 1, steel);
            c.set(15, 14, rgba(226, 190, 90));
            c.fill_rect(23, 1, 1, 1, rgba(230, 82, 64));
        }
        BuildingOverlay::DamageCracks => {
            let crack = rgba(44, 34, 28);
            for (x, y) in [(8, 5), (9, 6), (9, 7), (8, 8), (7, 9), (7, 10), (6, 11)] {
                c.set(x, y, crack);
            }
            for (x, y) in [(18, 12), (17, 13), (17, 14), (18, 15), (18, 16)] {
                c.set(x, y, crack);
            }
            c.fill_rect(12, 16, 1, 4, crack);
            c.fill_rect(13, 19, 2, 1, crack);
            c.set(6, 15, rgba(112, 180, 206));
            c.set(19, 10, rgba(112, 180, 206));
            c.set(19, 11, rgba(38, 34, 32));
        }
        BuildingOverlay::DamageRoof => {
            c.fill_rect(9, 5, 8, 2, rgba(38, 32, 28));
            c.fill_rect(10, 7, 6, 1, rgba(62, 46, 34));
            c.set(11, 5, rgba(210, 126, 56));
            c.set(14, 4, rgba(238, 156, 70));
            c.set(15, 6, rgba(54, 44, 40));
            c.fill_rect(4, 23, 2, 2, rgba(104, 100, 96));
            c.fill_rect(21, 24, 3, 1, rgba(122, 118, 112));
            c.set(7, 25, rgba(160, 156, 148));
        }
        BuildingOverlay::DamageSoot => {
            for y in 4..18 {
                for x in 3..25 {
                    let h = x * 13 + y * 7;
                    if h % 17 == 0 || (y > 12 && h % 11 == 0) {
                        c.set(x, y, [30, 26, 24, 92]);
                    }
                }
            }
            c.fill_rect(4, 18, 20, 1, [28, 24, 22, 72]);
        }
        BuildingOverlay::Rubble => {
            for &(x, y, r) in &[(6, 24, 2), (12, 25, 2), (18, 24, 2), (23, 25, 1)] {
                c.fill_circle(x, y, r, rgba(116, 112, 106));
                c.set(x - 1, y - 1, rgba(166, 162, 154));
                c.set(x + 1, y + 1, rgba(72, 68, 64));
            }
            c.fill_rect(9, 22, 1, 4, wood_dark);
            c.fill_rect(16, 23, 1, 3, wood_dark);
            c.fill_rect(10, 26, 8, 1, rgba(62, 58, 54));
        }
        BuildingOverlay::SnowCap => {
            let snow = [246, 250, 255, 238];
            c.fill_rect(7, 5, 14, 1, snow);
            c.fill_rect(9, 6, 10, 1, snow);
            c.fill_rect(5, 9, 18, 1, [236, 244, 252, 210]);
            c.fill_rect(8, 12, 4, 1, [246, 250, 255, 190]);
            c.fill_rect(17, 12, 5, 1, [246, 250, 255, 190]);
            c.fill_rect(3, 24, 5, 1, [242, 248, 255, 200]);
            c.fill_rect(21, 24, 5, 1, [242, 248, 255, 200]);
            for &(x, y) in &[(6, 8), (12, 4), (20, 8), (10, 11), (23, 13)] {
                c.set(x, y, [255, 255, 255, 225]);
            }
        }
        BuildingOverlay::DustFilm => {
            c.fill_rect(2, 17, 24, 2, [186, 146, 82, 58]);
            c.fill_rect(3, 21, 22, 1, [174, 132, 70, 70]);
            for &(x, y) in &[(5, 12), (9, 16), (15, 11), (20, 15), (23, 20), (11, 22)] {
                c.set(x, y, [208, 168, 96, 88]);
                c.set(x + 1, y, [194, 152, 82, 54]);
            }
        }
        BuildingOverlay::Moss => {
            for &(x, y) in &[
                (4, 22),
                (5, 21),
                (5, 23),
                (22, 21),
                (23, 22),
                (3, 8),
                (24, 11),
            ] {
                c.set(x, y, rgba(70, 132, 66));
                c.set(x + 1, y + 1, rgba(54, 106, 54));
            }
            c.fill_rect(4, 24, 3, 1, rgba(64, 122, 60));
            c.fill_rect(21, 24, 3, 1, rgba(64, 122, 60));
        }
        BuildingOverlay::Flowers => {
            let petals = [
                rgba(224, 72, 86),
                rgba(240, 188, 72),
                rgba(120, 164, 232),
                rgba(236, 236, 236),
            ];
            for (i, &(x, y)) in [(5, 22), (9, 23), (18, 22), (22, 23), (7, 14), (20, 14)]
                .iter()
                .enumerate()
            {
                c.fill_rect(x, y, 1, 2, rgba(68, 138, 64));
                c.set(x, y - 1, petals[i % petals.len()]);
                c.set(x + 1, y - 1, shade(petals[i % petals.len()], 1.14));
            }
        }
    }
    c.apply_outline([18, 16, 22, 190]);
    c
}

// --- Humanoid layers --------------------------------------------------------

fn make_humanoid_body_layer(
    tier: usize,
    cult: CultureStyle,
    role: CitizenRole,
    wealth: WealthTier,
    frame: usize,
    outline: [u8; 4],
) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    let spec = outfit_spec(tier, cult, role, wealth);
    let step = (frame & 1) as i32;
    let skin = spec.skin;
    let base = spec.base;
    let accent = spec.accent;
    let trim = spec.trim;
    let dark = shade(base, 0.72);
    let light = mix(base, rgba(255, 255, 255), 0.18);
    let leather = rgba(132, 92, 56);

    // Cape/mantle sits behind the body for wealthy citizens.
    if spec.cape {
        let cape = shade(accent, 0.66);
        c.fill_rect(1, 10, 2, 7, cape);
        c.fill_rect(13, 10, 2, 7, cape);
        c.set(1, 17, trim);
        c.set(14, 17, trim);
    }

    // Legs and boots. These stay visible below every hem length.
    c.fill_rect(5 + step, 15, 2, 5, spec.lower);
    c.fill_rect(9 - step, 15, 2, 5, spec.lower);
    c.fill_rect(5 + step, 20, 2, 2, spec.boots);
    c.fill_rect(9 - step, 20, 2, 2, spec.boots);
    // Trouser highlight and foot sole give the legs readable depth.
    c.fill_rect(5 + step, 16, 1, 3, shade(spec.lower, 1.22));
    c.set(9 - step, 16, shade(spec.lower, 1.12));
    c.set(5 + step, 21, shade(spec.boots, 0.7));
    c.set(10 - step, 21, shade(spec.boots, 0.7));

    // Garment skirt / coat tails.
    match spec.garment {
        GarmentKind::Pelt => {
            c.fill_rect(4, 12, 8, 3, shade(base, 0.9));
            // Ragged hide hem.
            for x in [4, 6, 8, 10, 11] {
                c.set(x, 14, dark);
            }
            c.set(3, 13, dark);
            c.set(4, 13, shade(base, 0.82));
        }
        GarmentKind::Tunic => {
            c.fill_rect(4, 12, 8, 4, shade(base, 0.9));
            c.fill_rect(4, 15, 8, 1, trim);
            c.set(4, 16, trim);
            c.set(11, 16, trim);
        }
        GarmentKind::Apron => {
            c.fill_rect(4, 12, 8, 4, shade(base, 0.9));
            c.fill_rect(5, 11, 6, 6, shade(leather, 1.04));
            c.fill_rect(5, 11, 6, 1, shade(leather, 1.22));
            c.fill_rect(8, 12, 2, 1, shade(leather, 0.78));
            c.set(9, 14, trim);
            c.fill_rect(4, 16, 8, 1, trim);
        }
        GarmentKind::Coat => {
            // Split tails keep the legs visible and the coat silhouette crisp.
            c.fill_rect(3, 12, 4, 5, shade(base, 0.9));
            c.fill_rect(9, 12, 4, 5, shade(base, 0.9));
            c.set(3, 17, trim);
            c.set(12, 17, trim);
            c.fill_rect(4, 16, 1, 1, shade(base, 0.7));
            c.fill_rect(11, 16, 1, 1, shade(base, 0.7));
        }
        GarmentKind::Robe => {
            // Flared robe: one row wider toward the hem.
            for y in 12..=spec.hem {
                let flare = if y >= 16 { 1 } else { 0 };
                c.fill_rect(4 - flare, y, 8 + flare * 2, 1, shade(base, 0.9));
            }
            c.fill_rect(3, spec.hem, 10, 1, trim);
            c.set(4, spec.hem - 1, accent);
            c.set(11, spec.hem - 1, accent);
        }
    }

    // Torso. Coats and robes get wider shoulders than work tunics.
    let (tx, tw) = match spec.garment {
        GarmentKind::Coat | GarmentKind::Robe => (3, 10),
        _ => (4, 8),
    };
    c.fill_rect(tx, 9, tw, 6, base);
    c.fill_rect(tx + 1, 9, tw - 2, 1, light);
    // Lit outer shoulder edges make the torso read against dark terrain.
    c.fill_rect(tx, 10, 1, 2, light);
    c.fill_rect(tx + tw - 1, 10, 1, 2, shade(base, 0.82));
    c.fill_rect(tx, 13, tw, 1, spec.lower);
    c.fill_rect(4, 12, 8, 1, trim);
    // Chest panel / shirt front.
    c.fill_rect(6, 9, 4, 4, accent);
    c.fill_rect(7, 9, 2, 1, light);

    // High collar or simple neckline.
    if spec.high_collar {
        c.fill_rect(4, 9, 8, 1, trim);
        c.set(4, 10, trim);
        c.set(11, 10, trim);
        c.fill_rect(7, 9, 2, 2, skin);
    } else {
        c.fill_rect(6, 9, 4, 1, accent);
        c.fill_rect(7, 9, 2, 2, skin);
    }
    // Neck.
    c.fill_rect(7, 8, 2, 1, skin);

    // Sleeves and hands. Long sleeves reach the wrist; short sleeves leave a
    // visible skin forearm so the profession read stays clear.
    let sleeve_len = if spec.long_sleeve { 5 } else { 3 };
    c.fill_rect(2, 10 + step, 2, sleeve_len, base);
    c.fill_rect(12, 10 + (1 - step), 2, sleeve_len, base);
    c.set(2, 10 + step, light);
    c.set(13, 10 + (1 - step), light);
    let hand_y = 10 + sleeve_len;
    let lh = hand_y - 1 + step;
    let rh = hand_y - 1 + (1 - step);
    c.set(2, lh, skin);
    c.set(3, lh, skin);
    c.set(12, rh, skin);
    c.set(13, rh, skin);
    // Cuffs.
    c.set(2, hand_y - 1 + step, trim);
    c.set(13, hand_y - 1 + (1 - step), trim);

    // Culture details layered on the torso.
    match cult {
        CultureStyle::Timberland => {
            // Leather shoulder strap and stitching.
            c.fill_rect(5, 9, 1, 5, shade(leather, 0.82));
            c.set(9, 10, shade(leather, 0.9));
            c.set(9, 12, shade(leather, 0.9));
        }
        CultureStyle::Sunstone => {
            // Diagonal sash.
            for i in 0..4 {
                c.set(4 + i, 10 + i, accent);
                c.set(5 + i, 10 + i, shade(accent, 1.12));
            }
        }
        CultureStyle::Verdant => {
            // Leaf pin and woven belt loops.
            c.set(10, 10, rgba(218, 196, 76));
            c.set(11, 10, rgba(92, 152, 76));
            c.set(9, 13, rgba(92, 152, 76));
        }
        CultureStyle::Highland => {
            // Fur mantle across the shoulders.
            c.fill_rect(4, 9, 8, 1, rgba(226, 220, 208));
            c.set(4, 10, rgba(206, 200, 190));
            c.set(11, 10, rgba(206, 200, 190));
            c.set(6, 9, rgba(240, 236, 228));
        }
    }

    // Wealth and role detailing.
    if spec.sash && spec.garment != GarmentKind::Pelt {
        c.set(5, 12, trim);
        c.set(10, 12, trim);
    }
    if spec.pauldron {
        c.fill_rect(3, 9, 2, 2, spec.accent);
        c.fill_rect(11, 9, 2, 2, spec.accent);
        c.set(3, 9, trim);
        c.set(12, 9, trim);
    }
    match role {
        CitizenRole::Forager => {
            // Bandolier and gathering pouch.
            c.fill_rect(4, 9, 1, 6, shade(leather, 0.8));
            c.fill_rect(10, 12, 3, 3, shade(leather, 0.94));
            c.fill_rect(10, 12, 3, 1, shade(leather, 1.14));
            c.set(12, 11, rgba(102, 174, 84));
        }
        CitizenRole::Builder => {
            // Tool loops and a reinforced chest panel.
            c.fill_rect(10, 11, 1, 4, shade(leather, 0.78));
            c.set(11, 14, trim);
            c.set(9, 14, trim);
            c.fill_rect(5, 11, 1, 2, trim);
        }
        CitizenRole::Scholar => {
            // Stole and tablet pocket.
            c.fill_rect(7, 9, 2, 4, accent);
            c.fill_rect(6, 12, 4, 1, trim);
            c.set(5, 14, accent);
            c.set(10, 14, accent);
        }
        CitizenRole::Healer => {
            // Pale clinic panel with a red cross.
            c.fill_rect(5, 10, 6, 4, rgba(242, 244, 242));
            c.fill_rect(7, 11, 2, 1, rgba(208, 62, 74));
            c.set(8, 10, rgba(208, 62, 74));
            c.set(8, 12, rgba(208, 62, 74));
            c.fill_rect(4, 13, 1, 2, accent);
        }
    }
    if let Some(insignia) = spec.insignia {
        if role != CitizenRole::Healer {
            c.set(10, 10, insignia);
            c.set(10, 11, shade(insignia, 0.82));
        }
    }
    // Deterministic detail variant: stripes, patches, buttons or hem marks.
    match spec.detail {
        0 => {
            c.fill_rect(8, 9, 1, 4, shade(base, 1.14));
        }
        1 => {
            c.fill_rect(10, 14, 2, 2, shade(base, 0.74));
            c.set(11, 15, trim);
        }
        2 => {
            c.set(7, 10, trim);
            c.set(7, 12, trim);
        }
        _ => {
            c.set(4, 11, trim);
            c.set(11, 13, trim);
        }
    }
    if wealth == WealthTier::Wealthy {
        // Gold piping on the outer seam.
        c.set(tx, 10, trim);
        c.set(tx + tw - 1, 10, trim);
        c.set(tx, 14, trim);
        c.set(tx + tw - 1, 14, trim);
    }
    // Stone-age body paint/beads.
    if tier == 0 {
        c.set(6, 11, rgba(238, 230, 206));
        c.set(9, 11, rgba(238, 230, 206));
        c.set(6, 13, shade(accent, 0.8));
        c.set(9, 13, shade(accent, 0.8));
    }

    c.apply_outline(outline);
    c
}

fn make_humanoid_head_layer(style: usize, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    // The head layer is authored in grayscale and multiply-tinted with the
    // citizen's genome skin tone at draw time. Dark facial pixels survive that
    // tint, so eyes/brows/mouths stay crisp on every skin tone.
    let base = rgba(255, 255, 255);
    let shade_col = rgba(205, 197, 190);
    let cheek = rgba(222, 212, 202);
    let nose = rgba(176, 164, 154);
    let dark = rgba(142, 132, 124);
    let shape = style % 4;
    let facial = (style / 4).min(2);

    match shape {
        0 => {
            // Soft oval face.
            c.fill_rect(5, 2, 6, 6, base);
            c.set(4, 5, shade_col);
            c.set(11, 5, shade_col);
            c.fill_rect(5, 7, 6, 1, shade_col);
            c.fill_rect(6, 8, 4, 1, shade_col);
        }
        1 => {
            // Broad, square-jawed face.
            c.fill_rect(5, 2, 6, 6, base);
            c.fill_rect(5, 7, 6, 2, base);
            c.fill_rect(5, 2, 6, 1, cheek);
            c.set(4, 5, shade_col);
            c.set(11, 5, shade_col);
            c.fill_rect(6, 8, 4, 1, shade_col);
        }
        2 => {
            // Long, narrow face.
            c.fill_rect(6, 1, 4, 8, base);
            c.set(5, 4, shade_col);
            c.set(10, 4, shade_col);
            c.set(5, 6, shade_col);
            c.set(10, 6, shade_col);
            c.fill_rect(6, 8, 4, 1, shade_col);
        }
        _ => {
            // Round face with wide cheeks.
            c.fill_rect(5, 3, 6, 5, base);
            c.fill_rect(4, 4, 1, 3, shade_col);
            c.fill_rect(11, 4, 1, 3, shade_col);
            c.set(5, 2, shade_col);
            c.set(10, 2, shade_col);
            c.fill_rect(6, 8, 4, 1, shade_col);
        }
    }

    // Ears.
    c.set(4, 5, shade_col);
    c.set(11, 5, shade_col);
    c.set(4, 6, dark);
    c.set(11, 6, dark);

    // Face: brows, eyes with a bright catchlight, nose and mouth.
    let eye = rgba(28, 24, 22);
    let iris = rgba(58, 48, 42);
    let brow = rgba(76, 62, 52);
    let mouth = rgba(112, 76, 70);
    c.set(6, 3, brow);
    c.set(9, 3, brow);
    c.set(5, 3, shade_col);
    c.set(10, 3, shade_col);
    c.set(6, 4, eye);
    c.set(9, 4, eye);
    c.set(6, 5, iris);
    c.set(9, 5, iris);
    c.set(5, 5, cheek);
    c.set(10, 5, cheek);
    c.set(7, 5, nose);
    c.set(8, 5, nose);
    c.set(7, 6, dark);
    // Mouth varies per face shape.
    if shape == 1 {
        c.fill_rect(6, 7, 4, 1, mouth);
    } else if shape == 2 {
        c.set(7, 7, mouth);
        c.set(8, 7, mouth);
    } else {
        c.set(7, 6, mouth);
        c.set(8, 6, mouth);
    }

    // Facial hair: 0 clean, 1 moustache/stubble, 2 full beard.
    match facial {
        1 => {
            let stubble = rgba(150, 138, 128);
            c.fill_rect(6, 6, 4, 1, rgba(104, 88, 74));
            c.set(6, 7, stubble);
            c.set(9, 7, stubble);
            c.set(7, 8, stubble);
            c.set(8, 8, stubble);
        }
        2 => {
            let beard = rgba(88, 72, 56);
            let beard_hi = rgba(122, 102, 82);
            c.fill_rect(5, 6, 6, 1, beard);
            c.fill_rect(5, 7, 6, 1, beard);
            c.fill_rect(6, 8, 4, 1, beard);
            c.set(5, 7, beard_hi);
            c.set(10, 7, beard_hi);
            c.set(7, 6, rgba(66, 54, 44));
            c.set(8, 6, rgba(66, 54, 44));
        }
        _ => {}
    }
    c.apply_outline(outline);
    c
}

fn make_humanoid_hair_layer(style: usize) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    // Grayscale hair, tinted by the citizen's genome colour at draw time.
    let base = rgba(238, 238, 238);
    let hi = rgba(255, 255, 255);
    let dark = rgba(194, 194, 194);
    match style % 8 {
        0 => {
            // Short crop with sideburns.
            c.fill_rect(5, 1, 6, 2, base);
            c.fill_rect(4, 2, 1, 3, base);
            c.fill_rect(11, 2, 1, 3, base);
            c.set(5, 2, dark);
            c.set(6, 1, hi);
            c.set(9, 1, dark);
        }
        1 => {
            // Shoulder-length hair.
            c.fill_rect(5, 1, 6, 2, base);
            c.fill_rect(4, 2, 1, 6, base);
            c.fill_rect(11, 2, 1, 6, base);
            c.fill_rect(5, 7, 1, 2, base);
            c.fill_rect(10, 7, 1, 2, dark);
            c.set(6, 1, hi);
            c.set(9, 6, dark);
        }
        2 => {
            // Top bun and fringe.
            c.fill_rect(5, 1, 6, 2, base);
            c.fill_rect(4, 2, 1, 3, base);
            c.fill_rect(11, 2, 1, 3, base);
            c.fill_circle(8, 0, 2, base);
            c.set(7, 0, hi);
            c.set(8, 2, dark);
        }
        3 => {
            // Braided crest / mohawk.
            c.fill_rect(7, 0, 2, 4, base);
            c.fill_rect(6, 1, 1, 3, dark);
            c.fill_rect(9, 1, 1, 3, dark);
            c.set(8, 0, hi);
            c.set(8, 3, dark);
        }
        4 => {
            // Receding hairline with tidy side tufts.
            c.fill_rect(4, 1, 2, 3, shade(dark, 0.86));
            c.fill_rect(10, 1, 2, 3, shade(dark, 0.86));
            c.set(6, 2, base);
            c.set(9, 2, base);
            c.set(4, 4, dark);
            c.set(11, 4, dark);
        }
        5 => {
            // Long centre-parted hair.
            c.fill_rect(4, 1, 8, 2, base);
            c.fill_rect(4, 2, 1, 7, base);
            c.fill_rect(11, 2, 1, 7, base);
            c.fill_rect(5, 7, 1, 3, dark);
            c.fill_rect(10, 7, 1, 3, dark);
            c.set(8, 1, dark);
            c.set(6, 2, hi);
            c.set(4, 8, base);
            c.set(11, 8, base);
        }
        6 => {
            // Curly cloud.
            c.fill_rect(5, 1, 6, 2, base);
            for &(x, y) in &[
                (4, 3),
                (5, 2),
                (5, 4),
                (10, 2),
                (10, 4),
                (11, 3),
                (4, 5),
                (11, 5),
            ] {
                c.set(x, y, base);
            }
            c.set(6, 1, hi);
            c.set(9, 1, dark);
            c.set(8, 4, dark);
        }
        _ => {
            // Tied ponytail sweeping to one side.
            c.fill_rect(6, 0, 4, 2, base);
            c.fill_rect(5, 1, 1, 3, base);
            c.fill_rect(10, 1, 1, 3, base);
            c.fill_rect(6, 2, 4, 1, dark);
            c.fill_rect(11, 3, 2, 1, base);
            c.fill_rect(12, 4, 2, 1, base);
            c.set(13, 5, dark);
            c.set(7, 0, hi);
        }
    }
    c
}

fn make_humanoid_tool_layer(
    tier: usize,
    role: CitizenRole,
    has_tool: bool,
    frame: usize,
    outline: [u8; 4],
) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    let wood = rgba(146, 100, 58);
    let wood_dark = rgba(94, 62, 36);
    let metal = match tier {
        0 => rgba(122, 112, 94),
        1 => rgba(194, 146, 76),
        2 => rgba(170, 182, 194),
        _ => rgba(206, 224, 236),
    };
    let swing = (frame & 1) as i32;
    let red = rgba(210, 62, 72);
    match role {
        CitizenRole::Forager => {
            if has_tool {
                match tier {
                    0 => {
                        // Digging stick with a lashed stone point.
                        c.fill_rect(2, 10 + swing, 1, 8, wood);
                        c.set(2, 18 + swing, metal);
                        c.set(1, 17 + swing, metal);
                        c.set(3, 16 + swing, wood_dark);
                    }
                    1 => {
                        // Wooden-handled sickle.
                        c.fill_rect(2, 10 + swing, 1, 6, wood_dark);
                        c.fill_rect(3, 14 + swing, 4, 1, metal);
                        c.fill_rect(5, 12 + swing, 2, 1, metal);
                        c.set(6, 13 + swing, shade(metal, 1.16));
                    }
                    2 => {
                        // Longer scythe blade.
                        c.fill_rect(2, 9 + swing, 1, 8, wood_dark);
                        c.fill_rect(3, 15 + swing, 6, 1, metal);
                        c.fill_rect(7, 13 + swing, 2, 1, metal);
                        c.set(8, 12 + swing, shade(metal, 1.16));
                    }
                    _ => {
                        // Light alloy pruning hook.
                        c.fill_rect(2, 10 + swing, 1, 6, wood);
                        c.fill_rect(3, 14 + swing, 3, 1, metal);
                        c.fill_rect(5, 12 + swing, 2, 1, metal);
                        c.set(6, 13 + swing, shade(metal, 1.2));
                        c.set(4, 15 + swing, rgba(96, 176, 88));
                    }
                }
            } else {
                // Gathering basket with produce.
                c.fill_rect(11, 13, 4, 4, shade(wood, 0.94));
                c.fill_rect(11, 13, 4, 1, wood_dark);
                c.fill_rect(12, 14, 1, 2, shade(wood, 0.78));
                c.set(12, 12, rgba(96, 168, 78));
                c.set(14, 12, rgba(212, 176, 82));
                c.set(13, 11, rgba(206, 92, 82));
            }
        }
        CitizenRole::Builder => {
            // Handle and head share one silhouette so the swing reads at a
            // glance; the head material follows the era tier.
            c.fill_rect(12, 10 + swing, 2, 6, wood);
            let head = if has_tool {
                metal
            } else {
                rgba(118, 108, 94)
            };
            match tier {
                0 => {
                    c.fill_rect(10, 9 + swing, 5, 2, head);
                    c.set(11, 10 + swing, shade(head, 0.76));
                }
                1 => {
                    c.fill_rect(11, 9 + swing, 3, 2, head);
                    c.set(11, 8 + swing, shade(head, 1.16));
                }
                2 => {
                    c.fill_rect(10, 9 + swing, 5, 2, head);
                    c.set(10, 11 + swing, shade(metal, 0.82));
                    c.set(13, 8 + swing, shade(metal, 1.18));
                }
                _ => {
                    // Powered driver with a bright chuck.
                    c.fill_rect(10, 9 + swing, 5, 3, head);
                    c.fill_rect(11, 12 + swing, 3, 2, shade(metal, 0.84));
                    c.set(12, 14 + swing, rgba(80, 212, 236));
                }
            }
        }
        CitizenRole::Scholar => {
            match tier {
                0 => {
                    // Clay tablet and stylus.
                    c.fill_rect(11, 11 + swing, 3, 4, shade(wood, 0.92));
                    c.set(12, 12 + swing, wood_dark);
                    c.set(12, 14 + swing, wood_dark);
                    if has_tool {
                        c.fill_rect(14, 10 + swing, 1, 3, rgba(218, 184, 88));
                    }
                }
                1 => {
                    // Rolled scroll.
                    c.fill_rect(10, 11 + swing, 5, 2, rgba(236, 224, 186));
                    c.set(9, 11 + swing, rgba(160, 124, 72));
                    c.set(15, 11 + swing, rgba(160, 124, 72));
                    c.set(12, 12 + swing, rgba(142, 108, 62));
                    if has_tool {
                        c.fill_rect(11, 13 + swing, 3, 1, rgba(72, 112, 186));
                    }
                }
                2 => {
                    // Bound book with gilded spine.
                    c.fill_rect(11, 10 + swing, 4, 5, rgba(72, 112, 186));
                    c.fill_rect(11, 10 + swing, 1, 5, rgba(48, 74, 132));
                    c.fill_rect(12, 11 + swing, 2, 1, rgba(238, 234, 210));
                    c.set(12, 13 + swing, rgba(238, 234, 210));
                    if has_tool {
                        c.set(15, 10 + swing, rgba(218, 184, 88));
                        c.set(15, 14 + swing, rgba(218, 184, 88));
                    }
                }
                _ => {
                    // Datapad with a glowing screen.
                    c.fill_rect(10, 10 + swing, 5, 5, rgba(54, 66, 84));
                    c.fill_rect(11, 11 + swing, 3, 3, rgba(84, 208, 232));
                    c.set(11, 11 + swing, rgba(210, 250, 255));
                    c.set(15, 10 + swing, rgba(238, 220, 130));
                }
            }
        }
        CitizenRole::Healer => {
            match tier {
                0 => {
                    // Herb bundle tied with twine.
                    c.fill_rect(2, 14, 2, 3, rgba(118, 84, 54));
                    c.set(1, 12, rgba(94, 172, 84));
                    c.set(2, 11, rgba(118, 196, 92));
                    c.set(3, 12, rgba(80, 152, 76));
                    if has_tool {
                        c.set(1, 13, rgba(206, 92, 82));
                    }
                }
                1 => {
                    // Herb satchel with clasp.
                    c.fill_rect(2, 13, 4, 4, rgba(126, 84, 54));
                    c.fill_rect(2, 13, 4, 1, rgba(168, 120, 76));
                    c.set(3, 14, if has_tool { red } else { rgba(96, 62, 38) });
                    c.set(1, 12, rgba(94, 172, 84));
                    c.set(2, 11, rgba(118, 196, 92));
                }
                2 => {
                    // Physician's bag with red cross.
                    c.fill_rect(1, 12, 5, 5, rgba(126, 84, 54));
                    c.fill_rect(1, 12, 5, 1, rgba(168, 120, 76));
                    c.fill_rect(2, 10, 3, 2, rgba(100, 66, 42));
                    if has_tool {
                        c.set(3, 14, red);
                        c.set(3, 15, red);
                        c.set(2, 15, red);
                        c.set(4, 15, red);
                    }
                }
                _ => {
                    // Modern medical case with latch and cross.
                    c.fill_rect(1, 12, 5, 5, rgba(226, 232, 232));
                    c.fill_rect(1, 12, 5, 1, rgba(246, 250, 250));
                    c.fill_rect(2, 10, 3, 2, rgba(190, 200, 202));
                    c.set(1, 16, rgba(126, 136, 142));
                    c.fill_rect(3, 14, 1, 2, red);
                    c.set(2, 15, red);
                    c.set(4, 15, red);
                }
            }
        }
    }
    c.apply_outline(outline);
    c
}

fn make_humanoid_hat_layer(hat: usize, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    match hat % 8 {
        0 => {
            c.fill_rect(4, 1, 8, 3, rgba(238, 196, 62));
            c.fill_rect(3, 3, 10, 1, rgba(214, 166, 44));
            c.fill_rect(7, 0, 2, 1, rgba(255, 228, 112));
        }
        1 => {
            c.fill_rect(5, 1, 6, 2, rgba(122, 92, 58));
            c.fill_rect(4, 3, 8, 1, rgba(92, 66, 40));
            c.set(6, 1, rgba(160, 126, 82));
        }
        2 => {
            c.fill_rect(4, 0, 8, 2, rgba(226, 194, 104));
            c.fill_rect(2, 2, 12, 1, rgba(198, 164, 82));
            c.fill_rect(4, 3, 8, 1, rgba(176, 142, 68));
        }
        3 => {
            c.fill_rect(5, 1, 6, 2, rgba(52, 66, 96));
            c.fill_rect(7, 0, 2, 1, rgba(66, 86, 124));
            c.fill_rect(4, 3, 8, 1, rgba(42, 54, 82));
            c.set(8, 2, rgba(218, 184, 88));
        }
        4 => {
            c.fill_rect(4, 1, 8, 2, rgba(96, 108, 92));
            c.fill_rect(3, 2, 1, 4, rgba(78, 90, 78));
            c.fill_rect(12, 2, 1, 4, rgba(78, 90, 78));
            c.fill_rect(5, 3, 6, 1, rgba(66, 76, 68));
        }
        5 => {
            c.fill_rect(5, 1, 6, 1, rgba(244, 246, 244));
            c.fill_rect(6, 2, 4, 1, rgba(230, 234, 232));
            c.fill_rect(7, 1, 2, 1, rgba(214, 66, 76));
        }
        6 => {
            c.fill_rect(4, 3, 8, 1, rgba(232, 190, 70));
            c.set(7, 2, rgba(255, 228, 120));
            c.set(9, 2, rgba(255, 228, 120));
        }
        _ => {
            c.fill_rect(4, 1, 8, 2, rgba(132, 98, 62));
            c.fill_rect(2, 2, 12, 1, rgba(104, 74, 46));
            c.fill_rect(5, 3, 6, 1, rgba(88, 62, 38));
        }
    }
    c.apply_outline(outline);
    c
}

// --- Age / climate / season / disaster outfit overlays ---------------------

fn make_humanoid_age_layer(stage: AgeStage, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    match stage {
        AgeStage::Child => {
            // Short overalls with bright straps: a compact, playful silhouette.
            let strap = rgba(88, 132, 196);
            let cloth = rgba(232, 198, 120);
            c.fill_rect(5, 9, 1, 5, strap);
            c.fill_rect(10, 9, 1, 5, strap);
            c.fill_rect(4, 13, 8, 2, cloth);
            c.fill_rect(4, 13, 8, 1, shade(cloth, 1.14));
            c.set(6, 15, strap);
            c.set(9, 15, strap);
            c.set(5, 18, rgba(214, 196, 168));
            c.set(10, 18, rgba(214, 196, 168));
        }
        AgeStage::Adult => {
            // A single adult belt buckle; keeps the frame non-empty without
            // layering extra bulk onto the base outfit.
            c.fill_rect(6, 12, 4, 1, rgba(196, 160, 86));
            c.fill_rect(7, 11, 2, 2, rgba(232, 204, 128));
            c.fill_rect(5, 9, 6, 1, rgba(210, 196, 170));
            c.fill_rect(4, 9, 1, 2, rgba(176, 160, 132));
            c.fill_rect(11, 9, 1, 2, rgba(176, 160, 132));
            c.set(4, 12, rgba(210, 196, 170));
        }
        AgeStage::Elder => {
            // Long robe hem and a shoulder shawl; the rig is also drawn a
            // little shorter, so elders read as stooped and wrapped.
            let robe = rgba(116, 96, 82);
            let shawl = rgba(196, 178, 146);
            c.fill_rect(4, 16, 8, 5, shade(robe, 0.92));
            c.fill_rect(4, 16, 8, 1, shade(robe, 1.16));
            c.fill_rect(3, 9, 10, 2, shawl);
            c.fill_rect(3, 9, 10, 1, shade(shawl, 1.12));
            c.fill_rect(11, 11, 2, 5, shade(shawl, 0.80));
            c.fill_rect(6, 18, 4, 1, shade(robe, 0.74));
            c.fill_rect(14, 11, 1, 8, rgba(120, 92, 58));
            c.set(14, 19, rgba(156, 122, 78));
        }
    }
    c.apply_outline(outline);
    c
}

fn make_humanoid_garment_layer(
    season: Season,
    climate: ClimateBand,
    outline: [u8; 4],
) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    let p = climate.palette();
    let primary = p.primary;
    let secondary = p.secondary;
    let trim = p.trim;
    match season {
        Season::Spring => {
            // Light shawl and a short scarf tail.
            c.fill_rect(4, 9, 8, 2, primary);
            c.fill_rect(4, 9, 8, 1, shade(primary, 1.18));
            c.fill_rect(7, 9, 2, 3, trim);
            c.fill_rect(11, 11, 2, 3, secondary);
            c.set(12, 14, shade(secondary, 0.86));
            c.set(5, 11, trim);
        }
        Season::Summer => {
            // Sleeveless light vest: expose the arms and use a sun sash.
            c.fill_rect(4, 9, 1, 6, primary);
            c.fill_rect(11, 9, 1, 6, primary);
            c.fill_rect(5, 9, 6, 1, shade(primary, 1.16));
            c.fill_rect(4, 13, 8, 1, trim);
            c.fill_rect(6, 10, 4, 2, secondary);
            c.set(5, 14, secondary);
            c.set(10, 14, secondary);
        }
        Season::Autumn => {
            // Asymmetric cloak with a raised hood behind the head.
            c.fill_rect(3, 9, 10, 2, shade(primary, 0.88));
            c.fill_rect(3, 10, 2, 7, primary);
            c.fill_rect(11, 10, 2, 5, shade(primary, 0.76));
            c.set(7, 10, trim);
            c.set(8, 10, trim);
            c.fill_rect(4, 8, 8, 1, secondary);
            c.fill_rect(5, 6, 6, 2, shade(secondary, 0.90));
            c.fill_rect(6, 5, 4, 1, shade(secondary, 1.08));
            c.set(5, 16, shade(primary, 0.68));
        }
        Season::Winter => {
            // Heavy coat with fur collar, hood and sleeve cuffs.
            c.fill_rect(2, 10, 2, 4, primary);
            c.fill_rect(12, 10, 2, 4, primary);
            c.fill_rect(4, 9, 8, 7, primary);
            c.fill_rect(4, 9, 8, 1, secondary);
            c.fill_rect(3, 9, 10, 1, shade(secondary, 0.90));
            c.fill_rect(7, 10, 2, 6, shade(primary, 0.80));
            c.fill_rect(4, 15, 8, 1, secondary);
            c.fill_rect(4, 3, 8, 6, secondary);
            c.fill_rect(5, 2, 6, 1, shade(secondary, 1.06));
            c.fill_rect(4, 12, 8, 1, trim);
            c.fill_rect(2, 14, 2, 1, secondary);
            c.fill_rect(12, 14, 2, 1, secondary);
        }
    }
    c.apply_outline(outline);
    c
}

fn make_humanoid_disaster_layer(overlay: DisasterOverlay, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    match overlay {
        DisasterOverlay::Clean => {}
        DisasterOverlay::SootAsh => {
            let soot = rgba(48, 42, 38);
            let ash = rgba(150, 144, 138);
            c.fill_rect(9, 5, 2, 2, soot);
            c.set(6, 4, soot);
            c.fill_rect(4, 12, 2, 2, soot);
            c.fill_rect(10, 10, 2, 2, soot);
            c.set(5, 10, ash);
            c.set(12, 8, ash);
            c.set(6, 13, ash);
            c.set(8, 9, soot);
        }
        DisasterOverlay::FloodMud => {
            let mud = rgba(84, 62, 40);
            let wet = rgba(112, 86, 52);
            c.fill_rect(4, 17, 8, 3, mud);
            c.fill_rect(5, 16, 3, 1, mud);
            c.fill_rect(9, 16, 2, 1, mud);
            c.fill_rect(4, 20, 8, 1, shade(mud, 0.82));
            c.set(3, 18, wet);
            c.set(13, 17, wet);
            c.set(7, 15, wet);
            c.set(6, 19, shade(wet, 1.15));
        }
        DisasterOverlay::FireScorch => {
            let char = rgba(44, 32, 28);
            let soot = rgba(72, 56, 46);
            let ember = rgba(255, 146, 54);
            c.fill_rect(9, 10, 3, 5, char);
            c.fill_rect(8, 13, 2, 2, char);
            c.set(10, 9, ember);
            c.set(12, 12, ember);
            c.set(7, 11, soot);
            c.fill_rect(4, 14, 2, 1, soot);
            c.set(11, 15, ember);
            c.set(5, 9, soot);
            c.set(13, 10, shade(soot, 0.82));
        }
        DisasterOverlay::SnowstormGear => {
            let snow = rgba(242, 248, 255);
            let ice = rgba(204, 226, 248);
            let gear = rgba(80, 110, 150);
            c.fill_rect(4, 3, 8, 1, snow);
            c.fill_rect(3, 8, 10, 1, snow);
            c.fill_rect(4, 9, 8, 1, ice);
            c.fill_rect(5, 12, 6, 1, snow);
            c.fill_rect(2, 11, 1, 3, gear);
            c.fill_rect(13, 11, 1, 3, gear);
            c.set(5, 2, snow);
            c.set(10, 2, snow);
            c.set(6, 14, snow);
            c.set(9, 14, snow);
            c.set(3, 7, ice);
            c.set(12, 7, ice);
        }
    }
    c.apply_outline(outline);
    c
}

// --- Ground / vegetation details -------------------------------------------

fn make_ground_detail_sprite(detail: GroundDetail, _outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 20);
    match detail {
        GroundDetail::TreeSnowOak => {
            let snow = [246, 250, 255, 238];
            c.fill_circle(8, 5, 3, snow);
            c.fill_circle(5, 7, 2, snow);
            c.fill_circle(11, 7, 2, snow);
            c.fill_rect(6, 3, 4, 1, [255, 255, 255, 250]);
            c.fill_rect(3, 9, 2, 1, [240, 246, 252, 200]);
            c.fill_rect(11, 9, 2, 1, [240, 246, 252, 200]);
            c.fill_rect(6, 16, 4, 1, [238, 246, 252, 210]);
        }
        GroundDetail::TreeSnowPine => {
            let snow = [246, 250, 255, 236];
            for y in [3, 5, 7, 9, 11] {
                let hw = 1 + y / 3;
                c.fill_rect(8 - hw, y, hw * 2, 1, snow);
            }
            c.fill_rect(6, 16, 4, 1, [238, 246, 252, 210]);
            c.set(8, 2, [255, 255, 255, 250]);
        }
        GroundDetail::TreeSnowPalm => {
            let snow = [246, 250, 255, 226];
            c.fill_rect(3, 6, 10, 1, snow);
            c.fill_rect(5, 4, 6, 1, snow);
            c.fill_rect(7, 14, 3, 1, [240, 246, 252, 200]);
            c.set(4, 5, [255, 255, 255, 240]);
            c.set(12, 5, [255, 255, 255, 240]);
        }
        GroundDetail::FlowersRed
        | GroundDetail::FlowersBlue
        | GroundDetail::FlowersYellow
        | GroundDetail::FlowersWhite => {
            let petal = match detail {
                GroundDetail::FlowersRed => rgba(224, 74, 86),
                GroundDetail::FlowersBlue => rgba(112, 154, 236),
                GroundDetail::FlowersYellow => rgba(242, 202, 82),
                _ => rgba(242, 242, 238),
            };
            for (i, x) in [4, 8, 12].iter().enumerate() {
                let h = 4 + i as i32;
                c.fill_rect(*x, 12, 1, h, rgba(66, 136, 62));
                c.set(*x, 11, petal);
                c.set(*x + 1, 11, shade(petal, 1.18));
                c.set(*x, 12, shade(petal, 0.84));
                c.set(*x + 1, 13, rgba(70, 144, 66));
            }
        }
        GroundDetail::GrassTuftA | GroundDetail::GrassTuftB => {
            let col = if detail == GroundDetail::GrassTuftA {
                rgba(76, 152, 66)
            } else {
                rgba(102, 170, 72)
            };
            for &(x, y, h) in &[(4, 12, 5), (7, 10, 7), (10, 13, 4), (12, 11, 6)] {
                c.fill_rect(x, y, 1, h, col);
                c.set(x + 1, y + 1, shade(col, 1.16));
            }
        }
        GroundDetail::GrassDry => {
            let col = rgba(176, 160, 82);
            for &(x, y, h) in &[(4, 12, 5), (7, 11, 6), (10, 13, 4), (12, 12, 5)] {
                c.fill_rect(x, y, 1, h, col);
                c.set(x - 1, y + 2, shade(col, 0.84));
            }
        }
        GroundDetail::GrassLush => {
            let col = rgba(58, 144, 64);
            for &(x, y, h) in &[(3, 11, 6), (6, 9, 8), (9, 12, 5), (12, 10, 7)] {
                c.fill_rect(x, y, 1, h, col);
                c.set(x + 1, y, shade(col, 1.2));
                c.set(x - 1, y + 3, shade(col, 0.8));
            }
        }
        GroundDetail::RockSmall => {
            c.fill_rect(5, 13, 6, 3, rgba(128, 126, 122));
            c.fill_rect(6, 12, 4, 1, rgba(154, 152, 146));
            c.fill_rect(5, 15, 6, 1, rgba(88, 86, 82));
            c.set(7, 12, rgba(186, 184, 176));
        }
        GroundDetail::RockMossy => {
            c.fill_rect(4, 13, 7, 3, rgba(116, 116, 110));
            c.fill_rect(5, 12, 5, 1, rgba(146, 144, 136));
            c.fill_rect(5, 13, 2, 1, rgba(74, 138, 66));
            c.set(9, 14, rgba(66, 122, 60));
        }
        GroundDetail::Reeds => {
            for &(x, y, h) in &[(4, 8, 8), (7, 6, 10), (10, 9, 7), (12, 7, 9)] {
                c.fill_rect(x, y, 1, h, rgba(110, 146, 62));
                c.fill_rect(x, y, 1, 2, rgba(146, 110, 56));
                c.set(x + 1, y + 3, rgba(132, 168, 72));
            }
            c.fill_rect(3, 16, 10, 1, rgba(72, 138, 70));
        }
        GroundDetail::LilyPad => {
            c.fill_circle(8, 14, 3, rgba(66, 144, 70));
            c.fill_circle(7, 13, 1, rgba(94, 170, 84));
            c.set(8, 14, rgba(136, 194, 238));
            c.set(6, 12, rgba(240, 220, 120));
        }
        GroundDetail::Cactus => {
            c.fill_rect(7, 7, 2, 9, rgba(64, 138, 72));
            c.fill_rect(5, 10, 2, 3, rgba(56, 126, 66));
            c.fill_rect(9, 9, 2, 2, rgba(56, 126, 66));
            c.fill_rect(6, 9, 1, 1, rgba(86, 164, 88));
            c.set(7, 6, rgba(214, 84, 88));
        }
        GroundDetail::DesertShrub => {
            let col = rgba(154, 138, 74);
            for &(x, y, h) in &[(5, 12, 4), (8, 10, 6), (11, 13, 3)] {
                c.fill_rect(x, y, 1, h, col);
                c.set(x + 1, y + 2, shade(col, 0.82));
            }
            c.fill_rect(4, 16, 9, 1, rgba(174, 158, 96));
        }
        GroundDetail::MushroomRed | GroundDetail::MushroomBrown => {
            let cap = if detail == GroundDetail::MushroomRed {
                rgba(208, 72, 66)
            } else {
                rgba(142, 102, 66)
            };
            c.fill_rect(7, 11, 1, 4, rgba(236, 226, 202));
            c.fill_rect(5, 9, 5, 2, cap);
            c.fill_rect(6, 8, 3, 1, shade(cap, 1.16));
            c.set(6, 9, rgba(248, 238, 222));
            c.set(8, 10, rgba(226, 214, 190));
        }
        GroundDetail::Wheat => {
            for &(x, y) in &[(5, 8), (7, 7), (9, 8), (11, 7)] {
                c.fill_rect(x, y, 1, 9, rgba(196, 170, 76));
                c.set(x, y - 1, rgba(238, 208, 96));
                c.set(x + 1, y, rgba(224, 190, 82));
            }
            c.fill_rect(4, 16, 9, 1, rgba(160, 138, 68));
        }
        GroundDetail::Corn => {
            for &(x, y) in &[(6, 7), (10, 8)] {
                c.fill_rect(x, y, 2, 9, rgba(92, 162, 64));
                c.fill_rect(x + 1, y + 2, 1, 4, rgba(230, 194, 90));
                c.set(x, y - 1, rgba(136, 196, 82));
            }
            c.fill_rect(5, 16, 8, 1, rgba(68, 132, 58));
        }
        GroundDetail::Pumpkin => {
            c.fill_circle(8, 14, 3, rgba(218, 122, 44));
            c.set(7, 13, rgba(244, 160, 72));
            c.set(8, 11, rgba(76, 138, 64));
            c.fill_rect(8, 10, 1, 2, rgba(92, 152, 72));
        }
        GroundDetail::BerryBush => {
            c.fill_circle(8, 13, 3, rgba(62, 128, 66));
            c.fill_circle(6, 12, 2, rgba(78, 148, 74));
            for &(x, y) in &[(6, 12), (8, 11), (9, 14), (7, 15)] {
                c.set(x, y, rgba(206, 68, 82));
            }
            c.fill_rect(7, 16, 2, 1, rgba(104, 74, 44));
        }
    }
    c.apply_outline([20, 18, 24, 180]);
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canvas_diff(a: &PixelCanvas, b: &PixelCanvas) -> usize {
        a.data
            .iter()
            .zip(b.data.iter())
            .filter(|(x, y)| x != y)
            .count()
    }

    #[test]
    fn packed_sheet_budgets_fit() {        assert!(BUILDING_VARIANT_FRAMES + BUILDING_OVERLAY_FRAMES <= BUILDING_SHEET_FRAMES);
        assert!(HUMAN_SHEET_FRAMES <= HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS);
        assert!(GroundDetail::ALL.len() <= DETAIL_SHEET_FRAMES);
        assert_eq!(BUILDING_VARIANT_FRAMES, 1056);
        assert_eq!(OUTFIT_VARIANTS, 192);
        assert!(OUTFIT_VARIANTS >= 100);
        assert_eq!(HUMAN_BODY_FRAMES, OUTFIT_VARIANTS * 2);
        assert_eq!(HUMAN_BODY_FRAMES, 384);
        // Outfit variation adds a fixed, small tail rather than multiplying the
        // body grid by age x climate x season x disaster.
        assert_eq!(HUMAN_OUTFIT_TAIL_FRAMES, 23);
        assert!(HUMAN_OUTFIT_TAIL_FRAMES <= crate::ui::outfit_variants::OUTFIT_ATLAS_FRAME_BUDGET);
        assert_eq!(HUMAN_SHEET_FRAMES, 499);
        assert!(HUMAN_SHEET_FRAMES < HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS);
        assert_eq!(HUMAN_DISASTER_FRAMES, DisasterOverlay::ACTIVE.len());
        assert_eq!(HUMAN_HEAD_FRAMES, 12);
    }

    /// Opaque pixel count, bbox, distinct colours, near-black and bright
    /// fractions. Used by the creature readability tests.
    fn sprite_stats(c: &PixelCanvas) -> (usize, [usize; 4], usize, usize, usize) {
        let mut min_x = usize::MAX;
        let mut min_y = usize::MAX;
        let mut max_x = 0usize;
        let mut max_y = 0usize;
        let mut opaque = 0usize;
        let mut near_black = 0usize;
        let mut bright = 0usize;
        let mut colors = std::collections::HashSet::new();
        for y in 0..c.h {
            for x in 0..c.w {
                let i = (y * c.w + x) * 4;
                if c.data[i + 3] == 0 {
                    continue;
                }
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                opaque += 1;
                colors.insert([c.data[i], c.data[i + 1], c.data[i + 2]]);
                let luma = 0.2126 * c.data[i] as f32
                    + 0.7152 * c.data[i + 1] as f32
                    + 0.0722 * c.data[i + 2] as f32;
                if luma < 35.0 {
                    near_black += 1;
                }
                if luma >= 90.0 {
                    bright += 1;
                }
            }
        }
        let bbox = if opaque == 0 {
            [0, 0, 0, 0]
        } else {
            [min_x, min_y, max_x, max_y]
        };
        (opaque, bbox, colors.len(), near_black, bright)
    }

    #[test]
    fn every_fauna_kind_is_readable_padded_and_not_a_dark_box() {
        let kinds = Species::ALL;
        let outline = [54, 42, 42, 255];
        for &sp in &kinds {
            let f0 = make_animal_sprite(sp, 0, outline);
            let f1 = make_animal_sprite(sp, 1, outline);
            assert!(
                canvas_diff(&f0, &f1) > 0,
                "{sp:?} has no visible two-frame animation"
            );
            for (frame, canvas) in [f0, f1].into_iter().enumerate() {
                assert_eq!((canvas.w, canvas.h), (18, 16));
                let (opaque, bbox, colors, near_black, bright) = sprite_stats(&canvas);
                assert!(
                    opaque >= 50,
                    "{sp:?}/{frame} is nearly empty ({opaque} px)"
                );
                // One transparent texel on every edge for clean NEAREST draws.
                assert!(bbox[0] >= 1, "{sp:?}/{frame} touches the left edge");
                assert!(bbox[1] >= 1, "{sp:?}/{frame} touches the top edge");
                assert!(
                    bbox[2] + 1 < canvas.w,
                    "{sp:?}/{frame} touches the right edge"
                );
                assert!(
                    bbox[3] + 1 < canvas.h,
                    "{sp:?}/{frame} touches the bottom edge"
                );
                assert!(
                    colors >= 5,
                    "{sp:?}/{frame} has only {colors} colours; silhouette lacks separation"
                );
                assert!(
                    near_black * 100 / opaque <= 10,
                    "{sp:?}/{frame} is a dark blob ({}% near-black)",
                    near_black * 100 / opaque
                );
                assert!(
                    bright * 100 / opaque >= 25,
                    "{sp:?}/{frame} lacks a lit rim ({}% bright)",
                    bright * 100 / opaque
                );
            }
        }
    }

    #[test]
    fn legacy_humanoid_frames_are_readable_and_budget_holds() {
        // The atlas budget must not grow just because the art became more
        // readable: wildlife textures are 7 species x 2 frames and the packed
        // humanoid sheet stays inside its fixed 51x16 grid.
        assert_eq!(HUMAN_SHEET_FRAMES, 499);
        assert!(HUMAN_SHEET_FRAMES <= HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS);
        assert!(BUILDING_VARIANT_FRAMES + BUILDING_OVERLAY_FRAMES <= BUILDING_SHEET_FRAMES);

        let outline = [54, 42, 42, 255];
        for tier in 0..5 {
            for &cult in &ALL_CULTURES {
                for frame in 0..2 {
                    let canvas = make_humanoid_sprite(tier, cult, frame, outline);
                    let (opaque, bbox, colors, near_black, bright) = sprite_stats(&canvas);
                    assert!(
                        opaque > 90,
                        "humanoid {tier}/{cult:?}/{frame} is empty ({opaque} px)"
                    );
                    assert!(bbox[0] >= 1 && bbox[1] >= 1);
                    assert!(bbox[2] + 1 < canvas.w && bbox[3] + 1 < canvas.h);
                    assert!(
                        colors >= 4,
                        "humanoid {tier}/{cult:?}/{frame} has no colour separation"
                    );
                    assert!(
                        near_black * 100 / opaque <= 10,
                        "humanoid {tier}/{cult:?}/{frame} is a dark blob"
                    );
                    assert!(
                        bright * 100 / opaque >= 25,
                        "humanoid {tier}/{cult:?}/{frame} lacks contrast"
                    );
                }
            }
        }
    }

    /// Transparent margin on each side, measured outside the opaque bbox.
    fn portrait_margins(c: &PixelCanvas) -> (usize, usize, usize, usize) {
        let (x0, y0, x1, y1) = c.content_bounds().expect("portrait canvas is empty");
        (x0, y0, c.w - 1 - x1, c.h - 1 - y1)
    }

    fn assert_centred_and_padded(c: &PixelCanvas, label: &str) {
        let (left, top, right, bottom) = portrait_margins(c);
        assert!(
            left >= 1 && top >= 1 && right >= 1 && bottom >= 1,
            "{label} touches a texture edge: {left}/{top}/{right}/{bottom}"
        );
        assert!(
            left.abs_diff(right) <= 1,
            "{label} is not horizontally centred: {left} px vs {right} px"
        );
        assert!(
            top.abs_diff(bottom) <= 1,
            "{label} is not vertically centred: {top} px vs {bottom} px"
        );
    }

    #[test]
    fn center_content_handles_signed_offsets_and_is_idempotent() {
        assert!(PixelCanvas::new(4, 4).content_bounds().is_none());

        let mut c = PixelCanvas::new(10, 8);
        assert!(c.center_content().is_none());

        // Bottom-heavy block: centring needs a negative (upward) offset.
        c.fill_rect(4, 5, 2, 2, [255, 255, 255, 255]);
        let (x0, y0, x1, y1) = c.center_content().expect("non-empty");
        assert_eq!((x0, y0, x1, y1), (4, 3, 5, 4));
        assert_eq!(y0, c.h - 1 - y1, "vertical margins must be even");
        assert_eq!(x0, c.w - 1 - x1, "horizontal margins must be even");

        // A second pass must not move already-centred content.
        let before = c.data.clone();
        c.center_content();
        assert_eq!(before, c.data);
    }

    /// Portraits are drawn 4-8x larger than world sprites, so every species
    /// and outfit must fill a predictable, centred box instead of hugging one
    /// corner. This also pins the atlas budgets so better art cannot silently
    /// grow the packed sheets.
    #[test]
    fn portrait_sprites_are_centred_padded_and_fill_their_cells() {
        let outline = [54, 42, 42, 255];
        let species_list = Species::ALL;
        for &sp in &species_list {
            let f0 = make_animal_sprite(sp, 0, outline);
            let f1 = make_animal_sprite(sp, 1, outline);
            assert!(
                canvas_diff(&f0, &f1) > 0,
                "{sp:?} portrait lost its two-frame animation"
            );
            for (frame, c) in [f0, f1].into_iter().enumerate() {
                assert_eq!((c.w, c.h), (18, 16), "{sp:?}/{frame} cell size changed");
                assert_centred_and_padded(&c, &format!("{sp:?}/{frame}"));
                let (x0, y0, x1, y1) = c.content_bounds().unwrap();
                // Guard against sparse art with huge transparent margins.
                assert!(
                    x1 - x0 + 1 >= 13 && y1 - y0 + 1 >= 9,
                    "{sp:?}/{frame} silhouette is too small for a portrait: {}x{}",
                    x1 - x0 + 1,
                    y1 - y0 + 1
                );
                let (opaque, _, colors, near_black, bright) = sprite_stats(&c);
                assert!(opaque >= 80, "{sp:?}/{frame} is nearly empty ({opaque} px)");
                assert!(
                    colors >= 8,
                    "{sp:?}/{frame} has only {colors} colours; needs portrait separation"
                );
                assert!(
                    near_black * 100 / opaque <= 10,
                    "{sp:?}/{frame} is a solid dark box ({}% near-black)",
                    near_black * 100 / opaque
                );
                assert!(
                    bright * 100 / opaque >= 25,
                    "{sp:?}/{frame} lacks a lit rim ({}% bright)",
                    bright * 100 / opaque
                );
            }
        }

        for tier in 0..5 {
            for &cult in &ALL_CULTURES {
                for frame in 0..2 {
                    let c = make_humanoid_sprite(tier, cult, frame, outline);
                    let label = format!("humanoid {tier}/{cult:?}/{frame}");
                    assert_eq!((c.w, c.h), (16, 22), "{label} cell size changed");
                    assert_centred_and_padded(&c, &label);
                    let (x0, y0, x1, y1) = c.content_bounds().unwrap();
                    assert!(
                        x1 - x0 + 1 >= 13 && y1 - y0 + 1 >= 18,
                        "{label} silhouette is too small for a portrait: {}x{}",
                        x1 - x0 + 1,
                        y1 - y0 + 1
                    );
                    let (opaque, _, colors, near_black, bright) = sprite_stats(&c);
                    assert!(opaque >= 120, "{label} is nearly empty ({opaque} px)");
                    assert!(colors >= 8, "{label} has only {colors} colours");
                    assert!(
                        near_black * 100 / opaque <= 10,
                        "{label} is a solid dark box"
                    );
                    assert!(
                        bright * 100 / opaque >= 25,
                        "{label} lacks portrait contrast"
                    );
                }
            }
        }

        // Atlas budgets and cell grids must not grow because of the art pass.
        assert_eq!(BUILDING_VARIANT_FRAMES, 1056);
        assert_eq!(OUTFIT_VARIANTS, 192);
        assert_eq!(HUMAN_SHEET_FRAMES, 499);
        assert_eq!((HUMAN_CELL_W, HUMAN_CELL_H), (20, 24));
        assert_eq!((HUMAN_SHEET_COLS, HUMAN_SHEET_ROWS), (51, 16));
        assert_eq!(BUILDING_CELL, 32);
    }

    fn outfit_pixel_signature(canvas: &PixelCanvas) -> u64 {
        // FNV-1a over RGBA, including dimensions so the two walk frames cannot
        // collapse into one signature.
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        hash ^= canvas.w as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        hash ^= canvas.h as u64;
        for &b in &canvas.data {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash
    }

    #[test]
    fn outfit_catalog_has_100_distinct_outfits_and_deterministic_selection() {
        use std::collections::HashSet;
        let eras = [
            TechEra::StoneAndFire,
            TechEra::Agriculture,
            TechEra::Metallurgy,
            TechEra::Engineering,
        ];
        let roles = [
            CitizenRole::Forager,
            CitizenRole::Builder,
            CitizenRole::Scholar,
            CitizenRole::Healer,
        ];

        let mut indices = HashSet::new();
        let mut signatures = HashSet::new();
        let mut descriptors = HashSet::new();
        let mut garments = HashSet::new();
        for era in eras {
            for &cult in &ALL_CULTURES {
                for role in roles {
                    for &wealth in &WealthTier::ALL {
                        let a = select_outfit(era, cult, role, wealth);
                        let b = select_outfit(era, cult, role, wealth);
                        assert_eq!(a, b, "outfit selection must be deterministic");
                        assert!(indices.insert(a.index), "duplicate outfit index");
                        assert_eq!(
                            a.index,
                            outfit_index(era, cult, role, wealth),
                            "outfit index must match the public selector"
                        );
                        assert_eq!(
                            a.index,
                            humanoid_body_index(
                                era_visual_tier(era),
                                cult,
                                role,
                                wealth,
                                0
                            ) / 2,
                            "outfit index must match the packed body cell"
                        );
                        descriptors.insert(a.descriptor());
                        garments.insert(a.garment);

                        for frame in 0..2 {
                            let canvas = make_humanoid_body_layer(
                                era_visual_tier(era),
                                cult,
                                role,
                                wealth,
                                frame,
                                [0; 4],
                            );
                            signatures.insert(outfit_pixel_signature(&canvas));
                        }
                    }
                }
            }
        }

        assert_eq!(indices.len(), OUTFIT_VARIANTS);
        println!(
            "outfits: {} recipes, {} unique sprites, {} descriptors",
            indices.len(),
            signatures.len(),
            descriptors.len()
        );
        assert!(
            signatures.len() >= 100,
            "expected >=100 distinct outfit sprites, got {}",
            signatures.len()
        );
        assert!(
            descriptors.len() >= 100,
            "expected >=100 distinct outfit descriptors, got {}",
            descriptors.len()
        );
        assert_eq!(garments.len(), 5, "all garment silhouette families used");
    }

    #[test]
    fn every_outfit_silhouette_is_nonempty_padded_and_not_a_white_box() {
        let eras = [
            TechEra::StoneAndFire,
            TechEra::Agriculture,
            TechEra::Metallurgy,
            TechEra::Engineering,
        ];
        let roles = [
            CitizenRole::Forager,
            CitizenRole::Builder,
            CitizenRole::Scholar,
            CitizenRole::Healer,
        ];
        let mut checked = 0usize;
        for era in eras {
            for &cult in &ALL_CULTURES {
                for role in roles {
                    for &wealth in &WealthTier::ALL {
                        for frame in 0..2 {
                            let canvas = make_humanoid_body_layer(
                                era_visual_tier(era),
                                cult,
                                role,
                                wealth,
                                frame,
                                [18, 16, 22, 255],
                            );
                            let mut min_x = usize::MAX;
                            let mut min_y = usize::MAX;
                            let mut max_x = 0usize;
                            let mut max_y = 0usize;
                            let mut opaque = 0usize;
                            let mut near_white = 0usize;
                            for y in 0..canvas.h {
                                for x in 0..canvas.w {
                                    let i = (y * canvas.w + x) * 4;
                                    if canvas.data[i + 3] == 0 {
                                        continue;
                                    }
                                    min_x = min_x.min(x);
                                    min_y = min_y.min(y);
                                    max_x = max_x.max(x);
                                    max_y = max_y.max(y);
                                    opaque += 1;
                                    if canvas.data[i] > 245
                                        && canvas.data[i + 1] > 245
                                        && canvas.data[i + 2] > 245
                                    {
                                        near_white += 1;
                                    }
                                }
                            }
                            assert!(
                                opaque > 70,
                                "empty outfit {era:?}/{cult:?}/{role:?}/{wealth:?}/{frame}"
                            );
                            // The authoring canvas may use its full extent (a
                            // cape can outline at x=0), but it must never be
                            // degenerate. The packed-cell test below proves the
                            // 2px/1px sheet margin stays transparent.
                            assert!(max_x > min_x && max_y > min_y);
                            assert!(max_x < canvas.w && max_y < canvas.h);
                            // The feet intentionally reach the last canvas row.
                            assert!(max_y >= canvas.h - 2, "outfit has no feet");
                            assert!(
                                near_white < 40,
                                "outfit layer is a white box {era:?}/{cult:?}/{role:?}/{wealth:?}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, OUTFIT_VARIANTS * 2);
    }

    #[test]
    fn packed_sheet_cells_never_bleed_into_neighbours() {
        // UV rects must stay strictly inside their own cell even after the
        // extra quarter-texel guard band is applied.
        let width = HUMAN_SHEET_COLS * HUMAN_CELL_W;
        let height = HUMAN_SHEET_ROWS * HUMAN_CELL_H;
        for index in 0..HUMAN_SHEET_FRAMES {
            let uv = packed_frame_uv(
                HUMAN_SHEET_COLS,
                HUMAN_SHEET_ROWS,
                HUMAN_CELL_W,
                HUMAN_CELL_H,
                index,
            );
            let min_x = uv.min.x * width as f32;
            let min_y = uv.min.y * height as f32;
            let max_x = uv.max.x * width as f32;
            let max_y = uv.max.y * height as f32;
            let cell_x0 = ((index % HUMAN_SHEET_COLS) * HUMAN_CELL_W) as f32;
            let cell_y0 = ((index / HUMAN_SHEET_COLS) * HUMAN_CELL_H) as f32;
            assert!(min_x >= cell_x0);
            assert!(max_x <= cell_x0 + HUMAN_CELL_W as f32);
            assert!(min_y >= cell_y0);
            assert!(max_y <= cell_y0 + HUMAN_CELL_H as f32);
        }
    }

    #[test]
    fn every_building_combo_has_art_and_materials_differ() {
        for &kind in &ALL_BUILDING_KINDS {
            for &material in &BuildingMaterial::ALL {
                for &cult in &ALL_CULTURES {
                    for &wealth in &WealthTier::ALL {
                        let canvas = make_building_variant(kind, material, cult, wealth, [0; 4]);
                        assert!(
                            canvas.opaque_count() > 40,
                            "{kind:?}/{material:?}/{cult:?}/{wealth:?} produced an empty sprite"
                        );
                    }
                }
            }
        }
        let thatch = make_building_variant(
            BuildingKind::House,
            BuildingMaterial::Thatch,
            CultureStyle::Timberland,
            WealthTier::Humble,
            [0; 4],
        );
        let glass = make_building_variant(
            BuildingKind::House,
            BuildingMaterial::SteelGlass,
            CultureStyle::Timberland,
            WealthTier::Wealthy,
            [0; 4],
        );
        assert!(
            canvas_diff(&thatch, &glass) > 80,
            "material variants should change a substantial number of pixels"
        );
    }

    #[test]
    fn industrial_archetypes_cover_matrix_and_are_unique() {
        let mut seen = [false; 5];
        for &material in &BuildingMaterial::ALL {
            for &wealth in &WealthTier::ALL {
                let arch = IndustrialArchetype::for_variant(material, wealth);
                seen[arch.index()] = true;
            }
        }
        let eras = [
            TechEra::StoneAndFire,
            TechEra::Agriculture,
            TechEra::Medicine,
            TechEra::Metallurgy,
            TechEra::WritingAndSchools,
            TechEra::Engineering,
            TechEra::Computing,
            TechEra::Aerospace,
        ];
        for era in eras {
            for &wealth in &WealthTier::ALL {
                let material = BuildingMaterial::for_building(BuildingKind::Workshop, era, wealth);
                seen[IndustrialArchetype::for_variant(material, wealth).index()] = true;
            }
        }
        assert!(
            seen.iter().all(|v| *v),
            "some industrial silhouettes never appear: {seen:?}"
        );

        let pal = building_palette(
            BuildingMaterial::Concrete,
            CultureStyle::Highland,
            WealthTier::Wealthy,
        );
        let mut canvases = Vec::new();
        for arch in IndustrialArchetype::ALL {
            let mut c = PixelCanvas::new(28, 28);
            draw_industrial_archetype(&mut c, arch, &pal, WealthTier::Wealthy, 99);
            assert!(
                c.opaque_count() > 120,
                "{} is too sparse: {} px",
                arch.label(),
                c.opaque_count()
            );
            canvases.push((arch, c));
        }
        for i in 0..canvases.len() {
            for j in i + 1..canvases.len() {
                let diff = canvas_diff(&canvases[i].1, &canvases[j].1);
                assert!(
                    diff > 120,
                    "{} and {} are too similar: {diff} px",
                    canvases[i].0.label(),
                    canvases[j].0.label()
                );
            }
        }
    }

    #[test]
    fn farm_archetypes_cover_matrix_keep_crops_and_are_unique() {
        let mut seen = [false; 5];
        for &material in &BuildingMaterial::ALL {
            for &wealth in &WealthTier::ALL {
                let arch = FarmArchetype::for_variant(material, wealth);
                seen[arch.index()] = true;
            }
        }
        let eras = [
            TechEra::StoneAndFire,
            TechEra::Agriculture,
            TechEra::Medicine,
            TechEra::Metallurgy,
            TechEra::WritingAndSchools,
            TechEra::Engineering,
            TechEra::Computing,
            TechEra::Aerospace,
        ];
        for era in eras {
            for &wealth in &WealthTier::ALL {
                let material = BuildingMaterial::for_building(BuildingKind::FarmPlot, era, wealth);
                seen[FarmArchetype::for_variant(material, wealth).index()] = true;
            }
        }
        assert!(
            seen.iter().all(|v| *v),
            "some farm silhouettes never appear: {seen:?}"
        );

        let pal = building_palette(
            BuildingMaterial::Timber,
            CultureStyle::Verdant,
            WealthTier::Comfortable,
        );
        let mut canvases = Vec::new();
        for arch in FarmArchetype::ALL {
            let mut c = PixelCanvas::new(28, 28);
            draw_farm_archetype(
                &mut c,
                arch,
                &pal,
                BuildingMaterial::Timber,
                WealthTier::Comfortable,
                41,
            );
            let green = c
                .data
                .chunks_exact(4)
                .filter(|p| {
                    p[3] > 0 && p[1] as i32 > p[0] as i32 + 12 && p[1] > 70 && p[1] > p[2]
                })
                .count();
            assert!(
                green > 24,
                "{} hides its crop rows ({green} green px)",
                arch.label()
            );
            canvases.push((arch, c));
        }
        for i in 0..canvases.len() {
            for j in i + 1..canvases.len() {
                let diff = canvas_diff(&canvases[i].1, &canvases[j].1);
                assert!(
                    diff > 100,
                    "{} and {} are too similar: {diff} px",
                    canvases[i].0.label(),
                    canvases[j].0.label()
                );
            }
        }
    }

    #[test]
    fn building_pixel_budgets_stay_bounded() {
        let mut widest = 0usize;
        for &kind in &ALL_BUILDING_KINDS {
            for &material in &BuildingMaterial::ALL {
                for &cult in &ALL_CULTURES {
                    for &wealth in &WealthTier::ALL {
                        let c = make_building_variant(kind, material, cult, wealth, [0; 4]);
                        let px = c.opaque_count();
                        widest = widest.max(px);
                        assert!(
                            px > 40 && px < 720,
                            "{kind:?}/{material:?}/{cult:?}/{wealth:?} uses {px} px"
                        );
                        assert_eq!((c.w, c.h), (28, 28));
                    }
                }
            }
        }
        assert!(widest < 720, "a building sprite filled the whole cell");
    }

    #[test]
    fn every_building_kind_silhouette_is_distinct() {
        for &material in &BuildingMaterial::ALL {
            for &cult in &ALL_CULTURES {
                for &wealth in &WealthTier::ALL {
                    let canvases: Vec<_> = ALL_BUILDING_KINDS
                        .iter()
                        .map(|&kind| {
                            make_building_variant(kind, material, cult, wealth, [0; 4])
                        })
                        .collect();
                    for i in 0..canvases.len() {
                        for j in i + 1..canvases.len() {
                            let diff = canvas_diff(&canvases[i], &canvases[j]);
                            assert!(
                                diff > 64,
                                "{:?} and {:?} collapse at {material:?}/{cult:?}/{wealth:?}: {diff} px",
                                ALL_BUILDING_KINDS[i],
                                ALL_BUILDING_KINDS[j]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn primitive_eras_never_select_modern_frames() {
        // Cyan glass / sky reflections are the clearest visual marker of a
        // modern sheet frame. Primitive palettes deliberately have none.
        fn has_modern_glazing(c: &PixelCanvas) -> bool {
            c.data.chunks_exact(4).any(|p| {
                p[3] > 0 && p[2] > 170 && p[1] > 150 && p[2] > p[0].saturating_add(60)
            })
        }

        for &kind in &ALL_BUILDING_KINDS {
            for &era in &[TechEra::StoneAndFire, TechEra::Agriculture] {
                for &cult in &ALL_CULTURES {
                    for &wealth in &WealthTier::ALL {
                        let material = BuildingMaterial::for_building(kind, era, wealth);
                        assert!(
                            material.is_primitive(),
                            "{kind:?} at {era:?}/{wealth:?} escaped to {material:?}"
                        );
                        assert!(!material.has_glazing());
                        assert!(!material.has_chimney());
                        assert!(!material.has_industrial_roof());
                        let c = make_building_variant(kind, material, cult, wealth, [0; 4]);
                        assert!(
                            !has_modern_glazing(&c),
                            "{kind:?} at {era:?}/{cult:?}/{wealth:?} leaked modern glazing"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn primitive_shelters_are_distinct_and_atlas_budget_holds() {
        // Conservative atlas growth: two primitive families add 264 cells, so
        // the sheet grows from 32x32 to 32x36. Keep 84 cells of headroom.
        assert!(BUILDING_VARIANT_FRAMES + BUILDING_OVERLAY_FRAMES <= BUILDING_SHEET_FRAMES);
        assert_eq!(
            BUILDING_SHEET_FRAMES,
            BUILDING_SHEET_COLS * BUILDING_SHEET_ROWS
        );
        assert!(BUILDING_SHEET_FRAMES - BUILDING_VARIANT_FRAMES >= BUILDING_OVERLAY_FRAMES);
        assert!(BUILDING_SHEET_FRAMES - (BUILDING_VARIANT_FRAMES + BUILDING_OVERLAY_FRAMES) >= 64);

        for &material in &[BuildingMaterial::Hide, BuildingMaterial::Wattle] {
            for &cult in &ALL_CULTURES {
                for &wealth in &WealthTier::ALL {
                    let canvases: Vec<_> = ALL_BUILDING_KINDS
                        .iter()
                        .map(|&kind| make_building_variant(kind, material, cult, wealth, [0; 4]))
                        .collect();
                    for (i, c) in canvases.iter().enumerate() {
                        let px = c.opaque_count();
                        assert!(
                            px > 40 && px < 720,
                            "{:?}/{material:?}/{cult:?}/{wealth:?} uses {px} px",
                            ALL_BUILDING_KINDS[i]
                        );
                    }
                    for i in 0..canvases.len() {
                        for j in i + 1..canvases.len() {
                            let diff = canvas_diff(&canvases[i], &canvases[j]);
                            assert!(
                                diff > 64,
                                "{:?} and {:?} collapse at {material:?}/{cult:?}/{wealth:?}: {diff} px",
                                ALL_BUILDING_KINDS[i],
                                ALL_BUILDING_KINDS[j]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn building_frame_mapping_is_unique_and_stable() {
        let mut seen = [false; BUILDING_SHEET_FRAMES];
        for &kind in &ALL_BUILDING_KINDS {
            for &material in &BuildingMaterial::ALL {
                for &cult in &ALL_CULTURES {
                    for &wealth in &WealthTier::ALL {
                        let idx = building_frame_index(kind, material, cult, wealth);
                        assert!(idx < BUILDING_OVERLAY_BASE);
                        assert!(!seen[idx], "duplicate building frame index {idx}");
                        seen[idx] = true;
                    }
                }
            }
        }
        assert_eq!(seen.iter().filter(|v| **v).count(), BUILDING_VARIANT_FRAMES);
        for &overlay in &BuildingOverlay::ALL {
            let idx = BUILDING_OVERLAY_BASE + overlay.index();
            assert!(idx < BUILDING_SHEET_FRAMES);
        }
    }

    #[test]
    fn construction_stage_progress_thresholds() {
        use BuildingStage::*;
        assert_eq!(BuildingStage::from_progress(0.0), Plot);
        assert_eq!(BuildingStage::from_progress(0.079), Plot);
        assert_eq!(BuildingStage::from_progress(0.08), Foundation);
        assert_eq!(BuildingStage::from_progress(0.249), Foundation);
        assert_eq!(BuildingStage::from_progress(0.25), Frame);
        assert_eq!(BuildingStage::from_progress(0.499), Frame);
        assert_eq!(BuildingStage::from_progress(0.50), Walls);
        assert_eq!(BuildingStage::from_progress(0.749), Walls);
        assert_eq!(BuildingStage::from_progress(0.75), Roof);
        assert_eq!(BuildingStage::from_progress(0.949), Roof);
        assert_eq!(BuildingStage::from_progress(0.95), Complete);
        assert_eq!(BuildingStage::from_progress(1.0), Complete);
        // Out-of-range and non-finite progress is handled without panicking.
        assert_eq!(BuildingStage::from_progress(-1.0), Plot);
        assert_eq!(BuildingStage::from_progress(f32::NEG_INFINITY), Plot);
        assert_eq!(BuildingStage::from_progress(2.0), Complete);
        assert_eq!(BuildingStage::from_progress(f32::INFINITY), Complete);
        assert_eq!(BuildingStage::from_progress(f32::NAN), Plot);

        // Progress can only move a building forward, never back a stage.
        let mut prev = BuildingStage::Plot.index();
        for i in 0..=1000 {
            let idx = BuildingStage::from_progress(i as f32 / 1000.0).index();
            assert!(idx >= prev, "stage regressed at {i}/1000");
            prev = idx;
        }
        assert_eq!(prev, BuildingStage::Complete.index());
    }

    #[test]
    fn construction_stage_budget_and_mapping() {
        assert_eq!(CONSTRUCTION_STAGES, BuildingStage::ART_STAGES);
        assert_eq!(CONSTRUCTION_STAGE_FRAMES, 160);
        assert_eq!(
            CONSTRUCTION_SHEET_FRAMES,
            CONSTRUCTION_SHEET_COLS * CONSTRUCTION_SHEET_ROWS
        );
        assert!(CONSTRUCTION_STAGE_FRAMES <= CONSTRUCTION_SHEET_FRAMES);
        assert!(
            CONSTRUCTION_SHEET_FRAMES - CONSTRUCTION_STAGE_FRAMES >= 16,
            "stage sheet lost its headroom"
        );

        // Stage art must not consume a single cell of the finished-building
        // sheet: the existing 84-cell headroom stays intact.
        assert_eq!(BUILDING_VARIANT_FRAMES, 1056);
        assert_eq!(BUILDING_VARIANT_FRAMES + BUILDING_OVERLAY_FRAMES, 1068);
        assert!(BUILDING_SHEET_FRAMES - (BUILDING_VARIANT_FRAMES + BUILDING_OVERLAY_FRAMES) >= 64);

        let mut seen = [false; CONSTRUCTION_SHEET_FRAMES];
        for stage in [
            BuildingStage::Plot,
            BuildingStage::Foundation,
            BuildingStage::Frame,
            BuildingStage::Walls,
            BuildingStage::Roof,
        ] {
            for &material in &BuildingMaterial::ALL {
                for &cult in &ALL_CULTURES {
                    let idx = construction_frame_index(stage, material, cult);
                    assert!(idx < CONSTRUCTION_SHEET_FRAMES);
                    assert!(!seen[idx], "duplicate construction frame index {idx}");
                    seen[idx] = true;
                }
            }
        }
        assert_eq!(
            seen.iter().filter(|v| **v).count(),
            CONSTRUCTION_STAGE_FRAMES
        );
        // Stable layout: stage-major, then material, then culture.
        assert_eq!(
            construction_frame_index(BuildingStage::Plot, BuildingMaterial::Hide, ALL_CULTURES[0]),
            0
        );
        assert_eq!(
            construction_frame_index(
                BuildingStage::Roof,
                BuildingMaterial::SteelGlass,
                ALL_CULTURES[3]
            ),
            CONSTRUCTION_STAGE_FRAMES - 1
        );
    }

    #[test]
    fn construction_stage_art_is_readable_and_distinct() {
        let stages = [
            BuildingStage::Plot,
            BuildingStage::Foundation,
            BuildingStage::Frame,
            BuildingStage::Walls,
            BuildingStage::Roof,
        ];
        for &material in &BuildingMaterial::ALL {
            for &cult in &ALL_CULTURES {
                let canvases: Vec<PixelCanvas> = stages
                    .iter()
                    .map(|&stage| make_construction_stage(stage, material, cult, [0; 4]))
                    .collect();
                for (stage, c) in stages.iter().zip(canvases.iter()) {
                    let (opaque, bbox, colors, _, _) = sprite_stats(c);
                    assert!(
                        opaque > 60,
                        "{stage:?}/{material:?}/{cult:?} is nearly empty: {opaque} px"
                    );
                    assert!(
                        colors >= 5,
                        "{stage:?}/{material:?}/{cult:?} is flat: {colors} colours"
                    );
                    // Keep the frame inside the 32x32 cell and on the same
                    // bottom baseline as the finished building art.
                    assert!(bbox[2] <= 27 && bbox[3] <= 27, "{stage:?} overflows its cell");
                    assert!(bbox[3] >= 20, "{stage:?} floats above the footprint");
                }
                for i in 0..canvases.len() - 1 {
                    let diff = canvas_diff(&canvases[i], &canvases[i + 1]);
                    assert!(
                        diff > 200,
                        "{:?} -> {:?} barely changes at {material:?}/{cult:?}: {diff}",
                        stages[i],
                        stages[i + 1]
                    );
                }
                // The roof stage must still read as unfinished next to the
                // finished building frame it hands over to.
                let finished = make_building_variant(
                    BuildingKind::House,
                    material,
                    cult,
                    WealthTier::Comfortable,
                    [0; 4],
                );
                let diff = canvas_diff(&canvases[4], &finished);
                assert!(
                    diff > 200,
                    "Roof and Complete collapse at {material:?}/{cult:?}: {diff}"
                );
            }
        }
    }

    #[test]
    fn humanoid_layers_are_nonempty_and_role_varied() {
        for tier in 0..4 {
            for &cult in &ALL_CULTURES {
                for role in [
                    CitizenRole::Forager,
                    CitizenRole::Builder,
                    CitizenRole::Scholar,
                    CitizenRole::Healer,
                ] {
                    for &wealth in &WealthTier::ALL {
                        let body = make_humanoid_body_layer(tier, cult, role, wealth, 0, [0; 4]);
                        assert!(
                            body.opaque_count() > 60,
                            "empty body layer {tier}/{cult:?}/{role:?}/{wealth:?}"
                        );
                    }
                }
            }
        }
        for style in 0..HUMAN_HEAD_FRAMES {
            assert!(make_humanoid_head_layer(style, [0; 4]).opaque_count() > 20);
        }
        for style in 0..HUMAN_HAIR_FRAMES {
            assert!(make_humanoid_hair_layer(style).opaque_count() > 3);
        }
        for tier in 0..4 {
            for role in [
                CitizenRole::Forager,
                CitizenRole::Builder,
                CitizenRole::Scholar,
                CitizenRole::Healer,
            ] {
                for has_tool in [false, true] {
                    assert!(
                        make_humanoid_tool_layer(tier, role, has_tool, 0, [0; 4]).opaque_count()
                            > 3
                    );
                }
            }
        }
        for hat in 0..HUMAN_HAT_FRAMES {
            assert!(make_humanoid_hat_layer(hat, [0; 4]).opaque_count() > 6);
        }
        for stage in AgeStage::ALL {
            assert!(
                make_humanoid_age_layer(stage, [0; 4]).opaque_count() > 8,
                "age overlay {stage:?} is too sparse"
            );
        }
        for season in Season::ALL {
            for climate in ClimateBand::ALL {
                assert!(
                    make_humanoid_garment_layer(season, climate, [0; 4]).opaque_count() > 12,
                    "garment {season:?}/{climate:?} is too sparse"
                );
            }
        }
        for overlay in DisasterOverlay::ACTIVE {
            assert!(
                make_humanoid_disaster_layer(overlay, [0; 4]).opaque_count() > 6,
                "disaster overlay {overlay:?} is too sparse"
            );
        }
        let forager = make_humanoid_body_layer(
            2,
            CultureStyle::Timberland,
            CitizenRole::Forager,
            WealthTier::Comfortable,
            0,
            [0; 4],
        );
        let scholar = make_humanoid_body_layer(
            2,
            CultureStyle::Timberland,
            CitizenRole::Scholar,
            WealthTier::Comfortable,
            0,
            [0; 4],
        );
        assert!(canvas_diff(&forager, &scholar) > 30);
    }

    fn sheet_cell_pixel(
        data: &[u8],
        sheet_w: usize,
        cols: usize,
        cell_w: usize,
        cell_h: usize,
        index: usize,
        x: usize,
        y: usize,
    ) -> [u8; 4] {
        let cx = (index % cols) * cell_w;
        let cy = (index / cols) * cell_h;
        let i = ((cy + y) * sheet_w + cx + x) * 4;
        [data[i], data[i + 1], data[i + 2], data[i + 3]]
    }

    fn sheet_cell_bbox(
        data: &[u8],
        sheet_w: usize,
        index: usize,
        cell_w: usize,
        cell_h: usize,
    ) -> Option<[usize; 4]> {
        let mut bbox = [usize::MAX, usize::MAX, 0, 0];
        for y in 0..cell_h {
            for x in 0..cell_w {
                let p =
                    sheet_cell_pixel(data, sheet_w, HUMAN_SHEET_COLS, cell_w, cell_h, index, x, y);
                if p[3] > 0 {
                    bbox[0] = bbox[0].min(x);
                    bbox[1] = bbox[1].min(y);
                    bbox[2] = bbox[2].max(x);
                    bbox[3] = bbox[3].max(y);
                }
            }
        }
        (bbox[0] != usize::MAX).then_some(bbox)
    }

    fn assert_packed_cell_matches(
        data: &[u8],
        sheet_w: usize,
        index: usize,
        canvas: &PixelCanvas,
        cell_w: usize,
        cell_h: usize,
    ) {
        let cx = (index % HUMAN_SHEET_COLS) * cell_w;
        let cy = (index / HUMAN_SHEET_COLS) * cell_h;
        let ox = cx + (cell_w.saturating_sub(canvas.w)) / 2;
        let oy = cy + (cell_h.saturating_sub(canvas.h)) / 2;
        for y in 0..canvas.h {
            for x in 0..canvas.w {
                let di = ((oy + y) * sheet_w + ox + x) * 4;
                let si = (y * canvas.w + x) * 4;
                assert_eq!(
                    &data[di..di + 4],
                    &canvas.data[si..si + 4],
                    "packed frame {index} diverges from its source canvas at {x},{y}"
                );
            }
        }
    }

    fn blend_packed_layer(
        cell: &mut [[u8; 4]; HUMAN_CELL_W * HUMAN_CELL_H],
        data: &[u8],
        sheet_w: usize,
        index: usize,
        tint: [u8; 3],
    ) {
        for y in 0..HUMAN_CELL_H {
            for x in 0..HUMAN_CELL_W {
                let src = sheet_cell_pixel(
                    data,
                    sheet_w,
                    HUMAN_SHEET_COLS,
                    HUMAN_CELL_W,
                    HUMAN_CELL_H,
                    index,
                    x,
                    y,
                );
                let sa = src[3] as u32;
                if sa == 0 {
                    continue;
                }
                let dst = &mut cell[y * HUMAN_CELL_W + x];
                let da = dst[3] as u32;
                let out_a = sa + da * (255 - sa) / 255;
                if out_a == 0 {
                    continue;
                }
                for k in 0..3 {
                    let s = (src[k] as u32 * tint[k] as u32 / 255) as u32;
                    let d = dst[k] as u32;
                    dst[k] = ((s * sa + d * da * (255 - sa) / 255) / out_a) as u8;
                }
                dst[3] = out_a as u8;
            }
        }
    }

    #[test]
    fn packed_frame_uv_covers_one_cell_not_the_whole_sheet() {
        let width = HUMAN_SHEET_COLS * HUMAN_CELL_W;
        let height = HUMAN_SHEET_ROWS * HUMAN_CELL_H;
        for index in 0..HUMAN_SHEET_FRAMES {
            let uv = packed_frame_uv(
                HUMAN_SHEET_COLS,
                HUMAN_SHEET_ROWS,
                HUMAN_CELL_W,
                HUMAN_CELL_H,
                index,
            );
            let expected_col = index % HUMAN_SHEET_COLS;
            let expected_row = index / HUMAN_SHEET_COLS;
            let px_min_x = uv.min.x * width as f32;
            let px_min_y = uv.min.y * height as f32;
            let px_w = uv.width() * width as f32;
            let px_h = uv.height() * height as f32;
            assert!(
                (px_min_x - ((expected_col * HUMAN_CELL_W) as f32 + 0.25)).abs() < 0.05,
                "frame {index} samples the wrong column"
            );
            assert!(
                (px_min_y - ((expected_row * HUMAN_CELL_H) as f32 + 0.25)).abs() < 0.05,
                "frame {index} samples the wrong row"
            );
            assert!((px_w - (HUMAN_CELL_W as f32 - 0.5)).abs() < 0.05);
            assert!((px_h - (HUMAN_CELL_H as f32 - 0.5)).abs() < 0.05);
            assert!(uv.min.x >= 0.0 && uv.max.x <= 1.0);
            assert!(uv.min.y >= 0.0 && uv.max.y <= 1.0);
        }
    }

    #[test]
    fn packed_humanoid_frames_match_source_canvases() {
        let outline = [18, 16, 22, 255];
        let (data, width, height) = build_humanoid_part_data(outline);
        assert_eq!(width, HUMAN_SHEET_COLS * HUMAN_CELL_W);
        assert_eq!(height, HUMAN_SHEET_ROWS * HUMAN_CELL_H);

        for tier in 0..4 {
            for &cult in &ALL_CULTURES {
                for role in [
                    CitizenRole::Forager,
                    CitizenRole::Builder,
                    CitizenRole::Scholar,
                    CitizenRole::Healer,
                ] {
                    for &wealth in &WealthTier::ALL {
                        for frame in 0..2 {
                            let index = humanoid_body_index(tier, cult, role, wealth, frame);
                            let canvas =
                                make_humanoid_body_layer(tier, cult, role, wealth, frame, outline);
                            assert_packed_cell_matches(
                                &data,
                                width,
                                index,
                                &canvas,
                                HUMAN_CELL_W,
                                HUMAN_CELL_H,
                            );
                        }
                    }
                }
            }
        }
        for style in 0..HUMAN_HEAD_FRAMES {
            assert_packed_cell_matches(
                &data,
                width,
                HUMAN_HEAD_BASE + style,
                &make_humanoid_head_layer(style, outline),
                HUMAN_CELL_W,
                HUMAN_CELL_H,
            );
        }
        for style in 0..HUMAN_HAIR_FRAMES {
            assert_packed_cell_matches(
                &data,
                width,
                HUMAN_HAIR_BASE + style,
                &make_humanoid_hair_layer(style),
                HUMAN_CELL_W,
                HUMAN_CELL_H,
            );
        }
        for tier in 0..4 {
            for role in [
                CitizenRole::Forager,
                CitizenRole::Builder,
                CitizenRole::Scholar,
                CitizenRole::Healer,
            ] {
                for has_tool in [false, true] {
                    for frame in 0..2 {
                        let index =
                            HUMAN_TOOL_BASE + humanoid_tool_index(tier, role, has_tool, frame);
                        assert_packed_cell_matches(
                            &data,
                            width,
                            index,
                            &make_humanoid_tool_layer(tier, role, has_tool, frame, outline),
                            HUMAN_CELL_W,
                            HUMAN_CELL_H,
                        );
                    }
                }
            }
        }
        for hat in 0..HUMAN_HAT_FRAMES {
            assert_packed_cell_matches(
                &data,
                width,
                HUMAN_HAT_BASE + hat,
                &make_humanoid_hat_layer(hat, outline),
                HUMAN_CELL_W,
                HUMAN_CELL_H,
            );
        }
        for stage in AgeStage::ALL {
            assert_packed_cell_matches(
                &data,
                width,
                HUMAN_AGE_BASE + stage.index(),
                &make_humanoid_age_layer(stage, outline),
                HUMAN_CELL_W,
                HUMAN_CELL_H,
            );
        }
        for season in Season::ALL {
            for climate in ClimateBand::ALL {
                assert_packed_cell_matches(
                    &data,
                    width,
                    HUMAN_GARMENT_BASE + humanoid_garment_index(climate, season),
                    &make_humanoid_garment_layer(season, climate, outline),
                    HUMAN_CELL_W,
                    HUMAN_CELL_H,
                );
            }
        }
        for overlay in DisasterOverlay::ACTIVE {
            assert_packed_cell_matches(
                &data,
                width,
                HUMAN_DISASTER_BASE + overlay.atlas_index().unwrap(),
                &make_humanoid_disaster_layer(overlay, outline),
                HUMAN_CELL_W,
                HUMAN_CELL_H,
            );
        }

        // Unused tail cells must stay empty, otherwise frame() can silently
        // sample unrelated art.
        for index in HUMAN_SHEET_FRAMES..HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS {
            assert!(sheet_cell_bbox(&data, width, index, HUMAN_CELL_W, HUMAN_CELL_H).is_none());
        }
    }

    #[test]
    fn packed_humanoid_silhouettes_have_padding_and_are_not_white_boxes() {
        let outline = [18, 16, 22, 255];
        let (data, width, _height) = build_humanoid_part_data(outline);
        let frames = HUMAN_SHEET_FRAMES;
        for index in 0..frames {
            let bbox = sheet_cell_bbox(&data, width, index, HUMAN_CELL_W, HUMAN_CELL_H)
                .unwrap_or_else(|| panic!("frame {index} is empty in the packed sheet"));
            // One transparent texel of padding on every side stops NEAREST
            // sampling from bleeding a neighbouring layer into the sprite.
            assert!(bbox[0] >= 1, "frame {index} touches the left cell edge");
            assert!(bbox[1] >= 1, "frame {index} touches the top cell edge");
            assert!(
                bbox[2] + 1 < HUMAN_CELL_W,
                "frame {index} touches the right cell edge"
            );
            assert!(
                bbox[3] + 1 < HUMAN_CELL_H,
                "frame {index} touches the bottom cell edge"
            );
        }

        let skins = [
            [218, 174, 140],
            [238, 204, 182],
            [182, 126, 86],
            [204, 152, 114],
        ];
        let hair_cols = [[74, 46, 30], [135, 92, 52], [34, 24, 20]];
        let mut checked = 0usize;
        for tier in 0..4 {
            for (ci, &cult) in ALL_CULTURES.iter().enumerate() {
                for role in [
                    CitizenRole::Forager,
                    CitizenRole::Builder,
                    CitizenRole::Scholar,
                    CitizenRole::Healer,
                ] {
                    for &wealth in &WealthTier::ALL {
                        for frame in 0..2 {
                            for head_style in 0..HUMAN_HEAD_FRAMES {
                                let body_idx = humanoid_body_index(tier, cult, role, wealth, frame);
                                let body_bbox = sheet_cell_bbox(
                                    &data,
                                    width,
                                    body_idx,
                                    HUMAN_CELL_W,
                                    HUMAN_CELL_H,
                                )
                                .unwrap();
                                let head_idx = HUMAN_HEAD_BASE + head_style;
                                let head_bbox = sheet_cell_bbox(
                                    &data,
                                    width,
                                    head_idx,
                                    HUMAN_CELL_W,
                                    HUMAN_CELL_H,
                                )
                                .unwrap();

                                // Head sits on the body's neck, horizontally
                                // centred over the torso.
                                assert!(
                                    head_bbox[3] <= body_bbox[1] + 2,
                                    "head floats below the neck ({head_bbox:?} vs {body_bbox:?})"
                                );
                                let body_cx = (body_bbox[0] + body_bbox[2]) / 2;
                                let head_cx = (head_bbox[0] + head_bbox[2]) / 2;
                                assert!(
                                    body_cx.abs_diff(head_cx) <= 2,
                                    "head is not centred over the body"
                                );

                                let mut cell = [[0u8; 4]; HUMAN_CELL_W * HUMAN_CELL_H];
                                blend_packed_layer(
                                    &mut cell,
                                    &data,
                                    width,
                                    body_idx,
                                    [255, 255, 255],
                                );
                                blend_packed_layer(
                                    &mut cell,
                                    &data,
                                    width,
                                    head_idx,
                                    skins[(ci + tier) % skins.len()],
                                );
                                let hat = humanoid_hat_index(
                                    [
                                        TechEra::StoneAndFire,
                                        TechEra::Agriculture,
                                        TechEra::Metallurgy,
                                        TechEra::Engineering,
                                    ][tier],
                                    role,
                                    wealth,
                                );
                                if let Some(hat) = hat {
                                    blend_packed_layer(
                                        &mut cell,
                                        &data,
                                        width,
                                        HUMAN_HAT_BASE + hat,
                                        [255, 255, 255],
                                    );
                                } else {
                                    let hair_idx =
                                        HUMAN_HAIR_BASE + ((head_style + ci) % HUMAN_HAIR_FRAMES);
                                    blend_packed_layer(
                                        &mut cell,
                                        &data,
                                        width,
                                        hair_idx,
                                        hair_cols[(tier + ci) % hair_cols.len()],
                                    );
                                }
                                let tool_idx =
                                    HUMAN_TOOL_BASE + humanoid_tool_index(tier, role, true, frame);
                                blend_packed_layer(
                                    &mut cell,
                                    &data,
                                    width,
                                    tool_idx,
                                    [255, 255, 255],
                                );

                                let mut opaque = 0usize;
                                let mut colored = 0usize;
                                let mut near_white = 0usize;
                                let mut max_y = 0usize;
                                for (pi, p) in cell.iter().enumerate() {
                                    if p[3] < 128 {
                                        continue;
                                    }
                                    opaque += 1;
                                    max_y = max_y.max(pi / HUMAN_CELL_W);
                                    let hi = p[0].max(p[1]).max(p[2]);
                                    let lo = p[0].min(p[1]).min(p[2]);
                                    if hi - lo >= 12 {
                                        colored += 1;
                                    }
                                    if p[0] > 245 && p[1] > 245 && p[2] > 245 {
                                        near_white += 1;
                                    }
                                }
                                assert!(
                                    opaque > 80,
                                    "composite {tier}/{cult:?}/{role:?}/{wealth:?} lost its silhouette"
                                );
                                assert!(
                                    colored > 30,
                                    "composite {tier}/{cult:?}/{role:?}/{wealth:?} has no coloured pixels"
                                );
                                assert!(
                                    near_white < 40,
                                    "composite {tier}/{cult:?}/{role:?}/{wealth:?} is a white box"
                                );
                                assert!(
                                    max_y + 1 >= HUMAN_CELL_H - 3,
                                    "composite does not reach the feet row"
                                );
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(checked >= 4 * 4 * 4 * 3 * 2 * 8);
    }

    #[test]
    fn ground_detail_frames_are_nonempty() {
        for &detail in &GroundDetail::ALL {
            let canvas = make_ground_detail_sprite(detail, [0; 4]);
            assert!(
                canvas.opaque_count() > 8,
                "{detail:?} produced an empty ground detail"
            );
        }
    }

    #[test]
    fn wealth_and_material_progression_make_sense() {
        assert!(WealthTier::Humble < WealthTier::Comfortable);
        assert!(WealthTier::Comfortable < WealthTier::Wealthy);
        assert_eq!(WealthTier::from_personal_wealth(0.0), WealthTier::Humble);
        assert_eq!(WealthTier::from_personal_wealth(30.0), WealthTier::Wealthy);
        let early = BuildingMaterial::for_era(TechEra::StoneAndFire, WealthTier::Humble);
        let late = BuildingMaterial::for_era(TechEra::Aerospace, WealthTier::Wealthy);
        assert_eq!(early, BuildingMaterial::Hide);
        assert_eq!(late, BuildingMaterial::SteelGlass);
        assert_eq!(
            BuildingMaterial::for_building(
                BuildingKind::Hearth,
                TechEra::StoneAndFire,
                WealthTier::Humble
            ),
            BuildingMaterial::Hide
        );
        // Primitive eras are era-correct for every kind, including the kinds
        // whose later-era correction would otherwise be concrete/steel.
        for &kind in &ALL_BUILDING_KINDS {
            for &wealth in &WealthTier::ALL {
                assert_eq!(
                    BuildingMaterial::for_building(kind, TechEra::StoneAndFire, wealth),
                    BuildingMaterial::Hide,
                    "{kind:?} escaped the Stone Age material family"
                );
                assert_eq!(
                    BuildingMaterial::for_building(kind, TechEra::Agriculture, wealth),
                    BuildingMaterial::Wattle,
                    "{kind:?} escaped the Agriculture material family"
                );
            }
        }
    }

    #[test]
    fn atlas_builds_all_packed_sheets() {
        let ctx = egui::Context::default();
        let atlas = SpriteAtlas::build(&ctx);
        assert_eq!(atlas.building_variants.capacity(), BUILDING_SHEET_FRAMES);
        assert_eq!(
            atlas.construction_stages.capacity(),
            CONSTRUCTION_SHEET_FRAMES
        );
        assert_eq!(
            atlas.humanoid_parts.capacity(),
            HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS
        );
        assert_eq!(
            atlas.ground_details.capacity(),
            DETAIL_SHEET_COLS * DETAIL_SHEET_ROWS
        );
        let frame = atlas.building_variant(
            BuildingKind::House,
            TechEra::Engineering,
            CultureStyle::Highland,
            WealthTier::Comfortable,
        );
        assert!(frame.uv.min.x >= 0.0 && frame.uv.max.x <= 1.0);
        assert!(frame.uv.min.y >= 0.0 && frame.uv.max.y <= 1.0);
        assert!(frame.uv.width() > 0.0 && frame.uv.height() > 0.0);
        // Construction stages live in their own sheet, and `Complete` hands
        // back the exact finished building frame.
        let walls = atlas.construction_frame(
            BuildingKind::House,
            BuildingMaterial::Timber,
            1,
            2,
            BuildingStage::Walls,
        );
        assert!(walls.uv.min.x >= 0.0 && walls.uv.max.x <= 1.0);
        assert!(walls.uv.min.y >= 0.0 && walls.uv.max.y <= 1.0);
        assert!(walls.uv.width() > 0.0 && walls.uv.height() > 0.0);
        assert_ne!(walls.uv, frame.uv);
        let expected = atlas.building_variant_explicit(
            BuildingKind::House,
            BuildingMaterial::Timber,
            CultureStyle::Sunstone,
            WealthTier::Wealthy,
        );
        for (culture, wealth) in [(1, 2), (5, 5)] {
            let complete = atlas.construction_frame(
                BuildingKind::House,
                BuildingMaterial::Timber,
                culture,
                wealth,
                BuildingStage::Complete,
            );
            assert!(std::ptr::eq(complete.texture, expected.texture));
            assert_eq!(complete.uv, expected.uv);
        }
        let body = atlas.humanoid_body(
            TechEra::Agriculture,
            CultureStyle::Verdant,
            CitizenRole::Healer,
            WealthTier::Wealthy,
            1,
        );
        assert!(body.uv.width() > 0.0 && body.uv.height() > 0.0);

        let outfit = crate::ui::outfit_variants::OutfitVariant::select(
            7,
            180.0,
            ClimateBand::Cold,
            Season::Winter,
            DisasterOverlay::FloodMud,
        );
        let layers = atlas.outfit_frames(&outfit);
        for frame in [&layers.age, &layers.garment] {
            assert!(frame.uv.width() > 0.0 && frame.uv.height() > 0.0);
            assert!(frame.uv.min.x >= 0.0 && frame.uv.max.x <= 1.0);
            assert!(frame.uv.min.y >= 0.0 && frame.uv.max.y <= 1.0);
        }
        assert!(layers.disaster.is_some());
    }

    #[test]
    fn variant_hash_is_stable_and_dispersed() {
        let a = variant_hash(1234);
        assert_eq!(a, variant_hash(1234));
        assert_ne!(a, variant_hash(1235));
        let mut buckets = [0usize; 8];
        for i in 0..4096u64 {
            buckets[(variant_hash(i) % 8) as usize] += 1;
        }
        for b in buckets {
            assert!(b > 380, "hash is poorly distributed: {buckets:?}");
        }
    }

    #[test]
    #[ignore]
    fn dump_art_preview_ppm() {
        fn blend_pixel(
            buf: &mut [u8],
            w: usize,
            h: usize,
            x: i32,
            y: i32,
            c: [u8; 4],
            tint: [u8; 3],
            scale: usize,
        ) {
            if c[3] == 0 || x < 0 || y < 0 {
                return;
            }
            let alpha = c[3] as u32;
            let sr = (c[0] as u32 * tint[0] as u32 / 255) as u32;
            let sg = (c[1] as u32 * tint[1] as u32 / 255) as u32;
            let sb = (c[2] as u32 * tint[2] as u32 / 255) as u32;
            for sy in 0..scale {
                for sx in 0..scale {
                    let px = x as usize + sx;
                    let py = y as usize + sy;
                    if px >= w || py >= h {
                        continue;
                    }
                    let i = (py * w + px) * 3;
                    buf[i] = ((sr * alpha + buf[i] as u32 * (255 - alpha)) / 255) as u8;
                    buf[i + 1] = ((sg * alpha + buf[i + 1] as u32 * (255 - alpha)) / 255) as u8;
                    buf[i + 2] = ((sb * alpha + buf[i + 2] as u32 * (255 - alpha)) / 255) as u8;
                }
            }
        }
        fn blit_canvas(
            buf: &mut [u8],
            w: usize,
            h: usize,
            ox: i32,
            oy: i32,
            canvas: &PixelCanvas,
            tint: [u8; 3],
            scale: usize,
        ) {
            for y in 0..canvas.h {
                for x in 0..canvas.w {
                    let i = (y * canvas.w + x) * 4;
                    let c = [
                        canvas.data[i],
                        canvas.data[i + 1],
                        canvas.data[i + 2],
                        canvas.data[i + 3],
                    ];
                    blend_pixel(
                        buf,
                        w,
                        h,
                        ox + (x as i32) * scale as i32,
                        oy + (y as i32) * scale as i32,
                        c,
                        tint,
                        scale,
                    );
                }
            }
        }
        fn write_ppm(path: &std::path::Path, w: usize, h: usize, buf: &[u8]) {
            use std::io::Write;
            let mut f = std::fs::File::create(path).unwrap();
            write!(f, "P6\n{} {}\n255\n", w, h).unwrap();
            f.write_all(buf).unwrap();
        }

        let scale = 3;
        let cell = 32 * scale;
        let cols = BuildingMaterial::ALL.len();
        let mut buf = vec![22u8; cols * cell * 11 * cell * 3];
        for (ki, &kind) in ALL_BUILDING_KINDS.iter().enumerate() {
            for (mi, &material) in BuildingMaterial::ALL.iter().enumerate() {
                let c = make_building_variant(
                    kind,
                    material,
                    CultureStyle::Timberland,
                    WealthTier::Wealthy,
                    [0; 4],
                );
                blit_canvas(
                    &mut buf,
                    cols * cell,
                    11 * cell,
                    (mi * cell + 4) as i32,
                    (ki * cell + 4) as i32,
                    &c,
                    [255, 255, 255],
                    scale,
                );
            }
        }
        let path = std::env::temp_dir().join("genesis_buildings_preview.ppm");
        write_ppm(&path, cols * cell, 11 * cell, &buf);
        println!("wrote {}", path.display());

        // Focused industrial/farm matrix: every material family across, kind ×
        // wealth down, so every archetype (including humble mine/open field)
        // is visible side by side for art review.
        let fscale = 5;
        let fcell = 32 * fscale;
        let fw = cols * fcell;
        let fh = 6 * fcell;
        let mut fbuf = vec![24u8; fw * fh * 3];
        for row in 0..6 {
            let kind = if row < 3 {
                BuildingKind::Workshop
            } else {
                BuildingKind::FarmPlot
            };
            let wealth = WealthTier::ALL[row % 3];
            for (mi, &material) in BuildingMaterial::ALL.iter().enumerate() {
                let c = make_building_variant(
                    kind,
                    material,
                    CultureStyle::Timberland,
                    wealth,
                    [0; 4],
                );
                blit_canvas(
                    &mut fbuf,
                    fw,
                    fh,
                    (mi * fcell + 6) as i32,
                    (row * fcell + 6) as i32,
                    &c,
                    [255, 255, 255],
                    fscale,
                );
            }
        }
        let fpath = std::env::temp_dir().join("genesis_industry_farm_preview.ppm");
        write_ppm(&fpath, fw, fh, &fbuf);
        println!("wrote {}", fpath.display());

        let hscale = 3;
        let hcell_w = 20 * hscale;
        let hcell_h = 24 * hscale;
        let cols = 12;
        let rows = 4;
        let w = cols * hcell_w;
        let hh = rows * hcell_h;
        let mut hbuf = vec![22u8; w * hh * 3];
        let mut n = 0;
        for era in [
            TechEra::StoneAndFire,
            TechEra::Agriculture,
            TechEra::Metallurgy,
            TechEra::Engineering,
        ] {
            let tier = era_visual_tier(era);
            for role in [
                CitizenRole::Forager,
                CitizenRole::Builder,
                CitizenRole::Scholar,
                CitizenRole::Healer,
            ] {
                for wealth in WealthTier::ALL {
                    let col = n % cols;
                    let row = n / cols;
                    n += 1;
                    let ox = (col * hcell_w + 2) as i32;
                    let oy = (row * hcell_h + 1) as i32;
                    let body = make_humanoid_body_layer(
                        tier,
                        CultureStyle::Timberland,
                        role,
                        wealth,
                        0,
                        [0; 4],
                    );
                    blit_canvas(&mut hbuf, w, hh, ox, oy, &body, [255, 255, 255], hscale);
                    let head = make_humanoid_head_layer(0, [0; 4]);
                    blit_canvas(&mut hbuf, w, hh, ox, oy, &head, [222, 178, 144], hscale);
                    let hat = humanoid_hat_index(era, role, wealth);
                    if let Some(hat) = hat {
                        let h = make_humanoid_hat_layer(hat, [0; 4]);
                        blit_canvas(&mut hbuf, w, hh, ox, oy, &h, [255, 255, 255], hscale);
                    } else {
                        let hair = make_humanoid_hair_layer((n % 8) as usize);
                        blit_canvas(&mut hbuf, w, hh, ox, oy, &hair, [78, 48, 30], hscale);
                    }
                    let tool = make_humanoid_tool_layer(tier, role, true, 0, [0; 4]);
                    blit_canvas(&mut hbuf, w, hh, ox, oy, &tool, [255, 255, 255], hscale);
                }
            }
        }
        let path = std::env::temp_dir().join("genesis_humanoids_preview.ppm");
        write_ppm(&path, w, hh, &hbuf);
        println!("wrote {}", path.display());

        // Progressive construction matrix: Plot..Roof across, material
        // families down, with the finished House frame in the last column for
        // a side-by-side hand-off check.
        let cscale = 5;
        let ccell = 32 * cscale;
        let ccols = 6;
        let cw = ccols * ccell;
        let ch = BuildingMaterial::ALL.len() * ccell;
        let mut cbuf = vec![26u8; cw * ch * 3];
        for (mi, &material) in BuildingMaterial::ALL.iter().enumerate() {
            for (si, stage) in BuildingStage::ALL.iter().enumerate() {
                let canvas = if *stage == BuildingStage::Complete {
                    make_building_variant(
                        BuildingKind::House,
                        material,
                        CultureStyle::Sunstone,
                        WealthTier::Comfortable,
                        [0; 4],
                    )
                } else {
                    make_construction_stage(*stage, material, CultureStyle::Sunstone, [0; 4])
                };
                blit_canvas(
                    &mut cbuf,
                    cw,
                    ch,
                    (si * ccell + 6) as i32,
                    (mi * ccell + 6) as i32,
                    &canvas,
                    [255, 255, 255],
                    cscale,
                );
            }
        }
        let cpath = std::env::temp_dir().join("genesis_construction_stages_preview.ppm");
        write_ppm(&cpath, cw, ch, &cbuf);
        println!("wrote {}", cpath.display());
    }
}
