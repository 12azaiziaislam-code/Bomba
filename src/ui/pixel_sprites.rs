use crate::sim::civilization::{BuildingKind, CitizenRole, CultureStyle, TechEra};
use crate::sim::fauna::Species;
use crate::ui::actor_anim::WildlifePose;
use crate::ui::livestock_sprites::LivestockAtlas;
use crate::ui::outfit_variants::{
    AgeStage, ClimateBand, DisasterOverlay, OutfitVariant, Season, AGE_VARIANT_FRAMES,
    DISASTER_VARIANT_FRAMES, GARMENT_VARIANT_FRAMES,
};
use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};

#[cfg(test)]
#[path = "visual_regression.rs"]
mod visual_regression;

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

    /// Colour at a pixel, or transparent when outside the canvas.
    #[inline]
    pub fn sample(&self, x: i32, y: i32) -> [u8; 4] {
        if x < 0 || y < 0 || (x as usize) >= self.w || (y as usize) >= self.h {
            return [0, 0, 0, 0];
        }
        let i = ((y as usize) * self.w + (x as usize)) * 4;
        [
            self.data[i],
            self.data[i + 1],
            self.data[i + 2],
            self.data[i + 3],
        ]
    }

    pub fn clear_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        for y in y0..=y1 {
            for x in x0..=x1 {
                self.set(x, y, [0, 0, 0, 0]);
            }
        }
    }

    /// Drop any pixels on the outermost texel ring. Pose transforms can expand
    /// a silhouette by one pixel; clearing that ring preserves the transparent
    /// margin NEAREST sampling relies on instead of clipping the sprite.
    /// Shift the opaque content horizontally so its bounding box is centred,
    /// and vertically so its lowest pixel sits on `bottom`. Used by wildlife
    /// pose art: a lying animal and a standing one must share the same ground
    /// line, otherwise the renderer's bottom-anchored rect makes it float.
    pub fn anchor_content_bottom(&mut self, bottom: usize) -> Option<(usize, usize, usize, usize)> {
        let (min_x, min_y, max_x, max_y) = self.content_bounds()?;
        let dx = ((self.w - 1) as i32 - max_x as i32 - min_x as i32).div_euclid(2);
        let dy = bottom as i32 - max_y as i32;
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

    pub fn clear_border(&mut self) {
        if self.w == 0 || self.h == 0 {
            return;
        }
        for x in 0..self.w {
            self.set(x as i32, 0, [0, 0, 0, 0]);
            self.set(x as i32, self.h as i32 - 1, [0, 0, 0, 0]);
        }
        for y in 0..self.h {
            self.set(0, y as i32, [0, 0, 0, 0]);
            self.set(self.w as i32 - 1, y as i32, [0, 0, 0, 0]);
        }
    }

    /// Move an inclusive pixel region by whole pixels. Source and destination
    /// may overlap: the region is copied before the source is cleared.
    pub fn translate_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, dx: i32, dy: i32) {
        let mut pixels = Vec::new();
        for y in y0..=y1 {
            for x in x0..=x1 {
                let c = self.sample(x, y);
                if c[3] > 0 {
                    pixels.push((x, y, c));
                }
            }
        }
        self.clear_rect(x0, y0, x1, y1);
        for (x, y, c) in pixels {
            self.set(x + dx, y + dy, c);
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

    /// Adds crisp 1-pixel dark outline around opaque pixels Ã¢â‚¬â€ signature of clean pixel art!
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
    Discovery, // Ã°Å¸â€™Â¡ Invented or learned new tech!
    Love,      // Ã¢â„¢Â¥ Partner / Home birth
    Build,     // Ã¢Å¡â€™ Constructing / Crafting
    Sick,      // Ã°Å¸Â¤â€™ Infected
    Harvest,   // Ã°Å¸Å’Â¾ Gathering / Farming
    Trade,     // Ã°Å¸â€™Â° Barter / Trade Deal
    Study,     // Ã°Å¸â€œâ€“ Studying at Academy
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
/// `Hide` and `Wattle` are not "materials" in the economy sense Ã¢â‚¬â€ they are the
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
    /// material Ãƒâ€” wealth matrix so the gallery and tests cover all of them.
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

/// Why a settlement's buildings became ruins. The cause selects the weathering
/// pass baked into each ruin frame:
///
/// * `Abandoned` — vines, moss and grass reclaim the plot; nothing was burned.
/// * `Fire` — charred beams, soot film and a scorched threshold.
/// * `War` — smashed masonry, cracked ground and extra scattered blocks.
/// * `Plague` — pale ash film, faded cloth scraps and dead grass.
///
/// Cause is a real cell axis: every cause owns its own frames, so a plague ruin
/// never reuses a burned-out husk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RuinCause {
    Abandoned = 0,
    Fire,
    War,
    Plague,
}

impl RuinCause {
    pub const ALL: [RuinCause; 4] = [
        RuinCause::Abandoned,
        RuinCause::Fire,
        RuinCause::War,
        RuinCause::Plague,
    ];

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    #[allow(dead_code)]
    pub fn name(self) -> &'static str {
        match self {
            RuinCause::Abandoned => "Abandoned",
            RuinCause::Fire => "Fire",
            RuinCause::War => "War",
            RuinCause::Plague => "Plague",
        }
    }
}

/// Small aftermath props laid on the ground next to ruins. All are tasteful
/// silhouette-first markers: shrouded remains, bones and bundles avoid gore and
/// read clearly at 32 px.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RemnantSprite {
    GraveSingle = 0,
    GraveRow,
    MassGrave,
    GraveMarkerWood,
    GraveMarkerStone,
    CorpseShrouded,
    Bones,
    BundlePack,
    SackPile,
    TippedCart,
    DroppedTools,
    PlagueTotem,
    PlagueBanner,
}

impl RemnantSprite {
    pub const ALL: [RemnantSprite; 13] = [
        RemnantSprite::GraveSingle,
        RemnantSprite::GraveRow,
        RemnantSprite::MassGrave,
        RemnantSprite::GraveMarkerWood,
        RemnantSprite::GraveMarkerStone,
        RemnantSprite::CorpseShrouded,
        RemnantSprite::Bones,
        RemnantSprite::BundlePack,
        RemnantSprite::SackPile,
        RemnantSprite::TippedCart,
        RemnantSprite::DroppedTools,
        RemnantSprite::PlagueTotem,
        RemnantSprite::PlagueBanner,
    ];

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    #[allow(dead_code)]
    pub fn name(self) -> &'static str {
        match self {
            RemnantSprite::GraveSingle => "Grave",
            RemnantSprite::GraveRow => "Grave row",
            RemnantSprite::MassGrave => "Mass grave",
            RemnantSprite::GraveMarkerWood => "Wooden marker",
            RemnantSprite::GraveMarkerStone => "Stone marker",
            RemnantSprite::CorpseShrouded => "Shrouded remains",
            RemnantSprite::Bones => "Bones",
            RemnantSprite::BundlePack => "Luggage bundle",
            RemnantSprite::SackPile => "Sack pile",
            RemnantSprite::TippedCart => "Tipped cart",
            RemnantSprite::DroppedTools => "Dropped tools",
            RemnantSprite::PlagueTotem => "Plague totem",
            RemnantSprite::PlagueBanner => "Plague banner",
        }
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
// Humanoids: 768 body/outfit frames (192 outfits x 4 walk frames) + 20 heads
// (5 face shapes x 4 beard levels) + 12 hairs + 128 tools (4 tiers x 4 roles x
// carried/empty x 4 walk frames) + 15 role hats, plus a bounded 23-frame tail
// for age proportions (3), climate x season garments (16) and disaster residue
// (4). 966 used cells live in a 64 x 16 grid (1024 cells, 58 spare), up from
// the old 51 x 16 grid (816 cells, 499 used). The extra columns buy the walk
// cycle without multiplying the outfit matrix or stealing cells from any other
// sheet; 64 columns also keeps the texture a power-of-two width (1280 px).
// Details: 23 ground/vegetation frames. Remnants: 2112 ruin frames + 13 props
// in a dedicated 32 x 67 sheet (2144 cells, 19 spare). Five new textures in
// total; the finished-building and humanoid sheets keep their exact layouts.
//
// The finished-building budget is unchanged: every extra architectural detail
// (mullioned windows, ridge caps, quoins, vents, weathervanes, dome ribs,
// launch cradles, awning fringes and primitive wealth stores) is authored
// inside the existing 28 x 28 canvas and 1056-frame grid. `add_finish_details`
// and `add_primitive_wealth_details` only add attached 1-2 px marks, so the
// atlas cell count, padding ring and zoom alignment stay identical.
pub const BUILDING_VARIANT_FRAMES: usize = 11 * 8 * 4 * 3;
pub const BUILDING_OVERLAY_FRAMES: usize = 12;
pub const BUILDING_OVERLAY_BASE: usize = BUILDING_VARIANT_FRAMES;
pub const BUILDING_SHEET_COLS: usize = 32;
pub const BUILDING_SHEET_ROWS: usize = 36;
pub const BUILDING_SHEET_FRAMES: usize = BUILDING_SHEET_COLS * BUILDING_SHEET_ROWS;
pub const BUILDING_CELL: usize = 32;

// Construction-stage sheet. Stage art is keyed by
// (kind, stage) x material family x culture x wealth:
//   5 art stages x 12 kinds x 3 structural families x 4 cultures x 3 wealth
//   = 2160 frames.
// The 48 x 46 grid holds 2208 cells, leaving 48 spare cells of headroom. This
// is a deliberate hard budget: the finished-building sheet is untouched, and
// `Complete` still borrows the finished building frame instead of a stage cell.
// Three structural families (wood / masonry / steel) rather than all eight
// materials keeps the kind dimension affordable while still making the
// skeleton, walls and roof read differently as construction progresses.
pub const CONSTRUCTION_STAGES: usize = BuildingStage::ART_STAGES;
pub const CONSTRUCTION_KINDS: usize = 12;
pub const CONSTRUCTION_FAMILIES: usize = 3;
pub const CONSTRUCTION_CULTURES: usize = 4;
pub const CONSTRUCTION_WEALTHS: usize = 3;
pub const CONSTRUCTION_STAGE_FRAMES: usize = CONSTRUCTION_STAGES
    * CONSTRUCTION_KINDS
    * CONSTRUCTION_FAMILIES
    * CONSTRUCTION_CULTURES
    * CONSTRUCTION_WEALTHS;
pub const CONSTRUCTION_SHEET_COLS: usize = 48;
pub const CONSTRUCTION_SHEET_ROWS: usize = 46;
pub const CONSTRUCTION_SHEET_FRAMES: usize = CONSTRUCTION_SHEET_COLS * CONSTRUCTION_SHEET_ROWS;

// Clothing/outfit matrix. Era tier x region/culture x role x wealth gives 192
// deterministic outfits, each with its own cut, palette and detailing. The
// body sheet stores four walk frames per outfit (contact, passing, contact,
// passing) so the front-facing cycle has distinct leg and arm phases.
pub const OUTFIT_ERA_TIERS: usize = 4;
pub const OUTFIT_CULTURES: usize = 4;
pub const OUTFIT_ROLES: usize = 4;
pub const OUTFIT_WEALTH_TIERS: usize = 3;
pub const OUTFIT_VARIANTS: usize =
    OUTFIT_ERA_TIERS * OUTFIT_CULTURES * OUTFIT_ROLES * OUTFIT_WEALTH_TIERS;

/// Four-frame front-facing walk: two contact poses and two passing poses.
pub const HUMAN_WALK_FRAMES: usize = 4;
pub const HUMAN_BODY_FRAMES: usize = OUTFIT_VARIANTS * HUMAN_WALK_FRAMES;
pub const HUMAN_HEAD_BASE: usize = HUMAN_BODY_FRAMES;
/// Five face shapes (soft oval, square, long, round, angular) x four
/// facial-hair levels (clean, moustache/stubble, full beard, long beard).
pub const HUMAN_HEAD_SHAPES: usize = 5;
pub const HUMAN_BEARD_STYLES: usize = 4;
pub const HUMAN_HEAD_FRAMES: usize = HUMAN_HEAD_SHAPES * HUMAN_BEARD_STYLES;
pub const HUMAN_HAIR_BASE: usize = HUMAN_HEAD_BASE + HUMAN_HEAD_FRAMES;
pub const HUMAN_HAIR_FRAMES: usize = 12;
pub const HUMAN_TOOL_BASE: usize = HUMAN_HAIR_BASE + HUMAN_HAIR_FRAMES;
/// 4 eras x 4 roles x (tool, no tool) x 4 synchronized walk frames.
pub const HUMAN_TOOL_FRAMES: usize = 4 * 4 * 2 * HUMAN_WALK_FRAMES;
pub const HUMAN_HAT_BASE: usize = HUMAN_TOOL_BASE + HUMAN_TOOL_FRAMES;
/// Twelve role/era styles plus three dedicated Stone & Fire bands (brow,
/// reed/leaf and feather/tally) added so every primitive role has real
/// headwear instead of falling back to hair.
pub const HUMAN_HAT_FRAMES: usize = 15;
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
pub const HUMAN_SHEET_COLS: usize = 64;
pub const HUMAN_SHEET_ROWS: usize = 16;

// --- Authored view/pose sheet ----------------------------------------------
// The original 64 x 16 sheet keeps its exact front-facing walk layout. The
// north and side views plus the non-walk poses live in one additional packed
// sheet so a quarter turn never samples the front face:
//   192 outfits x 4 back walk frames            = 768
//   192 outfits x 4 side walk frames            = 768
//   192 outfits x 8 authored front poses        = 1536
//   5 back skulls, 20 side skulls (5 x 4 beards) = 25
//   12 back hair styles, 12 side hair styles    = 24
//   4 tiers x 4 roles x 2 tool states x 4 frames = 128
// plus one shared carry crate. 3250 used cells in a 64 x 51 grid (3264 cells).
pub const HUMAN_VIEW_BACK_BASE: usize = 0;
pub const HUMAN_VIEW_BACK_FRAMES: usize = OUTFIT_VARIANTS * HUMAN_WALK_FRAMES;
pub const HUMAN_VIEW_SIDE_BASE: usize = HUMAN_VIEW_BACK_BASE + HUMAN_VIEW_BACK_FRAMES;
pub const HUMAN_VIEW_SIDE_FRAMES: usize = OUTFIT_VARIANTS * HUMAN_WALK_FRAMES;
pub const HUMAN_FRONT_POSES: usize = 8;
pub const HUMAN_VIEW_POSE_BASE: usize = HUMAN_VIEW_SIDE_BASE + HUMAN_VIEW_SIDE_FRAMES;
pub const HUMAN_VIEW_POSE_FRAMES: usize = OUTFIT_VARIANTS * HUMAN_FRONT_POSES;
pub const HUMAN_VIEW_BACK_HEAD_BASE: usize = HUMAN_VIEW_POSE_BASE + HUMAN_VIEW_POSE_FRAMES;
pub const HUMAN_VIEW_BACK_HEAD_FRAMES: usize = HUMAN_HEAD_SHAPES;
pub const HUMAN_VIEW_SIDE_HEAD_BASE: usize =
    HUMAN_VIEW_BACK_HEAD_BASE + HUMAN_VIEW_BACK_HEAD_FRAMES;
pub const HUMAN_VIEW_SIDE_HEAD_FRAMES: usize = HUMAN_HEAD_FRAMES;
pub const HUMAN_VIEW_BACK_HAIR_BASE: usize =
    HUMAN_VIEW_SIDE_HEAD_BASE + HUMAN_VIEW_SIDE_HEAD_FRAMES;
pub const HUMAN_VIEW_BACK_HAIR_FRAMES: usize = HUMAN_HAIR_FRAMES;
pub const HUMAN_VIEW_SIDE_HAIR_BASE: usize =
    HUMAN_VIEW_BACK_HAIR_BASE + HUMAN_VIEW_BACK_HAIR_FRAMES;
pub const HUMAN_VIEW_SIDE_HAIR_FRAMES: usize = HUMAN_HAIR_FRAMES;
pub const HUMAN_VIEW_SIDE_TOOL_BASE: usize =
    HUMAN_VIEW_SIDE_HAIR_BASE + HUMAN_VIEW_SIDE_HAIR_FRAMES;
pub const HUMAN_VIEW_SIDE_TOOL_FRAMES: usize = 4 * 4 * 2 * HUMAN_WALK_FRAMES;
pub const HUMAN_VIEW_CARRY_PROP: usize =
    HUMAN_VIEW_SIDE_TOOL_BASE + HUMAN_VIEW_SIDE_TOOL_FRAMES;
pub const HUMAN_VIEW_USED_FRAMES: usize = HUMAN_VIEW_CARRY_PROP + 1;
pub const HUMAN_VIEW_COLS: usize = 64;
pub const HUMAN_VIEW_ROWS: usize = 51;
pub const HUMAN_VIEW_SHEET_FRAMES: usize = HUMAN_VIEW_COLS * HUMAN_VIEW_ROWS;

/// Authored front poses that do not fit the four-cell walk cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontPose {
    /// Feet planted, arms relaxed, chest breathing in.
    IdleA,
    /// Weight on the other foot, one shoulder dipped.
    IdleB,
    /// First carry contact: crate hugged against the chest.
    CarryA,
    /// Second carry contact: opposite leg forward, crate tilted.
    CarryB,
    /// Tool raised for a work/build/farm strike.
    WorkUp,
    /// Tool driven down on the work contact.
    WorkDown,
    /// Both arms curled around a swaddled newborn.
    Cradle,
    /// Kneeling collapse; the head layer drops to meet the shoulders.
    Slump,
}

impl FrontPose {
    pub const ALL: [FrontPose; HUMAN_FRONT_POSES] = [
        FrontPose::IdleA,
        FrontPose::IdleB,
        FrontPose::CarryA,
        FrontPose::CarryB,
        FrontPose::WorkUp,
        FrontPose::WorkDown,
        FrontPose::Cradle,
        FrontPose::Slump,
    ];

    #[inline]
    pub fn index(self) -> usize {
        match self {
            FrontPose::IdleA => 0,
            FrontPose::IdleB => 1,
            FrontPose::CarryA => 2,
            FrontPose::CarryB => 3,
            FrontPose::WorkUp => 4,
            FrontPose::WorkDown => 5,
            FrontPose::Cradle => 6,
            FrontPose::Slump => 7,
        }
    }

    /// Gait cell used as the leg base for the authored pose. Carry and the
    /// work contacts reuse the two planted contacts, so feet stay grounded.
    #[inline]
    pub fn walk_frame(self) -> usize {
        match self {
            // IdleB changes the shoulders, not the stance: a lifted walk knee
            // would read as marching in place.
            FrontPose::CarryB | FrontPose::WorkDown => 2,
            _ => 0,
        }
    }
}

/// Authored view of a citizen. `Front` is the legacy walk sheet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyView {
    Front,
    Back,
    Side,
}

#[inline]
fn humanoid_outfit_index(
    tier: usize,
    cult: CultureStyle,
    role: CitizenRole,
    wealth: WealthTier,
) -> usize {
    ((tier.min(3) * 4 + culture_index(cult)) * 4 + role_index(role)) * 3 + wealth.index()
}

#[inline]
fn humanoid_view_body_index(view: BodyView, outfit: usize, frame: usize) -> usize {
    let base = match view {
        BodyView::Back => HUMAN_VIEW_BACK_BASE,
        BodyView::Side => HUMAN_VIEW_SIDE_BASE,
        BodyView::Front => HUMAN_VIEW_BACK_BASE,
    };
    base + outfit * HUMAN_WALK_FRAMES + frame % HUMAN_WALK_FRAMES
}

#[inline]
fn humanoid_view_pose_index(outfit: usize, pose: FrontPose) -> usize {
    HUMAN_VIEW_POSE_BASE + outfit * HUMAN_FRONT_POSES + pose.index()
}

#[inline]
fn humanoid_side_tool_index(tier: usize, role: CitizenRole, has_tool: bool, frame: usize) -> usize {
    (((tier.min(3) * 4 + role_index(role)) * 2 + usize::from(has_tool)) * HUMAN_WALK_FRAMES)
        + (frame % HUMAN_WALK_FRAMES)
}

/// Atlas-slot lookup for tests and previews.
#[inline]
pub fn humanoid_view_slot(view: BodyView, era: TechEra, cult: CultureStyle, role: CitizenRole, wealth: WealthTier, frame: usize) -> usize {
    humanoid_view_body_index(
        view,
        humanoid_outfit_index(era_visual_tier(era), cult, role, wealth),
        frame,
    )
}

/// Atlas-slot lookup for one authored front pose.
#[inline]
pub fn humanoid_pose_slot(era: TechEra, cult: CultureStyle, role: CitizenRole, wealth: WealthTier, pose: FrontPose) -> usize {
    humanoid_view_pose_index(
        humanoid_outfit_index(era_visual_tier(era), cult, role, wealth),
        pose,
    )
}

// --- Wildlife gait sheet ----------------------------------------------------
// Every species gets a four-frame walk/idle cycle instead of the old two-frame
// flip. All fourteen species share one packed 14 x 4 sheet of 18 x 16 cells:
//   cell = species_index * WILDLIFE_WALK_FRAMES + frame
// The sheet is 252 x 64 px (64 KB RGBA), one GPU texture, and does not touch
// the building/humanoid/fire/remnant budgets. The legacy per-species
// `wildlife: Vec<[TextureHandle; 2]>` portraits are kept unchanged for the
// inspector and menu dioramas (28 tiny textures, same as before); only the
// world pass reads the packed gait sheet plus the behaviour pose sheet below,
// so adding poses costs textures rather than 28 handles per pose.
pub const WILDLIFE_WALK_FRAMES: usize = 4;
pub const WILDLIFE_CELL_W: usize = 18;
pub const WILDLIFE_CELL_H: usize = 16;
pub const WILDLIFE_SHEET_COLS: usize = Species::ALL.len();
pub const WILDLIFE_SHEET_ROWS: usize = WILDLIFE_WALK_FRAMES;
pub const WILDLIFE_SHEET_FRAMES: usize = WILDLIFE_SHEET_COLS * WILDLIFE_SHEET_ROWS;

// Packed pose sheet: 14 species columns x (7 poses * 2 cells) rows. Grazing,
// alert, stalking, gliding, resting and running each own two authored cells;
// normal travel keeps the original four-cell gait sheet. One extra 252 x 224
// texture replaces what would otherwise be 196 standalone textures.
pub const WILDLIFE_POSE_FRAMES: usize = 2;
pub const WILDLIFE_POSE_COUNT: usize = WildlifePose::ALL.len();
pub const WILDLIFE_POSE_COLS: usize = Species::ALL.len();
pub const WILDLIFE_POSE_ROWS: usize = WILDLIFE_POSE_COUNT * WILDLIFE_POSE_FRAMES;
pub const WILDLIFE_POSE_SHEET_FRAMES: usize = WILDLIFE_POSE_COLS * WILDLIFE_POSE_ROWS;

pub const DETAIL_CELL_W: usize = 16;
pub const DETAIL_CELL_H: usize = 20;
pub const DETAIL_SHEET_COLS: usize = 16;
pub const DETAIL_SHEET_ROWS: usize = 4;
pub const DETAIL_SHEET_FRAMES: usize = DETAIL_SHEET_COLS * DETAIL_SHEET_ROWS;

// --- Street lamp sheet ------------------------------------------------------
// Two authored 12 x 20 cells: an unlit dark post and the same post with warm
// glass. The sheet is 24 x 20 px, the smallest possible packed atlas that can
// hold both variants. A street lamp is a derived prop, so this budget does not
// touch the building, humanoid, fire or remnant grids.
pub const LAMP_CELL_W: usize = 12;
pub const LAMP_CELL_H: usize = 20;
pub const LAMP_SHEET_COLS: usize = 2;
pub const LAMP_SHEET_ROWS: usize = 1;
pub const LAMP_SHEET_FRAMES: usize = LAMP_SHEET_COLS * LAMP_SHEET_ROWS;
/// Frame 0 is the dark, unlit lamp; frame 1 is the warm, powered lamp.
pub const LAMP_UNLIT_FRAME: usize = 0;
pub const LAMP_LIT_FRAME: usize = 1;

// --- Combustion sheet -------------------------------------------------------
// One dedicated 8 x 6 grid of 24 x 32 cells (48 cells) carries every fire,
// smoke and burn-scar frame. The grid is uniform because the atlas samples UVs
// from a regular lattice; the 16 x 24 small flame, particles and 24 x 24 char
// overlays are centred inside the larger cell. Layers, largest first:
//   0..8   small flame       8 frames (16 x 24 content, 24 x 32 cell)
//   8..16  large flame       8 frames (24 x 32 content)
//   16..22 crown fire        6 frames (forest canopy alight)
//   22..28 ground fire       6 frames (low grass fire)
//   28..34 embers / sparks   6 frames (drifting particles)
//   34..40 smoke puffs       6 frames (grey -> dark)
//   40..44 ember bed         4 frames (glowing coals)
//   44..48 char overlays     4 variants (scorched, ash, charred trunks, deep)
// 48 of 48 cells used; the sheet is 192 x 192 px. Nothing here touches the
// building or humanoid grids, so their budgets are unchanged.
pub const FIRE_CELL_W: usize = 24;
pub const FIRE_CELL_H: usize = 32;
pub const FIRE_SHEET_COLS: usize = 8;
pub const FIRE_SHEET_ROWS: usize = 6;
pub const FIRE_SHEET_FRAMES: usize = FIRE_SHEET_COLS * FIRE_SHEET_ROWS;

pub const FLAME_SMALL_FRAMES: usize = 8;
pub const FLAME_LARGE_FRAMES: usize = 8;
pub const CROWN_FIRE_FRAMES: usize = 6;
pub const GROUND_FIRE_FRAMES: usize = 6;
pub const EMBER_FRAMES: usize = 6;
pub const SMOKE_FRAMES: usize = 6;
pub const EMBER_BED_FRAMES: usize = 4;
pub const CHAR_OVERLAY_FRAMES: usize = 4;

pub const FLAME_SMALL_BASE: usize = 0;
pub const FLAME_LARGE_BASE: usize = FLAME_SMALL_BASE + FLAME_SMALL_FRAMES;
pub const CROWN_FIRE_BASE: usize = FLAME_LARGE_BASE + FLAME_LARGE_FRAMES;
pub const GROUND_FIRE_BASE: usize = CROWN_FIRE_BASE + CROWN_FIRE_FRAMES;
pub const EMBER_BASE: usize = GROUND_FIRE_BASE + GROUND_FIRE_FRAMES;
pub const SMOKE_BASE: usize = EMBER_BASE + EMBER_FRAMES;
pub const EMBER_BED_BASE: usize = SMOKE_BASE + SMOKE_FRAMES;
pub const CHAR_OVERLAY_BASE: usize = EMBER_BED_BASE + EMBER_BED_FRAMES;

/// Two authored flame footprints. Small flames dress hearths, grass and small
/// props; large flames dress forest tiles, burning buildings and crown fires.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FlameSize {
    Small = 0,
    Large,
}

impl FlameSize {
    pub const ALL: [FlameSize; 2] = [FlameSize::Small, FlameSize::Large];

    /// Authored pixel footprint of the flame content (not the atlas cell).
    #[inline]
    pub fn cell(self) -> (usize, usize) {
        match self {
            FlameSize::Small => (16, 24),
            FlameSize::Large => (24, 32),
        }
    }

    #[inline]
    pub fn frame_count(self) -> usize {
        match self {
            FlameSize::Small => FLAME_SMALL_FRAMES,
            FlameSize::Large => FLAME_LARGE_FRAMES,
        }
    }

    #[inline]
    fn base(self) -> usize {
        match self {
            FlameSize::Small => FLAME_SMALL_BASE,
            FlameSize::Large => FLAME_LARGE_BASE,
        }
    }
}

/// Burn-scar overlay chosen from the `Planet::char` byte. The variants escalate
/// from fresh scorch through ash and charred trunks to cracked deep char.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CharOverlay {
    Scorched = 0,
    Ash,
    CharredTrunks,
    DeepChar,
}

impl CharOverlay {
    pub const ALL: [CharOverlay; 4] = [
        CharOverlay::Scorched,
        CharOverlay::Ash,
        CharOverlay::CharredTrunks,
        CharOverlay::DeepChar,
    ];

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    /// Map a 0..255 burn byte onto the visual variants. Zero means the tile has
    /// no scar, so no overlay quad is submitted at all.
    pub fn from_intensity(intensity: u8) -> Option<Self> {
        match intensity {
            0 => None,
            1..=63 => Some(CharOverlay::Scorched),
            64..=127 => Some(CharOverlay::Ash),
            128..=191 => Some(CharOverlay::CharredTrunks),
            _ => Some(CharOverlay::DeepChar),
        }
    }
}
// Remnants sheet: ruins, graves, bundles and plague markers. A settlement that
// vanishes leaves wreckage, not a second finished-building atlas, so this art
// lives in its own 32 x 32 sheet and never touches the 1056-frame building
// sheet or the humanoid sheet.
//
// Ruins are keyed kind x material family x culture tone x cause x decay.
// Weathered masonry sheds most cultural identity, so the four cultures pair
// into two tone groups (warm: Timberland/Sunstone, cool: Verdant/Highland)
// instead of quadrupling the sheet. Cause stays a full axis because a burned
// husk, a plague-ash shell and a vine-covered shack must never look alike.
// 11 * 8 * 2 * 4 * 3 = 2112 ruin cells.
//
// 13 standalone props follow the ruins: single/row/mass graves, wooden and
// stone markers, a shrouded remains marker, bones, a luggage bundle, a sack
// pile, a tipped cart, dropped tools and two plague warnings. 2112 + 13 = 2125
// used cells in a 32 x 67 sheet (2144 cells, 19 spare) => one extra texture of
// 1024 x 2144 px.
pub const RUIN_DECAY_LEVELS: usize = 3;
pub const RUIN_CAUSES: usize = RuinCause::ALL.len();
pub const RUIN_CULTURE_TONES: usize = 2;
pub const RUIN_FRAMES: usize = 11 * 8 * RUIN_CULTURE_TONES * RUIN_CAUSES * RUIN_DECAY_LEVELS;
pub const REMNANT_BASE: usize = RUIN_FRAMES;
pub const REMNANT_FRAMES: usize = RemnantSprite::ALL.len();
pub const REMNANT_SHEET_COLS: usize = 32;
pub const REMNANT_SHEET_ROWS: usize = 67;
pub const REMNANT_SHEET_FRAMES: usize = REMNANT_SHEET_COLS * REMNANT_SHEET_ROWS;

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

/// Structural family drives the construction skeleton, footing and cladding
/// material used by every stage frame. Material is mapped down to this small
/// family so the stage sheet stays bounded; the finished frame at `Complete`
/// still uses the exact material.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstructionFamily {
    Wood = 0,
    Masonry = 1,
    Steel = 2,
}

impl ConstructionFamily {
    const ALL: [ConstructionFamily; 3] = [
        ConstructionFamily::Wood,
        ConstructionFamily::Masonry,
        ConstructionFamily::Steel,
    ];

    #[inline]
    fn index(self) -> usize {
        self as usize
    }

    #[inline]
    fn from_material(material: BuildingMaterial) -> Self {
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

    /// Canonical palette/cladding material for this family. The stage art is
    /// family-specific, not material-specific, which is what keeps the atlas
    /// at 2160 cells instead of 5760.
    #[inline]
    fn stage_material(self) -> BuildingMaterial {
        match self {
            ConstructionFamily::Wood => BuildingMaterial::Timber,
            ConstructionFamily::Masonry => BuildingMaterial::Stone,
            ConstructionFamily::Steel => BuildingMaterial::SteelGlass,
        }
    }
}

/// Distinct construction variant for every `BuildingKind`. Unlike the finished
/// building sheet, which deliberately shares FarmPlot/Barn art, stage art needs
/// one silhouette per kind. Stable order, never reorder without a budget bump.
#[inline]
fn construction_kind_index(kind: BuildingKind) -> usize {
    match kind {
        BuildingKind::Hearth => 0,
        BuildingKind::Hut => 1,
        BuildingKind::House => 2,
        BuildingKind::Estate => 3,
        BuildingKind::FarmPlot => 4,
        BuildingKind::Barn => 5,
        BuildingKind::Clinic => 6,
        BuildingKind::Academy => 7,
        BuildingKind::Workshop => 8,
        BuildingKind::Lab => 9,
        BuildingKind::Market => 10,
        BuildingKind::Launchpad => 11,
    }
}

/// Stage-major, then kind, then structural family, culture and wealth. Keeping
/// time (stage) as the slowest axis makes the entire build-up of one kind easy
/// to scan in a preview dump and keeps adjacent cells temporally coherent.
#[inline]
fn construction_frame_index(
    stage: BuildingStage,
    kind: BuildingKind,
    family: ConstructionFamily,
    cult: CultureStyle,
    wealth: WealthTier,
) -> usize {
    debug_assert!(stage != BuildingStage::Complete);
    ((((stage.index() * CONSTRUCTION_KINDS + construction_kind_index(kind))
        * CONSTRUCTION_FAMILIES
        + family.index())
        * CONSTRUCTION_CULTURES
        + culture_index(cult))
        * CONSTRUCTION_WEALTHS)
        + wealth.index()
}

/// Ruined buildings lose most of their culture-specific trim; only the warm
/// (Timberland/Sunstone) versus cool (Verdant/Highland) stone tone survives.
#[inline]
fn ruin_culture_tone(cult: CultureStyle) -> usize {
    match cult {
        CultureStyle::Timberland | CultureStyle::Sunstone => 0,
        CultureStyle::Verdant | CultureStyle::Highland => 1,
    }
}

/// Representative culture baked into a tone's palette.
#[inline]
fn ruin_tone_culture(tone: usize) -> CultureStyle {
    if tone == 0 {
        CultureStyle::Timberland
    } else {
        CultureStyle::Highland
    }
}

/// Kind-major, then material, culture tone, cause and finally the three decay
/// levels (so a ruin and its two older states sit in consecutive cells).
#[inline]
fn ruin_frame_index(
    kind: BuildingKind,
    material: BuildingMaterial,
    cult: CultureStyle,
    decay: u8,
    cause: RuinCause,
) -> usize {
    ((((building_kind_index(kind) * BuildingMaterial::ALL.len() + material.index())
        * RUIN_CULTURE_TONES
        + ruin_culture_tone(cult))
        * RUIN_CAUSES
        + cause.index())
        * RUIN_DECAY_LEVELS)
        + (decay as usize).min(RUIN_DECAY_LEVELS - 1)
}

#[inline]
fn remnant_frame_index(kind: RemnantSprite) -> usize {
    REMNANT_BASE + kind.index()
}

/// Deterministic ruin appearance for a world remnant. A remnant only carries a
/// seed and an age, so the renderer derives the same kind/material/culture/
/// cause tuple on every frame and reload. Age drives the three authored decay
/// levels (fresh shell -> collapsed -> foundation + growth); the seed selects
/// the building/material so neighbouring ruins never look stamped from one
/// template.
pub fn ruin_variant_for_seed(
    seed: u32,
    age_years: f32,
) -> (BuildingKind, BuildingMaterial, CultureStyle, u8, RuinCause) {
    let h = variant_hash((seed as u64) ^ 0xA5A5_5A5A_9E37_79B9);
    let kind = ALL_BUILDING_KINDS[(h as usize) % ALL_BUILDING_KINDS.len()];
    let material = BuildingMaterial::ALL[((h >> 8) as usize) % BuildingMaterial::ALL.len()];
    let culture = ALL_CULTURES[((h >> 16) as usize) % ALL_CULTURES.len()];
    let cause = RuinCause::ALL[((h >> 24) as usize) % RuinCause::ALL.len()];
    let age = if age_years.is_finite() {
        age_years.max(0.0)
    } else {
        0.0
    };
    let decay = if age < 1.0 {
        0
    } else if age < 7.0 {
        1
    } else {
        2
    };
    (kind, material, culture, decay, cause)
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
    ((((tier.min(3) * 4 + culture_index(cult)) * 4 + role_index(role)) * 3 + wealth.index())
        * HUMAN_WALK_FRAMES)
        + (frame % HUMAN_WALK_FRAMES)
}

#[inline]
fn humanoid_tool_index(tier: usize, role: CitizenRole, has_tool: bool, frame: usize) -> usize {
    (((tier.min(3) * 4 + role_index(role)) * 2 + usize::from(has_tool)) * HUMAN_WALK_FRAMES)
        + (frame % HUMAN_WALK_FRAMES)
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
                Some(0) // hard hat with lamp
            } else if tier >= 2 {
                Some(1) // leather work cap
            } else if tier >= 1 {
                Some(1)
            } else {
                Some(12) // stone-age stitched leather brow band
            }
        }
        CitizenRole::Forager => {
            if tier >= 3 {
                Some(7) // ranger's wide brim
            } else if tier >= 2 {
                Some(if wealth == WealthTier::Wealthy { 7 } else { 2 })
            } else if tier >= 1 {
                Some(2) // straw field hat
            } else {
                Some(13) // stone-age woven reed and leaf band
            }
        }
        CitizenRole::Scholar => {
            if tier >= 3 {
                Some(10) // mortarboard
            } else if tier >= 2 {
                Some(3) // scholar cap
            } else if tier >= 1 {
                Some(11) // laurel circlet
            } else {
                Some(14) // stone-age feather and tally band
            }
        }
        CitizenRole::Healer => {
            if tier >= 3 {
                Some(5) // modern clinic cap
            } else if tier >= 2 {
                Some(4) // soft physician's cap
            } else {
                Some(6) // herb wreath
            }
        }
    }
}

/// Atlas-slot lookup used by [`SpriteAtlas::humanoid_tool`]. Exposed so the
/// appearance grammar can name the exact frame a renderer would draw without
/// owning an atlas or a GPU context.
#[inline]
pub fn humanoid_tool_slot(era: TechEra, role: CitizenRole, has_tool: bool) -> usize {
    humanoid_tool_index(era_visual_tier(era), role, has_tool, 0)
}

/// Atlas-slot lookup used by [`SpriteAtlas::humanoid_hat`]. See
/// [`humanoid_tool_slot`] for why this is public.
#[inline]
pub fn humanoid_hat_slot(era: TechEra, role: CitizenRole, wealth: WealthTier) -> Option<usize> {
    humanoid_hat_index(era, role, wealth)
}

/// Finished-building frame index (kind x material x culture x wealth) inside
/// the packed building sheet. This is the same index
/// [`SpriteAtlas::building_variant_explicit`] resolves.
#[inline]
pub fn building_atlas_index(
    kind: BuildingKind,
    material: BuildingMaterial,
    cult: CultureStyle,
    wealth: WealthTier,
) -> usize {
    building_frame_index(kind, material, cult, wealth)
}

/// Defensive culture lookup for callers that carry a plain index from the
/// simulation. Out-of-range values wrap, matching `construction_frame`.
#[inline]
pub fn culture_from_index(index: usize) -> CultureStyle {
    ALL_CULTURES[index % ALL_CULTURES.len()]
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
/// catalog id. The four walk frames of an outfit share this index; use
/// `humanoid_body_index` when a specific packed-sheet frame is required.
#[inline]
pub fn outfit_index(
    era: TechEra,
    cult: CultureStyle,
    role: CitizenRole,
    wealth: WealthTier,
) -> usize {
    humanoid_body_index(era_visual_tier(era), cult, role, wealth, 0) / HUMAN_WALK_FRAMES
}

fn clothing_culture_palette(cult: CultureStyle) -> ([u8; 4], [u8; 4], [u8; 4]) {
    // (main cloth, accent cloth, exposed skin)
    match cult {
        CultureStyle::Timberland => (rgba(86, 132, 78), rgba(174, 132, 74), rgba(222, 178, 144)),
        CultureStyle::Sunstone => (rgba(208, 164, 92), rgba(198, 88, 58), rgba(186, 128, 86)),
        CultureStyle::Verdant => (rgba(96, 158, 104), rgba(222, 190, 78), rgba(206, 154, 114)),
        CultureStyle::Highland => (rgba(94, 126, 166), rgba(224, 214, 196), rgba(236, 202, 180)),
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
    let index = ((tier * OUTFIT_CULTURES + culture_index(cult)) * OUTFIT_ROLES + role_index(role))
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
        cape: wealth == WealthTier::Wealthy && (tier >= 1 || cult == CultureStyle::Highland),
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
    // Wildlife 2-frame portrait sprites [species_idx][frame]. Kept for the
    // inspector and legacy callers; the world pass reads `wildlife_sheet`.
    pub wildlife: Vec<[TextureHandle; 2]>,
    /// Packed 14 x 4 wildlife gait sheet (18 x 16 cells). One texture carries
    /// every species' four-frame walk/idle cycle; see the budget comment above.
    pub wildlife_sheet: SpriteSheet,
    /// Packed 14 x 14 wildlife pose sheet: seven authored behaviour poses,
    /// two cells each. See `WILDLIFE_POSE_*` for the layout.
    pub wildlife_pose_sheet: SpriteSheet,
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
    /// Authored back/side bodies, back/side skulls and hair, non-walk front
    /// poses and the side tool set. Kept out of the legacy 64 x 16 sheet so
    /// that contract and the existing goldens stay intact.
    pub humanoid_views: SpriteSheet,
    pub ground_details: SpriteSheet,
    /// Dedicated combustion sheet: flames, crown/ground fire, embers, smoke,
    /// ember beds and burnt-ground overlays (see the budget comment above).
    pub fire: SpriteSheet,

    /// Two street-lamp cells: dark unlit post and warm lit post. Kept out of
    /// the ground-detail and fire sheets so both keep their exact budgets.
    pub street_lamps: SpriteSheet,

    /// Ruins (kind x material x tone x cause x decay) plus standalone remnants
    /// (graves, bundles, tipped cart, plague warnings) in one 32 x 32 sheet.
    pub remnants: SpriteSheet,

    /// Five domestic livestock kinds x adult/young x four walk frames, packed
    /// into one 160 x 80 texture. Built once with the rest of the sprite atlas.
    pub livestock: LivestockAtlas,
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
        debug_assert_eq!(CONSTRUCTION_STAGE_FRAMES, 2160);
        debug_assert!(CONSTRUCTION_STAGE_FRAMES <= CONSTRUCTION_SHEET_FRAMES);
        debug_assert!(
            CONSTRUCTION_SHEET_FRAMES - CONSTRUCTION_STAGE_FRAMES >= 48,
            "construction stage sheet lost its headroom"
        );
        debug_assert!(HUMAN_SHEET_FRAMES <= HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS);
        debug_assert!(HUMAN_VIEW_USED_FRAMES <= HUMAN_VIEW_SHEET_FRAMES);
        debug_assert_eq!(HUMAN_VIEW_COLS, 64);
        debug_assert_eq!(HUMAN_VIEW_ROWS, 51);
        debug_assert_eq!(HUMAN_VIEW_USED_FRAMES, 3250);
        debug_assert_eq!(
            HUMAN_OUTFIT_TAIL_FRAMES,
            crate::ui::outfit_variants::OUTFIT_ATLAS_FRAMES
        );
        debug_assert!(
            HUMAN_OUTFIT_TAIL_FRAMES <= crate::ui::outfit_variants::OUTFIT_ATLAS_FRAME_BUDGET
        );
        debug_assert!(GroundDetail::ALL.len() <= DETAIL_SHEET_FRAMES);
        debug_assert_eq!(LAMP_SHEET_FRAMES, 2);
        debug_assert_eq!(RUIN_FRAMES, 2112);
        debug_assert!(REMNANT_BASE + REMNANT_FRAMES <= REMNANT_SHEET_FRAMES);

        let outline = [18, 16, 22, 255];
        // Creatures use a warm, hue-shifted ink instead of near-black. At the
        // 8-14 px on-screen sizes a pure black 1 px ring eats the silhouette
        // and turns small fauna/citizens into dark blobs.
        let creature_outline = [54, 42, 42, 255];

        // 1. Wildlife 18x16 sprites: one packed 14 x 4 gait sheet plus the two
        // legacy portrait textures per species (frames 0/2, the contact and
        // passing poses, so the inspector still animates).
        // Bounded atlas cells, indexed by `Species::index()`:
        //   0 Deer, 1 Bison, 2 Boar, 3 Wolf, 4 Bear, 5 Eagle, 6 Fish,
        //   7 Hare, 8 Elk, 9 Fox, 10 Cougar, 11 Vulture, 12 Seal, 13 Crab.
        let wildlife_sheet = build_wildlife_sheet(ctx, creature_outline);
        let wildlife_pose_sheet = build_wildlife_pose_sheet(ctx, creature_outline);
        let species_list = Species::ALL;
        let mut wildlife = Vec::with_capacity(species_list.len());
        for (si, &sp) in species_list.iter().enumerate() {
            let f0 =
                make_animal_sprite(sp, 0, creature_outline).to_texture(ctx, &format!("w_{}_0", si));
            let f2 =
                make_animal_sprite(sp, 2, creature_outline).to_texture(ctx, &format!("w_{}_2", si));
            wildlife.push([f0, f2]);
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
        let humanoid_views = build_humanoid_view_sheet(ctx, creature_outline);
        let ground_details = build_ground_detail_sheet(ctx, outline);
        let fire = build_fire_sheet(ctx);
        let street_lamps = build_street_lamp_sheet(ctx, outline);

        let remnants = build_remnant_sheet(ctx, outline);
        let livestock = LivestockAtlas::build(ctx);

        Self {
            wildlife,
            wildlife_sheet,
            wildlife_pose_sheet,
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
            humanoid_views,
            ground_details,
            fire,
            street_lamps,
            remnants,
            livestock,
        }
    }

    pub fn wildlife_tex(&self, sp: Species, frame: usize) -> &TextureHandle {
        let idx = sp.index();
        debug_assert!(
            idx < self.wildlife.len(),
            "wildlife atlas cell out of range"
        );
        &self.wildlife[idx.min(self.wildlife.len() - 1)][frame % 2]
    }

    /// Packed four-frame gait frame for a species. `frame` is wrapped, so a
    /// caller can pass a monotonically increasing phase counter.
    pub fn wildlife_frame(&self, sp: Species, frame: usize) -> SpriteFrame<'_> {
        self.wildlife_sheet
            .frame(wildlife_frame_index(sp, frame))
    }

    /// Two-cell behaviour pose (graze/alert/run/stalk/soar/rest/follow).
    pub fn wildlife_pose(
        &self,
        sp: Species,
        pose: WildlifePose,
        frame: usize,
    ) -> SpriteFrame<'_> {
        self.wildlife_pose_sheet
            .frame(wildlife_pose_frame_index(sp, pose, frame))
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
            BuildingStage::Complete => self.building_variant_explicit(kind, material, cult, wealth),
            _ => {
                let family = ConstructionFamily::from_material(material);
                self.construction_stages
                    .frame(construction_frame_index(stage, kind, family, cult, wealth))
            }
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

    /// Role/era headwear. Every era/role combination currently has a style;
    /// `None` remains part of the API for future uncovered roles.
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
    pub fn humanoid_garment(&self, climate: ClimateBand, season: Season) -> SpriteFrame<'_> {
        self.humanoid_parts.frame(
            HUMAN_GARMENT_BASE
                + humanoid_garment_index(climate, season).min(HUMAN_GARMENT_FRAMES - 1),
        )
    }

    /// Disaster residue; `Clean` returns `None` so no extra quad is submitted.
    pub fn humanoid_disaster(&self, overlay: DisasterOverlay) -> Option<SpriteFrame<'_>> {
        overlay.atlas_index().map(|slot| {
            self.humanoid_parts
                .frame(HUMAN_DISASTER_BASE + slot.min(HUMAN_DISASTER_FRAMES - 1))
        })
    }

    /// Authored back body (north view) for the same outfit and walk frame.
    pub fn humanoid_back_body(
        &self,
        era: TechEra,
        cult: CultureStyle,
        role: CitizenRole,
        wealth: WealthTier,
        frame: usize,
    ) -> SpriteFrame<'_> {
        let outfit = humanoid_outfit_index(era_visual_tier(era), cult, role, wealth);
        self.humanoid_views
            .frame(humanoid_view_body_index(BodyView::Back, outfit, frame))
    }

    /// Authored east-facing profile body. West flips this cell.
    pub fn humanoid_side_body(
        &self,
        era: TechEra,
        cult: CultureStyle,
        role: CitizenRole,
        wealth: WealthTier,
        frame: usize,
    ) -> SpriteFrame<'_> {
        let outfit = humanoid_outfit_index(era_visual_tier(era), cult, role, wealth);
        self.humanoid_views
            .frame(humanoid_view_body_index(BodyView::Side, outfit, frame))
    }

    /// One authored non-walk front pose (idle, carry, work, cradle, slump).
    pub fn humanoid_front_pose(
        &self,
        era: TechEra,
        cult: CultureStyle,
        role: CitizenRole,
        wealth: WealthTier,
        pose: FrontPose,
    ) -> SpriteFrame<'_> {
        let outfit = humanoid_outfit_index(era_visual_tier(era), cult, role, wealth);
        self.humanoid_views
            .frame(humanoid_view_pose_index(outfit, pose))
    }

    /// Back of the skull: no eyes, nose or mouth, tinted with the skin tone.
    pub fn humanoid_back_head(&self, style: usize) -> SpriteFrame<'_> {
        self.humanoid_views
            .frame(HUMAN_VIEW_BACK_HEAD_BASE + style % HUMAN_HEAD_SHAPES)
    }

    /// East-facing profile skull with one eye and an authorial nose.
    pub fn humanoid_side_head(&self, style: usize) -> SpriteFrame<'_> {
        self.humanoid_views
            .frame(HUMAN_VIEW_SIDE_HEAD_BASE + style % HUMAN_HEAD_FRAMES)
    }

    pub fn humanoid_back_hair(&self, style: usize) -> SpriteFrame<'_> {
        self.humanoid_views
            .frame(HUMAN_VIEW_BACK_HAIR_BASE + style % HUMAN_HAIR_FRAMES)
    }

    pub fn humanoid_side_hair(&self, style: usize) -> SpriteFrame<'_> {
        self.humanoid_views
            .frame(HUMAN_VIEW_SIDE_HAIR_BASE + style % HUMAN_HAIR_FRAMES)
    }

    /// Tool drawn in the near hand of the east-facing profile.
    pub fn humanoid_side_tool(
        &self,
        era: TechEra,
        role: CitizenRole,
        has_tool: bool,
        frame: usize,
    ) -> SpriteFrame<'_> {
        self.humanoid_views.frame(
            HUMAN_VIEW_SIDE_TOOL_BASE
                + humanoid_side_tool_index(era_visual_tier(era), role, has_tool, frame),
        )
    }

    /// Shared wooden crate held in front of a profile carry pose.
    pub fn humanoid_carry_prop(&self) -> SpriteFrame<'_> {
        self.humanoid_views.frame(HUMAN_VIEW_CARRY_PROP)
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

    /// Decayed remains of one building kind in a specific material family.
    ///
    /// `decay` is clamped to 0..=2: 0 leaves standing wall stubs and a leaning
    /// roof slab, 1 collapses the walls and flattens the roof, 2 leaves a
    /// foundation outline, rubble and new growth. `cause` changes the
    /// weathering pass (vines, char, smashed blocks or plague ash), and
    /// `culture` selects the warm or cool stone tone. The frame is a 32 x 32
    /// cell, so it registers exactly with `building_variant_explicit`.
    pub fn ruin_frame(
        &self,
        kind: BuildingKind,
        material: BuildingMaterial,
        culture: CultureStyle,
        decay: u8,
        cause: RuinCause,
    ) -> SpriteFrame<'_> {
        self.remnants
            .frame(ruin_frame_index(kind, material, culture, decay, cause))
    }

    /// Standalone aftermath prop: grave, marker, shrouded remains, bones,
    /// luggage bundle, sack pile, tipped cart, dropped tools or plague warning.
    pub fn remnant_frame(&self, kind: RemnantSprite) -> SpriteFrame<'_> {
        self.remnants.frame(remnant_frame_index(kind))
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

    /// One frame of the looping flame animation. Frames wrap, so callers can
    /// feed a monotonically increasing animation counter without checking the
    /// loop length.
    pub fn flame_frame(&self, size: FlameSize, frame: usize) -> SpriteFrame<'_> {
        self.fire.frame(size.base() + frame % size.frame_count())
    }

    /// Forest canopy burning: dark crown below, flames wrapping the foliage.
    pub fn crown_fire_frame(&self, frame: usize) -> SpriteFrame<'_> {
        self.fire.frame(CROWN_FIRE_BASE + frame % CROWN_FIRE_FRAMES)
    }

    /// Low grass/scrub fire: short tongues hugging the ground.
    pub fn ground_fire_frame(&self, frame: usize) -> SpriteFrame<'_> {
        self.fire
            .frame(GROUND_FIRE_BASE + frame % GROUND_FIRE_FRAMES)
    }

    /// Airborne ember/spark particle frame.
    pub fn ember_frame(&self, frame: usize) -> SpriteFrame<'_> {
        self.fire.frame(EMBER_BASE + frame % EMBER_FRAMES)
    }

    /// Smoke puff frame, light grey through to dark soot.
    pub fn smoke_frame(&self, frame: usize) -> SpriteFrame<'_> {
        self.fire.frame(SMOKE_BASE + frame % SMOKE_FRAMES)
    }

    /// Glowing coal bed left behind by a burnt-out flame.
    pub fn ember_bed_frame(&self, frame: usize) -> SpriteFrame<'_> {
        self.fire.frame(EMBER_BED_BASE + frame % EMBER_BED_FRAMES)
    }

    /// Street-lamp cell: the dark post when unlit, warm glass when powered.
    pub fn street_lamp_frame(&self, lit: bool) -> SpriteFrame<'_> {
        self.street_lamps
            .frame(if lit { LAMP_LIT_FRAME } else { LAMP_UNLIT_FRAME })
    }

    /// Burnt-ground overlay for a `Planet::char` byte. Returns `None` at zero
    /// so untouched tiles cost no extra quad.
    pub fn char_overlay(&self, intensity: u8) -> Option<SpriteFrame<'_>> {
        CharOverlay::from_intensity(intensity)
            .map(|variant| self.fire.frame(CHAR_OVERLAY_BASE + variant.index()))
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

/// Four-beat gait offsets in pixels, one entry per animation frame.
///
/// `fore` moves the leading (head-side) pair, `hind` the trailing pair and
/// `stroke` drives wings, tails and crab claws. Species use rotated copies of
/// the same diagonal walk, so deer prance, bison plod, boar scurry, wolves
/// trot and bears lumber without each needing a bespoke animation system.
#[derive(Clone, Copy)]
struct AnimalGait {
    fore: [i32; 4],
    hind: [i32; 4],
    stroke: [i32; 4],
}

const GAIT_FORE: [i32; 4] = [0, 1, 1, 0];
const GAIT_HIND: [i32; 4] = [0, 0, -1, -1];

fn animal_gait(sp: Species) -> AnimalGait {
    // Rotating the canonical diagonal walk changes the beat each species
    // leads with. Phase 0 = prance/trot, 1 = quick scurry, 2 = heavy plod,
    // 3 = lumbering roll.
    let phase = match sp {
        Species::Deer | Species::Wolf | Species::Fox => 0,
        Species::Boar | Species::Hare => 1,
        Species::Bison | Species::Elk => 2,
        Species::Bear | Species::Cougar => 3,
        _ => 0,
    };
    let mut fore = [0; 4];
    let mut hind = [0; 4];
    for i in 0..4 {
        fore[i] = GAIT_FORE[(i + phase) % 4];
        hind[i] = GAIT_HIND[(i + phase) % 4];
    }
    let stroke = match sp {
        // Full four-position wing beat: up, mid-up, down, mid-down.
        Species::Eagle | Species::Vulture => [0, 1, 2, 3],
        // Tail/flipper sweeps through four distinct lateral positions.
        Species::Fish | Species::Seal => [0, 1, 2, -1],
        // Claws rise and fall through four heights.
        Species::Crab => [0, 1, 2, 3],
        _ => [0, 0, 0, 0],
    };
    AnimalGait { fore, hind, stroke }
}

/// Wildlife sprites are authored at 18x16 and keep a transparent ring so the
/// NEAREST-sampled texture never clips the silhouette. Every species gets a
/// bright dorsal rim, a shaded underside and species-specific reads (antlers,
/// hump, tusks, bushy tail, hooked beak, forked tail) so it stays legible at
/// ~8 px and holds up when the inspector draws it 4-8x larger as a portrait.
/// All silhouettes are centred by `PixelCanvas::center_content` after the
/// outline pass, so the transparent margin is even on every side.
/// Authored species body. Pose transforms are applied by `make_animal_sprite`
/// (gait sheet) and `make_animal_pose_sprite` (behaviour sheet) before the
/// outline and centring pass, so a lowered head keeps a clean silhouette.
fn make_animal_body(sp: Species, frame: usize) -> PixelCanvas {
    let mut c = PixelCanvas::new(18, 16);
    let gait = animal_gait(sp);
    let f = frame & (WILDLIFE_WALK_FRAMES - 1);
    let step = gait.fore[f];
    let hind = gait.hind[f];
    let stroke = gait.stroke[f];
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
            let hx = 4 + hind;
            c.fill_rect(hx, 10, 1, 3, dk);
            c.set(hx, 13, hoof);
            c.fill_rect(hx + 1, 10, 1, 2, shade(dk, 0.86));
            let fx = 9 + step;
            c.fill_rect(fx, 10, 1, 3, dk);
            c.set(fx, 13, hoof);
            c.fill_rect(fx + 1, 10, 1, 2, shade(dk, 0.86));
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
            let hx = 3 + hind;
            let fx = 9 + step;
            c.fill_rect(hx, 10, 2, 3, dk);
            c.fill_rect(fx, 10, 2, 3, dk);
            c.hline(hx, hx + 1, 13, shade(dk, 0.7));
            c.hline(fx, fx + 1, 13, shade(dk, 0.7));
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
            let hx = 3 + hind;
            let fx = 8 + step;
            c.fill_rect(hx, 11, 2, 2, dk);
            c.fill_rect(fx, 11, 2, 2, dk);
            c.hline(hx, hx + 1, 12, hoof);
            c.hline(fx, fx + 1, 12, hoof);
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
            let hx = 3 + hind;
            let fx = 9 + step;
            c.fill_rect(hx, 10, 1, 3, dk);
            c.set(hx, 13, paw);
            c.fill_rect(hx + 1, 10, 1, 2, shade(dk, 0.86));
            c.fill_rect(fx, 10, 1, 3, dk);
            c.set(fx, 13, paw);
            c.fill_rect(fx - 1, 10, 1, 2, shade(dk, 0.86));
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
            let hx = 3 + hind;
            let fx = 9 + step;
            c.fill_rect(hx, 10, 2, 3, dk);
            c.fill_rect(fx, 10, 2, 3, dk);
            c.hline(hx, hx + 1, 13, shade(dk, 0.7));
            c.hline(fx, fx + 1, 13, shade(dk, 0.7));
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
            // Four-position wing beat: raised, mid-up, downstroke, mid-down.
            if stroke == 0 {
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
            } else if stroke == 2 {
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
            } else if stroke == 1 {
                c.hline(5, 6, 2, wing);
                c.hline(4, 6, 3, wing);
                c.hline(3, 6, 4, wing);
                c.hline(3, 7, 5, wing);
                c.hline(4, 8, 6, wing);
                c.hline(5, 9, 7, wing);
                c.hline(4, 6, 3, hi);
                c.hline(4, 7, 5, hi);
                c.set(3, 4, dk);
                c.set(9, 7, dk);
            } else {
                c.hline(4, 8, 8, wing);
                c.hline(3, 7, 9, wing);
                c.hline(3, 6, 10, wing);
                c.hline(4, 5, 11, wing);
                c.hline(4, 6, 11, wing);
                c.hline(4, 4, 12, wing);
                c.hline(3, 7, 9, hi);
                c.hline(4, 6, 10, hi);
                c.set(3, 8, dk);
                c.set(8, 10, dk);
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
            c.set(3, 5 + stroke, fin);
            c.set(2, 4 + stroke, dk);
            c.set(2, 6 + stroke, fin);
            c.set(3, 7 + stroke, fin);
            c.set(2, 8 + stroke, fin);
            c.set(2, 9 + stroke, dk);
            c.set(4, 6 + stroke, fin);
            c.set(4, 8 + stroke, fin);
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
            let hx = 3 + hind;
            let fx = 9 + step;
            c.fill_rect(hx, 10, 2, 3, dk);
            c.set(hx, 13, shade(dk, 0.72));
            c.fill_rect(fx, 10, 1, 3, shade(dk, 0.9));
            c.set(fx, 13, shade(dk, 0.72));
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
            let hx = 3 + hind;
            let fx = 9 + step;
            c.fill_rect(hx, 10, 2, 3, dk);
            c.fill_rect(fx, 10, 2, 3, dk);
            c.hline(hx, hx + 1, 13, shade(dk, 0.68));
            c.hline(fx, fx + 1, 13, shade(dk, 0.68));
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
            let hx = 3 + hind;
            let fx = 9 + step;
            c.fill_rect(hx, 10, 1, 3, paw);
            c.fill_rect(fx, 10, 1, 3, paw);
            c.set(hx + 1, 12, dk);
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
            let hx = 4 + hind;
            let fx = 9 + step;
            c.fill_rect(hx, 10, 2, 3, dk);
            c.fill_rect(fx, 10, 2, 3, dk);
            c.hline(hx, hx + 1, 13, shade(dk, 0.7));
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
            // Broad four-position wing beat: raised, mid-up, down, mid-down.
            if stroke == 0 {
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
            } else if stroke == 2 {
                c.hline(3, 8, 9, wing);
                c.hline(2, 7, 10, wing);
                c.hline(3, 6, 11, wing);
                c.hline(4, 5, 12, wing);
                c.hline(3, 8, 9, hi);
                c.hline(4, 7, 10, hi);
                c.set(3, 12, dk);
                c.set(6, 11, dk);
                c.set(8, 9, dk);
            } else if stroke == 1 {
                c.hline(4, 6, 2, wing);
                c.hline(3, 6, 3, wing);
                c.hline(2, 6, 4, wing);
                c.hline(2, 7, 5, wing);
                c.hline(3, 8, 6, wing);
                c.hline(4, 9, 7, wing);
                c.hline(3, 6, 3, hi);
                c.hline(3, 7, 5, hi);
                c.set(2, 4, dk);
                c.set(9, 7, dk);
            } else {
                c.hline(3, 8, 8, wing);
                c.hline(2, 7, 9, wing);
                c.hline(2, 6, 10, wing);
                c.hline(3, 5, 11, wing);
                c.hline(3, 4, 12, wing);
                c.hline(3, 7, 9, hi);
                c.hline(4, 6, 10, hi);
                c.set(2, 8, dk);
                c.set(7, 10, dk);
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
            c.set(4, 5 + stroke, dk);
            c.set(3, 4 + stroke, dk);
            c.set(3, 7 + stroke, dk);
            c.set(2, 8 + stroke, dk);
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
            // Eight jointed legs, shuffling with the gait.
            for (i, x) in [4, 6, 9, 11].into_iter().enumerate() {
                let lift = if (i + f) % 2 == 0 { 0 } else { 1 };
                c.set(x, 10 - lift, dk);
                c.set(x, 11 - lift, shade(dk, 0.85));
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
            // Big claws, rising through four positions.
            c.set(3, 6, claw);
            c.set(2, 6, claw);
            c.set(2, 5 - stroke, claw);
            c.set(13, 6, claw);
            c.set(14, 6, claw);
            c.set(15, 6 - stroke, claw);
            c.set(3, 7, dk);
            c.set(14, 7, dk);
            // Mouth parts.
            c.set(7, 10, dk);
            c.set(8, 10, dk);
        }
    }
    c
}

fn make_animal_sprite(sp: Species, frame: usize, outline: [u8; 4]) -> PixelCanvas {
    let mut c = make_animal_body(sp, frame);
    c.apply_outline(outline);
    c.center_content();
    c
}

/// Per-species anatomy boxes used by the behaviour pose transforms. All
/// coordinates are in the raw 18 x 16 authoring canvas (before outline and
/// centring), so a lowered head can never widen the transparent margin.
struct WildlifePoseRig {
    head: [i32; 4],
    /// Antlers, horns, ears or eye stalks that travel with the head.
    head_extra: Option<[i32; 4]>,
    body: [i32; 4],
    legs: [i32; 4],
    neck_from: (i32, i32),
    neck_to: (i32, i32),
    body_sample: (i32, i32),
    leg_sample: (i32, i32),
    body_bottom: i32,
    foot_y: i32,
    leg_xs: [(i32, i32); 2],
}

fn wildlife_pose_rig(sp: Species) -> WildlifePoseRig {
    match sp {
        Species::Deer => WildlifePoseRig {
            head: [10, 4, 15, 6],
            head_extra: Some([9, 2, 15, 3]),
            body: [2, 5, 10, 10],
            legs: [3, 10, 10, 13],
            neck_from: (9, 8),
            neck_to: (11, 7),
            body_sample: (6, 8),
            leg_sample: (4, 11),
            body_bottom: 10,
            foot_y: 13,
            leg_xs: [(4, 13), (9, 13)],
        },
        Species::Bison => WildlifePoseRig {
            head: [11, 4, 15, 9],
            head_extra: Some([9, 4, 15, 5]),
            body: [2, 5, 12, 10],
            legs: [3, 10, 13, 13],
            neck_from: (10, 8),
            neck_to: (12, 8),
            body_sample: (6, 8),
            leg_sample: (4, 11),
            body_bottom: 10,
            foot_y: 13,
            leg_xs: [(4, 13), (11, 13)],
        },
        Species::Boar => WildlifePoseRig {
            head: [10, 4, 15, 9],
            head_extra: Some([10, 4, 12, 5]),
            body: [2, 6, 9, 10],
            legs: [3, 10, 10, 12],
            neck_from: (9, 9),
            neck_to: (11, 9),
            body_sample: (6, 8),
            leg_sample: (4, 11),
            body_bottom: 10,
            foot_y: 12,
            leg_xs: [(4, 12), (9, 12)],
        },
        Species::Wolf => WildlifePoseRig {
            head: [10, 3, 15, 6],
            head_extra: Some([11, 3, 13, 3]),
            body: [2, 6, 10, 10],
            legs: [3, 10, 10, 13],
            neck_from: (9, 8),
            neck_to: (11, 7),
            body_sample: (6, 8),
            leg_sample: (4, 11),
            body_bottom: 10,
            foot_y: 13,
            leg_xs: [(4, 13), (9, 13)],
        },
        Species::Bear => WildlifePoseRig {
            head: [11, 3, 15, 8],
            head_extra: Some([11, 3, 13, 4]),
            body: [2, 5, 12, 10],
            legs: [3, 10, 12, 13],
            neck_from: (10, 8),
            neck_to: (12, 8),
            body_sample: (6, 8),
            leg_sample: (4, 11),
            body_bottom: 10,
            foot_y: 13,
            leg_xs: [(4, 13), (10, 13)],
        },
        Species::Eagle => WildlifePoseRig {
            head: [12, 5, 15, 8],
            head_extra: Some([12, 5, 13, 5]),
            body: [7, 7, 11, 10],
            legs: [9, 9, 10, 10],
            neck_from: (11, 8),
            neck_to: (13, 8),
            body_sample: (9, 8),
            leg_sample: (9, 10),
            body_bottom: 10,
            foot_y: 10,
            leg_xs: [(9, 10), (10, 10)],
        },
        Species::Fish => WildlifePoseRig {
            head: [10, 5, 13, 8],
            head_extra: None,
            body: [3, 5, 12, 9],
            legs: [3, 10, 3, 10],
            neck_from: (10, 8),
            neck_to: (11, 8),
            body_sample: (8, 8),
            leg_sample: (5, 8),
            body_bottom: 9,
            foot_y: 9,
            leg_xs: [(4, 9), (10, 9)],
        },
        Species::Hare => WildlifePoseRig {
            head: [10, 4, 13, 8],
            head_extra: Some([9, 2, 12, 5]),
            body: [2, 7, 10, 10],
            legs: [3, 10, 10, 13],
            neck_from: (9, 8),
            neck_to: (11, 8),
            body_sample: (6, 9),
            leg_sample: (4, 11),
            body_bottom: 10,
            foot_y: 13,
            leg_xs: [(4, 13), (9, 13)],
        },
        Species::Elk => WildlifePoseRig {
            head: [11, 4, 15, 8],
            head_extra: Some([7, 2, 15, 4]),
            body: [2, 5, 12, 10],
            legs: [3, 10, 12, 13],
            neck_from: (10, 8),
            neck_to: (12, 7),
            body_sample: (6, 8),
            leg_sample: (4, 11),
            body_bottom: 10,
            foot_y: 13,
            leg_xs: [(4, 13), (10, 13)],
        },
        Species::Fox => WildlifePoseRig {
            head: [10, 3, 15, 7],
            head_extra: Some([10, 3, 12, 4]),
            body: [2, 6, 10, 10],
            legs: [3, 10, 10, 13],
            neck_from: (9, 8),
            neck_to: (11, 8),
            body_sample: (6, 8),
            leg_sample: (4, 11),
            body_bottom: 10,
            foot_y: 13,
            leg_xs: [(4, 13), (9, 13)],
        },
        Species::Cougar => WildlifePoseRig {
            head: [11, 4, 15, 8],
            head_extra: Some([11, 4, 13, 4]),
            body: [2, 7, 11, 10],
            legs: [4, 10, 11, 13],
            neck_from: (10, 8),
            neck_to: (12, 8),
            body_sample: (6, 8),
            leg_sample: (5, 11),
            body_bottom: 10,
            foot_y: 13,
            leg_xs: [(5, 13), (10, 13)],
        },
        Species::Vulture => WildlifePoseRig {
            head: [12, 5, 15, 8],
            head_extra: Some([10, 6, 12, 7]),
            body: [7, 8, 11, 10],
            legs: [9, 9, 10, 10],
            neck_from: (11, 9),
            neck_to: (13, 8),
            body_sample: (9, 9),
            leg_sample: (9, 10),
            body_bottom: 10,
            foot_y: 10,
            leg_xs: [(9, 10), (10, 10)],
        },
        Species::Seal => WildlifePoseRig {
            head: [12, 4, 15, 9],
            head_extra: None,
            body: [3, 5, 12, 9],
            legs: [3, 10, 3, 10],
            neck_from: (11, 8),
            neck_to: (13, 8),
            body_sample: (8, 8),
            leg_sample: (4, 8),
            body_bottom: 9,
            foot_y: 9,
            leg_xs: [(4, 9), (10, 9)],
        },
        Species::Crab => WildlifePoseRig {
            head: [5, 3, 10, 4],
            head_extra: None,
            body: [2, 5, 15, 9],
            legs: [4, 9, 12, 12],
            neck_from: (7, 5),
            neck_to: (7, 5),
            body_sample: (7, 7),
            leg_sample: (5, 10),
            body_bottom: 9,
            foot_y: 12,
            leg_xs: [(4, 12), (11, 12)],
        },
    }
}

fn translate_all(c: &mut PixelCanvas, dy: i32) {
    if let Some((x0, y0, x1, y1)) = c.content_bounds() {
        c.translate_rect(x0 as i32, y0 as i32, x1 as i32, y1 as i32, 0, dy);
    }
}

fn draw_pose_line(
    c: &mut PixelCanvas,
    from: (i32, i32),
    to: (i32, i32),
    thick: i32,
    color: [u8; 4],
    rim: [u8; 4],
) {
    let dx = to.0 - from.0;
    let dy = to.1 - from.1;
    let steps = dx.abs().max(dy.abs()).max(1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = from.0 + (dx as f32 * t).round() as i32;
        let y = from.1 + (dy as f32 * t).round() as i32;
        for k in 0..thick {
            c.set(x, y + k, color);
        }
        if y > 0 {
            c.set(x, y - 1, rim);
        }
    }
}

/// Apply one behaviour pose to an authored species body. The body itself is
/// never replaced: heads, necks, legs and carriage move within the same
/// species silhouette, so a grazing deer still reads as a deer.
fn apply_wildlife_pose(c: &mut PixelCanvas, sp: Species, pose: WildlifePose, frame: u8) {
    let rig = wildlife_pose_rig(sp);
    let body_col = c.sample(rig.body_sample.0, rig.body_sample.1);
    let leg_col = c.sample(rig.leg_sample.0, rig.leg_sample.1);
    let rim_col = c.sample(rig.body_sample.0, (rig.body_sample.1 - 1).max(0));
    let body_col = if body_col[3] == 0 {
        [140, 110, 80, 255]
    } else {
        body_col
    };
    let leg_col = if leg_col[3] == 0 { body_col } else { leg_col };
    let rim_col = if rim_col[3] == 0 { body_col } else { rim_col };
    let f = i32::from(frame & 1);

    match pose {
        WildlifePose::Graze => {
            // Fish, seals and crabs bottom-feed by settling their whole body;
            // quadrupeds keep their feet planted and drop only the head.
            if matches!(sp, Species::Fish | Species::Seal | Species::Crab) {
                translate_all(c, 1 + f);
                if sp == Species::Crab {
                    c.hline(4, 11, rig.foot_y + 1, leg_col);
                }
                return;
            }
            let (dx, dy) = match sp {
                Species::Bison => (0, 2),
                Species::Boar => (1, 2),
                Species::Bear => (1, 3),
                Species::Elk => (1, 3),
                Species::Hare => (1, 3),
                Species::Cougar => (1, 3),
                Species::Eagle | Species::Vulture => (0, 3),
                _ => (1, 4),
            };
            // Keep the moved head inside the 18 px cell; the body already owns
            // the left edge and the outline needs one transparent texel.
            let dx = dx.min((15 - rig.head[2]).max(0));
            let chew = if f == 1 { -1 } else { 0 };
            let (dx, dy) = (dx, dy + chew);
            c.translate_rect(
                rig.head[0],
                rig.head[1],
                rig.head[2],
                rig.head[3],
                dx,
                dy,
            );
            if let Some(extra) = rig.head_extra {
                c.translate_rect(extra[0], extra[1], extra[2], extra[3], dx, dy);
            }
            draw_pose_line(
                c,
                rig.neck_from,
                (rig.neck_to.0 + dx, rig.neck_to.1 + dy),
                2,
                body_col,
                rim_col,
            );
            // Nose-to-ground contact: one bright pixel so the pose reads as
            // eating rather than merely looking down.
            c.set(rig.neck_to.0 + dx + 1, rig.neck_to.1 + dy + 1, rim_col);
        }
        WildlifePose::Alert => {
            if matches!(sp, Species::Fish | Species::Seal) {
                translate_all(c, -1 - f);
                return;
            }
            if sp == Species::Crab {
                let lift = 1 + f;
                c.translate_rect(5, 3, 10, 4, 0, -lift);
                c.set(5, 4, leg_col);
                c.set(10, 4, leg_col);
                c.set(5, 5 - lift, [30, 24, 20, 255]);
                c.set(10, 5 - lift, [30, 24, 20, 255]);
                return;
            }
            let lift = (match sp {
                Species::Hare => 2,
                _ => 1,
            } + f)
                .min((rig.head[1] - 2).max(0));
            c.translate_rect(
                rig.head[0],
                rig.head[1],
                rig.head[2],
                rig.head[3],
                0,
                -lift,
            );
            if let Some(extra) = rig.head_extra {
                let extra_lift = lift.min((extra[1] - 2).max(0));
                c.translate_rect(extra[0], extra[1], extra[2], extra[3], 0, -extra_lift);
            }
            draw_pose_line(
                c,
                rig.neck_from,
                (rig.neck_to.0, rig.neck_to.1 - lift),
                2,
                body_col,
                rim_col,
            );
        }
        WildlifePose::Stalk => {
            translate_all(c, 1);
            if sp == Species::Crab {
                // Claws lead, shell stays low.
                c.translate_rect(2, 6, 3, 8, -1, 0);
                c.translate_rect(13, 6, 15, 8, 1, 0);
                return;
            }
            if !matches!(sp, Species::Fish | Species::Seal) {
                c.clear_rect(
                    rig.legs[0],
                    rig.legs[1] + 1,
                    rig.legs[2],
                    rig.legs[3] + 1,
                );
            }
            let forward = match sp {
                Species::Eagle | Species::Vulture => 1,
                Species::Fish | Species::Seal => 1,
                _ => 2,
            };
            c.translate_rect(
                rig.head[0],
                rig.head[1] + 1,
                rig.head[2],
                rig.head[3] + 1,
                forward,
                0,
            );
            if let Some(extra) = rig.head_extra {
                c.translate_rect(
                    extra[0],
                    extra[1] + 1,
                    extra[2],
                    extra[3] + 1,
                    forward,
                    0,
                );
            }
            draw_pose_line(
                c,
                (rig.neck_from.0, rig.neck_from.1 + 1),
                (rig.neck_to.0 + forward, rig.neck_to.1 + 1),
                2,
                body_col,
                rim_col,
            );
            for (x, foot) in rig.leg_xs {
                let top = rig.body_bottom + 2;
                for y in top..=foot {
                    c.set(x, y, leg_col);
                }
                c.set(x, foot + 1, rim_col);
            }
        }
        WildlifePose::Rest => {
            translate_all(c, 2);
            c.clear_rect(
                rig.legs[0],
                rig.legs[1] + 2,
                rig.legs[2],
                rig.legs[3] + 2,
            );
            // Folded legs / belly contact keeps the animal on the ground.
            c.hline(
                rig.body[0] + 1,
                rig.body[2] - 1,
                rig.body_bottom + 2,
                leg_col,
            );
            if sp == Species::Crab {
                c.hline(4, 11, rig.foot_y + 2, leg_col);
            }
            if f == 1 {
                // A single-pixel breath lift on the secondary cell.
                c.hline(
                    rig.body[0] + 2,
                    rig.body[2] - 2,
                    rig.body_bottom + 1,
                    rim_col,
                );
            }
        }
        WildlifePose::Run => {
            // Gallop cell: head and chest reach forward; the legs come from
            // the authored gait cells selected by `wildlife_pose_art_frame`.
            c.translate_rect(
                rig.head[0],
                rig.head[1],
                rig.head[2],
                rig.head[3],
                1,
                0,
            );
            if let Some(extra) = rig.head_extra {
                c.translate_rect(extra[0], extra[1], extra[2], extra[3], 1, 0);
            }
            if !matches!(sp, Species::Fish | Species::Seal | Species::Crab) {
                draw_pose_line(
                    c,
                    rig.neck_from,
                    (rig.neck_to.0 + 1, rig.neck_to.1),
                    2,
                    body_col,
                    rim_col,
                );
            }
        }
        WildlifePose::Follow => {
            // Travel keeps the authored gait silhouette. A one-pixel head lift
            // gives trailing juveniles a readable "looking for the adult" cue
            // only on the secondary cell.
            if f == 1 {
                c.translate_rect(
                    rig.head[0],
                    rig.head[1],
                    rig.head[2],
                    rig.head[3],
                    0,
                    -1,
                );
                if let Some(extra) = rig.head_extra {
                    c.translate_rect(extra[0], extra[1], extra[2], extra[3], 0, -1);
                }
            }
        }
        WildlifePose::Soar => {
            // The authored wing/tail stroke carries the aerial and aquatic
            // glide; ground species use a raised alert head if the matrix is
            // ever asked for an impossible pose.
            if !sp.is_aerial() && !sp.is_aquatic() {
                c.translate_rect(
                    rig.head[0],
                    rig.head[1],
                    rig.head[2],
                    rig.head[3],
                    0,
                    -1,
                );
            }
        }
    }
}

fn wildlife_pose_art_frame(pose: WildlifePose, frame: u8) -> usize {
    match pose {
        WildlifePose::Run => {
            if frame & 1 == 0 {
                1
            } else {
                3
            }
        }
        WildlifePose::Follow => {
            if frame & 1 == 0 {
                0
            } else {
                2
            }
        }
        WildlifePose::Stalk => {
            if frame & 1 == 0 {
                0
            } else {
                2
            }
        }
        WildlifePose::Soar => {
            if frame & 1 == 0 {
                0
            } else {
                2
            }
        }
        WildlifePose::Graze | WildlifePose::Alert | WildlifePose::Rest => 0,
    }
}

fn make_animal_pose_sprite(
    sp: Species,
    pose: WildlifePose,
    frame: u8,
    outline: [u8; 4],
) -> PixelCanvas {
    let base = wildlife_pose_art_frame(pose, frame);
    let mut c = make_animal_body(sp, base);
    apply_wildlife_pose(&mut c, sp, pose, frame);
    c.apply_outline(outline);
    c.anchor_content_bottom(WILDLIFE_CELL_H - 2);
    c.clear_border();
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

    // Front-view hips. A wider pelvis reads as a heavy gait; a narrow one as
    // a measured step. Legs are two pixels wide, so the stride stays at one
    // pixel or the feet cross.
    let (hip_l, hip_r) = match cult {
        CultureStyle::Timberland | CultureStyle::Highland => (4, 10),
        CultureStyle::Sunstone | CultureStyle::Verdant => (5, 9),
    };
    let (leg_l, leg_r, arm) = if frame == 0 {
        (hip_l - 1, hip_r + 1, 0)
    } else {
        (hip_l + 1, hip_r - 1, 1)
    };
    let lift = if cult == CultureStyle::Verdant && frame == 1 {
        1
    } else {
        0
    };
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
    c.fill_rect(leg_l, 15, 2, 5 - lift, pants);
    c.fill_rect(leg_r, 15, 2, 5, pants);
    c.set(leg_l, 15, shade(pants, 1.18));
    c.set(leg_r, 15, shade(pants, 0.9));
    c.set(leg_l, 17, shade(pants, 0.78));
    c.set(leg_r, 17, shade(pants, 0.78));
    c.set(leg_l, 19 - lift, boots);
    c.set(leg_l + 1, 19 - lift, boots);
    c.set(leg_r, 19, boots);
    c.set(leg_r + 1, 19, boots);
    c.set(leg_l, 18 - lift, shade(boots, 1.25));
    c.set(leg_r, 18, shade(boots, 1.25));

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
    c.fill_rect(2, 10 + arm, 2, 4, skin);
    c.fill_rect(12, 10 + (1 - arm), 2, 4, skin);
    c.set(2, 10 + arm, shade(skin, 1.12));
    c.set(12, 10 + (1 - arm), shade(skin, 0.82));
    c.set(3, 13 + arm, shade(skin, 0.9));
    c.set(12, 13 + (1 - arm), shade(skin, 0.9));
    c.set(3, 14 + arm, shade(skin, 1.05));
    c.set(12, 14 + (1 - arm), shade(skin, 1.05));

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
    match kind {
        0 => {
            // Oak: rounded crown, lit leaves, shaded underside, barked trunk.
            let leaf = [28, 108, 42, 255];
            let lit = [92, 176, 72, 255];
            let shade_l = [18, 72, 32, 255];
            let bark = [102, 64, 36, 255];
            let bark_hi = [148, 96, 52, 255];
            let bark_dk = [62, 38, 22, 255];
            for (y, x0, w) in [
                (2, 6, 4),
                (3, 4, 8),
                (4, 3, 10),
                (5, 2, 12),
                (6, 2, 12),
                (7, 2, 12),
                (8, 3, 10),
                (9, 3, 10),
                (10, 4, 8),
            ] {
                c.fill_rect(x0, y, w, 1, if y < 6 { lit } else if y > 8 { shade_l } else { leaf });
            }
            c.set(5, 4, lit);
            c.set(6, 3, [186, 214, 96, 255]);
            c.set(8, 4, [170, 206, 88, 255]);
            c.set(4, 8, shade_l);
            c.set(11, 9, shade_l);
            c.fill_rect(7, 11, 2, 6, bark);
            c.fill_rect(7, 11, 1, 6, bark_hi);
            c.set(8, 13, bark_dk);
            c.set(8, 16, bark_dk);
            c.set(6, 17, bark);
            c.set(9, 17, bark);
            c.set(5, 18, bark_dk);
            c.set(10, 18, bark_dk);
        }
        1 => {
            // Pine: three needle tiers, each with a lit left edge.
            let needle = [22, 78, 48, 255];
            let lit = [64, 138, 78, 255];
            let dark = [12, 48, 34, 255];
            let bark = [86, 54, 32, 255];
            for (top, rows, base_w) in [(1, 4, 3), (4, 4, 5), (7, 5, 7)] {
                for i in 0..rows {
                    let w = 1 + i.min(base_w);
                    let x = 8 - w;
                    c.fill_rect(x, top + i, w * 2, 1, needle);
                    c.set(x, top + i, lit);
                    c.set(x + w * 2 - 1, top + i, dark);
                }
            }
            c.set(8, 1, lit);
            c.fill_rect(7, 12, 2, 6, bark);
            c.set(7, 13, [124, 82, 46, 255]);
            c.set(8, 15, [58, 36, 20, 255]);
            c.set(6, 18, bark);
            c.set(9, 18, bark);
        }
        _ => {
            // Palm: leaning trunk and separate fronds, not a flat green bar.
            let bark = [146, 96, 52, 255];
            let bark_hi = [186, 132, 74, 255];
            let frond = [48, 148, 52, 255];
            let frond_hi = [112, 196, 78, 255];
            for y in 8..18 {
                let lean = (17 - y) / 4;
                c.set(7 + lean, y, bark_hi);
                c.set(8 + lean, y, bark);
            }
            c.set(6, 17, bark);
            c.set(9, 17, [96, 62, 34, 255]);
            // Crown.
            for (x, y) in [(4, 6), (5, 5), (6, 4), (7, 4), (8, 3), (9, 4), (10, 4), (11, 5), (12, 6)] {
                c.set(x, y, frond_hi);
            }
            for (x, y) in [(3, 7), (4, 7), (5, 6), (11, 6), (12, 7), (13, 7)] {
                c.set(x, y, frond);
            }
            for (x, y) in [(3, 8), (4, 8), (12, 8), (13, 8), (2, 6), (14, 6)] {
                c.set(x, y, [28, 108, 44, 255]);
            }
            c.set(7, 5, [92, 58, 32, 255]);
            c.set(8, 5, [168, 92, 48, 255]);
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

fn in_disc(dx: i32, dy: i32, cx: i32, cy: i32, rx: i32, ry: i32) -> bool {
    if rx <= 0 || ry <= 0 {
        return false;
    }
    let x = dx - cx;
    let y = dy - cy;
    x * x * ry * ry + y * y * rx * rx < rx * rx * ry * ry
}

/// Unlit surface colour. The solar view shades the disc itself, so a second
/// light term here used to crush the night side into mud.
fn planet_albedo(body: usize, dx: i32, dy: i32) -> [u8; 3] {
    match body {
        0 => {
            let d2 = dx * dx + dy * dy;
            if d2 < 36 {
                [255, 248, 196]
            } else if d2 < 196 {
                if (dx + dy) % 5 == 0 {
                    [255, 214, 96]
                } else {
                    [255, 176, 48]
                }
            } else if (dx - 8).abs() + (dy + 4).abs() < 6 {
                [255, 236, 160]
            } else {
                [232, 92, 28]
            }
        }
        1 => {
            let rock = [150, 144, 136];
            let craters = [(-7, -2, 4), (6, 5, 3), (1, -8, 2), (-3, 7, 5), (8, -6, 2)];
            for (cx, cy, rad) in craters {
                let r2 = (dx - cx) * (dx - cx) + (dy - cy) * (dy - cy);
                if r2 < rad * rad {
                    let rim = (rad - 1).max(1);
                    return if r2 >= rim * rim {
                        [196, 190, 182]
                    } else {
                        [108, 102, 96]
                    };
                }
            }
            rock
        }
        2 => {
            let band = dy.rem_euclid(6);
            if band <= 1 {
                [244, 214, 150]
            } else if band == 2 {
                [255, 236, 196]
            } else if band <= 4 {
                [214, 164, 86]
            } else {
                [186, 132, 64]
            }
        }
        3 => {
            if dy.abs() > 15 {
                return [236, 244, 250];
            }
            let land = in_disc(dx, dy, -7, 1, 5, 12)
                || in_disc(dx, dy, -4, -8, 3, 4)
                || in_disc(dx, dy, 3, 0, 5, 8)
                || in_disc(dx, dy, 8, -3, 4, 5)
                || in_disc(dx, dy, 9, 8, 3, 2);
            let cloud = (dy == -6 && dx > -4 && dx < 8)
                || (dy == 4 && dx > -10 && dx < 2)
                || (dy == 9 && dx > 2 && dx < 12);
            if cloud {
                [242, 248, 255]
            } else if land {
                if dy > 6 {
                    [168, 176, 86]
                } else if dx < -2 {
                    [46, 132, 58]
                } else {
                    [62, 150, 64]
                }
            } else if dy.abs() > 12 {
                [28, 92, 168]
            } else {
                [24, 86, 176]
            }
        }
        4 => {
            let mare = in_disc(dx, dy, -3, 2, 8, 6);
            let craters = [(7, -5, 3), (-8, -6, 2), (2, 8, 3), (8, 6, 2)];
            for (cx, cy, rad) in craters {
                let r2 = (dx - cx) * (dx - cx) + (dy - cy) * (dy - cy);
                if r2 <= rad * rad {
                    return if r2 + 2 >= rad * rad {
                        [230, 232, 236]
                    } else {
                        [132, 136, 144]
                    };
                }
            }
            if mare {
                [146, 150, 160]
            } else {
                [206, 208, 214]
            }
        }
        5 => {
            if dy.abs() > 15 {
                return [236, 240, 246];
            }
            if (dx - 2).abs() <= 1 && dy > -6 && dy < 8 {
                return [120, 48, 32];
            }
            if in_disc(dx, dy, 6, -4, 4, 3) {
                return [214, 112, 64];
            }
            if (dx + dy) % 7 == 0 {
                [196, 96, 58]
            } else {
                [168, 72, 44]
            }
        }
        6 => {
            if in_disc(dx, dy, 6, 2, 5, 3) {
                return if dy < 2 { [236, 120, 84] } else { [176, 64, 48] };
            }
            match dy.rem_euclid(7) {
                0 | 1 => [236, 214, 176],
                2 => [168, 112, 78],
                3 | 4 => [214, 164, 112],
                5 => [146, 96, 70],
                _ => [196, 148, 108],
            }
        }
        _ => match dy.rem_euclid(5) {
            0 => [244, 226, 176],
            1 | 2 => [214, 184, 122],
            3 => [236, 208, 150],
            _ => [186, 154, 102],
        },
    }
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
            if dx * dx + dy * dy > r * r {
                continue;
            }
            let base = planet_albedo(body_idx, dx, dy);
            c.set(x, y, [base[0], base[1], base[2], 255]);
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

/// Every kind gets its own construction silhouette, including the Barn that
/// shares finished art with FarmPlot.
const ALL_CONSTRUCTION_KINDS: [BuildingKind; CONSTRUCTION_KINDS] = [
    BuildingKind::Hearth,
    BuildingKind::Hut,
    BuildingKind::House,
    BuildingKind::Estate,
    BuildingKind::FarmPlot,
    BuildingKind::Barn,
    BuildingKind::Clinic,
    BuildingKind::Academy,
    BuildingKind::Workshop,
    BuildingKind::Lab,
    BuildingKind::Market,
    BuildingKind::Launchpad,
];

pub const ALL_CULTURES: [CultureStyle; 4] = [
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
/// packed; `Complete` reads from the finished building sheet. Cells are laid
/// out stage -> kind -> family -> culture -> wealth (see
/// `construction_frame_index`) so the worst-case frame count is exactly
/// `CONSTRUCTION_STAGE_FRAMES` (2160) inside a 48 x 46 grid (2208 cells).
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
        for &kind in &ALL_CONSTRUCTION_KINDS {
            for &family in &ConstructionFamily::ALL {
                for &cult in &ALL_CULTURES {
                    for &wealth in &WealthTier::ALL {
                        let idx = construction_frame_index(stage, kind, family, cult, wealth);
                        let canvas =
                            make_construction_stage(stage, kind, family, cult, wealth, outline);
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

/// Builds the dedicated remnants sheet: 2112 ruin frames followed by the 13
/// standalone aftermath props. Cells stay 32 x 32 so ruins and props register
/// with the finished-building grid.
fn build_remnant_sheet(ctx: &egui::Context, outline: [u8; 4]) -> SpriteSheet {
    let width = REMNANT_SHEET_COLS * BUILDING_CELL;
    let height = REMNANT_SHEET_ROWS * BUILDING_CELL;
    let mut data = vec![0_u8; width * height * 4];

    for &kind in &ALL_BUILDING_KINDS {
        for &material in &BuildingMaterial::ALL {
            // Two baked culture tones stand in for the four cultures.
            for tone in 0..RUIN_CULTURE_TONES {
                let cult = ruin_tone_culture(tone);
                for &cause in &RuinCause::ALL {
                    for decay in 0..RUIN_DECAY_LEVELS {
                        let idx = ruin_frame_index(kind, material, cult, decay as u8, cause);
                        let canvas = make_ruin(kind, material, cult, decay as u8, cause, outline);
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
    }
    for &rem in &RemnantSprite::ALL {
        let canvas = make_remnant(rem, outline);
        blit_cell(
            &mut data,
            width,
            height,
            remnant_frame_index(rem),
            BUILDING_CELL,
            BUILDING_CELL,
            &canvas,
        );
    }

    let texture = ctx.load_texture(
        "packed_remnants",
        ColorImage::from_rgba_unmultiplied([width, height], &data),
        TextureOptions::NEAREST,
    );
    SpriteSheet::new(
        texture,
        BUILDING_CELL,
        BUILDING_CELL,
        REMNANT_SHEET_COLS,
        REMNANT_SHEET_ROWS,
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
                    for frame in 0..HUMAN_WALK_FRAMES {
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
                for frame in 0..HUMAN_WALK_FRAMES {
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

fn build_humanoid_view_data(outline: [u8; 4]) -> (Vec<u8>, usize, usize) {
    let width = HUMAN_VIEW_COLS * HUMAN_CELL_W;
    let height = HUMAN_VIEW_ROWS * HUMAN_CELL_H;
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
                    let outfit = humanoid_outfit_index(tier, cult, role, wealth);
                    for frame in 0..HUMAN_WALK_FRAMES {
                        let back = make_humanoid_back_body_layer(
                            tier, cult, role, wealth, frame, outline,
                        );
                        blit_cell(
                            &mut data,
                            width,
                            height,
                            humanoid_view_body_index(BodyView::Back, outfit, frame),
                            HUMAN_CELL_W,
                            HUMAN_CELL_H,
                            &back,
                        );
                        let side = make_humanoid_side_body_layer(
                            tier, cult, role, wealth, frame, outline,
                        );
                        blit_cell(
                            &mut data,
                            width,
                            height,
                            humanoid_view_body_index(BodyView::Side, outfit, frame),
                            HUMAN_CELL_W,
                            HUMAN_CELL_H,
                            &side,
                        );
                    }
                    for pose in FrontPose::ALL {
                        let body = make_humanoid_pose_body_layer(
                            tier, cult, role, wealth, pose, outline,
                        );
                        blit_cell(
                            &mut data,
                            width,
                            height,
                            humanoid_view_pose_index(outfit, pose),
                            HUMAN_CELL_W,
                            HUMAN_CELL_H,
                            &body,
                        );
                    }
                }
            }
        }
    }
    for style in 0..HUMAN_VIEW_BACK_HEAD_FRAMES {
        let head = make_humanoid_back_head_layer(style, outline);
        blit_cell(
            &mut data,
            width,
            height,
            HUMAN_VIEW_BACK_HEAD_BASE + style,
            HUMAN_CELL_W,
            HUMAN_CELL_H,
            &head,
        );
    }
    for style in 0..HUMAN_VIEW_SIDE_HEAD_FRAMES {
        let head = make_humanoid_side_head_layer(style, outline);
        blit_cell(
            &mut data,
            width,
            height,
            HUMAN_VIEW_SIDE_HEAD_BASE + style,
            HUMAN_CELL_W,
            HUMAN_CELL_H,
            &head,
        );
    }
    for style in 0..HUMAN_VIEW_BACK_HAIR_FRAMES {
        let hair = make_humanoid_back_hair_layer(style);
        blit_cell(
            &mut data,
            width,
            height,
            HUMAN_VIEW_BACK_HAIR_BASE + style,
            HUMAN_CELL_W,
            HUMAN_CELL_H,
            &hair,
        );
    }
    for style in 0..HUMAN_VIEW_SIDE_HAIR_FRAMES {
        let hair = make_humanoid_side_hair_layer(style);
        blit_cell(
            &mut data,
            width,
            height,
            HUMAN_VIEW_SIDE_HAIR_BASE + style,
            HUMAN_CELL_W,
            HUMAN_CELL_H,
            &hair,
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
                for frame in 0..HUMAN_WALK_FRAMES {
                    let tool = make_humanoid_side_tool_layer(
                        tier, role, has_tool, frame, outline,
                    );
                    blit_cell(
                        &mut data,
                        width,
                        height,
                        HUMAN_VIEW_SIDE_TOOL_BASE
                            + humanoid_side_tool_index(tier, role, has_tool, frame),
                        HUMAN_CELL_W,
                        HUMAN_CELL_H,
                        &tool,
                    );
                }
            }
        }
    }
    let crate_canvas = make_humanoid_carry_prop_layer(outline);
    blit_cell(
        &mut data,
        width,
        height,
        HUMAN_VIEW_CARRY_PROP,
        HUMAN_CELL_W,
        HUMAN_CELL_H,
        &crate_canvas,
    );
    (data, width, height)
}

fn build_humanoid_view_sheet(ctx: &egui::Context, outline: [u8; 4]) -> SpriteSheet {
    let (data, width, height) = build_humanoid_view_data(outline);
    let texture = ctx.load_texture(
        "packed_humanoid_views",
        ColorImage::from_rgba_unmultiplied([width, height], &data),
        TextureOptions::NEAREST,
    );
    SpriteSheet::new(
        texture,
        HUMAN_CELL_W,
        HUMAN_CELL_H,
        HUMAN_VIEW_COLS,
        HUMAN_VIEW_ROWS,
    )
}

#[inline]
pub fn wildlife_frame_index(sp: Species, frame: usize) -> usize {
    sp.index() * WILDLIFE_WALK_FRAMES + frame % WILDLIFE_WALK_FRAMES
}

/// Packed pose row-major index: row = pose * 2 + cell, column = species.
#[inline]
pub fn wildlife_pose_frame_index(sp: Species, pose: WildlifePose, frame: usize) -> usize {
    let row = pose.index() * WILDLIFE_POSE_FRAMES + frame % WILDLIFE_POSE_FRAMES;
    row * WILDLIFE_POSE_COLS + sp.index()
}

fn build_wildlife_pose_sheet(ctx: &egui::Context, outline: [u8; 4]) -> SpriteSheet {
    let width = WILDLIFE_POSE_COLS * WILDLIFE_CELL_W;
    let height = WILDLIFE_POSE_ROWS * WILDLIFE_CELL_H;
    let mut data = vec![0_u8; width * height * 4];
    for &sp in &Species::ALL {
        for pose in WildlifePose::ALL {
            for frame in 0..WILDLIFE_POSE_FRAMES {
                let canvas = make_animal_pose_sprite(sp, pose, frame as u8, outline);
                blit_cell(
                    &mut data,
                    width,
                    height,
                    wildlife_pose_frame_index(sp, pose, frame),
                    WILDLIFE_CELL_W,
                    WILDLIFE_CELL_H,
                    &canvas,
                );
            }
        }
    }
    let texture = ctx.load_texture(
        "packed_wildlife_poses",
        ColorImage::from_rgba_unmultiplied([width, height], &data),
        TextureOptions::NEAREST,
    );
    SpriteSheet::new(
        texture,
        WILDLIFE_CELL_W,
        WILDLIFE_CELL_H,
        WILDLIFE_POSE_COLS,
        WILDLIFE_POSE_ROWS,
    )
}

fn build_wildlife_sheet(ctx: &egui::Context, outline: [u8; 4]) -> SpriteSheet {
    let width = WILDLIFE_SHEET_COLS * WILDLIFE_CELL_W;
    let height = WILDLIFE_SHEET_ROWS * WILDLIFE_CELL_H;
    let mut data = vec![0_u8; width * height * 4];
    for &sp in &Species::ALL {
        for frame in 0..WILDLIFE_WALK_FRAMES {
            let canvas = make_animal_sprite(sp, frame, outline);
            blit_cell(
                &mut data,
                width,
                height,
                wildlife_frame_index(sp, frame),
                WILDLIFE_CELL_W,
                WILDLIFE_CELL_H,
                &canvas,
            );
        }
    }
    let texture = ctx.load_texture(
        "packed_wildlife_gait",
        ColorImage::from_rgba_unmultiplied([width, height], &data),
        TextureOptions::NEAREST,
    );
    SpriteSheet::new(
        texture,
        WILDLIFE_CELL_W,
        WILDLIFE_CELL_H,
        WILDLIFE_SHEET_COLS,
        WILDLIFE_SHEET_ROWS,
    )
}

/// Two-cell street-lamp sheet: unlit post then lit post. The tiny grid keeps
/// the lamp art independent of every other packed budget.
fn build_street_lamp_sheet(ctx: &egui::Context, outline: [u8; 4]) -> SpriteSheet {
    let width = LAMP_SHEET_COLS * LAMP_CELL_W;
    let height = LAMP_SHEET_ROWS * LAMP_CELL_H;
    let mut data = vec![0_u8; width * height * 4];
    for (frame, lit) in [(LAMP_UNLIT_FRAME, false), (LAMP_LIT_FRAME, true)] {
        let canvas = make_street_lamp_sprite(lit, outline);
        blit_cell(
            &mut data,
            width,
            height,
            frame,
            LAMP_CELL_W,
            LAMP_CELL_H,
            &canvas,
        );
    }
    let texture = ctx.load_texture(
        "packed_street_lamps",
        ColorImage::from_rgba_unmultiplied([width, height], &data),
        TextureOptions::NEAREST,
    );
    SpriteSheet::new(
        texture,
        LAMP_CELL_W,
        LAMP_CELL_H,
        LAMP_SHEET_COLS,
        LAMP_SHEET_ROWS,
    )
}

/// Authored lamp post: a narrow iron post on a small foot, a short arm and a
/// hooded glass lamp. The only difference between variants is the glass colour,
/// so the silhouette stays stable while the light state reads at a glance.
fn make_street_lamp_sprite(lit: bool, outline: [u8; 4]) -> PixelCanvas {
    let mut canvas = PixelCanvas::new(LAMP_CELL_W, LAMP_CELL_H);
    let iron = rgba(52, 49, 56);
    let iron_hi = rgba(86, 82, 92);
    let iron_dark = rgba(30, 29, 34);
    let stone = rgba(64, 61, 64);
    let hood = rgba(42, 40, 46);
    let glass_unlit = rgba(92, 76, 50);
    let glass_unlit_hi = rgba(132, 106, 62);
    let glass_lit = rgba(255, 205, 112);
    let glass_hot = rgba(255, 246, 202);

    // Stone foot, wide enough to read at 1x zoom.
    canvas.fill_rect(3, 16, 6, 2, stone);
    canvas.set(3, 17, iron_dark);
    canvas.set(8, 17, iron_dark);

    // Post with a single lit edge, then the dark base of the shaft.
    canvas.fill_rect(5, 6, 2, 10, iron);
    for y in 6..=15 {
        canvas.set(5, y, iron_hi);
    }
    for y in 10..=15 {
        canvas.set(6, y, iron_dark);
    }

    // Short arm reaching to the lamp head.
    canvas.hline(6, 8, 6, iron);
    canvas.set(8, 5, iron_dark);

    // Hood, glass and lower rim.
    canvas.hline(7, 9, 2, hood);
    canvas.fill_rect(7, 3, 3, 2, if lit { glass_lit } else { glass_unlit });
    if lit {
        canvas.set(8, 3, glass_hot);
        canvas.set(7, 4, glass_hot);
    } else {
        canvas.set(8, 4, glass_unlit_hi);
    }
    canvas.hline(7, 9, 5, hood);

    canvas.apply_outline(outline);
    canvas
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
        // Glazing has a lit pane, a sky reflection and a proper mullion cross.
        // Without these a 3-5 px window reads as a flat coloured rectangle.
        c.fill_rect(x, y, w, 1, shade(glass, 1.16));
        c.fill_rect(x, y + h - 1, w, 1, shade(glass, 0.78));
        c.fill_rect(x + w / 2, y, 1, h, shade(frame, 1.18));
        c.set(
            x + 1,
            y + 1,
            if lit {
                rgba(255, 248, 196)
            } else {
                pal.glass_hi
            },
        );
        if w >= 4 && h >= 4 {
            c.set(x + w - 2, y + h - 2, pal.glass_hi);
        }
    }
    c.fill_rect(x, y + h, w, 1, shade(pal.stone, 0.9));
    if wealth >= WealthTier::Comfortable && w >= 3 {
        // Window box: dark trough, alternating blooms and a small accent.
        c.fill_rect(x, y + h + 1, w, 1, pal.wood_dark);
        for fx in 0..w {
            if (fx + x) % 2 == 0 {
                c.set(x + fx, y + h + 1, pal.leaf);
            }
        }
        c.set(x + w / 2, y + h, pal.accent);
    }
    if wealth == WealthTier::Wealthy && w >= 3 {
        // Carved lintel/pediment crowns the wealthiest windows.
        c.fill_rect(x - 1, y - 2, w + 2, 1, pal.trim);
        c.set(x - 1, y - 3, shade(pal.trim, 0.8));
        c.set(x + w, y - 3, shade(pal.trim, 0.8));
    }
}

fn draw_door(c: &mut PixelCanvas, x: i32, y: i32, w: i32, h: i32, pal: &BuildingPalette) {
    c.fill_rect(x - 1, y - 1, w + 2, h + 1, pal.wood_dark);
    c.fill_rect(x, y, w, h, shade(pal.wood, 0.9));
    if w >= 4 && h >= 5 {
        let panel = shade(pal.wood, 1.16);
        let shadow = shade(pal.wood, 0.72);
        c.fill_rect(x + 1, y + 1, (w / 2 - 1).max(1), (h / 2 - 1).max(1), panel);
        c.fill_rect(x + w / 2 + 1, y + 1, (w - w / 2 - 2).max(1), (h / 2 - 1).max(1), panel);
        c.fill_rect(x + 1, y + h / 2 + 1, (w - 2).max(1), (h - h / 2 - 2).max(1), shadow);
    }
    c.fill_rect(x + w / 2, y, 1, h, pal.wood_dark);
    c.fill_rect(x, y, w, 1, shade(pal.wood, 1.22));
    c.set(x + w - 2, y + h / 2, pal.trim);
    c.fill_rect(x - 1, y + h, w + 2, 1, shade(pal.stone, 0.82));
}

/// One-pixel light on the sky-facing edge and one-pixel shade on the ground
/// edge. Finished buildings and construction stages share it, so a site does
/// not pop to a flatter drawing when the roof goes on.
fn emboss_structure(c: &mut PixelCanvas) {
    let src = c.data.clone();
    let w = c.w;
    let h = c.h;
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 4;
            if src[i + 3] < 200 {
                continue;
            }
            let empty = |nx: i32, ny: i32| {
                nx < 0
                    || ny < 0
                    || nx >= w as i32
                    || ny >= h as i32
                    || src[(ny as usize * w + nx as usize) * 4 + 3] < 128
            };
            let lit = empty(x as i32, y as i32 - 1) || empty(x as i32 - 1, y as i32);
            let shaded = empty(x as i32, y as i32 + 1) || empty(x as i32 + 1, y as i32);
            if lit && !shaded {
                for k in 0..3 {
                    c.data[i + k] = (src[i + k] as u16 + 26).min(255) as u8;
                }
            } else if shaded && !lit {
                for k in 0..3 {
                    c.data[i + k] = (src[i + k] as f32 * 0.68) as u8;
                }
            }
        }
    }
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
    let auger_end = (x + w + 2).min(25);
    c.fill_rect(x + w, y + h - 5, auger_end - (x + w) + 1, 1, pal.metal);
    c.set(auger_end, y + h - 4, pal.metal);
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
    // Hayloft cupola with a weathervane that matches the roof material.
    c.fill_rect(x + w / 2 - 2, y, 4, 3, pal.wall);
    c.fill_rect(x + w / 2 - 3, y - 1, 6, 1, barn_roof);
    c.set(x + w / 2, y + 1, pal.lit);
    c.fill_rect(x + w / 2, y - 4, 1, 3, pal.metal);
    c.fill_rect(x + w / 2 - 2, y - 3, 5, 1, pal.metal);
    c.set(x + w / 2 - 2, y - 4, shade(pal.metal, 1.16));
    c.set(x + w / 2 + 2, y - 2, shade(pal.metal, 0.78));
    // Big braced doors with pale trim.
    c.fill_rect(x + 2, y + 8, w - 4, h - 8, pal.wood_dark);
    c.fill_rect(x + 3, y + 9, w - 6, h - 10, pal.wood);
    // Dark timber bracing, not a bright white X painted over the door.
    let trim = mix(pal.wood, pal.wall_light, 0.24);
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
        c.fill_rect(
            cx - half,
            y + i,
            half * 2,
            1,
            mix(pal.wall_light, pal.metal, 0.22),
        );
    }
    c.fill_rect(x + 1, y, w - 2, 1, shade(pal.wall_light, 1.10));
    c.fill_rect(x + 2, y + h - 1, w - 4, 1, shade(pal.stone, 0.74));
    c.fill_rect(x + w / 2 - 1, y + 2, 1, h - 4, shade(pal.wall, 0.84));
    for (sx, sy) in [(2, 0), (-3, 2), (1, 4)] {
        c.fill_circle(x + w / 2 + sx, y - sy, 2, rgba(216, 222, 232));
        c.set(x + w / 2 + sx, y - sy - 2, rgba(238, 242, 248));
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

    // Poles first so their tips read above the canopy. Tips are clamped
    // inside the 28 px canvas so the outline keeps a transparent safety ring.
    let left_tip = (cx - half_w - 3).max(2);
    let right_tip = (cx + half_w + 3).min(25);
    px_line(c, cx, apex_y - 4, left_tip, base_y + 1, pal.wood_dark);
    px_line(c, cx, apex_y - 4, right_tip, base_y + 1, pal.wood_dark);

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
    for x in [left_tip, right_tip] {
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
            c.fill_rect(
                cx - half,
                base_y - dh + i,
                half * 2 + 1,
                1,
                rgba(44, 34, 28),
            );
        }
        c.fill_rect(cx + 2, base_y - dh, 2, 3, light);
    }
}

/// Rounded brush/twig dome shelter.
fn draw_brush_hut(
    c: &mut PixelCanvas,
    cx: i32,
    base_y: i32,
    r: i32,
    h: i32,
    pal: &BuildingPalette,
) {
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
    px_line(
        c,
        top_x + w - 1,
        base_y - h,
        left + w,
        base_y,
        pal.wood_dark,
    );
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
        c.fill_rect(
            cx - half,
            y,
            half * 2 + 1,
            1,
            shade(pal.wall, 0.88 - i as f32 * 0.02),
        );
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
        c.set(
            x,
            y,
            if i % 2 == 0 {
                pal.stone
            } else {
                shade(pal.stone, 0.74)
            },
        );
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
        let col = if herbs { pal.leaf } else { rgba(154, 72, 58) };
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
        c.fill_rect(
            x,
            y,
            2,
            1,
            if i % 3 == 0 {
                shade(pal.stone, 1.1)
            } else {
                pal.stone
            },
        );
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
        c.fill_rect(
            cx - half,
            y,
            half * 2 + 1,
            2,
            if row % 2 == 0 {
                pal.stone
            } else {
                shade(pal.stone, 0.84)
            },
        );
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
fn draw_hide_awning(
    c: &mut PixelCanvas,
    cx: i32,
    base_y: i32,
    w: i32,
    h: i32,
    pal: &BuildingPalette,
) {
    let left = cx - w / 2;
    c.fill_rect(left, base_y - 3, 1, 3, pal.wood_dark);
    c.fill_rect(left + w - 1, base_y - 3, 1, 3, pal.wood_dark);
    c.fill_rect(left + 1, base_y - h, 1, h - 2, pal.wood_dark);
    c.fill_rect(left + w - 2, base_y - h, 1, h - 2, pal.wood_dark);
    for i in 0..4 {
        c.fill_rect(
            left + i,
            base_y - h - 1 + i,
            w - i * 2,
            1,
            if i % 2 == 0 { pal.wall } else { pal.wall_dark },
        );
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
    c.fill_rect(
        cx - half_w,
        base_y - 1,
        half_w * 2 + 1,
        1,
        shade(pal.stone, 0.78),
    );

    let eave_y = base_y - wall_h + 1;
    for i in 0..roof_h {
        let t = i as f32 / (roof_h.max(1) - 1) as f32;
        let half = ((half_w as f32 + 2.5) * (1.0 - t * 0.88)).round() as i32;
        c.fill_rect(cx - half, eave_y - roof_h + i, half * 2 + 1, 1, pal.roof);
    }
    clad_roof(c, pal.roof, pal, material);
    // Ragged thatch hem, clamped inside the canvas padding.
    for x in ((cx - half_w - 2).max(2))..=((cx + half_w + 2).min(25)) {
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
fn draw_market_stall(
    c: &mut PixelCanvas,
    x: i32,
    base_y: i32,
    w: i32,
    pal: &BuildingPalette,
    thatch: bool,
) {
    c.fill_rect(x, base_y - 7, 1, 7, pal.wood_dark);
    c.fill_rect(x + w, base_y - 7, 1, 7, pal.wood_dark);
    let roof = if thatch { pal.roof } else { pal.wall };
    for i in 0..3 {
        c.fill_rect(
            x - 1 + i,
            base_y - 11 + i,
            w + 3 - i * 2,
            1,
            if i % 2 == 0 { roof } else { shade(roof, 0.86) },
        );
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
        BuildingKind::Hearth => {
            draw_fire_pit(c, 13, 22, pal, true);
            if wealth >= WealthTier::Comfortable {
                draw_drying_rack(c, 2, 24, 6, 7, pal, false);
            }
            if wealth == WealthTier::Wealthy {
                draw_hide_bundle(c, 21, 24, pal);
                c.set(2, 20, pal.trim);
                c.set(3, 20, pal.trim);
            }
        }
        BuildingKind::Hut => {
            match (seed.wrapping_add(wealth.index() as u32)) % 4 {
                0 => draw_hide_tent(c, 14, base_y, 8, 15, pal, seed, true),
                1 => draw_lean_to(c, 14, base_y, 17, 14, pal),
                2 => {
                    draw_brush_hut(c, 13, base_y, 8, 9, pal);
                    draw_fire_pit(c, 21, 23, pal, false);
                }
                _ => {
                    draw_dugout(c, 14, base_y, pal);
                    draw_fire_pit(c, 21, 23, pal, false);
                }
            }
            if wealth >= WealthTier::Comfortable {
                draw_drying_rack(c, 2, base_y, 7, 9, pal, false);
            }
            if wealth == WealthTier::Wealthy {
                // A clan banner and a second drying rack mark the headman's hut.
                draw_banner(c, 21, 8, pal);
                draw_drying_rack(c, 22, base_y, 3, 6, pal, true);
                c.set(3, 14, pal.trim);
            }
        }
        BuildingKind::House => {
            draw_hide_tent(c, 11, base_y, 9, 17, pal, seed, true);
            draw_lean_to(c, 20, base_y, 9, 9, pal);
            if wealth >= WealthTier::Comfortable {
                draw_fence(c, 2, 26, 8, pal);
            }
            if wealth == WealthTier::Wealthy {
                draw_drying_rack(c, 2, 24, 4, 6, pal, true);
                c.set(2, 16, pal.trim);
                c.set(19, 16, pal.trim);
            }
        }
        BuildingKind::Estate => {
            draw_hide_tent(c, 14, base_y, 10, 18, pal, seed, true);
            draw_hide_tent(c, 5, base_y, 3, 8, pal, seed + 3, false);
            draw_hide_tent(c, 22, base_y, 3, 8, pal, seed + 7, false);
            draw_banner(c, 21, 6, pal);
            if wealth >= WealthTier::Comfortable {
                draw_drying_rack(c, 2, 24, 4, 7, pal, false);
            }
            if wealth == WealthTier::Wealthy {
                draw_basket(c, 20, 24, pal);
                c.set(22, 17, pal.trim);
                c.set(23, 18, pal.trim);
            }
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
            draw_fire_pit(c, 22, 23, pal, false);
            if wealth >= WealthTier::Comfortable {
                draw_basket(c, 2, 24, pal);
            }
            if wealth == WealthTier::Wealthy {
                draw_fire_pit(c, 6, 23, pal, false);
                c.set(3, 16, pal.trim);
            }
        }
        BuildingKind::Academy => {
            draw_stone_ring(c, 14, 22, 8, pal);
            draw_fire_pit(c, 14, 22, pal, true);
            draw_totem(c, 5, base_y, pal, true);
            c.fill_rect(20, 22, 4, 2, pal.stone);
        }
        BuildingKind::Workshop => {
            draw_lean_to(c, 12, base_y, 15, 10, pal);
            draw_knapping_stone(c, 19, 24, pal);
        }
        BuildingKind::Lab => {
            draw_hide_tent(c, 11, base_y, 7, 14, pal, seed, true);
            draw_charm_pole(c, 21, base_y, pal);
            draw_fire_pit(c, 21, 23, pal, false);
        }
        BuildingKind::Launchpad => {
            draw_stone_ring(c, 14, 20, 9, pal);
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
            if wealth >= WealthTier::Comfortable {
                draw_drying_rack(c, 3, 24, 6, 7, pal, true);
            }
            if wealth == WealthTier::Wealthy {
                draw_basket(c, 21, 25, pal);
                c.set(21, 18, pal.trim);
                c.set(22, 19, pal.trim);
            }
        }
        BuildingKind::Hut => draw_wattle_hut(c, 14, base_y, 7, 9, 8, pal, seed, true),
        BuildingKind::House => {
            draw_wattle_hut(c, 12, base_y, 7, 10, 9, pal, seed, true);
            draw_well(c, 18, base_y, pal);
            draw_fence(c, 2, 26, 7, pal);
        }
        BuildingKind::Estate => {
            draw_longhouse(c, pal, seed);
            draw_fence(c, 2, 27, 24, pal);
            draw_banner(c, 21, 5, pal);
        }
        BuildingKind::FarmPlot => {
            draw_primitive_field(c, pal, wealth, seed, true);
            draw_granary(c, 4, 13, 6, 7, pal);
        }
        BuildingKind::Barn => {
            draw_granary(c, 6, base_y, 9, 12, pal);
            draw_basket(c, 18, base_y, pal);
            draw_basket(c, 20, base_y, pal);
            draw_fence(c, 17, 26, 8, pal);
        }
        BuildingKind::Clinic => {
            draw_wattle_hut(c, 11, base_y, 5, 8, 7, pal, seed, true);
            draw_drying_rack(c, 16, base_y, 8, 11, pal, true);
            draw_basket(c, 21, base_y, pal);
            if wealth >= WealthTier::Comfortable {
                draw_basket(c, 2, base_y, pal);
            }
            if wealth == WealthTier::Wealthy {
                draw_fire_pit(c, 12, 23, pal, false);
                c.set(3, 18, pal.trim);
            }
        }
        BuildingKind::Academy => draw_open_pavilion(c, pal),
        BuildingKind::Workshop => draw_kiln_shed(c, pal),
        BuildingKind::Lab => {
            draw_wattle_hut(c, 17, base_y, 5, 8, 7, pal, seed, true);
            draw_stone_ring(c, 7, 22, 5, pal);
            draw_totem(c, 3, base_y, pal, false);
            draw_drying_rack(c, 20, base_y, 5, 9, pal, true);
        }
        BuildingKind::Launchpad => {
            draw_stone_ring(c, 14, 20, 9, pal);
            draw_fire_pit(c, 14, 22, pal, true);
            draw_totem(c, 23, base_y, pal, true);
            draw_cairn(c, 7, base_y, pal);
        }
        BuildingKind::Market => {
            draw_market_stall(c, 2, base_y, 10, pal, true);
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
    add_primitive_wealth_details(c, kind, pal, material, wealth);
}

/// Prosperity dressing shared by both primitive eras. Wealth is expressed with
/// stored food, hanging bundles and ochre/brass accents rather than modern trim
/// so a rich Stone Age camp still reads as Stone Age. Coordinates stay on the
/// ground line and inside the canvas so every addition is attached and padded.
fn add_primitive_wealth_details(
    c: &mut PixelCanvas,
    _kind: BuildingKind,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
) {
    if wealth == WealthTier::Humble {
        return;
    }
    // Every prosperous household keeps a covered grain/berry basket by the
    // door. The same footprint is used in both eras, tinted by the palette.
    draw_basket(c, 2, 24, pal);
    if wealth == WealthTier::Wealthy {
        if material.is_stone_age() {
            draw_hide_bundle(c, 21, 24, pal);
        } else {
            draw_basket(c, 21, 24, pal);
        }
        c.set(2, 17, pal.trim);
        c.set(3, 18, shade(pal.trim, 0.86));
        c.set(6, 22, pal.accent);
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
        // Keep primitive art flat: the +26 emboss highlight pushed Highland's
        // blue accent into the modern-glazing colour band.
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
    add_finish_details(&mut c, kind, &pal, material, wealth, seed);
    add_entrance_identity(&mut c, kind, &pal, wealth);
    emboss_structure(&mut c);
    c.apply_outline(outline);
    c
}

/// Entrance/sign silhouette pass. Six service buildings get a distinctive
/// frontage that survives the 28x28 atlas cell and reads at normal map zoom:
/// porch + plaque for homes, hoist + tool sign for workshops, pennants and
/// produce for markets, an airlock/porthole for labs, churns and hay for barns,
/// and a beacon + service walkway for launchpads. All marks stay inside the
/// 1 px transparent padding ring and never change footprint or reservation.
fn add_entrance_identity(
    c: &mut PixelCanvas,
    kind: BuildingKind,
    pal: &BuildingPalette,
    wealth: WealthTier,
) {
    let cream = rgba(244, 232, 185);
    match kind {
        BuildingKind::House => {
            // Gabled porch canopy, two posts, door lamp and a house-number
            // plaque between the windows.
            c.fill_rect(10, 16, 8, 1, pal.roof_hi);
            c.fill_rect(9, 17, 10, 1, pal.roof_dark);
            c.fill_rect(10, 18, 1, 6, pal.wood);
            c.fill_rect(17, 18, 1, 6, pal.wood);
            c.fill_rect(8, 19, 1, 2, pal.lit);
            c.set(8, 18, shade(pal.lit, 0.72));
            c.fill_rect(12, 14, 4, 2, cream);
            c.set(13, 15, pal.accent);
            c.set(15, 15, pal.accent);
            if wealth >= WealthTier::Comfortable {
                c.set(10, 25, pal.leaf);
                c.set(17, 25, pal.leaf);
            }
        }
        BuildingKind::Workshop => {
            // Hoist beam + hook above the roller door, plus a bolted tool sign.
            c.fill_rect(6, 12, 2, 1, pal.metal);
            c.fill_rect(7, 13, 1, 2, pal.metal);
            c.fill_rect(7, 15, 4, 1, pal.metal);
            c.set(10, 16, pal.metal);
            c.set(10, 17, shade(pal.metal, 0.72));
            c.fill_rect(11, 15, 7, 3, pal.wood_dark);
            c.fill_rect(12, 16, 5, 1, cream);
            c.set(13, 16, pal.accent);
            c.set(15, 16, pal.metal);
            c.fill_rect(5, 22, 3, 1, pal.wood);
            c.fill_rect(5, 23, 2, 1, pal.wood_dark);
        }
        BuildingKind::Market => {
            // Pennant string across the frontage plus barrels of produce.
            for k in 0..5 {
                let x = 5 + k * 4;
                let col = if k % 2 == 0 { pal.accent } else { cream };
                c.set(x, 10, pal.wood_dark);
                c.set(x + 1, 11, col);
                c.set(x + 2, 10, col);
                c.set(x + 3, 11, shade(col, 0.82));
            }
            c.fill_rect(5, 9, 17, 1, pal.wood_dark);
            c.fill_rect(2, 21, 3, 3, pal.wood);
            c.fill_rect(2, 21, 3, 1, shade(pal.wood, 1.22));
            c.set(3, 22, pal.crop_a);
            c.set(3, 20, pal.accent);
            c.fill_rect(23, 22, 2, 2, pal.wood_dark);
            c.set(23, 21, pal.crop_b);
        }
        BuildingKind::Lab => {
            // Clean-room airlock: paired cyan door jambs and a porthole sign.
            c.fill_rect(10, 18, 1, 6, pal.metal);
            c.fill_rect(17, 18, 1, 6, pal.metal);
            c.fill_rect(10, 17, 8, 1, shade(pal.metal, 1.16));
            c.fill_rect(11, 19, 1, 4, pal.glass_hi);
            c.fill_rect(16, 19, 1, 4, pal.glass_hi);
            c.fill_circle(14, 15, 2, pal.metal);
            c.fill_circle(14, 15, 1, pal.glass_hi);
            c.set(13, 14, rgba(240, 252, 255));
            c.fill_rect(2, 22, 2, 2, pal.metal);
            c.set(2, 21, pal.glass_hi);
        }
        BuildingKind::Barn => {
            // Milk churn, hay fork and a spare bale outside the big doors.
            c.fill_rect(7, 20, 2, 4, pal.metal);
            c.fill_rect(7, 19, 2, 1, shade(pal.metal, 1.18));
            c.set(8, 18, pal.metal);
            c.fill_rect(4, 23, 4, 2, pal.crop_b);
            c.fill_rect(4, 23, 4, 1, shade(pal.crop_b, 1.16));
            c.fill_rect(21, 17, 1, 8, pal.wood_dark);
            c.fill_rect(20, 17, 3, 1, pal.wood);
            c.set(19, 17, pal.metal);
            c.set(19, 18, shade(pal.metal, 0.74));
        }
        BuildingKind::Launchpad => {
            // Service walkway, hazard chevrons and a red beacon on the gantry.
            c.fill_rect(9, 12, 6, 1, pal.metal);
            c.fill_rect(9, 11, 1, 2, shade(pal.metal, 0.76));
            c.fill_rect(14, 11, 1, 2, shade(pal.metal, 0.76));
            for k in 0..3 {
                let x = 11 + k * 2;
                c.set(x, 13, pal.trim);
                c.set(x + 1, 14, shade(pal.trim, 0.74));
            }
            c.fill_rect(20, 8, 1, 5, pal.metal);
            c.set(20, 7, rgba(240, 72, 66));
            c.set(19, 8, rgba(255, 176, 92));
            c.fill_rect(2, 20, 2, 2, pal.metal);
            c.set(2, 19, pal.trim);
        }
        _ => {}
    }
}

/// Final authoring pass for finished (non-primitive) buildings. It adds the
/// details that separate architecture from icons at map zoom: ridge caps,
/// chimney/vent stacks, corner quoins, eave brackets, weathervanes, dome ribs,
/// launch cradles and awning fringes. Every addition is attached to existing
/// geometry, so no detached or floating shape enters the atlas.
fn add_finish_details(
    c: &mut PixelCanvas,
    kind: BuildingKind,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    wealth: WealthTier,
    _seed: u32,
) {
    match kind {
        BuildingKind::Hearth => {
            if wealth >= WealthTier::Comfortable {
                // Cordwood stacked against the stone ring.
                c.fill_rect(3, 23, 5, 1, pal.wood_dark);
                c.fill_rect(3, 22, 5, 1, pal.wood);
                c.fill_rect(4, 21, 3, 1, shade(pal.wood, 1.18));
                c.set(3, 24, pal.wood_dark);
            }
            if wealth == WealthTier::Wealthy {
                // Domed clay bread oven and flue: pre-industrial even when the
                // settlement has moved on to masonry materials.
                c.fill_rect(20, 19, 5, 5, pal.wall_dark);
                c.fill_circle(22, 19, 2, pal.wall);
                c.set(21, 18, pal.wall_light);
                c.fill_rect(21, 21, 3, 2, rgba(54, 38, 28));
                c.set(22, 21, pal.lit);
                c.fill_rect(22, 15, 1, 3, pal.stone);
                c.set(22, 14, shade(pal.stone, 0.74));
            }
        }
        BuildingKind::Hut => {
            // Ridge lashings bind the thatch cone to the roof poles.
            for x in [10, 14, 18] {
                c.fill_rect(x, 6, 1, 2, pal.wood_dark);
                c.set(x, 7, shade(pal.wood, 1.22));
            }
            if wealth >= WealthTier::Comfortable {
                c.fill_rect(11, 24, 6, 1, shade(pal.stone, 0.68));
            }
            if wealth == WealthTier::Wealthy {
                c.fill_rect(7, 13, 2, 1, pal.wood_dark);
                c.fill_rect(19, 13, 2, 1, pal.wood_dark);
                c.set(8, 12, pal.wood);
                c.set(19, 12, pal.wood);
            }
        }
        BuildingKind::House => {
            let modern = material.index() >= BuildingMaterial::Concrete.index();
            if modern {
                // Rooftop plant screen and a rail across the parapet.
                c.fill_rect(7, 7, 5, 1, pal.metal);
                c.fill_rect(20, 7, 3, 1, shade(pal.metal, 0.82));
                c.set(9, 6, pal.metal);
                if wealth >= WealthTier::Comfortable {
                    c.fill_rect(6, 12, 16, 1, pal.trim);
                }
            } else {
                // Continuous ridge cap plus a finial on the wealthiest homes.
                c.fill_rect(10, 5, 8, 1, pal.roof_hi);
                c.set(14, 4, shade(pal.roof_hi, 1.08));
                if wealth == WealthTier::Wealthy {
                    c.fill_rect(13, 3, 3, 1, pal.trim);
                    c.set(14, 2, pal.trim);
                }
                // Door threshold and gable bargeboard.
                c.fill_rect(11, 24, 6, 1, shade(pal.stone, 0.7));
                c.set(7, 11, pal.wood_dark);
                c.set(20, 11, pal.wood_dark);
            }
        }
        BuildingKind::Estate => {
            // Quoins and a cornice give the manor its civic weight.
            if wealth >= WealthTier::Comfortable {
                for y in [13, 16, 19, 22] {
                    c.set(3, y, pal.wall_light);
                    c.set(24, y, pal.wall_light);
                    c.set(2, y, shade(pal.stone, 0.8));
                }
                c.fill_rect(3, 11, 22, 1, pal.trim);
            }
            if wealth == WealthTier::Wealthy && material.index() < BuildingMaterial::Concrete.index() {
                c.fill_rect(3, 10, 2, 1, pal.trim);
                c.fill_rect(23, 10, 2, 1, pal.trim);
            }
        }
        BuildingKind::Clinic => {
            // Rooftop vent stack and a fresh-air intake.
            c.fill_rect(9, 7, 2, 2, pal.metal);
            c.fill_rect(8, 6, 4, 1, shade(pal.metal, 0.8));
            c.set(9, 5, pal.metal);
            c.fill_rect(18, 8, 2, 1, pal.metal);
            if wealth >= WealthTier::Comfortable {
                c.set(6, 12, rgba(255, 255, 255));
                c.set(18, 12, rgba(255, 255, 255));
            }
        }
        BuildingKind::Academy => {
            if material.index() < BuildingMaterial::Concrete.index() {
                // Clock hands and a carved pediment over the entrance.
                c.set(19, 6, rgba(50, 44, 38));
                c.set(20, 7, rgba(50, 44, 38));
                if wealth >= WealthTier::Comfortable {
                    c.fill_rect(11, 16, 6, 1, pal.trim);
                }
            }
            if wealth == WealthTier::Wealthy {
                // Gilded bell-tower band; stays inside the top padding.
                c.fill_rect(18, 2, 3, 1, pal.trim);
                c.set(19, 3, pal.metal);
            }
        }
        BuildingKind::Workshop => {
            let arch = IndustrialArchetype::for_variant(material, wealth);
            match arch {
                IndustrialArchetype::Workshop => {
                    if wealth >= WealthTier::Comfortable {
                        c.fill_rect(15, 8, 2, 2, pal.metal);
                        c.fill_rect(14, 7, 4, 1, shade(pal.metal, 0.8));
                        c.set(16, 6, pal.metal);
                    }
                }
                IndustrialArchetype::Factory => {
                    // Maintenance ladder up the near stack.
                    c.fill_rect(3, 4, 1, 9, pal.metal);
                    for y in (5..12).step_by(2) {
                        c.set(4, y, pal.metal);
                    }
                }
                IndustrialArchetype::Mine => {
                    // Ore chute over the cart rails.
                    c.fill_rect(22, 18, 3, 1, pal.metal);
                    c.set(24, 19, shade(pal.metal, 0.8));
                    c.set(23, 20, shade(pal.metal, 0.8));
                }
                IndustrialArchetype::Warehouse => {
                    for x in [7, 15, 23] {
                        c.fill_rect(x, 8, 2, 1, shade(pal.metal, 0.88));
                    }
                }
                IndustrialArchetype::PowerPlant => {
                    c.fill_rect(15, 10, 1, 1, rgba(226, 226, 232));
                    c.fill_rect(16, 9, 1, 1, rgba(238, 238, 244));
                }
            }
        }
        BuildingKind::Lab => {
            // Ribs turn the glass cap into a proper observatory dome, and the
            // ring joint ties it to the lab roof.
            let rib = shade(pal.metal, 0.78);
            draw_line(c, 14, 5, 10, 12, rib);
            draw_line(c, 14, 5, 18, 12, rib);
            c.fill_rect(9, 11, 11, 1, rib);
            c.set(14, 4, pal.glass_hi);
            if wealth == WealthTier::Wealthy {
                c.fill_rect(7, 8, 3, 1, pal.metal);
                c.set(8, 7, pal.trim);
            }
        }
        BuildingKind::Launchpad => {
            // Hold-down cradle: clamps grip the fins and bolt into the pad.
            c.fill_rect(12, 19, 2, 3, shade(pal.metal, 0.82));
            c.fill_rect(19, 19, 2, 3, shade(pal.metal, 0.82));
            c.set(12, 18, pal.trim);
            c.set(20, 18, pal.trim);
            draw_line(c, 10, 22, 12, 20, shade(pal.metal, 0.86));
            draw_line(c, 21, 22, 19, 20, shade(pal.metal, 0.86));
        }
        BuildingKind::Market => {
            // Scalloped awning fringe and a chalkboard price board.
            let cream = if material == BuildingMaterial::SteelGlass {
                pal.glass_hi
            } else {
                rgba(244, 232, 185)
            };
            for stripe in 0..5 {
                let x = 4 + stripe * 4;
                let col = if stripe % 2 == 0 { pal.accent } else { cream };
                c.fill_rect(x, 13, 4, 1, shade(col, 0.78));
                c.set(x + 1, 14, shade(col, 0.9));
            }
            c.fill_rect(1, 22, 3, 4, pal.wood_dark);
            c.fill_rect(2, 22, 2, 3, rgba(46, 48, 42));
            c.set(2, 23, cream);
            c.set(3, 24, pal.accent);
            if wealth == WealthTier::Wealthy {
                c.set(6, 14, rgba(232, 92, 64));
                c.set(9, 15, rgba(236, 194, 74));
            }
        }
        BuildingKind::FarmPlot | BuildingKind::Barn => {}
    }
}

// ===========================================================================
// Per-kind construction stages
// ===========================================================================
//
// Every stage is authored from a small `StageProfile` (footprint, ridge/eave,
// door/window layout, roof family and emblem) plus the structural family. This
// keeps one readable silhouette per building kind while sharing the plumbing:
//
//   Plot        surveyed pad / field bed / launch ring + kind marker
//   Foundation  family footing (timber sill, block course, concrete + rebar)
//   Frame       posts, plates, rafters/trusses/ribs/gantry + scaffolding
//   Walls       partial cladding, openings and the kind's signature facade
//   Roof        finished shell + a half-laid kind-specific roof
//
// Wealth adds gold trim, planters and a banner from Frame onwards; culture
// comes from the shared building palette (accent, roof and flag colours).
// `Complete` never reaches this module: it reuses the finished building frame.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StageShape {
    Round,
    Cottage,
    Gable,
    Manor,
    Field,
    Barn,
    Clinic,
    Academy,
    Workshop,
    Dome,
    Pad,
    Stall,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StageRoofStyle {
    Cone,
    Gable,
    Gambrel,
    Flat,
    Dome,
    Awning,
    Open,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StageEmblem {
    Flame,
    Door,
    Window,
    Banner,
    Crop,
    Hay,
    Cross,
    Book,
    Gear,
    Flask,
    Coin,
    Rocket,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StageRect {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl StageRect {
    const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    fn right(self) -> i32 {
        self.x + self.w
    }

    #[inline]
    fn bottom(self) -> i32 {
        self.y + self.h
    }

    #[inline]
    fn cx(self) -> i32 {
        self.x + self.w / 2
    }

    #[inline]
    fn is_empty(self) -> bool {
        self.w <= 0 || self.h <= 0
    }
}

const NO_WINDOWS: &[StageRect] = &[];

const HUT_WINDOWS: &[StageRect] = &[StageRect::new(9, 15, 3, 3)];
const HOUSE_WINDOWS: &[StageRect] = &[StageRect::new(7, 15, 3, 3), StageRect::new(18, 15, 3, 3)];
const ESTATE_WINDOWS: &[StageRect] = &[
    StageRect::new(5, 14, 3, 3),
    StageRect::new(20, 14, 3, 3),
    StageRect::new(11, 14, 2, 2),
    StageRect::new(16, 14, 2, 2),
];
const CLINIC_WINDOWS: &[StageRect] = &[StageRect::new(6, 16, 3, 3), StageRect::new(19, 16, 3, 3)];
const ACADEMY_WINDOWS: &[StageRect] = &[StageRect::new(6, 16, 3, 3), StageRect::new(19, 17, 2, 2)];
const WORKSHOP_WINDOWS: &[StageRect] = &[StageRect::new(8, 16, 3, 3)];
const LAB_WINDOWS: &[StageRect] = &[StageRect::new(6, 16, 5, 3), StageRect::new(17, 16, 5, 3)];

struct StageProfile {
    shape: StageShape,
    body: StageRect,
    ridge_y: i32,
    eave_y: i32,
    door: StageRect,
    windows: &'static [StageRect],
    roof: StageRoofStyle,
    emblem: StageEmblem,
    tower: Option<StageRect>,
    stack: Option<StageRect>,
    gantry: Option<StageRect>,
}

fn stage_profile(kind: BuildingKind) -> StageProfile {
    let none = StageRect::new(0, 0, 0, 0);
    match kind {
        BuildingKind::Hearth => StageProfile {
            shape: StageShape::Round,
            body: StageRect::new(8, 14, 12, 10),
            ridge_y: 2,
            eave_y: 13,
            door: none,
            windows: NO_WINDOWS,
            roof: StageRoofStyle::Cone,
            emblem: StageEmblem::Flame,
            tower: None,
            stack: None,
            gantry: None,
        },
        BuildingKind::Hut => StageProfile {
            shape: StageShape::Cottage,
            body: StageRect::new(8, 13, 12, 11),
            ridge_y: 5,
            eave_y: 13,
            door: StageRect::new(12, 18, 4, 6),
            windows: HUT_WINDOWS,
            roof: StageRoofStyle::Gable,
            emblem: StageEmblem::Door,
            tower: None,
            stack: None,
            gantry: None,
        },
        BuildingKind::House => StageProfile {
            shape: StageShape::Gable,
            body: StageRect::new(5, 12, 18, 12),
            ridge_y: 4,
            eave_y: 12,
            door: StageRect::new(12, 18, 4, 6),
            windows: HOUSE_WINDOWS,
            roof: StageRoofStyle::Gable,
            emblem: StageEmblem::Window,
            tower: None,
            stack: None,
            gantry: None,
        },
        BuildingKind::Estate => StageProfile {
            shape: StageShape::Manor,
            body: StageRect::new(3, 12, 22, 12),
            ridge_y: 3,
            eave_y: 12,
            door: StageRect::new(12, 18, 4, 6),
            windows: ESTATE_WINDOWS,
            roof: StageRoofStyle::Gable,
            emblem: StageEmblem::Banner,
            tower: Some(StageRect::new(9, 7, 10, 5)),
            stack: None,
            gantry: None,
        },
        BuildingKind::FarmPlot => StageProfile {
            shape: StageShape::Field,
            body: StageRect::new(3, 5, 22, 19),
            ridge_y: 4,
            eave_y: 5,
            door: none,
            windows: NO_WINDOWS,
            roof: StageRoofStyle::Open,
            emblem: StageEmblem::Crop,
            tower: None,
            stack: None,
            gantry: None,
        },
        BuildingKind::Barn => StageProfile {
            shape: StageShape::Barn,
            body: StageRect::new(7, 10, 16, 14),
            ridge_y: 3,
            eave_y: 10,
            door: StageRect::new(11, 18, 6, 6),
            windows: NO_WINDOWS,
            roof: StageRoofStyle::Gambrel,
            emblem: StageEmblem::Hay,
            tower: None,
            stack: None,
            gantry: None,
        },
        BuildingKind::Clinic => StageProfile {
            shape: StageShape::Clinic,
            body: StageRect::new(5, 11, 18, 13),
            ridge_y: 8,
            eave_y: 11,
            door: StageRect::new(13, 19, 3, 5),
            windows: CLINIC_WINDOWS,
            roof: StageRoofStyle::Flat,
            emblem: StageEmblem::Cross,
            tower: None,
            stack: None,
            gantry: None,
        },
        BuildingKind::Academy => StageProfile {
            shape: StageShape::Academy,
            body: StageRect::new(4, 12, 20, 12),
            ridge_y: 5,
            eave_y: 12,
            door: StageRect::new(12, 18, 4, 6),
            windows: ACADEMY_WINDOWS,
            roof: StageRoofStyle::Gable,
            emblem: StageEmblem::Book,
            tower: Some(StageRect::new(17, 3, 5, 9)),
            stack: None,
            gantry: None,
        },
        BuildingKind::Workshop => StageProfile {
            shape: StageShape::Workshop,
            body: StageRect::new(7, 13, 14, 11),
            ridge_y: 7,
            eave_y: 13,
            door: StageRect::new(12, 18, 4, 6),
            windows: WORKSHOP_WINDOWS,
            roof: StageRoofStyle::Gable,
            emblem: StageEmblem::Gear,
            tower: None,
            stack: Some(StageRect::new(20, 4, 3, 9)),
            gantry: None,
        },
        BuildingKind::Lab => StageProfile {
            shape: StageShape::Dome,
            body: StageRect::new(4, 13, 20, 11),
            ridge_y: 5,
            eave_y: 13,
            door: StageRect::new(12, 18, 4, 6),
            windows: LAB_WINDOWS,
            roof: StageRoofStyle::Dome,
            emblem: StageEmblem::Flask,
            tower: None,
            stack: None,
            gantry: None,
        },
        BuildingKind::Market => StageProfile {
            shape: StageShape::Stall,
            body: StageRect::new(5, 14, 18, 10),
            ridge_y: 6,
            eave_y: 14,
            door: none,
            windows: NO_WINDOWS,
            roof: StageRoofStyle::Awning,
            emblem: StageEmblem::Coin,
            tower: None,
            stack: None,
            gantry: None,
        },
        BuildingKind::Launchpad => StageProfile {
            shape: StageShape::Pad,
            body: StageRect::new(2, 21, 24, 4),
            ridge_y: 2,
            eave_y: 21,
            door: none,
            windows: NO_WINDOWS,
            roof: StageRoofStyle::Open,
            emblem: StageEmblem::Rocket,
            tower: None,
            stack: None,
            gantry: Some(StageRect::new(4, 4, 4, 17)),
        },
    }
}

/// Ground, survey and scaffold colours shared by every stage. Structural
/// members (stakes, posts, beams, sills) follow the family so wood, masonry and
/// steel frames read apart even before cladding exists.
struct StageColors {
    dirt: [u8; 4],
    dirt_dark: [u8; 4],
    dirt_light: [u8; 4],
    string: [u8; 4],
    member: [u8; 4],
    member_light: [u8; 4],
    member_dark: [u8; 4],
    scaffold: [u8; 4],
    scaffold_dark: [u8; 4],
    rust: [u8; 4],
}

fn stage_colors(pal: &BuildingPalette, family: ConstructionFamily) -> StageColors {
    let (member, member_light, member_dark) = member_cols(pal, family);
    let (scaffold, scaffold_dark) = if family == ConstructionFamily::Steel {
        (pal.metal, shade(pal.metal, 0.62))
    } else {
        (rgba(150, 110, 64), rgba(98, 70, 40))
    };
    // The cleared pad picks up a faint cast from the structural family: timber
    // sawdust, stone dust or cool industrial grit. This keeps the early Plot
    // and Foundation stages family-readable even where their geometry is
    // otherwise shared.
    let dirt = match family {
        ConstructionFamily::Wood => mix(rgba(108, 82, 54), pal.wood, 0.12),
        ConstructionFamily::Masonry => mix(rgba(108, 82, 54), pal.stone, 0.14),
        ConstructionFamily::Steel => mix(rgba(108, 82, 54), pal.metal, 0.16),
    };
    StageColors {
        dirt,
        dirt_dark: shade(dirt, 0.66),
        dirt_light: shade(dirt, 1.34),
        string: mix(pal.accent, rgba(238, 226, 190), 0.42),
        member,
        member_light,
        member_dark,
        scaffold,
        scaffold_dark,
        rust: rgba(156, 88, 52),
    }
}

#[inline]
fn member_cols(pal: &BuildingPalette, family: ConstructionFamily) -> ([u8; 4], [u8; 4], [u8; 4]) {
    match family {
        ConstructionFamily::Wood => (
            pal.wood,
            mix(pal.wood, rgba(220, 176, 118), 0.45),
            pal.wood_dark,
        ),
        ConstructionFamily::Masonry => (pal.stone, shade(pal.stone, 1.16), shade(pal.stone, 0.68)),
        ConstructionFamily::Steel => (pal.metal, shade(pal.metal, 1.18), shade(pal.metal, 0.66)),
    }
}

/// One 28x28 stage canvas, matching the size of `make_building_variant` so the
/// finished frame and every construction frame share the same footprint.
fn make_construction_stage(
    stage: BuildingStage,
    kind: BuildingKind,
    family: ConstructionFamily,
    cult: CultureStyle,
    wealth: WealthTier,
    outline: [u8; 4],
) -> PixelCanvas {
    let mut c = PixelCanvas::new(28, 28);
    let profile = stage_profile(kind);
    let pal = building_palette(family.stage_material(), cult, wealth);
    let sc = stage_colors(&pal, family);
    match stage {
        BuildingStage::Plot => draw_stage_plot(&mut c, &profile, &pal, family, &sc),
        BuildingStage::Foundation => draw_stage_foundation(&mut c, &profile, &pal, family, &sc),
        BuildingStage::Frame => draw_stage_frame(&mut c, &profile, &pal, family, &sc),
        BuildingStage::Walls => draw_stage_walls(&mut c, &profile, &pal, family, &sc),
        BuildingStage::Roof => draw_stage_roof(&mut c, &profile, &pal, family, &sc),
        // Complete is served by the finished building sheet.
        BuildingStage::Complete => {}
    }
    draw_stage_worker(&mut c, stage, &pal, family, &sc);
    if stage == BuildingStage::Frame {
        draw_stage_material_pallet(&mut c, &pal, family, &sc);
    }
    // Wealth trim paints last so gold caps and planters always read on top of
    // the crew and material pallet.
    draw_wealth_trim(&mut c, stage, &profile, &pal, family, wealth, &sc);
    if !family.stage_material().is_primitive() {
        emboss_structure(&mut c);
    }
    c.apply_outline(outline);
    c
}

/// One readable worker silhouette per stage: surveyor with a flag on the plot,
/// digger on the footing, carpenter/mason/roofer as the shell rises. The large
/// animated crew is a renderer effect; this static figure guarantees the packed
/// stage sheet itself shows that a site is staffed, not abandoned.
fn draw_stage_worker(
    c: &mut PixelCanvas,
    stage: BuildingStage,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let x = 2;
    let base = 24;
    let skin = rgba(214, 168, 128);
    let tunic = match family {
        ConstructionFamily::Wood => rgba(206, 92, 70),
        ConstructionFamily::Masonry => rgba(84, 150, 206),
        ConstructionFamily::Steel => rgba(232, 184, 70),
    };
    // Legs, torso, head and hard hat.
    c.fill_rect(x, base - 2, 1, 2, pal.wood_dark);
    c.fill_rect(x + 2, base - 2, 1, 2, pal.wood_dark);
    c.fill_rect(x, base - 6, 3, 4, tunic);
    c.set(x + 1, base - 7, skin);
    c.fill_rect(x, base - 8, 3, 1, sc.scaffold);
    c.set(x + 1, base - 9, sc.scaffold_dark);
    // Stage tool: survey flag, shovel, hammer or trowel.
    match stage {
        BuildingStage::Plot => {
            c.fill_rect(x + 4, base - 9, 1, 9, pal.wood_dark);
            c.fill_rect(x + 5, base - 9, 3, 2, pal.accent);
            c.set(x + 4, base - 6, sc.string);
        }
        BuildingStage::Foundation => {
            c.fill_rect(x + 4, base - 6, 1, 6, pal.wood_dark);
            c.fill_rect(x + 3, base - 7, 3, 1, pal.metal);
            c.set(x + 3, base - 8, shade(pal.metal, 1.16));
        }
        BuildingStage::Frame => {
            c.fill_rect(x + 4, base - 7, 1, 4, pal.wood);
            c.fill_rect(x + 3, base - 8, 3, 1, pal.metal);
        }
        BuildingStage::Walls => {
            c.fill_rect(x + 4, base - 6, 2, 1, pal.metal);
            c.set(x + 5, base - 7, pal.metal);
            c.set(x + 3, base - 5, pal.wood_dark);
        }
        BuildingStage::Roof => {
            c.fill_rect(x + 4, base - 9, 1, 5, pal.wood);
            c.fill_rect(x + 3, base - 8, 3, 1, pal.metal);
            c.fill_rect(x + 4, base - 4, 1, 2, pal.wood_dark);
        }
        BuildingStage::Complete => {}
    }
}

/// A family-specific pallet waiting beside the frame: sawn lumber, dressed
/// blocks or steel sections. Placed inside the bottom-right padding so it
/// survives the 1 px atlas guard band.
fn draw_stage_material_pallet(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    _sc: &StageColors,
) {
    match family {
        ConstructionFamily::Wood => {
            c.fill_rect(20, 22, 5, 1, pal.wood);
            c.fill_rect(20, 23, 4, 1, pal.wood_dark);
            c.fill_rect(21, 21, 3, 1, shade(pal.wood, 1.22));
            c.set(20, 24, pal.wood_dark);
        }
        ConstructionFamily::Masonry => {
            for row in 0..2 {
                for k in 0..2 {
                    c.fill_rect(20 + k * 3 + row, 22 + row * 2, 2, 1, pal.stone);
                }
            }
            c.fill_rect(20, 24, 5, 1, shade(pal.stone, 0.72));
        }
        ConstructionFamily::Steel => {
            c.fill_rect(20, 22, 5, 1, pal.metal);
            c.fill_rect(20, 23, 5, 1, shade(pal.metal, 0.78));
            c.fill_rect(21, 21, 4, 1, pal.wall_light);
            c.set(24, 20, pal.trim);
        }
    }
}

// --- Small shared primitives ------------------------------------------------

fn draw_stake(c: &mut PixelCanvas, x: i32, y: i32, h: i32, sc: &StageColors) {
    c.fill_rect(x, y, 1, h, sc.member_dark);
    c.set(x, y, sc.member_light);
    c.set(x, y + 1, sc.member);
}

fn draw_ground_contact(c: &mut PixelCanvas, sc: &StageColors) {
    c.fill_rect(2, 24, 24, 2, sc.dirt_dark);
    c.fill_rect(3, 24, 22, 1, sc.dirt);
}

fn draw_post(
    c: &mut PixelCanvas,
    x: i32,
    top: i32,
    bottom: i32,
    family: ConstructionFamily,
    pal: &BuildingPalette,
    thick: i32,
) {
    let (member, light, dark) = member_cols(pal, family);
    let thick = thick.max(1);
    c.fill_rect(x, top, thick, bottom - top, dark);
    c.fill_rect(x, top, (thick - 1).max(1), bottom - top, member);
    c.set(x, top, light);
}

fn draw_beam(
    c: &mut PixelCanvas,
    x: i32,
    y: i32,
    w: i32,
    family: ConstructionFamily,
    pal: &BuildingPalette,
) {
    let (member, light, dark) = member_cols(pal, family);
    c.fill_rect(x, y, w, 2, dark);
    c.fill_rect(x, y, w, 1, member);
    c.fill_rect(x, y, w.min(2), 1, light);
}

fn draw_stage_sill(
    c: &mut PixelCanvas,
    x: i32,
    y: i32,
    w: i32,
    pal: &BuildingPalette,
    family: ConstructionFamily,
) {
    match family {
        ConstructionFamily::Wood => {
            c.fill_rect(x, y, w, 2, pal.wood_dark);
            c.fill_rect(x, y, w, 1, pal.wood);
        }
        ConstructionFamily::Masonry => {
            c.fill_rect(x, y, w, 2, pal.stone);
            c.fill_rect(x, y, w, 1, shade(pal.stone, 1.14));
            for bx in (x + 2..x + w).step_by(4) {
                c.set(bx, y + 1, shade(pal.stone, 0.74));
            }
        }
        ConstructionFamily::Steel => {
            c.fill_rect(x, y, w, 2, pal.metal);
            c.fill_rect(x, y, w, 1, pal.wall_light);
        }
    }
}

/// Door and window holes are painted as dark interiors, not holes, so the
/// stage reads as a building under construction rather than lace.
fn draw_stage_openings(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
) {
    let interior = rgba(38, 33, 30);
    let casing = match family {
        ConstructionFamily::Wood => pal.wood_dark,
        ConstructionFamily::Masonry => shade(pal.stone, 0.7),
        ConstructionFamily::Steel => pal.metal,
    };
    for win in p.windows {
        if win.is_empty() {
            continue;
        }
        c.fill_rect(win.x, win.y, win.w, win.h, interior);
        c.fill_rect(win.x - 1, win.y - 1, win.w + 2, 1, casing);
        if win.w >= 3 {
            c.fill_rect(win.x + win.w / 2, win.y, 1, win.h, casing);
        }
    }
    if !p.door.is_empty() {
        let d = p.door;
        c.fill_rect(d.x, d.y, d.w, d.h, interior);
        c.fill_rect(d.x - 1, d.y - 1, 1, d.h + 1, casing);
        c.fill_rect(d.right(), d.y - 1, 1, d.h + 1, casing);
        c.fill_rect(d.x - 1, d.y - 1, d.w + 2, 1, casing);
    }
}

fn draw_scaffold(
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

fn draw_cross(c: &mut PixelCanvas, x: i32, y: i32, col: [u8; 4]) {
    c.fill_rect(x, y, 3, 1, col);
    c.fill_rect(x, y + 1, 1, 3, col);
}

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

fn draw_book(c: &mut PixelCanvas, x: i32, y: i32, pal: &BuildingPalette) {
    c.fill_rect(x, y, 5, 3, rgba(244, 240, 226));
    c.fill_rect(x + 1, y, 1, 2, rgba(72, 138, 220));
    c.fill_rect(x + 3, y, 1, 2, rgba(104, 166, 236));
    c.fill_rect(x + 2, y, 1, 3, rgba(230, 220, 196));
    c.set(x + 4, y + 2, pal.accent);
}

fn draw_gear(c: &mut PixelCanvas, cx: i32, cy: i32, pal: &BuildingPalette) {
    c.fill_circle(cx, cy, 2, pal.metal);
    c.fill_circle(cx, cy, 1, pal.wood_dark);
    for (dx, dy) in [(0, -3), (0, 3), (-3, 0), (3, 0)] {
        c.set(cx + dx, cy + dy, pal.metal);
    }
}

fn draw_flask(c: &mut PixelCanvas, x: i32, y: i32, pal: &BuildingPalette) {
    c.fill_rect(x + 1, y, 2, 1, rgba(226, 244, 250));
    c.fill_rect(x, y + 1, 4, 1, rgba(84, 196, 224));
    c.fill_rect(x, y + 2, 4, 2, rgba(64, 168, 214));
    c.set(x, y + 1, pal.trim);
}

fn draw_coin(c: &mut PixelCanvas, x: i32, y: i32, pal: &BuildingPalette) {
    c.fill_rect(x, y, 3, 3, pal.trim);
    c.set(x + 1, y + 1, shade(pal.trim, 0.66));
    c.set(x, y, shade(pal.trim, 1.2));
}

fn draw_flame(c: &mut PixelCanvas, cx: i32, cy: i32) {
    c.fill_circle(cx, cy, 2, rgba(238, 104, 34));
    c.set(cx, cy - 1, rgba(255, 206, 78));
    c.set(cx + 1, cy - 2, rgba(255, 246, 172));
}

fn draw_hay(c: &mut PixelCanvas, x: i32, y: i32, pal: &BuildingPalette) {
    c.fill_rect(x, y, 4, 3, pal.crop_b);
    c.fill_rect(x, y, 4, 1, shade(pal.crop_b, 1.14));
    c.fill_rect(x + 1, y, 1, 3, shade(pal.crop_b, 0.78));
    c.fill_rect(x + 3, y, 1, 3, shade(pal.crop_b, 0.78));
}

fn draw_crop_rows(
    c: &mut PixelCanvas,
    x: i32,
    y: i32,
    w: i32,
    rows: i32,
    pal: &BuildingPalette,
    wealth: WealthTier,
    growth: i32,
) {
    for row in 0..rows {
        let ry = y + row * 3;
        c.fill_rect(x, ry + 1, w, 1, shade(pal.soil, 0.62));
        let crop = match (wealth, row % 3) {
            (WealthTier::Humble, _) => pal.crop_b,
            (WealthTier::Comfortable, 0) | (WealthTier::Comfortable, 2) => pal.crop_a,
            (WealthTier::Comfortable, _) => pal.crop_b,
            (WealthTier::Wealthy, 0) => pal.leaf,
            (WealthTier::Wealthy, 1) => pal.crop_b,
            (WealthTier::Wealthy, _) => pal.crop_a,
        };
        c.fill_rect(x, ry, w, growth.max(1), crop);
        for gx in (x..x + w).step_by(3) {
            c.set(gx, ry, shade(crop, 1.18));
        }
    }
}

// --- Stage 0: surveyed plot -------------------------------------------------

fn draw_stage_plot(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    draw_ground_contact(c, sc);
    match p.shape {
        StageShape::Round => draw_round_plot(c, p, pal, family, sc),
        StageShape::Field => draw_field_plot(c, p, pal, family, sc),
        StageShape::Pad => draw_pad_plot(c, p, pal, family, sc),
        _ => draw_rect_plot(c, p, pal, family, sc),
    }
    draw_plot_spoil(c, p, pal, family, sc);
}

fn draw_rect_plot(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    // Footprint widens toward the viewer like a raked building pad.
    let w = (p.body.w + 2).clamp(10, 24);
    let x = (14 - w / 2).max(2);
    for i in 0..7 {
        let y = 19 + i;
        let inset = (i / 2).min(2);
        let col = if i == 0 { sc.dirt_light } else { sc.dirt };
        c.fill_rect(x + inset, y, w - inset * 2, 1, col);
    }
    for rx in (x + 2..x + w - 2).step_by(4) {
        c.fill_rect(rx, 22, 1, 1, sc.dirt_dark);
    }
    // Corner stakes and string outline.
    let x0 = x;
    let x1 = x + w - 1;
    draw_stake(c, x0, 15, 4, sc);
    draw_stake(c, x1, 14, 5, sc);
    draw_stake(c, x0, 21, 4, sc);
    draw_stake(c, x1, 21, 4, sc);
    draw_line(c, x0, 16, x1, 16, sc.string);
    draw_line(c, x0, 22, x1, 22, sc.string);
    draw_line(c, x0, 16, x0, 22, sc.string);
    draw_line(c, x1, 16, x1, 22, sc.string);
    // Culture-accent survey flag.
    let fx = (x1 - 3).max(2);
    c.fill_rect(fx, 11, 4, 2, pal.accent);
    c.set(fx + 3, 12, shade(pal.accent, 0.72));
    // Survey kit: timber boards, stone corner blocks or a metal grid rail.
    match family {
        ConstructionFamily::Wood => {
            c.fill_rect(x + 1, 23, 5, 1, pal.wood);
            c.fill_rect(x + 1, 24, 4, 1, pal.wood_dark);
            c.set(x + 2, 22, pal.wood);
        }
        ConstructionFamily::Masonry => {
            // Stone corner plinths and a low kerb course around the pad.
            for px in [x, (x + w - 2).max(1)] {
                c.fill_rect(px, 21, 2, 3, pal.stone);
                c.set(px, 21, shade(pal.stone, 1.14));
                c.set(px + 1, 23, shade(pal.stone, 0.72));
            }
            for sx in (x..x + w).step_by(5) {
                c.fill_rect(sx, 24, 2, 1, shade(pal.stone, 0.94));
            }
        }
        ConstructionFamily::Steel => {
            // Metal rail, crossed survey tape and anchor tabs.
            c.fill_rect(x, 24, w, 1, pal.metal);
            draw_line(c, x + 1, 24, x + w - 2, 22, sc.rust);
            c.fill_rect(x + 2, 22, 2, 1, pal.trim);
            c.fill_rect((x + w - 4).max(1), 22, 2, 1, pal.trim);
            c.set(x + w / 2, 21, pal.wall_light);
        }
    }
    draw_plot_plan(c, p, sc, x, w);
    draw_plot_marker(c, p, pal, family, sc, x, w);
}

/// Top-view plan lines laid out on the dirt. These make the plot read as the
/// right kind of building before any walls exist (a house gable, a clinic
/// cross, a long barn, a workshop bay + stack, ...).
fn draw_plot_plan(c: &mut PixelCanvas, p: &StageProfile, sc: &StageColors, x: i32, w: i32) {
    let y = 20;
    match p.shape {
        StageShape::Cottage => {
            draw_line(c, x + 4, y, x + 8, y, sc.string);
            draw_line(c, x + 4, y + 2, x + 8, y + 2, sc.string);
            draw_line(c, x + 4, y, x + 4, y + 2, sc.string);
            draw_line(c, x + 8, y, x + 8, y + 2, sc.string);
        }
        StageShape::Gable => {
            // Gable end plan: two roof lines over the wall rectangle.
            draw_line(c, x + 4, y + 1, x + 6, y - 1, sc.string);
            draw_line(c, x + 6, y - 1, x + 8, y + 1, sc.string);
            draw_line(c, x + 4, y + 1, x + 8, y + 1, sc.string);
            draw_line(c, x + 4, y + 1, x + 4, y + 3, sc.string);
            draw_line(c, x + 8, y + 1, x + 8, y + 3, sc.string);
        }
        StageShape::Manor => {
            draw_line(c, x + 2, y, x + w - 3, y, sc.string);
            draw_line(c, x + 2, y + 3, x + w - 3, y + 3, sc.string);
            draw_line(c, x + 2, y, x + 2, y + 3, sc.string);
            draw_line(c, x + w - 3, y, x + w - 3, y + 3, sc.string);
            draw_line(c, x + w / 2, y, x + w / 2, y + 3, sc.string);
        }
        StageShape::Barn => {
            draw_line(c, x + 2, y, x + w - 3, y, sc.string);
            draw_line(c, x + 2, y + 3, x + w - 3, y + 3, sc.string);
            draw_line(c, x + 2, y, x + 2, y + 3, sc.string);
            draw_line(c, x + w - 3, y, x + w - 3, y + 3, sc.string);
            draw_line(c, x + w / 2, y, x + w / 2, y + 3, sc.string);
            draw_line(c, x + 2, y, x + w / 2, y + 3, sc.string);
        }
        StageShape::Clinic => {
            // Cross-shaped string plan, matching the finished red cross.
            draw_line(c, x + 4, y + 1, x + 10, y + 1, sc.string);
            draw_line(c, x + 6, y - 1, x + 6, y + 3, sc.string);
            draw_line(c, x + 8, y - 1, x + 8, y + 3, sc.string);
        }
        StageShape::Academy => {
            draw_line(c, x + 2, y + 1, x + w - 3, y + 1, sc.string);
            draw_line(c, x + 2, y + 3, x + w - 3, y + 3, sc.string);
            draw_line(c, x + 2, y + 1, x + 2, y + 3, sc.string);
            draw_line(c, x + w - 3, y + 1, x + w - 3, y + 3, sc.string);
            // Tower square at the back.
            draw_line(c, x + 7, y - 2, x + 10, y - 2, sc.string);
            draw_line(c, x + 7, y - 2, x + 7, y, sc.string);
            draw_line(c, x + 10, y - 2, x + 10, y, sc.string);
        }
        StageShape::Workshop => {
            draw_line(c, x + 3, y + 1, x + 8, y + 1, sc.string);
            draw_line(c, x + 3, y + 1, x + 3, y + 3, sc.string);
            draw_line(c, x + 8, y + 1, x + 8, y + 3, sc.string);
            draw_line(c, x + 3, y + 3, x + 8, y + 3, sc.string);
            // Chimney square.
            draw_line(c, x + 9, y - 1, x + 11, y - 1, sc.string);
            draw_line(c, x + 11, y - 1, x + 11, y + 1, sc.string);
        }
        StageShape::Stall => {
            draw_line(c, x + 3, y + 2, x + w - 4, y + 2, sc.string);
            c.set(x + 3, y + 1, sc.string);
            c.set(x + w - 4, y + 1, sc.string);
        }
        _ => {}
    }
}

fn draw_plot_marker(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
    x: i32,
    w: i32,
) {
    let left = (x + 1).max(1);
    match p.shape {
        StageShape::Cottage => {
            // Small lumber stack and a peg line for the hut walls.
            c.fill_rect(left, 22, 4, 1, sc.member);
            c.fill_rect(left, 21, 3, 1, sc.member_dark);
        }
        StageShape::Gable => {
            // Two set-out pegs plus a tiny house glyph on the corner board.
            c.fill_rect(left + 1, 22, 1, 2, sc.member_dark);
            c.fill_rect(left + 4, 22, 1, 2, sc.member_dark);
            c.fill_rect(left + 1, 21, 4, 1, sc.member);
            c.fill_rect(left + 1, 19, 5, 2, pal.wall_light);
            c.fill_rect(left + 1, 18, 5, 1, pal.roof);
            c.set(left + 3, 17, pal.roof);
            c.set(left + 3, 20, pal.wood_dark);
        }
        StageShape::Manor => {
            // Twin wing stakes show the wide estate plan.
            draw_stake(c, left, 13, 3, sc);
            draw_stake(c, x + w - 2, 13, 3, sc);
            c.fill_rect(left, 13, 1, 1, pal.trim);
        }
        StageShape::Barn => draw_hay(c, left, 21, pal),
        StageShape::Clinic => {
            // Red cross on a survey board.
            c.fill_rect(left, 20, 6, 4, rgba(238, 242, 246));
            draw_cross(c, left + 2, 21, rgba(224, 52, 62));
        }
        StageShape::Academy => {
            c.fill_rect(left, 20, 6, 4, rgba(244, 240, 226));
            draw_book(c, left + 1, 21, pal);
        }
        StageShape::Workshop => draw_gear(c, left + 2, 22, pal),
        StageShape::Stall => {
            // Two extra stall posts and a produce crate.
            draw_stake(c, x + 3, 19, 4, sc);
            draw_stake(c, x + w - 4, 19, 4, sc);
            c.fill_rect(x + 5, 22, 3, 2, pal.crop_b);
            c.set(x + 6, 21, pal.crop_a);
        }
        _ => {}
    }
    let _ = family;
}

fn draw_round_plot(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    c.fill_circle(14, 21, 8, sc.dirt_dark);
    c.fill_circle(14, 20, 7, sc.dirt);
    c.fill_circle(14, 20, 5, mix(sc.dirt, sc.dirt_light, 0.32));
    for (x, y) in [(9, 22), (11, 24), (18, 21), (19, 18), (14, 25), (13, 17)] {
        c.set(x, y, sc.dirt_dark);
    }
    let ring = ring_points(14, 20, 8, 4, 8);
    for (i, &(x, y)) in ring.iter().enumerate() {
        if i % 2 == 0 {
            draw_stake(c, x, y - 3, 4, sc);
        } else {
            c.set(x, y, sc.member_dark);
        }
    }
    draw_ring_string(c, &ring, sc.string);
    c.fill_rect(18, 12, 4, 2, pal.accent);
    c.set(21, 13, shade(pal.accent, 0.72));
    // A hearth is staked out around the fire bowl, not a wall footprint.
    c.fill_rect(13, 21, 3, 1, shade(pal.stone, 0.78));
    c.set(12, 21, pal.stone);
    c.set(15, 21, pal.stone);
    c.fill_rect(14, 19, 1, 2, pal.wood_dark);
    // The survey kit itself differs by structural family: timber pegs, a
    // stone kerb or a metal grid laid over the cleared pad.
    match family {
        ConstructionFamily::Wood => {
            c.fill_rect(4, 22, 7, 1, pal.wood);
            c.fill_rect(4, 23, 6, 1, pal.wood_dark);
            for x in (7..21).step_by(5) {
                c.fill_rect(x, 23, 2, 1, pal.wood);
            }
        }
        ConstructionFamily::Masonry => {
            for &(x, y) in ring_points(14, 21, 9, 4, 10).iter() {
                c.fill_rect(x - 1, y, 2, 2, pal.stone);
                c.set(x - 1, y, shade(pal.stone, 1.12));
            }
        }
        ConstructionFamily::Steel => {
            c.fill_rect(4, 22, 18, 1, pal.metal);
            c.fill_rect(5, 20, 1, 3, pal.metal);
            c.fill_rect(20, 20, 1, 3, pal.metal);
            c.set(5, 20, sc.rust);
            c.set(20, 20, sc.rust);
            c.set(12, 23, pal.trim);
            c.set(16, 23, pal.trim);
        }
    }
    let _ = p;
}

fn draw_field_plot(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    c.fill_rect(3, 4, 22, 21, shade(pal.soil, 0.78));
    c.fill_rect(4, 5, 20, 19, pal.soil);
    // Shallow furrows, newly turned.
    for row in 0..6 {
        let y = 6 + row * 3;
        c.fill_rect(5, y + 1, 18, 1, shade(pal.soil, 0.62));
        c.set(5, y, pal.crop_a);
        c.set(7, y, pal.crop_b);
    }
    // Perimeter stakes and survey string around the field bed.
    for x in (4..24).step_by(5) {
        draw_stake(c, x, 3, 3, sc);
        draw_stake(c, x, 23, 3, sc);
    }
    draw_line(c, 4, 4, 23, 4, sc.string);
    draw_line(c, 4, 25, 23, 25, sc.string);
    c.fill_rect(21, 1, 4, 2, pal.accent);
    c.set(24, 2, shade(pal.accent, 0.72));
    // Family edging: timber boards, stone kerb or steel raised-bed rail.
    match family {
        ConstructionFamily::Wood => c.fill_rect(3, 23, 22, 1, pal.wood),
        ConstructionFamily::Masonry => {
            c.fill_rect(3, 23, 22, 1, pal.stone);
            for x in (4..23).step_by(3) {
                c.set(x, 23, shade(pal.stone, 1.14));
            }
        }
        ConstructionFamily::Steel => c.fill_rect(3, 23, 22, 1, pal.metal),
    }
    let _ = p;
}

fn draw_pad_plot(
    c: &mut PixelCanvas,
    _p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let pad_col = match family {
        ConstructionFamily::Wood => mix(pal.wall, sc.dirt, 0.42),
        ConstructionFamily::Masonry => pal.wall,
        ConstructionFamily::Steel => pal.wall,
    };
    c.fill_circle(14, 22, 9, shade(pad_col, 0.82));
    c.fill_circle(14, 22, 8, pad_col);
    // Broken hazard ring laid out with survey stakes.
    let ring = ring_points(14, 22, 8, 4, 12);
    for (i, &(x, y)) in ring.iter().enumerate() {
        if i % 2 == 0 {
            draw_stake(c, x, y - 3, 3, sc);
        } else {
            c.set(x, y, pal.trim);
        }
    }
    draw_ring_string(c, &ring, sc.string);
    c.fill_rect(3, 4, 1, 17, sc.member_dark);
    c.fill_rect(4, 3, 3, 1, pal.accent);
    // Gantry anchor pads.
    for (x, y) in [(5, 18), (5, 23), (22, 18), (22, 23)] {
        c.fill_rect(x, y, 2, 2, pal.metal);
        c.set(x, y, pal.trim);
    }
}

fn draw_plot_spoil(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    if matches!(p.shape, StageShape::Field | StageShape::Pad) {
        return;
    }
    match family {
        ConstructionFamily::Wood => {
            c.fill_rect(22, 22, 4, 1, pal.wood);
            c.fill_rect(22, 21, 3, 1, pal.wood_dark);
            c.set(23, 20, mix(pal.wood, rgba(214, 170, 112), 0.4));
        }
        ConstructionFamily::Masonry => {
            c.fill_rect(22, 22, 3, 2, shade(pal.stone, 0.9));
            c.set(23, 21, shade(pal.stone, 1.14));
            c.set(24, 23, shade(pal.stone, 0.7));
        }
        ConstructionFamily::Steel => {
            c.fill_rect(22, 23, 4, 1, sc.rust);
            c.fill_rect(22, 22, 1, 1, sc.rust);
            c.set(25, 22, pal.metal);
        }
    }
}

// --- Stage 1: trench and footing -------------------------------------------

fn draw_stage_foundation(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    draw_ground_contact(c, sc);
    match p.shape {
        StageShape::Round => draw_round_foundation(c, p, pal, family, sc),
        StageShape::Field => draw_field_foundation(c, p, pal, family, sc),
        StageShape::Pad => draw_pad_foundation(c, p, pal, family, sc),
        StageShape::Dome => draw_dome_foundation(c, p, pal, family, sc),
        _ => draw_rect_foundation(c, p, pal, family, sc),
    }
    draw_foundation_marker(c, p, pal, family, sc);
}

fn draw_rect_foundation(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let x = p.body.x;
    let w = p.body.w;
    let y = (p.body.bottom() - 4).max(19);
    // Open trench with a darker floor.
    c.fill_rect(x - 1, y, w + 2, 4, sc.dirt_dark);
    c.fill_rect(x, y + 1, w, 2, shade(sc.dirt_dark, 0.74));
    match family {
        ConstructionFamily::Wood => {
            // Rough fieldstone footing laid in the trench.
            let mut fx = x;
            while fx < x + w {
                let sw = ((fx.wrapping_mul(7).wrapping_add(w)) % 3 + 2).min(x + w - fx);
                c.fill_rect(fx, y + 1, sw, 3, mix(pal.stone, sc.dirt, 0.18));
                c.set(fx, y + 1, shade(pal.stone, 1.12));
                fx += sw.max(1);
            }
            // Timber sill on the stones, ends proud of the footprint.
            c.fill_rect(x - 1, y - 1, w + 2, 2, pal.wood);
            c.fill_rect(
                x - 1,
                y - 1,
                w + 2,
                1,
                mix(pal.wood, rgba(214, 170, 112), 0.35),
            );
            c.fill_rect(x - 1, y, w + 2, 1, pal.wood_dark);
            c.fill_rect(x, y - 4, 2, 3, pal.wood_dark);
            c.fill_rect(x + w - 2, y - 4, 2, 3, pal.wood_dark);
            c.set(x, y - 4, pal.wood);
            c.set(x + w - 2, y - 4, pal.wood);
        }
        ConstructionFamily::Masonry => {
            // Dressed block footing with staggered joints.
            c.fill_rect(x, y, w, 4, pal.wall);
            c.fill_rect(x, y, w, 1, pal.wall_light);
            c.fill_rect(x, y + 3, w, 1, pal.wall_dark);
            for bx in (x + 3..x + w).step_by(5) {
                c.fill_rect(bx, y, 1, 2, pal.wall_dark);
            }
            for bx in (x + 1..x + w).step_by(5) {
                c.fill_rect(bx, y + 2, 1, 1, pal.wall_dark);
            }
            // First courses rising at both corners.
            c.fill_rect(x, y - 3, 3, 3, pal.wall);
            c.fill_rect(x + w - 3, y - 3, 3, 3, pal.wall);
            c.fill_rect(x, y - 3, 3, 1, pal.wall_light);
            c.fill_rect(x + w - 3, y - 3, 3, 1, pal.wall_light);
            c.fill_rect(x, y - 1, 3, 1, pal.wall_dark);
            c.fill_rect(x + w - 3, y - 1, 3, 1, pal.wall_dark);
        }
        ConstructionFamily::Steel => {
            // Concrete pad with formwork joints.
            c.fill_rect(x - 1, y, w + 2, 4, pal.wall);
            c.fill_rect(x - 1, y, w + 2, 1, pal.wall_light);
            c.fill_rect(x - 1, y + 3, w + 2, 1, pal.wall_dark);
            for bx in (x + 3..x + w).step_by(5) {
                c.fill_rect(bx, y, 1, 3, pal.wall_dark);
            }
            // Rebar cage and anchor plates.
            for bx in (x + 1..x + w).step_by(4) {
                c.fill_rect(bx, y - 5, 1, 5, sc.rust);
                c.set(bx, y - 5, shade(sc.rust, 1.2));
            }
            c.fill_rect(x, y - 3, w, 1, sc.rust);
            for bx in (x..x + w).step_by(5) {
                c.fill_rect(bx, y - 1, 3, 1, pal.metal);
            }
        }
    }
    // Long barns and wide estates grow extra footings at their wings.
    if p.shape == StageShape::Barn {
        let sx = (p.body.right() + 1).min(23);
        c.fill_rect(sx, y + 1, 4, 3, mix(pal.stone, sc.dirt, 0.2));
        c.fill_rect(sx, y + 1, 4, 1, shade(pal.stone, 1.1));
        c.set(sx + 1, y + 2, pal.metal);
    }
    if p.shape == StageShape::Manor {
        c.fill_rect(x - 1, y - 1, 2, 4, pal.stone);
        c.fill_rect(x + w - 1, y - 1, 2, 4, pal.stone);
    }
}

fn draw_foundation_marker(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    _family: ConstructionFamily,
    sc: &StageColors,
) {
    let x = p.body.x;
    let y = (p.body.bottom() - 4).max(19);
    match p.shape {
        StageShape::Cottage => {
            // Corner sill stub and a small lumber pile for the hut walls.
            let bx = (x + 1).max(1);
            c.fill_rect(bx, y - 2, 4, 1, pal.stone);
            c.fill_rect(bx, y - 4, 3, 2, pal.wood);
            c.set(bx + 3, y - 4, pal.wood_dark);
            c.fill_rect(bx, y - 5, 5, 1, pal.wood);
            c.fill_rect(bx, y - 6, 4, 1, pal.wood_dark);
        }
        StageShape::Gable => {
            // Cornerstone with a tiny house glyph.
            let bx = (x + 1).max(1);
            c.fill_rect(bx, y - 5, 6, 4, pal.wall_light);
            c.fill_rect(bx, y - 6, 6, 1, pal.roof);
            c.set(bx + 2, y - 7, pal.roof);
            c.set(bx + 3, y - 4, pal.wood_dark);
            c.set(bx + 1, y - 3, pal.accent);
        }
        StageShape::Manor => {
            // Twin wing plinth markers.
            let bx = (x + 1).max(1);
            c.fill_rect(bx, y - 3, 3, 3, pal.stone);
            c.fill_rect((p.body.right() - 3).max(1), y - 3, 3, 3, pal.stone);
            c.set(bx, y - 3, pal.trim);
            c.set((p.body.right() - 3).max(1), y - 3, pal.trim);
        }
        StageShape::Clinic => {
            let bx = (x + 1).max(1);
            c.fill_rect(bx, y - 4, 6, 3, rgba(238, 242, 246));
            draw_cross(c, bx + 2, y - 4, rgba(224, 52, 62));
            // Medical supply crate on the footing.
            let cx0 = (x + 10).min(22);
            c.fill_rect(cx0, y - 4, 3, 3, rgba(238, 242, 246));
            draw_cross(c, cx0 + 1, y - 4, rgba(224, 52, 62));
        }
        StageShape::Academy => {
            let bx = (x + 1).max(1);
            c.fill_rect(bx, y - 5, 4, 4, pal.stone);
            draw_book(c, bx, y - 4, pal);
            // Tower cornerstone at the other end of the wide plan.
            let tx = (p.body.right() - 4).max(1);
            c.fill_rect(tx, y - 5, 3, 4, pal.stone);
            c.set(tx, y - 5, pal.trim);
            c.set(tx + 1, y - 3, pal.accent);
        }
        StageShape::Workshop => {
            let bx = (p.body.right() - 4).max(1);
            c.fill_rect(bx, y - 3, 5, 3, pal.stone);
            c.fill_rect(bx + 1, y - 3, 3, 1, shade(pal.stone, 0.68));
            c.set(bx + 2, y - 3, rgba(238, 112, 48));
            draw_gear(c, (x + 3).max(2), y - 3, pal);
        }
        StageShape::Barn => {
            let bx = (x + 1).max(1);
            draw_hay(c, bx, y - 4, pal);
            c.fill_rect(bx, y - 5, 4, 1, pal.wood_dark);
        }
        StageShape::Stall => {
            for px in [x + 2, x + p.body.w - 3] {
                c.fill_rect(px, y - 3, 2, 3, pal.wood_dark);
                c.set(px, y - 3, pal.wood);
            }
            // Market survey: a short awning rail, produce crate and coin.
            c.fill_rect(x + 3, y - 6, 7, 1, pal.accent);
            c.fill_rect(x + 3, y - 5, 7, 1, shade(pal.accent, 0.78));
            draw_crate_stage(c, x + 4, y - 4, 3, 3, pal);
            draw_coin(c, x + 9, y - 4, pal);
        }
        _ => {}
    }
    let _ = sc;
}

fn draw_round_foundation(
    c: &mut PixelCanvas,
    _p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    c.fill_circle(14, 21, 8, sc.dirt_dark);
    c.fill_circle(14, 21, 6, shade(sc.dirt_dark, 0.72));
    match family {
        ConstructionFamily::Wood => {
            // Fieldstone ring with a timber sill ring inside it.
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
            draw_ring_string(c, &ring_points(14, 20, 6, 2, 12), pal.wood);
        }
        ConstructionFamily::Masonry => {
            // Dressed kerb blocks around the fire bowl.
            for (i, &(x, y)) in ring_points(14, 20, 7, 3, 12).iter().enumerate() {
                let col = if i % 2 == 0 { pal.wall } else { pal.wall_light };
                c.fill_rect(x - 1, y - 1, 3, 2, col);
                c.set(x - 1, y + 1, pal.wall_dark);
            }
            c.fill_circle(14, 20, 3, rgba(52, 42, 36));
        }
        ConstructionFamily::Steel => {
            // Concrete ring with anchor bolts.
            c.fill_circle(14, 20, 7, pal.wall);
            c.fill_circle(14, 20, 5, shade(pal.wall, 0.7));
            for (x, y) in ring_points(14, 20, 6, 2, 8) {
                c.set(x, y, pal.metal);
            }
        }
    }
}

fn draw_field_foundation(
    c: &mut PixelCanvas,
    _p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    c.fill_rect(3, 4, 22, 21, shade(pal.soil, 0.78));
    c.fill_rect(4, 5, 20, 19, pal.soil);
    draw_crop_rows(c, 5, 7, 18, 5, pal, WealthTier::Humble, 1);
    match family {
        ConstructionFamily::Wood => {
            // Timber edging and a row of bean poles.
            c.fill_rect(3, 23, 22, 1, pal.wood);
            for x in (6..22).step_by(4) {
                c.fill_rect(x, 6, 1, 4, pal.wood_dark);
                c.set(x, 6, pal.wood);
            }
        }
        ConstructionFamily::Masonry => {
            // Stone-lined irrigation channel and a sluice gate.
            c.fill_rect(3, 18, 22, 3, rgba(58, 96, 122));
            c.fill_rect(3, 18, 22, 2, rgba(72, 144, 208));
            c.fill_rect(3, 18, 22, 1, rgba(142, 206, 240));
            c.fill_rect(3, 21, 22, 1, pal.stone);
            for x in (5..24).step_by(6) {
                c.fill_rect(x, 16, 1, 3, pal.wood_dark);
                c.fill_rect(x - 1, 16, 3, 1, pal.wood);
            }
            c.fill_rect(14, 15, 4, 2, pal.metal);
        }
        ConstructionFamily::Steel => {
            // Raised metal beds with hoops starting to rise.
            c.fill_rect(3, 23, 22, 1, pal.metal);
            for x in (5..23).step_by(6) {
                c.fill_rect(x, 5, 1, 4, pal.metal);
                c.set(x, 5, pal.wall_light);
            }
        }
    }
    for x in (4..24).step_by(5) {
        draw_stake(c, x, 3, 3, sc);
        draw_stake(c, x, 23, 3, sc);
    }
}

fn draw_pad_foundation(
    c: &mut PixelCanvas,
    _p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let pad = match family {
        ConstructionFamily::Wood => mix(pal.wall, pal.stone, 0.55),
        ConstructionFamily::Masonry => pal.wall,
        ConstructionFamily::Steel => pal.wall,
    };
    // Poured launch pad with hazard markings and a central flame ring.
    c.fill_rect(2, 20, 24, 5, pad);
    c.fill_rect(2, 20, 24, 1, shade(pad, 1.2));
    c.fill_rect(2, 24, 24, 1, shade(pad, 0.68));
    for x in (3..25).step_by(4) {
        c.fill_rect(x, 23, 2, 1, pal.trim);
    }
    c.fill_circle(14, 22, 4, shade(pad, 0.8));
    c.fill_circle(14, 22, 3, shade(pad, 0.62));
    match family {
        ConstructionFamily::Wood => {
            for x in [6, 12, 18] {
                c.fill_rect(x, 17, 1, 3, pal.wood_dark);
                c.set(x, 17, pal.wood);
            }
            c.fill_rect(5, 16, 15, 1, pal.wood);
        }
        ConstructionFamily::Masonry => {
            for x in [6, 12, 18] {
                c.fill_rect(x, 16, 2, 4, pal.stone);
                c.set(x, 16, shade(pal.stone, 1.14));
            }
        }
        ConstructionFamily::Steel => {
            // Anchor bolts and rebar loops around the gantry feet.
            for x in [6, 12, 18] {
                c.fill_rect(x, 17, 1, 3, sc.rust);
                c.set(x, 17, shade(sc.rust, 1.18));
            }
            c.fill_rect(5, 19, 15, 1, pal.metal);
        }
    }
}

fn draw_dome_foundation(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let y = (p.body.bottom() - 4).max(19);
    // Circular ring footing under the future dome.
    c.fill_rect(p.body.x, y, p.body.w, 4, sc.dirt_dark);
    c.fill_rect(
        p.body.x + 1,
        y + 1,
        p.body.w - 2,
        2,
        shade(sc.dirt_dark, 0.74),
    );
    let ring = ring_points(14, y + 2, 9, 2, 16);
    match family {
        ConstructionFamily::Wood => {
            for &(x, y0) in &ring {
                c.fill_rect(x - 1, y0 - 1, 2, 2, pal.stone);
                c.set(x - 1, y0 - 1, shade(pal.stone, 1.12));
            }
        }
        ConstructionFamily::Masonry => {
            for &(x, y0) in &ring {
                c.fill_rect(x - 1, y0 - 1, 3, 2, pal.wall);
                c.set(x - 1, y0, pal.wall_light);
            }
        }
        ConstructionFamily::Steel => {
            for &(x, y0) in &ring {
                c.set(x, y0, sc.rust);
                c.set(x, y0 - 1, pal.metal);
            }
        }
    }
    // Four anchor piers for the dome ribs.
    for x in [5, 11, 17, 22] {
        c.fill_rect(x, y - 3, 2, 3, pal.stone);
        c.set(x, y - 3, shade(pal.stone, 1.1));
    }
}

// --- Stage 2: skeleton ------------------------------------------------------

fn draw_stage_frame(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    draw_ground_contact(c, sc);
    match p.shape {
        StageShape::Round => draw_round_frame(c, p, pal, family, sc),
        StageShape::Field => draw_field_frame(c, p, pal, family, sc),
        StageShape::Pad => draw_pad_frame(c, p, pal, family, sc),
        StageShape::Dome => draw_dome_frame(c, p, pal, family, sc),
        StageShape::Barn => draw_barn_frame(c, p, pal, family, sc),
        StageShape::Stall => draw_stall_frame(c, p, pal, family, sc),
        StageShape::Clinic => draw_clinic_frame(c, p, pal, family, sc),
        _ => draw_gable_frame(c, p, pal, family, sc),
    }
}

fn frame_posts(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    posts: &[i32],
) {
    let bottom = 24;
    for &x in posts {
        draw_post(c, x, p.body.y + 1, bottom, family, pal, 2);
    }
}

fn draw_gable_frame(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let (member, _, dark) = member_cols(pal, family);
    let cx = p.body.cx();
    let half = p.body.w / 2 + 1;
    // Rafters first so posts and plate sit in front.
    draw_line(c, cx, p.ridge_y, p.body.x - 1, p.eave_y, dark);
    draw_line(c, cx, p.ridge_y, p.body.right(), p.eave_y, dark);
    draw_line(
        c,
        cx - half / 2,
        (p.ridge_y + p.eave_y) / 2,
        p.body.x,
        p.eave_y,
        member,
    );
    draw_line(
        c,
        cx + half / 2,
        (p.ridge_y + p.eave_y) / 2,
        p.body.right(),
        p.eave_y,
        member,
    );
    c.fill_rect(cx - 1, p.ridge_y, 3, 1, member);
    c.fill_rect(
        cx,
        p.ridge_y + 1,
        1,
        (p.eave_y - p.ridge_y - 1).max(1),
        member,
    );

    let cottage = [p.body.x + 2, p.body.right() - 4];
    let manor = [
        p.body.x + 1,
        p.body.x + p.body.w / 3,
        cx,
        p.body.x + (p.body.w * 2) / 3,
        p.body.right() - 3,
    ];
    let generic = [
        p.body.x + 1,
        p.body.x + p.body.w / 3,
        p.body.x + (p.body.w * 2) / 3,
        p.body.right() - 3,
    ];
    let posts: &[i32] = match p.shape {
        StageShape::Cottage => &cottage,
        StageShape::Manor => &manor,
        _ => &generic,
    };
    frame_posts(c, p, pal, family, posts);
    draw_beam(c, p.body.x, p.eave_y - 2, p.body.w + 1, family, pal);
    // Diagonal braces from the corner posts to the plate.
    draw_line(
        c,
        p.body.x + 3,
        16,
        p.body.x + p.body.w / 3,
        p.eave_y - 1,
        dark,
    );
    draw_line(
        c,
        p.body.right() - 4,
        16,
        p.body.x + (p.body.w * 2) / 3,
        p.eave_y - 1,
        dark,
    );

    if let Some(t) = p.tower {
        for x in [t.x, t.right() - 2] {
            draw_post(c, x, t.y, t.bottom(), family, pal, 2);
        }
        draw_beam(c, t.x, t.bottom() - 2, t.w, family, pal);
        draw_line(c, t.cx(), t.y - 2, t.x, t.bottom(), dark);
        draw_line(c, t.cx(), t.y - 2, t.right(), t.bottom(), dark);
        c.fill_rect(t.cx() - 1, t.y - 2, 2, 1, member);
    }
    if let Some(s) = p.stack {
        draw_post(c, s.x, s.y, s.bottom() + 3, family, pal, 3);
        draw_post(c, s.x + 2, s.y, s.bottom() + 3, family, pal, 1);
        c.fill_rect(s.x - 1, s.y, 5, 1, shade(pal.stone, 1.08));
        for y in (s.y + 2..s.bottom()).step_by(3) {
            c.fill_rect(s.x, y, 3, 1, sc.rust);
        }
    }
    // Scaffolding outside the footprint, plus a ladder to the plate.
    draw_scaffold(c, sc, 8, 2, 25, 24);
    for y in (10..23).step_by(2) {
        c.set(23, y, sc.scaffold_dark);
    }
}

fn draw_barn_frame(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let (member, _, dark) = member_cols(pal, family);
    let cx = p.body.cx();
    // Heavy gambrel truss: ridge, break and eave chords.
    draw_line(c, cx, p.ridge_y, p.body.x - 1, p.eave_y, dark);
    draw_line(c, cx, p.ridge_y, p.body.right(), p.eave_y, dark);
    draw_line(c, cx, p.ridge_y, p.body.x - 1, p.ridge_y + 3, member);
    draw_line(c, cx, p.ridge_y, p.body.right(), p.ridge_y + 3, member);
    c.fill_rect(cx - 1, p.ridge_y, 3, 1, member);
    for x in [
        p.body.x + 1,
        p.body.x + p.body.w / 3,
        p.body.x + (p.body.w * 2) / 3,
        p.body.right() - 3,
    ] {
        draw_post(c, x, p.body.y, 24, family, pal, 2);
    }
    draw_beam(c, p.body.x, p.eave_y - 2, p.body.w + 1, family, pal);
    draw_beam(c, p.body.x, p.ridge_y + 3, p.body.w + 1, family, pal);
    // Cross bracing on the end bays.
    draw_line(c, p.body.x + 2, 11, p.body.x + p.body.w / 3, 23, dark);
    draw_line(c, p.body.x + p.body.w / 3, 11, p.body.x + 2, 23, dark);
    // Silo frame growing beside the barn.
    let sx = (p.body.right() + 1).min(23);
    for x in [sx, sx + 4] {
        draw_post(c, x, 10, 24, family, pal, 1);
    }
    for y in [13, 18, 23] {
        c.fill_rect(sx, y, 5, 1, member);
    }
    draw_scaffold(c, sc, 7, 2, 26, 24);
}

fn draw_clinic_frame(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let (member, _, _) = member_cols(pal, family);
    for x in [
        p.body.x + 1,
        p.body.x + p.body.w / 3,
        p.body.x + (p.body.w * 2) / 3,
        p.body.right() - 3,
    ] {
        draw_post(c, x, p.body.y, 24, family, pal, 2);
    }
    draw_beam(c, p.body.x, p.body.y + 1, p.body.w + 1, family, pal);
    // Flat roof beams and the cross-shaped sign frame over the entrance.
    c.fill_rect(p.body.x, p.body.y - 2, p.body.w + 1, 2, member);
    c.fill_rect(p.body.x + p.body.w / 2 - 1, p.body.y - 8, 3, 6, member);
    c.fill_rect(p.body.x + p.body.w / 2 - 4, p.body.y - 6, 9, 2, member);
    draw_scaffold(c, sc, 9, 2, 25, 24);
}

fn draw_stall_frame(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let (member, _, dark) = member_cols(pal, family);
    for x in [p.body.x, p.body.x + p.body.w / 2 - 1, p.body.right() - 1] {
        draw_post(c, x, p.ridge_y + 1, 24, family, pal, 2);
    }
    draw_beam(c, p.body.x, p.ridge_y + 1, p.body.w, family, pal);
    draw_beam(c, p.body.x, p.ridge_y + 7, p.body.w, family, pal);
    // Counter trestle and crate frames waiting under the awning.
    c.fill_rect(p.body.x + 2, 21, p.body.w - 4, 1, member);
    c.fill_rect(p.body.x + 3, 22, 1, 2, dark);
    c.fill_rect(p.body.right() - 4, 22, 1, 2, dark);
    c.fill_rect(p.body.x + 3, 17, 3, 3, dark);
    c.fill_rect(p.body.right() - 7, 18, 3, 2, dark);
    draw_scaffold(c, sc, 8, 2, 25, 24);
}

fn draw_round_frame(
    c: &mut PixelCanvas,
    _p: &StageProfile,
    pal: &BuildingPalette,
    _family: ConstructionFamily,
    sc: &StageColors,
) {
    let eaves = ring_points(14, 18, 7, 3, 10);
    // Conical tripod/rafter crown over the future fire bowl.
    for &(x, y) in &eaves {
        draw_line(c, 14, 2, x, y, pal.wood_dark);
    }
    draw_ring_string(c, &eaves, pal.wood);
    for (i, &(x, y)) in eaves.iter().enumerate() {
        if i % 2 == 0 {
            c.fill_rect(x, y, 1, 24 - y, pal.wood_dark);
            c.set(x, y, pal.wood);
        }
    }
    c.fill_rect(13, 2, 3, 2, pal.wood_dark);
    c.set(14, 2, mix(pal.wood, rgba(224, 186, 128), 0.4));
    draw_line(c, 7, 21, 11, 17, pal.wood_dark);
    draw_line(c, 21, 21, 17, 17, pal.wood_dark);
    // Lean-poles instead of a full scaffold cage, so the cone stays readable.
    draw_line(c, 3, 24, 8, 11, sc.scaffold_dark);
    draw_line(c, 24, 24, 19, 11, sc.scaffold_dark);
    c.fill_rect(2, 20, 2, 1, sc.scaffold);
    c.fill_rect(23, 20, 2, 1, sc.scaffold);
    c.fill_rect(22, 22, 4, 1, pal.wood);
    c.fill_rect(22, 21, 3, 1, pal.wood_dark);
}

fn draw_field_frame(
    c: &mut PixelCanvas,
    _p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    c.fill_rect(3, 4, 22, 21, shade(pal.soil, 0.78));
    c.fill_rect(4, 5, 20, 19, pal.soil);
    draw_crop_rows(c, 5, 7, 18, 5, pal, WealthTier::Comfortable, 2);
    match family {
        ConstructionFamily::Wood => {
            // Fence and a bean trellis.
            for x in (4..24).step_by(4) {
                draw_post(c, x, 4, 8, family, pal, 1);
                draw_post(c, x, 22, 26, family, pal, 1);
            }
            c.fill_rect(4, 4, 20, 1, pal.wood);
            c.fill_rect(4, 22, 20, 1, pal.wood);
            for x in (7..21).step_by(4) {
                draw_line(c, x, 18, x + 3, 10, pal.wood_dark);
                draw_line(c, x + 3, 18, x, 10, pal.wood_dark);
            }
        }
        ConstructionFamily::Masonry => {
            // Low stone field wall and irrigation channel.
            for x in (4..24).step_by(3) {
                c.fill_rect(
                    x,
                    21,
                    3,
                    3,
                    if x % 2 == 0 {
                        pal.stone
                    } else {
                        shade(pal.stone, 0.82)
                    },
                );
            }
            c.fill_rect(3, 23, 22, 1, shade(pal.stone, 1.1));
            c.fill_rect(3, 17, 22, 2, rgba(72, 144, 208));
            c.fill_rect(3, 17, 22, 1, rgba(142, 206, 240));
        }
        ConstructionFamily::Steel => {
            // Hoop-house ribs over raised beds.
            for x in (5..23).step_by(4) {
                draw_line(c, x, 20, x + 2, 6, pal.metal);
                draw_line(c, x + 4, 20, x + 2, 6, pal.metal);
                c.set(x + 2, 5, pal.wall_light);
            }
            c.fill_rect(3, 21, 22, 1, pal.metal);
            c.fill_rect(3, 22, 22, 1, shade(pal.metal, 0.7));
        }
    }
    // Scarecrow frame at the field corner.
    c.fill_rect(21, 9, 1, 7, pal.wood_dark);
    c.fill_rect(18, 10, 7, 1, pal.wood);
    c.fill_rect(20, 7, 3, 3, pal.wall_light);
    c.set(20, 8, rgba(30, 26, 24));
    c.set(22, 8, rgba(30, 26, 24));
    c.fill_rect(20, 11, 3, 3, pal.accent);
    let _ = sc;
}

fn draw_pad_frame(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let g = p.gantry.unwrap_or(StageRect::new(4, 4, 4, 17));
    let (member, light, dark) = member_cols(pal, family);
    // Gantry lattice tower.
    for x in [g.x, g.right() - 1] {
        c.fill_rect(x, g.y, 2, 24 - g.y, dark);
        c.fill_rect(x, g.y, 1, 24 - g.y, member);
    }
    for y in (g.y + 2..23).step_by(4) {
        c.fill_rect(g.x, y, g.w, 1, member);
        draw_line(c, g.x, y, g.right(), (y + 4).min(23), dark);
        draw_line(c, g.right(), y, g.x, (y + 4).min(23), dark);
    }
    c.fill_rect(g.x - 1, g.y - 1, g.w + 2, 1, light);
    // Service arm reaching toward the future rocket.
    c.fill_rect(g.right(), g.y + 4, 6, 1, member);
    c.fill_rect(g.right() + 5, g.y + 5, 1, 3, dark);
    c.set(g.right() + 5, g.y + 4, pal.trim);
    // Engine cradle on the pad ring.
    c.fill_circle(14, 22, 4, shade(pal.wall, 0.72));
    c.fill_circle(14, 22, 3, shade(pal.wall, 0.56));
    c.fill_rect(12, 19, 5, 2, pal.metal);
    draw_scaffold(c, sc, 6, 1, 25, 24);
}

fn draw_dome_frame(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let (member, light, _) = member_cols(pal, family);
    let cx = p.body.cx();
    // Ring beam at the spring line.
    c.fill_rect(p.body.x, p.eave_y, p.body.w, 2, member);
    c.fill_rect(p.body.x, p.eave_y, p.body.w, 1, light);
    // Ribs arcing to the apex.
    for x in [p.body.x, p.body.x + 5, cx, p.body.right() - 5] {
        draw_line(c, x, p.eave_y, cx, p.ridge_y, member);
    }
    draw_line(c, cx, p.ridge_y, p.body.right(), p.eave_y, member);
    c.fill_rect(cx - 1, p.ridge_y - 1, 3, 2, member);
    // Antenna mast and a service catwalk.
    c.fill_rect(p.body.right() - 3, 3, 1, 8, pal.metal);
    c.set(p.body.right() - 3, 2, rgba(240, 82, 74));
    c.fill_rect(p.body.right() - 5, 11, 5, 1, pal.metal);
    draw_scaffold(c, sc, 8, 2, 25, 24);
}

// --- Stage 3: partial walls ------------------------------------------------

fn draw_stage_walls(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    draw_ground_contact(c, sc);
    match p.shape {
        StageShape::Round => draw_round_walls(c, p, pal, family, sc),
        StageShape::Field => draw_field_walls(c, p, pal, family, sc),
        StageShape::Pad => draw_pad_walls(c, p, pal, family, sc),
        StageShape::Dome => draw_dome_walls(c, p, pal, family, sc),
        _ => draw_rect_walls(c, p, pal, family, sc),
    }
}

fn wall_bay(
    c: &mut PixelCanvas,
    rect: StageRect,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    seed: u32,
) {
    if rect.is_empty() {
        return;
    }
    c.fill_rect(rect.x, rect.y, rect.w, rect.h, pal.wall);
    clad_walls(c, pal.wall, pal, family.stage_material(), seed);
}

fn draw_rect_walls(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let b = p.body;
    let y0 = b.bottom() - 2;
    draw_stage_sill(c, b.x - 1, y0, b.w + 2, pal, family);
    let seed = (construction_kind_index(BuildingKind::House) as u32) * 131;
    // Leave the front-right corner three courses short so the frame stage's
    // skeleton is still visible through the incomplete bay.
    let full_w = match p.shape {
        StageShape::Cottage | StageShape::Gable => b.w * 2 / 3,
        StageShape::Manor => b.w / 2,
        StageShape::Barn => b.w * 3 / 5,
        _ => b.w,
    };
    wall_bay(c, StageRect::new(b.x, b.y, full_w, b.h), pal, family, seed);
    let right_w = b.w - full_w;
    if right_w > 0 {
        wall_bay(
            c,
            StageRect::new(b.x + full_w, b.y + 3, right_w, b.h - 3),
            pal,
            family,
            seed + 5,
        );
        // Exposed studs / rebar over the unfinished bay.
        let exposed = if family == ConstructionFamily::Steel {
            pal.metal
        } else {
            rgba(150, 110, 66)
        };
        for x in (b.x + full_w + 1..b.right()).step_by(2) {
            c.fill_rect(x, b.y, 1, 4, exposed);
        }
        c.fill_rect(b.x + full_w, b.y + 3, right_w, 1, exposed);
    }
    // Eaves plate across the whole footprint.
    let exposed = if family == ConstructionFamily::Steel {
        pal.metal
    } else {
        rgba(150, 110, 66)
    };
    c.fill_rect(b.x, b.y + 2, b.w, 1, exposed);
    draw_stage_openings(c, p, pal, family);

    // Signature facades.
    match p.shape {
        StageShape::Cottage => {
            c.fill_rect(b.x + 8, b.bottom() - 2, 1, 2, pal.wood);
            c.fill_rect(b.x + 9, b.bottom() - 1, 2, 2, pal.wood_dark);
        }
        StageShape::Gable => {
            c.fill_rect(12, 17, 4, 1, pal.accent);
            c.fill_rect(6, 18, 2, 1, pal.wood_dark);
            c.fill_rect(20, 18, 2, 1, pal.wood_dark);
            c.set(7, 18, pal.leaf);
            c.set(21, 18, pal.leaf);
        }
        StageShape::Manor => {
            // Upper storey band and one finished wing.
            c.fill_rect(b.x + 2, b.y + 5, b.w - 4, 1, pal.wood_dark);
            c.fill_rect(b.x + 2, b.y + 6, 5, 2, pal.wall_light);
            c.fill_rect(b.x + b.w - 7, b.y + 6, 5, 2, pal.wall_light);
            if let Some(t) = p.tower {
                wall_bay(c, t, pal, family, seed + 9);
                c.fill_rect(t.x, t.y + 3, t.w, 1, pal.wood_dark);
                c.set(t.cx(), t.y + 4, pal.accent);
            }
        }
        StageShape::Barn => {
            // Big double doors with a white cross-brace and hayloft hatch.
            let d = p.door;
            c.fill_rect(d.x - 1, d.y - 1, d.w + 2, d.h + 1, pal.wood_dark);
            c.fill_rect(d.x, d.y, d.w, d.h, pal.wood);
            c.fill_rect(d.cx(), d.y, 1, d.h, pal.wood_dark);
            draw_line(
                c,
                d.x + 1,
                d.y + d.h - 1,
                d.cx(),
                d.y + 1,
                rgba(238, 232, 214),
            );
            draw_line(
                c,
                d.cx() + 1,
                d.y + 1,
                d.right() - 1,
                d.y + d.h - 1,
                rgba(238, 232, 214),
            );
            c.fill_rect(b.x + 2, b.y + 2, 3, 2, rgba(48, 42, 36));
            c.fill_rect(b.x + 2, b.y + 1, 3, 1, pal.wood_dark);
        }
        StageShape::Clinic => {
            // Clean clinical band and a red cross over the entrance.
            c.fill_rect(b.x, b.y + 1, b.w, 2, rgba(238, 242, 246));
            c.fill_rect(b.x, b.y + 1, b.w, 1, rgba(255, 255, 255));
            c.fill_rect(8, 15, 12, 1, rgba(224, 70, 70));
            c.fill_rect(12, 13, 4, 5, rgba(226, 52, 62));
            c.fill_rect(11, 14, 6, 3, rgba(226, 52, 62));
            c.fill_rect(12, 13, 4, 1, rgba(255, 130, 132));
            c.fill_rect(9, 18, 8, 1, pal.accent);
        }
        StageShape::Academy => {
            // Classical pillars and open book sign; bell tower still rising.
            for x in [b.x + 1, b.x + 4, b.right() - 6, b.right() - 3] {
                c.fill_rect(x, b.y + 4, 1, b.h - 4, pal.wall_light);
                c.fill_rect(x - 1, b.y + 3, 3, 1, pal.stone);
            }
            draw_book(c, 10, 17, pal);
            if let Some(t) = p.tower {
                wall_bay(
                    c,
                    StageRect::new(t.x, t.bottom() - 4, t.w, 4),
                    pal,
                    family,
                    seed + 9,
                );
                c.fill_rect(t.x + 1, t.bottom() - 5, t.w - 2, 1, pal.wood_dark);
            }
        }
        StageShape::Workshop => {
            // Forge glow and a rising chimney.
            let fx = b.right() - 4;
            c.fill_rect(fx, 17, 3, 3, rgba(252, 146, 42));
            c.set(fx + 1, 18, rgba(255, 232, 116));
            if let Some(s) = p.stack {
                draw_chimney(c, s.x, s.y, s.w, s.y + 8, pal);
            }
        }
        StageShape::Stall => {
            // Counter, produce and stall posts under the unfinished awning.
            for x in [b.x + 1, b.right() - 2] {
                c.fill_rect(
                    x,
                    p.ridge_y + 4,
                    1,
                    b.bottom() - p.ridge_y - 4,
                    pal.wood_dark,
                );
            }
            c.fill_rect(b.x + 2, 20, b.w - 4, 1, pal.wood);
            c.fill_rect(b.x + 3, 16, 4, 4, pal.crop_b);
            c.fill_rect(b.x + 9, 17, 4, 3, pal.crop_a);
            draw_crate_stage(c, b.right() - 9, 17, 4, 3, pal);
            draw_coin(c, b.cx(), 14, pal);
        }
        _ => {}
    }
    // Culture-tinted trim chips on the wall plate.
    c.set(b.x + 1, b.y + 2, pal.accent);
    c.set(b.cx(), b.y + 2, pal.accent);
    let _ = sc;
}

fn draw_crate_stage(c: &mut PixelCanvas, x: i32, y: i32, w: i32, h: i32, pal: &BuildingPalette) {
    c.fill_rect(x, y, w, h, pal.wood);
    c.fill_rect(x, y, w, 1, shade(pal.wood, 1.24));
    c.fill_rect(x, y + h - 1, w, 1, pal.wood_dark);
    c.fill_rect(x, y, 1, h, pal.wood_dark);
    c.set(x + 1, y + 1, pal.crop_a);
    c.set(x + 2, y + 1, pal.crop_b);
}

fn draw_round_walls(
    c: &mut PixelCanvas,
    _p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    // Low circular kerb rising around the fire bowl.
    let ring = ring_points(14, 20, 8, 3, 14);
    for (i, &(x, y)) in ring.iter().enumerate() {
        let (col, hi) = match family {
            ConstructionFamily::Wood => (pal.stone, shade(pal.stone, 1.12)),
            ConstructionFamily::Masonry => (
                if i % 2 == 0 { pal.wall } else { pal.wall_light },
                pal.wall_light,
            ),
            ConstructionFamily::Steel => (pal.metal, pal.wall_light),
        };
        c.fill_rect(x - 1, y - 1, 3, 3, col);
        c.set(x - 1, y - 1, hi);
    }
    // Open fire pit, logs and a low flame.
    c.fill_circle(14, 20, 4, rgba(52, 42, 36));
    c.fill_circle(14, 20, 3, rgba(82, 46, 28));
    c.fill_rect(11, 20, 7, 1, pal.wood);
    c.fill_rect(13, 18, 1, 5, pal.wood_dark);
    draw_flame(c, 14, 19);
    // Stacked firewood and a partial stone hood at the back.
    c.fill_rect(3, 22, 4, 1, pal.wood);
    c.fill_rect(3, 21, 3, 1, pal.wood_dark);
    c.set(4, 23, pal.wood_dark);
    c.fill_rect(19, 14, 4, 5, pal.stone);
    c.fill_rect(19, 13, 4, 1, shade(pal.stone, 0.74));
    c.set(20, 15, rgba(238, 112, 48));
    c.set(21, 15, rgba(238, 112, 48));
    let _ = sc;
}

fn draw_field_walls(
    c: &mut PixelCanvas,
    _p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    c.fill_rect(3, 4, 22, 21, shade(pal.soil, 0.78));
    c.fill_rect(4, 5, 20, 19, pal.soil);
    draw_crop_rows(c, 5, 6, 18, 6, pal, WealthTier::Comfortable, 2);
    match family {
        ConstructionFamily::Wood => {
            for x in (4..24).step_by(4) {
                draw_post(c, x, 3, 7, family, pal, 1);
                draw_post(c, x, 22, 26, family, pal, 1);
            }
            c.fill_rect(4, 4, 20, 1, pal.wood);
            c.fill_rect(4, 23, 20, 1, pal.wood);
        }
        ConstructionFamily::Masonry => {
            for x in (3..25).step_by(3) {
                c.fill_rect(
                    x,
                    21,
                    3,
                    3,
                    if x % 2 == 0 {
                        pal.stone
                    } else {
                        shade(pal.stone, 0.8)
                    },
                );
            }
            c.fill_rect(3, 23, 22, 1, shade(pal.stone, 1.1));
            c.fill_rect(3, 17, 22, 2, rgba(72, 144, 208));
            c.fill_rect(3, 17, 22, 1, rgba(142, 206, 240));
            c.fill_rect(14, 15, 4, 2, pal.metal);
        }
        ConstructionFamily::Steel => {
            // Greenhouse shell with glazing.
            for x in (5..23).step_by(4) {
                draw_line(c, x, 21, x + 2, 6, pal.metal);
                draw_line(c, x + 4, 21, x + 2, 6, pal.metal);
            }
            c.fill_rect(6, 8, 16, 12, [160, 220, 236, 120]);
            c.fill_rect(6, 8, 16, 1, pal.glass_hi);
            c.fill_rect(3, 21, 22, 1, pal.metal);
        }
    }
    // Scarecrow with a hat and accent shirt.
    c.fill_rect(21, 9, 1, 8, pal.wood_dark);
    c.fill_rect(18, 10, 7, 1, pal.wood);
    c.fill_rect(20, 7, 3, 3, pal.wall_light);
    c.set(20, 8, rgba(30, 26, 24));
    c.set(22, 8, rgba(30, 26, 24));
    c.fill_rect(20, 11, 3, 3, pal.accent);
    c.fill_rect(19, 6, 5, 1, pal.wood_dark);
    let _ = sc;
}

fn draw_pad_walls(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let g = p.gantry.unwrap_or(StageRect::new(4, 4, 4, 17));
    let (member, light, dark) = member_cols(pal, family);
    // Pad deck and hazard markings.
    c.fill_rect(2, 21, 24, 4, pal.wall);
    c.fill_rect(2, 21, 24, 1, pal.wall_light);
    for x in (3..25).step_by(4) {
        c.fill_rect(x, 24, 2, 1, pal.trim);
    }
    // Gantry tower with cross bracing.
    for x in [g.x, g.right() - 1] {
        c.fill_rect(x, g.y, 2, 22 - g.y, dark);
        c.fill_rect(x, g.y, 1, 22 - g.y, member);
    }
    for y in (g.y + 2..22).step_by(4) {
        c.fill_rect(g.x, y, g.w, 1, member);
        draw_line(c, g.x, y, g.right(), (y + 4).min(22), dark);
    }
    c.fill_rect(g.x - 1, g.y - 1, g.w + 2, 1, light);
    c.fill_rect(g.right(), g.y + 4, 6, 1, member);
    c.fill_rect(g.right() + 5, g.y + 5, 1, 3, dark);
    // Control booth with a lit console.
    c.fill_rect(10, 16, 6, 8, pal.wall);
    clad_walls(c, pal.wall, pal, family.stage_material(), 17);
    c.fill_rect(10, 16, 6, 1, pal.metal);
    c.fill_rect(11, 18, 4, 2, pal.glass);
    c.set(12, 19, pal.glass_hi);
    c.set(13, 19, pal.trim);
    // Fuel tanks.
    draw_tank(c, 21, 15, 4, 6, pal);
    draw_tank(c, 21, 10, 4, 4, pal);
    c.set(22, 9, pal.trim);
    let _ = sc;
}

fn draw_dome_walls(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    _sc: &StageColors,
) {
    let b = p.body;
    draw_stage_sill(c, b.x, b.bottom() - 2, b.w, pal, family);
    wall_bay(c, StageRect::new(b.x, b.y, b.w, b.h), pal, family, 31);
    // Glazing band and dome ribs rising above the drum.
    for x in [b.x, b.x + 5, b.cx(), b.right() - 5] {
        draw_line(c, x, p.eave_y, b.cx(), p.ridge_y, pal.metal);
    }
    c.fill_rect(b.x, p.eave_y, b.w, 1, pal.metal);
    c.fill_rect(b.x + 2, b.y + 2, b.w - 4, 2, pal.glass);
    c.fill_rect(b.x + 2, b.y + 2, b.w - 4, 1, pal.glass_hi);
    draw_stage_openings(c, p, pal, family);
    draw_flask(c, b.x + 3, b.bottom() - 5, pal);
    c.set(b.right() - 3, b.y + 5, pal.trim);
}

// --- Stage 4: finished walls + half-laid roof ------------------------------

fn draw_stage_roof(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    draw_ground_contact(c, sc);
    match p.shape {
        StageShape::Round => draw_round_roof(c, p, pal, family, sc),
        StageShape::Field => draw_field_roof(c, p, pal, family, sc),
        StageShape::Pad => draw_pad_roof(c, p, pal, family, sc),
        StageShape::Dome => draw_dome_roof(c, p, pal, family, sc),
        _ => draw_rect_roof(c, p, pal, family, sc),
    }
}

fn draw_rect_roof(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let b = p.body;
    draw_stage_sill(c, b.x - 1, b.bottom() - 2, b.w + 2, pal, family);
    let seed = (construction_kind_index(BuildingKind::House) as u32) * 131 + 7;
    wall_bay(c, StageRect::new(b.x, b.y, b.w, b.h), pal, family, seed);
    draw_stage_openings(c, p, pal, family);
    match p.roof {
        StageRoofStyle::Gambrel => draw_gambrel_roof(c, p, pal, family, sc),
        StageRoofStyle::Flat => draw_flat_roof(c, p, pal, family, sc),
        StageRoofStyle::Awning => draw_awning_roof(c, p, pal, family, sc),
        _ => draw_gable_roof(c, p, pal, family, sc),
    }
    // Kind-specific roof furniture.
    match p.shape {
        StageShape::Manor => {
            if let Some(t) = p.tower {
                wall_bay(c, StageRect::new(t.x, t.y, t.w, t.h), pal, family, seed + 9);
                c.fill_rect(t.x - 1, t.y, t.w + 2, 1, pal.roof_hi);
                c.fill_rect(t.cx() - 1, t.y - 2, 3, 2, pal.roof);
                c.set(t.cx(), t.y - 3, pal.trim);
                draw_banner(c, (b.right() + 1).min(21), t.y + 1, pal);
            }
        }
        StageShape::Academy => {
            if let Some(t) = p.tower {
                wall_bay(c, StageRect::new(t.x, t.y, t.w, t.h), pal, family, seed + 9);
                c.fill_rect(t.x - 1, t.y, t.w + 2, 1, pal.roof_hi);
                c.fill_rect(t.cx() - 2, t.y - 3, 5, 2, pal.roof);
                c.set(t.cx(), t.y - 4, pal.trim);
                c.fill_rect(t.cx() - 1, t.y + 3, 3, 3, rgba(48, 42, 36));
                c.set(t.cx(), t.y + 4, pal.trim);
            }
        }
        StageShape::Workshop => {
            if let Some(s) = p.stack {
                draw_chimney(c, s.x, s.y, s.w, 12, pal);
                c.set(s.x + 1, s.y - 1, rgba(214, 214, 220));
                c.set(s.x + 2, s.y - 2, rgba(214, 214, 220));
            }
        }
        StageShape::Clinic => {
            // Cross sign at the eave and an entrance canopy.
            c.fill_rect(10, 8, 7, 3, rgba(238, 242, 246));
            draw_cross(c, 12, 8, rgba(224, 52, 62));
            c.fill_rect(10, 13, 8, 1, pal.accent);
            c.fill_rect(10, 14, 1, 1, pal.metal);
            c.fill_rect(17, 14, 1, 1, pal.metal);
        }
        StageShape::Barn => {
            let sx = (b.right() + 1).min(22);
            draw_silo(c, sx, 10, 5, 14, pal);
        }
        StageShape::Stall => {
            draw_crate_stage(c, b.x + 3, 18, 4, 3, pal);
            draw_crate_stage(c, b.right() - 7, 19, 4, 3, pal);
            draw_coin(c, b.cx(), 14, pal);
        }
        _ => {}
    }
    // Scaffold tower and walk-board on the unfinished slope.
    draw_scaffold(c, sc, 6, 25, 26, 24);
    c.fill_rect(17, 8, 8, 1, sc.scaffold);
    c.fill_rect(17, 9, 8, 1, sc.scaffold_dark);
}

fn draw_gable_roof(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    _sc: &StageColors,
) {
    let cx = p.body.cx();
    let ridge = p.ridge_y;
    let eave = p.eave_y;
    let half = (p.body.w / 2 + 1).min(12);
    let (member, _, dark) = member_cols(pal, family);
    // Exposed rafters on both slopes.
    draw_line(c, cx, ridge, p.body.x - 2, eave, dark);
    draw_line(c, cx, ridge, p.body.right() + 1, eave, dark);
    draw_line(c, cx, ridge, cx - half / 2, eave, member);
    draw_line(c, cx, ridge, cx + half / 2, eave, member);
    c.fill_rect(cx - 1, ridge, 3, 1, member);
    // Left slope: shingles laid ridge-to-eaves.
    for y in ridge..=eave {
        let span = (y - ridge) * half / (eave - ridge).max(1);
        let x0 = cx - span;
        let col = if (y - ridge) % 2 == 0 {
            pal.roof_dark
        } else {
            pal.roof
        };
        c.fill_rect(x0, y, span, 1, col);
        c.set(x0, y, pal.roof_hi);
    }
    // Right slope: only the first two courses are on.
    for y in ridge..=(ridge + 2).min(eave) {
        let span = (y - ridge) * half / (eave - ridge).max(1);
        c.fill_rect(cx + 1, y, span, 1, pal.roof);
        c.set(cx + span, y, pal.roof_hi);
    }
    clad_roof(c, pal.roof, pal, family.stage_material());
    c.fill_rect(cx - 1, ridge, 3, 1, pal.roof_hi);
}

fn draw_gambrel_roof(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    _sc: &StageColors,
) {
    let cx = p.body.cx();
    let ridge = p.ridge_y;
    let eave = p.eave_y;
    let break_y = ridge + 3;
    let half = 10;
    let (member, _, dark) = member_cols(pal, family);
    draw_line(c, cx, ridge, p.body.x - 2, eave, dark);
    draw_line(c, cx, ridge, p.body.right() + 1, eave, dark);
    for y in ridge..=eave {
        let span = if y <= break_y {
            (y - ridge) * 6 / (break_y - ridge).max(1)
        } else {
            6 + (y - break_y) * 4 / (eave - break_y).max(1)
        };
        let x0 = cx - span;
        let col = if y % 2 == 0 { pal.roof_dark } else { pal.roof };
        c.fill_rect(x0, y, span, 1, col);
        c.set(x0, y, pal.roof_hi);
    }
    for y in ridge..=(ridge + 2).min(eave) {
        let span = (y - ridge) * 6 / (break_y - ridge).max(1);
        c.fill_rect(cx + 1, y, span, 1, pal.roof);
        c.set(cx + span, y, pal.roof_hi);
    }
    clad_roof(c, pal.roof, pal, family.stage_material());
    // Gambrel break and ridge cap.
    draw_line(c, cx - 6, break_y, cx, ridge, member);
    draw_line(c, cx + 6, break_y, cx, ridge, member);
    c.fill_rect(cx - 1, ridge, 3, 1, pal.roof_hi);
    let _ = half;
}

fn draw_flat_roof(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    _sc: &StageColors,
) {
    let b = p.body;
    // Flat slab: left half clad, right half still open beams.
    c.fill_rect(b.x - 1, b.y - 3, b.w + 2, 3, pal.roof);
    c.fill_rect(b.x - 1, b.y - 3, b.w / 2 + 1, 3, pal.roof);
    clad_roof(c, pal.roof, pal, family.stage_material());
    c.fill_rect(b.x - 1, b.y - 4, b.w + 2, 1, pal.roof_hi);
    for x in (b.x + b.w / 2..b.right()).step_by(3) {
        c.fill_rect(x, b.y - 3, 2, 1, pal.roof_dark);
    }
    c.fill_rect(b.x, b.y - 2, b.w, 1, pal.metal);
    // Parapet and a rooftop vent.
    c.fill_rect(b.x - 1, b.y - 5, 3, 2, pal.wall_light);
    c.fill_rect(b.right() - 3, b.y - 6, 2, 3, pal.metal);
}

fn draw_awning_roof(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    _sc: &StageColors,
) {
    let b = p.body;
    let cream = rgba(244, 232, 185);
    c.fill_rect(b.x, b.bottom() - 4, b.w, 4, pal.wall);
    clad_walls(c, pal.wall, pal, family.stage_material(), 23);
    // Striped awning. The last stripe is still open frame.
    for stripe in 0..5 {
        let x = b.x - 1 + stripe * 4;
        let col = if stripe % 2 == 0 { pal.accent } else { cream };
        if stripe == 4 {
            c.fill_rect(x, p.ridge_y + 1, 4, 2, col);
            c.fill_rect(x, p.ridge_y + 3, 4, 1, pal.roof_dark);
        } else {
            c.fill_rect(x, p.ridge_y + 1, 4, 6, col);
            c.fill_rect(x + 1, p.ridge_y + 7, 2, 1, shade(col, 0.86));
        }
    }
    c.fill_rect(b.x - 1, p.ridge_y, b.w + 2, 1, pal.roof_hi);
    c.fill_rect(b.x, p.ridge_y + 7, b.w, 1, pal.wood_dark);
    // Posts and counter.
    for x in [b.x, b.right() - 1] {
        c.fill_rect(
            x,
            p.ridge_y + 4,
            1,
            b.bottom() - p.ridge_y - 4,
            pal.wood_dark,
        );
    }
    c.fill_rect(b.x + 1, b.bottom() - 4, b.w - 2, 1, pal.wood);
}

fn draw_round_roof(
    c: &mut PixelCanvas,
    _p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    // Completed fire ring with a tripod spit and a lazy smoke plume.
    let ring = ring_points(14, 20, 8, 3, 14);
    for (i, &(x, y)) in ring.iter().enumerate() {
        let col = match family {
            ConstructionFamily::Wood => pal.stone,
            ConstructionFamily::Masonry => {
                if i % 2 == 0 {
                    pal.wall
                } else {
                    pal.wall_light
                }
            }
            ConstructionFamily::Steel => pal.metal,
        };
        c.fill_rect(x - 1, y - 1, 3, 3, col);
        c.set(x - 1, y - 1, shade(col, 1.12));
    }
    c.fill_circle(14, 20, 4, rgba(52, 42, 36));
    c.fill_circle(14, 20, 3, rgba(82, 46, 28));
    c.fill_rect(11, 20, 7, 1, pal.wood);
    c.fill_rect(13, 18, 1, 5, pal.wood_dark);
    draw_flame(c, 14, 19);
    // Tripod and hanging pot.
    draw_line(c, 14, 3, 6, 19, pal.wood_dark);
    draw_line(c, 14, 3, 22, 19, pal.wood_dark);
    draw_line(c, 14, 3, 14, 19, pal.wood);
    c.fill_rect(13, 2, 3, 1, pal.wood_dark);
    c.fill_rect(13, 12, 3, 2, pal.metal);
    c.fill_rect(14, 10, 1, 2, pal.metal);
    c.set(13, 10, sc.rust);
    // Smoke.
    c.set(15, 13, rgba(210, 210, 214));
    c.set(16, 10, rgba(210, 210, 214));
    c.set(15, 7, rgba(210, 210, 214));
    c.set(18, 5, rgba(210, 210, 214));
}

fn draw_field_roof(
    c: &mut PixelCanvas,
    _p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    c.fill_rect(3, 4, 22, 21, shade(pal.soil, 0.78));
    c.fill_rect(4, 5, 20, 19, pal.soil);
    draw_crop_rows(c, 5, 5, 18, 6, pal, WealthTier::Wealthy, 2);
    match family {
        ConstructionFamily::Wood => {
            // Open field: fence, scarecrow and hay bales.
            for x in (4..24).step_by(4) {
                draw_post(c, x, 3, 7, family, pal, 1);
                draw_post(c, x, 22, 26, family, pal, 1);
            }
            c.fill_rect(4, 4, 20, 1, pal.wood);
            c.fill_rect(4, 23, 20, 1, pal.wood);
            c.fill_rect(20, 8, 1, 8, pal.wood_dark);
            c.fill_rect(17, 9, 7, 1, pal.wood);
            c.fill_rect(19, 6, 3, 3, pal.wall_light);
            c.set(19, 7, rgba(30, 26, 24));
            c.set(21, 7, rgba(30, 26, 24));
            c.fill_rect(19, 10, 3, 3, pal.accent);
            draw_hay(c, 4, 20, pal);
        }
        ConstructionFamily::Masonry => {
            // Stone-lined irrigation channel with a working sluice.
            for x in (3..25).step_by(3) {
                c.fill_rect(
                    x,
                    21,
                    3,
                    3,
                    if x % 2 == 0 {
                        pal.stone
                    } else {
                        shade(pal.stone, 0.8)
                    },
                );
            }
            c.fill_rect(3, 18, 22, 3, rgba(58, 96, 122));
            c.fill_rect(3, 18, 22, 2, rgba(72, 144, 208));
            c.fill_rect(3, 18, 22, 1, rgba(142, 206, 240));
            c.fill_rect(3, 21, 22, 1, shade(pal.stone, 1.1));
            // Windpump lifts water into the channel.
            c.fill_rect(7, 5, 1, 10, pal.wood_dark);
            c.fill_rect(3, 5, 9, 1, pal.wood);
            c.fill_rect(5, 3, 5, 2, pal.metal);
            c.set(7, 2, pal.trim);
            c.fill_rect(8, 14, 2, 1, pal.metal);
        }
        ConstructionFamily::Steel => {
            // Glass greenhouse with crop benches.
            c.fill_rect(5, 8, 18, 13, [160, 220, 236, 120]);
            for x in (5..23).step_by(4) {
                draw_line(c, x, 21, x + 2, 6, pal.metal);
                draw_line(c, x + 4, 21, x + 2, 6, pal.metal);
            }
            c.fill_rect(5, 5, 18, 1, pal.metal);
            c.fill_rect(5, 21, 18, 1, pal.metal);
            for row in [11, 15, 19] {
                c.fill_rect(6, row, 16, 1, shade(pal.soil, 0.74));
                for gx in (7..21).step_by(2) {
                    c.set(gx, row, pal.crop_a);
                }
            }
            c.set(21, 6, pal.trim);
        }
    }
    let _ = sc;
}

fn draw_pad_roof(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let g = p.gantry.unwrap_or(StageRect::new(4, 4, 4, 17));
    let (member, light, dark) = member_cols(pal, family);
    // Finished pad with hazard ring.
    c.fill_rect(2, 21, 24, 4, pal.wall);
    c.fill_rect(2, 21, 24, 1, pal.wall_light);
    c.fill_rect(2, 24, 24, 1, shade(pal.wall, 0.7));
    for x in (3..25).step_by(4) {
        c.fill_rect(x, 24, 2, 1, pal.trim);
    }
    c.fill_circle(14, 22, 4, shade(pal.wall, 0.8));
    c.fill_circle(14, 22, 3, shade(pal.wall, 0.62));
    // Gantry.
    for x in [g.x, g.right() - 1] {
        c.fill_rect(x, g.y, 2, 22 - g.y, dark);
        c.fill_rect(x, g.y, 1, 22 - g.y, member);
    }
    for y in (g.y + 2..22).step_by(4) {
        c.fill_rect(g.x, y, g.w, 1, member);
        draw_line(c, g.x, y, g.right(), (y + 4).min(22), dark);
    }
    c.fill_rect(g.x - 1, g.y - 1, g.w + 2, 1, light);
    c.fill_rect(g.right(), g.y + 4, 6, 1, member);
    c.fill_rect(g.right() + 5, g.y + 5, 1, 3, dark);
    // Partially assembled rocket: lower stage and uncovered upper ring.
    c.fill_rect(13, 10, 6, 12, rgba(238, 244, 250));
    c.fill_rect(13, 10, 6, 1, rgba(230, 68, 58));
    c.fill_rect(14, 11, 4, 3, rgba(66, 190, 236));
    c.fill_rect(14, 11, 2, 1, rgba(190, 246, 255));
    c.fill_rect(12, 18, 2, 4, rgba(230, 68, 58));
    c.fill_rect(18, 18, 2, 4, rgba(230, 68, 58));
    c.fill_rect(13, 20, 6, 2, rgba(58, 60, 68));
    // Upper ring still lattice.
    for y in [7, 9] {
        c.fill_rect(13, y, 6, 1, member);
    }
    c.fill_rect(13, 6, 1, 4, member);
    c.fill_rect(18, 6, 1, 4, member);
    c.set(15, 5, pal.trim);
    // Fuel tanks and console.
    draw_tank(c, 22, 13, 3, 5, pal);
    c.fill_rect(9, 18, 3, 2, pal.metal);
    c.fill_rect(9, 17, 3, 1, pal.glass_hi);
    draw_scaffold(c, sc, 6, 1, 25, 24);
}

fn draw_dome_roof(
    c: &mut PixelCanvas,
    p: &StageProfile,
    pal: &BuildingPalette,
    family: ConstructionFamily,
    sc: &StageColors,
) {
    let b = p.body;
    let cx = b.cx();
    // Drum walls.
    wall_bay(c, StageRect::new(b.x, b.y, b.w, b.h), pal, family, 41);
    draw_stage_sill(c, b.x, b.bottom() - 2, b.w, pal, family);
    draw_stage_openings(c, p, pal, family);
    // Dome shell: glazed left half, exposed ribs on the right.
    for y in p.ridge_y..=p.eave_y {
        let t = (y - p.ridge_y) as f32 / (p.eave_y - p.ridge_y).max(1) as f32;
        let span = (t * 9.0).round() as i32;
        if span <= 0 {
            continue;
        }
        c.fill_rect(cx - span, y, span, 1, pal.metal);
        c.fill_rect(cx, y, span, 1, pal.glass);
        if y % 2 == 0 {
            c.set(cx, y, pal.glass_hi);
        }
        c.set(cx - span, y, pal.wall_light);
    }
    for x in [cx - 6, cx - 3, cx + 3, cx + 6] {
        draw_line(c, x, p.eave_y, cx, p.ridge_y, pal.metal);
    }
    c.fill_rect(cx - 1, p.ridge_y - 1, 3, 1, pal.trim);
    // Antenna and catwalk.
    c.fill_rect(b.right() - 3, 3, 1, 8, pal.metal);
    c.set(b.right() - 3, 2, rgba(240, 82, 74));
    c.fill_rect(b.right() - 5, 11, 5, 1, pal.metal);
    draw_flask(c, b.x + 3, b.bottom() - 5, pal);
    draw_scaffold(c, sc, 8, 3, 25, 24);
}

// --- Wealth trim -----------------------------------------------------------

fn draw_wealth_trim(
    c: &mut PixelCanvas,
    stage: BuildingStage,
    p: &StageProfile,
    pal: &BuildingPalette,
    _family: ConstructionFamily,
    wealth: WealthTier,
    sc: &StageColors,
) {
    let b = p.body;
    if matches!(stage, BuildingStage::Plot | BuildingStage::Foundation) {
        if wealth >= WealthTier::Comfortable {
            let y = b.bottom().min(24);
            c.fill_rect(b.x, y, 3.min(b.w), 1, pal.trim);
            c.fill_rect((b.right() - 3).max(1), y, 3.min(b.w), 1, pal.trim);
        }
        if wealth == WealthTier::Wealthy {
            c.set(25, 12, pal.trim);
            c.set(26, 12, pal.trim);
            c.set(25, 13, shade(pal.trim, 0.76));
            c.fill_rect(1, 15, 2, 1, pal.accent);
        }
        return;
    }
    if wealth >= WealthTier::Comfortable {
        // Gold caps on the sill, door surround and plate.
        c.fill_rect(b.x + 1, b.bottom() - 2, 3.min(b.w), 1, pal.trim);
        c.fill_rect(
            (b.right() - 4).max(1),
            b.bottom() - 2,
            3.min(b.w),
            1,
            pal.trim,
        );
        if !p.door.is_empty() {
            let d = p.door;
            c.fill_rect(d.x, d.y - 2, d.w, 1, pal.trim);
            let px = (d.right() + 2).min(24);
            c.fill_rect(px, d.bottom() - 3, 2, 2, pal.leaf);
            c.set(px, d.bottom() - 4, pal.accent);
        }
        c.fill_rect(b.x + 2, b.y + 2, 2, 1, pal.trim);
        c.fill_rect((b.right() - 4).max(1), b.y + 2, 2, 1, pal.trim);
    }
    if wealth == WealthTier::Wealthy {
        // Banner, ridge finial and a richer trim band. The launchpad keeps its
        // hazard band instead so the banner cannot cover the gantry/rocket.
        if p.shape != StageShape::Pad {
            let bx = b.right().min(21);
            draw_banner(c, bx, (b.y.saturating_sub(4)).max(3), pal);
        } else {
            c.fill_rect(3, 20, 22, 1, pal.trim);
        }
        let fy = (p.ridge_y - 1).max(1);
        c.fill_rect(b.cx() - 1, fy, 3, 1, pal.trim);
        c.fill_rect(b.cx(), (fy - 2).max(1), 1, 2, pal.trim);
        c.fill_rect(b.x + 3, b.bottom() - 3, (b.w - 6).max(2), 1, pal.trim);
        c.set((b.x + 1).max(1), b.bottom() - 4, pal.lit);
    }
    let _ = sc;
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
    c.fill_circle(14, 19, 7, shade(dirt, 0.82));
    c.fill_circle(14, 19, 6, dirt);
    for i in 0..12 {
        let a = i as f32 / 12.0 * std::f32::consts::TAU;
        let x = 14 + (a.cos() * 5.6) as i32;
        let y = 19 + (a.sin() * 5.6) as i32;
        c.fill_rect(
            x - 1,
            y - 1,
            2,
            2,
            if i % 3 == 0 { ring } else { shade(ring, 0.82) },
        );
    }
    c.fill_circle(14, 19, 4, rgba(52, 42, 36));
    c.fill_circle(14, 19, 3, rgba(82, 46, 28));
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
        draw_banner(c, 21, 8, pal);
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
        draw_banner(c, 21, 5, pal);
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
    // always stays visible so every farm variant reads as worked land. The
    // bed is inset and its corners are cut, so it reads as soil in a field
    // rather than a solid wooden crate filling the whole cell.
    c.fill_rect(4, 5, 20, 19, shade(pal.soil, 0.78));
    c.fill_rect(5, 6, 18, 17, pal.soil);
    for (x, y) in [(4, 5), (23, 5), (4, 23), (23, 23)] {
        c.set(x, y, [0, 0, 0, 0]);
    }
    for row in 0..6 {
        let y = 7 + row * 3;
        // Alternate rows are a little shorter and offset: real furrows are
        // not a stack of identical full-width slats.
        let inset = (row % 2) as i32;
        c.fill_rect(6 + inset, y + 1, 16 - inset * 2, 1, shade(pal.soil, 0.58));
        let crop = match (wealth, row % 3) {
            (WealthTier::Humble, _) => pal.crop_b,
            (WealthTier::Comfortable, 0) | (WealthTier::Comfortable, 2) => pal.crop_a,
            (WealthTier::Comfortable, _) => pal.crop_b,
            (WealthTier::Wealthy, 0) => pal.leaf,
            (WealthTier::Wealthy, 1) => pal.crop_b,
            (WealthTier::Wealthy, _) => pal.crop_a,
        };
        c.fill_rect(6 + inset, y, 15 - inset * 2, 2, crop);
        for gx in (6 + inset..20 - inset).step_by(3) {
            c.set(gx, y, shade(crop, 1.18));
            if wealth >= WealthTier::Comfortable && (gx + row) % 5 == 0 {
                c.set(gx + 1, y + 1, pal.trim);
            }
        }
    }

    match arch {
        FarmArchetype::OpenField => {
            // Low split-rail fence with a clear front entrance. The old tall
            // dark posts read as black castle crenellations around a crate.
            for x in (4..25).step_by(5) {
                c.fill_rect(x, 4, 1, 3, pal.wood);
                if x < 10 || x > 13 {
                    c.fill_rect(x, 22, 1, 2, pal.wood);
                }
            }
            c.fill_rect(4, 5, 21, 1, shade(pal.wood, 1.12));
            c.fill_rect(4, 23, 6, 1, shade(pal.wood, 1.12));
            c.fill_rect(14, 23, 11, 1, shade(pal.wood, 1.12));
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
    } else {
        // Civic clock in the bell tower. Every academy gets one; wealth adds
        // the gold surround and a chime bracket above it.
        c.fill_circle(19, 7, 2, rgba(246, 242, 226));
        c.set(19, 7, rgba(50, 44, 38));
        c.set(19, 6, rgba(50, 44, 38));
        c.set(20, 7, rgba(50, 44, 38));
        c.set(18, 7, pal.trim);
        if wealth >= WealthTier::Comfortable {
            c.set(19, 4, pal.metal);
            c.set(21, 5, shade(pal.metal, 0.82));
        }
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
        draw_banner(c, 21, 5, pal);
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
        draw_banner(c, 21, 4, pal);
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
    c.set(7, 3, rgba(226, 226, 232));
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
        draw_banner(c, 21, 6, pal);
        c.fill_rect(17, 12, 2, 4, pal.metal);
        c.set(18, 11, rgba(255, 220, 120));
    }
}

fn draw_industrial_mine(c: &mut PixelCanvas, pal: &BuildingPalette, wealth: WealthTier, seed: u32) {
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
        draw_silo(c, 19, 10, 4, 8, pal);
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
        draw_banner(c, 21, 6, pal);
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
    draw_cooling_tower(c, 3, 8, 8, 17, pal);
    draw_chimney(c, 22, 6, 3, 9, pal);
    // Glazed turbine hall.
    for x in (10..24).step_by(4) {
        c.fill_rect(x, 15, 3, 4, pal.glass);
        c.fill_rect(x, 15, 3, 1, pal.glass_hi);
    }
    draw_pipe_run(c, 9, 21, 15, pal);
    c.fill_rect(12, 18, 4, 5, shade(pal.glass, 0.66));
    c.fill_rect(12, 18, 4, 1, pal.metal);
    draw_power_pylon(c, 18, 3, pal);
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
    c.fill_circle(4, 8, 2, shade(pal.metal, 0.82));
    c.fill_circle(4, 8, 1, pal.glass);
    c.fill_rect(4, 8, 1, 5, pal.metal);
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
    c.fill_circle(14, 22, 3, shade(pad, 0.8));
    c.fill_circle(14, 22, 2, shade(pad, 0.62));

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
        draw_banner(c, 21, 7, pal);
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

/// Deterministic four-phase front-facing walk pose. Contacts spread the feet
/// horizontally; passing frames lift one knee and shorten that leg by a pixel.
/// Arms counter-swing by one row. No randomness and no sub-pixel offsets, so
/// consecutive frames cannot jitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WalkPose {
    left_leg_dx: i32,
    right_leg_dx: i32,
    left_lift: i32,
    right_lift: i32,
    left_arm_dy: i32,
    right_arm_dy: i32,
}

impl WalkPose {
    /// Arms stay the same for every culture. Tool cells are shared across
    /// cultures, so a culture-specific arm swing would pull the prop off the hand.
    #[inline]
    fn arm_swing(frame: usize) -> (i32, i32) {
        match frame % HUMAN_WALK_FRAMES {
            0 => (1, -1),
            2 => (-1, 1),
            _ => (0, 0),
        }
    }

    /// Stride and knee lift are the culture's gait. Timberland plants a heavy
    /// wide step and now lifts a knee, Sunstone takes a short measured one,
    /// Verdant lifts the knee high, Highland reaches and lifts. One foot always
    /// stays on the ground so the silhouette still reads as a person.
    #[inline]
    fn for_frame(frame: usize, cult: CultureStyle) -> Self {
        let (left_arm_dy, right_arm_dy) = Self::arm_swing(frame);
        let (stride, lift) = match cult {
            CultureStyle::Timberland => (2, 1),
            CultureStyle::Sunstone => (1, 1),
            CultureStyle::Verdant => (1, 2),
            CultureStyle::Highland => (2, 2),
        };
        let (left_leg_dx, right_leg_dx, left_lift, right_lift) = match frame % HUMAN_WALK_FRAMES {
            0 => (-stride, stride, 0, 0),
            1 => {
                if lift == 0 {
                    (-1, 0, 0, 0)
                } else {
                    (0, 0, lift, 0)
                }
            }
            2 => (stride, -stride, 0, 0),
            _ => {
                if lift == 0 {
                    (0, 1, 0, 0)
                } else {
                    (0, 0, 0, lift)
                }
            }
        };
        Self {
            left_leg_dx,
            right_leg_dx,
            left_lift,
            right_lift,
            left_arm_dy,
            right_arm_dy,
        }
    }

    /// Hand rows used to keep the carried tool locked to the swinging arm.
    /// A forager without a tool carries the basket on the right hip.
    #[inline]
    fn tool_dy(role: CitizenRole, has_tool: bool, frame: usize) -> i32 {
        let (left_arm_dy, right_arm_dy) = Self::arm_swing(frame);
        let pose = Self {
            left_leg_dx: 0,
            right_leg_dx: 0,
            left_lift: 0,
            right_lift: 0,
            left_arm_dy,
            right_arm_dy,
        };
        match role {
            CitizenRole::Forager if has_tool => pose.left_arm_dy,
            CitizenRole::Forager => pose.right_arm_dy,
            CitizenRole::Healer => pose.left_arm_dy,
            CitizenRole::Builder | CitizenRole::Scholar => pose.right_arm_dy,
        }
    }

    /// Tiny sideways sway on the two passing frames. Contacts already differ
    /// vertically, so this keeps all four tool cells distinct without adding
    /// sub-pixel motion or a repeating two-frame stutter.
    #[inline]
    fn tool_dx(role: CitizenRole, has_tool: bool, frame: usize) -> i32 {
        let left_hand = match role {
            CitizenRole::Forager => has_tool,
            CitizenRole::Healer => true,
            CitizenRole::Builder | CitizenRole::Scholar => false,
        };
        let inward = match frame % HUMAN_WALK_FRAMES {
            1 => 1,
            3 => -1,
            _ => 0,
        };
        if left_hand {
            inward
        } else {
            -inward
        }
    }
}

/// Embroidery, beads, hide stitches and fur tufts. The motif is the culture,
/// the thread colour is that outfit's own trim, and the stitch steps with the
/// gait cell so a four-frame walk is not the same drawing slid by one pixel.
fn paint_stride_marks(
    c: &mut PixelCanvas,
    frame: usize,
    tier: usize,
    cult: CultureStyle,
    spec: &OutfitSpec,
) {
    let f = frame % HUMAN_WALK_FRAMES;
    let thread = spec.trim;
    let bead = shade(spec.accent, 1.18);
    let ink = shade(spec.base, 0.62);
    let healer = spec.role == CitizenRole::Healer;
    match cult {
        CultureStyle::Timberland => {
            let bright = (6 + (f % 2)) as i32;
            c.set(bright, 11, thread);
            c.set(9, (10 + (f % 2)) as i32, bead);
            if !healer {
                c.set(bright + 1, 12, ink);
            }
        }
        CultureStyle::Sunstone => {
            let x = (5 + f.min(3)) as i32;
            let y = (10 + (f % 3)) as i32;
            c.set(x, y, bead);
            c.set(x, (y + 1).min(13), thread);
            if !healer {
                c.set(6, 12, ink);
            }
        }
        CultureStyle::Verdant => {
            let y = (10 + (f % 2)) as i32;
            c.set(6, y, rgba(92, 152, 76));
            c.set(7, y, rgba(218, 196, 76));
            c.set(9, (11 + f / 2) as i32, rgba(120, 168, 84));
            if !healer {
                c.set(8, 12, thread);
            }
        }
        CultureStyle::Highland => {
            let x = (6 + (f % 3)) as i32;
            c.set(x, 10, rgba(246, 240, 230));
            c.set(x + 1, 11, rgba(186, 176, 160));
            if !healer {
                c.set(8, 12, thread);
            }
        }
    }
    if !healer {
        match spec.detail {
            0 => {
                c.set(8, (10 + (f % 3)) as i32, thread);
                c.set(8, 11, ink);
            }
            1 => {
                c.set(6, 12, shade(spec.base, 0.75));
                c.set(7, 12, thread);
            }
            2 => {
                c.set(7, 10, thread);
                c.set(7, 12, bead);
            }
            _ => {
                c.set(6, 11, bead);
                c.set(7, 12, thread);
                c.set(9, 11, bead);
            }
        }
    } else {
        c.set(5, (10 + (f % 2)) as i32, thread);
        c.set(10, 11, bead);
    }
    if tier == 0 {
        c.set((6 + (f % 2)) as i32, 13, rgba(238, 196, 120));
        c.set(9, 13, rgba(92, 48, 42));
    } else if tier >= 3 {
        c.set(9, (10 + (f % 2)) as i32, rgba(214, 228, 238));
    }
}

fn make_humanoid_body_layer(
    tier: usize,
    cult: CultureStyle,
    role: CitizenRole,
    wealth: WealthTier,
    frame: usize,
    outline: [u8; 4],
) -> PixelCanvas {
    make_humanoid_body_with_pose(tier, cult, role, wealth, frame, None, outline)
}

/// Shared body assembly. `front_pose` replaces the natural arm swing with an
/// authored gesture and (for carry/work/cradle) a prop held by those hands.
/// The walk path passes `None` and stays pixel-identical to the legacy sheet.
fn make_humanoid_body_with_pose(
    tier: usize,
    cult: CultureStyle,
    role: CitizenRole,
    wealth: WealthTier,
    frame: usize,
    front_pose: Option<FrontPose>,
    outline: [u8; 4],
) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    let spec = outfit_spec(tier, cult, role, wealth);
    let pose = WalkPose::for_frame(frame, cult);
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

    // Legs and boots. Contacts widen the stance; passing frames lift one knee
    // and shorten that leg so the four poses read as a cycle, not a wobble.
    let left_x = 5 + pose.left_leg_dx;
    let right_x = 9 + pose.right_leg_dx;
    let left_len = 5 - pose.left_lift;
    let right_len = 5 - pose.right_lift;
    let left_boot_y = 20 - pose.left_lift;
    let right_boot_y = 20 - pose.right_lift;
    c.fill_rect(left_x, 15, 2, left_len, spec.lower);
    c.fill_rect(right_x, 15, 2, right_len, spec.lower);
    c.fill_rect(left_x, left_boot_y, 2, 2, spec.boots);
    c.fill_rect(right_x, right_boot_y, 2, 2, spec.boots);
    // Trouser highlight, knee shadow and foot sole give the legs depth.
    c.fill_rect(left_x, 16, 1, 3, shade(spec.lower, 1.22));
    c.set(right_x, 16, shade(spec.lower, 1.12));
    c.set(left_x + 1, 17, shade(spec.lower, 0.86));
    c.set(right_x + 1, 18, shade(spec.lower, 0.86));
    c.set(left_x, left_boot_y + 1, shade(spec.boots, 0.7));
    c.set(right_x + 1, right_boot_y + 1, shade(spec.boots, 0.7));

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
    if front_pose.is_none() {
        let left_arm_y = 10 + pose.left_arm_dy;
        let right_arm_y = 10 + pose.right_arm_dy;
        c.fill_rect(2, left_arm_y, 2, sleeve_len, base);
        c.fill_rect(12, right_arm_y, 2, sleeve_len, base);
        c.set(2, left_arm_y, light);
        c.set(13, right_arm_y, light);
        let left_hand_y = left_arm_y + sleeve_len - 1;
        let right_hand_y = right_arm_y + sleeve_len - 1;
        c.set(2, left_hand_y, skin);
        c.set(3, left_hand_y, skin);
        c.set(12, right_hand_y, skin);
        c.set(13, right_hand_y, skin);
        // Cuffs sit immediately above each hand and travel with the swing.
        c.set(2, left_hand_y - 1, trim);
        c.set(13, right_hand_y - 1, trim);
    }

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

    if let Some(front_pose) = front_pose {
        draw_front_pose_arms(&mut c, front_pose, &spec, sleeve_len, tier, role);
    }
    paint_stride_marks(&mut c, frame, tier, cult, &spec);

    c.apply_outline(outline);
    c
}

/// Authored arm/prop gestures for the non-walk front poses. Every prop is held
/// by the drawn hands, so nothing floats when the citizen changes pose.
fn draw_front_pose_arms(
    c: &mut PixelCanvas,
    pose: FrontPose,
    spec: &OutfitSpec,
    sleeve_len: i32,
    tier: usize,
    role: CitizenRole,
) {
    let base = spec.base;
    let trim = spec.trim;
    let skin = spec.skin;
    let light = mix(base, rgba(255, 255, 255), 0.18);
    let wood = rgba(146, 100, 58);
    let wood_dark = rgba(94, 62, 36);
    let wood_hi = rgba(188, 142, 86);
    let metal = match tier {
        0 => rgba(122, 112, 94),
        1 => rgba(194, 146, 76),
        2 => rgba(170, 182, 194),
        _ => rgba(206, 224, 236),
    };
    let sleeve = |c: &mut PixelCanvas, x: i32, y: i32, len: i32| {
        c.fill_rect(x, y, 2, len, base);
        c.set(x, y, light);
        c.set(x + 1, y + len - 1, trim);
        c.set(x, y + len - 1, skin);
        c.set(x + 1, y + len - 1, skin);
    };
    match pose {
        FrontPose::IdleA => {
            sleeve(c, 2, 10, sleeve_len);
            sleeve(c, 12, 10, sleeve_len);
        }
        FrontPose::IdleB => {
            sleeve(c, 2, 11, sleeve_len);
            sleeve(c, 12, 10, sleeve_len - 1);
            // Weight-bearing hip and a relaxed elbow.
            c.set(13, 14, light);
        }
        FrontPose::CarryA | FrontPose::CarryB => {
            // Upper arms angle in; forearms vanish behind the crate.
            c.fill_rect(2, 10, 2, 2, base);
            c.fill_rect(4, 12, 2, 2, base);
            c.fill_rect(12, 10, 2, 2, base);
            c.fill_rect(10, 12, 2, 2, base);
            c.set(2, 10, light);
            c.set(13, 10, light);
            c.set(4, 13, skin);
            c.set(5, 13, skin);
            c.set(10, 13, skin);
            c.set(11, 13, skin);
            let (cx, cy) = if pose == FrontPose::CarryA {
                (5, 8)
            } else {
                (5, 9)
            };
            c.fill_rect(cx, cy, 6, 5, wood);
            c.fill_rect(cx, cy, 6, 1, wood_hi);
            c.fill_rect(cx, cy + 4, 6, 1, wood_dark);
            c.fill_rect(cx + 2, cy, 1, 5, wood_dark);
            c.fill_rect(cx + 4, cy, 1, 5, shade(wood, 0.84));
            c.set(cx + 1, cy + 2, wood_hi);
            c.set(cx + 3, cy + 3, wood_dark);
        }
        FrontPose::WorkUp => {
            sleeve(c, 2, 12, sleeve_len - 1);
            // Raised arm: shoulder, elbow, fist overhead.
            c.fill_rect(12, 10, 2, 3, base);
            c.fill_rect(11, 7, 2, 3, base);
            c.set(13, 10, light);
            c.set(12, 6, skin);
            c.set(11, 6, skin);
            c.set(11, 8, trim);
            draw_work_head(c, role, 10, 2, metal, wood, wood_dark, true);
        }
        FrontPose::WorkDown => {
            sleeve(c, 2, 10, sleeve_len - 1);
            c.fill_rect(12, 10, 2, 2, base);
            c.fill_rect(13, 12, 1, 2, base);
            c.set(13, 10, light);
            c.set(13, 14, skin);
            c.set(14, 13, skin);
            c.set(12, 11, trim);
            draw_work_head(c, role, 10, 11, metal, wood, wood_dark, false);
        }
        FrontPose::Cradle => {
            // Both forearms curl in under the swaddled newborn.
            c.fill_rect(2, 10, 2, 2, base);
            c.fill_rect(4, 12, 2, 2, base);
            c.fill_rect(12, 10, 2, 2, base);
            c.fill_rect(10, 12, 2, 2, base);
            c.set(2, 10, light);
            c.set(13, 10, light);
            c.set(5, 13, skin);
            c.set(6, 13, skin);
            c.set(9, 13, skin);
            c.set(10, 13, skin);
            // Swaddle bundle with a tiny sleeping face.
            let cloth = rgba(244, 238, 224);
            let cloth_shade = rgba(206, 198, 184);
            c.fill_rect(5, 11, 6, 4, cloth);
            c.fill_rect(5, 14, 6, 1, cloth_shade);
            c.fill_rect(7, 11, 2, 1, skin);
            c.set(7, 12, rgba(112, 76, 70));
            c.set(8, 12, rgba(112, 76, 70));
            c.set(5, 12, cloth_shade);
            c.set(10, 12, cloth_shade);
        }
        FrontPose::Slump => {
            // Handled by `make_humanoid_slump_layer`; keep the arms limp here
            // for any caller that assembles the pose directly.
            c.fill_rect(2, 12, 2, 5, base);
            c.fill_rect(12, 12, 2, 5, base);
            c.set(3, 17, skin);
            c.set(12, 17, skin);
        }
    }
}

/// Tool head for the two work contacts. The shank stays in the drawn fist.
fn draw_work_head(
    c: &mut PixelCanvas,
    role: CitizenRole,
    x: i32,
    y: i32,
    metal: [u8; 4],
    wood: [u8; 4],
    wood_dark: [u8; 4],
    raised: bool,
) {
    match role {
        CitizenRole::Builder => {
            // Sledge head across the shank.
            c.fill_rect(x - 1, y + 1, 5, 2, metal);
            c.set(x - 1, y + 1, shade(metal, 1.18));
            c.set(x + 3, y + 2, shade(metal, 0.78));
        }
        CitizenRole::Forager => {
            // Sickle/hoe blade sweeping from the handle.
            c.fill_rect(x, y + 3, 1, 3, wood_dark);
            c.fill_rect(x + 1, y + 2, 4, 1, metal);
            c.set(x + 4, y + 3, shade(metal, 1.16));
            c.set(x + 1, y + 2, shade(metal, 1.12));
        }
        CitizenRole::Scholar => {
            // Tablet and stylus rather than a weapon.
            c.fill_rect(x, y + 2, 4, 3, rgba(236, 224, 186));
            c.fill_rect(x, y + 2, 4, 1, wood);
            c.set(x + 1, y + 3, wood_dark);
            c.set(x + 2, y + 4, wood_dark);
            if raised {
                c.fill_rect(x + 4, y + 1, 1, 3, metal);
            }
        }
        CitizenRole::Healer => {
            // Herb bundle / pestle.
            c.fill_rect(x + 1, y + 2, 2, 3, rgba(236, 240, 234));
            c.set(x + 2, y + 2, rgba(208, 62, 74));
            c.set(x + 1, y + 4, rgba(88, 156, 82));
            c.set(x + 3, y + 4, rgba(88, 156, 82));
        }
    }
    // Visible handle segment so the head never reads as a floating prop.
    if matches!(role, CitizenRole::Builder | CitizenRole::Forager) {
        c.fill_rect(x + 1, y + 3, 1, 3, wood);
    }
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
    let shape = style % HUMAN_HEAD_SHAPES;
    let facial = (style / HUMAN_HEAD_SHAPES).min(HUMAN_BEARD_STYLES - 1);

    // Five skull/jaw silhouettes. All stop at row 8 so the chin outline can
    // overlap the body's neck without floating below it.
    match shape {
        0 => {
            // Soft oval face with a tapered chin.
            c.fill_rect(5, 2, 6, 5, base);
            c.set(4, 4, shade_col);
            c.set(11, 4, shade_col);
            c.set(4, 5, shade_col);
            c.set(11, 5, shade_col);
            c.fill_rect(6, 7, 4, 1, base);
            c.fill_rect(7, 8, 2, 1, base);
        }
        1 => {
            // Broad, square-jawed face.
            c.fill_rect(5, 2, 6, 6, base);
            c.fill_rect(5, 8, 6, 1, base);
            c.fill_rect(5, 2, 6, 1, cheek);
            c.set(4, 5, shade_col);
            c.set(11, 5, shade_col);
            c.set(4, 6, shade_col);
            c.set(11, 6, shade_col);
        }
        2 => {
            // Long, narrow face with high cheekbones.
            c.fill_rect(6, 1, 4, 7, base);
            c.fill_rect(6, 8, 4, 1, base);
            c.set(5, 3, shade_col);
            c.set(10, 3, shade_col);
            c.set(5, 5, shade_col);
            c.set(10, 5, shade_col);
            c.set(5, 7, shade_col);
            c.set(10, 7, shade_col);
        }
        3 => {
            // Round face with wide cheeks and a short chin.
            c.fill_rect(5, 2, 6, 4, base);
            c.fill_rect(4, 4, 8, 2, base);
            c.fill_rect(5, 6, 6, 2, base);
            c.fill_rect(6, 8, 4, 1, base);
            c.set(4, 3, cheek);
            c.set(11, 3, cheek);
            c.set(4, 5, shade_col);
            c.set(11, 5, shade_col);
        }
        _ => {
            // Angular heart-shaped face: wide brow, pointed chin.
            c.fill_rect(5, 2, 6, 3, base);
            c.fill_rect(4, 4, 8, 2, base);
            c.fill_rect(5, 6, 6, 1, base);
            c.fill_rect(6, 7, 4, 1, base);
            c.fill_rect(7, 8, 2, 1, base);
            c.set(4, 4, shade_col);
            c.set(11, 4, shade_col);
            c.set(5, 6, shade_col);
            c.set(10, 6, shade_col);
        }
    }

    // Ears, with an inner shadow pixel.
    c.set(4, 5, shade_col);
    c.set(11, 5, shade_col);
    c.set(4, 6, dark);
    c.set(11, 6, dark);

    // Face: shape-specific brows, two-tone eyes, nose and a mouth. The eye
    // stack (dark pupil over a lighter iris) stays readable at 1x and 8x.
    let eye = rgba(28, 24, 22);
    let iris = rgba(58, 48, 42);
    let brow = rgba(76, 62, 52);
    let brow_hi = rgba(118, 100, 84);
    let mouth = rgba(112, 76, 70);
    match shape {
        0 => {
            c.set(6, 3, brow);
            c.set(9, 3, brow);
            c.set(5, 3, shade_col);
            c.set(10, 3, shade_col);
        }
        1 => {
            c.fill_rect(5, 3, 2, 1, brow);
            c.fill_rect(9, 3, 2, 1, brow);
            c.set(6, 3, brow_hi);
        }
        2 => {
            // Arched brows: outer pixel one row lower.
            c.set(5, 3, brow_hi);
            c.set(6, 3, brow);
            c.set(9, 3, brow);
            c.set(10, 3, brow_hi);
            c.set(5, 4, shade_col);
            c.set(10, 4, shade_col);
        }
        3 => {
            c.set(6, 3, brow);
            c.set(9, 3, brow);
            c.set(5, 2, brow_hi);
            c.set(10, 2, brow_hi);
        }
        _ => {
            // Angled brow: inner pixel drops toward the nose.
            c.set(5, 3, brow);
            c.set(6, 3, brow_hi);
            c.set(9, 3, brow_hi);
            c.set(10, 3, brow);
            c.set(6, 2, shade_col);
            c.set(9, 2, shade_col);
        }
    }
    c.set(6, 4, eye);
    c.set(9, 4, eye);
    c.set(6, 5, iris);
    c.set(9, 5, iris);
    c.set(5, 5, cheek);
    c.set(10, 5, cheek);
    c.set(7, 5, nose);
    c.set(8, 5, nose);
    c.set(7, 6, dark);
    let mouth_y = match shape {
        0 => 6,
        _ => 7,
    };
    match shape {
        0 | 2 => {
            c.set(7, mouth_y, mouth);
            c.set(8, mouth_y, mouth);
        }
        3 => {
            c.set(6, 7, shade_col);
            c.set(7, 7, mouth);
            c.set(8, 7, mouth);
            c.set(9, 7, shade_col);
        }
        _ => {
            c.fill_rect(7, mouth_y, 2, 1, mouth);
        }
    }

    // Facial hair: clean, moustache/stubble, full beard, long patriarch beard.
    match facial {
        0 => {}
        1 => {
            let stubble = rgba(150, 138, 128);
            let moustache = rgba(104, 88, 74);
            c.fill_rect(6, 6, 4, 1, moustache);
            c.set(5, 6, stubble);
            c.set(10, 6, stubble);
            c.set(5, 7, stubble);
            c.set(10, 7, stubble);
            c.set(6, 8, stubble);
            c.set(7, 8, stubble);
            c.set(8, 8, stubble);
            c.set(9, 8, stubble);
        }
        2 => {
            let beard = rgba(88, 72, 56);
            let beard_hi = rgba(122, 102, 82);
            let beard_low = rgba(66, 54, 44);
            c.fill_rect(5, 6, 6, 1, beard);
            c.fill_rect(5, 7, 6, 1, beard);
            c.fill_rect(6, 8, 4, 1, beard);
            c.set(5, 6, beard_hi);
            c.set(10, 6, beard_hi);
            c.set(7, 6, beard_low);
            c.set(8, 6, beard_low);
            c.set(6, 8, beard_low);
            c.set(9, 8, beard_low);
        }
        _ => {
            // Long patriarch beard: broader at the jaw, pointed at the chin,
            // with sideburns climbing to the cheekbones and a bright centre.
            let beard = rgba(84, 68, 54);
            let beard_hi = rgba(128, 108, 88);
            let beard_low = rgba(58, 46, 38);
            c.fill_rect(5, 5, 1, 2, beard);
            c.fill_rect(10, 5, 1, 2, beard);
            c.fill_rect(5, 6, 6, 1, beard);
            c.fill_rect(4, 7, 8, 1, beard);
            c.fill_rect(5, 8, 6, 1, beard);
            c.set(6, 6, beard_hi);
            c.set(9, 6, beard_hi);
            c.set(7, 6, beard_low);
            c.set(8, 6, beard_low);
            c.set(6, 8, beard_hi);
            c.set(9, 8, beard_low);
            c.set(4, 7, beard_low);
            c.set(11, 7, beard_low);
        }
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
    match style % HUMAN_HAIR_FRAMES {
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
        7 => {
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
        8 => {
            // Undercut: shaved sides, swept top with a hard part.
            c.fill_rect(6, 0, 4, 2, base);
            c.fill_rect(5, 1, 1, 2, dark);
            c.fill_rect(10, 1, 1, 2, dark);
            c.fill_rect(5, 2, 7, 1, base);
            c.fill_rect(4, 3, 1, 1, shade(dark, 0.82));
            c.fill_rect(11, 3, 1, 1, shade(dark, 0.82));
            c.set(6, 0, hi);
            c.set(9, 1, dark);
            c.set(10, 2, shade(base, 0.86));
        }
        9 => {
            // Wavy shoulder-length bob with a lit crown.
            c.fill_rect(4, 1, 8, 2, base);
            c.fill_rect(4, 2, 2, 6, base);
            c.fill_rect(10, 2, 2, 6, base);
            c.fill_rect(5, 7, 2, 2, base);
            c.fill_rect(9, 7, 2, 2, base);
            c.set(5, 1, hi);
            c.set(8, 0, hi);
            c.set(4, 5, dark);
            c.set(11, 4, dark);
            c.set(6, 3, dark);
            c.set(9, 8, dark);
        }
        10 => {
            // Twin braids with tie bands.
            c.fill_rect(5, 1, 6, 2, base);
            c.fill_rect(4, 2, 1, 3, base);
            c.fill_rect(11, 2, 1, 3, base);
            c.fill_rect(3, 4, 1, 5, base);
            c.fill_rect(12, 4, 1, 5, base);
            c.set(3, 6, dark);
            c.set(12, 6, dark);
            c.set(3, 9, dark);
            c.set(12, 9, dark);
            c.set(6, 1, hi);
            c.set(9, 1, dark);
        }
        _ => {
            // Long flowing hair with a centre part and bright inner strands.
            c.fill_rect(4, 1, 8, 2, base);
            c.fill_rect(4, 2, 1, 8, base);
            c.fill_rect(11, 2, 1, 8, base);
            c.fill_rect(5, 8, 2, 2, base);
            c.fill_rect(9, 8, 2, 2, base);
            c.set(8, 0, dark);
            c.set(5, 2, hi);
            c.set(10, 2, hi);
            c.set(4, 6, dark);
            c.set(11, 7, dark);
            c.set(6, 9, dark);
        }
    }
    c
}

/// North-facing body: the walk silhouette and palette are reused, but the
/// chest panel, apron front and collar are erased and replaced with authored
/// back art (yoke, spine seam, belt, cape, culture mantle and role gear).
/// This is a real back, not a tint of the front.
fn make_humanoid_back_body_layer(
    tier: usize,
    cult: CultureStyle,
    role: CitizenRole,
    wealth: WealthTier,
    frame: usize,
    outline: [u8; 4],
) -> PixelCanvas {
    let mut c = make_humanoid_body_layer(tier, cult, role, wealth, frame, [0; 4]);
    let spec = outfit_spec(tier, cult, role, wealth);
    let base = spec.base;
    let accent = spec.accent;
    let trim = spec.trim;
    let leather = rgba(132, 92, 56);
    let light = mix(base, rgba(255, 255, 255), 0.16);
    let dark = shade(base, 0.76);

    // Remove the whole front torso and the apron/coat-tail top. Legs, arms and
    // boots keep their exact walk cells so the feet and stride are unchanged.
    let clear_to = spec.hem.max(15) + 1;
    c.fill_rect(4, 9, 8, (clear_to - 9).max(1), [0, 0, 0, 0]);

    let (tx, tw) = match spec.garment {
        GarmentKind::Coat | GarmentKind::Robe => (3, 10),
        _ => (4, 8),
    };
    // Back panel.
    c.fill_rect(tx, 9, tw, 7, base);
    c.fill_rect(tx + 1, 9, tw - 2, 1, light);
    c.fill_rect(tx, 10, 1, 2, light);
    c.fill_rect(tx + tw - 1, 10, 1, 2, dark);
    // Yoke across the shoulder blades.
    c.fill_rect(tx, 9, tw, 1, trim);
    c.set(tx, 10, trim);
    c.set(tx + tw - 1, 10, trim);
    // Spine seam and belt.
    c.fill_rect(8, 10, 1, 3, dark);
    c.set(7, 10, shade(base, 0.9));
    c.set(7, 12, shade(base, 0.9));
    c.fill_rect(tx, 13, tw, 1, spec.lower);
    c.fill_rect(7, 13, 2, 1, trim);
    c.set(7, 14, shade(trim, 0.82));
    c.set(tx, 14, shade(base, 0.82));
    c.set(tx + tw - 1, 14, shade(base, 0.82));

    // Back skirt / coat tails. The apron reads as a plain tunic from behind.
    match spec.garment {
        GarmentKind::Pelt => {
            c.fill_rect(4, 12, 8, 3, shade(base, 0.9));
            for x in [4, 6, 8, 10, 11] {
                c.set(x, 14, dark);
            }
        }
        GarmentKind::Tunic | GarmentKind::Apron => {
            c.fill_rect(4, 12, 8, 4, shade(base, 0.9));
            c.fill_rect(4, 15, 8, 1, trim);
            c.set(4, 16, trim);
            c.set(11, 16, trim);
            if spec.garment == GarmentKind::Apron {
                // Crossed apron ties on the back.
                for (x, y) in [(5, 11), (6, 12), (9, 12), (10, 11)] {
                    c.set(x, y, shade(leather, 0.9));
                }
                c.set(7, 13, shade(leather, 1.12));
            }
        }
        GarmentKind::Coat => {
            c.fill_rect(3, 12, 4, 5, shade(base, 0.9));
            c.fill_rect(9, 12, 4, 5, shade(base, 0.9));
            c.set(3, 17, trim);
            c.set(12, 17, trim);
            c.fill_rect(5, 16, 1, 1, shade(base, 0.7));
            c.fill_rect(10, 16, 1, 1, shade(base, 0.7));
        }
        GarmentKind::Robe => {
            for y in 12..=spec.hem {
                let flare = if y >= 16 { 1 } else { 0 };
                c.fill_rect(4 - flare, y, 8 + flare * 2, 1, shade(base, 0.9));
            }
            c.fill_rect(3, spec.hem, 10, 1, trim);
            c.set(4, spec.hem - 1, accent);
            c.set(11, spec.hem - 1, accent);
        }
    }

    // Culture read from behind.
    match cult {
        CultureStyle::Timberland => {
            for i in 0..5 {
                c.set(5 + i, 9 + i, shade(leather, 0.82));
            }
            c.set(5, 12, shade(leather, 1.1));
        }
        CultureStyle::Sunstone => {
            for i in 0..4 {
                c.set(10 - i, 9 + i, accent);
                c.set(9 - i, 9 + i, shade(accent, 1.12));
            }
        }
        CultureStyle::Verdant => {
            c.set(5, 10, rgba(218, 196, 76));
            c.set(6, 10, rgba(92, 152, 76));
            c.set(10, 12, rgba(92, 152, 76));
        }
        CultureStyle::Highland => {
            c.fill_rect(4, 9, 8, 1, rgba(226, 220, 208));
            c.set(5, 10, rgba(206, 200, 190));
            c.set(10, 10, rgba(206, 200, 190));
            c.set(7, 9, rgba(240, 236, 228));
        }
    }

    // Role-specific back gear, always attached to the body.
    match role {
        CitizenRole::Forager => {
            // Woven gathering basket slung across the back.
            c.fill_rect(4, 10, 3, 3, shade(leather, 1.04));
            c.fill_rect(4, 10, 3, 1, shade(leather, 0.78));
            c.set(4, 12, shade(leather, 0.86));
            c.set(6, 12, shade(leather, 0.86));
            c.set(4, 9, rgba(102, 174, 84));
            c.set(6, 9, rgba(212, 176, 82));
        }
        CitizenRole::Builder => {
            // Tool belt and a hanging mallet head.
            c.fill_rect(9, 12, 2, 1, trim);
            c.fill_rect(10, 13, 1, 3, leather);
            c.set(9, 15, shade(leather, 1.18));
            c.set(11, 15, shade(leather, 1.18));
        }
        CitizenRole::Scholar => {
            // Satchel and a strapped book.
            c.fill_rect(5, 10, 3, 3, shade(base, 0.74));
            c.set(5, 10, accent);
            c.set(7, 12, trim);
            for y in 9..13 {
                c.set(9, y, shade(leather, 0.84));
            }
        }
        CitizenRole::Healer => {
            // Herb pouch with a pale cross.
            c.fill_rect(4, 11, 3, 3, rgba(232, 238, 232));
            c.set(5, 12, rgba(208, 62, 74));
            c.set(4, 10, rgba(88, 156, 82));
        }
    }
    if wealth == WealthTier::Wealthy {
        c.set(3, 10, trim);
        c.set(12, 10, trim);
    }
    paint_stride_marks(&mut c, frame, tier, cult, &spec);
    c.apply_outline(outline);
    c
}

/// East-facing profile body. The far leg and far arm are darker and one pixel
/// behind the near side; the head layer supplies the nose and one eye. Every
/// frame keeps both boots on rows 20-21.
fn make_humanoid_side_body_layer(
    tier: usize,
    cult: CultureStyle,
    role: CitizenRole,
    wealth: WealthTier,
    frame: usize,
    outline: [u8; 4],
) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    let spec = outfit_spec(tier, cult, role, wealth);
    let base = spec.base;
    let accent = spec.accent;
    let trim = spec.trim;
    let lower = spec.lower;
    let boots = spec.boots;
    let leather = rgba(132, 92, 56);
    let light = mix(base, rgba(255, 255, 255), 0.18);
    let dark = shade(base, 0.72);
    let (near_dx, far_dx, near_lift, far_lift) = match frame % HUMAN_WALK_FRAMES {
        0 => (2, -2, 0, 0),
        1 => (1, 0, 0, 1),
        2 => (-2, 2, 0, 0),
        _ => (0, 1, 1, 0),
    };
    let near_x = 9 + near_dx;
    let far_x = 6 + far_dx;
    let near_boot = 20 - near_lift;
    let far_boot = 20 - far_lift;

    if spec.cape {
        let cape = shade(accent, 0.62);
        c.fill_rect(2, 9, 3, 8, cape);
        c.fill_rect(2, 9, 1, 8, shade(cape, 1.17));
        c.set(2, 16, trim);
    }

    // Far leg first, then the near leg overlapping it.
    c.fill_rect(far_x, 15, 2, 5 - far_lift, shade(lower, 0.72));
    c.fill_rect(far_x, far_boot, 2, 2, shade(boots, 0.7));
    c.fill_rect(near_x, 15, 2, 5 - near_lift, lower);
    c.fill_rect(near_x, near_boot, 2, 2, boots);
    c.set(near_x, 16, shade(lower, 1.22));
    c.set(near_x, near_boot + 1, shade(boots, 0.74));

    // Profile garment. The front edge is a little wider than the back.
    match spec.garment {
        GarmentKind::Pelt => {
            c.fill_rect(4, 11, 8, 3, shade(base, 0.9));
            for x in [4, 6, 8, 10] {
                c.set(x, 13, dark);
            }
        }
        GarmentKind::Tunic => {
            c.fill_rect(4, 12, 8, 4, shade(base, 0.9));
            c.fill_rect(4, 15, 8, 1, trim);
            c.set(10, 16, trim);
        }
        GarmentKind::Apron => {
            c.fill_rect(4, 12, 8, 4, shade(base, 0.9));
            c.fill_rect(9, 11, 3, 5, shade(leather, 1.02));
            c.fill_rect(9, 11, 3, 1, shade(leather, 1.2));
            c.set(10, 14, trim);
            c.fill_rect(4, 15, 8, 1, trim);
        }
        GarmentKind::Coat => {
            c.fill_rect(4, 12, 8, 5, shade(base, 0.9));
            c.set(4, 17, trim);
            c.set(11, 17, trim);
            c.fill_rect(11, 15, 1, 2, shade(base, 0.7));
        }
        GarmentKind::Robe => {
            for y in 12..=spec.hem {
                let flare = if y >= 16 { 1 } else { 0 };
                c.fill_rect(4 - flare, y, 8 + flare * 2, 1, shade(base, 0.9));
            }
            c.fill_rect(3, spec.hem, 9, 1, trim);
            c.set(10, spec.hem - 1, accent);
        }
    }

    // Narrow profile torso.
    c.fill_rect(5, 9, 6, 6, base);
    c.fill_rect(5, 9, 6, 1, light);
    c.fill_rect(10, 10, 1, 3, mix(base, accent, 0.28));
    c.fill_rect(5, 13, 6, 1, lower);
    c.fill_rect(5, 12, 6, 1, trim);
    c.set(5, 10, light);
    c.set(6, 14, shade(base, 0.8));
    // Belt pouch and role kit on the near hip.
    match role {
        CitizenRole::Forager => {
            c.fill_rect(10, 12, 2, 3, shade(leather, 1.02));
            c.set(10, 12, shade(leather, 0.78));
            c.set(11, 14, rgba(102, 174, 84));
        }
        CitizenRole::Builder => {
            c.fill_rect(10, 12, 1, 3, leather);
            c.set(11, 13, trim);
        }
        CitizenRole::Scholar => {
            c.fill_rect(5, 11, 2, 3, accent);
            c.set(5, 13, trim);
        }
        CitizenRole::Healer => {
            c.fill_rect(9, 12, 2, 3, rgba(238, 242, 238));
            c.set(10, 13, rgba(208, 62, 74));
        }
    }
    if spec.satchel {
        for y in 10..15 {
            c.set(6, y, shade(leather, 0.82));
        }
    }
    if spec.high_collar {
        c.fill_rect(6, 9, 4, 1, trim);
        c.set(9, 10, trim);
    }

    // Far arm is a muted sliver behind the torso; near arm swings with the
    // gait so the profile never looks like a cardboard cut-out.
    let arm_swing = match frame % HUMAN_WALK_FRAMES {
        0 => 1,
        2 => -1,
        _ => 0,
    };
    c.fill_rect(5, 10 + arm_swing, 1, 3, shade(base, 0.7));
    let near_arm_y = 10 - arm_swing;
    let sleeve_len = if spec.long_sleeve { 5 } else { 3 };
    c.fill_rect(11, near_arm_y, 2, sleeve_len, base);
    c.set(12, near_arm_y, light);
    let hand_y = near_arm_y + sleeve_len - 1;
    c.set(11, hand_y, spec.skin);
    c.set(12, hand_y, spec.skin);
    c.set(12, hand_y - 1, trim);
    // Neck between the collar and the profile skull.
    c.fill_rect(8, 8, 2, 1, spec.skin);

    if tier == 0 {
        c.set(6, 11, rgba(238, 230, 206));
        c.set(9, 11, rgba(238, 230, 206));
    }
    paint_stride_marks(&mut c, frame, tier, cult, &spec);
    c.apply_outline(outline);
    c
}

fn make_humanoid_pose_body_layer(
    tier: usize,
    cult: CultureStyle,
    role: CitizenRole,
    wealth: WealthTier,
    pose: FrontPose,
    outline: [u8; 4],
) -> PixelCanvas {
    if pose == FrontPose::Slump {
        return make_humanoid_slump_layer(tier, cult, role, wealth, outline);
    }
    make_humanoid_body_with_pose(
        tier,
        cult,
        role,
        wealth,
        pose.walk_frame(),
        Some(pose),
        outline,
    )
}

/// Kneeling collapse used by the death pose. Boots stay on the ground row, the
/// torso drops onto the heels and both hands reach the soil.
fn make_humanoid_slump_layer(
    tier: usize,
    cult: CultureStyle,
    role: CitizenRole,
    wealth: WealthTier,
    outline: [u8; 4],
) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    let spec = outfit_spec(tier, cult, role, wealth);
    let base = spec.base;
    let trim = spec.trim;
    let lower = spec.lower;
    let boots = spec.boots;
    let light = mix(base, rgba(255, 255, 255), 0.16);
    let dark = shade(base, 0.7);
    // Folded legs and boots on the same ground rect as every other pose.
    c.fill_rect(4, 18, 8, 2, lower);
    c.fill_rect(4, 17, 3, 2, shade(lower, 1.12));
    c.fill_rect(9, 17, 3, 2, shade(lower, 0.82));
    c.fill_rect(3, 20, 3, 2, boots);
    c.fill_rect(10, 20, 3, 2, boots);
    c.set(4, 21, shade(boots, 0.7));
    c.set(12, 21, shade(boots, 0.7));
    // Crumpled torso.
    c.fill_rect(4, 12, 8, 6, base);
    c.fill_rect(4, 12, 8, 1, light);
    c.fill_rect(4, 14, 8, 1, trim);
    c.fill_rect(5, 16, 6, 1, lower);
    c.set(4, 17, dark);
    c.set(11, 17, dark);
    // Arms braced on the ground.
    c.fill_rect(2, 13, 2, 6, base);
    c.fill_rect(12, 13, 2, 6, base);
    c.fill_rect(2, 19, 2, 2, spec.skin);
    c.fill_rect(12, 19, 2, 2, spec.skin);
    c.set(2, 13, light);
    c.set(13, 13, light);
    c.set(3, 15, trim);
    c.set(12, 15, trim);
    // Torn hem / scuff marks keep the silhouette readable on the ground.
    for x in [4, 6, 9, 11] {
        c.set(x, 17, dark);
    }
    if tier == 0 {
        c.set(7, 14, rgba(238, 230, 206));
    }
    c.apply_outline(outline);
    c
}

/// Back of the skull. Grayscale for skin tint; deliberately no facial marks.
fn make_humanoid_back_head_layer(style: usize, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    let base = rgba(255, 255, 255);
    let shade_col = rgba(205, 197, 190);
    let dark = rgba(142, 132, 124);
    let shape = style % HUMAN_HEAD_SHAPES;
    match shape {
        0 => {
            c.fill_rect(5, 2, 6, 5, base);
            c.fill_rect(6, 7, 4, 1, base);
            c.fill_rect(7, 8, 2, 1, base);
            c.set(4, 4, shade_col);
            c.set(11, 4, shade_col);
        }
        1 => {
            c.fill_rect(5, 2, 6, 6, base);
            c.fill_rect(5, 8, 6, 1, base);
            c.set(4, 4, shade_col);
            c.set(11, 4, shade_col);
        }
        2 => {
            c.fill_rect(6, 1, 4, 7, base);
            c.fill_rect(6, 8, 4, 1, base);
            c.set(5, 3, shade_col);
            c.set(10, 3, shade_col);
            c.set(5, 6, shade_col);
            c.set(10, 6, shade_col);
        }
        3 => {
            c.fill_rect(5, 2, 6, 4, base);
            c.fill_rect(4, 4, 8, 2, base);
            c.fill_rect(5, 6, 6, 2, base);
            c.fill_rect(6, 8, 4, 1, base);
            c.set(4, 3, shade_col);
            c.set(11, 3, shade_col);
        }
        _ => {
            c.fill_rect(5, 2, 6, 3, base);
            c.fill_rect(4, 4, 8, 2, base);
            c.fill_rect(5, 6, 6, 1, base);
            c.fill_rect(6, 7, 4, 1, base);
            c.fill_rect(7, 8, 2, 1, base);
            c.set(4, 4, shade_col);
            c.set(11, 4, shade_col);
        }
    }
    // Ears and the shadowed nape.
    c.set(4, 5, shade_col);
    c.set(11, 5, shade_col);
    c.set(4, 6, dark);
    c.set(11, 6, dark);
    c.fill_rect(6, 3, 4, 1, shade_col);
    c.set(7, 4, shade_col);
    c.set(8, 4, dark);
    c.set(7, 6, shade_col);
    c.set(8, 6, shade_col);
    c.set(7, 8, shade_col);
    c.set(8, 8, shade_col);
    c.apply_outline(outline);
    c
}

/// East-facing profile skull: forehead, nose, one eye, ear and an optional
/// beard. The nose is the readable anchor when the body stands in profile.
fn make_humanoid_side_head_layer(style: usize, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    let base = rgba(255, 255, 255);
    let shade_col = rgba(205, 197, 190);
    let cheek = rgba(222, 212, 202);
    let nose = rgba(188, 176, 166);
    let dark = rgba(142, 132, 124);
    let shape = style % HUMAN_HEAD_SHAPES;
    let facial = (style / HUMAN_HEAD_SHAPES).min(HUMAN_BEARD_STYLES - 1);
    match shape {
        0 => {
            c.fill_rect(5, 2, 5, 5, base);
            c.fill_rect(6, 7, 3, 1, base);
            c.fill_rect(7, 8, 2, 1, base);
            c.set(4, 4, shade_col);
            c.set(9, 2, shade_col);
        }
        1 => {
            c.fill_rect(5, 2, 5, 6, base);
            c.fill_rect(5, 8, 4, 1, base);
            c.set(4, 5, shade_col);
            c.set(9, 3, shade_col);
        }
        2 => {
            c.fill_rect(6, 1, 4, 7, base);
            c.fill_rect(6, 8, 3, 1, base);
            c.set(5, 3, shade_col);
            c.set(9, 2, shade_col);
            c.set(5, 6, shade_col);
        }
        3 => {
            c.fill_rect(5, 2, 5, 4, base);
            c.fill_rect(5, 4, 4, 2, base);
            c.fill_rect(6, 6, 3, 2, base);
            c.fill_rect(6, 8, 2, 1, base);
            c.set(4, 3, cheek);
            c.set(4, 5, shade_col);
        }
        _ => {
            c.fill_rect(5, 2, 5, 3, base);
            c.fill_rect(5, 4, 4, 2, base);
            c.fill_rect(6, 6, 3, 1, base);
            c.fill_rect(7, 7, 2, 1, base);
            c.fill_rect(8, 8, 1, 1, base);
            c.set(4, 4, shade_col);
            c.set(9, 3, shade_col);
        }
    }
    // Ear.
    c.set(5, 5, shade_col);
    c.set(5, 6, dark);
    // Nose bridge and tip at the front (east) edge.
    c.set(9, 4, cheek);
    c.set(10, 5, nose);
    c.set(10, 6, nose);
    c.set(9, 6, shade_col);
    // One eye, brow and the near cheek.
    c.set(8, 3, rgba(76, 62, 52));
    c.set(8, 4, rgba(28, 24, 22));
    c.set(7, 5, cheek);
    c.set(8, 5, cheek);
    c.set(8, 6, shade_col);
    // Mouth at the profile edge.
    c.set(9, 7, rgba(112, 76, 70));
    // Beards.
    match facial {
        0 => {}
        1 => {
            let stubble = rgba(150, 138, 128);
            c.set(6, 7, stubble);
            c.set(7, 7, stubble);
            c.set(8, 7, stubble);
            c.set(9, 8, stubble);
            c.set(6, 8, stubble);
            c.set(7, 8, stubble);
        }
        2 => {
            let beard = rgba(88, 72, 56);
            let beard_hi = rgba(122, 102, 82);
            c.fill_rect(6, 6, 3, 1, beard);
            c.fill_rect(6, 7, 4, 1, beard);
            c.fill_rect(6, 8, 3, 1, beard);
            c.set(6, 6, beard_hi);
            c.set(9, 7, beard_hi);
            c.set(8, 8, shade(beard, 0.8));
        }
        _ => {
            let beard = rgba(84, 68, 54);
            let beard_hi = rgba(128, 108, 88);
            c.fill_rect(5, 5, 1, 2, beard);
            c.fill_rect(6, 6, 3, 1, beard);
            c.fill_rect(5, 7, 5, 1, beard);
            c.fill_rect(6, 8, 4, 1, beard);
            c.set(6, 6, beard_hi);
            c.set(9, 7, beard_hi);
            c.set(6, 8, shade(beard, 0.8));
        }
    }
    c.apply_outline(outline);
    c
}

/// Back hair: the full silhouette reads as a crown and fall of hair, with no
/// parting or fringe on the (invisible) face side.
fn make_humanoid_back_hair_layer(style: usize) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    let base = rgba(238, 238, 238);
    let hi = rgba(255, 255, 255);
    let dark = rgba(194, 194, 194);
    let style = style % HUMAN_HAIR_FRAMES;
    // `cap` is how far the hair covers the back of the skull; `fall` is how far
    // the side locks reach. From behind the crown must be fully covered or the
    // skin patch reads as a face, so the cap is drawn across the whole skull.
    let (cap, fall) = match style {
        0 => (3, 4),
        1 => (6, 8),
        2 => (4, 4),
        3 => (2, 3),
        4 => (2, 3),
        5 => (7, 9),
        6 => (5, 5),
        7 => (5, 6),
        8 => (2, 3),
        9 => (7, 8),
        10 => (4, 7),
        _ => (8, 10),
    };
    // Rounded crown: narrow at the top, widest at the temples.
    c.fill_rect(6, 0, 4, 1, base);
    c.fill_rect(5, 1, 6, 1, base);
    c.fill_rect(4, 2, 8, 1, base);
    // Back mass with a honest nape window so the head never becomes a solid
    // hair brick and the neck stays readable against the shoulders.
    for y in 3..=cap {
        let inset = usize::from(y >= 5);
        for x in (4 + inset)..(12 - inset) {
            if y >= 7 && (x == 7 || x == 8) {
                continue;
            }
            c.set(x as i32, y as i32, base);
        }
    }
    // Side locks. Long styles fall over the shoulders; short styles stop at
    // the jaw line.
    for y in 2..=fall {
        c.set(4, y as i32, base);
        c.set(11, y as i32, base);
    }
    if fall >= 7 {
        c.set(3, 6, shade(base, 0.92));
        c.set(3, 7, base);
        c.set(12, 6, shade(base, 0.92));
        c.set(12, 7, base);
    }
    // Crown volume and a lit top ridge.
    c.set(6, 1, hi);
    c.set(9, 1, dark);
    c.set(5, 2, hi);
    c.set(10, 2, dark);
    c.set(4, fall, dark);
    c.set(11, fall, dark);
    // Strand breaks keep the back mass from reading as a solid helmet.
    c.set(6, cap.min(5), shade(base, 0.9));
    c.set(9, cap.min(5), shade(base, 0.88));
    // Style accents.
    match style {
        2 => {
            c.fill_circle(8, 0, 2, base);
            c.set(7, 0, hi);
        }
        3 => {
            // Braided crest running down the centre of the back.
            c.fill_rect(7, 0, 2, 4, base);
            c.set(8, 0, hi);
            c.set(7, 4, dark);
        }
        6 => {
            for &(x, y) in &[(3, 4), (4, 3), (12, 3), (12, 5)] {
                c.set(x, y, base);
            }
        }
        7 => {
            c.fill_rect(12, 3, 2, 1, base);
            c.fill_rect(13, 4, 2, 1, base);
            c.set(14, 5, dark);
        }
        10 => {
            c.fill_rect(2, 3, 1, 5, base);
            c.fill_rect(13, 3, 1, 5, base);
            c.set(2, 6, dark);
            c.set(13, 6, dark);
        }
        _ => {}
    }
    c
}

/// Feathered profile hair: volume at the back of the skull, a short fringe at
/// the brow, and the same twelve style accents as the front sheet.
fn make_humanoid_side_hair_layer(style: usize) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    let base = rgba(238, 238, 238);
    let hi = rgba(255, 255, 255);
    let dark = rgba(194, 194, 194);
    let style = style % HUMAN_HAIR_FRAMES;
    let (back_len, crown, fringe) = match style {
        0 => (4, 2, 1),
        1 => (8, 2, 1),
        2 => (4, 3, 1),
        3 => (3, 3, 0),
        4 => (2, 1, 0),
        5 => (9, 2, 2),
        6 => (5, 3, 2),
        7 => (6, 2, 1),
        8 => (3, 2, 0),
        9 => (8, 3, 2),
        10 => (7, 2, 1),
        _ => (10, 2, 2),
    };
    c.fill_rect(4, 1, 6, crown, base);
    c.fill_rect(3, 2, 2, back_len, base);
    c.fill_rect(4, 2, 1, back_len.saturating_sub(1).max(2), base);
    // Nape fall.
    if back_len >= 6 {
        c.fill_rect(4, 6, 2, 1, base);
    }
    if back_len >= 8 {
        c.fill_rect(4, 8, 2, 1, base);
    }
    // Fringe over the brow.
    if fringe >= 1 {
        c.fill_rect(9, 1, 1, 2, base);
        c.set(9, 2, dark);
    }
    if fringe >= 2 {
        c.set(8, 2, base);
        c.set(8, 3, dark);
    }
    c.fill_rect(6, 0, 3, 1, base);
    c.set(6, 1, hi);
    c.set(9, 1, dark);
    c.set(3, back_len, dark);
    match style {
        2 => {
            c.fill_circle(6, 0, 2, base);
            c.set(5, 0, hi);
        }
        3 => {
            c.fill_rect(6, 0, 1, 3, base);
            c.set(6, 0, hi);
        }
        6 => {
            c.set(2, 4, base);
            c.set(3, 3, base);
            c.set(2, 6, base);
        }
        7 => {
            c.fill_rect(2, 3, 2, 1, base);
            c.fill_rect(1, 4, 2, 1, base);
            c.set(1, 5, dark);
        }
        10 => {
            c.fill_rect(2, 3, 1, 5, base);
            c.set(2, 6, dark);
            c.set(2, 8, dark);
        }
        _ => {}
    }
    c
}

/// Tool drawn in the near profile hand. Mirrors the role silhouette of the
/// front tool but sits at x=9..13 so the hand at the profile edge holds it.
fn make_humanoid_side_tool_layer(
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
    let swing = match frame % HUMAN_WALK_FRAMES {
        0 => 1,
        2 => -1,
        _ => 0,
    };
    match role {
        CitizenRole::Forager => {
            if has_tool {
                c.fill_rect(11, 10 + swing, 1, 8, wood);
                c.set(11, 18 + swing, metal);
                c.set(10, 17 + swing, metal);
                c.set(12, 16 + swing, wood_dark);
            } else {
                c.fill_rect(10, 13 + swing, 4, 4, shade(wood, 0.94));
                c.fill_rect(10, 13 + swing, 4, 1, wood_dark);
                c.set(11, 12 + swing, rgba(96, 168, 78));
                c.set(13, 12 + swing, rgba(212, 176, 82));
            }
        }
        CitizenRole::Builder => {
            c.fill_rect(11, 10 + swing, 2, 6, wood);
            c.fill_rect(9, 9 + swing, 5, 2, if has_tool { metal } else { rgba(118, 108, 94) });
            c.set(10, 10 + swing, shade(metal, 0.76));
            c.set(12, 8 + swing, shade(metal, 1.16));
        }
        CitizenRole::Scholar => {
            c.fill_rect(10, 11 + swing, 3, 4, shade(wood, 0.92));
            c.set(11, 12 + swing, wood_dark);
            c.set(11, 14 + swing, wood_dark);
            if has_tool {
                c.fill_rect(13, 10 + swing, 1, 3, rgba(218, 184, 88));
            }
        }
        CitizenRole::Healer => {
            c.fill_rect(10, 11 + swing, 3, 4, rgba(238, 242, 238));
            c.fill_rect(11, 12 + swing, 1, 2, rgba(208, 62, 74));
            c.set(10, 11 + swing, metal);
            if has_tool {
                c.set(13, 10 + swing, rgba(88, 156, 82));
            }
        }
    }
    c.apply_outline(outline);
    c
}

/// Shared wooden crate for profile carry poses. The hands drawn by the side
/// body sit at its left and right edges.
fn make_humanoid_carry_prop_layer(outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    let wood = rgba(146, 100, 58);
    let wood_dark = rgba(94, 62, 36);
    let wood_hi = rgba(188, 142, 86);
    c.fill_rect(8, 11, 5, 4, wood);
    c.fill_rect(8, 11, 5, 1, wood_hi);
    c.fill_rect(8, 14, 5, 1, wood_dark);
    c.fill_rect(10, 11, 1, 4, wood_dark);
    c.set(9, 12, wood_hi);
    c.set(12, 13, wood_dark);
    c.apply_outline(outline);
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
    let red = rgba(210, 62, 72);
    match role {
        CitizenRole::Forager => {
            if has_tool {
                match tier {
                    0 => {
                        // Digging stick with a lashed stone point.
                        c.fill_rect(2, 10, 1, 8, wood);
                        c.set(2, 18, metal);
                        c.set(1, 17, metal);
                        c.set(3, 16, wood_dark);
                    }
                    1 => {
                        // Wooden-handled sickle.
                        c.fill_rect(2, 10, 1, 6, wood_dark);
                        c.fill_rect(3, 14, 4, 1, metal);
                        c.fill_rect(5, 12, 2, 1, metal);
                        c.set(6, 13, shade(metal, 1.16));
                    }
                    2 => {
                        // Longer scythe blade.
                        c.fill_rect(2, 9, 1, 8, wood_dark);
                        c.fill_rect(3, 15, 6, 1, metal);
                        c.fill_rect(7, 13, 2, 1, metal);
                        c.set(8, 12, shade(metal, 1.16));
                    }
                    _ => {
                        // Light alloy pruning hook.
                        c.fill_rect(2, 10, 1, 6, wood);
                        c.fill_rect(3, 14, 3, 1, metal);
                        c.fill_rect(5, 12, 2, 1, metal);
                        c.set(6, 13, shade(metal, 1.2));
                        c.set(4, 15, rgba(96, 176, 88));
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
            c.fill_rect(12, 10, 2, 6, wood);
            let head = if has_tool { metal } else { rgba(118, 108, 94) };
            match tier {
                0 => {
                    c.fill_rect(10, 9, 5, 2, head);
                    c.set(11, 10, shade(head, 0.76));
                }
                1 => {
                    c.fill_rect(11, 9, 3, 2, head);
                    c.set(11, 8, shade(head, 1.16));
                }
                2 => {
                    c.fill_rect(10, 9, 5, 2, head);
                    c.set(10, 11, shade(metal, 0.82));
                    c.set(13, 8, shade(metal, 1.18));
                }
                _ => {
                    // Powered driver with a bright chuck.
                    c.fill_rect(10, 9, 5, 3, head);
                    c.fill_rect(11, 12, 3, 2, shade(metal, 0.84));
                    c.set(12, 14, rgba(80, 212, 236));
                }
            }
        }
        CitizenRole::Scholar => {
            match tier {
                0 => {
                    // Clay tablet and stylus.
                    c.fill_rect(11, 11, 3, 4, shade(wood, 0.92));
                    c.set(12, 12, wood_dark);
                    c.set(12, 14, wood_dark);
                    if has_tool {
                        c.fill_rect(14, 10, 1, 3, rgba(218, 184, 88));
                    }
                }
                1 => {
                    // Rolled scroll.
                    c.fill_rect(10, 11, 5, 2, rgba(236, 224, 186));
                    c.set(9, 11, rgba(160, 124, 72));
                    c.set(15, 11, rgba(160, 124, 72));
                    c.set(12, 12, rgba(142, 108, 62));
                    if has_tool {
                        c.fill_rect(11, 13, 3, 1, rgba(72, 112, 186));
                    }
                }
                2 => {
                    // Bound book with gilded spine.
                    c.fill_rect(11, 10, 4, 5, rgba(72, 112, 186));
                    c.fill_rect(11, 10, 1, 5, rgba(48, 74, 132));
                    c.fill_rect(12, 11, 2, 1, rgba(238, 234, 210));
                    c.set(12, 13, rgba(238, 234, 210));
                    if has_tool {
                        c.set(15, 10, rgba(218, 184, 88));
                        c.set(15, 14, rgba(218, 184, 88));
                    }
                }
                _ => {
                    // Datapad with a glowing screen.
                    c.fill_rect(10, 10, 5, 5, rgba(54, 66, 84));
                    c.fill_rect(11, 11, 3, 3, rgba(84, 208, 232));
                    c.set(11, 11, rgba(210, 250, 255));
                    c.set(15, 10, rgba(238, 220, 130));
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
    // Shift the finished prop with the carrying hand. Authoring it at row 0
    // and translating the whole canvas guarantees all four walk frames differ
    // and that the grip never drifts away from the sleeve.
    let dy = WalkPose::tool_dy(role, has_tool, frame);
    let dx = WalkPose::tool_dx(role, has_tool, frame);
    if dx != 0 || dy != 0 {
        let mut shifted = PixelCanvas::new(c.w, c.h);
        for y in 0..c.h {
            let ny = y as i32 + dy;
            if ny < 0 || ny as usize >= c.h {
                continue;
            }
            for x in 0..c.w {
                let nx = x as i32 + dx;
                if nx < 0 || nx as usize >= c.w {
                    continue;
                }
                let i = (y * c.w + x) * 4;
                if c.data[i + 3] == 0 {
                    continue;
                }
                let di = ((ny as usize) * c.w + nx as usize) * 4;
                shifted.data[di..di + 4].copy_from_slice(&c.data[i..i + 4]);
            }
        }
        c = shifted;
    }
    c.apply_outline(outline);
    c
}

fn make_humanoid_hat_layer(hat: usize, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    match hat % HUMAN_HAT_FRAMES {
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
            // Herb wreath: woven band, leaves and three berries.
            let leaf = rgba(92, 158, 78);
            let leaf_hi = rgba(132, 196, 96);
            c.fill_rect(4, 3, 8, 1, rgba(126, 158, 76));
            c.set(4, 2, leaf);
            c.set(6, 2, leaf_hi);
            c.set(9, 2, leaf);
            c.set(11, 2, leaf_hi);
            c.set(5, 4, leaf);
            c.set(10, 4, leaf);
            c.set(7, 2, rgba(214, 72, 76));
            c.set(8, 3, rgba(226, 196, 82));
        }
        7 => {
            // Wide-brim ranger/felt hat with a feather.
            c.fill_rect(4, 1, 8, 2, rgba(132, 98, 62));
            c.fill_rect(2, 2, 12, 1, rgba(104, 74, 46));
            c.fill_rect(5, 3, 6, 1, rgba(88, 62, 38));
        }
        8 => {
            // Stone-age hide hood with a stitched brow band.
            let hide = rgba(146, 108, 72);
            c.fill_rect(4, 1, 8, 2, hide);
            c.fill_rect(3, 2, 10, 1, shade(hide, 0.84));
            c.fill_rect(2, 2, 1, 4, shade(hide, 0.72));
            c.fill_rect(13, 2, 1, 4, shade(hide, 0.72));
            c.set(5, 1, shade(hide, 1.2));
            c.set(9, 1, shade(hide, 1.12));
            c.set(6, 3, rgba(214, 196, 160));
            c.set(9, 3, rgba(214, 196, 160));
        }
        9 => {
            // Fur trapper hood with ear flaps.
            let fur = rgba(196, 178, 146);
            let fur_hi = rgba(226, 214, 190);
            c.fill_rect(4, 1, 8, 2, fur);
            c.fill_rect(3, 2, 10, 1, shade(fur, 0.86));
            c.fill_rect(2, 2, 1, 5, shade(fur, 0.78));
            c.fill_rect(13, 2, 1, 5, shade(fur, 0.78));
            c.set(5, 1, fur_hi);
            c.set(9, 1, fur_hi);
            c.set(3, 6, fur_hi);
            c.set(12, 6, fur_hi);
        }
        10 => {
            // Scholar's mortarboard with a gold tassel.
            c.fill_rect(3, 1, 10, 1, rgba(44, 54, 78));
            c.fill_rect(5, 2, 6, 2, rgba(54, 66, 96));
            c.set(12, 2, rgba(218, 184, 88));
            c.set(12, 3, rgba(218, 184, 88));
            c.set(13, 4, rgba(246, 214, 118));
            c.set(6, 3, rgba(78, 94, 132));
        }
        11 => {
            // Laurel circlet for early scholars, with alternating leaves.
            let gold = rgba(224, 190, 82);
            let gold_hi = rgba(248, 226, 138);
            c.fill_rect(4, 3, 8, 1, gold);
            c.set(4, 2, gold_hi);
            c.set(6, 2, gold);
            c.set(9, 2, gold);
            c.set(11, 2, gold_hi);
            c.set(5, 1, gold);
            c.set(10, 1, gold);
            c.set(7, 2, gold_hi);
        }
        12 => {
            // Stone & Fire builder: stitched leather brow band with temple
            // lappets and a small knot. Horizontal silhouette so it reads from
            // the front, back and both profiles instead of looking like hair.
            let leather = rgba(132, 90, 52);
            let leather_hi = rgba(172, 124, 74);
            let leather_dark = rgba(86, 56, 32);
            let stitch = rgba(222, 198, 158);
            c.fill_rect(3, 3, 10, 2, leather);
            c.fill_rect(3, 3, 10, 1, leather_hi);
            c.fill_rect(3, 4, 10, 1, leather_dark);
            for x in [4, 6, 8, 10, 12] {
                c.set(x, 3, stitch);
            }
            for x in [5, 7, 9, 11] {
                c.set(x, 4, stitch);
            }
            c.fill_rect(2, 4, 1, 3, leather_dark);
            c.fill_rect(13, 4, 1, 2, leather_dark);
            c.set(2, 7, leather);
            c.set(13, 6, leather);
            c.fill_rect(7, 2, 2, 1, leather_hi);
            c.set(7, 2, stitch);
            c.fill_rect(12, 5, 2, 1, leather_dark);
        }
        13 => {
            // Stone & Fire forager: woven reed band with a crown of green
            // leaves and a short hanging reed tassel. Tall, spiky silhouette
            // separates it from the flat builder band and from hair.
            let reed = rgba(180, 148, 88);
            let reed_hi = rgba(220, 192, 126);
            let reed_dark = rgba(128, 98, 54);
            let leaf = rgba(72, 132, 56);
            let leaf_hi = rgba(118, 176, 80);
            let leaf_dark = rgba(42, 86, 40);
            c.fill_rect(3, 3, 10, 2, reed);
            c.fill_rect(3, 3, 10, 1, reed_hi);
            c.fill_rect(3, 4, 10, 1, reed_dark);
            for x in (3..13).step_by(2) {
                c.set(x, 3, reed_dark);
            }
            c.set(5, 2, leaf_dark);
            c.set(5, 1, leaf);
            c.set(6, 2, leaf_hi);
            c.set(6, 1, leaf);
            c.set(7, 2, leaf_dark);
            c.set(7, 1, leaf);
            c.set(8, 2, leaf_hi);
            c.set(8, 1, leaf_dark);
            c.set(9, 2, leaf_dark);
            c.set(9, 1, leaf);
            c.set(10, 2, leaf_hi);
            c.set(10, 1, leaf_dark);
            c.set(11, 2, leaf_dark);
            c.set(11, 1, leaf);
            c.set(12, 2, leaf_dark);
            c.set(3, 5, reed);
            c.set(4, 6, reed_dark);
            c.set(13, 5, reed);
            c.set(13, 6, reed_hi);
        }
        _ => {
            // Stone & Fire scholar: dark woven band, a tall bone feather with
            // an ochre companion and a hanging tally of beads. The feather
            // breaks the head outline so it cannot be mistaken for a haircut.
            let band = rgba(108, 76, 48);
            let band_hi = rgba(148, 108, 68);
            let band_dark = rgba(70, 48, 30);
            let bone = rgba(228, 216, 188);
            let bone_dark = rgba(178, 164, 132);
            let ochre = rgba(176, 82, 58);
            let char = rgba(54, 50, 48);
            c.fill_rect(3, 3, 10, 2, band);
            c.fill_rect(3, 3, 10, 1, band_hi);
            c.fill_rect(3, 4, 10, 1, band_dark);
            c.fill_rect(7, 2, 2, 1, bone);
            c.set(8, 2, ochre);
            c.fill_rect(10, 1, 1, 3, bone);
            c.fill_rect(11, 2, 1, 2, bone_dark);
            c.set(12, 1, ochre);
            c.set(12, 2, ochre);
            c.set(12, 3, band_dark);
            c.set(11, 3, ochre);
            c.set(5, 1, bone);
            c.set(5, 2, bone_dark);
            c.fill_rect(3, 5, 1, 2, band_dark);
            c.set(3, 7, bone);
            c.set(4, 6, ochre);
            c.set(4, 7, char);
            c.set(5, 7, bone_dark);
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
                rgba(62, 138, 48)
            } else {
                rgba(96, 168, 58)
            };
            let hi = shade(col, 1.28);
            let dk = shade(col, 0.72);
            // A clump: blades lean, with a lit edge and a dark base.
            for &(x, y, h, lean) in &[
                (4, 11, 6, -1),
                (6, 9, 8, 0),
                (8, 10, 7, 1),
                (11, 12, 5, 1),
                (13, 11, 6, -1),
            ] {
                c.fill_rect(x, y, 1, h, col);
                c.set(x + lean, y, hi);
                c.set(x, y + h - 1, dk);
            }
            c.fill_rect(5, 17, 7, 1, dk);
        }
        GroundDetail::GrassDry => {
            let col = rgba(186, 158, 72);
            let hi = rgba(214, 186, 96);
            for &(x, y, h) in &[(4, 11, 6), (7, 9, 8), (10, 12, 5), (12, 10, 6)] {
                c.fill_rect(x, y, 1, h, col);
                c.set(x + 1, y + 1, hi);
                c.set(x - 1, y + h - 2, shade(col, 0.75));
            }
            c.fill_rect(4, 17, 9, 1, rgba(150, 124, 64));
        }
        GroundDetail::GrassLush => {
            let col = rgba(42, 132, 48);
            let hi = rgba(118, 196, 72);
            for &(x, y, h) in &[(3, 10, 7), (6, 8, 9), (9, 11, 6), (12, 9, 8)] {
                c.fill_rect(x, y, 2, h, col);
                c.set(x, y, hi);
                c.set(x + 1, y + 2, shade(col, 0.78));
            }
            c.fill_rect(4, 17, 8, 1, shade(col, 0.7));
        }
        GroundDetail::RockSmall => {
            c.fill_rect(4, 13, 8, 4, rgba(112, 108, 102));
            c.fill_rect(5, 12, 5, 2, rgba(158, 154, 146));
            c.fill_rect(6, 11, 3, 1, rgba(186, 182, 172));
            c.fill_rect(4, 16, 8, 1, rgba(72, 68, 64));
            c.set(5, 13, rgba(210, 206, 196));
            c.set(10, 14, rgba(86, 82, 78));
            c.set(7, 15, rgba(96, 92, 88));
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

// --- Fire, ember, smoke and charred-ground art ------------------------------
//
// Every combustion frame is authored from a shared flame field: a set of
// tongues whose width tapers toward the tip, with the colour driven by how
// high a pixel sits (heat climbs toward the tip) and how central it is (the
// rim stays cool). That gives the requested dark-red rim -> red -> orange ->
// yellow -> white-tip ramp in one pass instead of stacking opaque silhouettes.

/// Five-stop flame ramp, coolest (rim) to hottest (tip).
const FLAME_RAMP: [[u8; 4]; 5] = [
    [96, 20, 10, 255],
    [178, 44, 16, 255],
    [238, 104, 26, 255],
    [255, 192, 68, 255],
    [255, 248, 212, 255],
];

#[inline]
fn flame_color(heat: f32) -> [u8; 4] {
    if heat < 0.24 {
        FLAME_RAMP[0]
    } else if heat < 0.38 {
        FLAME_RAMP[1]
    } else if heat < 0.56 {
        FLAME_RAMP[2]
    } else if heat < 0.78 {
        FLAME_RAMP[3]
    } else {
        FLAME_RAMP[4]
    }
}

/// One flame tongue. All tongues share a ground row, so their bases merge into
/// a single body while their tips flicker and lean independently.
struct FlameTongue {
    cx: f32,
    height: f32,
    half_w: f32,
    lean: f32,
}

/// Paint the union of `tongues` onto `canvas`. Only the cool outer rim is
/// eroded by the deterministic grain, so the hot core never develops holes.
fn paint_flame(canvas: &mut PixelCanvas, base_y: i32, tongues: &[FlameTongue], seed: u32) {
    let w = canvas.w as i32;
    let h = canvas.h as i32;
    // One transparent pixel on every edge keeps NEAREST sampling clean.
    for y in 1..(h - 1) {
        let py = y as f32 + 0.5;
        for x in 1..(w - 1) {
            let px = x as f32 + 0.5;
            let mut best = 0.0_f32;
            for (ti, tongue) in tongues.iter().enumerate() {
                let rise = (base_y as f32 + 0.5 - py) / tongue.height.max(1.0);
                if !(0.0..=1.0).contains(&rise) {
                    continue;
                }
                // Tip leans more than the base: `rise^2` bends the tongue.
                let center = tongue.cx + tongue.lean * rise * rise;
                let half = tongue.half_w * (1.0 - rise).powf(0.55);
                if half < 0.55 {
                    continue;
                }
                let d = (px - center).abs();
                if d > half {
                    continue;
                }
                let depth = 1.0 - d / half;
                let grain =
                    variant_hash(seed as u64 ^ ((y as u64) << 32) ^ ((x as u64) << 16) ^ ti as u64)
                        & 0xFF;
                if depth < 0.34 && (grain as f32 / 255.0) > 0.45 + 0.5 * depth {
                    continue;
                }
                let heat = (0.35 + 0.65 * rise) * (0.45 + 0.55 * depth);
                best = best.max(heat);
            }
            if best > 0.02 {
                canvas.set(x, y, flame_color(best));
            }
        }
    }
}

fn make_flame_frame(size: FlameSize, frame: usize) -> PixelCanvas {
    let (w, h) = size.cell();
    let mut c = PixelCanvas::new(w, h);
    let f = frame % size.frame_count();
    let base_y = h as i32 - 2;
    let cx = w as f32 * 0.5;
    // Hand-tuned eight-frame loops: pulse changes the reach, sway the lean and
    // `alt` makes the two side tongues trade height so the silhouette boils.
    let pulse = [0.0_f32, 0.7, 1.0, 0.6, 0.1, -0.6, -0.9, -0.2][f];
    let sway = [0.0_f32, 1.0, 2.0, 1.0, 0.0, -1.0, -2.0, -1.0][f];
    let alt = if f % 2 == 0 { -1.0_f32 } else { 1.0_f32 };
    let (main_h, main_hw) = match size {
        FlameSize::Small => (15.0 + pulse * 1.5, 4.6),
        FlameSize::Large => (21.0 + pulse * 2.0, 6.8),
    };
    let side_h = main_h * 0.62;
    let tongues = [
        FlameTongue {
            cx: cx + sway * 0.45,
            height: main_h,
            half_w: main_hw,
            lean: sway * 1.2,
        },
        FlameTongue {
            cx: cx - main_hw * 0.72,
            height: side_h + alt * 1.5,
            half_w: main_hw * 0.62,
            lean: -1.5 - sway * 0.4,
        },
        FlameTongue {
            cx: cx + main_hw * 0.72,
            height: side_h - alt * 1.5,
            half_w: main_hw * 0.62,
            lean: 1.5 - sway * 0.4,
        },
    ];
    let seed = (f as u32).wrapping_mul(97).wrapping_add((size as u32) * 31);
    paint_flame(&mut c, base_y, &tongues, seed);
    // A detached spark on some frames sells the upward draft.
    if f % 3 == 0 {
        let sx = (cx + sway * 2.0) as i32;
        let sy = base_y - main_h as i32 - 3;
        c.set(sx, sy, FLAME_RAMP[3]);
        c.set(sx + 1, sy, FLAME_RAMP[2]);
    }
    c
}

/// Forest crown fire: a charred canopy stays visible while flames wrap it.
fn make_crown_fire_frame(frame: usize) -> PixelCanvas {
    let mut c = PixelCanvas::new(24, 32);
    let f = frame % CROWN_FIRE_FRAMES;
    let sway = [0.0_f32, 1.0, 1.0, 0.0, -1.0, -1.0][f];
    // Charred foliage mass (dark green under black char) occupies the lower
    // half; content stops at row 30 for a transparent bottom margin.
    for &(x, y, r, col) in &[
        (12, 24, 6, [32, 44, 28, 255]),
        (7, 26, 4, [28, 38, 26, 255]),
        (17, 26, 4, [30, 42, 28, 255]),
        (12, 22, 4, [46, 52, 34, 255]),
        (9, 23, 3, [54, 46, 32, 255]),
        (16, 23, 3, [40, 48, 30, 255]),
    ] {
        c.fill_circle(x, y, r, col);
    }
    // Flames rise out of the crown, their bases sunk into the foliage.
    let tongues = [
        FlameTongue {
            cx: 12.0 + sway * 0.5,
            height: 18.0,
            half_w: 5.6,
            lean: sway * 1.1,
        },
        FlameTongue {
            cx: 7.5,
            height: 10.0 + sway * 1.2,
            half_w: 3.2,
            lean: -1.4,
        },
        FlameTongue {
            cx: 16.5,
            height: 10.0 - sway * 1.2,
            half_w: 3.2,
            lean: 1.4,
        },
    ];
    paint_flame(&mut c, 26, &tongues, 300 + f as u32);
    // Glowing embers caught in the remaining branches.
    for &(x, y) in &[(6, 27), (12, 29), (18, 27), (10, 25)] {
        let hot = if variant_hash(f as u64 * 17 + x as u64 + y as u64) & 1 == 0 {
            FLAME_RAMP[3]
        } else {
            FLAME_RAMP[2]
        };
        c.set(x, y, hot);
    }
    c
}

/// Low ground fire: short tongues racing through dry grass.
fn make_ground_fire_frame(frame: usize) -> PixelCanvas {
    let mut c = PixelCanvas::new(24, 32);
    let f = frame % GROUND_FIRE_FRAMES;
    let base_y = 30;
    let mut tongues = Vec::with_capacity(7);
    for i in 0..7u32 {
        let x = 3.0 + i as f32 * 3.0;
        let jitter = (((f as u32 * 7 + i * 13) % 5) as f32 - 2.0) * 0.4;
        let mut h = 5.0 + ((f as u32 * 5 + i * 11) % 4) as f32 * 1.1;
        if i == 3 {
            h += 2.0; // taller central lick
        }
        tongues.push(FlameTongue {
            cx: x + jitter,
            height: h,
            half_w: 2.2,
            lean: jitter * 0.8,
        });
    }
    paint_flame(&mut c, base_y, &tongues, 400 + f as u32);
    // Unburned grass blades at both ends frame the fire and read as fuel.
    for &(x, h, col) in &[(2, 5, [96, 118, 54, 255]), (21, 4, [84, 104, 48, 255])] {
        c.fill_rect(x, base_y - h, 1, h, col);
        c.set(x, base_y - h, [140, 156, 72, 255]);
    }
    c
}

/// Drifting ember/spark particles. Positions cycle so the loop reads as rising
/// motes rather than a blinking dot.
fn make_ember_frame(frame: usize) -> PixelCanvas {
    let mut c = PixelCanvas::new(24, 32);
    let f = frame % EMBER_FRAMES;
    for i in 0..5u32 {
        let seed = variant_hash(9000 + f as u64 * 31 + i as u64);
        let x = 5 + (seed % 14) as i32;
        let drift = ((f as i32 * 3 + i as i32 * 4) % 18) as i32;
        let y = 27 - drift;
        let (hot, dim) = if i % 2 == 0 {
            ([255, 236, 150, 255], [255, 180, 70, 210])
        } else {
            ([255, 176, 64, 240], [220, 120, 40, 180])
        };
        c.set(x, y, hot);
        c.set(x + 1, y, dim);
    }
    c
}

/// Smoke puff frames, shifting from pale grey to dark soot as they age.
fn make_smoke_frame(frame: usize) -> PixelCanvas {
    let mut c = PixelCanvas::new(24, 32);
    let f = frame % SMOKE_FRAMES;
    let tone = 176 - (f as i32) * 18;
    for i in 0..4i32 {
        let wobble = ((f as f32 * 0.9 + i as f32 * 1.7).sin() * 3.0) as i32;
        let cx = 12 + wobble;
        let cy = 27 - (f as i32 * 2 + i * 4);
        let r = 2 + ((f as i32 + i * 2) % 3);
        let shade = (tone - i * 10).clamp(38, 210) as u8;
        let col = [shade, shade, shade.saturating_sub(4), 190];
        // Translucent puffs blend instead of flattening one another.
        for py in (cy - r)..=(cy + r) {
            for px in (cx - r)..=(cx + r) {
                if (px - cx) * (px - cx) + (py - cy) * (py - cy) <= r * r {
                    c.blend(px, py, col);
                }
            }
        }
    }
    c
}

/// Glowing coal bed: a low mound of dead coals with animated hot spots.
fn make_ember_bed_frame(frame: usize) -> PixelCanvas {
    let mut c = PixelCanvas::new(24, 32);
    let f = frame % EMBER_BED_FRAMES;
    for y in 24..=30 {
        let t = (y - 24) as f32 / 6.0;
        let half = 3.0 + 8.0 * t;
        for x in 1..23 {
            let d = (x as f32 + 0.5 - 12.0).abs();
            if d > half {
                continue;
            }
            let grain = variant_hash(5000 + f as u64 * 131 + (y * 24 + x) as u64) % 4;
            let col = match grain {
                0 => [120, 30, 12, 255],
                1 => [70, 44, 32, 255],
                2 => [42, 34, 30, 255],
                _ => [26, 22, 20, 255],
            };
            c.set(x, y, col);
        }
    }
    for i in 0..4u32 {
        let n = variant_hash(7000 + f as u64 * 53 + i as u64);
        let x = 7 + (n % 10) as i32;
        let y = 26 + ((n >> 8) % 4) as i32;
        c.set(
            x,
            y,
            if n & 1 == 0 {
                FLAME_RAMP[3]
            } else {
                FLAME_RAMP[2]
            },
        );
    }
    c
}

/// Burnt-ground overlay variants. Content is 24 x 24, centred in the 24 x 32
/// cell, and every variant leaves a transparent border so it can sit directly
/// on top of a terrain tile.
fn make_char_overlay_sprite(variant: CharOverlay) -> PixelCanvas {
    let mut c = PixelCanvas::new(24, 24);
    let seed = 11_000 + variant.index() as u64 * 977;
    let mut put =
        |c: &mut PixelCanvas, x: usize, y: usize, col: [u8; 4]| c.set(x as i32, y as i32, col);
    match variant {
        CharOverlay::Scorched => {
            for y in 1..23 {
                for x in 1..23 {
                    let n = variant_hash(seed ^ ((y * 24 + x) as u64));
                    let edge = (x < 3 || x > 20 || y < 3 || y > 20) && n % 4 == 0;
                    if edge {
                        continue;
                    }
                    let col = match n % 5 {
                        0 => [96, 64, 42, 255],
                        1 => [58, 42, 30, 255],
                        _ => [74, 52, 38, 255],
                    };
                    put(&mut c, x, y, col);
                }
            }
            // A few surviving ash flecks.
            for &(x, y) in &[(5, 7), (16, 12), (9, 17), (19, 6)] {
                put(&mut c, x, y, [168, 160, 148, 255]);
            }
        }
        CharOverlay::Ash => {
            for y in 1..23 {
                for x in 1..23 {
                    let n = variant_hash(seed ^ ((y * 24 + x) as u64));
                    let edge = (x < 3 || x > 20 || y < 3 || y > 20) && n % 3 == 0;
                    if edge {
                        continue;
                    }
                    let col = match n % 6 {
                        0 => [166, 162, 152, 255],
                        1 => [148, 144, 134, 255],
                        2 => [70, 64, 58, 255],
                        _ => [128, 124, 116, 255],
                    };
                    put(&mut c, x, y, col);
                }
            }
            // Charcoal streaks through the ash blanket.
            for &(x0, y0, len) in &[(5, 5, 5), (17, 8, 4), (11, 15, 6)] {
                for k in 0..len {
                    put(&mut c, x0 + k, y0 + k, [46, 40, 36, 255]);
                }
            }
        }
        CharOverlay::CharredTrunks => {
            // Ash bed under blackened, still-standing trunks and a fallen log.
            for y in 13..23 {
                for x in 1..23 {
                    let n = variant_hash(seed ^ ((y * 24 + x) as u64));
                    if (x < 3 || x > 20) && n % 3 == 0 {
                        continue;
                    }
                    let col = if n % 4 == 0 {
                        [160, 154, 144, 255]
                    } else {
                        [118, 112, 104, 255]
                    };
                    put(&mut c, x, y, col);
                }
            }
            for &x in &[6usize, 12, 19] {
                let h = 8 + (variant_hash(seed + x as u64) % 4) as usize;
                for y in (13 - h)..19 {
                    put(&mut c, x, y, [30, 26, 24, 255]);
                    put(&mut c, x + 1, y, [58, 48, 40, 255]);
                }
                // A broken branch.
                put(&mut c, x.saturating_sub(2), 13 - h + 2, [30, 26, 24, 255]);
                put(&mut c, x.saturating_sub(1), 13 - h + 2, [30, 26, 24, 255]);
                put(&mut c, x, 13 - h + 1, [74, 56, 40, 255]);
            }
            for x in 5..17 {
                put(&mut c, x, 20, [38, 32, 28, 255]);
                put(&mut c, x, 21, [66, 52, 38, 255]);
            }
        }
        CharOverlay::DeepChar => {
            for y in 1..23 {
                for x in 1..23 {
                    let n = variant_hash(seed ^ ((y * 24 + x) as u64));
                    let edge = (x < 3 || x > 20 || y < 3 || y > 20) && n % 3 == 0;
                    if edge {
                        continue;
                    }
                    let col = if n % 9 == 0 {
                        [54, 38, 30, 255]
                    } else {
                        [28, 24, 22, 255]
                    };
                    put(&mut c, x, y, col);
                }
            }
            // Cracks with the last heat still in them.
            for &(x0, y0, len) in &[(6, 5, 9), (15, 7, 8), (9, 14, 7)] {
                for k in 0..len {
                    let x = x0 + k;
                    let y = y0 + k / 2;
                    put(&mut c, x, y, [72, 30, 16, 255]);
                    if k % 3 == 0 && x < 22 && y < 22 {
                        put(&mut c, x, y + 1, [196, 78, 24, 255]);
                    }
                }
            }
        }
    }
    c
}

fn build_fire_sheet(ctx: &egui::Context) -> SpriteSheet {
    let width = FIRE_SHEET_COLS * FIRE_CELL_W;
    let height = FIRE_SHEET_ROWS * FIRE_CELL_H;
    let mut data = vec![0_u8; width * height * 4];

    let mut blit = |index: usize, canvas: &PixelCanvas| {
        blit_cell(
            &mut data,
            width,
            height,
            index,
            FIRE_CELL_W,
            FIRE_CELL_H,
            canvas,
        );
    };

    for size in FlameSize::ALL {
        for frame in 0..size.frame_count() {
            blit(size.base() + frame, &make_flame_frame(size, frame));
        }
    }
    for frame in 0..CROWN_FIRE_FRAMES {
        blit(CROWN_FIRE_BASE + frame, &make_crown_fire_frame(frame));
    }
    for frame in 0..GROUND_FIRE_FRAMES {
        blit(GROUND_FIRE_BASE + frame, &make_ground_fire_frame(frame));
    }
    for frame in 0..EMBER_FRAMES {
        blit(EMBER_BASE + frame, &make_ember_frame(frame));
    }
    for frame in 0..SMOKE_FRAMES {
        blit(SMOKE_BASE + frame, &make_smoke_frame(frame));
    }
    for frame in 0..EMBER_BED_FRAMES {
        blit(EMBER_BED_BASE + frame, &make_ember_bed_frame(frame));
    }
    for variant in CharOverlay::ALL {
        blit(
            CHAR_OVERLAY_BASE + variant.index(),
            &make_char_overlay_sprite(variant),
        );
    }

    let texture = ctx.load_texture(
        "packed_fire_effects",
        ColorImage::from_rgba_unmultiplied([width, height], &data),
        TextureOptions::NEAREST,
    );
    SpriteSheet::new(
        texture,
        FIRE_CELL_W,
        FIRE_CELL_H,
        FIRE_SHEET_COLS,
        FIRE_SHEET_ROWS,
    )
}

// ===========================================================================
// Remnants: ruins, graves, bundles and plague warnings
// ===========================================================================

/// Weathered-fabric palette shared by every ruin. Material colours still come
/// from `building_palette`; these are the soot/ash/bone/vine tones layered on
/// top so every ruin reads as long-abandoned without a per-kind palette.
struct RuinWeave {
    charred: [u8; 4],
    charred_dark: [u8; 4],
    ash: [u8; 4],
    ash_light: [u8; 4],
    cloth: [u8; 4],
    cloth_dark: [u8; 4],
    vine: [u8; 4],
    vine_dark: [u8; 4],
    dead_grass: [u8; 4],
}

fn ruin_weave() -> RuinWeave {
    RuinWeave {
        charred: rgba(52, 42, 36),
        charred_dark: rgba(30, 25, 23),
        ash: rgba(154, 152, 144),
        ash_light: rgba(196, 192, 180),
        cloth: rgba(172, 150, 116),
        cloth_dark: rgba(118, 98, 76),
        vine: rgba(86, 142, 64),
        vine_dark: rgba(54, 98, 44),
        dead_grass: rgba(138, 130, 84),
    }
}

/// Tiny deterministic hash used for jagged wall tops, rubble scatter and vine
/// placement. Same seed always produces the same ruin frame.
#[inline]
fn ruin_noise(seed: u32, x: i32, y: i32) -> u32 {
    (seed ^ (x as u32).wrapping_mul(0x9E37_79B9) ^ (y as u32).wrapping_mul(0x85EB_CA6B))
        .rotate_left(7)
        .wrapping_mul(0xC2B2_AE35)
}

/// Wall face, body and shadow colours for a material family. This is what makes
/// a steel-glass ruin read as buckled panels instead of a wooden shack.
fn ruin_wall_colors(
    pal: &BuildingPalette,
    material: BuildingMaterial,
) -> ([u8; 4], [u8; 4], [u8; 4]) {
    match material {
        BuildingMaterial::Hide | BuildingMaterial::Wattle => (
            pal.wall_dark,
            shade(pal.wall_dark, 0.82),
            shade(pal.wall_dark, 0.58),
        ),
        BuildingMaterial::Thatch => (
            pal.roof_dark,
            shade(pal.roof_dark, 0.84),
            shade(pal.roof_dark, 0.58),
        ),
        BuildingMaterial::Timber => (pal.wall, pal.wood_dark, shade(pal.wood_dark, 0.6)),
        BuildingMaterial::Stone => (pal.stone, shade(pal.stone, 0.8), shade(pal.stone, 0.56)),
        BuildingMaterial::Brick => (
            pal.wall_dark,
            shade(pal.wall_dark, 0.84),
            shade(pal.wall_dark, 0.56),
        ),
        BuildingMaterial::Concrete => (shade(pal.wall, 1.08), pal.wall, shade(pal.wall, 0.66)),
        BuildingMaterial::SteelGlass => (pal.metal, shade(pal.metal, 0.76), shade(pal.metal, 0.54)),
    }
}

fn ruin_seed(
    kind: BuildingKind,
    material: BuildingMaterial,
    cult: CultureStyle,
    decay: usize,
    cause: RuinCause,
) -> u32 {
    (building_kind_index(kind) as u32)
        .wrapping_mul(977)
        .wrapping_add(material.index() as u32 * 131)
        .wrapping_add(ruin_culture_tone(cult) as u32 * 53)
        .wrapping_add(cause.index() as u32 * 29)
        .wrapping_add(decay as u32 * 17)
        .wrapping_add(0x5EED_1234)
}

fn draw_ruin_ground(c: &mut PixelCanvas, pal: &BuildingPalette, seed: u32) {
    let soil = shade(pal.soil, 0.78);
    let soil_dark = shade(pal.soil, 0.54);
    for row in 0..7i32 {
        let inset = match row {
            0 | 6 => 3,
            1 | 5 => 1,
            _ => 0,
        };
        let col = if row < 2 {
            shade(soil, 1.06)
        } else if row > 3 {
            soil_dark
        } else {
            soil
        };
        c.fill_rect(4 + inset, 18 + row, 20 - inset * 2, 1, col);
    }
    for i in 0..10 {
        let h = ruin_noise(seed, i, 1);
        let x = 5 + (h % 18) as i32;
        let y = 20 + ((h >> 8) % 5) as i32;
        c.set(
            x,
            y,
            if h & 1 == 0 {
                soil_dark
            } else {
                shade(soil, 1.12)
            },
        );
    }
}

fn draw_ruin_foundation(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    seed: u32,
) {
    let (face, body, dark) = ruin_wall_colors(pal, material);
    let y = 24;
    let mut x = 4;
    let mut guard = 0;
    while x < 24 && guard < 14 {
        let h = ruin_noise(seed, x, 2);
        let w = 2 + (h % 2) as i32;
        c.fill_rect(x, y, w, 2, body);
        c.fill_rect(x, y, w, 1, face);
        c.set(x + w - 1, y + 1, dark);
        x += w + usize::from(h & 4 == 0) as i32;
        guard += 1;
    }
    c.fill_rect(4, 26, 20, 1, shade(pal.soil, 0.48));
}

fn draw_broken_wall(
    c: &mut PixelCanvas,
    x0: i32,
    x1: i32,
    base_y: i32,
    top_y: i32,
    face: [u8; 4],
    body: [u8; 4],
    dark: [u8; 4],
    seed: u32,
) {
    for x in x0..=x1 {
        let jag = (ruin_noise(seed, x, 9) % 3) as i32;
        let t = top_y + jag;
        if t >= base_y {
            continue;
        }
        c.fill_rect(x, t, 1, base_y - t, body);
        c.set(x, t, dark);
        if (x - x0) % 3 == 0 {
            c.fill_rect(x, t, 1, base_y - t, face);
        }
    }
}

fn draw_ruin_walls(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    decay: usize,
    seed: u32,
) {
    let (face, body, dark) = ruin_wall_colors(pal, material);
    let base = 23;
    let (ltop, rtop) = match decay {
        0 => (9, 11),
        1 => (14, 15),
        _ => (19, 20),
    };
    draw_broken_wall(c, 5, 10, base, ltop, face, body, dark, seed);
    draw_broken_wall(c, 17, 22, base, rtop, face, body, dark, seed ^ 0x77);
    if matches!(
        material,
        BuildingMaterial::Stone | BuildingMaterial::Brick | BuildingMaterial::Concrete
    ) {
        // Mortar courses broken off mid-wall.
        for y in (base - 8..base).step_by(3) {
            for x in [5, 17] {
                if c.data[((y as usize) * c.w + x as usize) * 4 + 3] > 0 {
                    c.fill_rect(x, y, 6, 1, dark);
                }
            }
        }
    }
}

fn draw_ruin_roof_fall(c: &mut PixelCanvas, pal: &BuildingPalette, decay: usize, seed: u32) {
    let roof = pal.roof;
    let hi = mix(roof, rgba(240, 232, 210), 0.26);
    let dark = shade(roof, 0.58);
    let (x, y, len) = match decay {
        0 => (8, 15, 9),
        1 => (10, 20, 8),
        _ => (11, 22, 6),
    };
    for i in 0..len {
        let px = x + i;
        let py = y + i / 3 + (ruin_noise(seed, i, 5) % 2) as i32;
        c.fill_rect(px, py, 1, 4, roof);
        c.set(px, py, hi);
        c.set(px, py + 3, dark);
        if i % 3 == 0 {
            c.set(px, py + 1, shade(roof, 0.78));
        }
    }
}

fn draw_ruin_door(c: &mut PixelCanvas, pal: &BuildingPalette, decay: usize) {
    let wood = pal.wood;
    let wood_dark = pal.wood_dark;
    match decay {
        0 => {
            c.fill_rect(12, 13, 2, 11, wood_dark);
            c.fill_rect(12, 13, 1, 11, wood);
            c.fill_rect(17, 16, 2, 8, shade(wood_dark, 0.9));
            c.fill_rect(12, 12, 5, 2, wood);
            c.fill_rect(14, 17, 2, 7, rgba(22, 20, 22));
            c.fill_rect(14, 22, 6, 2, wood_dark);
        }
        1 => {
            c.fill_rect(13, 18, 2, 6, wood_dark);
            c.fill_rect(16, 20, 6, 2, wood);
            c.set(21, 20, wood_dark);
        }
        _ => {
            c.fill_rect(15, 22, 5, 1, wood_dark);
        }
    }
}

fn draw_ruin_rubble(
    c: &mut PixelCanvas,
    pal: &BuildingPalette,
    material: BuildingMaterial,
    count: usize,
    seed: u32,
) {
    let (face, body, dark) = ruin_wall_colors(pal, material);
    for i in 0..count {
        let h = ruin_noise(seed, i as i32, 31);
        let x = 4 + (h % 21) as i32;
        let y = 17 + ((h >> 8) % 8) as i32;
        let s = 1 + ((h >> 16) % 2) as i32;
        c.fill_rect(x, y, s, s, body);
        c.set(x, y, face);
        if s > 1 {
            c.set(x + 1, y + 1, dark);
        }
    }
}

fn draw_ruin_charred_beams(c: &mut PixelCanvas, w: &RuinWeave, decay: usize, seed: u32) {
    for i in 0..=decay {
        let h = ruin_noise(seed, i as i32, 41);
        let x0 = 7 + (h % 4) as i32;
        let y0 = 14 + ((h >> 8) % 4) as i32;
        draw_line(c, x0, y0, x0 + 9, y0 + 6, w.charred_dark);
        draw_line(c, x0, y0 - 1, x0 + 9, y0 + 5, w.charred);
        c.set(x0 + 9, y0 + 6, w.charred_dark);
    }
}

fn draw_ruin_vines(c: &mut PixelCanvas, w: &RuinWeave, decay: usize, seed: u32) {
    let strands = 3 + decay * 2;
    let wall_top = match decay {
        0 => 10,
        1 => 15,
        _ => 19,
    };
    for i in 0..strands {
        let h = ruin_noise(seed, i as i32, 51);
        let x = 6 + (h % 17) as i32;
        let top = wall_top + ((h >> 8) % 4) as i32;
        let bottom = 20 + ((h >> 12) % 3) as i32;
        for y in top..=bottom {
            let sway = if (y + i as i32) % 3 == 0 { 1 } else { 0 };
            c.set(
                x + sway,
                y,
                if (y + i as i32) % 2 == 0 {
                    w.vine
                } else {
                    w.vine_dark
                },
            );
        }
        c.set(x, top, w.vine_dark);
        c.set(x + 1, top + 2, w.vine);
        if h & 1 == 0 {
            c.set(x - 1, top + 4, w.vine);
        }
    }
    for i in 0..6 {
        let h = ruin_noise(seed, i, 57);
        c.set(5 + (h % 17) as i32, 22 + ((h >> 8) % 2) as i32, w.vine_dark);
    }
}

fn draw_ruin_grass(c: &mut PixelCanvas, w: &RuinWeave, count: usize, seed: u32) {
    for i in 0..count {
        let h = ruin_noise(seed, i as i32, 61);
        let x = 5 + (h % 18) as i32;
        let y = 23 + ((h >> 8) % 2) as i32;
        c.set(x, y, w.vine_dark);
        c.set(x, y - 1, w.vine);
        if h & 1 == 0 {
            c.set(x + 1, y - 2, w.vine);
        }
    }
}

fn draw_ruin_soot(c: &mut PixelCanvas, w: &RuinWeave, seed: u32) {
    for y in 8..23 {
        for x in 4..24 {
            let i = ((y as usize) * c.w + x as usize) * 4;
            if c.data[i + 3] > 0 && ruin_noise(seed, x, y) % 5 == 0 {
                c.blend(x, y, [w.charred[0], w.charred[1], w.charred[2], 64]);
            }
        }
    }
    for i in 0..8 {
        let h = ruin_noise(seed, i, 67);
        c.set(5 + (h % 18) as i32, 22 + ((h >> 8) % 3) as i32, w.charred);
    }
}

fn draw_ruin_ash(c: &mut PixelCanvas, w: &RuinWeave, seed: u32) {
    for y in 18..26 {
        for x in 4..24 {
            let i = ((y as usize) * c.w + x as usize) * 4;
            if c.data[i + 3] == 0 {
                continue;
            }
            let h = ruin_noise(seed, x, y);
            if h % 4 == 0 {
                c.blend(x, y, [w.ash[0], w.ash[1], w.ash[2], 78]);
            } else if h % 11 == 0 {
                c.set(x, y, w.ash_light);
            }
        }
    }
    // A few dead grass blades poking through the ash.
    for i in 0..4 {
        let h = ruin_noise(seed, i, 69);
        let x = 6 + (h % 16) as i32;
        c.set(x, 23, w.dead_grass);
        c.set(x, 22, shade(w.dead_grass, 0.86));
    }
}

fn draw_ruin_cloth_scrap(c: &mut PixelCanvas, w: &RuinWeave, decay: usize, seed: u32) {
    let x = 10 + (seed % 5) as i32;
    let y = 18 + decay as i32;
    c.fill_rect(x, y, 5, 3, w.cloth);
    c.fill_rect(x, y, 5, 1, w.cloth_dark);
    c.set(x + 2, y + 1, rgba(148, 62, 48));
    c.set(x + 4, y + 2, w.cloth_dark);
}

fn draw_ruin_cracks(c: &mut PixelCanvas, w: &RuinWeave, seed: u32) {
    for i in 0..3 {
        let h = ruin_noise(seed, i, 71);
        let x = 7 + (h % 12) as i32;
        let y = 22 + ((h >> 8) % 2) as i32;
        draw_line(c, x, y, x + 4, y + 2, w.charred_dark);
        c.set(x + 2, y + 1, w.ash);
    }
}

/// Kind-specific wreck signature. This is what keeps an academy ruin from
/// reading as a collapsed house: each building leaves a recognisable fragment.
fn draw_ruin_signature(
    c: &mut PixelCanvas,
    kind: BuildingKind,
    pal: &BuildingPalette,
    w: &RuinWeave,
    decay: usize,
    seed: u32,
) {
    match kind {
        BuildingKind::Hearth => {
            for i in 0..12 {
                if matches!(i, 2 | 3 | 9) {
                    continue;
                }
                let a = i as f32 / 12.0 * std::f32::consts::TAU;
                let x = 14 + (a.cos() * 5.0) as i32;
                let y = 21 + (a.sin() * 2.2) as i32;
                c.fill_rect(
                    x,
                    y,
                    2,
                    1,
                    if i % 2 == 0 {
                        shade(pal.stone, 1.1)
                    } else {
                        pal.stone
                    },
                );
            }
            c.fill_circle(14, 21, 3, w.charred_dark);
            c.fill_circle(14, 21, 2, w.ash);
            draw_line(c, 11, 20, 17, 22, w.charred);
            draw_line(c, 11, 22, 17, 20, w.charred_dark);
        }
        BuildingKind::Hut => {
            let tips = [(14, 9), (13, 10), (15, 10)];
            for (i, (bx, by)) in [(6, 22), (22, 22), (11, 23)].iter().enumerate() {
                draw_line(c, *bx, *by, tips[i].0, tips[i].1, pal.wood_dark);
                c.set(tips[i].0, tips[i].1, pal.wood);
            }
            c.fill_rect(12, 14, 4, 5, pal.wall);
            c.fill_rect(12, 14, 4, 1, pal.wall_dark);
            c.set(13, 16, pal.accent);
        }
        BuildingKind::House => {
            draw_line(c, 7, 19, 13, 8, pal.wood_dark);
            draw_line(c, 7, 18, 13, 7, pal.wood);
            draw_line(c, 21, 19, 15, 10, pal.wood_dark);
            draw_line(c, 21, 18, 15, 9, pal.wood);
            for i in 0..4 {
                c.set(9 + i, 15 - i, pal.roof_dark);
                c.set(18 - i, 16 - i, pal.roof_dark);
            }
            c.fill_rect(12, 17, 5, 2, pal.wall_dark);
        }
        BuildingKind::Estate => {
            for (x, h) in [(8, 10), (19, 6)] {
                c.fill_rect(x, 23 - h, 3, h, shade(pal.stone, 0.92));
                c.fill_rect(x, 23 - h, 1, h, shade(pal.stone, 1.14));
                c.fill_rect(x - 1, 23 - h, 5, 1, shade(pal.stone, 1.06));
            }
            c.fill_rect(12, 20, 4, 3, pal.stone);
            c.fill_rect(12, 20, 4, 1, shade(pal.stone, 1.2));
        }
        BuildingKind::FarmPlot | BuildingKind::Barn => {
            for row in 0..3i32 {
                c.hline(6, 22, 20 + row * 2, shade(pal.soil, 0.6));
                c.hline(7, 21, 21 + row * 2, shade(pal.soil, 0.86));
            }
            for x in [5, 9, 13] {
                c.fill_rect(x, 14, 1, 6, pal.wood_dark);
                c.set(x, 19, pal.wood);
            }
            c.fill_rect(5, 15, 9, 1, pal.wood);
            c.fill_rect(17, 21, 6, 3, pal.wood_dark);
            c.fill_rect(17, 21, 6, 1, pal.wood);
        }
        BuildingKind::Clinic => {
            c.fill_rect(9, 12, 9, 8, pal.wall_light);
            c.fill_rect(9, 12, 9, 1, pal.wall);
            c.fill_rect(12, 13, 3, 6, rgba(230, 236, 238));
            c.fill_rect(11, 15, 5, 2, rgba(230, 236, 238));
            c.fill_rect(9, 19, 9, 1, shade(pal.wall, 0.7));
            c.set(17, 16, shade(pal.wall, 1.1));
        }
        BuildingKind::Academy => {
            c.fill_rect(7, 21, 14, 3, shade(pal.stone, 0.86));
            c.fill_rect(8, 20, 12, 1, pal.stone);
            for (x, h) in [(8, 5), (13, 8), (18, 4)] {
                c.fill_rect(x, 20 - h, 2, h, shade(pal.stone, 0.96));
                c.fill_rect(x, 20 - h, 1, h, shade(pal.stone, 1.16));
            }
            c.fill_circle(19, 23, 2, pal.stone);
            c.set(18, 22, shade(pal.stone, 0.68));
        }
        BuildingKind::Workshop => {
            c.fill_rect(18, 8, 4, 15, shade(pal.wall_dark, 0.92));
            c.fill_rect(18, 8, 1, 15, shade(pal.wall, 1.05));
            c.fill_rect(18, 8, 4, 1, shade(pal.wall, 0.64));
            c.set(21, 9, shade(pal.stone, 0.8));
            c.fill_rect(6, 19, 8, 2, pal.wood_dark);
            c.fill_rect(6, 19, 8, 1, pal.wood);
            c.fill_rect(6, 21, 1, 3, pal.wood_dark);
            c.fill_rect(13, 21, 1, 3, pal.wood_dark);
            c.fill_rect(15, 20, 4, 2, pal.metal);
            c.fill_rect(16, 22, 2, 1, shade(pal.metal, 0.68));
        }
        BuildingKind::Lab => {
            for i in 0..9 {
                let a = std::f32::consts::PI * i as f32 / 8.0;
                let x = 14 + (a.cos() * 7.0) as i32;
                let y = 20 - (a.sin() * 6.0) as i32;
                c.set(x, y, pal.wall_light);
                c.set(x, y + 1, pal.wall);
            }
            c.set(16, 15, pal.glass_hi);
            c.set(17, 15, pal.glass);
            draw_line(c, 18, 21, 22, 17, pal.metal);
            c.fill_circle(22, 16, 2, shade(pal.metal, 1.1));
        }
        BuildingKind::Launchpad => {
            c.fill_rect(5, 21, 18, 3, shade(pal.stone, 0.9));
            c.fill_rect(5, 21, 18, 1, shade(pal.stone, 1.12));
            let mut x = 6;
            while x < 22 {
                c.set(x, 23, shade(pal.stone, 0.58));
                x += 3;
            }
            draw_line(c, 9, 22, 17, 6, pal.metal);
            draw_line(c, 10, 22, 18, 6, shade(pal.metal, 0.58));
            for i in 0..3i32 {
                let y = 18 - i * 4;
                draw_line(c, 9 + i, y, 17 + i, y - 1, shade(pal.metal, 0.82));
            }
            draw_line(c, 17, 6, 20, 9, pal.wood_dark);
        }
        BuildingKind::Market => {
            c.fill_rect(6, 13, 1, 10, pal.wood_dark);
            c.fill_rect(20, 16, 1, 7, pal.wood_dark);
            draw_line(c, 6, 13, 20, 15, pal.wood);
            c.fill_rect(16, 21, 5, 2, pal.wood);
            c.fill_rect(8, 21, 4, 3, pal.wood);
            c.fill_rect(8, 21, 4, 1, shade(pal.wood, 1.24));
            c.fill_rect(9, 24, 3, 1, pal.wood_dark);
            c.fill_rect(11, 16, 5, 3, pal.accent);
            c.set(13, 17, shade(pal.accent, 0.68));
        }
    }
    let _ = (decay, seed);
}

/// One ruined building: ground stain, broken foundation, jagged wall stubs,
/// collapsed roof, a broken doorway, the kind's signature fragment, rubble and
/// the cause-specific weathering pass.
fn make_ruin(
    kind: BuildingKind,
    material: BuildingMaterial,
    cult: CultureStyle,
    decay: u8,
    cause: RuinCause,
    outline: [u8; 4],
) -> PixelCanvas {
    let mut c = PixelCanvas::new(28, 28);
    let pal = building_palette(
        material,
        ruin_tone_culture(ruin_culture_tone(cult)),
        WealthTier::Humble,
    );
    let w = ruin_weave();
    let dec = (decay as usize).min(RUIN_DECAY_LEVELS - 1);
    let seed = ruin_seed(kind, material, cult, dec, cause);

    draw_ruin_ground(&mut c, &pal, seed);
    draw_ruin_foundation(&mut c, &pal, material, seed);
    draw_ruin_walls(&mut c, &pal, material, dec, seed);
    draw_ruin_roof_fall(&mut c, &pal, dec, seed);
    draw_ruin_door(&mut c, &pal, dec);
    draw_ruin_signature(&mut c, kind, &pal, &w, dec, seed);
    draw_ruin_rubble(&mut c, &pal, material, 8 + dec * 4, seed);

    match cause {
        RuinCause::Abandoned => {
            draw_ruin_vines(&mut c, &w, dec, seed);
            draw_ruin_grass(&mut c, &w, 4 + dec * 3, seed);
        }
        RuinCause::Fire => {
            draw_ruin_soot(&mut c, &w, seed);
            draw_ruin_charred_beams(&mut c, &w, dec, seed);
        }
        RuinCause::War => {
            draw_ruin_cracks(&mut c, &w, seed);
            draw_ruin_rubble(&mut c, &pal, material, 8, seed ^ 0xA5A5);
        }
        RuinCause::Plague => {
            draw_ruin_ash(&mut c, &w, seed);
            draw_ruin_cloth_scrap(&mut c, &w, dec, seed);
        }
    }

    c.apply_outline(outline);
    c
}

// --- Standalone aftermath props --------------------------------------------

struct RemnantPalette {
    soil: [u8; 4],
    soil_dark: [u8; 4],
    wood: [u8; 4],
    wood_dark: [u8; 4],
    stone: [u8; 4],
    stone_light: [u8; 4],
    stone_dark: [u8; 4],
    linen: [u8; 4],
    linen_dark: [u8; 4],
    bone: [u8; 4],
    iron: [u8; 4],
    cloth: [u8; 4],
    cloth_dark: [u8; 4],
}

fn remnant_palette() -> RemnantPalette {
    RemnantPalette {
        soil: rgba(104, 82, 56),
        soil_dark: rgba(68, 52, 36),
        wood: rgba(132, 94, 58),
        wood_dark: rgba(78, 54, 34),
        stone: rgba(142, 144, 146),
        stone_light: rgba(182, 184, 184),
        stone_dark: rgba(92, 94, 98),
        linen: rgba(196, 184, 158),
        linen_dark: rgba(140, 128, 104),
        bone: rgba(222, 212, 184),
        iron: rgba(120, 128, 138),
        cloth: rgba(166, 92, 70),
        cloth_dark: rgba(112, 58, 44),
    }
}

fn draw_remnant_ground(c: &mut PixelCanvas, rp: &RemnantPalette) {
    for row in 0..5i32 {
        let inset = match row {
            0 | 4 => 4,
            1 | 3 => 2,
            _ => 0,
        };
        c.fill_rect(
            5 + inset,
            20 + row,
            18 - inset * 2,
            1,
            if row < 2 { rp.soil } else { rp.soil_dark },
        );
    }
}

fn draw_grave_mound(c: &mut PixelCanvas, cx: i32, base_y: i32, half: i32, rp: &RemnantPalette) {
    for row in 0..3i32 {
        let inset = row;
        c.fill_rect(
            cx - half + inset,
            base_y - 2 + row,
            (half - inset) * 2 + 1,
            1,
            if row == 0 {
                shade(rp.soil, 1.2)
            } else {
                rp.soil
            },
        );
    }
    c.fill_rect(cx - half, base_y + 1, half * 2 + 1, 1, rp.soil_dark);
}

fn draw_stone_marker(c: &mut PixelCanvas, x: i32, base_y: i32, h: i32, rp: &RemnantPalette) {
    c.fill_rect(x + 1, base_y - h - 1, 2, 1, rp.stone_light);
    c.fill_rect(x, base_y - h, 4, h, rp.stone);
    c.fill_rect(x, base_y - h, 1, h, rp.stone_light);
    c.fill_rect(x + 3, base_y - h, 1, h, rp.stone_dark);
    c.fill_rect(x - 1, base_y - 1, 6, 1, rp.stone_dark);
    // A worn carved band across the face.
    c.fill_rect(x + 1, base_y - h + h / 2, 2, 1, rp.stone_dark);
}

fn draw_wood_marker(c: &mut PixelCanvas, x: i32, base_y: i32, h: i32, rp: &RemnantPalette) {
    c.fill_rect(x, base_y - h, 2, h, rp.wood);
    c.fill_rect(x, base_y - h, 1, h, shade(rp.wood, 1.2));
    let bar_y = base_y - h + h / 3;
    c.fill_rect(x - 2, bar_y, 6, 1, rp.wood);
    c.set(x - 2, bar_y, rp.wood_dark);
    c.set(x + 3, bar_y, rp.wood_dark);
    c.fill_rect(x - 1, base_y - 1, 4, 1, rp.wood_dark);
}

fn draw_cart_wheel(
    c: &mut PixelCanvas,
    cx: i32,
    cy: i32,
    r: i32,
    rp: &RemnantPalette,
    upright: bool,
) {
    if upright {
        c.fill_circle(cx, cy, r, rp.wood_dark);
        c.fill_circle(cx, cy, r - 1, rp.wood);
        for k in 0..4 {
            let a = k as f32 * std::f32::consts::FRAC_PI_2;
            let ex = cx + (a.cos() * (r - 1) as f32) as i32;
            let ey = cy + (a.sin() * (r - 1) as f32) as i32;
            draw_line(c, cx, cy, ex, ey, rp.wood_dark);
        }
        c.fill_rect(cx - 1, cy - 1, 2, 2, rp.stone_dark);
    } else {
        c.fill_rect(cx - 3, cy, 7, 2, rp.wood_dark);
        c.fill_rect(cx - 2, cy, 5, 1, rp.wood);
        c.set(cx, cy + 1, rp.stone_dark);
    }
}

fn make_remnant(kind: RemnantSprite, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(28, 28);
    let rp = remnant_palette();
    draw_remnant_ground(&mut c, &rp);

    match kind {
        RemnantSprite::GraveSingle => {
            draw_grave_mound(&mut c, 14, 23, 6, &rp);
            draw_stone_marker(&mut c, 12, 21, 9, &rp);
            c.set(7, 24, rgba(86, 138, 64));
            c.set(21, 24, rgba(86, 138, 64));
        }
        RemnantSprite::GraveRow => {
            for (cx, h) in [(6, 7), (14, 9), (21, 6)] {
                draw_grave_mound(&mut c, cx, 23, 3, &rp);
                draw_stone_marker(&mut c, cx - 2, 21, h, &rp);
            }
        }
        RemnantSprite::MassGrave => {
            draw_grave_mound(&mut c, 14, 24, 9, &rp);
            for x in [6, 11, 16, 21] {
                c.fill_rect(x, 17, 1, 6, rp.wood_dark);
                c.set(x, 16, rp.wood);
            }
            c.fill_rect(10, 19, 8, 1, rp.wood);
            draw_stone_marker(&mut c, 13, 22, 4, &rp);
        }
        RemnantSprite::GraveMarkerWood => {
            draw_grave_mound(&mut c, 14, 24, 5, &rp);
            draw_wood_marker(&mut c, 13, 22, 13, &rp);
            c.set(9, 24, rgba(86, 138, 64));
        }
        RemnantSprite::GraveMarkerStone => {
            draw_grave_mound(&mut c, 14, 24, 5, &rp);
            draw_stone_marker(&mut c, 11, 22, 11, &rp);
            c.fill_rect(9, 23, 2, 1, rp.stone_dark);
            c.fill_rect(17, 23, 2, 1, rp.stone);
        }
        RemnantSprite::CorpseShrouded => {
            // Horizontal wrapped bundle: head bump, three ties, no gore.
            c.fill_rect(7, 20, 13, 4, rp.linen);
            c.fill_rect(7, 20, 13, 1, shade(rp.linen, 1.1));
            c.fill_rect(7, 23, 13, 1, rp.linen_dark);
            c.fill_rect(6, 19, 3, 3, rp.linen);
            c.set(6, 19, shade(rp.linen, 1.12));
            for x in [10, 14, 18] {
                c.fill_rect(x, 20, 1, 4, rp.linen_dark);
            }
            c.set(19, 22, rp.linen_dark);
        }
        RemnantSprite::Bones => {
            // Small skull plus crossed long bones.
            c.fill_rect(8, 19, 4, 3, rp.bone);
            c.fill_rect(8, 18, 4, 1, shade(rp.bone, 1.08));
            c.set(9, 20, rp.soil_dark);
            c.set(10, 20, rp.soil_dark);
            c.fill_rect(9, 22, 2, 1, rp.bone);
            draw_line(&mut c, 12, 22, 20, 17, rp.bone);
            c.set(20, 17, shade(rp.bone, 1.08));
            draw_line(&mut c, 13, 17, 21, 23, shade(rp.bone, 0.9));
            c.set(21, 23, rp.bone);
            c.set(16, 21, rp.bone);
        }
        RemnantSprite::BundlePack => {
            // Rolled travel bundle with rope and a small pot.
            c.fill_rect(8, 18, 12, 6, rp.linen);
            c.fill_rect(8, 18, 12, 1, shade(rp.linen, 1.12));
            c.fill_rect(8, 23, 12, 1, rp.linen_dark);
            c.fill_rect(11, 18, 1, 6, rp.wood_dark);
            c.fill_rect(16, 18, 1, 6, rp.wood_dark);
            c.fill_rect(10, 20, 8, 1, rp.wood_dark);
            c.fill_rect(20, 21, 3, 3, rp.wood);
            c.fill_rect(20, 21, 3, 1, shade(rp.wood, 1.2));
            c.set(9, 19, rp.linen_dark);
        }
        RemnantSprite::SackPile => {
            // Three burlap sacks, one tipped over.
            for (x, y, w, h) in [(7, 18, 6, 6), (13, 17, 7, 7), (19, 20, 4, 4)] {
                c.fill_rect(x, y, w, h, rp.linen_dark);
                c.fill_rect(x, y, w, 1, shade(rp.linen_dark, 1.2));
                c.fill_rect(x + 1, y + h - 1, w - 2, 1, rp.soil_dark);
                c.fill_rect(x + w / 2 - 1, y - 1, 2, 1, rp.wood_dark);
            }
            c.fill_rect(7, 24, 6, 1, rp.soil_dark);
            c.fill_rect(13, 24, 7, 1, rp.soil_dark);
        }
        RemnantSprite::TippedCart => {
            // Cart body on its side, one wheel still attached, one flat.
            for i in 0..5i32 {
                let x = 6 + i / 2;
                let y = 15 + i;
                c.fill_rect(
                    x,
                    y,
                    11,
                    1,
                    if i < 2 { rp.wood } else { shade(rp.wood, 0.86) },
                );
            }
            c.fill_rect(6, 15, 1, 5, rp.wood_dark);
            c.fill_rect(16, 16, 1, 5, rp.wood_dark);
            draw_line(&mut c, 15, 17, 21, 11, rp.wood_dark);
            draw_cart_wheel(&mut c, 10, 22, 4, &rp, true);
            draw_cart_wheel(&mut c, 20, 23, 3, &rp, false);
            c.fill_rect(17, 20, 4, 2, rp.wood);
            c.fill_rect(17, 20, 4, 1, shade(rp.wood, 1.18));
        }
        RemnantSprite::DroppedTools => {
            // Shovel, pick and a small basket left where they fell.
            draw_line(&mut c, 7, 17, 14, 24, rp.wood);
            c.fill_rect(13, 22, 3, 4, rp.iron);
            c.set(15, 25, shade(rp.iron, 0.8));
            draw_line(&mut c, 20, 16, 11, 24, rp.wood_dark);
            c.fill_rect(18, 15, 5, 2, rp.iron);
            c.set(22, 15, shade(rp.iron, 1.16));
            c.fill_rect(5, 21, 4, 3, rp.wood);
            c.fill_rect(5, 21, 4, 1, shade(rp.wood, 1.2));
            c.set(6, 20, rp.wood_dark);
        }
        RemnantSprite::PlagueTotem => {
            c.fill_rect(12, 7, 2, 18, rp.wood_dark);
            c.fill_rect(12, 7, 1, 18, rp.wood);
            c.fill_rect(8, 10, 10, 1, rp.wood);
            c.fill_rect(8, 11, 4, 5, rp.cloth);
            c.fill_rect(8, 11, 4, 1, rp.cloth_dark);
            c.fill_rect(10, 12, 1, 2, rp.bone);
            c.set(9, 13, rp.bone);
            c.set(8, 16, rp.cloth_dark);
            c.fill_rect(13, 9, 3, 2, rp.soil_dark);
            c.fill_rect(14, 12, 2, 3, rp.cloth_dark);
            c.fill_rect(11, 24, 4, 1, rp.soil_dark);
        }
        RemnantSprite::PlagueBanner => {
            c.fill_rect(18, 6, 2, 19, rp.wood_dark);
            c.fill_rect(18, 6, 1, 19, rp.wood);
            c.fill_rect(10, 7, 8, 10, rp.cloth);
            c.fill_rect(10, 7, 8, 1, rp.cloth_dark);
            c.fill_rect(10, 16, 8, 1, rp.cloth_dark);
            // Faded warning cross.
            c.fill_rect(13, 9, 2, 6, shade(rp.cloth, 1.3));
            c.fill_rect(11, 11, 6, 2, shade(rp.cloth, 1.3));
            // Tattered lower edge.
            for x in [11, 13, 15, 17] {
                c.set(x, 17, rp.cloth_dark);
            }
            c.set(17, 18, rp.cloth);
            c.fill_rect(17, 24, 4, 1, rp.soil_dark);
        }
    }

    c.apply_outline(outline);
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
    fn packed_sheet_budgets_fit() {
        assert!(BUILDING_VARIANT_FRAMES + BUILDING_OVERLAY_FRAMES <= BUILDING_SHEET_FRAMES);
        assert!(HUMAN_SHEET_FRAMES <= HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS);
        assert!(GroundDetail::ALL.len() <= DETAIL_SHEET_FRAMES);
        assert!(REMNANT_BASE + REMNANT_FRAMES <= REMNANT_SHEET_FRAMES);
        // Wildlife: 14 species x 4 frames in exactly one packed texture.
        assert_eq!(WILDLIFE_WALK_FRAMES, 4);
        assert_eq!(WILDLIFE_SHEET_COLS, 14);
        assert_eq!(WILDLIFE_SHEET_ROWS, 4);
        assert_eq!(WILDLIFE_SHEET_FRAMES, 56);
        assert_eq!(WILDLIFE_SHEET_FRAMES, Species::ALL.len() * WILDLIFE_WALK_FRAMES);
        assert_eq!(WILDLIFE_SHEET_FRAMES, WILDLIFE_SHEET_COLS * WILDLIFE_SHEET_ROWS);
        assert_eq!(RUIN_FRAMES, 2112);
        assert_eq!(REMNANT_BASE + REMNANT_FRAMES, 2125);
        assert_eq!(BUILDING_VARIANT_FRAMES, 1056);
        assert_eq!(OUTFIT_VARIANTS, 192);
        assert!(OUTFIT_VARIANTS >= 100);
        assert_eq!(HUMAN_BODY_FRAMES, OUTFIT_VARIANTS * HUMAN_WALK_FRAMES);
        assert_eq!(HUMAN_BODY_FRAMES, 768);
        // Outfit variation adds a fixed, small tail rather than multiplying the
        // body grid by age x climate x season x disaster.
        assert_eq!(HUMAN_OUTFIT_TAIL_FRAMES, 23);
        assert!(HUMAN_OUTFIT_TAIL_FRAMES <= crate::ui::outfit_variants::OUTFIT_ATLAS_FRAME_BUDGET);
        assert_eq!(HUMAN_HEAD_FRAMES, HUMAN_HEAD_SHAPES * HUMAN_BEARD_STYLES);
        assert_eq!(HUMAN_HEAD_FRAMES, 20);
        assert_eq!(HUMAN_HAIR_FRAMES, 12);
        assert_eq!(HUMAN_TOOL_FRAMES, 4 * 4 * 2 * HUMAN_WALK_FRAMES);
        assert_eq!(HUMAN_TOOL_FRAMES, 128);
        assert_eq!(HUMAN_HAT_FRAMES, 15);
        assert_eq!(HUMAN_SHEET_FRAMES, 966);
        assert_eq!(HUMAN_SHEET_COLS, 64);
        assert_eq!(HUMAN_SHEET_ROWS, 16);
        assert_eq!(HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS, 1024);
        assert!(HUMAN_SHEET_FRAMES < HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS);
        assert_eq!(
            HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS - HUMAN_SHEET_FRAMES,
            58,
            "humanoid sheet lost its documented spare cells"
        );
        assert_eq!(HUMAN_DISASTER_FRAMES, DisasterOverlay::ACTIVE.len());
        // Authored view/pose sheet: separate from the legacy 64 x 16 contract.
        assert_eq!(HUMAN_VIEW_BACK_FRAMES, 768);
        assert_eq!(HUMAN_VIEW_SIDE_FRAMES, 768);
        assert_eq!(HUMAN_VIEW_POSE_FRAMES, 192 * HUMAN_FRONT_POSES);
        assert_eq!(HUMAN_FRONT_POSES, 8);
        assert_eq!(HUMAN_VIEW_SIDE_TOOL_FRAMES, 128);
        assert_eq!(HUMAN_VIEW_USED_FRAMES, 3250);
        assert_eq!(HUMAN_VIEW_COLS, 64);
        assert_eq!(HUMAN_VIEW_ROWS, 51);
        assert!(HUMAN_VIEW_USED_FRAMES <= HUMAN_VIEW_SHEET_FRAMES);
        assert_eq!(
            HUMAN_VIEW_SHEET_FRAMES - HUMAN_VIEW_USED_FRAMES,
            14,
            "view sheet lost its documented spare cells"
        );
        // Street lamps: two authored cells, both inside the tiny dedicated
        // sheet. This must stay a fixed, non-growing budget.
        assert_eq!(LAMP_SHEET_FRAMES, 2);
        assert_eq!(LAMP_SHEET_FRAMES, LAMP_SHEET_COLS * LAMP_SHEET_ROWS);
        assert_eq!(LAMP_UNLIT_FRAME, 0);
        assert_eq!(LAMP_LIT_FRAME, 1);
        assert!(LAMP_LIT_FRAME < LAMP_SHEET_FRAMES);
        // Every front-pose cell index is distinct and inside the pose block.
        let mut pose_cells = std::collections::HashSet::new();
        for tier in 0..4 {
            for &cult in &ALL_CULTURES {
                for role in [
                    CitizenRole::Forager,
                    CitizenRole::Builder,
                    CitizenRole::Scholar,
                    CitizenRole::Healer,
                ] {
                    for &wealth in &WealthTier::ALL {
                        for pose in FrontPose::ALL {
                            let idx = humanoid_pose_slot(
                                [
                                    TechEra::StoneAndFire,
                                    TechEra::Agriculture,
                                    TechEra::Metallurgy,
                                    TechEra::Engineering,
                                ][tier],
                                cult,
                                role,
                                wealth,
                                pose,
                            );
                            assert!(
                                (HUMAN_VIEW_POSE_BASE
                                    ..HUMAN_VIEW_POSE_BASE + HUMAN_VIEW_POSE_FRAMES)
                                    .contains(&idx)
                            );
                            assert!(pose_cells.insert(idx), "two poses share a cell");
                        }
                    }
                }
            }
        }
        assert_eq!(pose_cells.len(), HUMAN_VIEW_POSE_FRAMES);
    }

    /// Both lamp cells are valid, padded, deterministic and visibly different:
    /// the lit frame must carry warm bright glass while the unlit one stays a
    /// dark post.
    #[test]
    fn street_lamp_frames_are_valid_deterministic_and_distinct() {
        let outline = [18, 16, 22, 255];
        let unlit = make_street_lamp_sprite(false, outline);
        let lit = make_street_lamp_sprite(true, outline);
        assert_eq!((unlit.w, unlit.h), (LAMP_CELL_W, LAMP_CELL_H));
        assert_eq!((lit.w, lit.h), (LAMP_CELL_W, LAMP_CELL_H));

        for canvas in [&unlit, &lit] {
            let (x0, y0, x1, y1) = canvas.content_bounds().expect("lamp content");
            assert!(x0 >= 1 && y0 >= 1, "lamp lost its top/left margin");
            assert!(
                x1 + 1 < canvas.w && y1 + 1 < canvas.h,
                "lamp touches the cell edge"
            );
            assert!(
                y1 == LAMP_CELL_H - 2,
                "lamp must share the ground line at row {} (got {y1})",
                LAMP_CELL_H - 2
            );
            assert!(
                canvas.opaque_count() >= 20,
                "lamp silhouette is nearly empty"
            );
        }

        // Same frame renders identically every time.
        assert_eq!(
            make_street_lamp_sprite(false, outline).data,
            unlit.data,
            "unlit lamp frame is not deterministic"
        );
        assert_eq!(
            make_street_lamp_sprite(true, outline).data,
            lit.data,
            "lit lamp frame is not deterministic"
        );
        assert_ne!(unlit.data, lit.data, "lit and unlit frames are identical");

        let mut lit_hot = 0usize;
        let mut unlit_hot = 0usize;
        for i in (0..lit.data.len()).step_by(4) {
            if lit.data[i + 3] == 0 {
                continue;
            }
            if lit.data[i] > 220 && lit.data[i + 1] > 180 && lit.data[i + 2] > 90 {
                lit_hot += 1;
            }
            if unlit.data[i] > 220 && unlit.data[i + 1] > 180 && unlit.data[i + 2] > 90 {
                unlit_hot += 1;
            }
        }
        assert!(lit_hot >= 3, "lit lamp has no bright warm glass");
        assert_eq!(unlit_hot, 0, "unlit lamp must not glow");
        assert!(lit_hot > unlit_hot);

        // Both packed cells resolve to distinct, inset UV rectangles.
        let uv_unlit = packed_frame_uv(
            LAMP_SHEET_COLS,
            LAMP_SHEET_ROWS,
            LAMP_CELL_W,
            LAMP_CELL_H,
            LAMP_UNLIT_FRAME,
        );
        let uv_lit = packed_frame_uv(
            LAMP_SHEET_COLS,
            LAMP_SHEET_ROWS,
            LAMP_CELL_W,
            LAMP_CELL_H,
            LAMP_LIT_FRAME,
        );
        assert_ne!(uv_unlit, uv_lit);
        for uv in [uv_unlit, uv_lit] {
            assert!(
                uv.min.x >= 0.0 && uv.min.y >= 0.0 && uv.max.x <= 1.0 && uv.max.y <= 1.0,
                "lamp UV escaped the atlas"
            );
        }
    }

    #[test]
    fn wildlife_gait_cells_are_unique_and_deterministic() {
        let mut seen = std::collections::HashSet::new();
        for &sp in &Species::ALL {
            let mut species_cells = Vec::new();
            for f in 0..WILDLIFE_WALK_FRAMES {
                let cell = wildlife_frame_index(sp, f);
                assert_eq!(cell, wildlife_frame_index(sp, f), "frame pick is not deterministic");
                assert!(
                    seen.insert(cell),
                    "{sp:?}/{f} shares a packed wildlife cell"
                );
                species_cells.push(cell);
            }
            // Wrapping keeps a monotonically increasing phase counter safe.
            assert_eq!(wildlife_frame_index(sp, WILDLIFE_WALK_FRAMES), species_cells[0]);
            assert_eq!(
                wildlife_frame_index(sp, WILDLIFE_WALK_FRAMES * 7 + 3),
                species_cells[3]
            );
        }
        assert_eq!(seen.len(), WILDLIFE_SHEET_FRAMES);
    }

    #[test]
    fn wildlife_pose_sheet_has_one_cell_per_species_pose_and_frame() {
        assert_eq!(WILDLIFE_POSE_FRAMES, 2);
        assert_eq!(WILDLIFE_POSE_COUNT, 7);
        assert_eq!(WILDLIFE_POSE_COLS, Species::ALL.len());
        assert_eq!(WILDLIFE_POSE_ROWS, 14);
        assert_eq!(WILDLIFE_POSE_SHEET_FRAMES, 196);
        assert_eq!(
            WILDLIFE_POSE_SHEET_FRAMES,
            Species::ALL.len() * WildlifePose::ALL.len() * WILDLIFE_POSE_FRAMES
        );
        // Performance cap: one small texture, not 196 handles.
        assert!(WILDLIFE_POSE_SHEET_FRAMES <= 256);

        let mut seen = std::collections::HashSet::new();
        for &sp in &Species::ALL {
            for pose in WildlifePose::ALL {
                for frame in 0..WILDLIFE_POSE_FRAMES {
                    let cell = wildlife_pose_frame_index(sp, pose, frame);
                    assert_eq!(
                        cell,
                        wildlife_pose_frame_index(sp, pose, frame),
                        "pose cell pick is not deterministic"
                    );
                    assert!(
                        seen.insert(cell),
                        "{sp:?}/{pose:?}/{frame} shares a packed pose cell"
                    );
                    assert!(cell < WILDLIFE_POSE_SHEET_FRAMES);
                }
                // Wrapping a monotonically increasing clock is safe.
                assert_eq!(
                    wildlife_pose_frame_index(sp, pose, WILDLIFE_POSE_FRAMES),
                    wildlife_pose_frame_index(sp, pose, 0)
                );
            }
        }
        assert_eq!(seen.len(), WILDLIFE_POSE_SHEET_FRAMES);
    }

    #[test]
    fn every_species_has_a_distinct_silhouette_in_every_pose() {
        let outline = [54, 42, 42, 255];
        for pose in WildlifePose::ALL {
            for frame in 0..WILDLIFE_POSE_FRAMES {
                let mut shapes = std::collections::HashSet::new();
                for &sp in &Species::ALL {
                    let canvas = make_animal_pose_sprite(sp, pose, frame as u8, outline);
                    let shape = canvas
                        .data
                        .chunks_exact(4)
                        .fold(0u64, |h, p| h.wrapping_mul(1099511628211) ^ p[3] as u64);
                    assert!(
                        shapes.insert(shape),
                        "{pose:?}/{frame} reuses a generic silhouette"
                    );
                }
                assert_eq!(shapes.len(), Species::ALL.len());
            }
        }
    }

    #[test]
    fn every_species_has_readable_and_distinct_pose_silhouettes() {
        let outline = [54, 42, 42, 255];
        let mut problems = Vec::new();
        for &sp in &Species::ALL {
            let mut hashes = std::collections::HashSet::new();
            for pose in WildlifePose::ALL {
                for frame in 0..WILDLIFE_POSE_FRAMES {
                    let canvas = make_animal_pose_sprite(sp, pose, frame as u8, outline);
                    assert_eq!(canvas.w, WILDLIFE_CELL_W);
                    assert_eq!(canvas.h, WILDLIFE_CELL_H);
                    let opaque = canvas.opaque_count();
                    if opaque < 24 {
                        problems.push(format!(
                            "{sp:?}/{pose:?}/{frame} pose is nearly empty ({opaque} px)"
                        ));
                    }
                    let (x0, y0, x1, y1) = canvas.content_bounds().expect("pose content");
                    if x0 < 1 || y0 < 1 || x1 + 1 >= canvas.w || y1 + 1 >= canvas.h {
                        problems.push(format!(
                            "{sp:?}/{pose:?}/{frame} bounds {x0},{y0}..{x1},{y1}"
                        ));
                    }
                    if y1 != WILDLIFE_CELL_H - 2 {
                        problems.push(format!(
                            "{sp:?}/{pose:?}/{frame} lost the shared ground line ({y1})"
                        ));
                    }
                    let again = make_animal_pose_sprite(sp, pose, frame as u8, outline);
                    assert_eq!(canvas.data, again.data, "{sp:?}/{pose:?} is not deterministic");
                    hashes.insert(variant_hash(
                        canvas
                            .data
                            .chunks_exact(4)
                            .fold(0u64, |h, p| h.wrapping_mul(1099511628211) ^ p[3] as u64),
                    ));
                }
            }
            let minimum = if sp.is_aerial() || sp.is_aquatic() { 3 } else { 4 };
            if hashes.len() < minimum {
                problems.push(format!(
                    "{sp:?} only produced {} distinct pose silhouettes",
                    hashes.len()
                ));
            }
        }
        assert!(problems.is_empty(), "{problems:#?}");
    }

    #[test]
    fn fire_sheet_layers_fit_the_budget() {
        assert_eq!(FIRE_SHEET_FRAMES, 48);
        assert_eq!(FIRE_SHEET_FRAMES, FIRE_SHEET_COLS * FIRE_SHEET_ROWS);
        // Layer bases are contiguous and the scar frame is the final cell, so
        // neither the fire art nor a later edit can silently overrun the sheet.
        assert_eq!(FLAME_SMALL_BASE, 0);
        assert_eq!(FLAME_LARGE_BASE, FLAME_SMALL_FRAMES);
        assert_eq!(CROWN_FIRE_BASE, FLAME_LARGE_BASE + FLAME_LARGE_FRAMES);
        assert_eq!(GROUND_FIRE_BASE, CROWN_FIRE_BASE + CROWN_FIRE_FRAMES);
        assert_eq!(EMBER_BASE, GROUND_FIRE_BASE + GROUND_FIRE_FRAMES);
        assert_eq!(SMOKE_BASE, EMBER_BASE + EMBER_FRAMES);
        assert_eq!(EMBER_BED_BASE, SMOKE_BASE + SMOKE_FRAMES);
        assert_eq!(CHAR_OVERLAY_BASE, EMBER_BED_BASE + EMBER_BED_FRAMES);
        assert_eq!(CHAR_OVERLAY_BASE + CHAR_OVERLAY_FRAMES, FIRE_SHEET_FRAMES);
        assert_eq!(FLAME_SMALL_FRAMES, 8);
        assert_eq!(FLAME_LARGE_FRAMES, 8);
        assert!(CROWN_FIRE_FRAMES >= 6 && GROUND_FIRE_FRAMES >= 6);
        assert!(EMBER_FRAMES >= 6 && SMOKE_FRAMES >= 6);
        assert_eq!(FlameSize::Small.cell(), (16, 24));
        assert_eq!(FlameSize::Large.cell(), (24, 32));
        for size in FlameSize::ALL {
            assert!(size.base() + size.frame_count() <= FIRE_SHEET_FRAMES);
        }
    }

    #[test]
    fn flame_frames_are_padded_distinct_and_layered() {
        for size in FlameSize::ALL {
            let mut prev: Option<PixelCanvas> = None;
            for frame in 0..size.frame_count() {
                let canvas = make_flame_frame(size, frame);
                assert_eq!((canvas.w, canvas.h), size.cell());
                let (opaque, bbox, colors, _near_black, bright) = sprite_stats(&canvas);
                assert!(
                    opaque >= 45,
                    "{size:?}/{frame} flame is nearly empty ({opaque} px)"
                );
                assert!(colors >= 4, "{size:?}/{frame} lacks a colour ramp");
                assert!(
                    bright * 100 / opaque >= 12,
                    "{size:?}/{frame} has no hot pixels"
                );
                // One transparent texel on every edge for NEAREST draws.
                assert!(bbox[0] >= 1, "{size:?}/{frame} touches the left edge");
                assert!(bbox[1] >= 1, "{size:?}/{frame} touches the top edge");
                assert!(
                    bbox[2] + 1 < canvas.w,
                    "{size:?}/{frame} touches the right edge"
                );
                assert!(
                    bbox[3] + 1 < canvas.h,
                    "{size:?}/{frame} touches the bottom edge"
                );
                // The white-hot tip must actually exist near the top of the
                // silhouette, not just in the body.
                // Scan the upper half rather than the literal top rows: a
                // detached spark can sit above the main tip on some frames.
                let hot_top = bbox[1] + (bbox[3] - bbox[1]) / 2;
                let mut white_tip = false;
                for y in bbox[1]..=hot_top {
                    for x in bbox[0]..=bbox[2] {
                        let i = (y * canvas.w + x) * 4;
                        if canvas.data[i + 3] > 0
                            && canvas.data[i] > 240
                            && canvas.data[i + 1] > 205
                            && canvas.data[i + 2] > 150
                        {
                            white_tip = true;
                        }
                    }
                }
                assert!(white_tip, "{size:?}/{frame} has no white flame tip");
                if let Some(prev) = &prev {
                    assert!(
                        canvas_diff(prev, &canvas) > 0,
                        "{size:?} frames {frame} and {} are identical",
                        frame - 1
                    );
                }
                prev = Some(canvas);
            }
        }
    }

    #[test]
    fn crown_ground_ember_smoke_and_bed_frames_are_nonempty() {
        let families: [(&str, usize, fn(usize) -> PixelCanvas); 4] = [
            ("crown", CROWN_FIRE_FRAMES, make_crown_fire_frame),
            ("ground", GROUND_FIRE_FRAMES, make_ground_fire_frame),
            ("ember", EMBER_FRAMES, make_ember_frame),
            ("smoke", SMOKE_FRAMES, make_smoke_frame),
        ];
        for (name, frames, make) in families {
            let mut prev: Option<PixelCanvas> = None;
            for frame in 0..frames {
                let canvas = make(frame);
                assert_eq!((canvas.w, canvas.h), (24, 32), "{name}/{frame} cell");
                let (opaque, bbox, _colors, _near_black, _bright) = sprite_stats(&canvas);
                assert!(opaque > 8, "{name}/{frame} is empty ({opaque} px)");
                assert!(bbox[0] >= 1 && bbox[1] >= 1, "{name}/{frame} not padded");
                assert!(
                    bbox[2] + 1 < canvas.w && bbox[3] + 1 < canvas.h,
                    "{name}/{frame} not padded"
                );
                if let Some(prev) = &prev {
                    assert!(
                        canvas_diff(prev, &canvas) > 0,
                        "{name} frames {frame} and {} are identical",
                        frame - 1
                    );
                }
                prev = Some(canvas);
            }
        }
        let mut prev: Option<PixelCanvas> = None;
        for frame in 0..EMBER_BED_FRAMES {
            let canvas = make_ember_bed_frame(frame);
            let (opaque, bbox, _, _, _) = sprite_stats(&canvas);
            assert!(opaque > 60, "ember bed {frame} is empty");
            assert!(bbox[1] >= 1 && bbox[3] + 1 < canvas.h);
            if let Some(prev) = &prev {
                assert!(canvas_diff(prev, &canvas) > 0);
            }
            prev = Some(canvas);
        }
    }

    #[test]
    fn char_overlays_are_padded_and_map_every_intensity_band() {
        assert!(CharOverlay::from_intensity(0).is_none());
        assert_eq!(CharOverlay::from_intensity(1), Some(CharOverlay::Scorched));
        assert_eq!(CharOverlay::from_intensity(63), Some(CharOverlay::Scorched));
        assert_eq!(CharOverlay::from_intensity(64), Some(CharOverlay::Ash));
        assert_eq!(CharOverlay::from_intensity(127), Some(CharOverlay::Ash));
        assert_eq!(
            CharOverlay::from_intensity(128),
            Some(CharOverlay::CharredTrunks)
        );
        assert_eq!(
            CharOverlay::from_intensity(255),
            Some(CharOverlay::DeepChar)
        );

        let mut seen = std::collections::HashSet::new();
        for variant in CharOverlay::ALL {
            let canvas = make_char_overlay_sprite(variant);
            let (opaque, bbox, colors, _, bright) = sprite_stats(&canvas);
            assert!(opaque > 200, "{variant:?} scar is too sparse");
            assert!(colors >= 3, "{variant:?} scar has no texture");
            assert!(bbox[0] >= 1 && bbox[1] >= 1);
            assert!(bbox[2] + 1 < canvas.w && bbox[3] + 1 < canvas.h);
            if matches!(variant, CharOverlay::DeepChar) {
                assert!(bright > 0, "deep char lost its last embers");
            }
            assert!(
                seen.insert(variant.index()),
                "{variant:?} shares an atlas cell"
            );
        }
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
            let frames: Vec<PixelCanvas> = (0..WILDLIFE_WALK_FRAMES)
                .map(|f| make_animal_sprite(sp, f, outline))
                .collect();
            for a in 0..WILDLIFE_WALK_FRAMES {
                for b in (a + 1)..WILDLIFE_WALK_FRAMES {
                    assert!(
                        canvas_diff(&frames[a], &frames[b]) > 0,
                        "{sp:?} frames {a}/{b} are identical"
                    );
                }
            }
            for (frame, canvas) in frames.into_iter().enumerate() {
                assert_eq!((canvas.w, canvas.h), (18, 16));
                let (opaque, bbox, colors, near_black, bright) = sprite_stats(&canvas);
                assert!(opaque >= 50, "{sp:?}/{frame} is nearly empty ({opaque} px)");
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
        // Legacy composites keep their two-frame textures; only the packed
        // layered sheet owns the four-frame cycle.
        assert_eq!(HUMAN_SHEET_FRAMES, 966);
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
            let frames: Vec<PixelCanvas> = (0..WILDLIFE_WALK_FRAMES)
                .map(|f| make_animal_sprite(sp, f, outline))
                .collect();
            for a in 0..WILDLIFE_WALK_FRAMES {
                for b in (a + 1)..WILDLIFE_WALK_FRAMES {
                    assert!(
                        canvas_diff(&frames[a], &frames[b]) > 0,
                        "{sp:?} portrait lost its four-frame animation ({a}/{b})"
                    );
                }
            }
            for (frame, c) in frames.into_iter().enumerate() {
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
        assert_eq!(HUMAN_SHEET_FRAMES, 966);
        assert_eq!((HUMAN_CELL_W, HUMAN_CELL_H), (20, 24));
        assert_eq!((HUMAN_SHEET_COLS, HUMAN_SHEET_ROWS), (64, 16));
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
                            humanoid_body_index(era_visual_tier(era), cult, role, wealth, 0)
                                / HUMAN_WALK_FRAMES,
                            "outfit index must match the packed body cell"
                        );
                        descriptors.insert(a.descriptor());
                        garments.insert(a.garment);

                        for frame in 0..HUMAN_WALK_FRAMES {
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
                        for frame in 0..HUMAN_WALK_FRAMES {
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
        assert_eq!(checked, OUTFIT_VARIANTS * HUMAN_WALK_FRAMES);
    }

    #[test]
    fn stone_age_role_hats_are_distinct_outlined_and_mapped_for_all_facings() {
        use crate::ui::actor_anim::Facing4;
        use std::collections::HashSet;

        let cases = [
            (CitizenRole::Builder, 12usize, "builder leather brow band"),
            (CitizenRole::Forager, 13, "forager reed and leaf band"),
            (CitizenRole::Scholar, 14, "scholar feather and tally band"),
        ];
        let outline = [250, 1, 249, 255];
        let mut signatures = HashSet::new();
        let mut composites = HashSet::new();

        for &(role, style, label) in &cases {
            for &wealth in &WealthTier::ALL {
                assert_eq!(
                    humanoid_hat_index(TechEra::StoneAndFire, role, wealth),
                    Some(style),
                    "{label} must be selected for {role:?}/{wealth:?}"
                );
            }

            let hat = make_humanoid_hat_layer(style, outline);
            let again = make_humanoid_hat_layer(style, outline);
            assert_eq!(hat.data, again.data, "{label} is not deterministic");
            assert!(
                hat.opaque_count() > 12,
                "{label} is too sparse ({} px)",
                hat.opaque_count()
            );
            assert!(
                hat.data.chunks_exact(4).any(|p| p == outline),
                "{label} has no dark outline pixels"
            );
            let hat_clean = make_humanoid_hat_layer(style, [0; 4]);
            let (x0, y0, x1, y1) = hat_clean.content_bounds().expect("hat must have content");
            assert!(
                x0 >= 1 && y0 >= 1 && x1 + 1 < hat_clean.w && y1 + 1 < hat_clean.h,
                "{label} touches an authoring edge: {x0}/{y0}/{x1}/{y1}"
            );
            assert!(
                signatures.insert(outfit_pixel_signature(&hat_clean)),
                "{label} repeats another new hat's pixels"
            );

            // The hat cell is facing-independent by contract, but the head it
            // sits on is authored per facing. Compose all four so a missing
            // rear/profile skull would be caught here rather than in-game.
            for facing in Facing4::ALL {
                let head = match facing {
                    Facing4::South => make_humanoid_head_layer(0, [0; 4]),
                    Facing4::North => make_humanoid_back_head_layer(0, [0; 4]),
                    Facing4::East | Facing4::West => make_humanoid_side_head_layer(0, [0; 4]),
                };
                let mut composite = PixelCanvas::new(16, 22);
                for y in 0..22 {
                    for x in 0..16 {
                        let hp = head.sample(x, y);
                        if hp[3] > 0 {
                            composite.blend(x, y, hp);
                        }
                        let pp = hat_clean.sample(x, y);
                        if pp[3] > 0 {
                            composite.blend(x, y, pp);
                        }
                    }
                }
                let (cx0, cy0, cx1, cy1) =
                    composite.content_bounds().expect("facing composite is empty");
                assert!(
                    cx0 >= 1 && cy0 >= 1 && cx1 + 1 < 16 && cy1 + 1 < 22,
                    "{label} on {facing:?} touches an edge: {cx0}/{cy0}/{cx1}/{cy1}"
                );
                composites.insert((
                    style,
                    format!("{facing:?}"),
                    outfit_pixel_signature(&composite),
                ));
            }
        }

        // Every new hat must also be separable from the hair fallback.
        let hairs: HashSet<_> = (0..HUMAN_HAIR_FRAMES)
            .map(|style| outfit_pixel_signature(&make_humanoid_hair_layer(style)))
            .collect();
        for &(_, style, label) in &cases {
            let signature = outfit_pixel_signature(&make_humanoid_hat_layer(style, [0; 4]));
            assert!(!hairs.contains(&signature), "{label} reads like hair");
        }
        assert_eq!(composites.len(), cases.len() * Facing4::ALL.len());
    }

    #[test]
    fn four_walk_frames_and_every_costume_layer_are_distinct() {
        use std::collections::HashSet;
        let roles = [
            CitizenRole::Forager,
            CitizenRole::Builder,
            CitizenRole::Scholar,
            CitizenRole::Healer,
        ];

        // Every outfit owns four pairwise-distinct poses, and the packed index
        // is a contiguous run so frame() can never alias a neighbour.
        for tier in 0..OUTFIT_ERA_TIERS {
            for &cult in &ALL_CULTURES {
                for role in roles {
                    for &wealth in &WealthTier::ALL {
                        let base = humanoid_body_index(tier, cult, role, wealth, 0);
                        let mut frames = HashSet::new();
                        for frame in 0..HUMAN_WALK_FRAMES {
                            assert_eq!(
                                humanoid_body_index(tier, cult, role, wealth, frame),
                                base + frame
                            );
                            let canvas =
                                make_humanoid_body_layer(tier, cult, role, wealth, frame, [0; 4]);
                            // Repeat the draw: the pose must be deterministic.
                            let again =
                                make_humanoid_body_layer(tier, cult, role, wealth, frame, [0; 4]);
                            assert_eq!(
                                outfit_pixel_signature(&canvas),
                                outfit_pixel_signature(&again),
                                "walk frame {frame} is not deterministic for {tier}/{cult:?}/{role:?}/{wealth:?}"
                            );
                            frames.insert(outfit_pixel_signature(&canvas));
                        }
                        assert_eq!(
                            frames.len(),
                            HUMAN_WALK_FRAMES,
                            "{tier}/{cult:?}/{role:?}/{wealth:?} repeats a walk pose"
                        );
                    }
                }
            }
        }

        // Carried props animate in lockstep and stay distinct in all four
        // frames; this is what stops the tool sliding off the swinging hand.
        for tier in 0..OUTFIT_ERA_TIERS {
            for role in roles {
                for has_tool in [false, true] {
                    let mut frames = HashSet::new();
                    for frame in 0..HUMAN_WALK_FRAMES {
                        let canvas = make_humanoid_tool_layer(tier, role, has_tool, frame, [0; 4]);
                        frames.insert(outfit_pixel_signature(&canvas));
                    }
                    assert_eq!(
                        frames.len(),
                        HUMAN_WALK_FRAMES,
                        "tool {tier}/{role:?}/{has_tool} repeats a frame"
                    );
                }
            }
        }

        // Faces, hair and role hats are all authored variants, not palette
        // swaps: every catalog slot must resolve to unique pixels.
        let heads: HashSet<_> = (0..HUMAN_HEAD_FRAMES)
            .map(|style| outfit_pixel_signature(&make_humanoid_head_layer(style, [0; 4])))
            .collect();
        assert_eq!(heads.len(), HUMAN_HEAD_FRAMES);
        let hairs: HashSet<_> = (0..HUMAN_HAIR_FRAMES)
            .map(|style| outfit_pixel_signature(&make_humanoid_hair_layer(style)))
            .collect();
        assert_eq!(hairs.len(), HUMAN_HAIR_FRAMES);
        let hats: HashSet<_> = (0..HUMAN_HAT_FRAMES)
            .map(|hat| outfit_pixel_signature(&make_humanoid_hat_layer(hat, [0; 4])))
            .collect();
        assert_eq!(hats.len(), HUMAN_HAT_FRAMES);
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
                .filter(|p| p[3] > 0 && p[1] as i32 > p[0] as i32 + 12 && p[1] > 70 && p[1] > p[2])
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
    fn building_frames_are_padded_and_grounded() {
        // Buildings are authored in a 28x28 canvas blitted into a 32x32 cell.
        // The warm outline needs at least one transparent pixel on every side
        // so NEAREST sampling at high zoom can never clip it, and the art must
        // stay inside its own cell instead of bleeding into a neighbour.
        let mut min_margin = usize::MAX;
        let mut worst = String::new();
        let mut max_px = 0;
        for &kind in &ALL_BUILDING_KINDS {
            for &material in &BuildingMaterial::ALL {
                for &cult in &ALL_CULTURES {
                    for &wealth in &WealthTier::ALL {
                        let c = make_building_variant(kind, material, cult, wealth, [0; 4]);
                        let (x0, y0, x1, y1) = c
                            .content_bounds()
                            .unwrap_or_else(|| panic!("{kind:?}/{material:?}/{cult:?}/{wealth:?} is empty"));
                        let margins = [x0, y0, c.w - 1 - x1, c.h - 1 - y1];
                        let margin = *margins.iter().min().unwrap();
                        if margin < min_margin {
                            min_margin = margin;
                            worst = format!("{kind:?}/{material:?}/{cult:?}/{wealth:?} margins {margins:?}");
                        }
                        assert!(
                            x1 - x0 + 1 >= 10 && y1 - y0 + 1 >= 10,
                            "{kind:?}/{material:?}/{cult:?}/{wealth:?} collapsed to {}x{}",
                            x1 - x0 + 1,
                            y1 - y0 + 1
                        );
                        // Sit on the cell's ground line, not floating in the
                        // middle: a finished building always reaches the
                        // bottom third of its canvas.
                        assert!(
                            y1 >= 21,
                            "{kind:?}/{material:?}/{cult:?}/{wealth:?} floats above the ground (bottom {y1})"
                        );
                        max_px = max_px.max(c.opaque_count());
                    }
                }
            }
        }
        assert!(
            min_margin >= 1,
            "tightest transparent margin is {min_margin} at {worst}"
        );
        assert!(max_px < 720, "a finished building filled the cell: {max_px} px");
    }

    #[test]
    fn era_gating_is_monotonic_and_material_appropriate() {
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
        for &kind in &ALL_BUILDING_KINDS {
            for &wealth in &WealthTier::ALL {
                // Era 0 is hide and era 1 is wattle for every single kind,
                // including labs, academies and launchpads.
                assert_eq!(
                    BuildingMaterial::for_building(kind, TechEra::StoneAndFire, wealth),
                    BuildingMaterial::Hide,
                    "{kind:?} escaped Stone Age hide"
                );
                assert_eq!(
                    BuildingMaterial::for_building(kind, TechEra::Agriculture, wealth),
                    BuildingMaterial::Wattle,
                    "{kind:?} escaped Agriculture wattle"
                );
                let mut prev = 0usize;
                for (i, &era) in eras.iter().enumerate() {
                    let material = BuildingMaterial::for_building(kind, era, wealth);
                    assert!(
                        material.index() >= prev,
                        "{kind:?}/{wealth:?} regressed at {era:?}: {:?} after index {prev}",
                        material
                    );
                    prev = material.index();
                    if i >= 2 {
                        assert_ne!(
                            material,
                            BuildingMaterial::Hide,
                            "{kind:?}/{wealth:?} reached hide after the Stone Age"
                        );
                    }
                }
                let expected_end = match kind {
                    // A hearth never stops being a stone ring, and a hut keeps
                    // its thatch silhouette even in a space age colony.
                    BuildingKind::Hearth => BuildingMaterial::Stone,
                    BuildingKind::Hut => BuildingMaterial::Thatch,
                    // Markets and barns cap at brick; civic buildings at
                    // concrete.
                    BuildingKind::Market | BuildingKind::Barn => BuildingMaterial::Brick,
                    BuildingKind::Clinic | BuildingKind::Academy => BuildingMaterial::Concrete,
                    _ => BuildingMaterial::SteelGlass,
                };
                assert_eq!(
                    BuildingMaterial::for_building(kind, TechEra::Aerospace, wealth),
                    expected_end,
                    "{kind:?}/{wealth:?} has the wrong end-of-tree material"
                );
            }
        }
    }

    #[test]
    fn wealth_adds_visible_trim_to_every_family() {
        for &kind in &ALL_BUILDING_KINDS {
            for &material in &BuildingMaterial::ALL {
                for &cult in &ALL_CULTURES {
                    let humble =
                        make_building_variant(kind, material, cult, WealthTier::Humble, [0; 4]);
                    let comfortable =
                        make_building_variant(kind, material, cult, WealthTier::Comfortable, [0; 4]);
                    let wealthy =
                        make_building_variant(kind, material, cult, WealthTier::Wealthy, [0; 4]);
                    let step1 = canvas_diff(&humble, &comfortable);
                    let step2 = canvas_diff(&comfortable, &wealthy);
                    assert!(
                        step1 > 8,
                        "{kind:?}/{material:?}/{cult:?} barely changes humble->comfortable: {step1} px"
                    );
                    assert!(
                        step2 > 8,
                        "{kind:?}/{material:?}/{cult:?} barely changes comfortable->wealthy: {step2} px"
                    );
                }
            }
        }
    }

    #[test]
    fn construction_and_ruins_share_the_finished_material_language() {
        // Stage art is family-keyed, but it must still use the same roof
        // palette as the finished frame it grows into. Otherwise a finished
        // house would pop from brick-red to an unrelated roof at Complete.
        let roofed = [
            BuildingKind::Hut,
            BuildingKind::House,
            BuildingKind::Estate,
            BuildingKind::Barn,
            BuildingKind::Clinic,
            BuildingKind::Academy,
            BuildingKind::Workshop,
            BuildingKind::Lab,
            BuildingKind::Market,
        ];
        for &family in &ConstructionFamily::ALL {
            let material = family.stage_material();
            let pal = building_palette(material, CultureStyle::Timberland, WealthTier::Comfortable);
            let roof_cols = [pal.roof, pal.roof_dark, pal.roof_hi];
            let near = |a: &[u8], b: &[u8]| -> bool {
                a[..3]
                    .iter()
                    .zip(b[..3].iter())
                    .map(|(x, y)| (*x as i32 - *y as i32).abs())
                    .sum::<i32>()
                    <= 72
            };
            let roof_px = |c: &PixelCanvas| {
                c.data
                    .chunks_exact(4)
                    .filter(|p| p[3] > 0 && roof_cols.iter().any(|r| near(r, p)))
                    .count()
            };
            for &kind in &roofed {
                let stage = make_construction_stage(
                    BuildingStage::Roof,
                    kind,
                    family,
                    CultureStyle::Timberland,
                    WealthTier::Comfortable,
                    [0; 4],
                );
                let finished = make_building_variant(
                    kind,
                    material,
                    CultureStyle::Timberland,
                    WealthTier::Comfortable,
                    [0; 4],
                );
                assert!(
                    roof_px(&stage) >= 8,
                    "{kind:?}/{material:?} roof stage lost the family roof palette"
                );
                assert!(
                    roof_px(&finished) >= 8,
                    "{kind:?}/{material:?} finished frame lost the family roof palette"
                );
                let (x0, _, _, _) = stage.content_bounds().expect("roof stage is empty");
                assert!(
                    x0 >= 1,
                    "{kind:?}/{material:?} roof stage touches the atlas cell edge"
                );
            }
        }
        // Ruins keep the same material palette (weathered), so a stone ruin
        // must still read as stone rather than a generic grey box.
        for &material in &BuildingMaterial::ALL {
            let pal = building_palette(material, CultureStyle::Timberland, WealthTier::Humble);
            let ruin = make_ruin(
                BuildingKind::House,
                material,
                CultureStyle::Timberland,
                1,
                RuinCause::Abandoned,
                [0; 4],
            );
            let has_wall = ruin.data.chunks_exact(4).any(|p| {
                p[3] > 0
                    && [pal.wall, pal.wall_dark, pal.wall_light]
                        .iter()
                        .any(|w| {
                            w[..3]
                                .iter()
                                .zip(p[..3].iter())
                                .map(|(a, b)| (*a as i32 - *b as i32).abs())
                                .sum::<i32>()
                                <= 72
                        })
            });
            assert!(has_wall, "ruin for {material:?} no longer uses its wall palette");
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
                        .map(|&kind| make_building_variant(kind, material, cult, wealth, [0; 4]))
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
            c.data
                .chunks_exact(4)
                .any(|p| p[3] > 0 && p[2] > 170 && p[1] > 150 && p[2] > p[0].saturating_add(60))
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
    fn building_construction_and_ruin_variants_are_deterministic() {
        // Same inputs must resolve byte-identical art: no hidden RNG, no
        // frame-to-frame drift, no save/load difference.
        for &kind in &ALL_BUILDING_KINDS {
            let a = make_building_variant(
                kind,
                BuildingMaterial::Brick,
                CultureStyle::Verdant,
                WealthTier::Comfortable,
                [0; 4],
            );
            let b = make_building_variant(
                kind,
                BuildingMaterial::Brick,
                CultureStyle::Verdant,
                WealthTier::Comfortable,
                [0; 4],
            );
            assert_eq!(a.data, b.data, "{kind:?} building art is not deterministic");
        }
        for &kind in &ALL_CONSTRUCTION_KINDS {
            for stage in [
                BuildingStage::Plot,
                BuildingStage::Foundation,
                BuildingStage::Frame,
                BuildingStage::Walls,
                BuildingStage::Roof,
            ] {
                let a = make_construction_stage(
                    stage,
                    kind,
                    ConstructionFamily::Masonry,
                    CultureStyle::Sunstone,
                    WealthTier::Humble,
                    [0; 4],
                );
                let b = make_construction_stage(
                    stage,
                    kind,
                    ConstructionFamily::Masonry,
                    CultureStyle::Sunstone,
                    WealthTier::Humble,
                    [0; 4],
                );
                assert_eq!(
                    a.data, b.data,
                    "{kind:?}/{stage:?} construction art is not deterministic"
                );
            }
        }
        for &kind in &ALL_BUILDING_KINDS {
            for cause in RuinCause::ALL {
                for decay in 0..RUIN_DECAY_LEVELS as u8 {
                    let a = make_ruin(
                        kind,
                        BuildingMaterial::Stone,
                        CultureStyle::Highland,
                        decay,
                        cause,
                        [0; 4],
                    );
                    let b = make_ruin(
                        kind,
                        BuildingMaterial::Stone,
                        CultureStyle::Highland,
                        decay,
                        cause,
                        [0; 4],
                    );
                    assert_eq!(
                        a.data, b.data,
                        "{kind:?}/{cause:?}/d{decay} ruin art is not deterministic"
                    );
                }
            }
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
        assert_eq!(CONSTRUCTION_KINDS, ALL_CONSTRUCTION_KINDS.len());
        assert_eq!(CONSTRUCTION_FAMILIES, ConstructionFamily::ALL.len());
        assert_eq!(CONSTRUCTION_CULTURES, ALL_CULTURES.len());
        assert_eq!(CONSTRUCTION_WEALTHS, WealthTier::ALL.len());
        assert_eq!(CONSTRUCTION_STAGE_FRAMES, 2160);
        assert_eq!(
            CONSTRUCTION_SHEET_FRAMES,
            CONSTRUCTION_SHEET_COLS * CONSTRUCTION_SHEET_ROWS
        );
        assert_eq!(CONSTRUCTION_SHEET_FRAMES, 2208);
        assert!(CONSTRUCTION_STAGE_FRAMES <= CONSTRUCTION_SHEET_FRAMES);
        assert!(
            CONSTRUCTION_SHEET_FRAMES - CONSTRUCTION_STAGE_FRAMES >= 48,
            "stage sheet lost its 48-cell headroom"
        );

        // Stage art must not consume a single cell of the finished-building
        // sheet: the existing 84-cell headroom stays intact.
        assert_eq!(BUILDING_VARIANT_FRAMES, 1056);
        assert_eq!(BUILDING_VARIANT_FRAMES + BUILDING_OVERLAY_FRAMES, 1068);
        assert!(BUILDING_SHEET_FRAMES - (BUILDING_VARIANT_FRAMES + BUILDING_OVERLAY_FRAMES) >= 64);

        // Every kind has its own construction index. Unlike the finished
        // building sheet, Barn must not alias FarmPlot.
        let mut kind_indexes = [None; CONSTRUCTION_KINDS];
        for &kind in &ALL_CONSTRUCTION_KINDS {
            let idx = construction_kind_index(kind);
            assert!(idx < CONSTRUCTION_KINDS);
            assert!(kind_indexes[idx].is_none(), "kind index {idx} aliases");
            kind_indexes[idx] = Some(kind);
        }
        assert_eq!(kind_indexes.iter().flatten().count(), CONSTRUCTION_KINDS);

        let mut seen = vec![false; CONSTRUCTION_SHEET_FRAMES];
        for stage in [
            BuildingStage::Plot,
            BuildingStage::Foundation,
            BuildingStage::Frame,
            BuildingStage::Walls,
            BuildingStage::Roof,
        ] {
            for &kind in &ALL_CONSTRUCTION_KINDS {
                for &family in &ConstructionFamily::ALL {
                    for &cult in &ALL_CULTURES {
                        for &wealth in &WealthTier::ALL {
                            let idx = construction_frame_index(stage, kind, family, cult, wealth);
                            assert!(idx < CONSTRUCTION_SHEET_FRAMES);
                            assert!(!seen[idx], "duplicate construction frame index {idx}");
                            seen[idx] = true;
                        }
                    }
                }
            }
        }
        assert_eq!(
            seen.iter().filter(|v| **v).count(),
            CONSTRUCTION_STAGE_FRAMES
        );
        // Stable layout: stage -> kind -> family -> culture -> wealth.
        assert_eq!(
            construction_frame_index(
                BuildingStage::Plot,
                BuildingKind::Hearth,
                ConstructionFamily::Wood,
                ALL_CULTURES[0],
                WealthTier::Humble,
            ),
            0
        );
        assert_eq!(
            construction_frame_index(
                BuildingStage::Roof,
                BuildingKind::Launchpad,
                ConstructionFamily::Steel,
                ALL_CULTURES[3],
                WealthTier::Wealthy,
            ),
            CONSTRUCTION_STAGE_FRAMES - 1
        );
        // All eight material families still map into one of three structural
        // families, so no API caller can address an empty cell.
        for &material in &BuildingMaterial::ALL {
            let family = ConstructionFamily::from_material(material);
            assert!(family.index() < CONSTRUCTION_FAMILIES);
        }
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
        for &kind in &ALL_CONSTRUCTION_KINDS {
            for &family in &ConstructionFamily::ALL {
                for &cult in &ALL_CULTURES {
                    for &wealth in &WealthTier::ALL {
                        let canvases: Vec<PixelCanvas> = stages
                            .iter()
                            .map(|&stage| {
                                make_construction_stage(stage, kind, family, cult, wealth, [0; 4])
                            })
                            .collect();
                        for (stage, c) in stages.iter().zip(canvases.iter()) {
                            let (opaque, bbox, colors, _, _) = sprite_stats(c);
                            assert!(
                                opaque > 60,
                                "{kind:?}/{stage:?}/{family:?}/{cult:?}/{wealth:?} is nearly empty: {opaque} px"
                            );
                            assert!(
                                colors >= 5,
                                "{kind:?}/{stage:?}/{family:?}/{cult:?}/{wealth:?} is flat: {colors} colours"
                            );
                            // Keep the frame inside the 32x32 cell and on the
                            // same bottom baseline as the finished building art.
                            assert!(
                                bbox[2] <= 27 && bbox[3] <= 27,
                                "{kind:?}/{stage:?} overflows its cell: {bbox:?}"
                            );
                            assert!(
                                bbox[3] >= 20,
                                "{kind:?}/{stage:?} floats above the footprint"
                            );
                        }
                        for i in 0..canvases.len() - 1 {
                            let diff = canvas_diff(&canvases[i], &canvases[i + 1]);
                            assert!(
                                diff > 200,
                                "{:?} -> {:?} barely changes at {kind:?}/{family:?}/{cult:?}/{wealth:?}: {diff}",
                                stages[i],
                                stages[i + 1]
                            );
                        }
                    }
                }
            }
        }

        // Each kind has a visibly different construction silhouette. The
        // finished sheet may share FarmPlot/Barn art; construction must not.
        for &stage in &stages {
            for &family in &ConstructionFamily::ALL {
                for &cult in &ALL_CULTURES {
                    for &wealth in &WealthTier::ALL {
                        let frames: Vec<PixelCanvas> = ALL_CONSTRUCTION_KINDS
                            .iter()
                            .map(|&kind| {
                                make_construction_stage(stage, kind, family, cult, wealth, [0; 4])
                            })
                            .collect();
                        for i in 0..frames.len() {
                            for j in (i + 1)..frames.len() {
                                let diff = canvas_diff(&frames[i], &frames[j]);
                                assert!(
                                    diff > 100,
                                    "{:?} and {:?} collapse at {stage:?}/{family:?}/{cult:?}/{wealth:?}: {diff}",
                                    ALL_CONSTRUCTION_KINDS[i],
                                    ALL_CONSTRUCTION_KINDS[j]
                                );
                            }
                        }
                    }
                }
            }
        }

        // Material families change the footing, skeleton, cladding and roof.
        for &stage in &stages {
            for &kind in &ALL_CONSTRUCTION_KINDS {
                for &cult in &ALL_CULTURES {
                    for &wealth in &WealthTier::ALL {
                        let wood = make_construction_stage(
                            stage,
                            kind,
                            ConstructionFamily::Wood,
                            cult,
                            wealth,
                            [0; 4],
                        );
                        let masonry = make_construction_stage(
                            stage,
                            kind,
                            ConstructionFamily::Masonry,
                            cult,
                            wealth,
                            [0; 4],
                        );
                        let steel = make_construction_stage(
                            stage,
                            kind,
                            ConstructionFamily::Steel,
                            cult,
                            wealth,
                            [0; 4],
                        );
                        assert!(
                            canvas_diff(&wood, &masonry) > 80,
                            "{kind:?}/{stage:?} wood and masonry tie at {cult:?}/{wealth:?}"
                        );
                        assert!(
                            canvas_diff(&masonry, &steel) > 80,
                            "{kind:?}/{stage:?} masonry and steel tie at {cult:?}/{wealth:?}"
                        );
                    }
                }
            }
        }

        // Wealth trim is visible exactly where the budget pays for it:
        // Frame, Walls and Roof.
        for &stage in &[
            BuildingStage::Frame,
            BuildingStage::Walls,
            BuildingStage::Roof,
        ] {
            for &kind in &ALL_CONSTRUCTION_KINDS {
                for &family in &ConstructionFamily::ALL {
                    for &cult in &ALL_CULTURES {
                        let humble = make_construction_stage(
                            stage,
                            kind,
                            family,
                            cult,
                            WealthTier::Humble,
                            [0; 4],
                        );
                        let comfortable = make_construction_stage(
                            stage,
                            kind,
                            family,
                            cult,
                            WealthTier::Comfortable,
                            [0; 4],
                        );
                        let wealthy = make_construction_stage(
                            stage,
                            kind,
                            family,
                            cult,
                            WealthTier::Wealthy,
                            [0; 4],
                        );
                        assert!(
                            canvas_diff(&humble, &comfortable) > 15,
                            "{kind:?}/{stage:?}/{family:?} humble and comfortable tie"
                        );
                        assert!(
                            canvas_diff(&comfortable, &wealthy) > 15,
                            "{kind:?}/{stage:?}/{family:?} comfortable and wealthy tie"
                        );
                    }
                }
            }
        }

        // The roof stage must still read as unfinished next to the finished
        // building frame it hands over to.
        for &family in &ConstructionFamily::ALL {
            let material = family.stage_material();
            let finished = make_building_variant(
                BuildingKind::House,
                material,
                ALL_CULTURES[1],
                WealthTier::Comfortable,
                [0; 4],
            );
            let roof = make_construction_stage(
                BuildingStage::Roof,
                BuildingKind::House,
                family,
                ALL_CULTURES[1],
                WealthTier::Comfortable,
                [0; 4],
            );
            let diff = canvas_diff(&roof, &finished);
            assert!(
                diff > 200,
                "Roof and Complete collapse at {family:?}: {diff}"
            );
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

    #[test]
    fn authored_back_side_and_pose_art_is_not_a_front_recolour() {
        let outline = [18, 16, 22, 255];
        let front = make_humanoid_body_layer(
            2,
            CultureStyle::Timberland,
            CitizenRole::Builder,
            WealthTier::Comfortable,
            0,
            outline,
        );
        let back = make_humanoid_back_body_layer(
            2,
            CultureStyle::Timberland,
            CitizenRole::Builder,
            WealthTier::Comfortable,
            0,
            outline,
        );
        let side = make_humanoid_side_body_layer(
            2,
            CultureStyle::Timberland,
            CitizenRole::Builder,
            WealthTier::Comfortable,
            0,
            outline,
        );
        assert!(canvas_diff(&front, &back) > 120, "back body is a front clone");
        assert!(canvas_diff(&front, &side) > 160, "side body is a front clone");
        assert!(canvas_diff(&back, &side) > 160, "back and side share a body");
        assert!(back.opaque_count() > 60);
        assert!(side.opaque_count() > 60);

        let front_head = make_humanoid_head_layer(0, outline);
        let back_head = make_humanoid_back_head_layer(0, outline);
        let side_head = make_humanoid_side_head_layer(0, outline);
        assert!(canvas_diff(&front_head, &back_head) > 20, "back skull has a face");
        assert!(canvas_diff(&front_head, &side_head) > 30, "side skull has no nose");
        assert!(back_head.opaque_count() > 20);
        assert!(side_head.opaque_count() > 20);
        // The front eye is a dark pixel; the back of the same skull is skin.
        let eye = |c: &PixelCanvas| c.data[((4 * 16) + 6) * 4];
        assert!(eye(&front_head) < 80, "front eye missing from the test fixture");
        assert!(eye(&back_head) > 180, "back skull still has a face pixel");

        for style in 0..HUMAN_HAIR_FRAMES {
            assert!(make_humanoid_back_hair_layer(style).opaque_count() > 8);
            assert!(make_humanoid_side_hair_layer(style).opaque_count() > 6);
        }
        for tier in 0..4 {
            for role in [
                CitizenRole::Forager,
                CitizenRole::Builder,
                CitizenRole::Scholar,
                CitizenRole::Healer,
            ] {
                for has_tool in [false, true] {
                    for frame in 0..HUMAN_WALK_FRAMES {
                        assert!(
                            make_humanoid_side_tool_layer(tier, role, has_tool, frame, outline)
                                .opaque_count()
                                > 3
                        );
                    }
                }
            }
        }
        assert!(make_humanoid_carry_prop_layer(outline).opaque_count() > 12);
    }

    #[test]
    fn view_sheet_cells_are_filled_padded_and_the_tail_is_empty() {
        let outline = [18, 16, 22, 255];
        let (data, width, _height) = build_humanoid_view_data(outline);
        for index in 0..HUMAN_VIEW_USED_FRAMES {
            let bbox = sheet_cell_bbox(&data, width, index, HUMAN_CELL_W, HUMAN_CELL_H)
                .unwrap_or_else(|| panic!("view cell {index} is empty"));
            assert!(bbox[0] >= 1, "view cell {index} touches the left edge");
            assert!(bbox[1] >= 1, "view cell {index} touches the top edge");
            assert!(
                bbox[2] + 1 < HUMAN_CELL_W,
                "view cell {index} touches the right edge"
            );
            assert!(
                bbox[3] + 1 < HUMAN_CELL_H,
                "view cell {index} touches the bottom edge"
            );
        }
        for index in HUMAN_VIEW_USED_FRAMES..HUMAN_VIEW_SHEET_FRAMES {
            assert!(
                sheet_cell_bbox(&data, width, index, HUMAN_CELL_W, HUMAN_CELL_H).is_none(),
                "unused view cell {index} contains art"
            );
        }
    }

    #[test]
    fn every_view_and_pose_keeps_the_feet_on_the_same_ground_row() {
        let outline = [18, 16, 22, 255];
        let ground_row = 21usize;
        let mut frame_cells: std::collections::HashSet<Vec<u8>> =
            std::collections::HashSet::new();
        let mut pose_cells: std::collections::HashSet<Vec<u8>> =
            std::collections::HashSet::new();
        for tier in 0..4 {
            for (ri, role) in [
                CitizenRole::Forager,
                CitizenRole::Builder,
                CitizenRole::Scholar,
                CitizenRole::Healer,
            ]
            .into_iter()
            .enumerate()
            {
                let cult = ALL_CULTURES[(tier + ri) % ALL_CULTURES.len()];
                let wealth = WealthTier::ALL[(tier + ri) % WealthTier::ALL.len()];
                for frame in 0..HUMAN_WALK_FRAMES {
                    for canvas in [
                        make_humanoid_back_body_layer(
                            tier, cult, role, wealth, frame, outline,
                        ),
                        make_humanoid_side_body_layer(
                            tier, cult, role, wealth, frame, outline,
                        ),
                    ] {
                        let (_, _, _, max_y) =
                            canvas.content_bounds().expect("empty walk view");
                        assert_eq!(
                            max_y, ground_row,
                            "{tier}/{role:?}/{frame} left the ground row"
                        );
                        frame_cells.insert(canvas.data);
                    }
                }
                for pose in FrontPose::ALL {
                    let canvas = make_humanoid_pose_body_layer(
                        tier, cult, role, wealth, pose, outline,
                    );
                    let (_, _, _, max_y) =
                        canvas.content_bounds().expect("empty front pose");
                    assert_eq!(
                        max_y, ground_row,
                        "{tier}/{role:?}/{pose:?} left the ground row"
                    );
                    assert!(
                        canvas.opaque_count() > 60,
                        "{tier}/{role:?}/{pose:?} lost its silhouette"
                    );
                    assert!(pose_cells.insert(canvas.data), "{pose:?} is a duplicate");
                }
                // The authored poses are distinct from the walk contact too.
                let walk = make_humanoid_body_layer(tier, cult, role, wealth, 0, outline);
                for pose in [FrontPose::IdleA, FrontPose::CarryA, FrontPose::WorkUp] {
                    let posed =
                        make_humanoid_pose_body_layer(tier, cult, role, wealth, pose, outline);
                    assert!(
                        canvas_diff(&walk, &posed) > 30,
                        "{pose:?} matches the walk body"
                    );
                }
            }
        }
        assert_eq!(frame_cells.len(), 4 * 4 * 4 * 2, "view frames are reused");
        assert_eq!(pose_cells.len(), 4 * 4 * HUMAN_FRONT_POSES);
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
                        for frame in 0..HUMAN_WALK_FRAMES {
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
                    for frame in 0..HUMAN_WALK_FRAMES {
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
                        for frame in 0..HUMAN_WALK_FRAMES {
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
        assert!(checked >= 4 * 4 * 4 * 3 * HUMAN_WALK_FRAMES * HUMAN_HEAD_FRAMES);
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
    fn remnant_budget_and_mapping() {
        assert_eq!(RUIN_DECAY_LEVELS, 3);
        assert_eq!(RUIN_CAUSES, 4);
        assert_eq!(RUIN_CULTURE_TONES, 2);
        assert_eq!(RUIN_FRAMES, 11 * 8 * 2 * 4 * 3);
        assert_eq!(RUIN_FRAMES, 2112);
        assert_eq!(REMNANT_BASE, RUIN_FRAMES);
        assert_eq!(REMNANT_FRAMES, 13);
        assert!(REMNANT_BASE + REMNANT_FRAMES <= REMNANT_SHEET_FRAMES);
        assert_eq!(REMNANT_SHEET_FRAMES, 32 * 67);
        assert!(
            REMNANT_SHEET_FRAMES - (REMNANT_BASE + REMNANT_FRAMES) >= 16,
            "remnants sheet lost its spare cells"
        );
        // The new art must not steal a single cell from the finished-building
        // or humanoid sheets.
        assert_eq!(BUILDING_VARIANT_FRAMES, 1056);
        assert_eq!(HUMAN_SHEET_FRAMES, 966);

        // Every ruin combo owns a unique cell and the decay levels of one
        // combo sit side by side.
        let mut seen = vec![false; RUIN_FRAMES];
        for &kind in &ALL_BUILDING_KINDS {
            for &material in &BuildingMaterial::ALL {
                for tone in 0..RUIN_CULTURE_TONES {
                    let cult = ruin_tone_culture(tone);
                    for &cause in &RuinCause::ALL {
                        for decay in 0..RUIN_DECAY_LEVELS as u8 {
                            let idx = ruin_frame_index(kind, material, cult, decay, cause);
                            assert!(idx < RUIN_FRAMES);
                            assert!(!seen[idx], "duplicate ruin frame index {idx}");
                            seen[idx] = true;
                        }
                        let first = ruin_frame_index(kind, material, cult, 0, cause);
                        let second = ruin_frame_index(kind, material, cult, 1, cause);
                        let third = ruin_frame_index(kind, material, cult, 2, cause);
                        assert_eq!(second, first + 1);
                        assert_eq!(third, first + 2);
                    }
                }
            }
        }
        assert_eq!(seen.iter().filter(|v| **v).count(), RUIN_FRAMES);
        // Warm and cool cultures pair into the same tone cell.
        assert_eq!(
            ruin_frame_index(
                BuildingKind::House,
                BuildingMaterial::Timber,
                CultureStyle::Timberland,
                0,
                RuinCause::Fire
            ),
            ruin_frame_index(
                BuildingKind::House,
                BuildingMaterial::Timber,
                CultureStyle::Sunstone,
                0,
                RuinCause::Fire
            )
        );
        assert_ne!(
            ruin_frame_index(
                BuildingKind::House,
                BuildingMaterial::Timber,
                CultureStyle::Timberland,
                0,
                RuinCause::Fire
            ),
            ruin_frame_index(
                BuildingKind::House,
                BuildingMaterial::Timber,
                CultureStyle::Verdant,
                0,
                RuinCause::Fire
            )
        );

        for (i, &rem) in RemnantSprite::ALL.iter().enumerate() {
            assert_eq!(remnant_frame_index(rem), REMNANT_BASE + i);
            assert!(remnant_frame_index(rem) < REMNANT_SHEET_FRAMES);
        }
    }

    #[test]
    fn ruin_art_is_readable_padded_and_decays() {
        for &kind in &ALL_BUILDING_KINDS {
            for &material in &BuildingMaterial::ALL {
                for &cult in &ALL_CULTURES {
                    for &cause in &RuinCause::ALL {
                        let canvases: Vec<PixelCanvas> = (0..RUIN_DECAY_LEVELS as u8)
                            .map(|decay| make_ruin(kind, material, cult, decay, cause, [0; 4]))
                            .collect();
                        for (decay, c) in canvases.iter().enumerate() {
                            let (opaque, bbox, colors, _, _) = sprite_stats(c);
                            assert!(
                                opaque > 70,
                                "{kind:?}/{material:?}/{cult:?}/{cause:?} decay {decay} is nearly empty: {opaque} px"
                            );
                            assert!(
                                colors >= 5,
                                "{kind:?}/{material:?}/{cause:?} decay {decay} is flat: {colors} colours"
                            );
                            // 28 x 28 art is blitted at +2 px into a 32 x 32
                            // cell, so a padded frame never touches x/y 0 or 27.
                            assert!(
                                bbox[0] >= 2 && bbox[1] >= 1 && bbox[2] <= 27 && bbox[3] <= 27,
                                "{kind:?}/{material:?} decay {decay} is not padded: {bbox:?}"
                            );
                            assert!(
                                bbox[3] >= 20,
                                "{kind:?}/{material:?} decay {decay} floats above its footprint"
                            );
                        }
                        for i in 0..canvases.len() - 1 {
                            let diff = canvas_diff(&canvases[i], &canvases[i + 1]);
                            assert!(
                                diff > 120,
                                "{kind:?}/{material:?}/{cause:?} decay {i}->{} barely changes: {diff}",
                                i + 1
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ruin_materials_causes_and_kinds_differ() {
        let base = make_ruin(
            BuildingKind::House,
            BuildingMaterial::Timber,
            CultureStyle::Timberland,
            1,
            RuinCause::Abandoned,
            [0; 4],
        );
        let charred = make_ruin(
            BuildingKind::House,
            BuildingMaterial::Timber,
            CultureStyle::Timberland,
            1,
            RuinCause::Fire,
            [0; 4],
        );
        let ash = make_ruin(
            BuildingKind::House,
            BuildingMaterial::Timber,
            CultureStyle::Timberland,
            1,
            RuinCause::Plague,
            [0; 4],
        );
        let smashed = make_ruin(
            BuildingKind::House,
            BuildingMaterial::Timber,
            CultureStyle::Timberland,
            1,
            RuinCause::War,
            [0; 4],
        );
        assert!(canvas_diff(&base, &charred) > 60);
        assert!(canvas_diff(&base, &ash) > 60);
        assert!(canvas_diff(&charred, &ash) > 60);
        assert!(canvas_diff(&base, &smashed) > 40);

        let steel = make_ruin(
            BuildingKind::House,
            BuildingMaterial::SteelGlass,
            CultureStyle::Timberland,
            1,
            RuinCause::Abandoned,
            [0; 4],
        );
        assert!(
            canvas_diff(&base, &steel) > 200,
            "timber and steel ruins collapse"
        );

        let hearth = make_ruin(
            BuildingKind::Hearth,
            BuildingMaterial::Stone,
            CultureStyle::Timberland,
            1,
            RuinCause::Abandoned,
            [0; 4],
        );
        let house = make_ruin(
            BuildingKind::House,
            BuildingMaterial::Stone,
            CultureStyle::Timberland,
            1,
            RuinCause::Abandoned,
            [0; 4],
        );
        assert!(
            canvas_diff(&hearth, &house) > 80,
            "hearth and house ruins collapse"
        );
    }

    #[test]
    fn remnant_sprites_are_nonempty_padded_and_distinct() {
        let mut signatures = std::collections::HashSet::new();
        for &rem in &RemnantSprite::ALL {
            let canvas = make_remnant(rem, [0; 4]);
            let (opaque, bbox, colors, _, _) = sprite_stats(&canvas);
            assert!(opaque > 45, "{rem:?} produced an empty remnant");
            assert!(colors >= 3, "{rem:?} is too flat: {colors} colours");
            assert!(
                bbox[0] >= 2 && bbox[1] >= 1 && bbox[2] <= 27 && bbox[3] <= 27,
                "{rem:?} is not padded: {bbox:?}"
            );
            assert!(bbox[3] >= 20, "{rem:?} floats above the ground line");
            assert!(
                bbox[2] - bbox[0] >= 5 && bbox[3] - bbox[1] >= 5,
                "{rem:?} is too small to read: {bbox:?}"
            );
            signatures.insert(canvas.data.clone());
        }
        assert_eq!(
            signatures.len(),
            RemnantSprite::ALL.len(),
            "two remnants share identical pixels"
        );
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
            atlas.humanoid_views.capacity(),
            HUMAN_VIEW_SHEET_FRAMES
        );
        for frame in [
            atlas.humanoid_back_body(
                TechEra::Metallurgy,
                CultureStyle::Verdant,
                CitizenRole::Healer,
                WealthTier::Comfortable,
                2,
            ),
            atlas.humanoid_side_body(
                TechEra::Metallurgy,
                CultureStyle::Verdant,
                CitizenRole::Healer,
                WealthTier::Comfortable,
                1,
            ),
            atlas.humanoid_front_pose(
                TechEra::Metallurgy,
                CultureStyle::Verdant,
                CitizenRole::Healer,
                WealthTier::Comfortable,
                FrontPose::Cradle,
            ),
            atlas.humanoid_side_head(4),
            atlas.humanoid_back_hair(7),
            atlas.humanoid_carry_prop(),
        ] {
            assert!(frame.uv.width() > 0.0 && frame.uv.height() > 0.0);
            assert!(frame.uv.min.x.is_finite() && frame.uv.max.y.is_finite());
            assert!(frame.uv.min.x >= 0.0 && frame.uv.max.x <= 1.0);
            assert!(frame.uv.min.y >= 0.0 && frame.uv.max.y <= 1.0);
        }
        assert_eq!(
            atlas.ground_details.capacity(),
            DETAIL_SHEET_COLS * DETAIL_SHEET_ROWS
        );
        assert_eq!(atlas.fire.capacity(), FIRE_SHEET_FRAMES);
        // The combustion sheet is self-contained: all fire art must sample it,
        // and a small flame wraps its eight-frame loop.
        let flame0 = atlas.flame_frame(FlameSize::Small, 0);
        let flame1 = atlas.flame_frame(FlameSize::Small, 1);
        let flame_wrapped = atlas.flame_frame(FlameSize::Small, FLAME_SMALL_FRAMES + 1);
        assert!(std::ptr::eq(flame0.texture, &atlas.fire.texture));
        assert_ne!(flame0.uv, flame1.uv);
        assert_eq!(flame_wrapped.uv, flame1.uv);
        for frame in [atlas.crown_fire_frame(0), atlas.ground_fire_frame(0)] {
            assert!(std::ptr::eq(frame.texture, &atlas.fire.texture));
        }
        for frame in [
            atlas.ember_frame(0),
            atlas.smoke_frame(0),
            atlas.ember_bed_frame(0),
        ] {
            assert!(std::ptr::eq(frame.texture, &atlas.fire.texture));
        }
        let scar = atlas.char_overlay(200).expect("deep char overlay missing");
        assert!(std::ptr::eq(scar.texture, &atlas.fire.texture));
        assert!(atlas.char_overlay(0).is_none());
        assert_eq!(atlas.remnants.capacity(), REMNANT_SHEET_FRAMES);
        assert_eq!(atlas.remnants.cell_w, BUILDING_CELL);
        assert_eq!(atlas.remnants.cell_h, BUILDING_CELL);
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

        // Ruins and remnants live in their own sheet and return real cells.
        let ruin = atlas.ruin_frame(
            BuildingKind::House,
            BuildingMaterial::Timber,
            CultureStyle::Sunstone,
            2,
            RuinCause::Fire,
        );
        assert!(std::ptr::eq(ruin.texture, &atlas.remnants.texture));
        assert!(ruin.uv.min.x >= 0.0 && ruin.uv.max.x <= 1.0);
        assert!(ruin.uv.min.y >= 0.0 && ruin.uv.max.y <= 1.0);
        assert!(ruin.uv.width() > 0.0 && ruin.uv.height() > 0.0);
        let ruin_other = atlas.ruin_frame(
            BuildingKind::House,
            BuildingMaterial::Timber,
            CultureStyle::Verdant,
            2,
            RuinCause::Plague,
        );
        assert_ne!(ruin.uv, ruin_other.uv);
        let grave = atlas.remnant_frame(RemnantSprite::GraveSingle);
        assert!(std::ptr::eq(grave.texture, &atlas.remnants.texture));
        assert!(grave.uv.width() > 0.0 && grave.uv.height() > 0.0);
        let banner = atlas.remnant_frame(RemnantSprite::PlagueBanner);
        assert_ne!(grave.uv, banner.uv);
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

        // Focused industrial/farm matrix: every material family across, kind Ãƒâ€”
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
                let c =
                    make_building_variant(kind, material, CultureStyle::Timberland, wealth, [0; 4]);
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

        // Authored view/pose preview: front walk, back walk, side walk and the
        // eight poses composed with the matching skull and hair.
        let vscale = 4;
        let vcell_w = 20 * vscale;
        let vcell_h = 24 * vscale;
        let vcols = 8;
        let vrows = 3;
        let vw = vcols * vcell_w;
        let vh = vrows * vcell_h;
        let mut vbuf = vec![24u8; vw * vh * 3];
        let v_tier = 1;
        let v_cult = CultureStyle::Verdant;
        let v_role = CitizenRole::Forager;
        let v_wealth = WealthTier::Comfortable;
        let skin = [214, 168, 132];
        let hair_col = [70, 44, 28];
        macro_rules! place {
            ($col:expr, $row:expr, $canvas:expr, $tint:expr) => {
                blit_canvas(
                    &mut vbuf,
                    vw,
                    vh,
                    ($col * vcell_w + 2 * vscale) as i32,
                    ($row * vcell_h + 1 * vscale) as i32,
                    $canvas,
                    $tint,
                    vscale,
                )
            };
        }
        for frame in 0..HUMAN_WALK_FRAMES {
            let body = make_humanoid_body_layer(
                v_tier, v_cult, v_role, v_wealth, frame, [0; 4],
            );
            place!(frame, 0, &body, [255; 3]);
            let head = make_humanoid_head_layer(0, [0; 4]);
            place!(frame, 0, &head, skin);
            let hair = make_humanoid_hair_layer(1);
            place!(frame, 0, &hair, hair_col);
            let tool = make_humanoid_tool_layer(v_tier, v_role, true, frame, [0; 4]);
            place!(frame, 0, &tool, [255; 3]);

            let back = make_humanoid_back_body_layer(
                v_tier, v_cult, v_role, v_wealth, frame, [0; 4],
            );
            place!(4 + frame, 0, &back, [255; 3]);
            let back_head = make_humanoid_back_head_layer(0, [0; 4]);
            place!(4 + frame, 0, &back_head, skin);
            let back_hair = make_humanoid_back_hair_layer(1);
            place!(4 + frame, 0, &back_hair, hair_col);
            place!(4 + frame, 0, &tool, [255; 3]);

            let side = make_humanoid_side_body_layer(
                v_tier, v_cult, v_role, v_wealth, frame, [0; 4],
            );
            place!(frame, 1, &side, [255; 3]);
            let side_head = make_humanoid_side_head_layer(0, [0; 4]);
            place!(frame, 1, &side_head, skin);
            let side_hair = make_humanoid_side_hair_layer(1);
            place!(frame, 1, &side_hair, hair_col);
            let side_tool = make_humanoid_side_tool_layer(v_tier, v_role, true, frame, [0; 4]);
            place!(frame, 1, &side_tool, [255; 3]);
        }
        for (i, pose) in [
            FrontPose::CarryA,
            FrontPose::WorkUp,
            FrontPose::WorkDown,
            FrontPose::Cradle,
        ]
        .into_iter()
        .enumerate()
        {
            let body = make_humanoid_pose_body_layer(
                v_tier, v_cult, v_role, v_wealth, pose, [0; 4],
            );
            place!(4 + i, 1, &body, [255; 3]);
            let head = make_humanoid_head_layer(0, [0; 4]);
            place!(4 + i, 1, &head, skin);
            let hair = make_humanoid_hair_layer(1);
            place!(4 + i, 1, &hair, hair_col);
        }
        for (i, pose) in [
            FrontPose::Slump,
            FrontPose::IdleA,
            FrontPose::IdleB,
            FrontPose::CarryB,
        ]
        .into_iter()
        .enumerate()
        {
            let body = make_humanoid_pose_body_layer(
                v_tier, v_cult, v_role, v_wealth, pose, [0; 4],
            );
            place!(i, 2, &body, [255; 3]);
            let head_y = if pose == FrontPose::Slump { 4 } else { 0 };
            let head = make_humanoid_head_layer(0, [0; 4]);
            let hair = make_humanoid_hair_layer(1);
            blit_canvas(
                &mut vbuf,
                vw,
                vh,
                (i * vcell_w + 2 * vscale) as i32,
                ((2 * vcell_h) as i32) + (1 + head_y) * vscale as i32,
                &head,
                skin,
                vscale,
            );
            blit_canvas(
                &mut vbuf,
                vw,
                vh,
                (i * vcell_w + 2 * vscale) as i32,
                ((2 * vcell_h) as i32) + (1 + head_y) * vscale as i32,
                &hair,
                hair_col,
                vscale,
            );
        }
        for i in 0..4 {
            let back_head = make_humanoid_back_head_layer(i, [0; 4]);
            place!(4 + i, 2, &back_head, skin);
            let back_hair = make_humanoid_back_hair_layer(i);
            place!(4 + i, 2, &back_hair, hair_col);
        }
        let vpath = std::env::temp_dir().join("genesis_humanoid_views_preview.ppm");
        write_ppm(&vpath, vw, vh, &vbuf);
        println!("wrote {}", vpath.display());

        // Per-kind construction matrix: Plot..Roof across, every building kind
        // down, with the finished frame in the last column for a side-by-side
        // hand-off check. This preview is for eyeballing silhouettes, not a
        // budget witness (the budget test covers all 2160 cells).
        let cscale = 5;
        let ccell = 32 * cscale;
        let ccols = 6;
        let cw = ccols * ccell;
        let ch = ALL_CONSTRUCTION_KINDS.len() * ccell;
        let mut cbuf = vec![26u8; cw * ch * 3];
        let family = ConstructionFamily::Masonry;
        for (ki, &kind) in ALL_CONSTRUCTION_KINDS.iter().enumerate() {
            for (si, stage) in BuildingStage::ALL.iter().enumerate() {
                let canvas = if *stage == BuildingStage::Complete {
                    make_building_variant(
                        kind,
                        family.stage_material(),
                        CultureStyle::Sunstone,
                        WealthTier::Comfortable,
                        [0; 4],
                    )
                } else {
                    make_construction_stage(
                        *stage,
                        kind,
                        family,
                        CultureStyle::Sunstone,
                        WealthTier::Comfortable,
                        [0; 4],
                    )
                };
                blit_canvas(
                    &mut cbuf,
                    cw,
                    ch,
                    (si * ccell + 6) as i32,
                    (ki * ccell + 6) as i32,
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
