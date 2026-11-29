# Dependencies of the humanoid excerpt

`source.rs` is a non-compiling excerpt. This file lists everything it references
so an external coding AI can reason about the real module without guessing, and
so a patch does not accidentally duplicate or rename a helper.

Paths are relative to the repository root. Line numbers are from the handoff
base commit `8e7c539` and may drift.

## 1. Imports already present in `src/ui/pixel_sprites.rs`

```rust
use crate::sim::civilization::{BuildingKind, CitizenRole, CultureStyle, TechEra};
use crate::sim::fauna::Species;
use crate::ui::outfit_variants::{
    AgeStage, ClimateBand, DisasterOverlay, OutfitVariant, Season, AGE_VARIANT_FRAMES,
    DISASTER_VARIANT_FRAMES, GARMENT_VARIANT_FRAMES,
};
use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};
```

The excerpt needs `CitizenRole`, `CultureStyle`, `TechEra`, `AgeStage`,
`ClimateBand`, `Season`, `DisasterOverlay` and the three frame-count constants.
`OutfitVariant` and `Species` are used by callers outside the excerpt.

## 2. `PixelCanvas` - `src/ui/pixel_sprites.rs` (top of file)

```rust
pub struct PixelCanvas {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>, // RGBA8, row-major, w * h * 4
}

impl PixelCanvas {
    pub fn new(w: usize, h: usize) -> Self;
    pub fn set(&mut self, x: i32, y: i32, c: [u8; 4]);              // clipped
    pub fn fill_rect(&mut self, x: i32, y: i32, rw: i32, rh: i32, c: [u8; 4]);
    pub fn blend(&mut self, x: i32, y: i32, c: [u8; 4]);            // source-over
    pub fn opaque_count(&self) -> usize;
    pub fn hline(&mut self, x0: i32, x1: i32, y: i32, c: [u8; 4]);
    pub fn content_bounds(&self) -> Option<(usize, usize, usize, usize)>;
    pub fn center_content(&mut self) -> Option<(usize, usize, usize, usize)>;
    pub fn fill_circle(&mut self, cx: i32, cy: i32, r: i32, c: [u8; 4]);
    pub fn apply_outline(&mut self, outline_col: [u8; 4]);
    pub fn to_texture(&self, ctx: &egui::Context, name: &str) -> TextureHandle;
}
```

Notes:

* `set` silently drops out-of-bounds writes. Do not depend on clipping to hide
  geometry bugs; the padding tests will still fail if content touches an edge.
* `apply_outline` clones the buffer and adds a 1 px outline to every transparent
  pixel with a 4-neighbour whose alpha > 0. It never replaces existing content.
* `center_content` uses signed offsets and is idempotent. Packed layers do not
  call it; only `make_humanoid_sprite` does.

## 3. Palette math - `src/ui/pixel_sprites.rs` (~line 3444)

```rust
#[inline] fn rgba(r: u8, g: u8, b: u8) -> [u8; 4];       // alpha 255
#[inline] fn shade(c: [u8; 4], f: f32) -> [u8; 4];       // per-channel * f, clamp
#[inline] fn mix(a: [u8; 4], b: [u8; 4], t: f32) -> [u8; 4]; // linear, alpha lerp
```

`shade` returns the original alpha. `mix` clamps `t` to `0..=1`. Both truncate
toward zero via `as u8`; reproduce that if you compute a colour offline.

Also in the same region:

```rust
fn draw_line(c: &mut PixelCanvas, x0: i32, y0: i32, x1: i32, y1: i32, col: [u8; 4]);
fn blit_cell(dst: &mut [u8], sheet_w: usize, sheet_h: usize, index: usize,
             cell_w: usize, cell_h: usize, src: &PixelCanvas);
pub(crate) fn packed_frame_uv(cols: usize, rows: usize, cell_w: usize, cell_h: usize,
                              index: usize) -> egui::Rect;
```

`blit_cell` centres the source in the cell:
`ox = cell_x + (cell_w - src.w) / 2`, same for `oy`. For 16 x 22 into 20 x 24
that is `(2, 1)`.

## 4. Enums

| Type | Path | Variants used |
| --- | --- | --- |
| `TechEra` | `src/sim/tech.rs` | `StoneAndFire, Agriculture, Medicine, Metallurgy, WritingAndSchools, Engineering, Computing, Aerospace` |
| `CultureStyle` | `src/sim/civilization.rs` | `Timberland, Sunstone, Verdant, Highland` |
| `CitizenRole` | `src/sim/civilization.rs` | `Forager, Builder, Scholar, Healer` |
| `WealthTier` | `src/ui/pixel_sprites.rs` | `Humble, Comfortable, Wealthy` (discriminants 0,1,2) |
| `GarmentKind` | `src/ui/pixel_sprites.rs` | `Pelt, Tunic, Apron, Robe, Coat` |
| `AgeStage` | `src/ui/outfit_variants.rs` | `Child, Adult, Elder` |
| `ClimateBand` | `src/ui/outfit_variants.rs` | `Desert, Temperate, Cold, Tropical` |
| `Season` | `src/ui/outfit_variants.rs` | `Spring, Summer, Autumn, Winter` |
| `DisasterOverlay` | `src/ui/outfit_variants.rs` | `Clean, SootAsh, FloodMud, FireScorch, SnowstormGear` |

Exact enum bodies: `full/related_enums.rs`. Do not reorder them.

`TechEra` is re-exported by `src/sim/civilization.rs` (`pub use
crate::sim::tech::TechEra;`), which is why the import line in
`pixel_sprites.rs` reads `use crate::sim::civilization::{..., TechEra};`.

## 5. Constants

From `src/ui/outfit_variants.rs`:

```rust
pub const AGE_VARIANT_FRAMES: usize = 3;
pub const GARMENT_VARIANT_FRAMES: usize = 4 * 4;
pub const DISASTER_VARIANT_FRAMES: usize = 4;
pub const OUTFIT_ATLAS_FRAMES: usize = AGE_VARIANT_FRAMES + GARMENT_VARIANT_FRAMES
                                    + DISASTER_VARIANT_FRAMES; // 23
pub const OUTFIT_ATLAS_FRAME_BUDGET: usize = 32;
```

From `src/ui/pixel_sprites.rs` (the excerpt repeats these verbatim):

```rust
OUTFIT_ERA_TIERS = 4;   OUTFIT_CULTURES = 4;  OUTFIT_ROLES = 4;  OUTFIT_WEALTH_TIERS = 3;
OUTFIT_VARIANTS = 192;  HUMAN_BODY_FRAMES = 384;
HUMAN_HEAD_BASE = 384;  HUMAN_HEAD_FRAMES = 12;
HUMAN_HAIR_BASE = 396;  HUMAN_HAIR_FRAMES = 8;
HUMAN_TOOL_BASE = 404;  HUMAN_TOOL_FRAMES = 64;
HUMAN_HAT_BASE = 468;   HUMAN_HAT_FRAMES = 8;
HUMAN_AGE_BASE = 476;   HUMAN_AGE_FRAMES = 3;
HUMAN_GARMENT_BASE = 479; HUMAN_GARMENT_FRAMES = 16;
HUMAN_DISASTER_BASE = 495; HUMAN_DISASTER_FRAMES = 4;
HUMAN_SHEET_FRAMES = 499;
HUMAN_OUTFIT_TAIL_FRAMES = 23;
HUMAN_CELL_W = 20; HUMAN_CELL_H = 24;
HUMAN_SHEET_COLS = 51; HUMAN_SHEET_ROWS = 16;
```

## 6. `GarmentPalette` and `ClimateBand::palette`

`src/ui/outfit_variants.rs`:

```rust
pub struct GarmentPalette {
    pub primary: [u8; 4],
    pub secondary: [u8; 4],
    pub trim: [u8; 4],
}

impl ClimateBand {
    pub fn palette(self) -> GarmentPalette;
}
```

Values used by `make_humanoid_garment_layer`:

| Climate | primary | secondary | trim |
| --- | --- | --- | --- |
| Desert | `#CEA45C` | `#8E5C36` | `#F6DC9C` |
| Temperate | `#5C8A50` | `#966A42` | `#D6BE70` |
| Cold | `#6888AC` | `#DEE8F4` | `#405C84` |
| Tropical | `#309E82` | `#E2B448` | `#F8F2C4` |

The layer is tinted at draw time by `OutfitVariant::garment_tint`, so the RGB
above is the authored base, not necessarily the final on-screen colour.

## 7. Outfit types

```rust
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
    pub hem: i32,
    pub detail: usize,        // 0..4, from variant_hash(index) & 3
    pub long_sleeve: bool,
    pub cape: bool,
    pub pauldron: bool,
    pub sash: bool,
    pub satchel: bool,
    pub apron: bool,
    pub high_collar: bool,
    pub insignia: Option<[u8; 4]>,
}
```

Producers/consumers:

* `fn outfit_spec(tier, cult, role, wealth) -> OutfitSpec` - the recipe.
* `pub fn select_outfit(era, cult, role, wealth) -> OutfitSpec` - clamps era to
  `era_visual_tier` then calls `outfit_spec`.
* `pub fn outfit_index(era, cult, role, wealth) -> usize` - 0..192.
* `fn clothing_culture_palette(cult) -> ([u8;4], [u8;4], [u8;4])` -
  `(main cloth, accent cloth, skin)`.
* `pub fn variant_hash(seed: u64) -> u32` - stable splitmix-style hash.

`OutfitSpec::descriptor()` builds a human-readable string; tests use it for
distinctness. Do not change its format without updating the test expectation
(which currently only counts distinct descriptors).

## 8. Index helpers

```rust
fn culture_index(cult: CultureStyle) -> usize;                 // enum cast
fn era_visual_tier(era: TechEra) -> usize;                     // 0..=3
fn role_index(role: CitizenRole) -> usize;                     // enum cast
fn humanoid_body_index(tier, cult, role, wealth, frame) -> usize;
fn humanoid_tool_index(tier, role, has_tool, frame) -> usize;
fn humanoid_garment_index(climate, season) -> usize;
fn humanoid_hat_index(era, role, wealth) -> Option<usize>;
```

These are frozen. `humanoid_hat_index` is the only one that returns `None`
(no headwear).

## 9. Atlas builders (call sites, not part of the excerpt)

`src/ui/pixel_sprites.rs`:

* `fn build_humanoid_part_data(outline: [u8; 4]) -> (Vec<u8>, usize, usize)` -
  loops tiers/cultures/roles/wealths/frames, calls every layer generator and
  `blit_cell`s into the 51 x 16 sheet.
* `fn build_humanoid_part_sheet(ctx, outline) -> SpriteSheet` - uploads the
  texture as `packed_humanoid_parts` with NEAREST sampling.
* `SpriteAtlas::humanoid_body/head/hair/tool/hat/age/garment/disaster/outfit_frames`
  - return `SpriteFrame { texture, uv }`.

The outline passed by `SpriteAtlas::new` is `[54, 42, 42, 255]`; buildings use
`[18, 16, 22, 255]`. The canonical handoff outline is `#2A2020`
(`[42, 32, 32, 255]`) - see `spec.md` section 4 before changing it.

## 10. Test helpers

`tests.rs` needs these from the module under test:

```rust
PixelCanvas, make_humanoid_sprite, make_humanoid_body_layer,
make_humanoid_head_layer, make_humanoid_hair_layer, make_humanoid_tool_layer,
make_humanoid_hat_layer, select_outfit, era_visual_tier, outfit_index,
humanoid_body_index, humanoid_hat_index, packed_frame_uv,
OUTFIT_VARIANTS, HUMAN_BODY_FRAMES, HUMAN_SHEET_FRAMES, HUMAN_SHEET_COLS,
HUMAN_SHEET_ROWS, HUMAN_CELL_W, HUMAN_CELL_H, HUMAN_OUTFIT_TAIL_FRAMES,
HUMAN_HEAD_FRAMES, HUMAN_DISASTER_FRAMES, BUILDING_VARIANT_FRAMES,
BUILDING_SHEET_FRAMES, BUILDING_OVERLAY_FRAMES, BUILDING_CELL,
ALL_CULTURES, WealthTier::ALL, DisasterOverlay::ACTIVE,
crate::ui::outfit_variants::OUTFIT_ATLAS_FRAME_BUDGET,
```

If a patch moves or renames any of these, the tests fail and the patch is
rejected.

## 11. Environment

* Windows + PowerShell 5.1/7; no external art tools required.
* Rust edition 2021, `eframe 0.31`, `egui 0.31`.
* Optional for the preview script: Python 3 + Pillow, otherwise .NET
  `System.Drawing` (Windows only).
