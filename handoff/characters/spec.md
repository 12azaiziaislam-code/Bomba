# Character art invariants (humanoid sprites)

This is the contract for any change to the humanoid generator. It describes the
shipping art as it exists at the handoff base commit (`8e7c539`) and the hard
limits a returned patch must respect. When this document and the code disagree,
the code plus the tests in `tests.rs` win; report the discrepancy instead of
silently "fixing" it.

All art is procedural Rust. There are no image assets involved.

## 1. Files in scope

| Path | Role | May change? |
| --- | --- | --- |
| `src/ui/pixel_sprites.rs` | Humanoid atlas, all layer generators, outfit recipe, tests | **Yes** |
| `src/ui/outfit_variants.rs` | Age/climate/season/disaster overlay enums and frame counts | **Only if strictly required** |
| `src/ui/render_world.rs` | Layer draw order (reads atlas frames) | **No** |
| `src/sim/**` | Simulation and gameplay state | **No** |
| `Cargo.toml`, `Cargo.lock` | Dependencies | **No** |

Do not edit tests to weaken thresholds. Additive tests are welcome.

## 2. Canvas and cell sizes

| Surface | Size | Notes |
| --- | --- | --- |
| Humanoid layer canvas | **16 x 22 px** | Authored by every `make_humanoid_*_layer` function |
| Humanoid atlas cell | **20 x 24 px** | `HUMAN_CELL_W` x `HUMAN_CELL_H` |
| Humanoid atlas grid | **51 x 16 cells** = 816 | `HUMAN_SHEET_COLS` x `HUMAN_SHEET_ROWS` |
| Building atlas cell | **32 x 32 px** | `BUILDING_CELL`; out of scope but budget is shared |
| Wildlife sprite | **18 x 16 px** | `make_animal_sprite`; out of scope |
| Detail sprite | 16 x 20 px | `DETAIL_CELL_*` |
| Fire cell | 24 x 32 px | `FIRE_CELL_*` |

The 16 x 22 layer is centred inside the 20 x 24 cell by `blit_cell` at offset
`(2, 1)`. That yields **2 px transparent margin on the left and right** and
**1 px on the top and bottom of the packed cell**. Never draw outside the
16 x 22 canvas. Keep >= 1 px transparent margin on the left, right and top of
the layer canvas; the bottom row is the ground line and is intentionally
occupied by the boots.

`make_humanoid_sprite` is the legacy monolithic 16 x 22 sprite used by menu
dioramas. It calls `center_content()` before returning. The packed layer
generators do not; they are composited by the renderer.

## 3. Padding and ground line

* **Layer canvas:** opaque content must keep **>= 1 px transparent margin on the
  left, right and top**. The bottom row is the ground line and is occupied by
  the boots; `max_y` must be `canvas.h - 1` (row 21) or at most one row above.
* **Packed cell:** after `blit_cell` at `(2, 1)` the cell keeps 2 px left/right
  and 1 px top/bottom transparent margin. Never let content touch a cell edge.
* The outline is part of the content: leave room for it.
* **Ground line = row 21** of the 16 x 22 layer canvas (zero-based, the last
  row). Both feet rest on row 21; row 21 must contain opaque boot pixels and
  the heel/upper boot occupies row 20.
* The existing test asserts `max_y >= canvas.h - 2` (feet at row 20 or 21), so
  a lifted or floating figure is a failure.
* The legacy centred sprite (`make_humanoid_sprite`) calls `center_content()`
  and therefore ends at row 20 with row 21 transparent. The packed layer
  generators do not call it.
* Do not draw a cast shadow, ellipse or ground patch inside the character
  layer. Shadows belong to the world renderer.

## 4. Outline

* Exactly **1 px** around the whole silhouette, applied last by
  `PixelCanvas::apply_outline`.
* Canonical handoff colour: **#2A2020** = `[42, 32, 32, 255]`.
* Current call sites pass `[54, 42, 42, 255]` (`#362A2A`) for humanoids and
  wildlife, and `[18, 16, 22, 255]` for buildings. Do **not** change the call
  site as a drive-by. If a task explicitly asks for outline unification, change
  it in one commit and list the visual diff.
* The outline must not eat interior detail. Interior separation lines should be
  the material's own dark shade, not a second outline pass.
* No double-width outline, no coloured glow, no anti-aliased edge, no
  semi-transparent outline pixels.

## 5. Palette

* **At most 16 distinct opaque RGB colours per frame** (alpha 255; fully
  transparent pixels do not count). This is the target budget for any frame a
  patch touches.
* Known baseline: the current generators build ramps with `mix`/`shade` and
  many literal `rgba(...)` calls, so several existing frames exceed 16. A patch
  must not increase the count on a touched frame and should move it toward 16.
  Report the measured before/after count in the patch notes.
* Use the existing palette helpers (`rgba`, `shade`, `mix`) and the
  culture/role colours in `clothing_culture_palette` + `outfit_spec`. Do not
  introduce a second palette system.
* Light direction is **upper-left**. Each material gets at most one lit tone
  (`shade(c, >1.0)` or `mix(c, white, ...)`) and one shadow tone
  (`shade(c, <1.0)`).
* Keep the role read: Forager = green tint and leather pouch; Builder = brown
  apron and tool loops; Scholar = blue stole/tablet; Healer = pale clinic panel
  with a red cross.
* Skin, hair and cloth must stay distinguishable at 1x. Avoid near-black
  clothing: `<= 10%` of opaque pixels may have luma < 35 (enforced).

## 6. Layers and draw order

The renderer composites seven layers in this exact order (see
`src/ui/render_world.rs`, `push_humanoid_layers` and the world pass):

1. **body/outfit** - `make_humanoid_body_layer(tier, cult, role, wealth, frame, outline)`
2. **age** - `make_humanoid_age_layer(stage, outline)` (child overalls, adult
   belt, elder shawl/robe)
3. **climate x season garment** - `make_humanoid_garment_layer(season, climate, outline)`
   (spring shawl, summer vest, autumn cloak, winter coat; tinted by
   `ClimateBand::palette()`)
4. **head** - `make_humanoid_head_layer(style, outline)` (grayscale, tinted by
   the citizen's skin colour at draw time)
5. **hair OR hat** - `make_humanoid_hair_layer(style)` when
   `humanoid_hat_index` returns `None`, otherwise
   `make_humanoid_hat_layer(hat, outline)`
6. **tool** - `make_humanoid_tool_layer(tier, role, has_tool, frame, outline)`
7. **disaster residue** - `make_humanoid_disaster_layer(overlay, outline)`
   (soot, flood mud, fire scorch, snowstorm gear; drawn last so it sits on top)

Consequences:

* Headwear replaces hair. Never draw both.
* A hood/cowl (hat 4) must frame the face, not cover it.
* Capes are part of the body layer and sit behind the torso.
* The tool is drawn after the hat so a raised tool can overlap the head
  silhouette; keep that intentional and readable.
* Disaster pixels are the only pixels allowed to be semi-transparent, and only
  if they already were.

## 7. Era rules

`era_visual_tier` collapses eight eras into four visual tiers:

| Tier | Eras | Garment cut | Typical hats |
| --- | --- | --- | --- |
| 0 | StoneAndFire | `Pelt` (ragged hide wrap) | none |
| 1 | Agriculture, Medicine | `Tunic`; Builder `Apron` | leather cap, straw hat |
| 2 | Metallurgy, WritingAndSchools | `Tunic`; Builder `Apron`; Scholar/Healer `Robe` | scholar cap, hood |
| 3 | Engineering, Computing, Aerospace | Builder/Forager `Coat`; Scholar/Healer `Robe` | hard hat, healer cap, hood, felt hat |

`outfit_spec` also applies tier-specific colours:

* Tier 0 forces a hide-brown base, keeping culture only in the trim.
* Tier >= 3 desaturates the base/accent toward technical cloth.
* `lower` and `boots` are tier-keyed (stone hide -> woven -> dark cloth ->
  blue-grey modern).

Hat selection (`humanoid_hat_index`), by role and tier:

| Role | Tier 0 | Tier 1 | Tier 2 | Tier 3 |
| --- | --- | --- | --- | --- |
| Builder | none | leather cap (1) | leather cap (1) | hard hat (0) |
| Forager | none | straw hat (2); felt hat (7) if Wealthy | straw/felt | straw/felt |
| Scholar | none | hood (4) | scholar cap (3) | scholar cap (3) |
| Healer | hood (4) | hood (4) | hood (4) | healer cap (5) |

Tool selection by role and tier (has_tool = true):

| Role | Tier 0 | Tier 1 | Tier 2 | Tier 3 |
| --- | --- | --- | --- | --- |
| Forager | digging stick, stone point | sickle | scythe | alloy pruning hook |
| Builder | stone hammer | copper/bronze hammer | steel hammer | powered driver, cyan chuck |
| Scholar | clay tablet + stylus | scroll | bound book, gilt spine | datapad, cyan screen |
| Healer | herb bundle | herb satchel | physician bag, red cross | white medical case, red cross |

With `has_tool = false` the Forager holds a produce basket; the other roles keep
the same silhouette with a duller head/clasp. Keep both variants readable.

Wealth rules:

* `Humble` - darker fabric (`shade(base, 0.9)`), dull trim, no cape.
* `Comfortable` - base fabric, gold-ish trim `#D4B25C`.
* `Wealthy` - base mixed 12% toward `#F6EAC4`, bright gold `#F8D870`, gold
  piping on the outer torso seam, and a cape when tier >= 1 or culture is
  Highland.
* `sash` appears for Sunstone and Verdant; `pauldron` for Builder tier >= 2;
  `satchel` for Forager/Healer.

Culture rules:

| Culture | Main cloth | Accent | Skin |
| --- | --- | --- | --- |
| Timberland | `#56844E` | `#AE844A` | `#DEB290` |
| Sunstone | `#D0A45C` | `#C6583A` | `#BA8056` |
| Verdant | `#609E68` | `#DEBE4E` | `#CE9A72` |
| Highland | `#5E7EA6` | `#E0D6C4` | `#ECCAB4` |

Culture also adds a detail: Timberland leather shoulder strap, Sunstone
diagonal sash, Verdant leaf pin and belt loops, Highland fur mantle.

## 8. Outfit recipe and determinism

* `OUTFIT_VARIANTS = 4 eras x 4 cultures x 4 roles x 3 wealth = 192`.
* Each outfit owns two walk frames, so `HUMAN_BODY_FRAMES = 384`.
* Index formula (frozen):
  `((((tier * 4 + culture) * 4 + role) * 3 + wealth) * 2) + frame`.
* Every layer is a pure function of its arguments. No RNG, no time, no
  allocation-driven state, no hashing that changes between runs.
* `variant_hash` is the only hash used for outfit detail; do not replace it.
* `select_outfit` must stay deterministic and equal for equal inputs.
* Do not reorder enum variants or index helpers; save files and atlas UVs
  depend on the discriminants.

## 9. Atlas budgets (hard)

| Sheet | Grid | Cells | Used | Spare |
| --- | --- | --- | --- | --- |
| Buildings (32 x 32) | 32 x 36 | 1152 | **1056** variants + 12 overlays = 1068 | 84 |
| Construction (32 x 32) | 48 x 46 | 2208 | 2160 | 48 |
| Humanoid (20 x 24) | 51 x 16 | 816 | **499** | 317 |
| Fire (24 x 32) | 8 x 6 | 48 | 48 | 0 |
| Remnants (32 x 32) | 32 x 67 | 2144 | 2125 | 19 |
| Details (16 x 20) | 16 x 4 | 64 | 23 | 41 |

Humanoid frame layout, bases are frozen:

| Range | Frames | Contents |
| --- | --- | --- |
| 0..384 | 384 | body/outfit, 192 outfits x 2 walk frames |
| 384..396 | 12 | heads: 4 face shapes x 3 facial-hair levels |
| 396..404 | 8 | hair styles |
| 404..468 | 64 | tools: 4 tiers x 4 roles x 2 has_tool x 2 frames |
| 468..476 | 8 | hats |
| 476..479 | 3 | age overlays: child, adult, elder |
| 479..495 | 16 | climate x season garments (season-major) |
| 495..499 | 4 | disaster residue |
| **499** | | `HUMAN_SHEET_FRAMES` |

The outfit tail must stay `<= 32` frames
(`OUTFIT_ATLAS_FRAME_BUDGET`); currently 23. Do not add atlas frames. If a
proposed improvement needs a new frame, it is out of scope for this handoff.

## 10. Rendering constraints

* No anti-aliasing, gradients, blur, soft shadows or sub-pixel detail.
* No text, letters, numbers, logos, watermarks or UI chrome in any sprite.
* Semi-transparency is only allowed where the existing sprite already uses it
  (disaster overlays, legacy weather); new opaque art should use alpha 255.
* Colours are authored in sRGB `[u8; 4]`; alpha 0 means transparent.
* `apply_outline` treats any alpha > 0 as opaque. Do not rely on it for
  semi-transparent edges.
* The atlas is sampled with `TextureOptions::NEAREST`; UV rects use a
  quarter-texel inset, so content must stay inside its cell.
* Sprites are drawn at world scale and at 4-8x in the inspector. Every detail
  must survive a 4x nearest upscale.

## 11. Frozen signatures

A returned patch must not change these signatures or their return types:

```rust
fn make_humanoid_body_layer(tier: usize, cult: CultureStyle, role: CitizenRole,
                            wealth: WealthTier, frame: usize, outline: [u8; 4]) -> PixelCanvas;
fn make_humanoid_head_layer(style: usize, outline: [u8; 4]) -> PixelCanvas;
fn make_humanoid_hair_layer(style: usize) -> PixelCanvas;
fn make_humanoid_tool_layer(tier: usize, role: CitizenRole, has_tool: bool,
                            frame: usize, outline: [u8; 4]) -> PixelCanvas;
fn make_humanoid_hat_layer(hat: usize, outline: [u8; 4]) -> PixelCanvas;
fn make_humanoid_age_layer(stage: AgeStage, outline: [u8; 4]) -> PixelCanvas;
fn make_humanoid_garment_layer(season: Season, climate: ClimateBand, outline: [u8; 4]) -> PixelCanvas;
fn make_humanoid_disaster_layer(overlay: DisasterOverlay, outline: [u8; 4]) -> PixelCanvas;
fn humanoid_hat_index(era: TechEra, role: CitizenRole, wealth: WealthTier) -> Option<usize>;
fn outfit_spec(tier: usize, cult: CultureStyle, role: CitizenRole, wealth: WealthTier) -> OutfitSpec;
pub fn select_outfit(era: TechEra, cult: CultureStyle, role: CitizenRole, wealth: WealthTier) -> OutfitSpec;
```

Private helpers (`humanoid_body_index`, `humanoid_tool_index`,
`humanoid_garment_index`, `variant_hash`, `rgba`, `shade`, `mix`) keep their
signatures too.

## 12. Known baseline gaps (not permission to regress)

* Outline colour is `#362A2A`, not the canonical `#2A2020`.
* Several frames use more than 16 colours.
* Child/elder proportions are overlay-only; the body rig does not scale.
* Hands are 2 px and can merge with cuffs at 1x.
* Some hat brims are 1 px and disappear against dark terrain.

These are valid improvement targets (see `improve_tasks.md`), but a patch must
state which gap it addresses and must not make any other gap worse.
