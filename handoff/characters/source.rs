//! FOCUSED EXCERPT: humanoid sprite generation (code-only handoff).
//!
//! This is a non-compiling excerpt copied verbatim from
//! `src/ui/pixel_sprites.rs`. It is context for an external coding AI, not a
//! module to compile on its own. The authoritative file is
//! `handoff/characters/full/pixel_sprites.rs`.
//!
//! What this excerpt needs (see `deps.md` for full signatures and paths):
//!   * `PixelCanvas` + `set`, `fill_rect`, `fill_circle`, `apply_outline`,
//!     `content_bounds`, `center_content` - `src/ui/pixel_sprites.rs`
//!   * `rgba`, `shade`, `mix` - palette math in `src/ui/pixel_sprites.rs`
//!   * `CultureStyle`, `CitizenRole` - `src/sim/civilization.rs`
//!   * `TechEra` - `src/sim/tech.rs`
//!   * `WealthTier`, `GarmentKind`, `OutfitSpec` - defined below
//!   * `AgeStage`, `ClimateBand`, `Season`, `DisasterOverlay`,
//!     `AGE_VARIANT_FRAMES`, `GARMENT_VARIANT_FRAMES`,
//!     `DISASTER_VARIANT_FRAMES` - `src/ui/outfit_variants.rs`
//!   * `ClimateBand::palette()` -> `GarmentPalette { primary, secondary,
//!     trim }` - `src/ui/outfit_variants.rs`
//!
//! Coordinate convention: canvases are 16 x 22 (width x height), origin at the
//! top-left, y grows downward. Every layer is blitted into a 20 x 24 atlas
//! cell by `blit_cell`, which centres the 16 x 22 canvas at offset (2, 1).
//! Feet are on row 21 of the layer canvas (the last row); the packed cell adds
//! 1 px of transparent margin below. The outline is
//! applied last inside each layer generator; `center_content` is only used by
//! the legacy monolithic `make_humanoid_sprite`.
//!
//! The generator fn signatures and behaviour are frozen for this handoff:
//! improvements must keep every signature and atlas index unchanged.

// ===========================================================================
// Atlas constants and budget (verbatim)
// ===========================================================================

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

// ===========================================================================
// Index helpers (verbatim)
// ===========================================================================

#[inline]
fn culture_index(cult: CultureStyle) -> usize {
    cult as usize
}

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

// ===========================================================================
// Outfit recipe and palette constants (verbatim)
// ===========================================================================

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

// ===========================================================================
// Humanoid layer generators (verbatim)
// ===========================================================================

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
