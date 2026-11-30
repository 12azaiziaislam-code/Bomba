//! Genome/capability to appearance grammar.
//!
//! Evolved state (genomes, era, prosperity) and learned state (discovered
//! technologies, construction stage) are mapped onto the *existing* pixel-art
//! vocabulary: the humanoid-part sheet's outfit/hat/tool blocks and the packed
//! building sheet's variant + overlay blocks. Nothing here draws a new sprite.
//!
//! The grammar is deliberately pure:
//!
//! * no RNG, no clocks, no frame counters: the same inputs always produce the
//!   same appearance,
//! * every index it emits is checked against the atlas budgets in
//!   [`crate::ui::pixel_sprites`],
//! * a newly discovered technology becomes an extra *appendage* primitive on an
//!   existing building, not a new drawing.
//!
//! Callers that need pixels (the world pass, the inspector portrait) feed the
//! same identity fields into [`agent_appearance`] and therefore get the same
//! [`AgentAppearance`] for both views.

use crate::sim::civilization::{BuildingKind, CitizenRole, CultureStyle};
use crate::sim::tech::{TechEra, TechId};
use crate::ui::outfit_variants::{
    AgeStage, ClimateBand, DisasterOverlay, OutfitVariant, Season, AGE_VARIANT_FRAMES,
    GARMENT_VARIANT_FRAMES,
};
use crate::ui::pixel_sprites::{
    building_atlas_index, culture_from_index, humanoid_hat_slot, humanoid_tool_slot,
    BuildingMaterial, BuildingOverlay, BuildingStage, WealthTier, BUILDING_OVERLAY_BASE,
    BUILDING_OVERLAY_FRAMES, BUILDING_SHEET_FRAMES, BUILDING_VARIANT_FRAMES, HUMAN_HAT_BASE,
    HUMAN_HAT_FRAMES, HUMAN_SHEET_FRAMES, HUMAN_TOOL_BASE, HUMAN_TOOL_FRAMES,
};

/// Lower/upper bound of [`AgentAppearance::body_scale`]. The renderer may
/// multiply this by the age stage's height/width ratios, so the guard applies
/// to the gene-driven part only.
pub const MIN_BODY_SCALE: f32 = 0.85;
pub const MAX_BODY_SCALE: f32 = 1.15;

/// Hard cap on how many additive overlay primitives one building may carry.
/// Keeps composition bounded no matter how many technologies are discovered.
pub const MAX_BUILDING_APPENDAGES: usize = 4;

// ---------------------------------------------------------------------------
// Genome lane table
// ---------------------------------------------------------------------------

/// Layout of the flat genome slice accepted by [`agent_appearance`]. The live
/// simulation packs the same lanes in [`crate::sim::beings::BeingGenome`].
pub const GENE_SPEED: usize = 0;
pub const GENE_SENSOR: usize = 1;
pub const GENE_IMMUNITY: usize = 2;
pub const GENE_LONGEVITY: usize = 3;
pub const GENE_HUE: usize = 4;
pub const GENOME_LANES: usize = 5;

/// Default value for a missing or non-finite gene. One is the neutral
/// multiplier for speed/longevity and the midpoint for hue/immunity.
#[inline]
fn gene(genome: &[f32], lane: usize, fallback: f32) -> f32 {
    genome
        .get(lane)
        .copied()
        .filter(|v| v.is_finite())
        .unwrap_or(fallback)
}

#[inline]
fn norm(value: f32, lo: f32, hi: f32) -> f32 {
    if hi <= lo {
        return 0.0;
    }
    ((value - lo) / (hi - lo)).clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Agent appearance
// ---------------------------------------------------------------------------

/// Fully-derived visual description of one citizen. Both the world renderer
/// and the inspector portrait build this from the same [`BeingSnapshot`]
/// fields, which is what keeps the two views pixel-identical.
///
/// [`BeingSnapshot`]: crate::sim::beings::BeingSnapshot
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AgentAppearance {
    /// Gene-driven uniform body scale, bounded by [`MIN_BODY_SCALE`] and
    /// [`MAX_BODY_SCALE`]. Age proportions live on the [`OutfitVariant`].
    pub body_scale: f32,
    /// Derived skin tone. Climate supplies the base, the hue gene the jitter.
    pub skin: [u8; 3],
    /// Derived hair colour, greyed towards silver for elders.
    pub hair: [u8; 3],
    /// Existing climate x season x disaster outfit selection.
    pub outfit: OutfitVariant,
    /// Absolute frame in the humanoid sheet's hat block, or `None` when the
    /// role/era/wealth combination is bare-headed (and draws hair instead).
    pub hat: Option<usize>,
    /// Absolute frame in the humanoid sheet's tool block, or `None` for a
    /// stone-age forager with no tool kit.
    pub tool: Option<usize>,
    /// Coarse life stage, shared with the outfit selection.
    pub age_stage: AgeStage,
}

impl AgentAppearance {
    /// First frame of the hat block (0 for no hat).
    #[inline]
    pub fn hat_block_base() -> usize {
        HUMAN_HAT_BASE
    }

    /// First frame of the tool block.
    #[inline]
    pub fn tool_block_base() -> usize {
        HUMAN_TOOL_BASE
    }
}

/// Map genome lanes + environment + learned era onto the existing humanoid
/// vocabulary.
///
/// `genome` is read through the `GENE_*` lanes above; short, empty or
/// non-finite slices fall back to neutral values instead of panicking.
#[allow(clippy::too_many_arguments)]
pub fn agent_appearance(
    id: u64,
    genome: &[f32],
    era: TechEra,
    culture: CultureStyle,
    role: CitizenRole,
    wealth: f32,
    age_days: f32,
    climate: ClimateBand,
    season: Season,
    disaster: DisasterOverlay,
) -> AgentAppearance {
    let _ = culture; // Culture already reaches the sheet through the outfit palette.
    let speed = norm(gene(genome, GENE_SPEED, 1.0), 0.70, 1.60);
    let longevity = norm(gene(genome, GENE_LONGEVITY, 1.0), 0.60, 1.60);
    let immunity = norm(gene(genome, GENE_IMMUNITY, 0.5), 0.0, 1.0);
    let hue = gene(genome, GENE_HUE, 0.5).rem_euclid(1.0);

    // Gene lanes -> one bounded uniform scale. Speed has the strongest visual
    // signature, longevity a small build difference, immunity a tiny hardiness
    // offset so two otherwise similar genomes still read as different bodies.
    let body_scale = (0.88 + 0.18 * speed + 0.06 * longevity + 0.02 * immunity)
        .clamp(MIN_BODY_SCALE, MAX_BODY_SCALE);

    let age_days = if age_days.is_finite() { age_days } else { 30.0 };
    let outfit = OutfitVariant::select(id, age_days, climate, season, disaster);
    let age_stage = outfit.age;

    let (skin_base, hair_base) = climate_skin_hair(climate);
    // Hue is a 0..1 gene; scale it to a +/-12 channel jitter. Clamping keeps a
    // mutated hue (children can drift outside 0..1) inside the u8 space.
    let jitter = ((hue - 0.5) * 24.0).round() as i16;
    let skin = shift_rgb(skin_base, jitter);
    let grey = ((age_days - 170.0) / 110.0).clamp(0.0, 0.78);
    let hair = mix_rgb(shift_rgb(hair_base, jitter), [204, 204, 210], grey);

    let wealth_tier =
        WealthTier::from_personal_wealth(if wealth.is_finite() { wealth } else { 0.0 });
    let hat = humanoid_hat_slot(era, role, wealth_tier)
        .map(|slot| HUMAN_HAT_BASE + slot % HUMAN_HAT_FRAMES);

    // Tools are a capability, not a drawing: the stone-age forager is the only
    // role without a kit. Everything later eras carry, and every specialist in
    // any era carries, reuses the same four tool frames.
    let tier = era_visual_tier(era);
    let has_tool = tier >= 1 || role != CitizenRole::Forager;
    let tool = if has_tool {
        Some(HUMAN_TOOL_BASE + humanoid_tool_slot(era, role, true) % HUMAN_TOOL_FRAMES)
    } else {
        None
    };

    AgentAppearance {
        body_scale,
        skin,
        hair,
        outfit,
        hat,
        tool,
        age_stage,
    }
}

/// Base skin/hair pair for a climate family. Values match
/// `BeingGenome::random_for_biome` so a derived appearance sits in the same
/// palette family as the citizens the simulation generates.
fn climate_skin_hair(climate: ClimateBand) -> ([u8; 3], [u8; 3]) {
    match climate {
        ClimateBand::Desert => ([182, 126, 86], [34, 24, 20]),
        ClimateBand::Temperate => ([210, 160, 122], [58, 40, 28]),
        ClimateBand::Cold => ([238, 204, 182], [135, 92, 52]),
        ClimateBand::Tropical => ([184, 128, 88], [30, 22, 18]),
    }
}

#[inline]
fn shift_rgb(rgb: [u8; 3], delta: i16) -> [u8; 3] {
    [
        (rgb[0] as i16 + delta).clamp(0, 255) as u8,
        (rgb[1] as i16 + delta).clamp(0, 255) as u8,
        (rgb[2] as i16 + delta).clamp(0, 255) as u8,
    ]
}

#[inline]
fn mix_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t) as u8,
    ]
}

/// Mirror of the sheet's private visual-tier lookup, used for the tool/hat
/// presence rules above. Kept tiny so the grammar does not need an atlas.
#[inline]
fn era_visual_tier(era: TechEra) -> usize {
    match era {
        TechEra::StoneAndFire => 0,
        TechEra::Agriculture | TechEra::Medicine => 1,
        TechEra::Metallurgy | TechEra::WritingAndSchools => 2,
        TechEra::Engineering | TechEra::Computing | TechEra::Aerospace => 3,
    }
}

// ---------------------------------------------------------------------------
// Building appearance
// ---------------------------------------------------------------------------

/// Composition recipe for one building. All indices are absolute frames in the
/// packed building sheet (`BUILDING_SHEET_FRAMES`): `base` lives in the
/// variant block, `roof`/`appendages`/`overlay` live in the overlay block.
#[derive(Clone, Debug, PartialEq)]
pub struct BuildingAppearance {
    /// Material family actually drawn. Echoes the input so callers can label
    /// the recipe without re-deriving it.
    pub material: BuildingMaterial,
    /// Finished body frame (kind x material x culture x wealth).
    pub base: usize,
    /// Crown layer. For a complete building the roof is baked into `base`, so
    /// this equals `base`; for an unfinished one it is the staging scaffold
    /// overlay for the current [`BuildingStage`].
    pub roof: usize,
    /// Additive overlay primitives, in stable priority order. A newly learned
    /// technology appends one here instead of introducing new art.
    pub appendages: Vec<usize>,
    /// Optional finish/environment film (moss, dust, cultivated flowers).
    pub overlay: Option<usize>,
    /// Footprint/wealth/stage multiplier, bounded to 0.5..=1.25.
    pub scale: f32,
}

/// Compose a building from existing primitives.
///
/// * `culture` / `wealth` are plain simulation indices and wrap defensively,
///   matching `SpriteAtlas::construction_frame`.
/// * `discovered` is a packed little-endian capability bitfield in
///   [`TechId`] order: bit `TechId::index()` is word `index / 16`, bit
///   `index % 16`. Words past the slice end are treated as not discovered.
pub fn building_appearance(
    kind: BuildingKind,
    material: BuildingMaterial,
    culture: usize,
    wealth: usize,
    stage: BuildingStage,
    discovered: &[u16],
) -> BuildingAppearance {
    let cult = culture_from_index(culture);
    let wealth_tier = WealthTier::ALL[wealth % WealthTier::ALL.len()];
    let base = building_atlas_index(kind, material, cult, wealth_tier);

    let roof = if stage == BuildingStage::Complete {
        // The finished variant already contains its roof; reusing `base` keeps
        // the index inside the variant block instead of inventing a spare cell.
        base
    } else {
        overlay_index(stage_scaffold(stage))
    };

    let mut appendages = Vec::with_capacity(MAX_BUILDING_APPENDAGES);
    let mut push = |overlay: BuildingOverlay| {
        let idx = overlay_index(overlay);
        if appendages.len() < MAX_BUILDING_APPENDAGES && !appendages.contains(&idx) {
            appendages.push(idx);
        }
    };
    for &overlay in kind_appendages(kind) {
        push(overlay);
    }
    for &(capability, overlay) in CAPABILITY_APPENDAGES {
        if has_capability(discovered, capability) {
            push(overlay);
        }
    }

    let overlay = if stage == BuildingStage::Complete {
        complete_overlay(kind, material).map(overlay_index)
    } else {
        None
    };

    let stage_scale = match stage {
        BuildingStage::Plot => 0.55,
        BuildingStage::Foundation => 0.62,
        BuildingStage::Frame => 0.72,
        BuildingStage::Walls => 0.82,
        BuildingStage::Roof => 0.92,
        BuildingStage::Complete => 1.0,
    };
    let footprint = kind.footprint_tiles().clamp(1.0, 3.0);
    let kind_scale = 0.85 + 0.05 * footprint;
    let wealth_scale = 0.97 + 0.03 * wealth_tier.index() as f32;
    let scale = (stage_scale * kind_scale * wealth_scale).clamp(0.5, 1.25);

    BuildingAppearance {
        material,
        base,
        roof,
        appendages,
        overlay,
        scale,
    }
}

#[inline]
fn overlay_index(overlay: BuildingOverlay) -> usize {
    BUILDING_OVERLAY_BASE + overlay.index() % BUILDING_OVERLAY_FRAMES
}

/// Staging scaffold for an unfinished stage. `Complete` never reaches this.
fn stage_scaffold(stage: BuildingStage) -> BuildingOverlay {
    match stage {
        BuildingStage::Plot => BuildingOverlay::Rubble,
        BuildingStage::Foundation => BuildingOverlay::ScaffoldLow,
        BuildingStage::Frame => BuildingOverlay::ScaffoldLow,
        BuildingStage::Walls => BuildingOverlay::ScaffoldMid,
        BuildingStage::Roof => BuildingOverlay::ScaffoldHigh,
        BuildingStage::Complete => BuildingOverlay::ScaffoldHigh,
    }
}

/// Kind-specific primitives that exist regardless of research. These are the
/// "always fits this archetype" pieces: an estate garden, a cultivated field,
/// a launch gantry.
fn kind_appendages(kind: BuildingKind) -> &'static [BuildingOverlay] {
    match kind {
        BuildingKind::Estate => &[BuildingOverlay::Flowers, BuildingOverlay::Moss],
        BuildingKind::FarmPlot | BuildingKind::Barn => &[BuildingOverlay::Flowers],
        BuildingKind::Market => &[BuildingOverlay::Flowers],
        BuildingKind::Launchpad => &[BuildingOverlay::ScaffoldHigh],
        _ => &[],
    }
}

/// Technology capabilities that add a visible appendage. Every entry reuses an
/// existing overlay primitive; the list is ordered by [`TechId`] index so the
/// composition is stable no matter which order the simulation discovered them.
const CAPABILITY_APPENDAGES: &[(usize, BuildingOverlay)] = &[
    (TechId::Tools as usize, BuildingOverlay::Crane),
    (TechId::Agriculture as usize, BuildingOverlay::Flowers),
    (TechId::Herbalism as usize, BuildingOverlay::Moss),
    (TechId::Masonry as usize, BuildingOverlay::ScaffoldLow),
    (TechId::Metallurgy as usize, BuildingOverlay::ScaffoldMid),
    (TechId::Engineering as usize, BuildingOverlay::ScaffoldHigh),
];

/// True when capability bit `capability` is set in the packed little-endian
/// bitfield. Out-of-range bits are simply "not discovered".
#[inline]
pub fn has_capability(discovered: &[u16], capability: usize) -> bool {
    let word = capability / 16;
    let bit = capability % 16;
    discovered
        .get(word)
        .is_some_and(|w| (w & (1u16 << bit)) != 0)
}

/// Finish film for a completed building. None means "leave the base frame
/// untouched", which is always a legal composition.
fn complete_overlay(kind: BuildingKind, material: BuildingMaterial) -> Option<BuildingOverlay> {
    if matches!(
        kind,
        BuildingKind::FarmPlot | BuildingKind::Barn | BuildingKind::Market
    ) {
        return Some(BuildingOverlay::Flowers);
    }
    match material {
        BuildingMaterial::Hide
        | BuildingMaterial::Wattle
        | BuildingMaterial::Thatch
        | BuildingMaterial::Timber => Some(BuildingOverlay::Moss),
        BuildingMaterial::Stone | BuildingMaterial::Brick | BuildingMaterial::Concrete => {
            Some(BuildingOverlay::DustFilm)
        }
        BuildingMaterial::SteelGlass => None,
    }
}

// ---------------------------------------------------------------------------
// Atlas budget guards
// ---------------------------------------------------------------------------

/// Largest index any [`AgentAppearance`] field may name.
pub const AGENT_ATLAS_BUDGET: usize = HUMAN_SHEET_FRAMES;
/// Largest index any [`BuildingAppearance`] field may name.
pub const BUILDING_ATLAS_BUDGET: usize = BUILDING_SHEET_FRAMES;
/// Body-variant block ceiling used by the composition tests.
pub const BUILDING_BASE_BUDGET: usize = BUILDING_VARIANT_FRAMES;
/// Overlay block ceiling used by the composition tests.
pub const BUILDING_OVERLAY_BUDGET: usize = BUILDING_OVERLAY_BASE + BUILDING_OVERLAY_FRAMES;

#[cfg(test)]
mod tests {
    use super::*;

    const ERAS: [TechEra; 8] = [
        TechEra::StoneAndFire,
        TechEra::Agriculture,
        TechEra::Medicine,
        TechEra::Metallurgy,
        TechEra::WritingAndSchools,
        TechEra::Engineering,
        TechEra::Computing,
        TechEra::Aerospace,
    ];
    const ROLES: [CitizenRole; 4] = [
        CitizenRole::Forager,
        CitizenRole::Builder,
        CitizenRole::Scholar,
        CitizenRole::Healer,
    ];
    const KINDS: [BuildingKind; 12] = [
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
    const GENOME_A: [f32; 5] = [0.98, 31.0, 0.62, 1.04, 0.22];
    const GENOME_B: [f32; 5] = [1.12, 25.0, 0.18, 0.86, 0.81];

    fn agent(genome: &[f32], era: TechEra, role: CitizenRole) -> AgentAppearance {
        agent_appearance(
            42,
            genome,
            era,
            CultureStyle::Timberland,
            role,
            9.0,
            40.0,
            ClimateBand::Temperate,
            Season::Spring,
            DisasterOverlay::Clean,
        )
    }

    #[test]
    fn same_genome_yields_identical_appearance() {
        for era in ERAS {
            for role in ROLES {
                let a = agent(&GENOME_A, era, role);
                let b = agent(&GENOME_A, era, role);
                assert_eq!(a, b, "appearance drifted for {era:?}/{role:?}");
            }
        }
    }

    #[test]
    fn different_genomes_produce_different_appearance() {
        let a = agent(&GENOME_A, TechEra::Metallurgy, CitizenRole::Builder);
        let b = agent(&GENOME_B, TechEra::Metallurgy, CitizenRole::Builder);
        assert_ne!(a, b);
        assert_ne!(a.body_scale, b.body_scale);
        assert_ne!(a.skin, b.skin);
        assert_ne!(a.hair, b.hair);
    }

    #[test]
    fn missing_or_broken_genome_still_produces_bounded_appearance() {
        for genome in [&[][..], &[f32::NAN, f32::INFINITY][..], &[-4.0][..]] {
            let a = agent(genome, TechEra::StoneAndFire, CitizenRole::Forager);
            assert!(a.body_scale.is_finite());
            assert!((MIN_BODY_SCALE..=MAX_BODY_SCALE).contains(&a.body_scale));
        }
    }

    #[test]
    fn portrait_and_world_share_one_appearance() {
        // Both views feed the same snapshot fields; the grammar must be pure so
        // the portrait cannot drift from the world sprite.
        let world = agent_appearance(
            7001,
            &GENOME_B,
            TechEra::Engineering,
            CultureStyle::Highland,
            CitizenRole::Scholar,
            14.0,
            61.0,
            ClimateBand::Cold,
            Season::Winter,
            DisasterOverlay::SnowstormGear,
        );
        let portrait = agent_appearance(
            7001,
            &GENOME_B,
            TechEra::Engineering,
            CultureStyle::Highland,
            CitizenRole::Scholar,
            14.0,
            61.0,
            ClimateBand::Cold,
            Season::Winter,
            DisasterOverlay::SnowstormGear,
        );
        assert_eq!(world, portrait);
        assert_eq!(world.outfit, portrait.outfit);
        assert_eq!(world.age_stage, AgeStage::Adult);
    }

    #[test]
    fn agent_indices_stay_inside_the_humanoid_budget() {
        for era in ERAS {
            for role in ROLES {
                for age_days in [2.0, 40.0, 300.0] {
                    for climate in ClimateBand::ALL {
                        for season in Season::ALL {
                            for disaster in [
                                DisasterOverlay::Clean,
                                DisasterOverlay::SootAsh,
                                DisasterOverlay::FloodMud,
                                DisasterOverlay::FireScorch,
                                DisasterOverlay::SnowstormGear,
                            ] {
                                for wealth in [-5.0, 0.0, 9.0, 40.0] {
                                    let a = agent_appearance(
                                        9,
                                        &GENOME_A,
                                        era,
                                        CultureStyle::Verdant,
                                        role,
                                        wealth,
                                        age_days,
                                        climate,
                                        season,
                                        disaster,
                                    );
                                    assert!(
                                        (MIN_BODY_SCALE..=MAX_BODY_SCALE).contains(&a.body_scale),
                                        "body scale {} out of bounds",
                                        a.body_scale
                                    );
                                    if let Some(hat) = a.hat {
                                        assert!(hat >= HUMAN_HAT_BASE);
                                        assert!(hat < HUMAN_HAT_BASE + HUMAN_HAT_FRAMES);
                                        assert!(hat < AGENT_ATLAS_BUDGET);
                                    }
                                    if let Some(tool) = a.tool {
                                        assert!(tool >= HUMAN_TOOL_BASE);
                                        assert!(tool < HUMAN_TOOL_BASE + HUMAN_TOOL_FRAMES);
                                        assert!(tool < AGENT_ATLAS_BUDGET);
                                    }
                                    assert!(a.outfit.age_frame < AGE_VARIANT_FRAMES);
                                    assert!(a.outfit.garment_frame < GARMENT_VARIANT_FRAMES);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn stone_age_forager_has_primitive_headwear_and_no_tool() {
        let a = agent(&GENOME_A, TechEra::StoneAndFire, CitizenRole::Forager);
        assert!(a.hat.is_some());
        assert!(a.tool.is_none());
        let b = agent(&GENOME_A, TechEra::Engineering, CitizenRole::Builder);
        assert!(b.hat.is_some());
        assert!(b.tool.is_some());
    }

    fn building(
        kind: BuildingKind,
        material: BuildingMaterial,
        stage: BuildingStage,
        discovered: &[u16],
    ) -> BuildingAppearance {
        building_appearance(kind, material, 2, 1, stage, discovered)
    }

    #[test]
    fn building_composition_is_deterministic() {
        for kind in KINDS {
            for material in BuildingMaterial::ALL {
                for stage in BuildingStage::ALL {
                    let a = building(kind, material, stage, &[0xFFFF, 0x003F]);
                    let b = building(kind, material, stage, &[0xFFFF, 0x003F]);
                    assert_eq!(a, b, "composition drifted for {kind:?}/{stage:?}");
                }
            }
        }
    }

    #[test]
    fn every_building_index_is_inside_the_atlas_budget() {
        for kind in KINDS {
            for material in BuildingMaterial::ALL {
                for stage in BuildingStage::ALL {
                    for culture in [0usize, 1, 2, 3, 4, 99] {
                        for wealth in [0usize, 1, 2, 3, 99] {
                            for discovered in
                                [&[][..], &[0x0002][..], &[0xFFFF][..], &[0xFFFF, 0xFFFF][..]]
                            {
                                let a = building_appearance(
                                    kind, material, culture, wealth, stage, discovered,
                                );
                                assert!(a.base < BUILDING_BASE_BUDGET);
                                assert!(a.base < BUILDING_ATLAS_BUDGET);
                                assert!(a.roof < BUILDING_ATLAS_BUDGET);
                                if stage == BuildingStage::Complete {
                                    assert_eq!(a.roof, a.base, "complete roof must be baked in");
                                } else {
                                    assert!(a.roof >= BUILDING_OVERLAY_BASE);
                                    assert!(a.roof < BUILDING_OVERLAY_BUDGET);
                                }
                                assert!(a.appendages.len() <= MAX_BUILDING_APPENDAGES);
                                for idx in &a.appendages {
                                    assert!(*idx >= BUILDING_OVERLAY_BASE);
                                    assert!(*idx < BUILDING_OVERLAY_BUDGET);
                                    assert!(*idx < BUILDING_ATLAS_BUDGET);
                                }
                                if let Some(idx) = a.overlay {
                                    assert!(idx >= BUILDING_OVERLAY_BASE);
                                    assert!(idx < BUILDING_OVERLAY_BUDGET);
                                }
                                assert!((0.5..=1.25).contains(&a.scale));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn technology_recombines_appendages_instead_of_new_art() {
        let stone = building(
            BuildingKind::Workshop,
            BuildingMaterial::Timber,
            BuildingStage::Complete,
            &[],
        );
        let industrial = building(
            BuildingKind::Workshop,
            BuildingMaterial::SteelGlass,
            BuildingStage::Complete,
            &[CapabilityMask::pack(&[
                TechId::Tools,
                TechId::Agriculture,
                TechId::Masonry,
                TechId::Metallurgy,
                TechId::Engineering,
            ])],
        );
        assert!(industrial.appendages.len() > stone.appendages.len());
        // Every additive layer is an existing overlay frame.
        for idx in &industrial.appendages {
            assert!(*idx >= BUILDING_OVERLAY_BASE && *idx < BUILDING_OVERLAY_BUDGET);
        }
        // Discovery only adds appendages; the body still comes from the same
        // kind/material/culture/wealth variant table.
        assert_eq!(
            industrial.base,
            building_atlas_index(
                BuildingKind::Workshop,
                BuildingMaterial::SteelGlass,
                CultureStyle::Verdant,
                WealthTier::Comfortable
            )
        );
    }

    #[test]
    fn appendage_cap_is_respected() {
        let full = building_appearance(
            BuildingKind::Estate,
            BuildingMaterial::Brick,
            0,
            2,
            BuildingStage::Complete,
            &[0xFFFF, 0xFFFF],
        );
        assert_eq!(full.appendages.len(), MAX_BUILDING_APPENDAGES);
        let mut sorted = full.appendages.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            full.appendages.len(),
            "appendages must stay unique"
        );
        // Priority order is deterministic: the concrete values must not depend
        // on HashMap iteration or discovery order.
        let again = building_appearance(
            BuildingKind::Estate,
            BuildingMaterial::Brick,
            0,
            2,
            BuildingStage::Complete,
            &[0xFFFF, 0xFFFF],
        );
        assert_eq!(full.appendages, again.appendages);
    }

    /// Small helper so tests can build the packed capability field without
    /// duplicating the bit layout.
    struct CapabilityMask;

    impl CapabilityMask {
        fn pack(ids: &[TechId]) -> u16 {
            ids.iter()
                .filter(|id| id.index() < 16)
                .fold(0u16, |acc, id| acc | (1u16 << id.index()))
        }
    }
}
