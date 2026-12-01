//! Pure material grammar for the baked street surface.
//!
//! The planet texture is deliberately only [`crate::sim::planet::TEX_SCALE`]
//! texels per tile, so street art cannot be a per-pixel decal. Instead the
//! renderer evaluates a small, deterministic vocabulary in *world texel* space:
//!
//! * cobbles are jittered stones with mortar gaps (irregular silhouettes, not a
//!   tile-aligned checker);
//! * dressed paving is staggered courses of slabs with continuous seams and a
//!   lit top/left bevel;
//! * asphalt is a dark bed with a low-frequency patch tone and sparse aggregate
//!   specks;
//! * a street cross-section (width and lateral position) drives ruts, a worn
//!   centre and kerbs, so the patterns follow the real, terrain-aware street
//!   instead of the tile grid.
//!
//! Everything here is pure and bounded: a sample reads at most 3x3 lattice
//! cells, and the renderer's cross-section scan is capped by
//! [`MAX_CROSS_SCAN`]. The results feed the one baked terrain quad, so the draw
//! count does not grow with zoom or with the number of road tiles.

use crate::sim::planet::RoadSurface;

/// Hard cap on the number of tiles scanned to either side of a street when
/// deriving its cross-section. The widest pavement (asphalt, ~4.2 tiles) plus
/// a widened settlement avenue fits comfortably inside this bound.
pub const MAX_CROSS_SCAN: usize = 5;

/// Cobble lattice cell size in texels. One tile is two texels, so a cobble is
/// roughly one and a half to two tiles across.
pub const COBBLE_CELL: f32 = 3.8;

/// Dressed slab course height in texels (three tiles).
pub const SLAB_COURSE_TEXELS: i32 = 6;

/// A plaza must remain paved in this many of eight compass probes at radius
/// three/four. A wide straight avenue only fills the four along-street probes,
/// so it stays a street; a ragged central square fills most of the ring.
pub const PLAZA_INNER_MIN: u8 = 6;
pub const PLAZA_OUTER_MIN: u8 = 3;

const COBBLE_SEED: u64 = 0x00C0_BB1E_5EED_1234;
const SLAB_SEED: u64 = 0x0051_AB5E_ED12_3456;
const AGGREGATE_SEED: u64 = 0x00A5_FA17_5EED_9876;

/// Per-surface palette for the extra street materials. The body/lit/shadow
/// triple is shared with [`RoadSurface::palette`] so a bridge deck and the road
/// on both banks stay the same colour family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoadPalette {
    pub body: [u8; 3],
    pub lit: [u8; 3],
    pub shadow: [u8; 3],
    /// Joint between two stones/slabs. Always darker than the body.
    pub mortar: [u8; 3],
    /// Kerb stone on the outer edge of a paved/asphalt street.
    pub kerb: [u8; 3],
    /// Gutter strip just inside a kerb.
    pub gutter: [u8; 3],
    /// Polished centre / wheel band.
    pub worn: [u8; 3],
    /// Warm dressed-stone plaza face.
    pub plaza: [u8; 3],
    /// Cooler, harder setts used where streets meet.
    pub junction: [u8; 3],
}

/// Extra street materials for one physical surface.
pub fn palette(surface: RoadSurface) -> RoadPalette {
    let (body, lit, shadow) = surface.palette();
    match surface {
        RoadSurface::Trail => RoadPalette {
            body,
            lit,
            shadow,
            mortar: shadow,
            kerb: lit,
            gutter: shadow,
            worn: [154, 132, 98],
            plaza: [136, 116, 82],
            junction: [130, 112, 80],
        },
        RoadSurface::Dirt => RoadPalette {
            body,
            lit,
            shadow,
            mortar: shadow,
            kerb: lit,
            gutter: shadow,
            worn: [170, 142, 100],
            plaza: [150, 124, 86],
            junction: [136, 114, 80],
        },
        RoadSurface::Cart => RoadPalette {
            body,
            lit,
            shadow,
            mortar: shadow,
            kerb: lit,
            gutter: shadow,
            worn: [172, 154, 118],
            plaza: [154, 138, 108],
            junction: [140, 124, 100],
        },
        RoadSurface::Paved => RoadPalette {
            body,
            lit,
            shadow,
            mortar: [72, 72, 70],
            kerb: [178, 174, 160],
            gutter: [104, 102, 96],
            worn: [170, 166, 154],
            plaza: [188, 180, 160],
            junction: [108, 108, 106],
        },
        RoadSurface::Asphalt => RoadPalette {
            body,
            lit,
            shadow,
            mortar: [40, 42, 48],
            kerb: [178, 178, 170],
            gutter: [104, 104, 100],
            worn: [112, 114, 118],
            plaza: [128, 128, 126],
            junction: [58, 60, 66],
        },
        RoadSurface::Railway => RoadPalette {
            body,
            lit,
            shadow,
            mortar: [62, 60, 58],
            kerb: [140, 136, 124],
            gutter: shadow,
            worn: [146, 140, 126],
            plaza: [112, 108, 100],
            junction: [96, 92, 86],
        },
    }
}

/// True when the surface is built with a stone/concrete edge course.
#[inline]
pub const fn has_kerb(surface: RoadSurface) -> bool {
    matches!(surface, RoadSurface::Paved | RoadSurface::Asphalt)
}

/// Linear blend between two RGB colours, computed in integer-friendly float.
#[inline]
pub fn blend(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t).clamp(0.0, 255.0) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t).clamp(0.0, 255.0) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t).clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
fn hash01(x: i32, y: i32, salt: u64) -> f32 {
    let mut h = salt
        ^ (x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    ((h >> 40) as f32) / ((1u64 << 24) as f32)
}

/// Five-step stone tone in `-1.0..=1.0`. Quantised so a field of cobbles reads
/// as a hand-placed pixel-art palette instead of smooth noise.
#[inline]
fn stone_tone(a: i32, b: i32, salt: u64) -> f32 {
    let step = (hash01(a, b, salt) * 5.0).floor().clamp(0.0, 4.0) as f32;
    step * 0.5 - 1.0
}

/// One sampled cobble texel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StoneSample {
    /// False where the texel falls in a mortar gap.
    pub stone: bool,
    /// Quantised stone tone in `-1.0..=1.0`.
    pub tone: f32,
    /// `1` lit top/left edge, `-1` shadowed bottom/right edge, `0` flat face.
    pub bevel: i8,
    /// Stable stone identity, used by tests to prove neighbours differ.
    pub cell: i32,
}

impl StoneSample {
    pub const MORTAR: Self = Self {
        stone: false,
        tone: 0.0,
        bevel: 0,
        cell: 0,
    };
}

/// Sample the irregular cobble lattice at a world texel coordinate.
///
/// The nearest jittered stone centre wins. Stones are slightly flattened,
/// centres move inside their cell and radii vary, so both mortar gaps and
/// stone silhouettes wander across tiles. A 3x3 cell search is the hard bound.
pub fn cobble_texel(tx: i32, ty: i32) -> StoneSample {
    let fx = tx as f32 / COBBLE_CELL;
    let fy = ty as f32 / COBBLE_CELL;
    let gx = fx.floor() as i32;
    let gy = fy.floor() as i32;

    let mut best = f32::MAX;
    let mut best_cx = 0;
    let mut best_cy = 0;
    let mut best_dx = 0.0_f32;
    let mut best_dy = 0.0_f32;
    for oy in -1..=1 {
        for ox in -1..=1 {
            let cx = gx + ox;
            let cy = gy + oy;
            let jx = 0.15 + 0.70 * hash01(cx, cy, COBBLE_SEED);
            let jy = 0.15 + 0.70 * hash01(cx, cy, COBBLE_SEED ^ 0x9E37_79B9);
            let radius = 0.40 + 0.12 * hash01(cx, cy, COBBLE_SEED ^ 0x51A7_9E37);
            let dx = fx - (cx as f32 + jx);
            let dy = fy - (cy as f32 + jy);
            // Slightly oval cobbles read as laid stone rather than polka dots.
            let d = (dx * dx + dy * dy * 1.12).sqrt() / radius;
            if d < best {
                best = d;
                best_cx = cx;
                best_cy = cy;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }

    if best > 1.0 {
        return StoneSample::MORTAR;
    }
    let cell = best_cx.wrapping_mul(73_856_093) ^ best_cy.wrapping_mul(19_349_663);
    let bevel = if best > 0.80 {
        // Light falls from the north-west, matching the terrain lip.
        if best_dx + best_dy < 0.0 {
            1
        } else {
            -1
        }
    } else {
        0
    };
    StoneSample {
        stone: true,
        tone: stone_tone(best_cx, best_cy, COBBLE_SEED ^ 0x00C0_FFEE),
        bevel,
        cell,
    }
}

/// One sampled dressed-slab texel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlabSample {
    /// True on a horizontal course joint or a vertical slab joint.
    pub seam: bool,
    /// Quantised slab tone in `-1.0..=1.0`.
    pub tone: f32,
    /// `1` lit top/left bevel, `-1` shadowed bottom/right bevel.
    pub bevel: i8,
    pub course: i32,
    pub slab: i32,
}

/// Sample staggered ashlar courses in world texel space.
///
/// Courses are three tiles high with one-texel joints. Slab length and the
/// course offset are hashed per course, so vertical joints stagger like real
/// masonry instead of forming a screen-space grid.
pub fn slab_texel(tx: i32, ty: i32) -> SlabSample {
    let course = ty.div_euclid(SLAB_COURSE_TEXELS);
    let row = ty.rem_euclid(SLAB_COURSE_TEXELS);
    let width = match (hash01(course, 0, SLAB_SEED) * 3.0) as i32 {
        0 => 8,
        1 => 10,
        _ => 12,
    };
    let offset = (hash01(course, 1, SLAB_SEED) * width as f32) as i32;
    let shifted = tx + offset;
    let slab = shifted.div_euclid(width);
    let col = shifted.rem_euclid(width);

    let seam = row == 0 || col == 0;
    let tone = if seam {
        0.0
    } else {
        stone_tone(course, slab, SLAB_SEED ^ 0x00AB_CDEF)
    };
    let bevel = if seam {
        0
    } else if row == 1 || col == 1 {
        1
    } else if row == SLAB_COURSE_TEXELS - 1 || col == width - 1 {
        -1
    } else {
        0
    };

    SlabSample {
        seam,
        tone,
        bevel,
        course,
        slab,
    }
}

/// One sampled asphalt texel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AggregateSample {
    /// High-frequency aggregate grain in `0.0..1.0`.
    pub speck: f32,
    /// Low-frequency patch tone in `0.0..1.0`.
    pub patch: f32,
}

/// Aggregate over a dark binder. The patch term varies over roughly two
/// tiles, the speck term over single texels: enough to break a flat grey
/// stripe without turning into television static.
pub fn asphalt_texel(tx: i32, ty: i32) -> AggregateSample {
    let speck = hash01(tx, ty, AGGREGATE_SEED);
    let patch = hash01(tx.div_euclid(4), ty.div_euclid(4), AGGREGATE_SEED ^ 0x00A5_5A5A);
    AggregateSample { speck, patch }
}

/// How a road tile participates in the settlement's open space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoadPlacement {
    /// An ordinary street: pattern follows the cross-section.
    Street,
    /// A bend, T-junction or crossroads: a slightly cooler, harder tone so the
    /// join reads as a place where traffic turns.
    Junction,
    /// Open central square: warm dressed slabs instead of small cobbles.
    Plaza,
}

/// Classify a road tile from its cardinal connections and two ring probes.
///
/// `ring_inner`/`ring_outer` count paved tiles among eight compass probes at
/// radius 3 and 4. A straight avenue has only the along-street probes paved;
/// a ragged plaza fills the ring. The result is pure so the classification is
/// testable without rendering.
#[inline]
pub fn placement(connections: u8, ring_inner: u8, ring_outer: u8) -> RoadPlacement {
    if ring_inner >= PLAZA_INNER_MIN && ring_outer >= PLAZA_OUTER_MIN {
        RoadPlacement::Plaza
    } else if connections >= 3 {
        RoadPlacement::Junction
    } else {
        RoadPlacement::Street
    }
}

/// Cross-section of a straight-ish street at one tile.
///
/// `first` is the world coordinate of the low kerb (west for a vertical
/// street, north for a horizontal one) and `width` is the contiguous paved
/// width in tiles. `edge_lo`/`edge_hi` say whether this tile touches that
/// kerb. The scan that builds this is capped by [`MAX_CROSS_SCAN`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreetCross {
    pub first: f32,
    pub width: f32,
    pub vertical: bool,
    pub edge_lo: bool,
    pub edge_hi: bool,
}

impl StreetCross {
    /// Normalised lateral position (`0` low kerb, `1` high kerb) of a texel.
    #[inline]
    pub fn t(&self, tile: usize, sx: usize, sy: usize) -> f32 {
        let coord = if self.vertical {
            tile as f32 + (sx as f32 + 0.5) * 0.5
        } else {
            tile as f32 + (sy as f32 + 0.5) * 0.5
        };
        ((coord - self.first) / self.width.max(0.5)).clamp(0.0, 1.0)
    }
}

/// Role of one texel in a kerbed street edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeTexel {
    None,
    /// Light stone/concrete edge course.
    Kerb,
    /// Darker gutter immediately inside the kerb.
    Gutter,
}

/// Pick the kerb/gutter role of a texel.
///
/// `lo`/`hi` say that the tile touches the low/high verge on the cross-section
/// axis. A gutter is only carved when the street is at least three tiles wide,
/// so a narrow lane still has a readable stone body.
#[inline]
pub fn edge_texel(
    lo: bool,
    hi: bool,
    vertical: bool,
    sx: usize,
    sy: usize,
    width: f32,
) -> EdgeTexel {
    let (lo_side, hi_side) = if vertical {
        (sx == 0, sx == 1)
    } else {
        (sy == 0, sy == 1)
    };
    if lo && lo_side {
        return EdgeTexel::Kerb;
    }
    if hi && hi_side {
        return EdgeTexel::Kerb;
    }
    if width >= 3.0 {
        // The texel on the inner half of an edge tile is the gutter.
        if lo && hi_side && !hi {
            return EdgeTexel::Gutter;
        }
        if hi && lo_side && !lo {
            return EdgeTexel::Gutter;
        }
    }
    EdgeTexel::None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_bright(c: [u8; 3]) -> f32 {
        c[0] as f32 * 0.299 + c[1] as f32 * 0.587 + c[2] as f32 * 0.114
    }

    #[test]
    fn road_stone_palettes_have_kerb_mortar_and_worn_contrast() {
        for surface in [RoadSurface::Paved, RoadSurface::Asphalt] {
            let pal = palette(surface);
            assert!(has_kerb(surface));
            assert!(
                is_bright(pal.kerb) > is_bright(pal.body) + 18.0,
                "{surface:?} kerb must be a light edge course"
            );
            assert!(
                is_bright(pal.mortar) < is_bright(pal.body) - 8.0,
                "{surface:?} mortar must sit darker than the body"
            );
            assert!(
                is_bright(pal.worn) >= is_bright(pal.body),
                "{surface:?} worn centre must not darken the surface"
            );
            assert!(is_bright(pal.plaza) > is_bright(pal.junction));
        }
        // Primitive surfaces do not get a stone kerb or dressed plaza.
        assert!(!has_kerb(RoadSurface::Trail));
        assert!(!has_kerb(RoadSurface::Dirt));
        assert!(!has_kerb(RoadSurface::Cart));
        assert!(!has_kerb(RoadSurface::Railway));
        // Every surface still exposes a complete palette.
        for surface in RoadSurface::ALL {
            let pal = palette(surface);
            assert_ne!(pal.mortar, pal.kerb);
            assert_ne!(pal.worn, pal.shadow);
        }
    }

    #[test]
    fn cobbles_are_irregular_and_leave_mortar_gaps() {
        let mut stones = 0usize;
        let mut cells = std::collections::BTreeSet::new();
        let mut tones = std::collections::BTreeSet::new();
        let mut bevels = std::collections::BTreeSet::new();
        for ty in 0..64 {
            for tx in 0..64 {
                let s = cobble_texel(tx, ty);
                assert_eq!(s, cobble_texel(tx, ty), "cobble must be deterministic");
                if s.stone {
                    stones += 1;
                    cells.insert(s.cell);
                    tones.insert((s.tone * 2.0) as i32);
                    bevels.insert(s.bevel);
                }
            }
        }
        let total = 64 * 64;
        assert!(
            stones * 100 / total >= 50 && stones * 100 / total <= 88,
            "cobble coverage {}% leaves either no mortar or no stone",
            stones * 100 / total
        );
        assert!(total - stones >= total / 10, "mortar gaps are too rare");
        assert!(cells.len() >= 200, "cobbles repeat as a coarse grid");
        assert!(tones.len() >= 4, "stone tones lack palette variation");
        assert!(bevels.contains(&1) && bevels.contains(&-1));
    }

    #[test]
    fn cobble_pattern_is_not_tile_aligned() {
        // A 2x2-texel tile checker would repeat with period two. Count how many
        // adjacent texel pairs differ; the jittered lattice must be far from a
        // checkerboard.
        let mut different = 0usize;
        let mut pairs = 0usize;
        for ty in 0..32 {
            for tx in 0..31 {
                let a = cobble_texel(tx, ty);
                let b = cobble_texel(tx + 1, ty);
                pairs += 1;
                if a.stone != b.stone || (a.stone && b.stone && a.cell != b.cell) {
                    different += 1;
                }
            }
        }
        assert!(
            different * 100 / pairs >= 20,
            "cobble seams follow tile edges ({different}/{pairs} differing pairs)"
        );
    }

    #[test]
    fn slab_courses_stagger_and_keep_seams_continuous() {
        let mut seams = 0usize;
        let mut faces = 0usize;
        let mut tones = std::collections::BTreeSet::new();
        for ty in 0..60 {
            for tx in 0..60 {
                let s = slab_texel(tx, ty);
                assert_eq!(s, slab_texel(tx, ty));
                if s.seam {
                    seams += 1;
                } else {
                    faces += 1;
                    tones.insert((s.tone * 2.0) as i32);
                }
            }
        }
        let total = 60 * 60;
        assert!(
            seams * 100 / total >= 18 && seams * 100 / total <= 45,
            "slab joints cover {}% of the surface",
            seams * 100 / total
        );
        assert!(faces > seams);
        assert!(tones.len() >= 4);

        // Horizontal course joints are continuous rows every six texels.
        for ty in 0..30i32 {
            let row = ty.rem_euclid(SLAB_COURSE_TEXELS);
            for tx in 0..20i32 {
                if row == 0 {
                    assert!(slab_texel(tx, ty).seam, "course joint is not continuous");
                }
            }
        }
        // A vertical joint spans the whole course (except its top joint row).
        let mut vertical_joints = 0usize;
        for tx in 0..48i32 {
            let s = slab_texel(tx, 2);
            if s.seam {
                vertical_joints += 1;
                for ty in 2..SLAB_COURSE_TEXELS {
                    assert!(
                        slab_texel(tx, ty).seam,
                        "vertical joint at {tx} breaks inside its course"
                    );
                }
            }
        }
        assert!(vertical_joints >= 4, "no vertical slab joints in 48 texels");
        // Consecutive courses use different slab lengths/offsets, so their
        // vertical joints do not all line up.
        let course_a: Vec<bool> = (0..32).map(|tx| slab_texel(tx, 2).seam).collect();
        let course_b: Vec<bool> = (0..32).map(|tx| slab_texel(tx, 8).seam).collect();
        assert_ne!(course_a, course_b);
    }

    #[test]
    fn asphalt_aggregate_is_sparse_and_deterministic() {
        let mut light = 0usize;
        let mut dark = 0usize;
        let mut total = 0usize;
        let mut patches = std::collections::BTreeSet::new();
        for ty in 0..64 {
            for tx in 0..64 {
                let a = asphalt_texel(tx, ty);
                assert_eq!(a, asphalt_texel(tx, ty));
                total += 1;
                if a.speck > 0.93 {
                    light += 1;
                }
                if a.speck < 0.04 {
                    dark += 1;
                }
                patches.insert((a.patch * 8.0) as i32);
            }
        }
        assert!(light > 100 && dark > 60, "aggregate lacks both light and dark chips");
        assert!(light < total / 8 && dark < total / 8, "aggregate is too noisy");
        assert!(patches.len() >= 6, "asphalt patch tone is too flat");
    }

    #[test]
    fn plaza_probe_ignores_a_wide_avenue_and_finds_the_square() {
        // Straight avenue: only the four along-street probes are paved.
        assert_eq!(placement(2, 4, 2), RoadPlacement::Street);
        // Wide asphalt avenue: inner ring can fill, outer ring cannot.
        assert_eq!(placement(2, 8, 2), RoadPlacement::Street);
        // Central square fills both rings.
        assert_eq!(placement(2, 8, 7), RoadPlacement::Plaza);
        assert_eq!(placement(1, 6, 4), RoadPlacement::Plaza);
        // T-junction and crossroads are junctions, not squares.
        assert_eq!(placement(3, 6, 2), RoadPlacement::Junction);
        assert_eq!(placement(4, 4, 2), RoadPlacement::Junction);
    }

    #[test]
    fn street_cross_section_is_bounded_and_centred() {
        let cross = StreetCross {
            first: 10.0,
            width: 4.0,
            vertical: true,
            edge_lo: true,
            edge_hi: false,
        };
        let ts: Vec<f32> = (10..14)
            .flat_map(|x| [cross.t(x, 0, 0), cross.t(x, 1, 0)])
            .collect();
        assert!(ts.iter().all(|t| (0.0..=1.0).contains(t)));
        assert!(ts.windows(2).all(|w| w[0] <= w[1]));
        assert!((ts[0] < 0.2) && (ts[ts.len() - 1] > 0.8));
        assert!((cross.t(11, 1, 0) - 0.5).abs() < 0.2);
        assert!(MAX_CROSS_SCAN >= 4);
    }

    #[test]
    fn kerb_and_gutter_roles_follow_the_cross_section() {
        // West edge tile of a four-tile-wide vertical street.
        assert_eq!(edge_texel(true, false, true, 0, 0, 4.0), EdgeTexel::Kerb);
        assert_eq!(edge_texel(true, false, true, 1, 0, 4.0), EdgeTexel::Gutter);
        // East edge tile mirrors it.
        assert_eq!(edge_texel(false, true, true, 1, 1, 4.0), EdgeTexel::Kerb);
        assert_eq!(edge_texel(false, true, true, 0, 1, 4.0), EdgeTexel::Gutter);
        // A two-tile lane has no room for a gutter.
        assert_eq!(edge_texel(true, false, true, 1, 0, 2.0), EdgeTexel::None);
        // Interior tiles and horizontal streets work the same way.
        assert_eq!(edge_texel(false, false, true, 0, 0, 4.0), EdgeTexel::None);
        assert_eq!(edge_texel(true, false, false, 0, 0, 4.0), EdgeTexel::Kerb);
        assert_eq!(edge_texel(true, false, false, 0, 1, 4.0), EdgeTexel::Gutter);
    }
}
