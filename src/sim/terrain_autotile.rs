//! Derived autotile language for roads, shorelines and cliff faces.
//!
//! Everything in this module is a *pure function of the live world*: masks are
//! derived from the eight neighbouring tiles every time they are needed, so no
//! new saved field is introduced and old saves load with the full language.
//!
//! Three mappings share the same 8-neighbour bit order:
//!
//! * [`RoadTile`] — the classic 15-cardinal-mask road set. Masks 1..=15 are
//!   the connected pieces (end, straight, turn, T, crossroads); mask 0 is the
//!   isolated fallback. Missing diagonals add corner pieces at turns,
//!   T-junctions and crossroads, and dead ends carry two rounded outer caps.
//!   47 distinct road variants are possible.
//! * [`BorderTile`] — KeeperRL-style connection/corner/border mapping used for
//!   coast/shore rims and for wall/cliff runs. It records same-class cardinal
//!   connections, class-change border edges, convex outer corners and concave
//!   inner corners.
//! * [`WallTrim`] — the render-facing projection of the cliff mapping: which
//!   end of a visible wall run is capped and whether an extra border lip is
//!   needed at a corner.
//!
//! The road table is built once at compile time (`const`), so a lookup is one
//! array index. No mask search, allocation or RNG happens per tile.

// The public surface is a small rendering language: some accessors are only
// used by the render passes and their tests, and are kept for future camera
// tiers in the same way as `terrain_25d`.
#![allow(dead_code)]

use crate::sim::planet::{Planet, RoadSurface, GRID_H, GRID_W, ROAD_TILE_MIN};
use crate::sim::terrain_25d::{classify_side, SunLight, WallDir};

// ---------------------------------------------------------------------------
// Bit vocabulary
// ---------------------------------------------------------------------------

/// Cardinal road/shore connection: north.
pub const SIDE_N: u8 = 1 << 0;
/// Cardinal road/shore connection: east.
pub const SIDE_E: u8 = 1 << 1;
/// Cardinal road/shore connection: south.
pub const SIDE_S: u8 = 1 << 2;
/// Cardinal road/shore connection: west.
pub const SIDE_W: u8 = 1 << 3;
/// All four cardinal directions.
pub const SIDE_ALL: u8 = SIDE_N | SIDE_E | SIDE_S | SIDE_W;

/// Diagonal corner: north-east.
pub const CORNER_NE: u8 = 1 << 0;
/// Diagonal corner: south-east.
pub const CORNER_SE: u8 = 1 << 1;
/// Diagonal corner: south-west.
pub const CORNER_SW: u8 = 1 << 2;
/// Diagonal corner: north-west.
pub const CORNER_NW: u8 = 1 << 3;
/// All four diagonal corners.
pub const CORNER_ALL: u8 = CORNER_NE | CORNER_SE | CORNER_SW | CORNER_NW;

/// Number of possible 8-neighbour masks. The lookup table is exactly this
/// size; a lookup can never scan neighbours or grow with the map.
pub const NEIGHBOUR_MASKS: usize = 256;
/// Connected cardinal road masks (everything except the isolated fallback).
pub const ROAD_CONNECTED_MASKS: usize = 15;
/// Distinct painted road variants: 16 base + 31 corner pieces.
pub const ROAD_VARIANTS: usize = 47;

/// Neighbour coordinates around a tile, in bit order. Cardinal bits come from
/// the low nibble of an 8-neighbour mask, diagonals from the high nibble.
const NEIGHBOUR_OFFSETS: [(i32, i32); 8] = [
    (0, -1),  // N  (bit 0)
    (1, -1),  // NE (bit 4)
    (1, 0),   // E  (bit 1)
    (1, 1),   // SE (bit 5)
    (0, 1),   // S  (bit 2)
    (-1, 1),  // SW (bit 6)
    (-1, 0),  // W  (bit 3)
    (-1, -1), // NW (bit 7)
];

/// Bit of an 8-neighbour mask for a direction index in `NEIGHBOUR_OFFSETS`.
const NEIGHBOUR_BITS: [u8; 8] = [
    SIDE_N,
    CORNER_NE << 4,
    SIDE_E,
    CORNER_SE << 4,
    SIDE_S,
    CORNER_SW << 4,
    SIDE_W,
    CORNER_NW << 4,
];

/// Wrap the cylinder horizontally and clamp at the poles, exactly like the
/// rest of the simulation. Kept local to the module so every mask agrees.
#[inline]
pub fn neighbour_tile(x: usize, y: usize, dir: usize) -> (usize, usize) {
    let (dx, dy) = NEIGHBOUR_OFFSETS[dir & 7];
    let nx = (x as i32 + dx).rem_euclid(GRID_W as i32) as usize;
    let ny = (y as i32 + dy).clamp(0, GRID_H as i32 - 1) as usize;
    (nx, ny)
}

#[inline]
const fn diag_adjacent_cardinals(corner: u8) -> (u8, u8) {
    match corner {
        CORNER_NE => (SIDE_N, SIDE_E),
        CORNER_SE => (SIDE_E, SIDE_S),
        CORNER_SW => (SIDE_S, SIDE_W),
        CORNER_NW => (SIDE_W, SIDE_N),
        _ => (0, 0),
    }
}

// ---------------------------------------------------------------------------
// Road autotiles
// ---------------------------------------------------------------------------

/// One resolved road autotile.
///
/// `mask` is the 4-bit cardinal connection mask. `corners` holds the
/// connection-corner pieces (missing diagonals between two connected arms) and
/// `outer` holds convex outside corners used to round turns and dead ends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RoadTile {
    pub mask: u8,
    pub corners: u8,
    pub outer: u8,
    /// Canonical painted variant: `mask | corners << 4` (0..=255).
    pub key: u8,
    /// Cardinal connection count, cached so renderers never popcount.
    pub connections: u8,
}

impl RoadTile {
    /// Isolated fallback: a single road tile with no cardinal neighbours.
    /// All four outside corners are rounded so it reads as a dab of surface.
    pub const ISOLATED: Self = Self {
        mask: 0,
        corners: 0,
        outer: CORNER_ALL,
        key: 0,
        connections: 0,
    };

    #[inline]
    pub const fn is_isolated(self) -> bool {
        self.mask == 0
    }

    #[inline]
    pub const fn is_dead_end(self) -> bool {
        self.connections == 1
    }

    #[inline]
    pub const fn is_straight(self) -> bool {
        self.mask == (SIDE_N | SIDE_S) || self.mask == (SIDE_E | SIDE_W)
    }

    #[inline]
    pub const fn is_turn(self) -> bool {
        self.connections == 2 && !self.is_straight()
    }

    #[inline]
    pub const fn is_t_junction(self) -> bool {
        self.connections == 3
    }

    #[inline]
    pub const fn is_crossroads(self) -> bool {
        self.mask == SIDE_ALL
    }

    #[inline]
    pub const fn connects(self, side: u8) -> bool {
        self.mask & side != 0
    }

    #[inline]
    pub const fn has_corner(self, corner: u8) -> bool {
        self.corners & corner != 0
    }

    #[inline]
    pub const fn has_outer(self, corner: u8) -> bool {
        self.outer & corner != 0
    }
}

/// Resolve a road tile from a full 8-neighbour mask.
///
/// The low nibble is the cardinal mask (N/E/S/W). The high nibble is the
/// diagonal mask (NE/SE/SW/NW). The function is `const` so the public table is
/// generated at compile time, not on first use.
pub const fn road_tile_from_mask(neighbours: u8) -> RoadTile {
    let mask = neighbours & SIDE_ALL;
    let diagonals = (neighbours >> 4) & CORNER_ALL;

    // Connected arms meeting at a missing diagonal leave a notch. A corner
    // piece fills it, which is what turns a blocky L/T/+ into a road elbow.
    let mut corners = 0u8;
    let mut i = 0u8;
    while i < 4 {
        let corner = 1u8 << i;
        let (a, b) = diag_adjacent_cardinals(corner);
        if diagonals & corner == 0 && mask & a != 0 && mask & b != 0 {
            corners |= corner;
        }
        i += 1;
    }

    // Outer corners describe the convex silhouette of the road footprint, so
    // the renderer can round the *outside* of an end, bend, T-stem or
    // singleton without cutting into an arm.
    let mut outer = 0u8;
    let mut connections = 0u8;
    let mut side = 0u8;
    while side < 4 {
        if mask & (1u8 << side) != 0 {
            connections += 1;
        }
        side += 1;
    }
    let mut j = 0u8;
    while j < 4 {
        let corner = 1u8 << j;
        let (a, b) = diag_adjacent_cardinals(corner);
        let touches = (mask & a != 0) as u8 + (mask & b != 0) as u8;
        let outside = if diagonals & corner != 0 {
            false
        } else {
            match connections {
                // A lone tile rounds on all four corners instead of being a
                // perfect little square.
                0 => true,
                // Dead end: round the two corners opposite the entering arm.
                1 => touches == 0,
                // Bend: the convex outside is between the two absent arms.
                2 => touches == 0,
                // T-junction: the stem has two outer corners where exactly
                // one arm meets the missing side.
                3 => touches == 1,
                // Crossroads is fully enclosed; its corners are connection
                // pieces, not outside rounding.
                _ => false,
            }
        };
        if outside {
            outer |= corner;
        }
        j += 1;
    }

    RoadTile {
        mask,
        corners,
        outer,
        key: mask | (corners << 4),
        connections,
    }
}

const fn build_road_lookup() -> [RoadTile; NEIGHBOUR_MASKS] {
    let mut table = [RoadTile::ISOLATED; NEIGHBOUR_MASKS];
    let mut i = 0usize;
    while i < NEIGHBOUR_MASKS {
        table[i] = road_tile_from_mask(i as u8);
        i += 1;
    }
    table
}

/// Compile-time lookup table: 256 neighbour masks -> road tile. A lookup is a
/// single bounds-check-free index after masking.
pub const ROAD_LOOKUP: [RoadTile; NEIGHBOUR_MASKS] = build_road_lookup();

/// The 15-mask + corner lookup for one physical surface. The surface does not
/// change the topology, but keeping it in the resolved value makes every call
/// site (and every test) explicit about the material being drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoadAutotile {
    pub surface: RoadSurface,
    pub tile: RoadTile,
}

#[inline]
pub const fn road_autotile(surface: RoadSurface, neighbours: u8) -> RoadAutotile {
    RoadAutotile {
        surface,
        tile: ROAD_LOOKUP[(neighbours & 0xFF) as usize],
    }
}

#[inline]
pub const fn road_tile(neighbours: u8) -> RoadTile {
    ROAD_LOOKUP[(neighbours & 0xFF) as usize]
}

// ---------------------------------------------------------------------------
// Border mapping (coast / wall / cliff)
// ---------------------------------------------------------------------------

/// KeeperRL-style border tile.
///
/// `mask` is the set of cardinal sides that continue the *same* class.
/// `border` is the complementary set: sides where the class changes and a
/// border/rim must be painted. `corners` are convex outer corners of the
/// opposite class (a shoreline tip); `inner` are concave corners where the
/// opposite class only clips one diagonal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BorderTile {
    pub mask: u8,
    pub border: u8,
    pub corners: u8,
    pub inner: u8,
    pub key: u8,
    pub connections: u8,
}

impl BorderTile {
    pub const NONE: Self = Self {
        mask: 0,
        border: 0,
        corners: 0,
        inner: 0,
        key: 0,
        connections: 0,
    };

    #[inline]
    pub const fn connects(self, side: u8) -> bool {
        self.mask & side != 0
    }

    #[inline]
    pub const fn is_border(self, side: u8) -> bool {
        self.border & side != 0
    }

    #[inline]
    pub const fn has_corner(self, corner: u8) -> bool {
        self.corners & corner != 0
    }

    #[inline]
    pub const fn has_inner(self, corner: u8) -> bool {
        self.inner & corner != 0
    }

    #[inline]
    pub const fn has_extra_border(self) -> bool {
        self.corners != 0 || self.inner != 0
    }
}

/// Resolve a border tile from the feature-class occupancy of the eight
/// neighbours. The feature is water for a coast and "drops away" for a cliff;
/// `self_is_same` says whether the centre tile itself belongs to that feature
/// class. The returned `mask` is always the same-class connection set.
pub const fn border_tile_from_mask(neighbours: u8, self_is_same: bool) -> BorderTile {
    let raw = if self_is_same {
        neighbours
    } else {
        !neighbours
    };
    let mask = raw & SIDE_ALL;
    let diagonals = (raw >> 4) & CORNER_ALL;

    let mut corners = 0u8;
    let mut inner = 0u8;
    let mut i = 0u8;
    while i < 4 {
        let corner = 1u8 << i;
        let (a, b) = diag_adjacent_cardinals(corner);
        if diagonals & corner == 0 {
            let ca = mask & a != 0;
            let cb = mask & b != 0;
            if !ca && !cb {
                corners |= corner;
            } else if ca && cb {
                inner |= corner;
            }
        }
        i += 1;
    }

    let mut connections = 0u8;
    let mut side = 0u8;
    while side < 4 {
        if mask & (1u8 << side) != 0 {
            connections += 1;
        }
        side += 1;
    }

    BorderTile {
        mask,
        border: (!mask) & SIDE_ALL,
        corners,
        inner,
        key: mask | (corners << 4),
        connections,
    }
}

/// Border mapping for a shoreline tile. `raw` neighbours are water (biome
/// water or a river tile); the centre's class decides whether the result
/// describes the land rim or the water-side surf line.
pub fn coast_border(planet: &Planet, x: usize, y: usize) -> BorderTile {
    let raw = neighbour_mask(planet, x, y, |p, idx| {
        p.biome[idx].is_water() || p.river[idx]
    });
    let idx = y.min(GRID_H - 1) * GRID_W + (x % GRID_W);
    let self_water = planet.biome[idx].is_water() || planet.river[idx];
    border_tile_from_mask(raw, self_water)
}

/// Border mapping for a cliff/wall tile. Cardinal bits mark neighbours that
/// are lower by at least a slope step, i.e. the sides where this column drops
/// away and can expose a wall.
pub fn cliff_border(planet: &Planet, x: usize, y: usize) -> BorderTile {
    let idx = y.min(GRID_H - 1) * GRID_W + (x % GRID_W);
    let self_h = planet.elevation[idx];
    let raw = neighbour_mask(planet, x, y, |p, nidx| {
        self_h - p.elevation[nidx] >= crate::sim::terrain_25d::SLOPE_DROP
    });
    border_tile_from_mask(raw, true)
}

/// Which end of one visible wall run needs a cap / extra border. This is the
/// render projection of [`cliff_border`]: the wall keeps its autotiled corner
/// and border information instead of being drawn as one more hard rectangle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WallTrim {
    pub start_cap: bool,
    pub end_cap: bool,
    pub extra_border: bool,
}

impl WallTrim {
    pub const NONE: Self = Self {
        start_cap: false,
        end_cap: false,
        extra_border: false,
    };
}

/// True when a column exposes its south/east wall. Mirrors
/// [`crate::sim::terrain_25d::classify_side`] without touching any frame state.
fn side_is_exposed(planet: &Planet, x: usize, y: usize, dir: WallDir) -> bool {
    let idx = y.min(GRID_H - 1) * GRID_W + (x % GRID_W);
    let (nx, ny) = match dir {
        WallDir::South => (x % GRID_W, (y + 1).min(GRID_H - 1)),
        WallDir::East => ((x + 1) % GRID_W, y.min(GRID_H - 1)),
    };
    let nidx = ny * GRID_W + nx;
    classify_side(
        planet.elevation[idx],
        planet.elevation[nidx],
        planet.biome[idx].is_water(),
        planet.biome[nidx].is_water(),
        SunLight::DEFAULT,
        dir,
    )
    .exposed
}

/// Wall trim for the south or east face of a column.
///
/// A wall run is capped where the adjacent column in the run direction does
/// not expose the same face. That end condition is the wall/cliff "border";
/// `extra_border` marks the corner lip where a run turns from one face to the
/// other. The result is derived every frame from a handful of tiles, never
/// stored in the save.
pub fn wall_trim(planet: &Planet, x: usize, y: usize, dir: WallDir) -> WallTrim {
    let (sx, sy, ex, ey) = match dir {
        WallDir::South => (x as i32 - 1, y as i32, x as i32 + 1, y as i32),
        WallDir::East => (x as i32, y as i32 - 1, x as i32, y as i32 + 1),
    };
    let start_cap = !side_is_exposed(
        planet,
        sx.rem_euclid(GRID_W as i32) as usize,
        sy.clamp(0, GRID_H as i32 - 1) as usize,
        dir,
    );
    let end_cap = !side_is_exposed(
        planet,
        ex.rem_euclid(GRID_W as i32) as usize,
        ey.clamp(0, GRID_H as i32 - 1) as usize,
        dir,
    );
    // A wall corner is where this run ends and the perpendicular cliff border
    // wraps around it; the baked edge also marks an extra border lip.
    let edge = cliff_border(planet, x, y);
    WallTrim {
        start_cap,
        end_cap,
        extra_border: start_cap || end_cap || edge.has_extra_border(),
    }
}

// ---------------------------------------------------------------------------
// World sampling
// ---------------------------------------------------------------------------

/// Byte-wide 8-neighbour mask. `test` receives the planet and the neighbour
/// index and answers whether that neighbour belongs to the desired class.
pub fn neighbour_mask<F>(planet: &Planet, x: usize, y: usize, mut test: F) -> u8
where
    F: FnMut(&Planet, usize) -> bool,
{
    let x = x % GRID_W;
    let y = y.min(GRID_H - 1);
    let mut bits = 0u8;
    for dir in 0..8 {
        let (nx, ny) = neighbour_tile(x, y, dir);
        if test(planet, ny * GRID_W + nx) {
            bits |= NEIGHBOUR_BITS[dir];
        }
    }
    bits
}

/// A road connection is an ordinary road tile *or* an explicit bridge/ford.
/// Counting crossings is what makes the last land tile on each bank resolve a
/// road arm toward the span instead of rounding off into a dead end.
#[inline]
pub fn road_connected(planet: &Planet, x: usize, y: usize) -> bool {
    let x = x % GRID_W;
    let y = y.min(GRID_H - 1);
    let idx = y * GRID_W + x;
    planet.road[idx] >= ROAD_TILE_MIN || planet.crossing[idx] != 0
}

/// Full 8-neighbour road mask for one tile, including bridge/ford connections.
pub fn road_neighbour_mask(planet: &Planet, x: usize, y: usize) -> u8 {
    neighbour_mask(planet, x, y, |p, idx| {
        road_connected(p, idx % GRID_W, idx / GRID_W)
    })
}

/// Resolve the road autotile for a real world tile.
pub fn road_tile_at(planet: &Planet, x: usize, y: usize) -> RoadTile {
    road_tile(road_neighbour_mask(planet, x, y))
}

/// Resolve the road autotile for one of the six road surfaces.
pub fn road_autotile_at(planet: &Planet, x: usize, y: usize, surface: RoadSurface) -> RoadAutotile {
    road_autotile(surface, road_neighbour_mask(planet, x, y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::planet::Biome;
    use std::collections::BTreeSet;
    use std::time::{Duration, Instant};

    fn road(mask: u8, diagonals: u8) -> RoadTile {
        road_tile_from_mask(mask | (diagonals << 4))
    }

    #[test]
    fn road_lookup_covers_all_256_neighbour_masks() {
        assert_eq!(ROAD_LOOKUP.len(), NEIGHBOUR_MASKS);
        let mut variants = BTreeSet::new();
        for raw in 0..=255u8 {
            let tile = road_tile(raw);
            assert_eq!(tile.mask, raw & SIDE_ALL);
            // Every lookup round-trips through the const table.
            assert_eq!(tile, ROAD_LOOKUP[raw as usize]);
            // Corners only exist on pixels with both adjacent arms connected.
            for bit in 0..4u8 {
                let corner = 1u8 << bit;
                if tile.has_corner(corner) {
                    let (a, b) = diag_adjacent_cardinals(corner);
                    assert!(tile.connects(a) && tile.connects(b));
                    assert_eq!((raw >> 4) & corner, 0);
                }
                if tile.has_outer(corner) {
                    assert_eq!((raw >> 4) & corner, 0);
                }
            }
            variants.insert(tile.key);
        }
        assert_eq!(
            variants.len(),
            ROAD_VARIANTS,
            "road language must expose 47 painted variants"
        );
    }

    #[test]
    fn road_corners_turns_t_junctions_crossroads_and_dead_ends() {
        // Straight: no corner pieces, two open sides.
        let straight = road(SIDE_N | SIDE_S, 0);
        assert_eq!(straight.corners, 0);
        assert!(straight.is_straight());
        assert_eq!(straight.outer, 0);

        // Turn (N+E): one connection corner at NE and one rounded outside SW.
        let turn = road(SIDE_N | SIDE_E, 0);
        assert!(turn.is_turn());
        assert_eq!(turn.corners, CORNER_NE);
        assert_eq!(turn.outer, CORNER_SW);

        // Turn with the diagonal already carrying road: no corner piece.
        let turn_filled = road(SIDE_N | SIDE_E, CORNER_NE);
        assert_eq!(turn_filled.corners, 0);
        assert_eq!(turn.outer, CORNER_SW);

        // T (N+E+S): two connection corners at NE and SE, and two outer
        // corners on the missing-west stem (NW, SW).
        let tee = road(SIDE_N | SIDE_E | SIDE_S, 0);
        assert!(tee.is_t_junction());
        assert_eq!(tee.corners, CORNER_NE | CORNER_SE);
        assert_eq!(tee.outer, CORNER_NW | CORNER_SW);

        // Crossroads: all four diagonal notches get connection corner pieces
        // and, being enclosed, no outer rounding.
        let cross = road(SIDE_ALL, 0);
        assert!(cross.is_crossroads());
        assert_eq!(cross.corners, CORNER_ALL);
        assert_eq!(cross.outer, 0);
        assert_eq!(cross.key, ROAD_LOOKUP[SIDE_ALL as usize].key);

        // Dead end (N): two outer caps at the far end (SE, SW), no connection
        // corner.
        let end = road(SIDE_N, 0);
        assert!(end.is_dead_end());
        assert_eq!(end.connections, 1);
        assert_eq!(end.corners, 0);
        assert_eq!(end.outer, CORNER_SE | CORNER_SW);

        // Isolated fallback is explicit and rounds all four corners so a
        // single-tile path is a dab, never a square.
        let isolated = road(0, 0);
        assert!(isolated.is_isolated());
        assert_eq!(isolated.outer, CORNER_ALL);
        assert_eq!(isolated.key, 0);
        assert_eq!(isolated, RoadTile::ISOLATED);
    }

    #[test]
    fn all_six_road_surfaces_share_the_autotile_language() {
        let probes = [
            0u8,
            SIDE_N,
            SIDE_E,
            SIDE_N | SIDE_E,
            SIDE_N | SIDE_S,
            SIDE_N | SIDE_E | SIDE_S,
            SIDE_ALL,
        ];
        for surface in RoadSurface::ALL {
            for &neighbours in &probes {
                let art = road_autotile(surface, neighbours);
                assert_eq!(art.surface, surface);
                assert_eq!(art.tile, road_tile(neighbours));
                assert_eq!(art.tile.mask, neighbours & SIDE_ALL);
            }
        }
    }

    #[test]
    fn border_mapping_reports_connections_borders_corners_and_inner_notches() {
        // Land tile with water on S+E and the SE diagonal: a convex tip.
        let tip = border_tile_from_mask(SIDE_S | SIDE_E | (CORNER_SE << 4), false);
        assert_eq!(tip.mask, SIDE_N | SIDE_W);
        assert_eq!(tip.border, SIDE_S | SIDE_E);
        assert!(tip.has_corner(CORNER_SE));
        assert!(!tip.has_inner(CORNER_SE));
        assert!(tip.has_extra_border());

        // Same tile but the diagonal is land: the tip is square, no corner.
        let square = border_tile_from_mask(SIDE_S | SIDE_E, false);
        assert_eq!(square.corners, 0);

        // Water tile with land on N+E and the NE diagonal: mirrored rim. The
        // feature occupancy passed here is water, so land N+E means water
        // occupancy is S+W.
        let rim = border_tile_from_mask(SIDE_S | SIDE_W, true);
        assert_eq!(rim.border, SIDE_N | SIDE_E);
        assert!(rim.has_corner(CORNER_NE));

        // A land notch clipped out of a water body is a concave inner corner:
        // same (water) cardinals N+E, opposite (land) diagonal NE.
        let inlet = border_tile_from_mask(SIDE_N | SIDE_E, true);
        assert!(inlet.has_inner(CORNER_NE));
        assert!(!inlet.has_corner(CORNER_NE));
        assert_eq!(inlet.corners, CORNER_SW);
        assert_eq!(inlet.connections, 2);
    }

    #[test]
    fn all_256_border_masks_are_complete_and_deterministic() {
        let mut seen = BTreeSet::new();
        for raw in 0..=255u8 {
            for self_same in [false, true] {
                let a = border_tile_from_mask(raw, self_same);
                let b = border_tile_from_mask(raw, self_same);
                assert_eq!(a, b);
                assert_eq!(a.mask | a.border, SIDE_ALL);
                assert_eq!(a.key, a.mask | (a.corners << 4));
                assert!(a.corners & a.inner == 0);
                seen.insert(a.key);
            }
        }
        assert!(!seen.is_empty());
        // A feature tile with no same-class neighbours is all border and all
        // outside corners; `NONE` is the explicit no-feature sentinel.
        let lone = border_tile_from_mask(0, true);
        assert_eq!(lone.border, SIDE_ALL);
        assert_eq!(lone.corners, CORNER_ALL);
        assert_eq!(BorderTile::NONE.mask, 0);
        assert_eq!(BorderTile::NONE.border, 0);
    }

    #[test]
    fn coast_border_turns_water_into_a_rounded_rim() {
        let mut planet = Planet::flat_test();
        // An L-shaped lake whose corner touches (9,9) diagonally.
        let lake = [(10usize, 9usize), (9, 10), (10, 10), (11, 10), (10, 11)];
        for &(x, y) in &lake {
            let idx = y * GRID_W + x;
            planet.biome[idx] = Biome::ShallowWater;
            planet.elevation[idx] = 0.40;
        }
        // Land at (9,9) sees water on E and S, plus the SE diagonal.
        let rim = coast_border(&planet, 9, 9);
        assert!(rim.is_border(SIDE_E));
        assert!(rim.is_border(SIDE_S));
        assert!(rim.has_corner(CORNER_SE));
        // The water tile at (10,9) sees land on N/E/W; the NW diagonal is
        // land too, so its rounded rim mirrors the land tip.
        let surf = coast_border(&planet, 10, 9);
        assert!(surf.is_border(SIDE_N));
        assert!(surf.is_border(SIDE_E));
        assert!(surf.is_border(SIDE_W));
        assert!(surf.has_corner(CORNER_NW));
    }

    #[test]
    fn cliff_border_and_wall_trim_cap_wall_ends() {
        let mut single = Planet::flat_test();
        // A single southern drop at (20,20): the wall run starts and ends
        // inside one tile, so both ends need caps.
        let south = 21 * GRID_W + 20;
        single.elevation[south] = 0.30;
        let edge = cliff_border(&single, 20, 20);
        assert!(edge.connects(SIDE_S));
        assert!(edge.is_border(SIDE_W));
        assert!(edge.is_border(SIDE_E));
        let trim = wall_trim(&single, 20, 20, WallDir::South);
        assert!(trim.start_cap);
        assert!(trim.end_cap);
        assert!(trim.extra_border);

        // A raised shelf (x=18..24) drops to the row south of it. The middle
        // columns continue the wall run in both directions; the west end is
        // capped only on its west side.
        let mut ledge = Planet::flat_test();
        for x in 18..24usize {
            ledge.elevation[20 * GRID_W + x] = 0.60;
            ledge.elevation[21 * GRID_W + x] = 0.40;
        }
        let west = wall_trim(&ledge, 18, 20, WallDir::South);
        let middle = wall_trim(&ledge, 20, 20, WallDir::South);
        let east = wall_trim(&ledge, 23, 20, WallDir::South);
        assert!(west.start_cap);
        assert!(!west.end_cap);
        assert!(!middle.start_cap);
        assert!(!middle.end_cap);
        assert!(!east.start_cap);
        assert!(east.end_cap);
    }

    #[test]
    fn crossing_tiles_join_road_masks_on_both_banks() {
        let mut planet = Planet::flat_test();
        for x in 30..34 {
            for y in 30..33 {
                let idx = y * GRID_W + x;
                planet.road[idx] = 0;
                planet.crossing[idx] = 0;
            }
        }
        planet.road[31 * GRID_W + 30] = RoadSurface::Paved.strength();
        planet.road[31 * GRID_W + 33] = RoadSurface::Paved.strength();
        planet.crossing[31 * GRID_W + 31] = 3;
        planet.crossing[31 * GRID_W + 32] = 3;

        // Both banks now see an arm pointing at the span instead of closing
        // into a dead end.
        let west = road_tile_at(&planet, 30, 31);
        let east = road_tile_at(&planet, 33, 31);
        assert!(west.connects(SIDE_E));
        assert!(east.connects(SIDE_W));
        assert!(!west.is_isolated());
        assert!(!east.is_isolated());
        // The crossing lives between the two banks, so both road caps are
        // exactly one tile from each other's road neighbour.
        assert!(road_connected(&planet, 31, 31));
        assert!(road_connected(&planet, 32, 31));
    }

    #[test]
    fn autotile_lookups_are_bounded_and_fast() {
        // 256 masks, six surfaces, repeated enough to expose any accidental
        // scan/allocation. Release builds finish in well under a second.
        let start = Instant::now();
        let mut digest = 0u64;
        for _ in 0..2_000 {
            for raw in 0..=255u8 {
                for surface in RoadSurface::ALL {
                    let art = road_autotile(surface, raw);
                    digest = digest
                        .wrapping_mul(131)
                        .wrapping_add(art.tile.key as u64)
                        .wrapping_add(surface as u64);
                }
                digest = digest.wrapping_add(border_tile_from_mask(raw, true).key as u64);
            }
        }
        assert!(digest > 0);
        let elapsed = start.elapsed();
        assert!(
            elapsed < Duration::from_secs(2),
            "autotile lookup budget exceeded: {elapsed:?}"
        );
        // Hard bound: no runtime table can exceed the 8-neighbour domain.
        assert_eq!(NEIGHBOUR_MASKS, 256);
        assert_eq!(ROAD_LOOKUP.len(), NEIGHBOUR_MASKS);
    }

    #[test]
    fn autotile_output_is_repeatable() {
        let first: Vec<_> = (0..=255u8)
            .map(|m| {
                let tile = road_tile(m);
                (
                    tile.mask,
                    tile.corners,
                    tile.outer,
                    tile.key,
                    border_tile_from_mask(m, true).key,
                    border_tile_from_mask(m, false).key,
                )
            })
            .collect();
        let second: Vec<_> = (0..=255u8)
            .map(|m| {
                let tile = road_tile(m);
                (
                    tile.mask,
                    tile.corners,
                    tile.outer,
                    tile.key,
                    border_tile_from_mask(m, true).key,
                    border_tile_from_mask(m, false).key,
                )
            })
            .collect();
        assert_eq!(first, second);
    }
}
