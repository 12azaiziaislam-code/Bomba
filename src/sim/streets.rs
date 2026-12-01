//! Deterministic settlement street skeleton.
//!
//! A tribe centre alone produces scattered houses. This module derives a small
//! but real street plan from the things the simulation already knows: the
//! centre, the terrain around it and the tribe's era. The plan is pure geometry
//! plus a `seed` derived from the centre coordinates, so it can be re-created
//! after a save load without storing anything new.
//!
//! Layout rules:
//! - the main avenue runs along whichever cardinal axis has more walkable land
//!   (N-S or E-W), through the centre, and is widened relative to ordinary
//!   streets;
//! - a ragged central plaza opens around the centre;
//! - parallel cross streets meet the avenue every 6-10 tiles;
//! - a few short outer lanes run parallel to the avenue;
//! - every run is clipped to clear, dry, gentle ground, so a plan never aims
//!   into water, a mountain, a cliff or a reserved building footprint;
//! - the pavement class follows [`RoadSurface::from_era`], while the geometry
//!   stays stable across eras so an upgrade widens and repaves rather than
//!   moving the streets.
//!
//! All lengths and counts are bounded: an avenue is at most 60 tiles long in
//! total, there are at most 10 cross streets and at most 4 outer lanes.

use crate::sim::planet::{hash3, Planet, RoadSurface};
use crate::sim::tech::TechEra;

/// Half-length cap for the main avenue in tiles (total <= 60).
pub const MAX_AVENUE_HALF: f32 = 30.0;
/// Cross-street spacing bounds in tiles.
pub const CROSS_SPACING_MIN: f32 = 6.0;
pub const CROSS_SPACING_MAX: f32 = 10.0;
/// Hard bound on cross streets in one settlement.
pub const MAX_CROSS_STREETS: usize = 10;
/// Hard bound on outer lanes in one settlement.
pub const MAX_LANES: usize = 4;
/// Half-length cap for an outer lane (total <= 16 tiles).
pub const MAX_LANE_HALF: f32 = 8.0;
/// Curbs sit this far from the plaza rim before the first cross street.
const PLAZA_GAP: f32 = 2.0;

/// Dominant orientation of the settlement's main avenue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreetAxis {
    EastWest,
    NorthSouth,
}

impl StreetAxis {
    /// Unit vector along the avenue.
    fn along(self) -> (f32, f32) {
        match self {
            StreetAxis::EastWest => (1.0, 0.0),
            StreetAxis::NorthSouth => (0.0, 1.0),
        }
    }

    /// Unit vector across the avenue (the direction cross streets run).
    fn across(self) -> (f32, f32) {
        match self {
            StreetAxis::EastWest => (0.0, 1.0),
            StreetAxis::NorthSouth => (1.0, 0.0),
        }
    }
}

/// A planned settlement street skeleton. Returned by
/// [`plan_settlement_streets`] and [`paint_settlement_streets`] so callers and
/// tests can inspect the geometry that was actually selected.
#[derive(Clone, Debug)]
pub struct StreetPlan {
    pub axis: StreetAxis,
    pub surface: RoadSurface,
    /// `(centre x, centre y, radius)` of the central open square.
    pub plaza: (f32, f32, f32),
    /// Polyline of the widened main avenue, passing through the plaza.
    pub avenue: Vec<(f32, f32)>,
    /// Polylines of the parallel cross streets.
    pub cross_streets: Vec<Vec<(f32, f32)>>,
    /// Polylines of the short outer lanes.
    pub lanes: Vec<Vec<(f32, f32)>>,
}

/// Seed derived only from the centre position, so the same settlement always
/// gets the same geometry - before a save, after a load, and across eras.
pub fn street_seed(cx: f32, cy: f32) -> u64 {
    let mut h = (cx.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (cy.to_bits() as u64).rotate_left(23);
    h ^= h >> 33;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 29;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 32;
    h | 1
}

/// Per-node smooth lateral wander for the avenue, so it is slightly bowed
/// instead of a ruler-straight screen grid line. Bounded to about one tile.
fn avenue_offset(seed: u64, distance: f32) -> f32 {
    let node = (distance / 5.0).floor();
    let frac = distance / 5.0 - node;
    let a = hash3(node as i32, 0, 3, seed) * 2.0 - 1.0;
    let b = hash3(node as i32 + 1, 0, 3, seed) * 2.0 - 1.0;
    let smooth = frac * frac * (3.0 - 2.0 * frac);
    (a + (b - a) * smooth) * 0.9
}

/// Point on the avenue at signed distance `distance` from the centre.
fn avenue_point(axis: StreetAxis, cx: f32, cy: f32, distance: f32, seed: u64) -> (f32, f32) {
    let (ax, ay) = axis.along();
    let (px, py) = axis.across();
    let off = avenue_offset(seed, distance);
    (cx + ax * distance + px * off, cy + ay * distance + py * off)
}

/// How far a corridor of the pavement's width stays on good ground before it
/// hits water, a mountain, a cliff, a building or the map edge.
fn clear_run(
    planet: &Planet,
    x: f32,
    y: f32,
    dx: f32,
    dy: f32,
    max_len: f32,
    surface: RoadSurface,
    ignore_buildings: bool,
) -> f32 {
    let (px, py) = (-dy, dx);
    let half = (surface.width_tiles() * 0.5).max(1.0);
    let max_slope = surface.max_slope();
    let step = 0.5_f32;
    let mut d = 0.0_f32;
    while d + step <= max_len {
        let nx = x + dx * (d + step);
        let ny = y + dy * (d + step);
        let ok = |x: f32, y: f32| {
            if ignore_buildings {
                planet.street_ground_ok_terrain_at(x, y, max_slope)
            } else {
                planet.street_ground_ok_at(x, y, max_slope)
            }
        };
        if !ok(nx, ny)
            || !ok(nx + px * half, ny + py * half)
            || !ok(nx - px * half, ny - py * half)
        {
            break;
        }
        d += step;
    }
    d
}

/// Build the deterministic street plan for one settlement. Pure: no planet
/// mutation, so it is cheap to call for tests, previews or a dry run.
pub fn plan_settlement_streets(planet: &Planet, cx: f32, cy: f32, era: TechEra) -> StreetPlan {
    plan_settlement_streets_impl(planet, cx, cy, era, false)
}

/// Plan the same street skeleton while ignoring building reservations.
///
/// The painted streets must skip houses, but a derived district plan must not
/// move as those houses fill the lots. The terrain-only frame keeps the avenue
/// axis, plaza and block spacing stable for the whole life of the settlement.
pub fn plan_settlement_streets_terrain(
    planet: &Planet,
    cx: f32,
    cy: f32,
    era: TechEra,
) -> StreetPlan {
    plan_settlement_streets_impl(planet, cx, cy, era, true)
}

fn plan_settlement_streets_impl(
    planet: &Planet,
    cx: f32,
    cy: f32,
    era: TechEra,
    ignore_buildings: bool,
) -> StreetPlan {
    let seed = street_seed(cx, cy);
    let surface = RoadSurface::from_era(era);
    let (ax, ay) = (1.0_f32, 0.0_f32);
    let (sx, sy) = (0.0_f32, 1.0_f32);
    let east = clear_run(
        planet,
        cx,
        cy,
        ax,
        ay,
        MAX_AVENUE_HALF,
        surface,
        ignore_buildings,
    );
    let west = clear_run(
        planet,
        cx,
        cy,
        -ax,
        -ay,
        MAX_AVENUE_HALF,
        surface,
        ignore_buildings,
    );
    let south = clear_run(
        planet,
        cx,
        cy,
        sx,
        sy,
        MAX_AVENUE_HALF,
        surface,
        ignore_buildings,
    );
    let north = clear_run(
        planet,
        cx,
        cy,
        -sx,
        -sy,
        MAX_AVENUE_HALF,
        surface,
        ignore_buildings,
    );

    let ew_score = (east + west).min(MAX_AVENUE_HALF * 2.0);
    let ns_score = (south + north).min(MAX_AVENUE_HALF * 2.0);
    let axis = if (ew_score - ns_score).abs() < 0.75 {
        // Terrain is equally open in both directions: break the tie from the
        // centre seed so neighbouring villages are not all identical.
        if hash3(0, 0, 5, seed) < 0.5 {
            StreetAxis::EastWest
        } else {
            StreetAxis::NorthSouth
        }
    } else if ew_score > ns_score {
        StreetAxis::EastWest
    } else {
        StreetAxis::NorthSouth
    };

    let (pos_len, neg_len) = match axis {
        StreetAxis::EastWest => (east, west),
        StreetAxis::NorthSouth => (south, north),
    };
    // A side shorter than this cannot carry a real street block.
    let pos_len = if pos_len < 4.0 { 0.0 } else { pos_len };
    let neg_len = if neg_len < 4.0 { 0.0 } else { neg_len };

    let plaza_radius = 3.0 + hash3(0, 0, 7, seed) * 1.5;
    let mut avenue = Vec::new();
    if pos_len + neg_len >= 1.0 {
        let step = 2.0_f32;
        let mut d = -neg_len;
        avenue.push(avenue_point(axis, cx, cy, d, seed));
        while d + step < pos_len {
            d += step;
            avenue.push(avenue_point(axis, cx, cy, d, seed));
        }
        if pos_len > 0.0 {
            avenue.push(avenue_point(axis, cx, cy, pos_len, seed));
        }
    }

    let mut cross_streets = Vec::new();
    let (adx, ady) = axis.along();
    let (pdx, pdy) = axis.across();
    for (sign, side_len) in [(1.0_f32, pos_len), (-1.0_f32, neg_len)] {
        if side_len <= plaza_radius + PLAZA_GAP + 2.0 {
            continue;
        }
        let mut distance = plaza_radius + PLAZA_GAP;
        let mut block = 0usize;
        while distance <= side_len - 2.0 && cross_streets.len() < MAX_CROSS_STREETS {
            let spacing = CROSS_SPACING_MIN
                + (CROSS_SPACING_MAX - CROSS_SPACING_MIN)
                    * hash3(block as i32, sign as i32, 11, seed);
            let target_half = 4.0 + hash3(block as i32, sign as i32, 13, seed) * 7.0;
            let p = avenue_point(axis, cx, cy, sign * distance, seed);
            let run_a = clear_run(
                planet,
                p.0,
                p.1,
                pdx,
                pdy,
                target_half,
                surface,
                ignore_buildings,
            );
            let run_b = clear_run(
                planet,
                p.0,
                p.1,
                -pdx,
                -pdy,
                target_half,
                surface,
                ignore_buildings,
            );
            if run_a + run_b >= 4.0 {
                let bow = (hash3(block as i32, sign as i32, 17, seed) - 0.5) * 1.2;
                let start = (p.0 - pdx * run_b, p.1 - pdy * run_b);
                let mid = (p.0 + adx * bow, p.1 + ady * bow);
                let end = (p.0 + pdx * run_a, p.1 + pdy * run_a);
                cross_streets.push(vec![start, mid, end]);
            }
            distance += spacing;
            block += 1;
        }
    }

    let mut lanes = Vec::new();
    if pos_len + neg_len >= 8.0 {
        for side in [-1.0_f32, 1.0] {
            for lane_idx in 0..2 {
                if lanes.len() >= MAX_LANES {
                    break;
                }
                let lateral = plaza_radius + 3.0 + lane_idx as f32 * 4.0;
                if lateral > 14.0 {
                    continue;
                }
                let origin = avenue_point(axis, cx, cy, 0.0, seed);
                let ox = origin.0 + pdx * side * lateral;
                let oy = origin.1 + pdy * side * lateral;
                let forward = clear_run(
                    planet,
                    ox,
                    oy,
                    adx,
                    ady,
                    MAX_LANE_HALF,
                    surface,
                    ignore_buildings,
                );
                let backward = clear_run(
                    planet,
                    ox,
                    oy,
                    -adx,
                    -ady,
                    MAX_LANE_HALF,
                    surface,
                    ignore_buildings,
                );
                if forward + backward < 5.0 {
                    continue;
                }
                let mut line = Vec::new();
                let steps = ((forward + backward) / 2.0).ceil() as i32;
                let steps = steps.clamp(1, 12);
                for i in 0..=steps {
                    let t = i as f32 / steps as f32;
                    let d = -backward + (forward + backward) * t;
                    let a = avenue_point(axis, cx, cy, d, seed);
                    let wobble = (hash3((d * 0.5) as i32, lane_idx as i32, 23, seed) - 0.5) * 0.5;
                    line.push((
                        a.0 + pdx * side * (lateral + wobble),
                        a.1 + pdy * side * (lateral + wobble),
                    ));
                }
                lanes.push(line);
            }
        }
    }

    StreetPlan {
        axis,
        surface,
        plaza: (cx, cy, plaza_radius),
        avenue,
        cross_streets,
        lanes,
    }
}

/// Plan and paint the street skeleton for one settlement.
///
/// Idempotent: repainting only raises wear and pavement class, never lowers
/// them, so calling this after a load or at an era upgrade is safe.
pub fn paint_settlement_streets(planet: &mut Planet, cx: f32, cy: f32, era: TechEra) -> StreetPlan {
    // Paint from the terrain-only frame. An already-reserved hearth (or a
    // later house) must not truncate one side of the avenue or re-route the
    // skeleton; the brush below still skips every reserved tile.
    let plan = plan_settlement_streets_terrain(planet, cx, cy, era);
    let surface = plan.surface;
    let width = surface.width_tiles();

    planet.paint_street_plaza(plan.plaza.0, plan.plaza.1, plan.plaza.2, surface);

    // Widen the main avenue: two extra tiles beyond the ordinary pavement.
    if plan.avenue.len() >= 2 {
        planet.paint_street_path(&plan.avenue, surface, width + 2.0);
    }
    for street in &plan.cross_streets {
        planet.paint_street_path(street, surface, width);
    }
    for lane in &plan.lanes {
        planet.paint_street_path(lane, surface, (width * 0.75).max(1.6));
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::planet::{Planet, GRID_H, GRID_W, ROAD_TILE_MIN};

    const CX: f32 = 300.0;
    const CY: f32 = 300.0;

    fn road_at(planet: &Planet, x: i32, y: i32) -> u8 {
        planet.road[Planet::clamp_y(y) * GRID_W + Planet::wrap_x(x)]
    }

    /// The main avenue must exist through the centre and be wider than an
    /// ordinary cross street.
    #[test]
    fn main_avenue_exists_and_is_wide() {
        let mut planet = Planet::flat_test();
        let plan = paint_settlement_streets(&mut planet, CX, CY, TechEra::Agriculture);
        assert!(plan.avenue.len() >= 3, "avenue needs real extent");

        assert!(
            road_at(&planet, CX as i32, CY as i32) >= ROAD_TILE_MIN,
            "plaza/avenue must cover the centre"
        );
        // Sample a slice across the avenue, 12 tiles out from the plaza.
        let (ax, ay) = match plan.axis {
            StreetAxis::EastWest => (1.0_f32, 0.0_f32),
            StreetAxis::NorthSouth => (0.0_f32, 1.0_f32),
        };
        let (px, py) = (ay, ax);
        let sample_x = CX + ax * 12.0;
        let sample_y = CY + ay * 12.0;
        let mut widest = 0usize;
        for o in -8..=8 {
            let x = (sample_x + px * o as f32).floor() as i32;
            let y = (sample_y + py * o as f32).floor() as i32;
            if road_at(&planet, x, y) >= ROAD_TILE_MIN {
                widest += 1;
            }
        }
        assert!(
            widest >= 3,
            "main avenue should be widened, only {widest} tiles across"
        );
    }

    /// Cross streets are parallel, spaced 6-10 tiles apart on each side of the
    /// plaza and physically meet the avenue.
    #[test]
    fn cross_streets_are_spaced_and_connected() {
        let mut planet = Planet::flat_test();
        let plan = paint_settlement_streets(&mut planet, CX, CY, TechEra::Medicine);
        assert!(
            plan.cross_streets.len() >= 2,
            "expected several cross streets, got {}",
            plan.cross_streets.len()
        );

        let mut positive: Vec<f32> = Vec::new();
        let mut negative: Vec<f32> = Vec::new();
        for street in &plan.cross_streets {
            let mid = street[1];
            assert!(
                road_at(&planet, mid.0.floor() as i32, mid.1.floor() as i32) >= ROAD_TILE_MIN,
                "cross street does not reach the avenue at {mid:?}"
            );
            // Cross streets must be perpendicular to the avenue.
            let start = street[0];
            let end = street[2];
            match plan.axis {
                StreetAxis::EastWest => {
                    assert!(
                        (start.0 - end.0).abs() < 3.0,
                        "cross street is not roughly N-S"
                    )
                }
                StreetAxis::NorthSouth => {
                    assert!(
                        (start.1 - end.1).abs() < 3.0,
                        "cross street is not roughly E-W"
                    )
                }
            }
            let along = match plan.axis {
                StreetAxis::EastWest => mid.0 - CX,
                StreetAxis::NorthSouth => mid.1 - CY,
            };
            if along > 0.0 {
                positive.push(along);
            } else {
                negative.push(along.abs());
            }
        }
        positive.sort_by(|a, b| a.partial_cmp(b).unwrap());
        negative.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for side in [positive, negative] {
            for pair in side.windows(2) {
                let gap = pair[1] - pair[0];
                assert!(
                    (CROSS_SPACING_MIN - 0.6..=CROSS_SPACING_MAX + 0.6).contains(&gap),
                    "cross streets spaced {gap:.2} tiles apart, expected 6-10"
                );
            }
        }
    }

    /// Streets never lay pavement on water, even when the plan points straight
    /// at a channel.
    #[test]
    fn streets_never_paint_on_water() {
        use crate::sim::planet::Biome;
        let mut planet = Planet::flat_test();
        // A north-south channel through the settlement's reach. Whichever axis
        // the plan chooses, at least one street family must run into it.
        for y in 0..GRID_H {
            for x in 320..340 {
                let idx = y * GRID_W + x;
                planet.biome[idx] = Biome::DeepOcean;
                planet.elevation[idx] = 0.2;
            }
        }
        paint_settlement_streets(&mut planet, CX, CY, TechEra::Engineering);
        for y in 0..GRID_H {
            for x in 320..340 {
                let idx = y * GRID_W + x;
                assert_eq!(
                    planet.road[idx], 0,
                    "street painted on water tile ({x},{y})"
                );
            }
        }
    }

    /// Re-planning is deterministic: same centre and era, same plan and same
    /// tiles. This is what makes a re-plan after load safe.
    #[test]
    fn repeated_planning_is_deterministic() {
        let mut a = Planet::flat_test();
        let mut b = Planet::flat_test();
        let plan_a = paint_settlement_streets(&mut a, CX, CY, TechEra::Metallurgy);
        let plan_b = paint_settlement_streets(&mut b, CX, CY, TechEra::Metallurgy);

        assert_eq!(plan_a.axis, plan_b.axis);
        assert_eq!(plan_a.surface, plan_b.surface);
        assert_eq!(plan_a.avenue, plan_b.avenue);
        assert_eq!(plan_a.cross_streets, plan_b.cross_streets);
        assert_eq!(plan_a.lanes, plan_b.lanes);
        assert_eq!(a.road, b.road, "street wear must be reproducible");
        assert_eq!(a.road_surface, b.road_surface);

        // Painting a second time on the same world is idempotent.
        let before = a.road.clone();
        paint_settlement_streets(&mut a, CX, CY, TechEra::Metallurgy);
        assert_eq!(before, a.road, "repaint must not change the road field");
    }

    /// Lane count and lane length are hard-bounded.
    #[test]
    fn outer_lanes_are_bounded() {
        let planet = Planet::flat_test();
        let plan = plan_settlement_streets(&planet, CX, CY, TechEra::Agriculture);
        assert!(
            plan.lanes.len() <= MAX_LANES,
            "{} lanes exceeds the bound",
            plan.lanes.len()
        );
        for lane in &plan.lanes {
            let mut len = 0.0;
            for pair in lane.windows(2) {
                len += ((pair[1].0 - pair[0].0).powi(2) + (pair[1].1 - pair[0].1).powi(2)).sqrt();
            }
            assert!(
                len <= MAX_LANE_HALF * 2.0 + 1.0,
                "lane is {len:.1} tiles long"
            );
        }
        assert!(
            plan.cross_streets.len() <= MAX_CROSS_STREETS,
            "{} cross streets exceeds the bound",
            plan.cross_streets.len()
        );
    }
}
