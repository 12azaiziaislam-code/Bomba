//! End-to-end "is this really a city?" checks.
//!
//! These tests deliberately cross module boundaries. They start with the real
//! deterministic settlement plan ([`crate::sim::streets`]), place buildings
//! through the same placement pipeline gameplay uses, then read the derived
//! power grid ([`crate::sim::power_grid`]) that the UI and renderer consume.
//! A regression in any of those links (planner, frontage, paving, power) fails
//! here even if the individual unit tests still pass.
//!
//! Run the city tests with:
//!
//! ```text
//! cargo test --release city -- --test-threads=1
//! ```
//!
//! The timing probe is ignored by default; run it explicitly when touching the
//! plan/access pass:
//!
//! ```text
//! cargo test --release city_plan_and_access -- --ignored --nocapture
//! ```

use crate::sim::civilization::{
    city_harness, Building, BuildingKind, CultureStyle, GovType, Orientation, TileRect, Tribe,
    TribePolicy,
};
use crate::sim::planet::{
    Biome, Planet, RoadSurface, ACCESS_ROAD_MAX_TILES, GRID_H, GRID_W, ROAD_TILE_MIN,
};
use crate::sim::power_grid::{self, PowerGrid, WORKSHOP_GENERATION};
use crate::sim::social::TribeLanguage;
use crate::sim::streets::{
    paint_settlement_streets, plan_settlement_streets, StreetPlan, MAX_AVENUE_HALF,
    MAX_CROSS_STREETS, MAX_LANES, MAX_LANE_HALF,
};
use crate::sim::tech::{TechEra, TechId, TechState};
use crate::sim::Simulation;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

const CX: f32 = 420.0;
const CY: f32 = 320.0;
const CITY_SEED: u64 = 0xC17A_2026;

/// One settlement's hard bound on visible street tiles. The planner's own
/// caps (60-tile avenue, 10 cross streets, 4 lanes) sit well below this; the
/// number only catches a runaway brush or a duplicated plan.
const MAX_CITY_ROAD_TILES: usize = 6_000;

fn test_tribe(id: u32, cx: f32, cy: f32) -> Tribe {
    let mut rng = StdRng::seed_from_u64(0xC17_0000 ^ id as u64);
    Tribe {
        id,
        name: format!("City{id}"),
        culture: CultureStyle::Timberland,
        color: [90, 130, 100],
        center_x: cx,
        center_y: cy,
        territory_radius: 48.0,
        founded_year: 1.0,
        member_count: 80,
        gov_type: GovType::TribalCouncil,
        policy: TribePolicy::FocusIndustryAndSpace,
        leader_id: None,
        approval: 0.7,
        tax_rate: 0.4,
        election_timer_days: 100.0,
        last_election: None,
        food_stock: 800.0,
        wood_stock: 500.0,
        ore_stock: 300.0,
        goods_stock: 300.0,
        materials: 1_500.0,
        known_discoveries: 0,
        archived_discoveries: 0,
        tech: TechState::new(),
        era: TechEra::Agriculture,
        tools_crafted: 0,
        buildings: Vec::new(),
        farms: 0,
        clinics: 0,
        schools: 0,
        workshops: 0,
        labs: 0,
        markets: 0,
        has_launchpad: false,
        language: TribeLanguage::new(&mut rng),
    }
}

fn add_hearth(planet: &mut Planet, tribe: &mut Tribe) -> Building {
    let rect = TileRect::from_center_size(CX, CY, BuildingKind::Hearth.footprint_tiles());
    assert!(
        planet.rect_is_buildable(rect),
        "the flat test centre must be buildable"
    );
    planet.reserve_building_site(rect, 1);
    let hearth = Building::completed(1, BuildingKind::Hearth, rect, Orientation::South);
    tribe.buildings.push(hearth.clone());
    hearth
}

fn road_at(planet: &Planet, x: i32, y: i32) -> u8 {
    planet.road[Planet::clamp_y(y) * GRID_W + Planet::wrap_x(x)]
}

fn is_road(planet: &Planet, x: i32, y: i32) -> bool {
    road_at(planet, x, y) >= ROAD_TILE_MIN
}

fn road_tile_count(planet: &Planet) -> usize {
    planet.road.iter().filter(|&&v| v >= ROAD_TILE_MIN).count()
}

/// True when at least one real street tile sits in the small cone in front of
/// a door. The cone tolerates the planner's ragged kerb and one-tile lateral
/// offset, but not a door facing an empty field.
fn fronts_road(planet: &Planet, building: &Building) -> bool {
    let (ox, oy) = building.orientation.outward();
    let (px, py) = (-oy, ox);
    for step in 1..=power_grid::ROAD_REACH_TILES {
        for lateral in -2..=2 {
            let x = building.door.0 + ox * step + px * lateral;
            let y = building.door.1 + oy * step + py * lateral;
            if is_road(planet, x, y) {
                return true;
            }
        }
    }
    false
}

/// Free tiles between two axis-aligned footprints (0 when they touch or
/// overlap), measured on the more separated axis.
fn tile_gap(a: &TileRect, b: &TileRect) -> i32 {
    let gap_x = if a.right() <= b.x {
        b.x - a.right()
    } else if b.right() <= a.x {
        a.x - b.right()
    } else {
        0
    };
    let gap_y = if a.bottom() <= b.y {
        b.y - a.bottom()
    } else if b.bottom() <= a.y {
        a.y - b.bottom()
    } else {
        0
    };
    gap_x.max(gap_y)
}

/// Flood-fill the road network from `start`. Returns a tile mask and the
/// number of road tiles in that component.
fn road_component(planet: &Planet, start: (i32, i32)) -> (Vec<bool>, usize) {
    let mut seen = vec![false; GRID_W * GRID_H];
    if !is_road(planet, start.0, start.1) {
        return (seen, 0);
    }
    let mut queue: VecDeque<(i32, i32)> = VecDeque::new();
    let start_idx = Planet::clamp_y(start.1) * GRID_W + Planet::wrap_x(start.0);
    seen[start_idx] = true;
    queue.push_back((
        Planet::wrap_x(start.0) as i32,
        Planet::clamp_y(start.1) as i32,
    ));
    let mut count = 0usize;
    while let Some((x, y)) = queue.pop_front() {
        count += 1;
        for (dx, dy) in [(1i32, 0i32), (-1, 0), (0, 1), (0, -1)] {
            let nx = Planet::wrap_x(x + dx);
            let ny = Planet::clamp_y(y + dy);
            if !is_road(planet, nx as i32, ny as i32) {
                continue;
            }
            let idx = ny * GRID_W + nx;
            if !seen[idx] {
                seen[idx] = true;
                queue.push_back((nx as i32, ny as i32));
            }
        }
    }
    (seen, count)
}

fn assert_finite_plan(plan: &StreetPlan) {
    for (label, value) in [
        ("plaza x", plan.plaza.0),
        ("plaza y", plan.plaza.1),
        ("plaza radius", plan.plaza.2),
    ] {
        assert!(value.is_finite(), "{label} is not finite: {value}");
    }
    assert!(
        plan.plaza.2 > 0.0 && plan.plaza.2 <= 8.0,
        "plaza radius escaped its bound: {}",
        plan.plaza.2
    );
    let points: Vec<(f32, f32)> = plan
        .avenue
        .iter()
        .chain(plan.cross_streets.iter().flatten())
        .chain(plan.lanes.iter().flatten())
        .copied()
        .collect();
    assert!(!points.is_empty(), "the plan has no geometry");
    let bound = MAX_AVENUE_HALF + 4.0;
    for (x, y) in points {
        assert!(x.is_finite() && y.is_finite(), "non-finite plan point {x},{y}");
        let dx = (x - CX).abs();
        let dy = (y - CY).abs();
        assert!(
            dx <= bound && dy <= bound,
            "plan point ({x},{y}) escaped the {bound}-tile settlement envelope"
        );
    }
}

/// Create the deterministic settlement used by the placement/power tests:
/// hearth, street skeleton, then buildings placed through the real gameplay
/// placement path (street frontage, setbacks, spacing).
fn city_fixture(era: TechEra, kinds: &[BuildingKind], seed: u64) -> (Planet, Tribe) {
    let mut planet = Planet::flat_test();
    let mut tribe = test_tribe(1, CX, CY);
    add_hearth(&mut planet, &mut tribe);
    paint_settlement_streets(&mut planet, CX, CY, era);

    let mut rng = StdRng::seed_from_u64(seed);
    for (i, kind) in kinds.iter().enumerate() {
        let (rect, orientation) = city_harness::find_build_spot(&planet, &tribe, *kind, &mut rng)
            .unwrap_or_else(|| panic!("no street plot for building {i} ({kind:?})"));
        assert!(
            !planet.road_within_rect(rect, 0),
            "placement tried to build over a street at {rect:?}"
        );
        let id = 10_000 + i as u32;
        planet.reserve_building_site(rect, id);
        tribe
            .buildings
            .push(Building::completed(id, *kind, rect, orientation));
    }
    (planet, tribe)
}

#[test]
fn city_street_plan_paints_a_connected_bounded_grid() {
    let mut planet = Planet::flat_test();
    let plan = paint_settlement_streets(&mut planet, CX, CY, TechEra::Agriculture);
    assert_finite_plan(&plan);

    assert!(
        plan.avenue.len() >= 3,
        "the main avenue is too short to be a street: {} nodes",
        plan.avenue.len()
    );
    assert!(
        plan.cross_streets.len() >= 2,
        "expected real cross streets, got {}",
        plan.cross_streets.len()
    );
    assert!(
        plan.cross_streets.len() <= MAX_CROSS_STREETS,
        "cross streets exceeded their {MAX_CROSS_STREETS} cap"
    );
    assert!(
        plan.lanes.len() <= MAX_LANES,
        "outer lanes exceeded their {MAX_LANES} cap"
    );

    let total = road_tile_count(&planet);
    assert!(total > 24, "the street plan painted almost nothing: {total}");
    assert!(
        total <= MAX_CITY_ROAD_TILES,
        "one settlement painted {total} street tiles, above the {MAX_CITY_ROAD_TILES} bound"
    );
    assert!(
        is_road(&planet, CX as i32, CY as i32),
        "the plaza must cover the settlement centre"
    );

    let (component, main_tiles) = road_component(&planet, (CX as i32, CY as i32));
    assert!(main_tiles > 0, "centre is not on a road component");
    assert!(
        main_tiles * 100 >= total * 80,
        "only {main_tiles}/{total} street tiles are connected to the plaza"
    );

    // Every cross street must actually meet the connected avenue network, not
    // stop one tile short in the grass.
    for (i, street) in plan.cross_streets.iter().enumerate() {
        let mid = street[1];
        let x = mid.0.floor() as i32;
        let y = mid.1.floor() as i32;
        assert!(is_road(&planet, x, y), "cross street {i} misses the avenue at {mid:?}");
        let idx = Planet::clamp_y(y) * GRID_W + Planet::wrap_x(x);
        assert!(
            component[idx],
            "cross street {i} is not connected to the central plaza"
        );
        let mut length = 0.0_f32;
        for pair in street.windows(2) {
            length += ((pair[1].0 - pair[0].0).powi(2) + (pair[1].1 - pair[0].1).powi(2)).sqrt();
        }
        assert!(
            length <= 24.0,
            "cross street {i} is {length:.1} tiles long, outside the planned block size"
        );
    }
    for (i, lane) in plan.lanes.iter().enumerate() {
        let mut length = 0.0_f32;
        for pair in lane.windows(2) {
            length += ((pair[1].0 - pair[0].0).powi(2) + (pair[1].1 - pair[0].1).powi(2)).sqrt();
        }
        assert!(
            length <= MAX_LANE_HALF * 2.0 + 1.0,
            "outer lane {i} is {length:.1} tiles long"
        );
    }
}

#[test]
fn city_buildings_front_roads_without_covering_them() {
    let kinds = [
        BuildingKind::House,
        BuildingKind::House,
        BuildingKind::Hut,
        BuildingKind::FarmPlot,
        BuildingKind::Workshop,
        BuildingKind::Market,
        BuildingKind::Barn,
        BuildingKind::Clinic,
        BuildingKind::Academy,
        BuildingKind::House,
    ];
    let (planet, tribe) = city_fixture(TechEra::Agriculture, &kinds, 0x0C17_0001);
    assert_eq!(tribe.buildings.len(), 1 + kinds.len());

    let mut fronting = 0usize;
    for b in &tribe.buildings {
        assert!(
            b.x.is_finite() && b.y.is_finite(),
            "building {} has a non-finite centre",
            b.id
        );
        assert!(
            b.footprint.x >= 0 && b.footprint.right() <= GRID_W as i32,
            "building {} footprint leaves the world horizontally",
            b.id
        );
        assert!(
            b.footprint.y >= 0 && b.footprint.bottom() <= GRID_H as i32,
            "building {} footprint leaves the world vertically",
            b.id
        );
        assert!(
            !planet.road_within_rect(b.footprint, 0),
            "building {} covers a street tile",
            b.id
        );
        for oy in 0..b.footprint.h as i32 {
            for ox in 0..b.footprint.w as i32 {
                let x = Planet::wrap_x(b.footprint.x + ox);
                let y = Planet::clamp_y(b.footprint.y + oy);
                assert_eq!(
                    planet.building_id[y * GRID_W + x], b.id,
                    "building {} does not own its whole footprint",
                    b.id
                );
                assert!(
                    planet.road[y * GRID_W + x] < ROAD_TILE_MIN,
                    "building {} footprint includes road tile ({x},{y})",
                    b.id
                );
            }
        }
        assert_eq!(
            b.door,
            b.footprint.edge_tile(b.orientation),
            "building {} door is not on the facing edge",
            b.id
        );
        assert!(
            planet.road_near(b.door.0, b.door.1, power_grid::ROAD_REACH_TILES),
            "building {} door at {:?} is not near any street",
            b.id,
            b.door
        );
        if fronts_road(&planet, b) {
            fronting += 1;
        }
    }
    assert_eq!(
        fronting,
        tribe.buildings.len(),
        "only {fronting}/{} buildings actually face a street",
        tribe.buildings.len()
    );

    for (i, a) in tribe.buildings.iter().enumerate() {
        for b in tribe.buildings.iter().skip(i + 1) {
            let gap = tile_gap(&a.footprint, &b.footprint);
            assert!(
                gap >= 1,
                "buildings {} and {} share a wall: only {gap} free tile(s) apart",
                a.id,
                b.id
            );
        }
    }
}

#[test]
fn city_never_paints_roads_on_water_rivers_or_bad_coordinates() {
    let mut planet = Planet::flat_test();
    // Cut two channels through the settlement envelope: one deep water, one
    // river. A naive street brush would graze both.
    for y in 0..GRID_H {
        for x in 440..452 {
            let idx = y * GRID_W + x;
            planet.biome[idx] = Biome::DeepOcean;
            planet.elevation[idx] = 0.2;
        }
    }
    for y in 300..312 {
        for x in 0..GRID_W {
            let idx = y * GRID_W + x;
            planet.river[idx] = true;
            planet.biome[idx] = Biome::ShallowWater;
            planet.elevation[idx] = 0.22;
        }
    }

    let plan = paint_settlement_streets(&mut planet, CX, CY, TechEra::Engineering);
    assert_finite_plan(&plan);
    for y in 0..GRID_H {
        for x in 0..GRID_W {
            let idx = y * GRID_W + x;
            if planet.road[idx] >= ROAD_TILE_MIN {
                assert!(
                    !planet.biome[idx].is_water() && !planet.river[idx],
                    "road painted on water/river at ({x},{y})"
                );
                assert!(
                    planet.road_surface[idx] <= RoadSurface::Railway as u8,
                    "invalid pavement class {} at ({x},{y})",
                    planet.road_surface[idx]
                );
            }
        }
    }
    assert!(
        road_tile_count(&planet) > 0,
        "the clipped plan should still have dry streets around the channels"
    );
}

#[test]
fn city_road_surface_follows_era_without_downgrade() {
    let mut planet = Planet::flat_test();
    paint_settlement_streets(&mut planet, CX, CY, TechEra::Agriculture);
    assert_eq!(
        surface_max(&planet),
        RoadSurface::Dirt,
        "Agriculture should pave settlement streets in dirt"
    );

    let before_cart = planet.road_surface.clone();
    paint_settlement_streets(&mut planet, CX, CY, TechEra::Medicine);
    assert_eq!(
        surface_max(&planet),
        RoadSurface::Cart,
        "the Medicine era gate must reach cart tracks"
    );
    assert_no_surface_downgrade(&before_cart, &planet.road_surface);

    let before_paved = planet.road_surface.clone();
    paint_settlement_streets(&mut planet, CX, CY, TechEra::Metallurgy);
    assert_eq!(
        surface_max(&planet),
        RoadSurface::Paved,
        "the Metallurgy era gate must reach cobbled streets"
    );
    assert_no_surface_downgrade(&before_paved, &planet.road_surface);

    // A later repaint must never lower a better surface, even if an older era
    // is requested (dark-age / stale-era protection).
    let before_old_era = planet.road_surface.clone();
    paint_settlement_streets(&mut planet, CX, CY, TechEra::StoneAndFire);
    assert_no_surface_downgrade(&before_old_era, &planet.road_surface);
    assert_eq!(
        surface_max(&planet),
        RoadSurface::Paved,
        "repainting an older era downgraded the town"
    );

    // Incremental paving ticks used by infrastructure must also be monotonic.
    let mut gradual = Planet::flat_test();
    paint_settlement_streets(&mut gradual, CX, CY, TechEra::StoneAndFire);
    let mut previous = gradual.road_surface.clone();
    for target in [RoadSurface::Cart, RoadSurface::Paved] {
        for _ in 0..3 {
            gradual.upgrade_settlement_road_surfaces(CX, CY, 48.0, target, 20_000);
            assert_no_surface_downgrade(&previous, &gradual.road_surface);
            previous = gradual.road_surface.clone();
        }
        assert!(
            surface_max(&gradual) >= target,
            "incremental paving did not reach {target:?}"
        );
    }
    // Paving toward a lower class is a no-op, never a downgrade.
    gradual.upgrade_settlement_road_surfaces(CX, CY, 48.0, RoadSurface::Dirt, 20_000);
    assert_no_surface_downgrade(&previous, &gradual.road_surface);
    assert_eq!(surface_max(&gradual), RoadSurface::Paved);
}

fn surface_max(planet: &Planet) -> RoadSurface {
    planet
        .road
        .iter()
        .zip(&planet.road_surface)
        .filter(|(&road, _)| road >= ROAD_TILE_MIN)
        .map(|(_, &surface)| RoadSurface::from_u8(surface))
        .max()
        .unwrap_or(RoadSurface::Trail)
}

fn assert_no_surface_downgrade(before: &[u8], after: &[u8]) {
    assert_eq!(before.len(), after.len(), "road surface layer changed size");
    for (index, (&old, &new)) in before.iter().zip(after).enumerate() {
        assert!(
            new >= old,
            "road surface downgraded at tile {index}: {old} -> {new}"
        );
    }
}

#[test]
fn city_power_is_off_before_electricity_and_real_after() {
    let kinds = [
        BuildingKind::House,
        BuildingKind::House,
        BuildingKind::House,
        BuildingKind::Workshop,
    ];
    let (mut planet, mut tribe) = city_fixture(TechEra::Agriculture, &kinds, 0x0C17_0002);
    let workshop_id = tribe
        .buildings
        .iter()
        .find(|b| b.kind == BuildingKind::Workshop)
        .expect("fixture must contain a workshop")
        .id;

    // Before the technology exists, even a street-connected workshop and its
    // neighbourhood report exactly zero load: there are no appliances yet.
    let before = power_grid::tribe_power(&planet, &tribe);
    assert!(!before.electrified);
    assert_eq!(before.generation, 0.0);
    assert_eq!(before.demand, 0.0);
    assert_eq!(before.served, 0.0);
    assert_eq!(before.coverage, 0.0);
    assert_eq!(before.brownout, 0.0);
    assert_eq!(before.powered_count(), 0);
    assert!(!before.powered(workshop_id));

    // Complete the real Electricity gate, then derive again.
    tribe.tech = TechState::from_parts(TechId::Electricity.bit(), [0.0; TechId::COUNT]);
    tribe.era = TechEra::Engineering;
    let after = power_grid::tribe_power(&planet, &tribe);
    assert!(after.electrified);
    assert!(
        (after.generation - WORKSHOP_GENERATION).abs() < 1e-4,
        "one operational workshop must generate {WORKSHOP_GENERATION}, got {}",
        after.generation
    );
    let expected_demand = 0.15 + 3.0 + 3.5;
    assert!(
        (after.demand - expected_demand).abs() < 1e-4,
        "expected {expected_demand} demand, got {}",
        after.demand
    );
    assert!(
        after.coverage > 0.99,
        "a workshop and three houses on the street should be fully served, coverage {}",
        after.coverage
    );
    assert_eq!(after.powered_count(), after.buildings.len());
    assert!(after.powered(workshop_id), "the generator workshop is not powered");
    assert!(
        after.buildings.iter().all(|b| b.connected),
        "street-facing buildings must be connected to the grid"
    );

    let grid = PowerGrid::derive_all(&planet, std::slice::from_ref(&tribe));
    assert!(grid.powered(workshop_id));
    assert!(grid.coverage(tribe.id) > 0.99);

    // A house far from every street and every neighbour stays dark. This is
    // what makes coverage a real distribution result, not a global flag.
    let isolated = Building::completed(
        99_001,
        BuildingKind::House,
        TileRect::new(CX as i32 + 40, CY as i32 + 40, 2, 2),
        Orientation::South,
    );
    assert!(
        !planet.road_near(isolated.door.0, isolated.door.1, power_grid::ROAD_REACH_TILES),
        "isolated test house accidentally fronts a street"
    );
    planet.reserve_building_site(isolated.footprint, isolated.id);
    tribe.buildings.push(isolated.clone());
    let with_isolated = power_grid::tribe_power(&planet, &tribe);
    assert!(
        !with_isolated.powered(isolated.id),
        "an isolated house must not receive power"
    );
    assert!(
        with_isolated.coverage > 0.8 && with_isolated.coverage < 1.0,
        "only the connected load should be served, coverage {}",
        with_isolated.coverage
    );
    assert!(with_isolated.brownout > 0.0);
}

#[test]
fn city_replan_and_load_are_deterministic() {
    // Two independent plans with the same centre and era must agree exactly.
    let mut first = Planet::flat_test();
    let plan_a = paint_settlement_streets(&mut first, CX, CY, TechEra::Metallurgy);
    let mut second = Planet::flat_test();
    let plan_b = paint_settlement_streets(&mut second, CX, CY, TechEra::Metallurgy);
    assert_eq!(plan_a.axis, plan_b.axis);
    assert_eq!(plan_a.plaza, plan_b.plaza);
    assert_eq!(plan_a.avenue, plan_b.avenue);
    assert_eq!(plan_a.cross_streets, plan_b.cross_streets);
    assert_eq!(plan_a.lanes, plan_b.lanes);
    assert_eq!(first.road, second.road, "road wear is not reproducible");
    assert_eq!(
        first.road_surface, second.road_surface,
        "pavement classes are not reproducible"
    );

    // Repainting the same world must be bit-identical (load calls it again).
    let before = first.road.clone();
    let before_surface = first.road_surface.clone();
    paint_settlement_streets(&mut first, CX, CY, TechEra::Metallurgy);
    assert_eq!(first.road, before, "repainting changed the road field");
    assert_eq!(
        first.road_surface, before_surface,
        "repainting changed the pavement layer"
    );

    // Save/load through the real world format: the restored street plan and
    // derived power snapshot must match the pre-save state.
    let mut sim = Simulation::new_fresh(0x0C17_1000);
    let (cx, cy) = find_open_city_centre(&sim.planet);
    let mut tribe = test_tribe(77, cx, cy);
    let hearth_rect = TileRect::from_center_size(cx, cy, BuildingKind::Hearth.footprint_tiles());
    assert!(sim.planet.rect_is_buildable(hearth_rect));
    sim.planet.reserve_building_site(hearth_rect, 1);
    tribe.buildings.push(Building::completed(
        1,
        BuildingKind::Hearth,
        hearth_rect,
        Orientation::South,
    ));
    // The fixture has no completed technology, so load re-derives
    // `StoneAndFire` for it. Paint that same era here: the round-trip check
    // must compare like with like, not a manually forced era that world load
    // will (correctly) recompute back down.
    paint_settlement_streets(&mut sim.planet, cx, cy, TechEra::StoneAndFire);
    sim.civ.tribes.push(tribe.clone());
    sim.civ.power = PowerGrid::derive_all(&sim.planet, &sim.civ.tribes);
    let road_before = sim.planet.road.clone();
    let surface_before = sim.planet.road_surface.clone();
    let power_before = sim.civ.power.clone();
    let plan_before = plan_settlement_streets(&sim.planet, cx, cy, TechEra::StoneAndFire);

    let path = std::env::temp_dir().join(format!(
        "genesis_city_plan_roundtrip_{}.bin",
        std::process::id()
    ));
    sim.save_world(&path).expect("save city world");
    let loaded = Simulation::load_world(&path).expect("load city world");
    let _ = std::fs::remove_file(&path);

    assert_eq!(loaded.planet.road, road_before, "road field changed on load");
    assert_eq!(
        loaded.planet.road_surface, surface_before,
        "pavement layer changed on load"
    );
    assert_eq!(
        loaded.civ.power, power_before,
        "derived power changed on load"
    );
    let restored = loaded
        .civ
        .tribes
        .iter()
        .find(|t| t.id == 77)
        .expect("city tribe disappeared on load");
    let plan_after = plan_settlement_streets(&loaded.planet, restored.center_x, restored.center_y, restored.era);
    assert_eq!(plan_before.axis, plan_after.axis);
    assert_eq!(plan_before.plaza, plan_after.plaza);
    assert_eq!(plan_before.avenue, plan_after.avenue);
    assert_eq!(plan_before.cross_streets, plan_after.cross_streets);
    assert_eq!(plan_before.lanes, plan_after.lanes);
}

fn find_open_city_centre(planet: &Planet) -> (f32, f32) {
    for y in (96..GRID_H as i32 - 96).step_by(16) {
        for x in (96..GRID_W as i32 - 96).step_by(16) {
            let rect = TileRect::new(x - 24, y - 24, 48, 48);
            if planet.rect_is_buildable(rect) {
                return (x as f32, y as f32);
            }
        }
    }
    panic!("generated planet has no open 48x48 city site");
}

#[test]
fn city_grows_for_a_few_years_end_to_end() {
    let mut sim = Simulation::new_fresh(CITY_SEED);
    // Keep the historical population cap: the city checks only need the real
    // advance path, not a stress test.
    sim.max_beings = sim.beings.len();
    let start = sim.elapsed_days;
    let target_days = 12.0 * 365.25;
    let mut frames = 0usize;
    while sim.elapsed_days - start < target_days {
        sim.time_scale = 365.25 / 0.05;
        sim.cpu_pressure = 0.0;
        if let Some(t) = sim
            .civ
            .tribes
            .iter()
            .max_by_key(|t| (t.member_count, std::cmp::Reverse(t.id)))
        {
            sim.beings.cognition_focus = (t.center_x, t.center_y, 140.0);
        }
        sim.advance(0.05);
        frames += 1;
        assert!(frames < 40, "simulation failed to advance twelve years");
    }

    assert!(
        !sim.civ.tribes.is_empty(),
        "no settlement survived twelve years; the city test needs a real town"
    );
    let mut total_roads = 0usize;
    for tribe in &sim.civ.tribes {
        assert!(
            tribe.center_x.is_finite() && tribe.center_y.is_finite(),
            "tribe {} has a non-finite centre",
            tribe.id
        );
        let cx = tribe.center_x.floor() as i32;
        let cy = tribe.center_y.floor() as i32;
        let radius = 72i32;
        let mut local_roads = 0usize;
        for dy in -radius..=radius {
            let y = cy + dy;
            if y < 0 || y >= GRID_H as i32 {
                continue;
            }
            for dx in -radius..=radius {
                let x = Planet::wrap_x(cx + dx);
                let idx = y as usize * GRID_W + x;
                if sim.planet.road[idx] < ROAD_TILE_MIN {
                    continue;
                }
                local_roads += 1;
                total_roads += 1;
                if sim.planet.biome[idx].is_water() || sim.planet.river[idx] {
                    assert!(
                        sim.planet.crossing[idx] != 0,
                        "ordinary road painted on water/river at ({x},{y})"
                    );
                }
            }
        }
        assert!(
            local_roads <= MAX_CITY_ROAD_TILES,
            "settlement {} has {local_roads} road tiles, above the {MAX_CITY_ROAD_TILES} bound",
            tribe.id
        );

        for b in &tribe.buildings {
            assert!(
                b.x.is_finite() && b.y.is_finite(),
                "building {} in tribe {} has a non-finite centre",
                b.id,
                tribe.id
            );
            assert!(
                !sim.planet.road_within_rect(b.footprint, 0),
                "building {} in tribe {} covers a street",
                b.id,
                tribe.id
            );
            assert!(
                sim.planet.road_near(b.door.0, b.door.1, ACCESS_ROAD_MAX_TILES),
                "building {} in tribe {} has no reachable street from door {:?}",
                b.id,
                tribe.id,
                b.door
            );
        }

        let power = sim
            .civ
            .power
            .tribe_power(tribe.id)
            .expect("every tribe has a power snapshot");
        if !power.electrified {
            assert_eq!(power.generation, 0.0);
            assert_eq!(power.demand, 0.0);
            assert_eq!(power.coverage, 0.0);
            assert_eq!(power.powered_count(), 0);
        }
    }
    assert!(
        total_roads > 24,
        "twelve years produced no usable street network: {total_roads} road tiles"
    );

    // A city must actually build, not just paint streets. Count every building
    // and require at least one operational home beyond the founding hearth.
    let built: usize = sim
        .civ
        .tribes
        .iter()
        .map(|t| t.buildings.len())
        .sum();
    let homes: usize = sim
        .civ
        .tribes
        .iter()
        .flat_map(|t| t.buildings.iter())
        .filter(|b| b.kind.is_home() && b.is_operational())
        .count();
    let summary: Vec<(BuildingKind, usize, bool)> = sim
        .civ
        .tribes
        .iter()
        .flat_map(|t| t.buildings.iter())
        .map(|b| (b.kind, b.footprint.tile_count(), b.is_operational()))
        .collect();
    assert!(
        built >= 3,
        "twelve years produced only {built} building(s) {summary:?}; the settlement never grew"
    );
    assert!(
        homes >= 1,
        "twelve years produced no operational home; the settlement is still a camp ({summary:?})"
    );
}

/// Bounded timing probe for the plan + door-connector work.
///
/// Ignored by default because wall-clock assertions are noisy on shared CI.
/// The budget is deliberately generous (8 s for 24 plans and 144 connectors);
/// a healthy release build finishes in well under a second on a desktop.
#[test]
#[ignore = "timing probe; run with --ignored --nocapture"]
fn city_plan_and_access_performance_budget() {
    let mut planet = Planet::flat_test();
    let start = Instant::now();
    let mut plans = 0usize;
    let mut connectors = 0usize;
    for i in 0..24i32 {
        let cx = 100.0 + (i % 6) as f32 * 90.0;
        let cy = 100.0 + (i / 6) as f32 * 90.0;
        let plan = plan_settlement_streets(&planet, cx, cy, TechEra::Metallurgy);
        assert!(plan.avenue.len() >= 3);
        plans += 1;
        // Six short door connectors per town, using the same bounded API the
        // settlement pass uses.
        for street in plan.cross_streets.iter().take(3) {
            let target = (street[1].0.floor() as i32, street[1].1.floor() as i32);
            let from = (cx as i32, cy as i32 + 9);
            planet.paint_access_road(from, target, RoadSurface::Paved, false);
            connectors += 1;
        }
        for lane in plan.lanes.iter().take(3) {
            let target = (lane[0].0.floor() as i32, lane[0].1.floor() as i32);
            let from = (cx as i32 + 7, cy as i32);
            planet.paint_access_road(from, target, RoadSurface::Paved, false);
            connectors += 1;
        }
    }
    let elapsed = start.elapsed();
    eprintln!(
        "city plan/access pass: {plans} plans + {connectors} connectors in {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_secs(8),
        "city plan/access pass took {elapsed:?}, above the generous 8 s budget"
    );
}
