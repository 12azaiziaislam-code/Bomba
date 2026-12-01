//! Derived settlement electricity model.
//!
//! Electricity is not a free global flag. After a tribe has really researched
//! [`TechId::Electricity`], operational workshops run generators, the
//! settlement road network distributes the current, and every completed
//! building draws its own load. The model is derived from the authoritative
//! `Tribe` (technology, buildings, condition, workers) and `Planet` (road
//! tiles), so it needs no save fields and stays stable across save/load.
//!
//! The public surface is deliberately small:
//!
//! * [`tribe_power`] produces the `{ generation, demand, coverage }` snapshot;
//! * [`powered`] answers whether one building currently has electricity;
//! * [`PowerGrid`] caches the derivation for every tribe in a tick and powers
//!   per-building lookups used by the UI and renderer.
//!
//! Before electricity every building reports unpowered and both generation and
//! demand are zero: there are no electrical appliances to demand anything yet.

use crate::sim::civilization::{Building, BuildingKind, Tribe};
use crate::sim::planet::{Planet, GRID_W, ROAD_TILE_MIN};
use crate::sim::tech::TechId;
use std::collections::{BTreeMap, HashMap};

/// Generator output of one operational workshop. Workshops are the settlement
/// buildings that the Electricity node unlocks ("generators") and are already
/// part of the full placement/construction pipeline, so no extra building kind
/// is introduced.
pub const WORKSHOP_GENERATION: f32 = 7.0;
/// A laboratory keeps a small backup generator for instruments.
pub const LAB_GENERATION: f32 = 2.0;

/// How many tiles away from its footprint a building may find the street that
/// carries its service drop.
pub const ROAD_REACH_TILES: i32 = 3;
/// Buildings closer than this gap are treated as directly wired together even
/// without a street between them.
pub const ADJACENCY_TILES: f32 = 3.0;
/// Minimum share of its demand a building must receive to count as powered.
/// A lower share is a brownout: the service exists but is not usable.
pub const POWERED_MIN_SHARE: f32 = 0.5;

/// Electrical demand of a completed, operational building.
pub fn building_demand(kind: BuildingKind) -> f32 {
    match kind {
        BuildingKind::Hearth => 0.15,
        BuildingKind::Hut => 0.40,
        BuildingKind::House => 1.00,
        BuildingKind::Estate => 2.00,
        BuildingKind::FarmPlot => 0.35,
        BuildingKind::Barn => 0.25,
        BuildingKind::Clinic => 1.40,
        BuildingKind::Academy => 1.20,
        BuildingKind::Workshop => 3.50,
        BuildingKind::Lab => 4.50,
        BuildingKind::Market => 2.00,
        BuildingKind::Launchpad => 5.00,
    }
}

/// Gross generation of a completed, operational building. Only workshops and
/// laboratories contain generators.
pub fn building_generation(kind: BuildingKind) -> f32 {
    match kind {
        BuildingKind::Workshop => WORKSHOP_GENERATION,
        BuildingKind::Lab => LAB_GENERATION,
        _ => 0.0,
    }
}

/// Load-shedding order. Life support and homes stay lit longest; industrial and
/// agricultural loads are shed first. Ties are broken by building id.
fn power_priority(kind: BuildingKind) -> u8 {
    match kind {
        BuildingKind::Clinic => 0,
        BuildingKind::House | BuildingKind::Hut | BuildingKind::Hearth => 1,
        BuildingKind::Lab | BuildingKind::Academy | BuildingKind::Launchpad => 2,
        BuildingKind::Estate => 3,
        BuildingKind::Workshop => 4,
        BuildingKind::Market => 5,
        BuildingKind::FarmPlot | BuildingKind::Barn => 6,
    }
}

/// One building's derived electrical state.
#[derive(Clone, Debug, PartialEq)]
pub struct BuildingPower {
    pub building_id: u32,
    pub kind: BuildingKind,
    /// Load the building would draw if the grid could serve it.
    pub demand: f32,
    /// Gross output contributed by this building (workshops and labs only).
    pub generation: f32,
    /// True when the building is reachable through streets/adjacency or is a
    /// generator that powers itself.
    pub connected: bool,
    /// True when enough of this building's load was actually served.
    pub powered: bool,
    /// Demand actually met this tick. A brownout leaves this below `demand`.
    pub served: f32,
}

/// Per-tribe power readout. `coverage` is `served / demand` in `0..=1`.
#[derive(Clone, Debug, PartialEq)]
pub struct TribePower {
    pub tribe_id: u32,
    /// True once the tribe has completed the Electricity technology node.
    pub electrified: bool,
    /// Gross generation in power units.
    pub generation: f32,
    /// Total load of operational buildings that expect electricity.
    pub demand: f32,
    /// Demand actually served after connectivity and brownouts.
    pub served: f32,
    /// `served / demand`, zero before electricity or when nothing draws power.
    pub coverage: f32,
    /// Unserved demand (`demand - served`).
    pub brownout: f32,
    pub buildings: Vec<BuildingPower>,
}

impl Default for TribePower {
    fn default() -> Self {
        Self {
            tribe_id: 0,
            electrified: false,
            generation: 0.0,
            demand: 0.0,
            served: 0.0,
            coverage: 0.0,
            brownout: 0.0,
            buildings: Vec::new(),
        }
    }
}

impl TribePower {
    pub fn powered(&self, building_id: u32) -> bool {
        self.buildings
            .iter()
            .find(|b| b.building_id == building_id)
            .map(|b| b.powered)
            .unwrap_or(false)
    }

    pub fn building(&self, building_id: u32) -> Option<&BuildingPower> {
        self.buildings.iter().find(|b| b.building_id == building_id)
    }

    pub fn powered_count(&self) -> usize {
        self.buildings.iter().filter(|b| b.powered).count()
    }
}

/// Snapshot for every tribe at one tick. This is derived state: it is never
/// written to a world save.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PowerGrid {
    tribes: BTreeMap<u32, TribePower>,
    by_building: BTreeMap<u32, (u32, usize)>,
}

impl PowerGrid {
    pub fn derive_all(planet: &Planet, tribes: &[Tribe]) -> Self {
        let mut grid = Self::default();
        for tribe in tribes {
            let snapshot = tribe_power(planet, tribe);
            for (index, building) in snapshot.buildings.iter().enumerate() {
                grid.by_building
                    .insert(building.building_id, (tribe.id, index));
            }
            grid.tribes.insert(tribe.id, snapshot);
        }
        grid
    }

    pub fn tribe_power(&self, tribe_id: u32) -> Option<&TribePower> {
        self.tribes.get(&tribe_id)
    }

    /// Whether a building has electricity right now. Unknown buildings are
    /// unpowered, never implicitly live.
    pub fn powered(&self, building_id: u32) -> bool {
        self.by_building
            .get(&building_id)
            .and_then(|&(tribe_id, index)| {
                self.tribes
                    .get(&tribe_id)
                    .and_then(|snapshot| snapshot.buildings.get(index))
            })
            .map(|b| b.powered)
            .unwrap_or(false)
    }

    pub fn coverage(&self, tribe_id: u32) -> f32 {
        self.tribe_power(tribe_id)
            .map(|p| p.coverage)
            .unwrap_or(0.0)
    }

    pub fn is_empty(&self) -> bool {
        self.tribes.is_empty()
    }
}

/// Derive the electricity snapshot for one settlement.
///
/// This is a pure function of the authoritative state. It never reads the
/// infrastructure cache, never consumes RNG and never mutates anything, so the
/// same planet and tribe always produce the same result.
pub fn tribe_power(planet: &Planet, tribe: &Tribe) -> TribePower {
    let electrified = tribe.tech.is_complete(TechId::Electricity);
    let mut out = TribePower {
        tribe_id: tribe.id,
        electrified,
        ..TribePower::default()
    };

    // Before the technology exists nothing is wired and nothing expects power.
    if !electrified {
        for b in &tribe.buildings {
            out.buildings.push(BuildingPower {
                building_id: b.id,
                kind: b.kind,
                demand: 0.0,
                generation: 0.0,
                connected: false,
                powered: false,
                served: 0.0,
            });
        }
        return out;
    }

    // Only operating, completed structures participate. A building under
    // construction is not yet on the grid.
    let active: Vec<&Building> = tribe
        .buildings
        .iter()
        .filter(|b| b.is_operational())
        .collect();
    if active.is_empty() {
        return out;
    }

    let connectivity = BuildingConnectivity::derive(planet, tribe, &active);
    let mut gens = vec![0.0f32; active.len()];
    let mut loads = vec![0.0f32; active.len()];
    for (i, b) in active.iter().enumerate() {
        let condition = b.condition.clamp(0.0, 1.0);
        gens[i] = building_generation(b.kind) * condition;
        loads[i] = building_demand(b.kind);
    }

    // Group buildings by physical component. Generators feed only their own
    // component, so an unrelated street or settlement cannot share power.
    let mut components: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..active.len() {
        let root = connectivity.find(i);
        components.entry(root).or_default().push(i);
    }

    let mut served = vec![0.0f32; active.len()];
    let mut connected = vec![false; active.len()];
    let mut amount_generation = 0.0f32;
    let mut amount_demand = 0.0f32;

    for members in components.values() {
        let component_generation: f32 = members.iter().map(|&i| gens[i]).sum();
        let component_demand: f32 = members.iter().map(|&i| loads[i]).sum();
        let component_road = members.iter().any(|&i| connectivity.reaches_road[i]);
        let component_on_grid = component_road || component_generation > 1e-4;

        let mut order: Vec<usize> = members.clone();
        order.sort_by(|&a, &b| {
            power_priority(active[a].kind)
                .cmp(&power_priority(active[b].kind))
                .then_with(|| active[a].id.cmp(&active[b].id))
        });

        let mut remaining = component_generation.max(0.0);
        for index in order {
            let take = loads[index].max(0.0).min(remaining.max(0.0));
            remaining -= take;
            served[index] = take;
            connected[index] = component_on_grid;
        }

        amount_generation += component_generation;
        amount_demand += component_demand;
    }

    for (i, b) in active.iter().enumerate() {
        let demand = loads[i].max(0.0);
        let got = served[i].clamp(0.0, demand);
        let powered = if demand <= 1e-4 {
            gens[i] > 1e-4 && connected[i]
        } else {
            got + 1e-4 >= demand * POWERED_MIN_SHARE
        };
        out.buildings.push(BuildingPower {
            building_id: b.id,
            kind: b.kind,
            demand,
            generation: gens[i],
            connected: connected[i],
            powered,
            served: got,
        });
    }

    out.generation = amount_generation;
    out.demand = amount_demand;
    out.served = served.iter().sum();
    out.coverage = if amount_demand > 1e-4 {
        (out.served / amount_demand).clamp(0.0, 1.0)
    } else {
        0.0
    };
    out.brownout = (out.demand - out.served).max(0.0);
    out
}

/// Convenience wrapper for a single building lookup.
pub fn powered(planet: &Planet, tribe: &Tribe, building_id: u32) -> bool {
    tribe_power(planet, tribe).powered(building_id)
}

/// Union-find over buildings and the local street network.
struct BuildingConnectivity {
    parent: Vec<usize>,
    reaches_road: Vec<bool>,
    /// Building indexes that touch each street component root.
    road_owner: HashMap<usize, usize>,
}

impl BuildingConnectivity {
    fn find(&self, mut i: usize) -> usize {
        // Path halving without mutation: the union graph is complete by the
        // time lookups run, so a read-only climb is enough.
        while i < self.parent.len() && self.parent[i] != i {
            i = self.parent[i];
        }
        i
    }

    fn derive(planet: &Planet, tribe: &Tribe, active: &[&Building]) -> Self {
        let n = active.len();
        let mut conn = Self {
            parent: (0..n).collect(),
            reaches_road: vec![false; n],
            road_owner: HashMap::new(),
        };
        if n == 0 {
            return conn;
        }

        // Bounded window around the settlement. Roads are only inspected here,
        // never across the whole planet, and the window wraps with the world.
        let reach = tribe.territory_radius.clamp(12.0, 96.0) as i32 + 8;
        let cx = tribe.center_x.rem_euclid(GRID_W as f32);
        let cy = tribe
            .center_y
            .clamp(0.0, (crate::sim::planet::GRID_H - 1) as f32);
        let x0 = cx.floor() as i32 - reach;
        let y0 = (cy.floor() as i32 - reach).max(0);
        let y1 = (cy.floor() as i32 + reach).min(crate::sim::planet::GRID_H as i32 - 1);
        let w = (reach * 2 + 1) as usize;
        let h = (y1 - y0 + 1).max(1) as usize;

        // Street tiles in the window form connected components.
        let tile_count = w * h;
        let mut roads = UnionFind::new(tile_count);
        let mut is_road = vec![false; tile_count];
        for ly in 0..h {
            let wy = y0 + ly as i32;
            for lx in 0..w {
                let wx = (x0 + lx as i32).rem_euclid(GRID_W as i32) as usize;
                let index = wy as usize * GRID_W + wx;
                if planet.road.get(index).copied().unwrap_or(0) >= ROAD_TILE_MIN {
                    let local = ly * w + lx;
                    is_road[local] = true;
                    roads.parent[local] = local;
                }
            }
        }
        for ly in 0..h {
            for lx in 0..w {
                let local = ly * w + lx;
                if !is_road[local] {
                    continue;
                }
                if lx + 1 < w && is_road[local + 1] {
                    roads.union(local, local + 1);
                }
                if ly + 1 < h && is_road[local + w] {
                    roads.union(local, local + w);
                }
            }
        }

        // Wire each building to every street component it fronts.
        for (i, b) in active.iter().enumerate() {
            let rect = b.footprint;
            let pad = ROAD_REACH_TILES;
            let mut roots: Vec<usize> = Vec::new();
            for iy in (rect.y - pad)..=(rect.bottom() - 1 + pad) {
                if iy < 0 || iy >= crate::sim::planet::GRID_H as i32 {
                    continue;
                }
                for ix in (rect.x - pad)..=(rect.right() - 1 + pad) {
                    let inside =
                        ix >= rect.x && ix < rect.right() && iy >= rect.y && iy < rect.bottom();
                    if inside {
                        continue;
                    }
                    // Keep the scan inside the same wrapped settlement window.
                    if wrapped_dx(ix as f32, cx) > reach as f32 {
                        continue;
                    }
                    let lx = (ix - x0).rem_euclid(w as i32) as usize;
                    let ly = (iy - y0) as usize;
                    if ly >= h {
                        continue;
                    }
                    let local = ly * w + lx;
                    if !is_road[local] {
                        continue;
                    }
                    let root = roads.find(local);
                    if !roots.contains(&root) {
                        roots.push(root);
                    }
                }
            }
            roots.sort_unstable();
            for root in roots {
                conn.reaches_road[i] = true;
                if let Some(&other) = conn.road_owner.get(&root) {
                    conn.union(i, other);
                } else {
                    conn.road_owner.insert(root, i);
                }
            }
        }

        // Direct drops between neighbouring buildings do not need a street.
        for i in 0..n {
            for j in (i + 1)..n {
                if rect_gap(active[i].footprint, active[j].footprint) <= ADJACENCY_TILES {
                    conn.union(i, j);
                }
            }
        }
        conn
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            // Keep the lower index as the root. This mirrors the deterministic
            // ordering of the building list and keeps snapshots stable.
            let (root, child) = if ra < rb { (ra, rb) } else { (rb, ra) };
            self.parent[child] = root;
        }
    }
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&self, mut i: usize) -> usize {
        while i < self.parent.len() && self.parent[i] != i {
            i = self.parent[i];
        }
        i
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            let (root, child) = if ra < rb { (ra, rb) } else { (rb, ra) };
            self.parent[child] = root;
        }
    }
}

/// Gap in tiles between two axis-aligned footprints, honouring x wrapping.
fn rect_gap(a: crate::sim::civilization::TileRect, b: crate::sim::civilization::TileRect) -> f32 {
    let (acx, acy) = a.center();
    let (bcx, bcy) = b.center();
    let dx = (wrapped_dx(acx, bcx) - (a.w + b.w) as f32 * 0.5).max(0.0);
    let dy = ((acy - bcy).abs() - (a.h + b.h) as f32 * 0.5).max(0.0);
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn wrapped_dx(a: f32, b: f32) -> f32 {
    let d = (a - b).abs() % GRID_W as f32;
    d.min(GRID_W as f32 - d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::civilization::{CultureStyle, GovType, Orientation, TileRect, TribePolicy};
    use crate::sim::planet::{Planet, GRID_W};
    use crate::sim::social::TribeLanguage;
    use crate::sim::tech::{TechEra, TechId, TechState};
    use rand::SeedableRng;

    fn fixture_tribe(id: u32, cx: f32, cy: f32) -> Tribe {
        Tribe {
            id,
            name: format!("Tribe {id}"),
            culture: CultureStyle::Timberland,
            color: [80, 120, 90],
            center_x: cx,
            center_y: cy,
            territory_radius: 48.0,
            founded_year: 1.0,
            member_count: 40,
            gov_type: GovType::TribalCouncil,
            policy: TribePolicy::FocusIndustryAndSpace,
            leader_id: None,
            approval: 0.7,
            tax_rate: 0.4,
            election_timer_days: 100.0,
            last_election: None,
            food_stock: 200.0,
            wood_stock: 100.0,
            ore_stock: 100.0,
            goods_stock: 100.0,
            materials: 300.0,
            known_discoveries: 0,
            archived_discoveries: 0,
            tech: TechState::new(),
            era: TechEra::StoneAndFire,
            tools_crafted: 0,
            buildings: Vec::new(),
            farms: 0,
            clinics: 0,
            schools: 0,
            workshops: 0,
            labs: 0,
            markets: 0,
            has_launchpad: false,
            language: {
                let mut rng = rand::rngs::StdRng::seed_from_u64(0x50A1 + id as u64);
                TribeLanguage::new(&mut rng)
            },
        }
    }

    fn electrify(tribe: &mut Tribe) {
        tribe.tech = TechState::from_parts(TechId::Electricity.bit(), [0.0; TechId::COUNT]);
        tribe.era = TechEra::Engineering;
    }

    fn add_building(tribe: &mut Tribe, id: u32, kind: BuildingKind, x: f32, y: f32) {
        tribe.buildings.push(Building::completed(
            id,
            kind,
            TileRect::new(x as i32 - 1, y as i32 - 1, 2, 2),
            Orientation::South,
        ));
    }

    fn road_line(planet: &mut Planet, x0: i32, x1: i32, y: i32) {
        for x in x0..=x1 {
            let wx = x.rem_euclid(GRID_W as i32) as usize;
            planet.road[y as usize * GRID_W + wx] = 200;
        }
    }

    #[test]
    fn no_power_before_electricity() {
        let mut planet = Planet::flat_test();
        road_line(&mut planet, 90, 150, 130);
        let mut tribe = fixture_tribe(1, 120.0, 120.0);
        add_building(&mut tribe, 10, BuildingKind::House, 112.0, 128.0);
        add_building(&mut tribe, 11, BuildingKind::Workshop, 124.0, 128.0);

        let p = tribe_power(&planet, &tribe);
        assert!(!p.electrified);
        assert_eq!(p.generation, 0.0);
        assert_eq!(p.demand, 0.0);
        assert_eq!(p.coverage, 0.0);
        assert_eq!(p.powered_count(), 0);
        assert!(!powered(&planet, &tribe, 10));
        assert!(!powered(&planet, &tribe, 11));
    }

    #[test]
    fn coverage_grows_with_generation() {
        let mut planet = Planet::flat_test();
        road_line(&mut planet, 90, 170, 130);
        let mut tribe = fixture_tribe(2, 120.0, 120.0);
        electrify(&mut tribe);
        // Ten houses around the street: ten units of load before generators.
        for i in 0..10 {
            add_building(
                &mut tribe,
                100 + i,
                BuildingKind::House,
                98.0 + i as f32 * 6.0,
                128.0,
            );
        }

        let mut previous = 0.0f32;
        for (i, expected_gen) in [0.0f32, 7.0, 14.0, 21.0].into_iter().enumerate() {
            if i > 0 {
                add_building(
                    &mut tribe,
                    200 + i as u32,
                    BuildingKind::Workshop,
                    102.0 + i as f32 * 12.0,
                    128.0,
                );
            }
            let p = tribe_power(&planet, &tribe);
            assert!(p.electrified);
            assert!(
                (p.generation - expected_gen).abs() < 1e-3,
                "expected {expected_gen}, got {}",
                p.generation
            );
            assert!(p.coverage + 1e-4 >= previous, "coverage must not fall");
            assert!(p.coverage <= 1.0);
            previous = p.coverage;
        }
        assert!(previous > 0.99, "enough generators should cover the town");
    }

    #[test]
    fn demand_and_brownout_math() {
        let mut planet = Planet::flat_test();
        road_line(&mut planet, 90, 170, 130);
        let mut tribe = fixture_tribe(3, 120.0, 120.0);
        electrify(&mut tribe);
        add_building(&mut tribe, 10, BuildingKind::Workshop, 112.0, 128.0);
        for i in 0..10 {
            add_building(
                &mut tribe,
                100 + i,
                BuildingKind::House,
                96.0 + i as f32 * 4.5,
                128.0,
            );
        }

        let p = tribe_power(&planet, &tribe);
        // 1 workshop (3.5) + 10 houses (1.0 each).
        assert!((p.demand - 13.5).abs() < 1e-4, "demand {}", p.demand);
        assert!((p.generation - WORKSHOP_GENERATION).abs() < 1e-4);
        assert!(
            (p.served - WORKSHOP_GENERATION).abs() < 1e-4,
            "served {}",
            p.served
        );
        assert!((p.brownout - (p.demand - p.served)).abs() < 1e-4);
        assert!((p.coverage - p.served / p.demand).abs() < 1e-4);
        assert!(p.brownout > 0.0, "shortage must produce a brownout");
        assert!(
            p.buildings.iter().any(|b| !b.powered),
            "a brownout leaves some buildings unpowered"
        );
        for b in &p.buildings {
            assert!(b.served <= b.demand + 1e-4);
            if b.powered {
                assert!(b.served + 1e-4 >= b.demand * POWERED_MIN_SHARE);
            }
        }
    }

    #[test]
    fn unrelated_tribes_are_isolated() {
        let mut planet = Planet::flat_test();
        road_line(&mut planet, 90, 170, 130);
        road_line(&mut planet, 850, 950, 330);

        let mut a = fixture_tribe(10, 120.0, 120.0);
        electrify(&mut a);
        add_building(&mut a, 10, BuildingKind::Workshop, 116.0, 128.0);
        add_building(&mut a, 11, BuildingKind::House, 126.0, 128.0);

        let mut b = fixture_tribe(11, 900.0, 320.0);
        electrify(&mut b);
        add_building(&mut b, 20, BuildingKind::House, 900.0, 328.0);

        let grid = PowerGrid::derive_all(&planet, &[a, b]);
        let pa = grid.tribe_power(10).expect("tribe a");
        let pb = grid.tribe_power(11).expect("tribe b");
        assert!(pa.coverage > 0.99, "a coverage {}", pa.coverage);
        assert_eq!(pb.generation, 0.0);
        assert_eq!(pb.coverage, 0.0);
        assert!(grid.powered(11));
        assert!(!grid.powered(20));
    }

    #[test]
    fn power_demand_is_seed_and_state_deterministic() {
        let mut planet = Planet::flat_test();
        road_line(&mut planet, 90, 170, 130);
        let mut tribe = fixture_tribe(7, 120.0, 120.0);
        electrify(&mut tribe);
        add_building(&mut tribe, 1, BuildingKind::Workshop, 112.0, 128.0);
        add_building(&mut tribe, 2, BuildingKind::House, 120.0, 128.0);
        add_building(&mut tribe, 3, BuildingKind::Lab, 132.0, 128.0);

        let first = tribe_power(&planet, &tribe);
        let second = tribe_power(&planet, &tribe);
        assert_eq!(first, second);

        // Rebuilding the identical authoritative state from a fresh flat
        // planet and tribe clone yields the same snapshot: no hidden clocks,
        // RNG or map-order dependence.
        let mut planet_again = Planet::flat_test();
        road_line(&mut planet_again, 90, 170, 130);
        let clone = tribe.clone();
        let third = tribe_power(&planet_again, &clone);
        assert_eq!(first, third);

        let grid_a = PowerGrid::derive_all(&planet, &[tribe.clone()]);
        let grid_b = PowerGrid::derive_all(&planet_again, &[clone]);
        assert_eq!(grid_a, grid_b);
    }

    #[test]
    fn adjacency_without_roads_still_powers_neighbours() {
        let planet = Planet::flat_test();
        let mut tribe = fixture_tribe(8, 120.0, 120.0);
        electrify(&mut tribe);
        // Footprints touch each other but no road exists.
        add_building(&mut tribe, 1, BuildingKind::Workshop, 120.0, 120.0);
        add_building(&mut tribe, 2, BuildingKind::House, 123.0, 120.0);
        // Far away and not adjacent: no street, no service.
        add_building(&mut tribe, 3, BuildingKind::House, 152.0, 120.0);

        let p = tribe_power(&planet, &tribe);
        assert!(p.powered(1), "the generator powers itself");
        assert!(p.powered(2), "the adjacent house shares the drop");
        assert!(!p.powered(3), "an unconnected house stays dark");
        assert!(
            p.coverage > 0.8 && p.coverage < 1.0,
            "only the connected part of the load is served: {}",
            p.coverage
        );
    }
}
