# Cities: streets, frontage, surfaces and power

This document describes what actually makes a settlement a *city* in the
current simulation, where each rule lives in code, and what is still missing.
It is written against the `wave/city_tests` branch, which contains the street
plan, street-facing placement, access connectors, era paving and derived power
grid, but **not** the parallel district and lamp/lit-building renderer work.

The short version:

- a settlement immediately receives a deterministic street skeleton: one
  widened avenue, a ragged plaza, cross streets and a few outer lanes;
- later buildings are placed against those streets with a small front yard and
  a one-tile gap between plots;
- every door gets a short access connector when it is not already on the road
  network;
- pavement class follows the settlement's era and only ever upgrades;
- electricity is a **derived** result of real workshops, real buildings and the
  real road graph - it is zero before the Electricity technology exists.

## 1. Street plan

File: `src/sim/streets.rs`

`plan_settlement_streets(planet, cx, cy, era)` is a pure function of the
centre, the local terrain and the era. The seed comes only from the centre
coordinates:

- `street_seed(cx, cy)` hashes the centre bits, so the same settlement always
  gets the same geometry before a save, after a load, and after an era change;
- the main avenue follows whichever cardinal axis (east-west or north-south)
  has more clear, walkable ground through the centre;
- a ragged central plaza of radius 3.0-4.5 tiles opens around the centre;
- cross streets leave the avenue every 6-10 tiles, alternating sides, and are
  clipped to clear ground;
- up to four short outer lanes run parallel to the avenue.

Every run is clipped by `Planet::street_ground_ok_at`, which rejects water,
rivers, mountains/snow peaks, reserved building footprints, the map edge and
slopes steeper than the pavement class can follow. This is why a plan can be
short or one-sided on a shoreline: it stops instead of paving the sea.

All geometry is bounded:

| Bound | Value |
| --- | --- |
| Avenue half-length | `MAX_AVENUE_HALF = 30` tiles (60 total) |
| Cross-street spacing | `CROSS_SPACING_MIN/MAX = 6.0/10.0` tiles |
| Cross streets per settlement | `MAX_CROSS_STREETS = 10` |
| Outer lanes | `MAX_LANES = 4`, `MAX_LANE_HALF = 8` tiles |

`paint_settlement_streets(planet, cx, cy, era)` runs the plan and stamps it
through `Planet::paint_street_path` and `Planet::paint_street_plaza`
(`src/sim/planet.rs`). Painting is idempotent and only raises wear and pavement
class. It never creates a road tile on a building, water or river tile.

The plan is painted at founding in
`CivilizationSystem::try_found_tribe` (`src/sim/civilization.rs`) and re-painted
when a tribe enters a new era. It is also re-painted after a world load in
`Simulation::load_world` (`src/sim/mod.rs`), because it is derived state rather
than a saved array.

## 2. Road surfaces and the era gate

Files: `src/sim/planet.rs`, `src/sim/infrastructure.rs`, `src/sim/streets.rs`

A road tile has two independent values:

- `road: Vec<u8>` - visible wear/strength (`ROAD_TILE_MIN = 24` means "real
  road");
- `road_surface: Vec<u8>` - pavement class (`RoadSurface as u8`).

`RoadSurface::settlement_target(era)` is the single era gate used by both new
construction and settlement repaving:

| Era | Surface |
| --- | --- |
| Stone & Fire | `Trail` (0) |
| Agriculture | `Dirt` (1) |
| Medicine | `Cart` (2) |
| Metallurgy, Writing & Schools | `Paved` (3) |
| Engineering, Computing, Aerospace | `Asphalt` (4) |

`RoadSurface::from_era` is an alias of `settlement_target`, so a newly cut link
and the town's main street cannot disagree for the same era. `Railway` (5) is a
separate infrastructure surface and sorts above all paved classes.

Two paving paths exist:

1. **Whole-settlement repaint** - an era change calls
   `paint_settlement_streets` again. Geometry is stable; the avenue widens and
   every planned tile is raised to the new class.
2. **Bounded incremental paving** - each infrastructure tick calls
   `Planet::upgrade_settlement_road_surfaces(cx, cy, radius, target,
   SETTLEMENT_PAVING_PER_TICK)` (`SETTLEMENT_PAVING_PER_TICK = 64`). It only
   touches tiles that are already roads, one class at a time, and never cuts a
   new street.

`RoadSurface::upgraded_toward` is monotonic: `Trail -> Dirt -> Cart -> Paved ->
Asphalt`; a surface at or above the target is returned unchanged, and a rail
bed is never stripped. Repainting with an older era therefore cannot downgrade
a better road. Tests assert this tile by tile.

## 3. Frontage, setbacks and access

Files: `src/sim/civilization.rs`, `src/sim/planet.rs`

When a settlement has roads, `find_build_spot` sends every new building through
the street-plot path instead of the organic radius fallback:

- `try_street_plot` ranks the nearest `STREET_ROAD_BUDGET = 256` road tiles to
  the settlement centre, then probes all four frontages;
- `street_setbacks(kind)` gives homes a 1-2 tile front yard, farms and barns
  2-3 tiles, and other buildings 1-3 tiles;
- `STREET_PLOT_GAP = 1.0` keeps at least one free tile between neighbouring
  footprints;
- `street_plot_rect` places the footprint so its door edge faces the kerb;
- `nearest_street_tile` chooses the actual nearest street and
  `facing_orientation` turns the door toward it, so the door faces the street
  it fronts rather than the arbitrary tile that seeded the search.

Placement rejects any rectangle that already contains a road.
`Planet::reserve_building_site` reserves the whole footprint and clears road
wear, pavement, biomass and flood water from it, so a finished building can
never be painted over by a later street plan.

The amortised connector pass in `CivilizationSystem::connect_building_roads`
runs every civilization tick:

- at most `ROAD_ACCESS_PER_TICK = 4` operational buildings are examined;
- a door already within one tile of a road is left alone;
- otherwise `Planet::paint_access_road` carves a short, two-bend, axis-aligned
  route to the nearest road tile or the settlement anchor;
- the route is limited to `ACCESS_ROAD_MAX_TILES = 24` Manhattan tiles;
- water, rivers and occupied footprints are refused, so a connector cannot cut
  through a neighbour's house;
- busy landings shared by several doors are widened by one deterministic lane.

This pass is intentionally amortised. A large town does not get every door
connected in one tick; it fills in over time. Frontage placement usually means
the door is already near a street, so the connector is only a safety net.

## 4. Districts, lighting and the renderer

**Districts are not implemented on this branch.** The parallel wave that owns
districts/zoning has not been merged here. The current model has one
settlement-scale plan (avenue, plaza, cross streets, lanes) and per-building
frontage. Do not expect a district API, zoning map, or district-level power
balancing in this tree.

**Lamps and lit-building rendering are also not on this branch.** The lamp/lit
agents run in parallel and may add a renderer-side consumer of the power
snapshot. What exists here is the data they need:

- `PowerGrid` (`src/sim/power_grid.rs`) reports, per building, `connected`,
  `powered`, `served` and `demand`;
- `Simulation::civ.power` is refreshed every civilization tick and after load;
- a renderer can therefore ask `sim.civ.power.powered(building_id)` without
  re-deriving anything.

Until that merge lands, this branch has no lamp entity, no light map and no
visual night-time lighting. `CITIES.md` should be updated when those features
land rather than claiming them early.

## 5. Power grid

File: `src/sim/power_grid.rs`

Electricity is derived from authoritative state, never stored in the save:

- `tribe_power(planet, tribe)` produces `TribePower`;
- `PowerGrid::derive_all(planet, tribes)` caches one snapshot per tribe and an
  index from building id to snapshot;
- `powered(planet, tribe, building_id)` is the single-building convenience
  wrapper.

Generation:

- only operational `Workshop` buildings generate (`WORKSHOP_GENERATION = 7.0`);
- operational `Lab` buildings supply a small backup (`LAB_GENERATION = 2.0`);
- generator output is scaled by the building's condition.

Demand is per completed, operational building (`building_demand`): homes and
hearths are small, clinics/academies/markets are medium, workshops/labs and
launchpads are large.

Connectivity is a union-find over:

- **road components** - a building within `ROAD_REACH_TILES = 3` of a real road
  tile joins that street component;
- **direct adjacency** - buildings whose footprints are within
  `ADJACENCY_TILES = 3.0` share a drop even without a street between them.

Each physical component is balanced separately: a generator only feeds its own
street/adjacency component, so a workshop in one town cannot light a house on
another continent. Generators and buildings with no road still form a component
(self-power for the generator), while an isolated non-generator stays dark.

Load shedding is deterministic: clinics first, then homes, then labs/academies,
estates, workshops, markets, and finally farms/barns; ties break by building id.
A building counts as `powered` only when at least
`POWERED_MIN_SHARE = 0.5` of its demand is served. `coverage` is
`served / demand`; `brownout` is `demand - served`.

Before the tribe completes the `TechId::Electricity` node every building is
reported unpowered and generation, demand and coverage are exactly zero. This
is deliberate: a Stone Age hut has no electrical appliances to demand power,
and the UI must not show a fake pre-electric grid.

At the civilization tick (`CivilizationSystem::step`) the snapshots are rebuilt
after building placement and access-road work, then fed into infrastructure and
the economy. `Simulation::load_world` rebuilds them from the restored buildings,
technology and road tiles, so the first frame after load matches the last frame
before saving.

## 6. What the tests cover

File: `src/sim/city_plan.rs` (test-only module, registered in `src/sim/mod.rs`)

| Test | Assertion |
| --- | --- |
| `city_street_plan_paints_a_connected_bounded_grid` | avenue, plaza and >= 2 cross streets exist; road count is bounded; >= 80% of street tiles are in one component; every cross street meets the connected avenue; plan geometry is finite and inside its envelope |
| `city_buildings_front_roads_without_covering_them` | buildings placed through the real placement path keep their whole footprint, never include a road tile, have a door near a street in the facing cone, and keep >= 1 free tile from every neighbour |
| `city_never_paints_roads_on_water_rivers_or_bad_coordinates` | a deep-water channel and a river are cut through the settlement; no road or invalid pavement appears on them; all plan coordinates are finite |
| `city_road_surface_follows_era_without_downgrade` | Agriculture reaches `Dirt`, Medicine reaches `Cart`, Metallurgy reaches `Paved`; repainting and incremental paving never lower a tile; older-era repaint does not downgrade |
| `city_power_is_off_before_electricity_and_real_after` | pre-Electricity generation/demand/coverage are exactly zero; one workshop + three street-front houses reach full coverage; an isolated house with no road or neighbour stays dark and lowers coverage |
| `city_replan_and_load_are_deterministic` | two independent plans match exactly; repainting is bit-identical; a real `save_world`/`load_world` round trip preserves the road and pavement arrays, the derived power snapshot and the plan geometry |
| `city_grows_for_a_few_years_end_to_end` | the real `Simulation` founds and runs a settlement for twelve years; at least one operational home exists, roads are bounded and stay off water/rivers, buildings do not cover them, doors are reachable, and non-electrified tribes report zero power |
| `city_plan_and_access_performance_budget` | **ignored by default**; times 24 plans + 144 bounded access connectors against a generous 8 s release budget |

Run:

```text
cargo test --release city -- --test-threads=1
cargo test --release street -- --test-threads=1
cargo test --release power -- --test-threads=1
cargo test --release city_plan_and_access -- --ignored --nocapture
```

The `street` and `power` filters also run the focused unit tests in
`src/sim/streets.rs` and `src/sim/power_grid.rs`, so the integrated tests do not
replace those lower-level checks.

## 7. Honest limitations

- **No districts or zoning yet.** This branch has one settlement-scale street
  skeleton, not neighbourhoods with different characters.
- **No lamp/light rendering yet.** Power is the data hook; the visual night
  lighting arrives with the parallel lamp/lit merge.
- **Grid geometry, not street grid.** The avenue is one cardinal axis with a
  gentle bow; there is no full orthogonal city grid. This is intentional for
  small villages, but a metropolis will still read as a cross with side lanes.
- **Hard caps.** A settlement cannot grow an avenue longer than 60 tiles, more
  than 10 cross streets, or more than 4 outer lanes. Dense late-game cities
  reuse those streets rather than extending the plan.
- **Placement can fail.** When every street-facing plot is occupied, the
  settlement waits; it does not bulldoze a neighbour or build in a field. A
  full town therefore stops growing until land is freed.
- **No road capacity model.** Access roads are binary; traffic jams, lane
  capacity and road maintenance do not affect power or movement yet.
- **Power is a settlement graph, not a utility simulation.** There are no
  voltages, line losses, batteries, transformers or per-tile cables. A workshop
  is an abstract generator, and coverage is demand served within a component.
- **Road surfaces phase in.** `SETTLEMENT_PAVING_PER_TICK = 64` means a large
  town can take several ticks to finish repaving after an era change; the
  visual class and the era gate converge, but they are not instantaneous.
- **Bridges are explicit crossing infrastructure.** Ordinary street painting
  never writes road wear onto water or a river; a bridge/ford is a separate
  `CrossingPolicy` decision in `paint_road_with_crossings`.
- **No persistence of derived city state.** Street plans, pavement classes are
  derived/recomputed; the save stream stores road wear and surface bytes but not
  a street-plan structure. If a future planner changes its seed or rules, an old
  save will be re-planned on load rather than preserving the old geometry.

## 9. Modern-era city fabric

File: `src/ui/modern_city.rs`; reference asset:
`assets/galletcity/galletcity.png`.

Once a settlement has real urban density, the old roof-and-wall sprites give
way to modern facades extracted from the uploaded `galletcity` city sheet:

- **Engineering era, 20+ citizens** - brick mid-rises, concrete offices,
  factories and retail frontage; the central hearth becomes a landscaped civic
  park.
- **Computing/Aerospace era, 50+ citizens** - glass towers, offices, factories,
  retail and the same civic park.

Only completed, standing buildings receive a modern skin. Construction sites
and ruined buildings keep their construction/ruin art. Farms, barns and the
launchpad keep their specialised silhouettes. The selection, footprint,
occupants, power and save state are unchanged; the modern art is a renderer
skin driven by `tribe.era` and `tribe.member_count`.

The SOCIETY tab also shows the authored city sheet as a **Modern city fabric**
reference card for modern tribes. It is labelled as the design source, not as
live simulation data.
