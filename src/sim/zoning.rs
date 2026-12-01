//! Derived settlement districts.
//!
//! The street skeleton gives a village an avenue, a plaza and a block grid,
//! but it does not say what belongs where. This module turns that skeleton
//! into a small set of deterministic bands and sectors:
//!
//! * **Civic** - the plaza and the ring immediately around it;
//! * **Market** - the widened central avenue and the plaza frontage;
//! * **Residential** - the quiet cross streets and lanes in the middle band;
//! * **Industry** - an outer wedge on the settlement's downwind side, kept
//!   out of the civic core;
//! * **Farm** - the fertile, flat outskirts beyond the residential band,
//!   except where the industrial wedge claims the land.
//!
//! The plan is derived entirely from the hearth, the terrain-only street plan
//! and the tribe's era. Nothing is stored in the save: the same world and the
//! same tribe always produce the same plan, and houses filling their lots
//! cannot move the bands because building reservations are ignored while the
//! frame is re-derived.
//!
//! [`site_preference`] converts a district into a placement pull for one
//! building kind. The civilization placement code turns that into a bounded
//! distance penalty, so a preferred street plot wins over a closer plot in a
//! district the building does not belong to.

use crate::sim::civilization::{BuildingKind, Tribe};
use crate::sim::planet::{hash3, Planet, GRID_H, GRID_W};
use crate::sim::streets::{plan_settlement_streets_terrain, street_seed, StreetAxis, StreetPlan};
use crate::sim::tech::TechEra;
use std::f32::consts::{PI, TAU};

/// How many tiles of extra travel a completely unsuitable district costs in
/// the street-plot ranking. A preferred plot is worth this much detour.
pub const ZONE_PULL_TILES: f32 = 18.0;

/// Half-width of the industrial wedge in radians (about 54 degrees).
const INDUSTRY_HALF_ANGLE: f32 = 0.95;
/// How far around the compass the farmland bearing is sampled.
const FARM_DIRECTIONS: usize = 12;

/// One settlement district.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum District {
    Civic,
    Residential,
    Market,
    Industry,
    Farm,
}

impl District {
    pub const ALL: [District; 5] = [
        District::Civic,
        District::Residential,
        District::Market,
        District::Industry,
        District::Farm,
    ];

    pub fn name(self) -> &'static str {
        match self {
            District::Civic => "Civic",
            District::Residential => "Residential",
            District::Market => "Market",
            District::Industry => "Industry",
            District::Farm => "Farm",
        }
    }

    fn index(self) -> usize {
        match self {
            District::Civic => 0,
            District::Residential => 1,
            District::Market => 2,
            District::Industry => 3,
            District::Farm => 4,
        }
    }
}

/// The derived district layout for one settlement.
///
/// Bands are radial around the plaza; sectors are angular wedges around the
/// settlement centre. Both are expressed in world tiles so placement and the
/// inspector can classify any point without a per-tile mask.
#[derive(Clone, Debug, PartialEq)]
pub struct DistrictPlan {
    pub center_x: f32,
    pub center_y: f32,
    pub axis: StreetAxis,
    /// Open plaza radius from the street plan.
    pub plaza_radius: f32,
    /// Outer edge of the civic ring (plaza included).
    pub core_radius: f32,
    /// How far the market boulevard runs along the central avenue.
    pub market_reach: f32,
    /// Half-width of the market boulevard around the avenue centre line.
    pub market_half_width: f32,
    /// Outer edge of the mixed residential band.
    pub residential_radius: f32,
    /// Bearing of the industrial wedge, in radians.
    pub industry_angle: f32,
    /// Bearing of the most fertile farmland sampled on the outskirts.
    pub farm_angle: f32,
    /// Farthest planned street point from the centre.
    pub street_reach: f32,
    pub era: TechEra,
}

impl DistrictPlan {
    /// Classify one world tile.
    pub fn district_at(&self, x: f32, y: f32) -> District {
        let dx = wrapped_dx(x, self.center_x);
        let dy = y - self.center_y;
        let dist = (dx * dx + dy * dy).sqrt();

        // The plaza itself is always civic, even where the avenue crosses it.
        if dist <= self.plaza_radius + 1.5 {
            return District::Civic;
        }

        let (ax, ay) = axis_along(self.axis);
        let (px, py) = (ay, ax);
        let along = (dx * ax + dy * ay).abs();
        let lateral = (dx * px + dy * py).abs();

        // The central avenue is the market boulevard. It runs out of the civic
        // core along the main street, so commerce stays on the plaza approach.
        if along <= self.market_reach && lateral <= self.market_half_width {
            return District::Market;
        }
        if dist <= self.core_radius {
            return District::Civic;
        }

        let angle = dy.atan2(dx);

        // Industry owns its downwind wedge at every radius outside the core.
        if angle_delta(angle, self.industry_angle) <= INDUSTRY_HALF_ANGLE {
            return District::Industry;
        }

        if dist <= self.residential_radius {
            // The middle band is the residential street grid. Keeping it as
            // one continuous band (rather than another radial wedge) matters:
            // the cross streets and lanes that actually carry houses all live
            // here, so homes are not pushed onto a sector with no frontage.
            return District::Residential;
        }

        // Everything beyond the residential band is farmland unless the
        // industrial wedge claims it.
        District::Farm
    }
}

/// Static preference of a building kind for a district. Homes want quiet
/// residential streets, markets want the avenue, workshops want the industrial
/// wedge, farms want the fertile outskirts, and civic institutions want the
/// plaza ring.
pub fn district_preference(kind: BuildingKind, district: District) -> f32 {
    use BuildingKind::*;
    use District as D;
    match kind {
        Hearth => match district {
            D::Civic => 1.0,
            D::Market => 0.4,
            D::Residential => 0.3,
            D::Farm => -0.4,
            D::Industry => -1.0,
        },
        Hut | House | Estate => match district {
            D::Residential => 1.0,
            D::Market => 0.25,
            D::Farm => 0.2,
            D::Civic => 0.1,
            D::Industry => -1.0,
        },
        FarmPlot | Barn => match district {
            D::Farm => 0.9,
            D::Residential => 0.05,
            D::Market => -0.25,
            D::Civic => -0.6,
            D::Industry => -1.0,
        },
        Workshop | Lab | Launchpad => match district {
            D::Industry => 1.0,
            D::Market => 0.15,
            D::Residential => -0.55,
            D::Farm => -0.85,
            D::Civic => -1.0,
        },
        Clinic | Academy => match district {
            D::Civic => 1.0,
            D::Residential => 0.55,
            D::Market => 0.35,
            D::Farm => -0.35,
            D::Industry => -0.7,
        },
        Market => match district {
            D::Market => 1.0,
            D::Civic => 0.55,
            D::Residential => 0.25,
            D::Industry => 0.1,
            D::Farm => -0.4,
        },
    }
}

/// Build the district plan for one settlement.
///
/// The hearth is the settlement's physical centre. A tribe without a hearth
/// has no settlement yet, so this returns `None` and placement keeps its
/// previous no-plan behaviour exactly.
pub fn plan_districts(planet: &Planet, tribe: &Tribe) -> Option<DistrictPlan> {
    let hearth = tribe
        .buildings
        .iter()
        .find(|b| b.kind == BuildingKind::Hearth)?;
    let (cx, cy) = hearth.footprint.center();
    let cx = cx.rem_euclid(GRID_W as f32);
    let cy = cy.clamp(0.0, (GRID_H - 1) as f32);

    let street = plan_settlement_streets_terrain(planet, cx, cy, tribe.era);
    Some(district_plan_from_street(planet, street, cx, cy, tribe.era))
}

fn district_plan_from_street(
    planet: &Planet,
    street: StreetPlan,
    cx: f32,
    cy: f32,
    era: TechEra,
) -> DistrictPlan {
    let plaza_radius = street.plaza.2;
    let street_reach = polyline_reach(&street, cx, cy).clamp(12.0, 42.0);
    let era_index = era as usize as f32;

    // The civic ring and market boulevard grow slowly with the era: a late
    // settlement has more institutions around its plaza than a camp.
    let core_radius = (plaza_radius + 2.5 + era_index * 0.20).clamp(5.0, 12.0);
    let market_reach = (plaza_radius + 8.0 + era_index * 0.50)
        .min(street_reach * 0.75)
        .max(plaza_radius + 2.5);
    let market_half_width = (5.0 + era_index * 0.15).clamp(5.0, 7.0);
    let residential_radius = (street_reach * 0.70).clamp(core_radius + 5.0, 26.0);

    let seed = street_seed(cx, cy);
    // A stable prevailing bearing, snapped to the same 12-point compass used
    // for the farm sector. It is derived from the centre, so reloads and
    // neighbouring villages keep their own industrial side.
    let industry_angle =
        (hash3(0, 0, 61, seed) * FARM_DIRECTIONS as f32).floor() / FARM_DIRECTIONS as f32 * TAU;
    let farm_angle = choose_farm_angle(
        planet,
        cx,
        cy,
        seed,
        industry_angle,
        residential_radius,
        street_reach,
    );

    DistrictPlan {
        center_x: cx,
        center_y: cy,
        axis: street.axis,
        plaza_radius,
        core_radius,
        market_reach,
        market_half_width,
        residential_radius,
        industry_angle,
        farm_angle,
        street_reach,
        era,
    }
}

fn polyline_reach(street: &StreetPlan, cx: f32, cy: f32) -> f32 {
    let mut reach = street.plaza.2;
    let mut visit = |p: (f32, f32)| {
        let dx = wrapped_dx(p.0, cx);
        let dy = p.1 - cy;
        reach = reach.max((dx * dx + dy * dy).sqrt());
    };
    for p in &street.avenue {
        visit(*p);
    }
    for line in &street.cross_streets {
        for p in line {
            visit(*p);
        }
    }
    for line in &street.lanes {
        for p in line {
            visit(*p);
        }
    }
    reach
}

/// Pick the farm bearing. Real farmland needs open, flat, fertile ground, so
/// candidate sectors are scored on the terrain and sectors upwind of (or
/// overlapping) industry are rejected. The opposite bearing is the fallback.
fn choose_farm_angle(
    planet: &Planet,
    cx: f32,
    cy: f32,
    seed: u64,
    industry_angle: f32,
    residential_radius: f32,
    street_reach: f32,
) -> f32 {
    let sample_reach = (residential_radius + street_reach).max(10.0) * 0.5;
    let offset = (hash3(0, 0, 67, seed) * FARM_DIRECTIONS as f32) as usize;
    let mut best_angle = industry_angle + PI;
    let mut best_score = f32::NEG_INFINITY;
    let mut found = false;

    for k in 0..FARM_DIRECTIONS {
        let index = (k + offset) % FARM_DIRECTIONS;
        let angle = index as f32 / FARM_DIRECTIONS as f32 * TAU;
        // Keep farms at least ~100 degrees away from the industrial wedge.
        if angle_delta(angle, industry_angle) < 1.75 {
            continue;
        }
        let score = terrain_direction_score(planet, cx, cy, angle, sample_reach);
        if score > best_score + 1e-5 {
            best_score = score;
            best_angle = angle;
            found = true;
        }
    }
    if found {
        best_angle
    } else {
        (industry_angle + PI).rem_euclid(TAU)
    }
}

/// Terrain suitability of a wedge: openness, fertility and flatness.
fn terrain_direction_score(planet: &Planet, cx: f32, cy: f32, angle: f32, reach: f32) -> f32 {
    let mut open = 0.0_f32;
    let mut fertility = 0.0_f32;
    let mut flat = 0.0_f32;
    let mut samples = 0.0_f32;
    for t in [0.55_f32, 0.78, 1.0] {
        for spread in [-0.16_f32, 0.0, 0.16] {
            let a = angle + spread;
            let x = cx + a.cos() * reach * t;
            let y = cy + a.sin() * reach * t;
            samples += 1.0;
            let idx = planet.idx_at(x, y);
            if planet.biome[idx].is_water() || planet.river[idx] {
                continue;
            }
            open += 1.0;
            fertility += planet.soil_fertility[idx].clamp(0.0, 1.0);
            flat += flatness_at(planet, x, y);
        }
    }
    if samples <= 0.0 {
        return 0.0;
    }
    let open = open / samples;
    let fertility = fertility / samples;
    let flat = flat / samples;
    open * 0.25 + fertility * 0.50 + flat * 0.25
}

/// Local flatness in `0..=1`, derived from the steepest cardinal step.
fn flatness_at(planet: &Planet, x: f32, y: f32) -> f32 {
    let idx = planet.idx_at(x, y);
    if planet.biome[idx].is_water() || planet.river[idx] {
        return 0.0;
    }
    let e = planet.elevation[idx];
    let mut steep = 0.0_f32;
    for (dx, dy) in [(1.0_f32, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
        let nidx = planet.idx_at(x + dx, y + dy);
        steep = steep.max((e - planet.elevation[nidx]).abs());
    }
    (1.0 - steep * 9.0).clamp(0.0, 1.0)
}

/// How strongly a building wants a particular site. Starts from the district
/// preference and adds a small real-terrain term: farms care about soil and
/// flatness, industry prefers level ground for yards and haulage.
pub fn site_preference(
    planet: &Planet,
    plan: &DistrictPlan,
    kind: BuildingKind,
    x: f32,
    y: f32,
) -> f32 {
    let mut preference = district_preference(kind, plan.district_at(x, y));
    match kind {
        BuildingKind::FarmPlot | BuildingKind::Barn => {
            let idx = planet.idx_at(x, y);
            let fertility = if planet.biome[idx].is_water() || planet.river[idx] {
                0.0
            } else {
                planet.soil_fertility[idx].clamp(0.0, 1.0)
            };
            let fitness = fertility * 0.6 + flatness_at(planet, x, y) * 0.4;
            let dx = wrapped_dx(x, plan.center_x);
            let dy = y - plan.center_y;
            let alignment = 1.0 - angle_delta(dy.atan2(dx), plan.farm_angle) / PI;
            preference += (fitness - 0.5) * 0.4 + alignment * 0.1;
        }
        BuildingKind::Workshop | BuildingKind::Lab | BuildingKind::Launchpad => {
            preference += (flatness_at(planet, x, y) - 0.5) * 0.2;
        }
        _ => {}
    }
    preference.clamp(-1.0, 1.0)
}

/// One row of the read-only district summary shown by the inspector.
#[derive(Clone, Debug, PartialEq)]
pub struct DistrictSummary {
    pub district: District,
    pub name: &'static str,
    /// Every real building assigned to this district (planned included).
    pub buildings: usize,
    /// Buildings that are finished enough to operate.
    pub operational: usize,
    /// Mean structural condition; farms blend in local soil fertility.
    pub quality: f32,
}

/// Count the tribe's real buildings by derived district.
///
/// A tribe without a hearth has no district plan and returns an empty summary.
/// Counts are assigned by footprint centre, so every real building contributes
/// exactly once and the totals always match `tribe.buildings.len()`.
pub fn district_summary(planet: &Planet, tribe: &Tribe) -> Vec<DistrictSummary> {
    let Some(plan) = plan_districts(planet, tribe) else {
        return Vec::new();
    };
    let mut counts = [0usize; 5];
    let mut operational = [0usize; 5];
    let mut quality = [0.0f32; 5];
    let mut quality_count = [0usize; 5];

    for building in &tribe.buildings {
        let (x, y) = building.footprint.center();
        let district = plan.district_at(x, y);
        let index = district.index();
        counts[index] += 1;
        if !building.is_operational() {
            continue;
        }
        operational[index] += 1;
        let mut value = building.condition.clamp(0.0, 1.0);
        if district == District::Farm {
            let fertility = planet.soil_fertility[planet.idx_at(x, y)].clamp(0.0, 1.0);
            value = value * 0.5 + fertility * 0.5;
        }
        quality[index] += value;
        quality_count[index] += 1;
    }

    District::ALL
        .iter()
        .map(|&district| {
            let index = district.index();
            DistrictSummary {
                district,
                name: district.name(),
                buildings: counts[index],
                operational: operational[index],
                quality: if quality_count[index] > 0 {
                    quality[index] / quality_count[index] as f32
                } else {
                    0.0
                },
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

fn axis_along(axis: StreetAxis) -> (f32, f32) {
    match axis {
        StreetAxis::EastWest => (1.0, 0.0),
        StreetAxis::NorthSouth => (0.0, 1.0),
    }
}

/// Signed wrapped east-west delta in `[-GRID_W/2, GRID_W/2)`.
fn wrapped_dx(x: f32, cx: f32) -> f32 {
    let half = GRID_W as f32 * 0.5;
    let mut dx = (x - cx).rem_euclid(GRID_W as f32);
    if dx > half {
        dx -= GRID_W as f32;
    }
    dx
}

fn angle_delta(a: f32, b: f32) -> f32 {
    let d = (a - b).rem_euclid(TAU);
    if d > PI {
        TAU - d
    } else {
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::civilization::{
        Building, CultureStyle, GovType, Orientation, TileRect, TribePolicy,
    };
    use crate::sim::planet::Planet;
    use crate::sim::social::TribeLanguage;
    use crate::sim::tech::TechState;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    const CX: f32 = 420.0;
    const CY: f32 = 320.0;

    fn fixture_tribe() -> Tribe {
        Tribe {
            id: 7,
            name: "Zoning Test".to_string(),
            culture: CultureStyle::Timberland,
            color: [80, 120, 90],
            center_x: CX,
            center_y: CY,
            territory_radius: 44.0,
            founded_year: 1.0,
            member_count: 40,
            gov_type: GovType::TribalCouncil,
            policy: TribePolicy::FocusFoodAndFarms,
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
            language: {
                let mut rng = StdRng::seed_from_u64(0x20A1);
                TribeLanguage::new(&mut rng)
            },
        }
    }

    fn hearth() -> Building {
        Building::completed(
            1,
            BuildingKind::Hearth,
            TileRect::from_center_size(CX, CY, 1.0),
            Orientation::South,
        )
    }

    /// Flat test world with a real hearth and the painted street skeleton.
    fn settled_world() -> (Planet, Tribe) {
        let mut planet = Planet::flat_test();
        let h = hearth();
        let (hx, hy) = h.footprint.center();
        planet.reserve_building_site(h.footprint, h.id);
        crate::sim::streets::paint_settlement_streets(&mut planet, hx, hy, TechEra::Agriculture);
        let mut tribe = fixture_tribe();
        tribe.buildings.push(h);
        (planet, tribe)
    }

    fn house_at(id: u32, kind: BuildingKind, x: f32, y: f32) -> Building {
        Building::completed(
            id,
            kind,
            TileRect::from_center_size(x, y, 2.0),
            Orientation::South,
        )
    }

    #[test]
    fn zone_plan_is_deterministic() {
        let (planet, tribe) = settled_world();
        let first = plan_districts(&planet, &tribe).expect("hearth gives a plan");
        let second = plan_districts(&planet, &tribe).expect("hearth gives a plan");
        assert_eq!(first, second, "same state must derive the same plan");

        // A fresh identical world yields the same frame, including the sector
        // bearings that come from the street seed.
        let (planet_again, tribe_again) = settled_world();
        let third = plan_districts(&planet_again, &tribe_again).expect("hearth gives a plan");
        assert_eq!(first, third);

        // The geometry is terrain-derived, so an era change may grow the core
        // but must not rotate the avenue or the districts.
        let mut later = tribe.clone();
        later.era = TechEra::Engineering;
        let later_plan = plan_districts(&planet, &later).expect("hearth gives a plan");
        assert_eq!(first.axis, later_plan.axis);
        assert_eq!(first.industry_angle, later_plan.industry_angle);
        assert_eq!(first.farm_angle, later_plan.farm_angle);
        assert!(later_plan.core_radius >= first.core_radius);
    }

    #[test]
    fn homes_prefer_residential_zone() {
        assert!(
            district_preference(BuildingKind::House, District::Residential)
                > district_preference(BuildingKind::House, District::Market)
        );
        assert!(
            district_preference(BuildingKind::House, District::Residential)
                > district_preference(BuildingKind::House, District::Industry)
        );

        let (mut planet, mut tribe) = settled_world();
        let plan = plan_districts(&planet, &tribe).expect("plan");
        let mut rng = StdRng::seed_from_u64(0x0A11_7E5);
        let mut residential = 0usize;
        let rounds = 6usize;
        for i in 0..rounds {
            let (rect, orientation) =
                crate::sim::civilization::find_build_spot(&planet, &tribe, BuildingKind::House, &mut rng)
                    .expect("a house plot exists");
            let (x, y) = rect.center();
            eprintln!("house {i}: {:?} at ({x:.1},{y:.1})", plan.district_at(x, y));
            if plan.district_at(x, y) == District::Residential {
                residential += 1;
            }
            let id = 100 + i as u32;
            planet.reserve_building_site(rect, id);
            tribe
                .buildings
                .push(Building::new(id, BuildingKind::House, rect, orientation));
        }
        assert!(
            residential * 2 > rounds,
            "only {residential}/{rounds} houses chose residential streets"
        );
    }

    #[test]
    fn zone_farms_prefer_fertile_outskirts() {
        let (mut planet, tribe) = settled_world();
        let plan = plan_districts(&planet, &tribe).expect("plan");

        let radius = plan.residential_radius + 3.0;
        let far = (
            CX + plan.farm_angle.cos() * radius,
            CY + plan.farm_angle.sin() * radius,
        );
        assert_eq!(plan.district_at(far.0, far.1), District::Farm);
        assert_eq!(plan.district_at(CX, CY), District::Civic);

        let farm_pref = site_preference(&planet, &plan, BuildingKind::FarmPlot, far.0, far.1);
        let civic_pref = site_preference(&planet, &plan, BuildingKind::FarmPlot, CX, CY);
        assert!(
            farm_pref > civic_pref,
            "farm preference {farm_pref:.2} must beat the civic core {civic_pref:.2}"
        );

        // Fertility is real, not just the district label: within the same farm
        // outskirts, richer soil raises the site preference.
        let r = plan.residential_radius + 2.0;
        let rich = (
            CX + (plan.farm_angle - 0.3).cos() * r,
            CY + (plan.farm_angle - 0.3).sin() * r,
        );
        let poor = (
            CX + (plan.farm_angle + 0.3).cos() * r,
            CY + (plan.farm_angle + 0.3).sin() * r,
        );
        assert_eq!(plan.district_at(rich.0, rich.1), District::Farm);
        assert_eq!(plan.district_at(poor.0, poor.1), District::Farm);
        let rich_idx = planet.idx_at(rich.0, rich.1);
        let poor_idx = planet.idx_at(poor.0, poor.1);
        planet.soil_fertility[rich_idx] = 0.98;
        planet.soil_fertility[poor_idx] = 0.10;
        let rich_pref = site_preference(&planet, &plan, BuildingKind::FarmPlot, rich.0, rich.1);
        let poor_pref = site_preference(&planet, &plan, BuildingKind::FarmPlot, poor.0, poor.1);
        assert!(
            rich_pref > poor_pref,
            "fertile soil {rich_pref:.2} must beat poor soil {poor_pref:.2}"
        );
    }

    #[test]
    fn zone_industry_avoids_civic_core() {
        assert!(
            district_preference(BuildingKind::Workshop, District::Industry)
                > district_preference(BuildingKind::Workshop, District::Civic)
        );

        let (mut planet, mut tribe) = settled_world();
        let plan = plan_districts(&planet, &tribe).expect("plan");
        let mut rng = StdRng::seed_from_u64(0x1D05_7A1);
        let mut industrial = 0usize;
        let rounds = 4usize;
        for i in 0..rounds {
            let (rect, orientation) = crate::sim::civilization::find_build_spot(
                &planet,
                &tribe,
                BuildingKind::Workshop,
                &mut rng,
            )
            .expect("a workshop plot exists");
            let (x, y) = rect.center();
            let district = plan.district_at(x, y);
            let dx = wrapped_dx(x, CX);
            let dy = y - CY;
            let dist = (dx * dx + dy * dy).sqrt();
            assert_ne!(district, District::Civic, "workshop landed in the civic core");
            assert!(
                dist > plan.core_radius,
                "workshop is {dist:.1} tiles from the centre, inside the core"
            );
            if district == District::Industry {
                industrial += 1;
            }
            let id = 200 + i as u32;
            planet.reserve_building_site(rect, id);
            tribe
                .buildings
                .push(Building::new(id, BuildingKind::Workshop, rect, orientation));
        }
        assert!(
            industrial * 2 > rounds,
            "only {industrial}/{rounds} workshops chose the industrial wedge"
        );
    }

    #[test]
    fn zone_district_counts_match_real_buildings() {
        let (planet, mut tribe) = settled_world();
        let plan = plan_districts(&planet, &tribe).expect("plan");
        let (ax, ay) = axis_along(plan.axis);

        // One building clearly in each district, placed from the plan itself.
        let market = (
            CX + ax * (plan.market_reach * 0.75),
            CY + ay * (plan.market_reach * 0.75),
        );
        let residential_radius = (plan.core_radius + plan.residential_radius) * 0.5;
        let mut residential = (CX, CY);
        for k in 0..32 {
            let angle = k as f32 / 32.0 * TAU;
            let x = CX + angle.cos() * residential_radius;
            let y = CY + angle.sin() * residential_radius;
            if plan.district_at(x, y) == District::Residential {
                residential = (x, y);
                break;
            }
        }
        let industrial = (
            CX + plan.industry_angle.cos() * residential_radius,
            CY + plan.industry_angle.sin() * residential_radius,
        );
        let farm = (
            CX + plan.farm_angle.cos() * (plan.residential_radius + 2.0),
            CY + plan.farm_angle.sin() * (plan.residential_radius + 2.0),
        );

        assert_eq!(plan.district_at(market.0, market.1), District::Market);
        assert_eq!(plan.district_at(residential.0, residential.1), District::Residential);
        assert_eq!(plan.district_at(industrial.0, industrial.1), District::Industry);
        assert_eq!(plan.district_at(farm.0, farm.1), District::Farm);

        let mut id = 300;
        for (kind, point) in [
            (BuildingKind::Market, market),
            (BuildingKind::House, residential),
            (BuildingKind::Workshop, industrial),
            (BuildingKind::FarmPlot, farm),
        ] {
            tribe.buildings.push(house_at(id, kind, point.0, point.1));
            id += 1;
        }

        let summary = district_summary(&planet, &tribe);
        let total: usize = summary.iter().map(|row| row.buildings).sum();
        assert_eq!(total, tribe.buildings.len(), "summary must count every building");
        assert_eq!(
            summary.iter().map(|row| row.operational).sum::<usize>(),
            tribe.buildings.iter().filter(|b| b.is_operational()).count()
        );
        for row in &summary {
            assert_eq!(row.name, row.district.name());
            assert!((0.0..=1.0).contains(&row.quality));
            let real = tribe
                .buildings
                .iter()
                .filter(|b| {
                    let (x, y) = b.footprint.center();
                    plan.district_at(x, y) == row.district
                })
                .count();
            assert_eq!(row.buildings, real, "{} count drifted", row.name);
        }
        // The four deliberate placements plus the hearth are all represented.
        assert_eq!(summary[District::Civic.index()].buildings, 1);
        assert_eq!(summary[District::Market.index()].buildings, 1);
        assert_eq!(summary[District::Residential.index()].buildings, 1);
        assert_eq!(summary[District::Industry.index()].buildings, 1);
        assert_eq!(summary[District::Farm.index()].buildings, 1);
    }

    #[test]
    fn zone_no_centre_is_a_no_op() {
        let planet = Planet::flat_test();
        let tribe = fixture_tribe();
        assert!(plan_districts(&planet, &tribe).is_none());
        assert!(district_summary(&planet, &tribe).is_empty());

        // Placement keeps working through the old organic path and never
        // invents a district pull without a hearth.
        let mut rng = StdRng::seed_from_u64(0x0FF);
        assert!(crate::sim::civilization::find_build_spot(
            &planet,
            &tribe,
            BuildingKind::House,
            &mut rng
        )
        .is_some());
    }
}
