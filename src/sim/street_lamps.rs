//! Powered street lamps along paved settlement streets.
//!
//! Lamps are derived, not saved. Their geometry is a pure function of the
//! settlement centre (the same seed the street plan uses) and the pavement
//! currently written into [`Planet::road`]/[`Planet::road_surface`]. Their
//! existence is gated by the derived [`PowerGrid`]: a village without
//! electricity, or with no usable coverage, owns no lamps at all.
//!
//! Placement rules:
//! - only `Paved`/`Asphalt` road tiles inside the settlement radius qualify;
//! - a lamp is accepted every [`LAMP_SPACING_MIN`]..=[`LAMP_SPACING_MAX`] tiles
//!   (a deterministic per-settlement spacing) measured from the previous one;
//! - the post stands on a dry, building-free shoulder tile beside the road, so
//!   it never blocks the carriageway or stands in water;
//! - one settlement owns at most [`MAX_SETTLEMENT_LAMPS`] lamps.
//!
//! Everything is bounded: the scan window follows the territory radius, the
//! placement is capped and the function never consumes RNG or mutates the
//! planet. Re-running it after a save load returns exactly the same lamps.

use crate::sim::civilization::Tribe;
use crate::sim::planet::{hash3, Planet, RoadSurface, GRID_H, GRID_W, ROAD_TILE_MIN};
use crate::sim::power_grid::PowerGrid;
use crate::sim::streets::street_seed;

/// Minimum distance in tiles between two lamps along a street.
pub const LAMP_SPACING_MIN: i32 = 6;
/// Maximum distance in tiles between two lamps along a street.
pub const LAMP_SPACING_MAX: i32 = 10;
/// Hard cap on lamps owned by one settlement. A long avenue therefore gets a
/// readable lamp rhythm instead of an unbounded string of posts.
pub const MAX_SETTLEMENT_LAMPS: usize = 24;
/// Minimum `served / demand` share before a settlement is considered lit.
/// Below this the grid is effectively dark (no generation or only a trace), so
/// no lamps exist and no light is drawn.
pub const LAMP_MIN_COVERAGE: f32 = 0.10;
/// Night factor (0 day .. 1 deep night) at which lamp glass switches from the
/// unlit variant to the warm lit variant and its ground pool appears.
pub const LAMP_NIGHT_MIN: f32 = 0.15;

/// One unpowered geometric lamp site. Returned by [`plan_settlement_lamps`] so
/// placement can be inspected and tested without a power grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LampSite {
    /// World tile centre of the shoulder tile the post stands on.
    pub x: f32,
    pub y: f32,
}

/// One real, powered street lamp owned by a settlement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreetLamp {
    pub tribe_id: u32,
    pub x: f32,
    pub y: f32,
    /// True when the owning settlement has usable electricity. Lamps are not
    /// created while this is false, so an unpowered road has no posts at all.
    pub powered: bool,
}

/// Whether a lamp contributes light at this night factor. Lighting also
/// requires the settlement to be powered; daylight never lights the glass.
#[inline]
pub fn lamp_lit(lamp: &StreetLamp, night: f32) -> bool {
    lamp.powered && night.is_finite() && night >= LAMP_NIGHT_MIN
}

/// Derive the powered lamps of one settlement.
///
/// Empty before electricity, during a full brownout and whenever no paved
/// street exists. The returned vector is deterministic and capped.
pub fn settlement_lamps(planet: &Planet, tribe: &Tribe, power: &PowerGrid) -> Vec<StreetLamp> {
    let lit = power
        .tribe_power(tribe.id)
        .map(|p| p.electrified && p.coverage >= LAMP_MIN_COVERAGE)
        .unwrap_or(false);
    if !lit {
        return Vec::new();
    }
    plan_settlement_lamps(planet, tribe)
        .into_iter()
        .map(|site| StreetLamp {
            tribe_id: tribe.id,
            x: site.x,
            y: site.y,
            powered: true,
        })
        .collect()
}

/// Pure geometric placement: paved street shoulders every 6-10 tiles, capped,
/// dry and clear of buildings.
pub fn plan_settlement_lamps(planet: &Planet, tribe: &Tribe) -> Vec<LampSite> {
    let radius = tribe.territory_radius.clamp(12.0, 96.0);
    let reach = radius as i32 + 8;
    let cx = tribe.center_x.rem_euclid(GRID_W as f32);
    let cy = tribe.center_y.clamp(0.0, (GRID_H - 1) as f32);
    let x0 = cx.floor() as i32 - reach;
    let y0 = (cy.floor() as i32 - reach).max(0);
    let y1 = (cy.floor() as i32 + reach).min(GRID_H as i32 - 1);
    let w = (reach * 2 + 1) as usize;
    let h = (y1 - y0 + 1).max(1) as usize;

    let seed = street_seed(cx, cy);
    // One deterministic stride per settlement, inside the documented band.
    let spacing = (LAMP_SPACING_MIN
        + (hash3(0, 0, 59, seed) * (LAMP_SPACING_MAX - LAMP_SPACING_MIN + 1) as f32) as i32)
        .clamp(LAMP_SPACING_MIN, LAMP_SPACING_MAX);
    let spacing2 = (spacing * spacing) as f32;

    let mut lamps = Vec::with_capacity(MAX_SETTLEMENT_LAMPS.min(8));
    let mut last: Option<(f32, f32)> = None;

    'scan: for ly in 0..h {
        let wy = y0 + ly as i32;
        let dy = wy as f32 + 0.5 - cy;
        for lx in 0..w {
            let wx = (x0 + lx as i32).rem_euclid(GRID_W as i32);
            let dx = wrapped_dx(wx as f32 + 0.5, cx);
            let dist2 = dx * dx + dy * dy;
            if dist2 > radius * radius {
                continue;
            }

            let idx = wy as usize * GRID_W + wx as usize;
            if planet.road[idx] < ROAD_TILE_MIN || planet.building_id[idx] != 0 {
                continue;
            }
            let surface = RoadSurface::from_u8(planet.road_surface[idx]);
            if !matches!(surface, RoadSurface::Paved | RoadSurface::Asphalt) {
                continue;
            }
            if planet.biome[idx].is_water() || planet.river[idx] {
                continue;
            }
            if !planet.street_ground_ok_at(wx as f32 + 0.5, wy as f32 + 0.5, surface.max_slope()) {
                continue;
            }

            let Some((sx, sy)) = shoulder_tile(planet, wx, wy, surface, seed) else {
                continue;
            };
            // The shoulder must still belong to this settlement.
            let lamp_x = sx as f32 + 0.5;
            let lamp_y = sy as f32 + 0.5;
            let sdx = wrapped_dx(lamp_x, cx);
            let sdy = lamp_y - cy;
            if sdx * sdx + sdy * sdy > radius * radius {
                continue;
            }

            // Keep the lamp rhythm: the previous post must be at least one
            // full stride away. Measuring the shoulder (not the road centre)
            // guarantees the visible lamps never bunch up on opposite curbs.
            if let Some((px, py)) = last {
                let ddx = wrapped_dx(lamp_x, px);
                let ddy = lamp_y - py;
                if ddx * ddx + ddy * ddy < spacing2 {
                    continue;
                }
            }

            lamps.push(LampSite {
                x: lamp_x,
                y: lamp_y,
            });
            last = Some((lamp_x, lamp_y));
            if lamps.len() >= MAX_SETTLEMENT_LAMPS {
                break 'scan;
            }
        }
    }

    lamps
}

/// Pick a deterministic adjacent shoulder tile for a road tile. The four
/// neighbours are tried in a seed-rotated order, so neighbouring settlements do
/// not all put every post on the same side of the street.
fn shoulder_tile(
    planet: &Planet,
    wx: i32,
    wy: i32,
    surface: RoadSurface,
    seed: u64,
) -> Option<(i32, i32)> {
    const OFFSETS: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    let rot = (hash3(wx, wy, 61, seed) * 4.0) as usize & 3;
    for k in 0..4 {
        let (ox, oy) = OFFSETS[(rot + k) & 3];
        let sx = Planet::wrap_x(wx + ox) as i32;
        let sy = wy + oy;
        if sy < 0 || sy >= GRID_H as i32 {
            continue;
        }
        let idx = sy as usize * GRID_W + sx as usize;
        // Off the pavement: this is the curb, not a second lane.
        if planet.road[idx] >= ROAD_TILE_MIN || planet.building_id[idx] != 0 {
            continue;
        }
        if planet.biome[idx].is_water() || planet.river[idx] {
            continue;
        }
        if matches!(
            planet.biome[idx],
            crate::sim::planet::Biome::Mountain | crate::sim::planet::Biome::SnowPeak
        ) {
            continue;
        }
        if !planet.street_ground_ok_at(sx as f32 + 0.5, sy as f32 + 0.5, surface.max_slope()) {
            continue;
        }
        return Some((sx, sy));
    }
    None
}

#[inline]
fn wrapped_dx(a: f32, b: f32) -> f32 {
    let d = (a - b).abs() % GRID_W as f32;
    d.min(GRID_W as f32 - d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::civilization::{
        Building, BuildingKind, CultureStyle, GovType, Orientation, TileRect, TribePolicy,
    };
    use crate::sim::planet::{Biome, Planet};
    use crate::sim::social::TribeLanguage;
    use crate::sim::tech::{TechEra, TechId, TechState};
    use rand::SeedableRng;

    const CX: f32 = 300.0;
    const CY: f32 = 300.0;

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
                let mut rng = rand::rngs::StdRng::seed_from_u64(0x1A3B + id as u64);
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

    /// Pave a long east-west street and put a workshop plus house on it. One
    /// workshop (7 units) fully covers a house (1 unit), so the settlement is
    /// genuinely powered through the real grid derivation.
    fn powered_street() -> (Planet, Tribe) {
        let mut planet = Planet::flat_test();
        for y in 298..=302 {
            for x in 270..=330 {
                let idx = y * GRID_W + Planet::wrap_x(x);
                planet.road[idx] = RoadSurface::Asphalt.strength();
                planet.road_surface[idx] = RoadSurface::Asphalt as u8;
            }
        }
        let mut tribe = fixture_tribe(7, CX, CY);
        electrify(&mut tribe);
        add_building(&mut tribe, 10, BuildingKind::Workshop, 292.0, 296.0);
        add_building(&mut tribe, 11, BuildingKind::House, 302.0, 296.0);
        (planet, tribe)
    }

    #[test]
    fn no_lamps_before_electricity_even_with_paved_streets() {
        let (planet, mut tribe) = powered_street();
        tribe.tech = TechState::new();
        tribe.era = TechEra::Metallurgy;
        let power = PowerGrid::derive_all(&planet, std::slice::from_ref(&tribe));
        assert!(
            settlement_lamps(&planet, &tribe, &power).is_empty(),
            "a paved but pre-electric town must own no lamps"
        );

        // The same geometry still yields lamp sites, proving the absence is a
        // power gate rather than a placement failure.
        assert!(!plan_settlement_lamps(&planet, &tribe).is_empty());
    }

    #[test]
    fn placement_is_deterministic_bounded_and_spaced() {
        let (planet, tribe) = powered_street();
        let a = plan_settlement_lamps(&planet, &tribe);
        let b = plan_settlement_lamps(&planet, &tribe);
        assert_eq!(a, b, "lamp placement must be deterministic");
        assert!(!a.is_empty(), "a long paved street needs lamps");
        assert!(
            a.len() <= MAX_SETTLEMENT_LAMPS,
            "{} lamps exceed the per-settlement cap",
            a.len()
        );

        // Every accepted lamp keeps at least the minimum stride from the last.
        for pair in a.windows(2) {
            let dx = wrapped_dx(pair[1].x, pair[0].x);
            let dy = pair[1].y - pair[0].y;
            let dist = (dx * dx + dy * dy).sqrt();
            assert!(
                dist + 1e-3 >= LAMP_SPACING_MIN as f32,
                "lamps only {dist:.2} tiles apart"
            );
        }
    }

    #[test]
    fn lamps_stand_off_water_buildings_and_pavement() {
        let (mut planet, tribe) = powered_street();
        // Flood the eastern half of the street. Lamps must simply stop at the
        // water instead of standing in it.
        for y in 292..=308 {
            for x in 310..=340 {
                let idx = y * GRID_W + x;
                planet.biome[idx] = Biome::ShallowWater;
                planet.elevation[idx] = 0.2;
            }
        }

        let planned = plan_settlement_lamps(&planet, &tribe);
        assert!(!planned.is_empty(), "the western dry half still has lamps");
        for lamp in &planned {
            let tx = lamp.x.floor() as i32;
            let ty = lamp.y.floor() as i32;
            let idx = ty as usize * GRID_W + Planet::wrap_x(tx);
            assert!(
                !planet.biome[idx].is_water() && !planet.river[idx],
                "lamp at ({tx},{ty}) stands in water"
            );
            assert_eq!(
                planet.building_id[idx], 0,
                "lamp at ({tx},{ty}) stands inside a building"
            );
            assert!(
                planet.road[idx] < ROAD_TILE_MIN,
                "lamp at ({tx},{ty}) stands on the carriageway"
            );
            assert!(
                (lamp.x - CX).abs() <= tribe.territory_radius + 1.0
                    && (lamp.y - CY).abs() <= tribe.territory_radius + 1.0,
                "lamp at ({tx},{ty}) escaped the settlement"
            );
        }
    }

    /// Real settlement street plans must produce lamps, not just hand-painted
    /// test roads. Metallurgy/Engineering pavement is the intended gate.
    #[test]
    fn planned_settlement_streets_get_lamps() {
        let mut planet = Planet::flat_test();
        crate::sim::streets::paint_settlement_streets(&mut planet, CX, CY, TechEra::Engineering);
        let tribe = fixture_tribe(9, CX, CY);
        let lamps = plan_settlement_lamps(&planet, &tribe);
        assert!(
            !lamps.is_empty(),
            "a planned asphalt settlement should carry lamps"
        );
        for lamp in &lamps {
            let idx = lamp.y.floor() as usize * GRID_W + Planet::wrap_x(lamp.x.floor() as i32);
            assert!(planet.road[idx] < ROAD_TILE_MIN);
        }
    }

    #[test]
    fn only_paved_or_asphalt_streets_qualify() {
        let (mut planet, tribe) = powered_street();
        for value in &mut planet.road_surface {
            if *value >= RoadSurface::Paved as u8 {
                *value = RoadSurface::Cart as u8;
            }
        }
        assert!(
            plan_settlement_lamps(&planet, &tribe).is_empty(),
            "dirt and cart tracks must stay lamp-free"
        );
    }

    #[test]
    fn lamps_are_present_and_lit_only_with_power_and_night() {
        let (planet, tribe) = powered_street();
        let power = PowerGrid::derive_all(&planet, std::slice::from_ref(&tribe));
        assert!(power.coverage(tribe.id) >= LAMP_MIN_COVERAGE);
        let lamps = settlement_lamps(&planet, &tribe, &power);
        assert!(!lamps.is_empty(), "powered paved town should be lit");

        for lamp in &lamps {
            assert!(lamp.powered);
            assert!(!lamp_lit(lamp, 0.0), "daylight must not light the glass");
            assert!(!lamp_lit(lamp, LAMP_NIGHT_MIN * 0.5));
            assert!(lamp_lit(lamp, LAMP_NIGHT_MIN));
            assert!(lamp_lit(lamp, 1.0));
        }

        // An electrified town with no generator has zero coverage: no lamps.
        let mut dark = tribe.clone();
        dark.buildings.retain(|b| b.kind != BuildingKind::Workshop);
        let dark_power = PowerGrid::derive_all(&planet, std::slice::from_ref(&dark));
        assert_eq!(dark_power.coverage(dark.id), 0.0);
        assert!(
            settlement_lamps(&planet, &dark, &dark_power).is_empty(),
            "a brownout town must stay dark"
        );
    }

    #[test]
    fn unpowered_lamp_never_lights() {
        let lamp = StreetLamp {
            tribe_id: 1,
            x: 1.0,
            y: 1.0,
            powered: false,
        };
        assert!(!lamp_lit(&lamp, 1.0));
        assert!(!lamp_lit(&lamp, 0.0));
    }
}
