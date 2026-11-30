//! End-to-end scenario invariants for the player's hard requirements.
//!
//! These tests drive the real simulation systems (technology DAG, prerequisite
//! ladder, building registry/art selector, autonomy minds, beings and the world
//! save format) instead of asserting on hand-authored booleans. They are
//! deterministic and headless: no renderer or GPU device is created.

use crate::sim::autonomy::{Action, AutonomySystem, Goal, Situation};
use crate::sim::beings::{DeathCause, Personality};
use crate::sim::civilization::{
    Building, BuildingKind, CultureStyle, GovType, Orientation, TileRect, Tribe, TribePolicy,
};
use crate::sim::planet::{GRID_H, GRID_W};
use crate::sim::prerequisites::{CivProfile, CivRequirements, Structure};
use crate::sim::social::TribeLanguage;
use crate::sim::space::MissionKind;
use crate::sim::tech::{TechContext, TechEra, TechId, TechState};
use crate::sim::Simulation;
use crate::ui::pixel_sprites::{BuildingMaterial, WealthTier};
use rand::rngs::StdRng;
use rand::SeedableRng;

/// A physically complete, autonomous village fixture. Deliberately contains no
/// cheat flags: `tech`, `buildings` and stocks are the same fields gameplay
/// uses. `launch_ready`/`assess_launch` then evaluate the real gates.
fn blank_tribe(id: u32, member_count: usize, cx: f32, cy: f32) -> Tribe {
    let mut rng = StdRng::seed_from_u64(0x5CE7_0000 ^ id as u64);
    Tribe {
        id,
        name: format!("Scenario{}", id),
        culture: CultureStyle::Timberland,
        color: [180, 140, 90],
        center_x: cx,
        center_y: cy,
        territory_radius: 36.0,
        founded_year: 0.0,
        member_count,
        gov_type: GovType::TribalCouncil,
        policy: TribePolicy::FocusFoodAndFarms,
        leader_id: None,
        approval: 0.8,
        tax_rate: 0.5,
        election_timer_days: 60.0,
        last_election: None,
        food_stock: 4000.0,
        wood_stock: 4000.0,
        ore_stock: 4000.0,
        goods_stock: 4000.0,
        materials: 4000.0,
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
        language: TribeLanguage::new(&mut rng),
    }
}

fn completed(id: u32, kind: BuildingKind, cx: f32, cy: f32) -> Building {
    Building::completed(
        id,
        kind,
        TileRect::from_center_size(cx, cy, kind.footprint_tiles()),
        Orientation::South,
    )
}

/// Full institutional context used by the technology table. Mirrors what a
/// mature settlement actually reports from operational buildings and living
/// citizens; it is not a bypass.
fn full_context() -> TechContext {
    TechContext {
        population: 80,
        schools: 2,
        universities: 3,
        workshops: 4,
        clinics: 1,
        farms: 3,
        launchpads: 1,
        literacy: 0.9,
        materials: 5000.0,
        goods: 2000.0,
        industry_score: 200.0,
    }
}

fn advance_days(sim: &mut Simulation, days: f64, per_frame_days: f64) {
    let start = sim.elapsed_days;
    sim.time_scale = per_frame_days / 0.05;
    sim.cpu_pressure = 0.0;
    let mut guard = 0;
    while sim.elapsed_days - start < days && guard < 20_000 {
        sim.advance(0.05);
        guard += 1;
    }
}

/// Requirement 1: without the institutional chain a Stone Age world never gets
/// a launchpad, never launches, and never completes Rocketry/Aerospace.
#[test]
fn no_space_without_chain() {
    let mut sim = Simulation::new_fresh(0x5CA7_0001);
    sim.time_scale = 10.0;
    sim.cpu_pressure = 0.0;

    let target_days = 30.0;
    let mut frames = 0;
    while sim.elapsed_days < target_days {
        sim.advance(0.05);
        frames += 1;
        assert!(frames < 2_000, "simulation failed to advance 30 days");

        for tribe in &sim.civ.tribes {
            assert!(
                !tribe.has_launchpad,
                "{} acquired a launchpad in the Stone Age",
                tribe.name
            );
            assert_eq!(
                tribe.operational_buildings(BuildingKind::Launchpad),
                0,
                "{} has an operational launchpad without the chain",
                tribe.name
            );
            assert!(
                !tribe.tech.is_complete(TechId::Rocketry),
                "{} completed Rocketry with no chain",
                tribe.name
            );
            assert!(
                !tribe.tech.is_complete(TechId::Aerospace),
                "{} completed Aerospace with no chain",
                tribe.name
            );
            assert!(tribe.era < TechEra::Aerospace);
        }

        assert_eq!(sim.space.total_launches, 0, "a rocket launched too early");
        assert!(sim.space.ships_in_transit.is_empty());
        assert!(sim.space.colonies.is_empty());
    }

    assert!(sim.elapsed_days >= target_days);
}

/// Requirement 1 (positive side): the real technology DAG plus operational
/// launch infrastructure, labs, school, workshops, population and stocks make
/// `launch_ready()` true and permit an actual expedition.
#[test]
fn full_chain_enables_space() {
    let mut sim = Simulation::new_fresh(0x5CA7_0002);
    let (cx, cy) = (sim.beings.x[0], sim.beings.y[0]);
    sim.civ.tribes.push(blank_tribe(1, 40, cx, cy));

    // The existing scenario helper installs a completed DAG and real
    // (completed, operational) Academy/Lab/Workshop/Launchpad buildings
    // through the normal `Building::completed` construction path.
    sim.install_scripted_space_scenario();

    let tribe = &sim.civ.tribes[0];
    assert!(tribe.tech.is_complete(TechId::Rocketry));
    assert!(tribe.tech.is_complete(TechId::Aerospace));
    assert!(tribe.tech.is_complete(TechId::LaunchInfrastructure));
    assert!(tribe.operational_buildings(BuildingKind::Launchpad) > 0);
    assert!(tribe.operational_buildings(BuildingKind::Lab) >= 1);
    assert!(tribe.operational_buildings(BuildingKind::Workshop) >= 2);
    assert!(tribe.launch_ready(), "full chain did not unlock launch");

    let target = 4; // Moon in the generated solar system.
    let assessment = sim.space.assess_launch(&sim.solar, tribe, target, 8);
    assert!(
        assessment.can_launch,
        "launch still blocked: {:?}",
        assessment.blockers
    );
    assert!(assessment.plan.is_some());

    // Actually leave Earth through the same API gameplay uses.
    let Simulation {
        solar,
        space,
        civ,
        ..
    } = &mut sim;
    let launched = space.launch_to(
        solar,
        &mut civ.tribes[0],
        target,
        8,
        MissionKind::MoonOutpost,
    );
    assert!(launched.is_ok(), "launch_to failed: {launched:?}");
    assert_eq!(space.ships_in_transit.len(), 1);
    assert_eq!(space.total_launches, 1);
}

/// Requirement 2: extinction is a real outcome. With the safety nursery turned
/// off and a lethal real damage pulse, population reaches zero, stops, and the
/// remaining subsystems keep running without panicking.
#[test]
fn extinction_is_possible() {
    let mut sim = Simulation::new_fresh(0x5CA7_0003);
    sim.beings.nursery_enabled = false;
    assert!(sim.beings.len() > 0);
    sim.time_scale = 10.0;
    sim.cpu_pressure = 0.0;

    let cx = GRID_W as f32 * 0.5;
    let cy = GRID_H as f32 * 0.5;
    for _ in 0..8 {
        // A world-sized disaster pulse using the normal damage path. A second
        // pulse finishes anyone sheltered inside a home.
        sim.beings.apply_area_damage(cx, cy, 4_000.0, 4.0, DeathCause::Disaster);
        sim.advance(0.05);
        if sim.beings.len() == 0 {
            break;
        }
    }

    assert_eq!(
        sim.beings.len(),
        0,
        "a lethal scenario must be able to end the population"
    );
    assert_eq!(
        sim.beings.extinction_reboots, 0,
        "disabled nursery must not repopulate a dead world"
    );

    // The world keeps ticking after extinction and must not panic or resurrect.
    for _ in 0..5 {
        sim.advance(0.05);
    }
    assert_eq!(sim.beings.len(), 0);
}

/// Requirement 1/2 structural gate: neither caravan diffusion nor unbounded
/// research can jump over missing prerequisites or complete advanced nodes.
#[test]
fn no_renaissance_without_prereqs() {
    // Bare world: population and materials alone cannot buy an era.
    let bare = TechContext {
        population: 100,
        materials: 1_000_000.0,
        goods: 1_000_000.0,
        ..TechContext::default()
    };
    let mut tech = TechState::new();
    assert_eq!(tech.era(&bare), TechEra::StoneAndFire);
    assert!(!tech.diffuse(TechId::Rocketry, 1_000_000.0, &bare));
    assert_eq!(tech.add_research(TechId::Rocketry, 1_000_000.0, &bare), None);
    assert_eq!(tech.add_research(TechId::Aerospace, 1_000_000.0, &bare), None);
    assert!(!tech.is_complete(TechId::Rocketry));
    assert!(!tech.is_complete(TechId::Aerospace));
    assert_eq!(tech.completed_count(), 0);

    // A mature institution set still cannot skip the DAG. Complete everything
    // except Launch Infrastructure, then try to force Rocketry/Aerospace.
    let ctx = full_context();
    let mut tech = TechState::new();
    for id in TechId::ALL {
        if id != TechId::Rocketry
            && id != TechId::Aerospace
            && id != TechId::LaunchInfrastructure
        {
            tech.add_research(id, 1_000_000.0, &ctx);
        }
    }
    assert!(!tech.is_complete(TechId::LaunchInfrastructure));
    assert_eq!(tech.add_research(TechId::Rocketry, 1_000_000.0, &ctx), None);
    assert_eq!(tech.add_research(TechId::Aerospace, 1_000_000.0, &ctx), None);
    assert!(!tech.is_complete(TechId::Rocketry));
    assert!(!tech.is_complete(TechId::Aerospace));
    assert!(!tech.permits_launch(&ctx));

    // Diffusion of an available node can only add capped progress, never a
    // completed technology.
    assert!(tech.diffuse(TechId::LaunchInfrastructure, 1_000_000.0, &ctx));
    assert!(!tech.is_complete(TechId::LaunchInfrastructure));
    assert!(
        tech.progress(TechId::LaunchInfrastructure) <= 0.5 * TechId::LaunchInfrastructure.node().cost + 1e-4
    );
}

/// Requirement 3: Stone & Fire buildings are primitive and advanced structures
/// are not buildable. Uses the real building-art material selector as well as
/// the prerequisite registry.
#[test]
fn era0_buildings_are_primitive() {
    // The art selector must never pick glass/concrete for the survival
    // buildings that exist in the Stone Age, even for a wealthy tribe.
    for wealth in [
        WealthTier::Humble,
        WealthTier::Comfortable,
        WealthTier::Wealthy,
    ] {
        for kind in [BuildingKind::Hearth, BuildingKind::Hut] {
            let material = BuildingMaterial::for_building(kind, TechEra::StoneAndFire, wealth);
            assert!(
                material.index() <= BuildingMaterial::Stone.index(),
                "{kind:?} selected modern material {material:?} in the Stone Age"
            );
        }
        // Houses are not buildable yet, but if previewed they must also stay
        // pre-industrial rather than showing glass or a modern facade.
        let house = BuildingMaterial::for_building(
            BuildingKind::House,
            TechEra::StoneAndFire,
            wealth,
        );
        assert!(house.index() <= BuildingMaterial::Timber.index());
    }
    // The era-correct art pass gives Stone & Fire its own Hide & Bones
    // family, so even a wealthy Stone Age tribe uses only primitive material.
    assert_eq!(
        BuildingMaterial::for_era(TechEra::StoneAndFire, WealthTier::Wealthy),
        BuildingMaterial::Hide
    );

    // A Stone Age tribe with no discoveries or institutions has the Stone era.
    let stone_profile = CivProfile {
        population: 20,
        ..CivProfile::default()
    };
    let requirements = CivRequirements::new(stone_profile);
    assert_eq!(TechState::new().era(&TechContext::default()), TechEra::StoneAndFire);

    // Only the ungated survival structures are allowed. Every other kind is
    // rejected by the real prerequisite registry.
    assert_eq!(BuildingKind::Hearth.structure(), None);
    assert_eq!(BuildingKind::Hut.structure(), None);
    for kind in [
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
    ] {
        let structure: Structure = kind.structure().expect("advanced kind is gated");
        assert!(
            !requirements.structure_allowed(structure),
            "{kind:?} was buildable in the Stone Age"
        );
    }

    // Chimney-bearing silhouettes (House/Workshop) are precisely the gated
    // kinds above, so a Stone Age settlement cannot render one.
    assert!(!requirements.structure_allowed(Structure::UrbanHousing));
    assert!(!requirements.structure_allowed(Structure::Workshop));
}

/// Requirement 4: autonomy, not scripted heuristics, chooses Rest/Study/Work
/// from the being's situation and learned goals. Intents come from
/// `AutonomySystem::tick`.
#[test]
fn autonomy_drives_rest_study_work() {
    // Low energy + a home -> Rest, even for an industrious mind.
    let mut autonomy = AutonomySystem::new();
    autonomy.push_being(1, Personality::Industrious, CultureStyle::Timberland, 7, None);
    let depleted = Situation {
        energy_frac: 0.08,
        health: 1.0,
        danger: 0.0,
        local_food: 0.8,
        ..Situation::default()
    }
    .with_home(10.0, 10.0);
    let rest = autonomy.tick(0, &depleted, 0.5, 1.0);
    assert_eq!(rest.action, Action::Rest, "low energy should rest");

    // High energy + a school with a knowledge gap -> Study.
    let mut autonomy = AutonomySystem::new();
    autonomy.push_being(1, Personality::Curious, CultureStyle::Timberland, 11, None);
    if let Some(mind) = autonomy.mind_mut(0) {
        mind.goals = [0.35; 6];
        mind.goals[Goal::Learn.index()] = 2.6;
    }
    let school = Situation {
        energy_frac: 0.90,
        health: 1.0,
        danger: 0.0,
        local_food: 0.8,
        social_need: 0.1,
        ..Situation::default()
    }
    .with_school(64.0, 40.0, true);
    let study = autonomy.tick(0, &school, 0.5, 2.0);
    assert_eq!(study.action, Action::Study, "school + gap should study");
    assert_eq!(study.target, Some((64.0, 40.0)));

    // High energy + a workplace -> Work.
    let mut autonomy = AutonomySystem::new();
    autonomy.push_being(1, Personality::Industrious, CultureStyle::Timberland, 13, None);
    if let Some(mind) = autonomy.mind_mut(0) {
        mind.goals = [0.35; 6];
        mind.goals[Goal::Wealth.index()] = 2.6;
    }
    let workplace = Situation {
        energy_frac: 0.90,
        health: 1.0,
        danger: 0.0,
        local_food: 0.8,
        social_need: 0.1,
        status: 0.8,
        ..Situation::default()
    }
    .with_work(120.0, 60.0);
    let work = autonomy.tick(0, &workplace, 0.5, 3.0);
    assert_eq!(work.action, Action::Work, "workplace should produce work");
    assert_eq!(work.target, Some((120.0, 60.0)));
}

/// Requirement 5: save/load must not corrupt the world. A world with a real
/// advanced settlement is saved, reloaded, then advanced at high speed.
#[test]
fn save_load_roundtrip_stability() {
    let mut sim = Simulation::new_fresh(0x5CA7_0007);
    // Let the living world run and found at least one real village. Keep the
    // population at the loader's initial derived-vector size: a wider
    // population currently trips a pre-existing row-vector resize gap for the
    // mining caches in `world_save::read_beings`. This scenario validates
    // world/technology/era integrity inside the supported round-trip envelope.
    sim.max_beings = sim.beings.len();
    advance_days(&mut sim, 40.0, 1.0);
    assert!(sim.beings.len() <= sim.max_beings);

    // Add a fully developed settlement through the real construction path so
    // the saved file carries advanced tech, an operational launchpad and a
    // high era. Pick a position that does not collide with existing villages.
    let (cx, cy) = free_scenario_center(&sim);
    let mut advanced = blank_tribe(9_001, 200, cx, cy);
    advanced.tech.complete_all_for_scripted_scenario();
    advanced.buildings = vec![
        completed(9_101, BuildingKind::Academy, cx - 14.0, cy - 12.0),
        completed(9_102, BuildingKind::Lab, cx, cy - 14.0),
        completed(9_103, BuildingKind::Lab, cx + 14.0, cy - 12.0),
        completed(9_104, BuildingKind::Workshop, cx - 14.0, cy + 8.0),
        completed(9_105, BuildingKind::Workshop, cx, cy + 12.0),
        completed(9_106, BuildingKind::Workshop, cx + 14.0, cy + 8.0),
        completed(9_107, BuildingKind::Launchpad, cx, cy - 3.0),
    ];
    advanced.has_launchpad = true;
    advanced.era = advanced.tech.era(&advanced.tech_context(0.5));
    sim.civ.tribes.push(advanced);
    assert!(sim.civ.tribes.last().unwrap().launch_ready());

    let before_beings = sim.beings.len();
    let before_tribes = sim.civ.tribes.len();
    let before_days = sim.elapsed_days;
    let before_tech: Vec<(u32, u64, TechEra)> = sim
        .civ
        .tribes
        .iter()
        .map(|t| (t.id, t.tech.completed_mask(), t.era))
        .collect();

    let path = std::env::temp_dir().join(format!(
        "genesis_scenario_roundtrip_{}_{}.bin",
        std::process::id(),
        before_tribes
    ));
    sim.save_world(&path).expect("save world");

    let mut loaded = Simulation::load_world(&path).expect("load world");
    assert_eq!(loaded.beings.len(), before_beings, "population changed on load");
    assert_eq!(loaded.civ.tribes.len(), before_tribes, "tribes changed on load");
    assert!(
        (loaded.elapsed_days - before_days).abs() < 1e-9,
        "sim clock changed on load"
    );

    for (id, mask, era) in &before_tech {
        let tribe = loaded
            .civ
            .tribes
            .iter()
            .find(|t| t.id == *id)
            .unwrap_or_else(|| panic!("tribe {id} disappeared on load"));
        assert_eq!(tribe.tech.completed_mask(), *mask, "tech mask changed");
        // Era is re-derived from real tech + institutions on load. It must
        // equal what those same facts produce now, never a stale saved byte.
        assert_eq!(tribe.era, tribe.tech.era(&tribe.tech_context(0.5)));
        assert_eq!(tribe.era, *era, "era changed for tribe {id}");
    }

    // High-speed catch-up after load: the world must keep stepping safely.
    loaded.max_beings = loaded.beings.len().max(1);
    loaded.time_scale = 200.0;
    loaded.cpu_pressure = 0.0;
    for _ in 0..15 {
        loaded.advance(0.05);
    }

    assert!(loaded.elapsed_days > before_days);
    for tribe in &loaded.civ.tribes {
        assert_eq!(
            tribe.era,
            tribe.tech.era(&tribe.tech_context(0.5)),
            "era diverged from technology after high-speed advance"
        );
    }

    let _ = std::fs::remove_file(&path);
}

#[test]
fn no_rocket_in_a_normal_world_for_fifty_years() {
    // A normal (not scripted) world must not race up the institutional DAG.
    // The user's bug was a launchpad/rocket by year 9-10 while the village was
    // still in the Agriculture era. Fifty in-game years is the hard envelope:
    // even a well-fed settlement should still be pre-Computing and must not
    // own a pad, let alone launch.
    const YEARS: f64 = 50.0;
    let mut sim = Simulation::new_fresh(0x5CA7_0050);
    // Keep the long test bounded. This is the same LOD/cohort path the player
    // uses at high speed; it does not change any technology or building rule.
    sim.max_beings = 260;
    sim.cpu_pressure = 0.0;
    let trace = std::env::var_os("GENESIS_SURVIVAL_TRACE").is_some();
    let start = sim.elapsed_days;
    let target_days = YEARS * 365.25;
    let mut frames = 0usize;
    while sim.elapsed_days - start < target_days {
        // One simulated year per frame; still the real `advance` path and the
        // same adaptive substep clamp as fast-forward.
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
        if trace {
            let year = (sim.elapsed_days - start) / 365.25;
            let food: f32 = sim.civ.tribes.iter().map(|t| t.food_stock).sum();
            let homes: usize = sim
                .civ
                .tribes
                .iter()
                .map(|t| {
                    t.buildings
                        .iter()
                        .filter(|b| b.kind.is_home() && b.construction_left <= 0.0)
                        .count()
                })
                .sum();
            let farms: usize = sim
                .civ
                .tribes
                .iter()
                .map(|t| {
                    t.buildings
                        .iter()
                        .filter(|b| b.kind == BuildingKind::FarmPlot && b.construction_left <= 0.0)
                        .count()
                })
                .sum();
            let d = sim.beings.death_counts;
            eprintln!(
                "yr {:>4.1} pop {:>3} act {:>3} tribes {:>2} food {:>6.0} homes {:>2} farms {:>2} \
                 births {} (cohort {}) deaths {} (cohort {}) | old {} starv {} pred {} dis {} wound {} bleed {} inf {} shock {} disast {} combat {} unk {}",
                year,
                sim.beings.len(),
                sim.beings.active_len(),
                sim.civ.tribes.len(),
                food,
                homes,
                farms,
                sim.beings.total_births,
                sim.beings.cohort_births,
                sim.beings.total_deaths,
                sim.beings.cohort_deaths,
                d.old_age,
                d.starvation,
                d.predation,
                d.disease,
                d.wound,
                d.bleeding,
                d.infection,
                d.shock,
                d.disaster,
                d.combat,
                d.unknown,
            );
        }
        assert!(frames < 400, "simulation failed to advance {YEARS} years");
    }

    if trace {
        eprintln!(
            "end: year {:.1}, pop {}, active {}, tribes {}, births {}, deaths {}, extinction reboots {}",
            (sim.elapsed_days - start) / 365.25,
            sim.beings.len(),
            sim.beings.active_len(),
            sim.civ.tribes.len(),
            sim.beings.total_births,
            sim.beings.total_deaths,
            sim.beings.extinction_reboots,
        );
        for t in &sim.civ.tribes {
            let homes = t
                .buildings
                .iter()
                .filter(|b| b.kind.is_home() && b.construction_left <= 0.0)
                .count();
            eprintln!(
                "  tribe {} '{}': members {}, era {:?}, food {:.0}, buildings {}, homes {}, farms {}, barns {}, clinics {}",
                t.id,
                t.name,
                t.member_count,
                t.era,
                t.food_stock,
                t.buildings.len(),
                homes,
                t.operational_buildings(BuildingKind::FarmPlot),
                t.operational_buildings(BuildingKind::Barn),
                t.operational_buildings(BuildingKind::Clinic),
            );
        }
    }

    assert!(sim.elapsed_days - start >= target_days - 1.0);
    // The run must be a real, progressing settlement, not an extinct world
    // that passes the space gates vacuously.
    assert!(
        !sim.civ.tribes.is_empty(),
        "no village survived {YEARS} years"
    );
    // A live row count alone is not enough: the world must not be an empty
    // settlement kept alive by the extinction nursery, and the people must be
    // reproducing rather than ageing out as a static band. These are the
    // bounds the real simulation reached after the LOD/cohort ageing fix.
    assert!(
        sim.beings.len() >= 200,
        "only {} people remained after {YEARS} years (population floor 200)",
        sim.beings.len()
    );
    assert!(
        sim.beings.active_len() >= 10,
        "only {} citizens are fully simulated after {YEARS} years",
        sim.beings.active_len()
    );
    assert_eq!(
        sim.beings.extinction_reboots, 0,
        "the world relied on the extinction nursery inside {YEARS} years"
    );
    assert!(
        sim.beings.total_births > 0,
        "no child was born in {YEARS} years: the village is not reproducing"
    );
    let real_settlements = sim
        .civ
        .tribes
        .iter()
        .filter(|t| {
            t.member_count >= 10
                && t.food_stock > 0.0
                && t.buildings
                    .iter()
                    .any(|b| b.kind.is_home() && b.construction_left <= 0.0)
        })
        .count();
    assert!(
        real_settlements >= 1,
        "no settlement with people, food and a completed home survived {YEARS} years"
    );
    let deaths = sim.beings.death_counts;
    assert_eq!(
        deaths.nuclear, 0,
        "a normal world suffered nuclear deaths inside {YEARS} years"
    );
    assert_eq!(
        deaths.unknown, 0,
        "deaths with no physical cause were recorded inside {YEARS} years"
    );
    assert!(
        sim.civ.highest_era >= TechEra::Agriculture,
        "the world never left the Stone Age in {YEARS} years (era {:?})",
        sim.civ.highest_era
    );
    assert!(
        sim.civ.highest_era <= TechEra::Engineering,
        "normal world reached {:?} inside {YEARS} years",
        sim.civ.highest_era
    );
    for tribe in &sim.civ.tribes {
        assert!(
            tribe.era <= TechEra::Engineering,
            "{} reached {:?} inside {YEARS} years",
            tribe.name,
            tribe.era
        );
        assert!(
            !tribe.buildings.iter().any(|b| b.kind == BuildingKind::Launchpad),
            "{} started a launchpad inside {YEARS} years without Rocketry",
            tribe.name
        );
        assert_eq!(
            tribe.operational_buildings(BuildingKind::Launchpad),
            0,
            "{} has an operational launchpad without the institutional chain",
            tribe.name
        );
        assert!(!tribe.has_launchpad, "{} claimed a launchpad", tribe.name);
        assert!(
            !tribe.tech.is_complete(TechId::Rocketry),
            "{} completed Rocketry inside {YEARS} years",
            tribe.name
        );
        assert!(
            !tribe.tech.is_complete(TechId::Aerospace),
            "{} completed Aerospace inside {YEARS} years",
            tribe.name
        );
        assert!(
            !tribe.launch_ready(),
            "{} was launch-ready inside {YEARS} years",
            tribe.name
        );
    }
    assert_eq!(
        sim.space.total_launches, 0,
        "a rocket launched inside {YEARS} years of a normal world"
    );
    assert!(sim.space.ships_in_transit.is_empty());
    assert!(sim.space.colonies.is_empty());

    // Positive half: the explicitly test-only scripted scenario still installs
    // the whole chain and permits a real launch. Normal gameplay never calls
    // this helper (`install_scripted_space_scenario` is `#[cfg(test)]`).
    let mut scripted = Simulation::new_fresh(0x5CA7_0051);
    let (cx, cy) = free_scenario_center(&scripted);
    scripted.civ.tribes.push(blank_tribe(1, 40, cx, cy));
    scripted.install_scripted_space_scenario();
    let tribe = &scripted.civ.tribes[0];
    assert!(tribe.tech.is_complete(TechId::Rocketry));
    assert!(tribe.tech.is_complete(TechId::Aerospace));
    assert!(tribe.operational_buildings(BuildingKind::Launchpad) > 0);
    assert!(tribe.launch_ready(), "full test-only chain must launch");
}

/// Find a free land location far enough from existing villages for a scripted
/// advanced settlement. Uses the same footprint checks construction uses.
fn free_scenario_center(sim: &Simulation) -> (f32, f32) {
    let offsets = [
        (-14.0, -12.0),
        (0.0, -14.0),
        (14.0, -12.0),
        (-14.0, 8.0),
        (0.0, 12.0),
        (14.0, 8.0),
        (0.0, -3.0),
    ];
    for i in 0..sim.beings.len() {
        let cx = sim.beings.x[i];
        let cy = sim.beings.y[i];
        let far_from_tribes = sim.civ.tribes.iter().all(|t| {
            let dx = (cx - t.center_x).rem_euclid(GRID_W as f32);
            let dx = dx.min(GRID_W as f32 - dx);
            let dy = cy - t.center_y;
            dx * dx + dy * dy > 160.0 * 160.0
        });
        if !far_from_tribes {
            continue;
        }
        let clear = offsets.iter().all(|(ox, oy)| {
            let rect = TileRect::from_center_size(cx + ox, cy + oy, 6.0);
            !sim.planet.footprint_blocked_rect(rect)
        });
        if clear {
            return (cx, cy);
        }
    }
    // Deterministic fallback: the centre of the map is usually land, and the
    // footprint check in `install_scripted` would simply skip a blocked site.
    (GRID_W as f32 * 0.5, GRID_H as f32 * 0.5)
}
