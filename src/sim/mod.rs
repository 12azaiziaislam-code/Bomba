pub mod autonomy;
pub mod beings;
pub mod brain;
pub mod beliefs;
pub mod agriculture;
pub mod aftermath;
pub mod civilization;
pub mod cohorts;
pub mod combat_vfx;
pub mod curiosity;
pub mod courtship;
pub mod defs;
pub mod dossier;
pub mod conflict;
pub mod culture;
pub mod economy;
pub mod espionage;
pub mod faith;
pub mod family;
pub mod fauna;
/// Optional GPU compute for batched language/neural workloads. CPU fallback is
/// always available; enable the `gpu` Cargo feature to compile the wgpu path.
pub mod gpu;
pub mod hazards;
pub mod infrastructure;
pub mod institutions;
pub mod innovation;
pub mod injury;
pub mod knowledge;
pub mod language;
pub mod law;
pub mod live_culture;
pub mod live_signal;
pub mod media;
pub mod mod_pack;
pub mod openended;
pub mod persistence;
pub mod planet;
pub mod planetary_map;
pub mod power_grid;
pub mod prerequisites;
pub mod proto_language;
pub mod remnants;
pub mod road_art;
pub mod rnn_brain;
pub mod save_slots;
pub mod schools;
pub mod sentence;
pub mod ships;
pub mod social;
pub mod society;
pub mod solar_system;
pub mod space;
pub mod space_events;
pub mod street_lamps;
pub mod streets;
pub mod tech;
pub mod trace;
pub mod transport_tech;
pub mod tutorial;
pub mod terrain_25d;
pub mod terrain_autotile;
pub mod underground;
pub mod weather;
pub mod world_map;
pub mod world_save;
pub mod zoning;

#[cfg(test)]
mod balance_checks;
#[cfg(test)]
mod ecology_balance;
#[cfg(test)]
mod perf_2500;
#[cfg(test)]
mod perf_10k;
#[cfg(test)]
mod perf_gate;
#[cfg(test)]
mod perf_probe;
#[cfg(test)]
mod scenario_checks;
#[cfg(test)]
mod city_plan;

use beings::BeingsWorld;
use civilization::CivilizationSystem;
use cohorts::CohortSystem;
use conflict::ConflictSystem;
use courtship::CourtshipSystem;
use fauna::FaunaWorld;
use hazards::HazardsSystem;
use planet::Planet;
use remnants::RemnantsSystem;
use remnants::RemnantCause;
use solar_system::SolarSystem;
use space::SpaceProgram;
use std::collections::VecDeque;
use std::time::Instant;
use underground::UndergroundWorld;
use weather::WeatherSystem;
use world_map::WorldMap;

#[derive(Clone, Copy, Debug)]
pub struct TelemetrySample {
    pub year: f64,
    pub herbivores: usize,
    pub predators: usize,
    pub beings: usize,
    pub avg_complexity: f32,
    pub infected: usize,
    pub biomass: f32,
}

pub struct Simulation {
    pub seed: u64,
    pub solar: SolarSystem,
    pub planet: Planet,
    pub fauna: FaunaWorld,
    pub beings: BeingsWorld,
    pub cohorts: CohortSystem,
    pub hazards: HazardsSystem,
    pub weather: WeatherSystem,
    pub civ: CivilizationSystem,
    pub conflict: ConflictSystem,
    /// Courtship / birth animation: bounded, saved from v10 on.
    pub courtship: CourtshipSystem,
    pub space: SpaceProgram,
    /// Bounded, deterministic chronicle of deaths, migrations, outbreaks and
    /// lost settlements. The event log is saved from v10 on; watches and
    /// pending buckets are rebuilt from live signals after a load.
    pub aftermath: aftermath::AftermathWorld,
    /// Planet-wide hierarchical map above the detailed home `Planet`.
    pub world_map: WorldMap,
    /// Caves, shafts and mined-out chambers under the home planet.
    pub underground: UndergroundWorld,
    /// Physical evidence left by lost buildings, deaths and migrations.
    /// Saved from v10 on (see [`remnants`]); older files start empty.
    pub remnants: RemnantsSystem,

    pub elapsed_days: f64,
    pub total_ticks: u64,
    pub time_scale: f64,
    pub paused: bool,
    pub max_population: usize,
    pub max_beings: usize,
    pub history: VecDeque<TelemetrySample>,
    last_history_day: f64,
    pub last_advance_ms: f32,
    pub cpu_pressure: f32,
    pub learning_loaded: usize,
}

impl Simulation {
    pub fn new(seed: u64) -> Self {
        Self::build(seed, true)
    }

    /// A clean world that does not inherit any saved brains or vocabularies.
    pub fn new_fresh(seed: u64) -> Self {
        Self::build(seed, false)
    }

    fn build(seed: u64, load_learning: bool) -> Self {
        let solar = SolarSystem::new(seed);
        let planet = Planet::generate(seed);
        // The hierarchy resamples the home Planet into its central region and
        // generates distant continents/oceans lazily around it.
        let world_map = WorldMap::from_planet(seed, &planet);
        // Harsh early world: predators are abundant, then civilization and
        // habitat loss push them back over time.
        let fauna = FaunaWorld::new(seed, &planet, 2200, 520);
        let beings = BeingsWorld::new(seed, &planet, 380);
        let cohorts = CohortSystem::new();
        let hazards = HazardsSystem::new(seed);
        let weather = WeatherSystem::new(seed, &planet);
        let civ = CivilizationSystem::new(seed);
        let conflict = ConflictSystem::new(seed);
        let courtship = CourtshipSystem::new(seed);
        let space = SpaceProgram::new(seed, &solar);
        let underground = UndergroundWorld::new(seed);
        let remnants = RemnantsSystem::new();

        let mut sim = Self {
            seed,
            solar,
            planet,
            fauna,
            beings,
            cohorts,
            hazards,
            weather,
            civ,
            conflict,
            courtship,
            space,
            aftermath: aftermath::AftermathWorld::new(),
            world_map,
            underground,
            remnants,
            elapsed_days: 0.0,
            total_ticks: 0,
            time_scale: 0.2,
            paused: false,
            max_population: 10000,
            max_beings: 2200,
            history: VecDeque::with_capacity(240),
            last_history_day: -10.0,
            last_advance_ms: 0.0,
            cpu_pressure: 0.0,
            learning_loaded: 0,
        };
        if load_learning && !cfg!(test) {
            if let Ok(n) = persistence::load(&persistence::default_path(), &mut sim.beings) {
                sim.learning_loaded = n;
            }
        }
        sim.record_history();
        sim
    }

    /// GPU capability snapshot. Does not initialize a device.
    pub fn gpu_info(&self) -> gpu::GpuInfo {
        self.beings.gpu.info()
    }

    /// Opt in/out of GPU compute for the batched language-grounding pass.
    /// Enabling initializes wgpu lazily and returns the resulting capability
    /// info; on failure the accelerator stays on CPU. This is never called by
    /// `new`, so normal startup has no GPU stall.
    pub fn set_gpu_enabled(&mut self, enabled: bool) -> gpu::GpuInfo {
        if enabled {
            self.beings.gpu.enable()
        } else {
            self.beings.gpu.disable();
            self.beings.gpu.info()
        }
    }

    /// Batched proto-lexicon distance kernel for many agent contexts.
    ///
    /// `queries` are per-agent context vectors and `entries` is the shared
    /// context set being compared against. Uses the GPU only if it was
    /// explicitly enabled and the batch is large enough to pay for a dispatch;
    /// otherwise it runs the deterministic CPU kernel.
    pub fn batch_context_matches(
        &mut self,
        queries: &[[i16; proto_language::CONTEXT_DIM]],
        entries: &[[i16; proto_language::CONTEXT_DIM]],
    ) -> Vec<gpu::NearestMatch> {
        self.beings.gpu.nearest_matches(queries, entries)
    }

    pub fn save_learning(&self) -> std::io::Result<()> {
        persistence::save(&persistence::default_path(), &self.beings)
    }

    pub fn save_world(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        world_save::save_world(path, self)
    }

    pub fn load_world(path: impl AsRef<std::path::Path>) -> std::io::Result<Self> {
        let seed = world_save::read_world_seed(&path)?;
        let mut sim = Self::new_fresh(seed);
        world_save::load_world(&path, &mut sim)?;
        // The prerequisite ladder is derived state; restore its position from
        // the saved government so loading a kingdom does not demote it on the
        // first tick.
        let saved_tiers: Vec<(u32, civilization::GovType)> =
            sim.civ.tribes.iter().map(|t| (t.id, t.gov_type)).collect();
        for (tribe_id, gov_type) in saved_tiers {
            if let Some(tier) = gov_type.tier() {
                sim.civ
                    .civ_requirements
                    .seed_government_tier(tribe_id, tier);
            }
        }
        sim.rebuild_building_occupancy();
        sim.beings.ensure_health_arrays();
        sim.beings.ensure_innovation_sync();
        sim.beings.ensure_belief_sync();
        // Kinship is keyed by citizen id; reconcile it with the restored rows
        // (and create link-free records for pre-v9 saves).
        sim.beings.ensure_family_sync();
        // LOD metadata is intentionally not stored; rebuild a coherent
        // active/dormant partition from the restored agent rows.
        sim.beings.ensure_lod_layout();
        sim.fauna.ensure_lod_layout();
        // Saved era bytes and raw discovery masks are caches. Re-derive the
        // authoritative era from real technology and operational institutions.
        sim.civ.recompute_derived_state();
        // Street plans are derived, not saved: the seed comes from the centre,
        // so re-planning after load reproduces the same skeleton. Repainting
        // only raises pavement class and wear, which keeps routes saved by an
        // older build intact while filling in blocks a newer plan expects.
        let street_centres: Vec<(f32, f32, tech::TechEra)> = sim
            .civ
            .tribes
            .iter()
            .map(|t| (t.center_x, t.center_y, t.era))
            .collect();
        for (cx, cy, era) in street_centres {
            streets::paint_settlement_streets(&mut sim.planet, cx, cy, era);
        }
        // Electricity is derived, never saved: rebuild it from the restored
        // buildings, tech and road tiles so the first post-load frame matches
        // the frame before saving.
        sim.civ.power = power_grid::PowerGrid::derive_all(&sim.planet, &sim.civ.tribes);
        Ok(sim)
    }

    /// Re-derive the tile occupancy grid from loaded buildings, so a saved
    /// civilization cannot build on top of its own restored structures.
    pub fn rebuild_building_occupancy(&mut self) {
        self.planet.building_id.fill(0);
        for t in &self.civ.tribes {
            for b in &t.buildings {
                self.planet.occupy_rect(b.footprint, b.id);
            }
        }
        // Sacred sites are real reserved footprints too. They share the same
        // occupancy grid, so loading a world must restore them before new
        // buildings are placed.
        for site in self.civ.culture.sites() {
            self.planet
                .occupy_rect(site.rect, site.occupancy_id());
        }
    }

    pub fn reset(&mut self, new_seed: u64) {
        *self = Self::new(new_seed);
    }

    pub fn advance(&mut self, real_dt_sec: f32) -> usize {
        if self.paused {
            return 0;
        }
        let frame_start = Instant::now();
        #[cfg(test)]
        let mut phase = frame_start;
        let mut target_days = (real_dt_sec.min(0.05) as f64) * self.time_scale;
        if target_days <= 0.0 {
            return 0;
        }

        // Adaptive CPU budget. At high speeds the selected multiplier may be
        // physically impossible on this machine; instead of freezing, we
        // reduce the simulated days per frame and keep every subsystem on the
        // same dt. The UI still shows the selected speed; this is a safety
        // valve, not a silent content change.
        let pressure = self.cpu_pressure;
        let max_substeps = if pressure > 0.5 { 6 } else { 14 };
        if pressure > 0.5 {
            target_days = target_days.min(max_substeps as f64 * 0.45);
        }

        // Cohort LOD budgets are adaptive too: under pressure we refresh only
        // a few coarse regions per frame and defer the rest. Each region
        // integrates the full elapsed time when it is eventually visited, so
        // long-run rates stay correct.
        let cohort_budget = if pressure > 0.5 {
            4
        } else if pressure > 0.2 {
            8
        } else {
            16
        };
        self.cohorts.set_region_budget(cohort_budget);
        self.beings.cohort_transition_budget = if pressure > 0.5 { 96 } else { 384 };
        self.beings.cohort_reconcile_budget = if pressure > 0.5 { 256 } else { 1_024 };
        self.fauna.cohort_transition_budget = self.beings.cohort_transition_budget;
        self.fauna.cohort_reconcile_budget = self.beings.cohort_reconcile_budget;

        let being_cohort_cap = self.max_beings.saturating_sub(self.beings.active_len());
        let fauna_cohort_cap = self.max_population.saturating_sub(self.fauna.active_len());
        self.cohorts.step(
            &self.planet,
            self.elapsed_days,
            target_days,
            being_cohort_cap,
            fauna_cohort_cap,
        );
        // Statistical migrations become visible travelling cohorts.
        for (from, to, count, year) in self.cohorts.drain_migrations() {
            self.remnants.record_migration(from, to, count, year);
        }
        #[cfg(test)]
        crate::sim::perf_probe::lap("advance.cohorts", &mut phase);

        let year = self.years();
        self.solar.step(target_days);
        self.planet
            .update(target_days as f32, self.solar.earth_season_factor);
        // Climate runs after the temperature/growth baseline and before the
        // subsystems that consume biomass. Its effects are written into Planet.
        self.weather.step(
            &mut self.planet,
            target_days as f32,
            year,
            self.solar.earth_season_factor,
        );
        self.hazards.step_with_weather(
            &mut self.planet,
            Some(&self.weather),
            target_days as f32,
            year,
            self.beings.len(),
        );
        #[cfg(test)]
        crate::sim::perf_probe::lap("advance.planet", &mut phase);

        let sub_steps = (target_days / 0.45).ceil().clamp(1.0, max_substeps as f64) as usize;
        let dt_day = target_days / (sub_steps as f64);
        let focus = self.beings.cognition_focus;
        let transition_budget = self.beings.cohort_transition_budget;

        for _ in 0..sub_steps {
            self.fauna.step_lod(
                &mut self.planet,
                dt_day as f32,
                self.max_population,
                &mut self.cohorts,
                focus,
                transition_budget,
                &mut self.courtship,
            );
            #[cfg(test)]
            crate::sim::perf_probe::lap("advance.fauna", &mut phase);
            self.beings.step(
                &mut self.planet,
                &mut self.fauna,
                &mut self.hazards,
                dt_day as f32,
                year,
                (self.elapsed_days % 1.0) as f32,
                self.max_beings,
                &mut self.cohorts,
                &mut self.courtship,
            );
            #[cfg(test)]
            crate::sim::perf_probe::lap("advance.beings", &mut phase);
            self.elapsed_days += dt_day;
            self.total_ticks += 1;
        }
        // Presentation only: expire courtships and birth flashes.
        self.courtship.step(target_days as f32);
        #[cfg(test)]
        crate::sim::perf_probe::lap("advance.courtship", &mut phase);

        // Deaths observed during the substeps leave graves/corpses/plague
        // markers at the exact place the body fell.
        for (x, y, cause) in self.beings.drain_remnant_deaths() {
            self.remnants
                .record_death(x, y, RemnantCause::from_death(cause), year);
        }

        self.civ.step(
            &mut self.planet,
            &mut self.beings,
            &mut self.underground,
            target_days as f32,
            year,
            &mut self.remnants,
        );
        #[cfg(test)]
        crate::sim::perf_probe::lap("advance.civ", &mut phase);
        // Covert activity runs after the settlement tick and before conflict:
        // sabotage/stocks and intel/war support must affect this same war tick.
        let espionage_report = self.civ.espionage.step(
            &mut self.civ.tribes,
            &mut self.civ.knowledge,
            &mut self.beings,
            &mut self.civ.relations,
            Some(&mut self.civ.media),
            target_days as f32,
            year,
        );
        for msg in espionage_report.events {
            self.civ.push_external_log(year, msg);
        }
        #[cfg(test)]
        crate::sim::perf_probe::lap("advance.espionage", &mut phase);
        self.conflict.step(
            &mut self.planet,
            &mut self.civ,
            &mut self.beings,
            &mut self.hazards,
            &mut self.weather,
            &mut self.space,
            target_days as f32,
            year,
        );
        #[cfg(test)]
        crate::sim::perf_probe::lap("advance.conflict", &mut phase);
        self.space.step(
            &mut self.solar,
            &mut self.civ,
            &self.conflict,
            target_days as f32,
            year,
        );
        #[cfg(test)]
        crate::sim::perf_probe::lap("advance.space", &mut phase);
        // Overgrowth, corpse expiry and cohort arrival. Keeping this after all
        // world mutations means evidence recorded this frame is visible in
        // the renderer immediately, then starts aging next frame.
        self.remnants.step(target_days as f32, year);

        // Fold this frame's real signals into the human-readable chronicle:
        // deaths reported by the beings layer, tribe falls from civilization,
        // surviving settlement sizes/food/war state and infection counts.
        self.record_aftermath();
        #[cfg(test)]
        crate::sim::perf_probe::lap("advance.aftermath", &mut phase);

        // Buildings are only observed for coarse off-camera telemetry; the
        // civilization itself remains the owner of construction/economy state.
        let buildings: Vec<(f32, f32, usize, bool)> = self
            .civ
            .tribes
            .iter()
            .flat_map(|t| {
                t.buildings
                    .iter()
                    .map(|b| (b.x, b.y, b.residents, b.construction_left <= 0.0))
            })
            .collect();
        self.cohorts
            .sync_buildings(self.elapsed_days, buildings.into_iter());

        if self.elapsed_days - self.last_history_day >= 2.0 {
            self.record_history();
        }
        #[cfg(test)]
        crate::sim::perf_probe::lap("advance.tail", &mut phase);
        let elapsed_ms = frame_start.elapsed().as_secs_f32() * 1000.0;
        self.last_advance_ms = elapsed_ms;
        if elapsed_ms > 30.0 {
            self.cpu_pressure = (self.cpu_pressure + 0.25).min(1.0);
        } else if elapsed_ms > 16.0 {
            self.cpu_pressure = (self.cpu_pressure + 0.08).min(1.0);
        } else if elapsed_ms < 8.0 {
            self.cpu_pressure = (self.cpu_pressure - 0.04).max(0.0);
        }
        sub_steps
    }

    /// Test-only scripted scenario. It installs a village that already meets
    /// every real aerospace prerequisite (completed DAG, schools, labs,
    /// workshops, launchpad, materials and population) so the space layer can
    /// be exercised without waiting for centuries of simulation. This is not
    /// available to normal gameplay and never replaces prerequisite checks.
    #[cfg(test)]
    pub fn install_scripted_space_scenario(&mut self) {
        use civilization::{Building, BuildingKind, Orientation, TileRect};

        let Some(tribe) = self
            .civ
            .tribes
            .iter_mut()
            .max_by_key(|t| t.member_count)
        else {
            return;
        };
        tribe.tech.complete_all_for_scripted_scenario();
        tribe.materials = 4000.0;
        tribe.goods_stock = 4000.0;
        tribe.wood_stock = 4000.0;
        tribe.ore_stock = 4000.0;
        tribe.food_stock = 4000.0;

        let mut next_id = 9_000_000 + tribe.id * 100;
        let mut add = |kind: BuildingKind, ox: f32, oy: f32| -> bool {
            let rect = TileRect::from_center_size(
                tribe.center_x + ox,
                tribe.center_y + oy,
                kind.footprint_tiles(),
            );
            if !self.planet.footprint_blocked_rect(rect) {
                let id = next_id;
                next_id += 1;
                tribe
                    .buildings
                    .push(Building::completed(id, kind, rect, Orientation::South));
                self.planet.occupy_rect(rect, id);
                true
            } else {
                false
            }
        };
        // Closed roads around the village keep the scripted buildings clear.
        add(BuildingKind::Academy, -14.0, -12.0);
        add(BuildingKind::Lab, 0.0, -14.0);
        add(BuildingKind::Lab, 14.0, -12.0);
        add(BuildingKind::Workshop, -14.0, 8.0);
        add(BuildingKind::Workshop, 0.0, 12.0);
        add(BuildingKind::Workshop, 14.0, 8.0);
        // The launchpad is the one building the scenario cannot skip. A
        // village that grew differently may already occupy the central site,
        // so try progressively wider clearings before giving up.
        for (ox, oy) in [
            (0.0, -3.0),
            (0.0, 3.0),
            (6.0, -3.0),
            (-6.0, -3.0),
            (0.0, -9.0),
            (0.0, 9.0),
            (10.0, 0.0),
            (-10.0, 0.0),
            (0.0, -18.0),
            (0.0, 18.0),
            (20.0, 0.0),
            (-20.0, 0.0),
        ] {
            if add(BuildingKind::Launchpad, ox, oy) {
                break;
            }
        }
        tribe.has_launchpad = tribe.operational_buildings(BuildingKind::Launchpad) > 0;
    }

    /// Attribute this frame's deaths and settlement changes. This only reads
    /// state that the simulation already maintains; it never invents mortality
    /// and never touches the save stream.
    fn record_aftermath(&mut self) {
        let year = self.years();
        let falls: Vec<aftermath::TribeFall> =
            self.civ.recent_extinctions.drain(..).collect();
        let pulses: Vec<aftermath::DeathPulse> =
            self.beings.death_pulses.drain(..).collect();
        let alive = self.beings.len();
        let infected = self.beings.infected_count;
        let relations = &self.civ.relations;
        let views: Vec<aftermath::TribeView<'_>> = self
            .civ
            .tribes
            .iter()
            .map(|t| aftermath::TribeView {
                id: t.id,
                name: &t.name,
                x: t.center_x,
                y: t.center_y,
                members: t.member_count as u32,
                buildings: t.buildings.len() as u32,
                food: t.food_stock,
                at_war: relations
                    .iter()
                    .any(|r| r.at_war && (r.a == t.id || r.b == t.id)),
            })
            .collect();
        self.aftermath
            .step(year, &views, &falls, &pulses, alive, infected);
    }

    fn record_history(&mut self) {
        self.last_history_day = self.elapsed_days;
        if self.history.len() >= 200 {
            self.history.pop_front();
        }
        self.history.push_back(TelemetrySample {
            year: self.elapsed_days / 365.25,
            herbivores: self.fauna.herbivore_count,
            predators: self.fauna.predator_count,
            beings: self.beings.len(),
            avg_complexity: self.beings.avg_complexity,
            infected: self.beings.infected_count,
            biomass: self.planet.total_biomass as f32,
        });
    }

    pub fn years(&self) -> f64 {
        self.elapsed_days / 365.25
    }

    /// Explainability hook for UI/sandbox: why would `a` attack `b` right now?
    /// Uses exactly the same structural pressure function as the simulation.
    pub fn war_pressure_between(&self, a: u32, b: u32) -> conflict::WarPressure {
        self.conflict
            .war_pressure(&self.civ, &self.hazards, a, b, self.years())
    }

    /// Numbers-only legal readout for every living tribe.
    pub fn legal_readouts(&self) -> Vec<law::LegalReadout> {
        self.civ.legal_readouts()
    }

    pub fn legal_readout(&self, tribe_id: u32) -> Option<law::LegalReadout> {
        self.civ.legal_readout(tribe_id)
    }

    /// Numbers-only diplomacy readout (envoys, treaties, wars, betrayal).
    pub fn diplomacy_readout(&self) -> conflict::DiplomacyReadout {
        self.conflict.diplomacy_readout(self.years())
    }
}
