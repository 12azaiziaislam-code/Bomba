mod menu;
pub mod pixel_sprites;
pub mod render_world;

use crate::sim::beings::BeingSnapshot;
use crate::sim::brain::{
    Discovery, NeuralBrain, NodeKind, INPUT_LABELS, NUM_INPUTS, NUM_OUTPUTS, OUTPUT_LABELS,
};
use crate::sim::fauna::{SpatialGrid, Species};
use crate::sim::hazards::DisasterKind;
use crate::sim::language::{CommContext, SYLLABLES};
use crate::sim::planet::{
    MapOverlay, GRID_H, GRID_W, OFFWORLD_H, OFFWORLD_TEX_H, OFFWORLD_TEX_W, OFFWORLD_W, TEX_H,
    TEX_W,
};
use crate::sim::solar_system::BodyKind;
use crate::sim::Simulation;
use eframe::egui::{
    self, Color32, ColorImage, Pos2, Rect, RichText, Stroke, TextureHandle, TextureOptions, Vec2,
};
use glam::DVec2;
use menu::MenuSettings;
use pixel_sprites::SpriteAtlas;
use rand::Rng;
use render_world::{
    context_color, draw_caravans, draw_disasters, draw_earth_liftoffs, draw_humanoids,
    draw_offworld_surface, draw_trees, draw_villages_and_buildings, draw_weather_overlay,
    draw_wildlife,
};

const UV_NORMAL: Rect = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    SolarSystem,
    EarthSurface,
    MoonSurface,
    MarsSurface,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InspectorTab {
    Entity,
    Language,
    Civilization,
    Space,
    Events,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AppScreen {
    Menu,
    Playing,
}

pub struct GenesisApp {
    screen: AppScreen,
    menu_cfg: MenuSettings,
    menu_settings_open: bool,
    pub sim: Simulation,
    pub view_mode: ViewMode,
    inspector_tab: InspectorTab,

    // Solar system camera
    solar_center: DVec2,
    solar_zoom: f64,
    follow_earth: bool,
    selected_body_idx: Option<usize>,

    // Planet surface camera
    earth_center: Vec2,
    earth_zoom: f32,
    offworld_center: Vec2,
    offworld_zoom: f32,
    selected_being_id: Option<u64>,
    selected_fauna_id: Option<u64>,
    selected_tribe_id: Option<u32>,
    selected_building_id: Option<u32>,
    selected_tile: Option<(usize, usize)>,
    follow_selected_being: bool,

    // Visual options & textures
    overlay: MapOverlay,
    show_day_night: bool,
    show_signals_and_vision: bool,
    show_tribes: bool,
    atlas: Option<SpriteAtlas>,
    earth_texture: Option<TextureHandle>,
    moon_texture: Option<TextureHandle>,
    mars_texture: Option<TextureHandle>,
    tex_dirty_timer: f32,
    save_timer: f32,
    offworld_dirty_timer: f32,
    last_overlay: MapOverlay,
    last_dn_state: bool,
    anim_time: f32,
    stars: Vec<(f32, f32, f32, u8)>,

    fps_smooth: f32,
    last_substeps: usize,
}

impl GenesisApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let menu_cfg = MenuSettings::load();
        let mut sim = Simulation::new(menu_cfg.seed);
        sim.max_beings = menu_cfg.max_citizens;
        sim.time_scale = menu_cfg.initial_speed;
        let show_day_night = menu_cfg.day_night;
        let show_signals_and_vision = menu_cfg.signals;
        let show_tribes = menu_cfg.tribes;

        let mut rng = rand::thread_rng();
        let stars = (0..360)
            .map(|_| {
                (
                    rng.gen_range(0.0..1.0),
                    rng.gen_range(0.0..1.0),
                    rng.gen_range(0.7..2.2),
                    rng.gen_range(80..235),
                )
            })
            .collect();

        Self {
            screen: AppScreen::Menu,
            menu_cfg,
            menu_settings_open: false,
            sim,
            view_mode: ViewMode::SolarSystem,
            inspector_tab: InspectorTab::Entity,
            solar_center: DVec2::ZERO,
            solar_zoom: 120.0,
            follow_earth: false,
            selected_body_idx: Some(3),
            earth_center: Vec2::new(GRID_W as f32 * 0.5, GRID_H as f32 * 0.5),
            earth_zoom: 0.95,
            offworld_center: Vec2::new(OFFWORLD_W as f32 * 0.5, OFFWORLD_H as f32 * 0.5),
            offworld_zoom: 2.8,
            selected_being_id: None,
            selected_fauna_id: None,
            selected_tribe_id: None,
            selected_building_id: None,
            selected_tile: None,
            follow_selected_being: false,
            overlay: MapOverlay::Biome,
            show_day_night,
            show_signals_and_vision,
            show_tribes,
            atlas: None,
            earth_texture: None,
            moon_texture: None,
            mars_texture: None,
            tex_dirty_timer: 1.0,
            save_timer: 0.0,
            offworld_dirty_timer: 1.0,
            last_overlay: MapOverlay::Biome,
            last_dn_state: true,
            anim_time: 0.0,
            stars,
            fps_smooth: 60.0,
            last_substeps: 0,
        }
    }

    fn launch_world(&mut self, fresh: bool) {
        self.menu_cfg.normalize();
        let seed = self.menu_cfg.seed;
        self.sim = if fresh {
            Simulation::new_fresh(seed)
        } else {
            Simulation::new(seed)
        };
        self.sim.max_beings = self.menu_cfg.max_citizens;
        self.sim.time_scale = self.menu_cfg.initial_speed;
        self.show_day_night = self.menu_cfg.day_night;
        self.show_signals_and_vision = self.menu_cfg.signals;
        self.show_tribes = self.menu_cfg.tribes;
        self.selected_being_id = None;
        self.selected_fauna_id = None;
        self.selected_tribe_id = None;
        self.selected_tile = None;
        self.follow_selected_being = false;
        self.inspector_tab = InspectorTab::Entity;
        self.tex_dirty_timer = 1.0;
        self.offworld_dirty_timer = 1.0;
        self.save_timer = 0.0;
        self.enter_earth_surface();
        self.screen = AppScreen::Playing;
        self.persist_menu_settings();
    }

    fn remember_runtime_settings(&mut self) {
        self.menu_cfg.seed = self.sim.seed;
        self.menu_cfg.day_night = self.show_day_night;
        self.menu_cfg.signals = self.show_signals_and_vision;
        self.menu_cfg.tribes = self.show_tribes;
        self.persist_menu_settings();
    }

    fn persist_menu_settings(&self) {
        if let Err(err) = self.menu_cfg.save() {
            eprintln!("Genesis 2D: could not save menu settings: {err}");
        }
    }

    fn enter_earth_surface(&mut self) {
        self.view_mode = ViewMode::EarthSurface;
        self.earth_center = Vec2::new(GRID_W as f32 * 0.5, GRID_H as f32 * 0.5);
        self.earth_zoom = 0.95;
        self.tex_dirty_timer = 1.0;
    }

    fn enter_moon_surface(&mut self) {
        self.view_mode = ViewMode::MoonSurface;
        self.offworld_center = Vec2::new(OFFWORLD_W as f32 * 0.5, OFFWORLD_H as f32 * 0.5);
        self.offworld_zoom = 2.8;
        self.offworld_dirty_timer = 1.0;
    }

    fn enter_mars_surface(&mut self) {
        self.view_mode = ViewMode::MarsSurface;
        self.offworld_center = Vec2::new(OFFWORLD_W as f32 * 0.5, OFFWORLD_H as f32 * 0.5);
        self.offworld_zoom = 2.8;
        self.offworld_dirty_timer = 1.0;
    }

    fn enter_solar_system(&mut self) {
        self.view_mode = ViewMode::SolarSystem;
        self.solar_zoom = 130.0;
        self.solar_center = DVec2::ZERO;
        self.follow_earth = false;
    }

    fn focus_smartest_being(&mut self) {
        if let Some(id) = self.sim.beings.smartest_being_id() {
            self.selected_being_id = Some(id);
            self.selected_fauna_id = None;
            self.follow_selected_being = true;
            self.inspector_tab = InspectorTab::Entity;
            if self.view_mode != ViewMode::EarthSurface {
                self.enter_earth_surface();
            }
            if let Some(snap) = self.sim.beings.snapshot_by_id(id) {
                self.earth_center = Vec2::new(snap.x, snap.y);
                self.earth_zoom = self.earth_zoom.max(9.0);
            }
        }
    }

    fn update_earth_texture(&mut self, ctx: &egui::Context, dt: f32) {
        self.tex_dirty_timer += dt;
        let settings_changed =
            self.overlay != self.last_overlay || self.show_day_night != self.last_dn_state;
        if self.earth_texture.is_some() && !settings_changed && self.tex_dirty_timer < 0.065 {
            return;
        }
        self.tex_dirty_timer = 0.0;
        self.last_overlay = self.overlay;
        self.last_dn_state = self.show_day_night;

        let dn_strength = if !self.show_day_night {
            0.0
        } else if self.sim.time_scale <= 1.0 {
            1.0
        } else {
            (1.0 - ((self.sim.time_scale - 1.0) / 3.0) as f32).clamp(0.0, 1.0)
        };
        let rgba =
            self.sim
                .planet
                .render_rgba(self.sim.solar.earth_day_angle, dn_strength, self.overlay);
        let img = ColorImage::from_rgba_unmultiplied([TEX_W, TEX_H], &rgba);
        match &mut self.earth_texture {
            Some(tex) => tex.set(img, TextureOptions::NEAREST),
            None => {
                self.earth_texture =
                    Some(ctx.load_texture("earth_surface", img, TextureOptions::NEAREST));
            }
        }
    }

    fn update_offworld_textures(&mut self, ctx: &egui::Context, dt: f32) {
        self.offworld_dirty_timer += dt;
        if self.moon_texture.is_some()
            && self.mars_texture.is_some()
            && self.offworld_dirty_timer < 0.25
        {
            return;
        }
        self.offworld_dirty_timer = 0.0;
        if self.view_mode == ViewMode::MoonSurface || self.moon_texture.is_none() {
            let rgba = self
                .sim
                .space
                .moon_map
                .render_rgba(self.sim.space.moon_terraforming());
            let img = ColorImage::from_rgba_unmultiplied([OFFWORLD_TEX_W, OFFWORLD_TEX_H], &rgba);
            match &mut self.moon_texture {
                Some(t) => t.set(img, TextureOptions::NEAREST),
                None => {
                    self.moon_texture =
                        Some(ctx.load_texture("moon_surface", img, TextureOptions::NEAREST))
                }
            }
        }
        if self.view_mode == ViewMode::MarsSurface || self.mars_texture.is_none() {
            let rgba = self
                .sim
                .space
                .mars_map
                .render_rgba(self.sim.space.mars_terraforming());
            let img = ColorImage::from_rgba_unmultiplied([OFFWORLD_TEX_W, OFFWORLD_TEX_H], &rgba);
            match &mut self.mars_texture {
                Some(t) => t.set(img, TextureOptions::NEAREST),
                None => {
                    self.mars_texture =
                        Some(ctx.load_texture("mars_surface", img, TextureOptions::NEAREST))
                }
            }
        }
    }
}

impl eframe::App for GenesisApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.screen == AppScreen::Menu {
            self.draw_menu(ctx);
            ctx.request_repaint();
            return;
        }
        if self.atlas.is_none() {
            self.atlas = Some(SpriteAtlas::build(ctx));
        }

        let dt = ctx.input(|i| i.unstable_dt).clamp(0.001, 0.1);
        self.save_timer += dt;
        if self.save_timer >= 60.0 {
            self.save_timer = 0.0;
            let _ = self.sim.save_learning();
        }
        self.anim_time += dt;
        self.fps_smooth = self.fps_smooth * 0.9 + (1.0 / dt) * 0.1;

        if ctx.input(|i| i.key_pressed(egui::Key::Space)) {
            self.sim.paused = !self.sim.paused;
        }

        self.last_substeps = self.sim.advance(dt);
        match self.view_mode {
            ViewMode::EarthSurface => {
                if self.follow_selected_being {
                    if let Some(bid) = self.selected_being_id {
                        if let Some(snap) = self.sim.beings.snapshot_by_id(bid) {
                            self.earth_center = Vec2::new(snap.x, snap.y);
                        }
                    }
                }
                self.update_earth_texture(ctx, dt);
            }
            ViewMode::MoonSurface | ViewMode::MarsSurface => {
                self.update_offworld_textures(ctx, dt);
            }
            ViewMode::SolarSystem => {}
        }

        // Top Bar
        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.heading("GENESIS 2D");
                if ui
                    .button("☰ Menu")
                    .on_hover_text("Save learning and return to the main menu")
                    .clicked()
                {
                    let _ = self.sim.save_learning();
                    self.remember_runtime_settings();
                    self.sim.paused = true;
                    self.screen = AppScreen::Menu;
                }
                ui.separator();

                let pause_label = if self.sim.paused {
                    "▶ Resume"
                } else {
                    "⏸ Pause"
                };
                if ui.button(pause_label).clicked() {
                    self.sim.paused = !self.sim.paused;
                }

                ui.label("Speed:");
                for &(label, speed) in &[
                    ("1x", 0.2),
                    ("10x", 2.0),
                    ("50x", 10.0),
                    ("250x", 50.0),
                    ("1000x", 200.0),
                    ("5000x", 1000.0),
                    ("25000x", 5000.0),
                ] {
                    let selected = !self.sim.paused && (self.sim.time_scale - speed).abs() < 0.01;
                    if ui.selectable_label(selected, label).clicked() {
                        self.sim.paused = false;
                        self.sim.time_scale = speed;
                    }
                }

                ui.separator();
                let years = self.sim.years();
                let day_in_year = self.sim.elapsed_days % 365.25;
                ui.monospace(format!(
                    "Yr {:04} | D {:05.1} | T {}",
                    years.floor() as u64,
                    day_in_year,
                    self.sim.total_ticks
                ));

                ui.separator();
                if ui
                    .selectable_label(self.view_mode == ViewMode::SolarSystem, "☀ Solar")
                    .clicked()
                {
                    self.enter_solar_system();
                }
                if ui
                    .selectable_label(self.view_mode == ViewMode::EarthSurface, "🌍 Earth")
                    .clicked()
                {
                    self.enter_earth_surface();
                }
                if ui
                    .selectable_label(self.view_mode == ViewMode::MoonSurface, "🌙 Moon")
                    .clicked()
                {
                    self.enter_moon_surface();
                }
                if ui
                    .selectable_label(self.view_mode == ViewMode::MarsSurface, "🔴 Mars")
                    .clicked()
                {
                    self.enter_mars_surface();
                }
            });
        });

        // Left Panel
        egui::SidePanel::left("telemetry_panel")
            .default_width(292.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("System Telemetry");
                    ui.separator();

                    egui::Grid::new("perf_grid")
                        .num_columns(2)
                        .spacing([10.0, 3.0])
                        .show(ui, |ui| {
                            ui.label("Render FPS / Substeps:");
                            ui.monospace(format!(
                                "{:.1} (x{})",
                                self.fps_smooth, self.last_substeps
                            ));
                            ui.end_row();

                            ui.label("Step (Wild / AI):");
                            ui.monospace(format!(
                                "{:.2} / {:.2} ms",
                                self.sim.fauna.last_step_ms, self.sim.beings.last_step_ms
                            ));
                            ui.end_row();

                            ui.label("Humanoid Citizens:");
                            ui.colored_label(
                                Color32::from_rgb(255, 210, 75),
                                format!("{}", self.sim.beings.len()),
                            );
                            ui.end_row();

                            ui.label("Wildlife (H / P / Sea-Air):");
                            ui.monospace(format!(
                                "{} / {} / {}",
                                self.sim.fauna.herbivore_count,
                                self.sim.fauna.predator_count,
                                self.sim.fauna.aquatic_aerial_count
                            ));
                            ui.end_row();

                            ui.label("Mean Temp / Land:");
                            let land_pct = (self.sim.planet.land_tiles as f32
                                / (GRID_W * GRID_H) as f32)
                                * 100.0;
                            ui.monospace(format!(
                                "{:.1}°C / {:.0}%",
                                self.sim.planet.mean_surface_temp_c, land_pct
                            ));
                            ui.end_row();

                            ui.label("Seed / Biomass:");
                            ui.monospace(format!(
                                "{} / {:.0}",
                                self.sim.seed, self.sim.planet.total_biomass
                            ));
                            ui.end_row();
                        });

                    ui.add_space(6.0);
                    ui.heading("Autonomous Intelligence");
                    ui.separator();

                    egui::Grid::new("ai_grid")
                        .num_columns(2)
                        .spacing([10.0, 3.0])
                        .show(ui, |ui| {
                            ui.label("Max Gen / Home Births:");
                            ui.monospace(format!(
                                "G{} / {}",
                                self.sim.beings.max_generation, self.sim.beings.home_births
                            ));
                            ui.end_row();

                            ui.label("Hidden / Links / Comp:");
                            ui.monospace(format!(
                                "{:.2} / {:.1} / {:.1}",
                                self.sim.beings.avg_hidden_neurons,
                                self.sim.beings.avg_connections,
                                self.sim.beings.avg_complexity
                            ));
                            ui.end_row();

                            ui.label("Neural Inventions:");
                            ui.colored_label(
                                Color32::from_rgb(255, 220, 95),
                                format!("{}", self.sim.beings.total_inventions),
                            );
                            ui.end_row();

                            ui.label("Language Consens:");
                            ui.colored_label(
                                Color32::from_rgb(120, 230, 145),
                                format!(
                                    "{:.0}% ({}/16 words)",
                                    self.sim.beings.language_tracker.consensus_score * 100.0,
                                    self.sim.beings.language_tracker.established_words
                                ),
                            );
                            ui.end_row();

                            ui.label("Speaking / Sick:");
                            ui.monospace(format!(
                                "{:.0}% / {} ({:.0}% imm)",
                                self.sim.beings.signaling_ratio * 100.0,
                                self.sim.beings.infected_count,
                                self.sim.beings.avg_immunity * 100.0
                            ));
                            ui.end_row();

                            ui.label("Villages / Best Era:");
                            ui.colored_label(
                                Color32::from_rgb(130, 210, 255),
                                format!(
                                    "{} ({})",
                                    self.sim.civ.tribes.len(),
                                    self.sim.civ.highest_era.name()
                                ),
                            );
                            ui.end_row();

                            ui.label("Homes / Votes / Tools:");
                            ui.monospace(format!(
                                "{} / {} / {}",
                                self.sim.civ.total_homes_built,
                                self.sim.civ.total_elections_held,
                                self.sim.civ.total_tools_crafted
                            ));
                            ui.end_row();

                            ui.label("Trades / Carav / Craft:");
                            ui.colored_label(
                                Color32::from_rgb(245, 200, 95),
                                format!(
                                    "{} / {} / {}",
                                    self.sim.beings.total_p2p_trades,
                                    self.sim.civ.total_caravan_trades,
                                    self.sim.civ.total_goods_manufactured
                                ),
                            );
                            ui.end_row();

                            ui.label("Academy Grads:");
                            ui.monospace(format!("{}", self.sim.beings.total_school_graduations));
                            ui.end_row();

                            ui.label("Space Colonies / Pop:");
                            ui.colored_label(
                                Color32::from_rgb(135, 240, 200),
                                format!(
                                    "{} ({} pop | {} 🚀)",
                                    self.sim.space.colonies.len(),
                                    self.sim.space.total_space_population(),
                                    self.sim.space.total_launches
                                ),
                            );
                            ui.end_row();
                        });

                    ui.add_space(5.0);
                    ui.horizontal(|ui| {
                        ui.label("History:");
                        if let Some(last) = self.sim.history.back() {
                            ui.small(format!("({:.1} yr)", last.year));
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.colored_label(Color32::from_rgb(255, 210, 75), "■ AI");
                        ui.colored_label(Color32::from_rgb(195, 135, 255), "■ Brain");
                        ui.colored_label(Color32::from_rgb(255, 95, 180), "■ Sick");
                        ui.colored_label(Color32::from_rgb(80, 235, 220), "■ Herb");
                        ui.colored_label(Color32::from_rgb(255, 105, 80), "■ Pred");
                    });
                    self.draw_history_chart(ui);

                    ui.add_space(8.0);
                    ui.heading("Hazard & Epidemic Lab");
                    ui.separator();
                    let cur_yr = self.sim.years();
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("🌋 Volcano").clicked() {
                            self.sim.hazards.spawn_disaster(
                                &self.sim.planet,
                                DisasterKind::Volcano,
                                cur_yr,
                            );
                            self.enter_earth_surface();
                        }
                        if ui.button("☄ Meteor").clicked() {
                            self.sim.hazards.spawn_disaster(
                                &self.sim.planet,
                                DisasterKind::Meteor,
                                cur_yr,
                            );
                            self.enter_earth_surface();
                        }
                        if ui.button("❄ Blizzard").clicked() {
                            self.sim.hazards.spawn_disaster(
                                &self.sim.planet,
                                DisasterKind::Blizzard,
                                cur_yr,
                            );
                            self.enter_earth_surface();
                        }
                        if ui.button("☀ Drought").clicked() {
                            self.sim.hazards.spawn_disaster(
                                &self.sim.planet,
                                DisasterKind::Drought,
                                cur_yr,
                            );
                            self.enter_earth_surface();
                        }
                        if ui.button("🦠 Outbreak").clicked() {
                            self.sim.hazards.spawn_pathogen(cur_yr);
                            self.enter_earth_surface();
                        }
                    });

                    ui.add_space(6.0);
                    ui.heading("Camera & World Controls");
                    ui.separator();

                    ui.horizontal(|ui| {
                        if ui.button("🎯 Smartest Citizen").clicked() {
                            self.focus_smartest_being();
                        }
                        if let Some(first_tribe) = self.sim.civ.tribes.first().cloned() {
                            if ui.button("🏘 Zoom Village").clicked() {
                                self.view_mode = ViewMode::EarthSurface;
                                self.earth_center =
                                    Vec2::new(first_tribe.center_x, first_tribe.center_y);
                                self.earth_zoom = 11.0;
                                self.selected_tribe_id = Some(first_tribe.id);
                                self.inspector_tab = InspectorTab::Civilization;
                                self.follow_selected_being = false;
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui.button("+100 Humans").clicked() {
                            self.sim.beings.spawn_proto_beings(&self.sim.planet, 100);
                        }
                        if ui.button("+600 Wildlife").clicked() {
                            self.sim
                                .fauna
                                .spawn_batch(&self.sim.planet, Species::Deer, 200);
                            self.sim
                                .fauna
                                .spawn_batch(&self.sim.planet, Species::Bison, 120);
                            self.sim
                                .fauna
                                .spawn_batch(&self.sim.planet, Species::Boar, 100);
                            self.sim
                                .fauna
                                .spawn_batch(&self.sim.planet, Species::Wolf, 80);
                            self.sim
                                .fauna
                                .spawn_batch(&self.sim.planet, Species::Fish, 100);
                        }
                    });

                    ui.add(
                        egui::Slider::new(&mut self.sim.max_beings, 200..=3500).text("Max Humans"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.sim.max_population, 1000..=14000)
                            .text("Max Wildlife"),
                    );

                    ui.checkbox(
                        &mut self.sim.beings.nursery_enabled,
                        "Nursery (Prevent Extinction)",
                    );
                    ui.checkbox(
                        &mut self.show_signals_and_vision,
                        "Show Words, Signals & Vision",
                    );
                    ui.checkbox(&mut self.show_tribes, "Show Villages, Homes & Buildings");

                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.overlay, MapOverlay::Biome, "Biomes");
                        ui.selectable_value(&mut self.overlay, MapOverlay::Temperature, "Temp");
                        ui.selectable_value(&mut self.overlay, MapOverlay::Biomass, "Biomass");
                    });
                    ui.checkbox(&mut self.show_day_night, "Day/Night Shadow Cycle");
                    if self.show_day_night && self.sim.time_scale > 2.5 {
                        ui.small("(Auto-dimmed at high warp)");
                    }

                    if ui.button("🔬 Research Boost (+Tech Tier)").clicked() {
                        self.sim.boost_leading_tribe_era();
                    }

                    if ui.button("🎲 New Earth Seed (1280x640)").clicked() {
                        let new_seed: u64 = rand::thread_rng().gen();
                        self.sim.reset(new_seed);
                        self.selected_being_id = None;
                        self.selected_fauna_id = None;
                        self.selected_tribe_id = None;
                        self.selected_tile = None;
                        self.tex_dirty_timer = 1.0;
                        self.offworld_dirty_timer = 1.0;
                    }
                });
            });

        // Right Panel
        egui::SidePanel::right("inspector_panel")
            .default_width(330.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Scientific Inspector");
                    ui.separator();

                    match self.view_mode {
                        ViewMode::SolarSystem => {
                            ui.checkbox(&mut self.follow_earth, "Lock Camera to Earth");
                            if ui.button("Reset Solar View").clicked() {
                                self.follow_earth = false;
                                self.solar_center = DVec2::ZERO;
                                self.solar_zoom = 120.0;
                            }
                            ui.separator();

                            if let Some(idx) = self.selected_body_idx {
                                if let Some(body) = self.sim.solar.bodies.get(idx) {
                                    ui.heading(body.name);
                                    ui.label(format!("Class: {:?}", body.kind));
                                    ui.label(format!("Orbit Radius: {:.2} units", body.orbit_radius));
                                    ui.label(format!("Orbital Period: {:.1} days", body.orbital_period_days));
                                    ui.label(format!("Gravity: {:.2} g", body.gravity_g));
                                    ui.label(format!("Mean Temp: {:.0} °C", body.mean_temp_c));
                                    ui.label(format!("Atmosphere: {}", body.atmosphere));
                                    ui.label(format!("Habitability: {:.0}%", body.habitability * 100.0));

                                    ui.add_space(6.0);
                                    if body.name == "Earth" && ui.button("🌍 Enter Earth Surface (1280x640)").clicked() {
                                        self.enter_earth_surface();
                                    } else if body.name == "Moon" && ui.button("🌙 Enter Moon Surface (400x200)").clicked() {
                                        self.enter_moon_surface();
                                    } else if body.name == "Mars" && ui.button("🔴 Enter Mars Surface (400x200)").clicked() {
                                        self.enter_mars_surface();
                                    }

                                    let body_cols: Vec<_> = self
                                        .sim
                                        .space
                                        .colonies
                                        .iter()
                                        .filter(|c| c.body_idx == idx)
                                        .cloned()
                                        .collect();
                                    if !body_cols.is_empty() {
                                        ui.add_space(6.0);
                                        ui.heading("Off-World Colonies");
                                        for c in body_cols {
                                            ui.colored_label(
                                                Color32::from_rgb(c.color[0], c.color[1], c.color[2]),
                                                format!("🪐 {} (#{}, {})", c.name, c.id, c.culture.name()),
                                            );
                                            ui.small(format!(
                                                "Founder: {} | Yr {:.1} | Pop: {:.0} | Domes: {} | Terra: {:.0}% | Sci: {:.1}",
                                                c.founder_tribe, c.founded_year, c.population, c.domes, c.terraforming * 100.0, c.science_output
                                            ));
                                        }
                                    }
                                }
                            } else {
                                ui.label("Click any planet or moon to inspect.");
                            }

                            ui.add_space(8.0);
                            self.draw_space_summary(ui);
                        }
                        ViewMode::MoonSurface | ViewMode::MarsSurface => {
                            let is_mars = self.view_mode == ViewMode::MarsSurface;
                            let title = if is_mars { "🔴 Mars Surface" } else { "🌙 Moon Surface" };
                            ui.heading(title);
                            if ui.button("☀ Back to Solar System").clicked() {
                                self.enter_solar_system();
                            }
                            ui.separator();
                            let b_idx = if is_mars { 5 } else { 4 };
                            let terra = if is_mars { self.sim.space.mars_terraforming() } else { self.sim.space.moon_terraforming() };
                            let col_cnt = self.sim.space.colonies.iter().filter(|c| c.body_idx == b_idx).count();
                            let bld_cnt = if is_mars { self.sim.space.mars_buildings.len() } else { self.sim.space.moon_buildings.len() };
                            let ast_cnt = if is_mars { self.sim.space.mars_colonists.len() } else { self.sim.space.moon_colonists.len() };
                            ui.label(format!("Active Colonies: {}", col_cnt));
                            ui.label(format!("Biodomes & Structures: {}", bld_cnt));
                            ui.label(format!("Visible Astronauts: {}", ast_cnt));
                            ui.add(egui::ProgressBar::new(terra).text(format!("Terraforming: {:.1}%", terra * 100.0)));
                            ui.add_space(8.0);
                            self.draw_space_summary(ui);
                        }
                        ViewMode::EarthSurface => {
                            ui.horizontal(|ui| {
                                if ui.button("☀ Solar").clicked() {
                                    self.enter_solar_system();
                                }
                                if ui.button("Full Map").clicked() {
                                    self.follow_selected_being = false;
                                    self.earth_center = Vec2::new(GRID_W as f32 * 0.5, GRID_H as f32 * 0.5);
                                    self.earth_zoom = 0.95;
                                }
                            });
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.selectable_value(&mut self.inspector_tab, InspectorTab::Entity, "🔬 Citizen");
                                ui.selectable_value(&mut self.inspector_tab, InspectorTab::Language, "📖 Dict");
                                ui.selectable_value(&mut self.inspector_tab, InspectorTab::Civilization, "🏛 Civ");
                                ui.selectable_value(&mut self.inspector_tab, InspectorTab::Space, "🚀 Space");
                                ui.selectable_value(&mut self.inspector_tab, InspectorTab::Events, "⚠ Events");
                            });
                            ui.separator();

                            match self.inspector_tab {
                                InspectorTab::Entity => {
                                    if let Some(bid) = self.selected_building_id {
                                        let found = self.sim.civ.tribes.iter().find_map(|t| {
                                            t.buildings
                                                .iter()
                                                .find(|b| b.id == bid)
                                                .map(|b| (t, b))
                                        });
                                        if let Some((t, b)) = found {
                                            self.draw_building_inspector(ui, t, b);
                                        } else {
                                            ui.label("Selected building no longer exists.");
                                            self.selected_building_id = None;
                                        }
                                    } else if let Some(bid) = self.selected_being_id {
                                        if let Some(snap) = self.sim.beings.snapshot_by_id(bid) {
                                            self.draw_being_inspector(ui, &snap);
                                        } else {
                                            ui.label("Selected citizen died.");
                                            self.selected_being_id = None;
                                            self.follow_selected_being = false;
                                        }
                                    } else if let Some(fid) = self.selected_fauna_id {
                                        if let Some(snap) = self.sim.fauna.snapshot_by_id(fid) {
                                            ui.heading(format!("Animal #{}", snap.id));
                                            ui.label(snap.species.name());
                                            ui.label(format!("Generation: {}", snap.generation));
                                            ui.label(format!("Age: {:.1} days", snap.age_days));
                                            ui.label(format!("State: {}", snap.state.name()));
                                            ui.label(format!("Pos: ({:.1}, {:.1})", snap.x, snap.y));
                                            let pct = (snap.energy / snap.max_energy).clamp(0.0, 1.0);
                                            ui.add(egui::ProgressBar::new(pct).text(format!("Energy {:.0}/{:.0}", snap.energy, snap.max_energy)));
                                        } else {
                                            ui.label("Selected animal died.");
                                            self.selected_fauna_id = None;
                                        }
                                    } else {
                                        ui.label("Zoom in and click any Pixel-Art Citizen, Animal, or Village!");
                                        ui.small("Tip: Click 🏘 Zoom Village on the left to watch village life up close.");
                                    }

                                    ui.add_space(6.0);
                                    ui.separator();
                                    if let Some((tx, ty)) = self.selected_tile {
                                        let idx = ty * GRID_W + tx;
                                        ui.heading(format!("Tile ({}, {})", tx, ty));
                                        ui.label(format!(
                                            "Biome: {}{}{}",
                                            self.sim.planet.biome[idx].name(),
                                            if self.sim.planet.river[idx] { " (River)" } else { "" },
                                            if self.sim.planet.road[idx] >= 28 { " [Road]" } else { "" }
                                        ));
                                        ui.label(format!("Temp: {:.1} °C | Ore: {:.2}", self.sim.planet.temp[idx], self.sim.planet.ore[idx]));
                                        ui.label(format!("Elev: {:.2} | Moist: {:.2} | Bio: {:.2}", self.sim.planet.elevation[idx], self.sim.planet.moisture[idx], self.sim.planet.biomass[idx]));
                                    }
                                }
                                InspectorTab::Language => self.draw_language_tab(ui),
                                InspectorTab::Civilization => self.draw_civilization_tab(ui),
                                InspectorTab::Space => self.draw_space_summary(ui),
                                InspectorTab::Events => self.draw_events_tab(ui),
                            }
                        }
                    }
                });
            });

        // Cognition LOD follows the camera. Off-screen agents think less often,
        // which is what keeps large populations playable at high speeds.
        self.sim.beings.cognition_focus = if self.view_mode == ViewMode::EarthSurface {
            (
                self.earth_center.x,
                self.earth_center.y,
                (420.0 / self.earth_zoom).clamp(45.0, 900.0),
            )
        } else {
            (0.0, 0.0, 1_000_000.0)
        };

        // Central 2D Viewport
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::from_rgb(6, 9, 16)))
            .show(ctx, |ui| {
                let rect = ui.available_rect_before_wrap();
                let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
                match self.view_mode {
                    ViewMode::SolarSystem => self.render_solar_system(ui, rect, &response),
                    ViewMode::EarthSurface => self.render_earth_surface(ui, rect, &response),
                    ViewMode::MoonSurface => {
                        self.render_offworld_surface(ui, rect, &response, false)
                    }
                    ViewMode::MarsSurface => {
                        self.render_offworld_surface(ui, rect, &response, true)
                    }
                }
            });

        ctx.request_repaint();
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        let _ = self.sim.save_learning();
        if self.screen == AppScreen::Playing {
            self.remember_runtime_settings();
        } else {
            self.persist_menu_settings();
        }
        std::process::exit(0);
    }
}

impl GenesisApp {
    fn draw_menu(&mut self, ctx: &egui::Context) {
        let has_save = crate::sim::persistence::default_path()
            .metadata()
            .map(|m| m.is_file() && m.len() > 0)
            .unwrap_or(false);
        let mut start_new_world = false;
        let mut continue_world = false;

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::from_rgb(6, 10, 18)))
            .show(ctx, |ui| {
                let rect = ui.max_rect();
                let painter = ui.painter();
                for (x, y, r, a) in &self.stars {
                    painter.circle_filled(
                        Pos2::new(
                            rect.left() + x * rect.width(),
                            rect.top() + y * rect.height(),
                        ),
                        *r,
                        Color32::from_rgba_unmultiplied(190, 205, 255, *a),
                    );
                }

                // Pixel-art sun with a stepped glow, partially hidden by the
                // far ridge. Drawn before the hills so it sits behind them.
                let ground_top = rect.bottom() - 150.0;
                let sun = Pos2::new(rect.right() - rect.width() * 0.17, ground_top - 104.0);
                for (r, a) in [(66.0, 18u8), (48.0, 28), (34.0, 40)] {
                    painter.circle_filled(
                        sun,
                        r,
                        Color32::from_rgba_unmultiplied(255, 190, 90, a),
                    );
                }
                for dy in -3..=3 {
                    for dx in -3..=3 {
                        if dx * dx + dy * dy <= 9 {
                            painter.rect_filled(
                                Rect::from_min_size(
                                    sun + Vec2::new(dx as f32 * 8.0, dy as f32 * 8.0),
                                    Vec2::splat(8.0),
                                ),
                                0.0,
                                Color32::from_rgb(255, 216, 120),
                            );
                        }
                    }
                }
                painter.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(rect.left(), ground_top),
                        rect.right_bottom(),
                    ),
                    0.0,
                    Color32::from_rgb(10, 28, 22),
                );
                painter.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(rect.left(), ground_top),
                        Pos2::new(rect.right(), ground_top + 3.0),
                    ),
                    0.0,
                    Color32::from_rgb(28, 70, 52),
                );
                for &(fx, height, width) in &[
                    (0.12_f32, 48.0_f32, 150.0_f32),
                    (0.27, 74.0, 190.0),
                    (0.43, 34.0, 120.0),
                    (0.64, 88.0, 210.0),
                    (0.83, 56.0, 160.0),
                ] {
                    let cx = rect.left() + fx * rect.width();
                    let steps = 6;
                    for step in 0..steps {
                        let t = step as f32 / steps as f32;
                        let y_lo = ground_top - height * (1.0 - t);
                        let y_hi =
                            ground_top - height * (1.0 - (step + 1) as f32 / steps as f32);
                        let half = width * 0.5 * (0.12 + t * 0.88);
                        painter.rect_filled(
                            Rect::from_min_max(
                                Pos2::new(cx - half, y_hi),
                                Pos2::new(cx + half, y_lo + 1.0),
                            ),
                            0.0,
                            Color32::from_rgb(13, 34, 27),
                        );
                    }
                }

                // Distant pixel skyline on the far bank, with lit windows.
                let city_base = ground_top - 4.0;
                for &(fx, w, h) in &[
                    (0.06, 18.0, 34.0),
                    (0.09, 26.0, 52.0),
                    (0.13, 14.0, 26.0),
                    (0.20, 22.0, 44.0),
                    (0.24, 30.0, 62.0),
                    (0.29, 16.0, 30.0),
                    (0.72, 20.0, 38.0),
                    (0.76, 28.0, 58.0),
                    (0.81, 14.0, 28.0),
                    (0.86, 24.0, 46.0),
                    (0.91, 18.0, 34.0),
                ] {
                    let x = rect.left() + fx * rect.width();
                    painter.rect_filled(
                        Rect::from_min_max(
                            Pos2::new(x, city_base - h),
                            Pos2::new(x + w, city_base),
                        ),
                        0.0,
                        Color32::from_rgb(15, 25, 38),
                    );
                    let rows = (h / 8.0) as i32;
                    for r in 0..rows {
                        for c in 0..2 {
                            painter.rect_filled(
                                Rect::from_min_size(
                                    Pos2::new(x + 3.0 + c as f32 * 7.0, city_base - h + 4.0 + r as f32 * 8.0),
                                    Vec2::splat(2.0),
                                ),
                                0.0,
                                Color32::from_rgb(255, 196, 96),
                            );
                        }
                    }
                }
                painter.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(rect.left(), ground_top - 12.0),
                        Pos2::new(rect.right(), ground_top + 8.0),
                    ),
                    0.0,
                    Color32::from_rgba_unmultiplied(120, 160, 190, 18),
                );

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let dim = Color32::from_rgb(145, 158, 180);
                        let green = Color32::from_rgb(120, 225, 155);
                        let gold = Color32::from_rgb(255, 211, 105);
                        ui.vertical_centered(|ui| {
                            ui.add_space((rect.height() * 0.075).clamp(34.0, 78.0));
                            ui.label(RichText::new("GENESIS 2D").size(62.0).strong().color(gold));
                            ui.add_space(2.0);
                            ui.label(
                                RichText::new("A civilization born from voices and memory")
                                    .size(18.0)
                                    .italics()
                                    .color(Color32::from_rgb(175, 195, 220)),
                            );
                            ui.label(
                                RichText::new("حضارة تُولد من الأصوات والذاكرة")
                                    .size(14.0)
                                    .color(dim),
                            );
                            ui.add_space(26.0);

                            egui::Frame::NONE
                                .fill(Color32::from_rgba_unmultiplied(10, 16, 28, 238))
                                .stroke(Stroke::new(1.0, Color32::from_rgb(56, 74, 102)))
                                .inner_margin(egui::Margin::same(20))
                                .show(ui, |ui| {
                                    ui.set_width(360.0);
                                    ui.label(
                                        RichText::new("MAIN MENU")
                                            .size(11.0)
                                            .strong()
                                            .color(dim),
                                    );
                                    ui.add_space(7.0);

                                    if ui
                                        .add_sized(
                                            [360.0, 44.0],
                                            egui::Button::new(
                                                RichText::new("🌍  New World").size(19.0).strong(),
                                            )
                                            .fill(Color32::from_rgb(28, 58, 44)),
                                        )
                                        .clicked()
                                    {
                                        start_new_world = true;
                                    }

                                    let continue_btn = ui
                                        .add_enabled(
                                            has_save,
                                            egui::Button::new(
                                                RichText::new("💾  Continue").size(19.0),
                                            )
                                            .min_size(egui::vec2(360.0, 44.0)),
                                        )
                                        .on_disabled_hover_text(
                                            "No learning checkpoint found — start a New World first.",
                                        );
                                    if continue_btn.clicked() {
                                        continue_world = true;
                                    }
                                    if !has_save {
                                        ui.small(
                                            RichText::new(
                                                "No saved learning yet — start a New World to create one.",
                                            )
                                            .color(dim),
                                        );
                                    }

                                    let settings_label = if self.menu_settings_open {
                                        "⚙  Settings  ▴"
                                    } else {
                                        "⚙  Settings  ▾"
                                    };
                                    if ui
                                        .add_sized(
                                            [360.0, 40.0],
                                            egui::Button::new(
                                                RichText::new(settings_label).size(17.0),
                                            ),
                                        )
                                        .clicked()
                                    {
                                        self.menu_settings_open = !self.menu_settings_open;
                                    }
                                    if ui
                                        .add_sized(
                                            [360.0, 40.0],
                                            egui::Button::new(
                                                RichText::new("🚪  Exit").size(17.0),
                                            ),
                                        )
                                        .clicked()
                                    {
                                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                                    }
                                });

                            if self.menu_settings_open {
                                ui.add_space(12.0);
                                self.draw_menu_settings(ui);
                            }

                            ui.add_space(16.0);
                            if self.sim.learning_loaded > 0 {
                                ui.label(
                                    RichText::new(format!(
                                        "Loaded learned brains for {} citizens from the previous run.",
                                        self.sim.learning_loaded
                                    ))
                                    .size(12.0)
                                    .color(green),
                                );
                            }
                            ui.label(
                                RichText::new(format!(
                                    "v{}  ·  About/Credits: Genesis 2D — Rust + egui · procedural solar system, neural evolution & emergent language.",
                                    env!("CARGO_PKG_VERSION")
                                ))
                                .size(12.0)
                                .color(dim),
                            );
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(
                                    "Open-ended artificial-life sandbox. Worlds are not saved; evolved minds carry over through learning checkpoints.",
                                )
                                .size(11.0)
                                .color(Color32::from_rgb(108, 122, 145)),
                            );
                            ui.add_space(12.0);
                        });
                    });
            });

        if start_new_world {
            self.launch_world(true);
        }
        if continue_world {
            self.launch_world(false);
        }
    }

    fn draw_menu_settings(&mut self, ui: &mut egui::Ui) {
        let dim = Color32::from_rgb(145, 158, 180);
        let before = self.menu_cfg.clone();
        egui::Frame::NONE
            .fill(Color32::from_rgb(14, 21, 34))
            .stroke(Stroke::new(1.0, Color32::from_rgb(52, 68, 92)))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.set_width(440.0);
                ui.label(
                    RichText::new("WORLD SETTINGS")
                        .size(11.0)
                        .strong()
                        .color(dim),
                );
                ui.add_space(4.0);
                ui.checkbox(&mut self.menu_cfg.day_night, "Day/night shadow cycle");
                ui.checkbox(&mut self.menu_cfg.signals, "Speech signals & vision cones");
                ui.checkbox(&mut self.menu_cfg.tribes, "Tribes, homes & buildings");
                ui.add_space(6.0);

                egui::Grid::new("menu_settings_grid")
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .show(ui, |ui| {
                        ui.label("Max citizens");
                        ui.add(egui::Slider::new(
                            &mut self.menu_cfg.max_citizens,
                            menu::MIN_CITIZENS..=menu::MAX_CITIZENS,
                        ));
                        ui.end_row();

                        ui.label("Initial speed");
                        ui.add(
                            egui::Slider::new(
                                &mut self.menu_cfg.initial_speed,
                                menu::MIN_SPEED..=menu::MAX_SPEED,
                            )
                            .logarithmic(true)
                            .show_value(false),
                        );
                        ui.end_row();

                        ui.label("World seed");
                        ui.horizontal(|ui| {
                            ui.add(egui::DragValue::new(&mut self.menu_cfg.seed).speed(1.0));
                            if ui
                                .small_button("🎲")
                                .on_hover_text("Randomize seed")
                                .clicked()
                            {
                                self.menu_cfg.seed = rand::random();
                            }
                        });
                        ui.end_row();
                    });

                ui.small(format!(
                    "≈ {:.0}× speed · {:.2} days/sec",
                    self.menu_cfg.initial_speed / 0.2,
                    self.menu_cfg.initial_speed
                ));
                ui.add_space(3.0);
                ui.small(
                    RichText::new(format!("Auto-saved · {}", MenuSettings::path().display()))
                        .color(Color32::from_rgb(108, 122, 145)),
                );
            });
        self.menu_cfg.normalize();
        if self.menu_cfg != before {
            self.persist_menu_settings();
        }
    }

    fn draw_building_inspector(
        &self,
        ui: &mut egui::Ui,
        t: &crate::sim::civilization::Tribe,
        b: &crate::sim::civilization::Building,
    ) {
        ui.heading(format!("{:?} #{}", b.kind, b.id));
        ui.label(format!("Settlement: {}", t.name));
        ui.label(format!("Footprint: {:.1} tiles", b.footprint_tiles));
        ui.label(format!("Position: ({:.1}, {:.1})", b.x, b.y));
        ui.label(format!("Residents: {}", b.residents));
        if b.construction_left > 0.0 {
            let progress = 1.0 - b.construction_left / b.construction_total.max(0.1);
            ui.add(
                egui::ProgressBar::new(progress.clamp(0.0, 1.0))
                    .text(format!("Under construction {:.0}%", progress * 100.0)),
            );
            ui.small(format!("Remaining: {:.1} days", b.construction_left));
        } else {
            ui.colored_label(Color32::from_rgb(120, 225, 155), "Complete");
        }
        ui.separator();
        ui.small("Click a citizen or animal to inspect it. Building interiors are the next layer.");
    }

    fn draw_being_inspector(&mut self, ui: &mut egui::Ui, snap: &BeingSnapshot) {
        let skin = Color32::from_rgb(snap.skin_tone[0], snap.skin_tone[1], snap.skin_tone[2]);
        ui.horizontal(|ui| {
            ui.colored_label(skin, "🧑");
            ui.heading(format!("{} (#{})", snap.name, snap.id));
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.follow_selected_being, "Follow");
            ui.small(format!(
                "{} | {} | {:?}",
                snap.personality.name(),
                snap.culture.name(),
                snap.emote
            ));
        });

        egui::Grid::new("being_info_grid")
            .num_columns(2)
            .spacing([10.0, 2.0])
            .show(ui, |ui| {
                ui.label("Gen / Lineage:");
                ui.monospace(format!("Gen {} (L#{})", snap.generation, snap.lineage_id));
                ui.end_row();

                ui.label("Village / Role:");
                let tribe_txt = match snap.tribe_id {
                    Some(tid) => format!("T#{} ({})", tid, snap.role.name()),
                    None => "Nomad".to_string(),
                };
                ui.monospace(format!(
                    "{}{}",
                    tribe_txt,
                    if snap.has_tool { " ⚒" } else { "" }
                ));
                ui.end_row();

                ui.label("Home / Carrying:");
                let home_txt = match snap.home_id {
                    Some(hid) => format!(
                        "Home #{}{}",
                        hid,
                        if snap.inside_home { " (In)" } else { "" }
                    ),
                    None => "No Home".to_string(),
                };
                ui.monospace(format!("{} | {:.1} mats", home_txt, snap.carried_mats));
                ui.end_row();

                ui.label("Wealth / Education:");
                ui.colored_label(
                    Color32::from_rgb(245, 205, 95),
                    format!(
                        "{:.1}g | {:.0}%{}",
                        snap.wealth,
                        snap.education_level * 100.0,
                        if snap.studying_at_school {
                            " 📖Studying"
                        } else {
                            ""
                        }
                    ),
                );
                ui.end_row();

                ui.label("Bag (F/W/O/G):");
                ui.monospace(format!(
                    "{:.1} / {:.1} / {:.1} / {:.1}",
                    snap.food_inv, snap.wood_inv, snap.ore_inv, snap.goods_inv
                ));
                ui.end_row();

                ui.label("Age / Fitness:");
                ui.monospace(format!(
                    "{:.1}d / {:.1} (Era {})",
                    snap.age_days, snap.fitness, snap.era as usize
                ));
                ui.end_row();

                ui.label("Health / Immunity:");
                if let Some(sid) = snap.infected_strain {
                    ui.colored_label(
                        Color32::from_rgb(255, 95, 170),
                        format!("SICK (Strain #{})", sid),
                    );
                } else {
                    ui.colored_label(
                        Color32::from_rgb(110, 225, 140),
                        format!(
                            "Healthy ({:.0}% / +{:.0}%)",
                            snap.immunity_gene * 100.0,
                            snap.recovered_immunity * 100.0
                        ),
                    );
                }
                ui.end_row();

                ui.label("Food / Hunt / Kids:");
                ui.monospace(format!(
                    "{:.1} / {} / {}",
                    snap.food_eaten, snap.prey_hunted, snap.offspring_count
                ));
                ui.end_row();

                ui.label("Plasticity / Memory:");
                ui.monospace(format!(
                    "{:.3} ({}u) | {:.0}%",
                    snap.brain.plasticity,
                    snap.brain.lifetime_updates,
                    snap.mem_food_str * 100.0
                ));
                ui.end_row();

                ui.label("Speech / Heard:");
                let sp_txt = if snap.speaking {
                    format!(
                        "{} ({})",
                        SYLLABLES[snap.spoken_word as usize],
                        snap.spoken_ctx.name()
                    )
                } else {
                    "Silent".to_string()
                };
                let hr_txt = match snap.heard_word {
                    Some(w) => format!("{} ({:+.2})", SYLLABLES[w as usize], snap.heard_meaning),
                    None => "-".to_string(),
                };
                ui.monospace(format!("{} | {}", sp_txt, hr_txt));
                ui.end_row();

                ui.label("Social need / Trust:");
                ui.monospace(format!(
                    "{:.0}% / {:.0}%",
                    snap.social_need * 100.0,
                    snap.heard_trust * 100.0
                ));
                ui.end_row();
            });

        if let Some(u) = snap.last_spoken {
            ui.small(format!(
                "Said: \"{}\" → {} [{}%]",
                u.surface_text(),
                u.meaning_text(),
                (u.comprehension * 100.0).round() as u32
            ));
        }
        if let Some(u) = snap.heard_utterance {
            ui.small(format!(
                "Heard: \"{}\" → {} [{}%]",
                u.surface_text(),
                u.meaning_text(),
                (u.comprehension * 100.0).round() as u32
            ));
        }

        let pct = (snap.energy / snap.max_energy).clamp(0.0, 1.0);
        ui.add(
            egui::ProgressBar::new(pct)
                .text(format!("Energy {:.0}/{:.0}", snap.energy, snap.max_energy)),
        );

        let known_list: Vec<&str> = Discovery::ALL
            .iter()
            .filter(|&&d| (snap.discoveries & (d as u16)) != 0)
            .map(|d| d.name())
            .collect();
        ui.small(format!(
            "Personal Discoveries ({}/14): {}",
            known_list.len(),
            if known_list.is_empty() {
                "None yet".to_string()
            } else {
                known_list.join(", ")
            }
        ));

        let mut top_words: Vec<(usize, CommContext, f32)> = (0..16)
            .map(|w| {
                let (c, v) = snap.lexicon.dominant_meaning(w);
                (w, c, v)
            })
            .collect();
        top_words.sort_by(|a, b| b.2.total_cmp(&a.2));
        ui.small(format!(
            "Lexicon: {}→{}({:.0}%), {}→{}({:.0}%), {}→{}({:.0}%)",
            SYLLABLES[top_words[0].0],
            top_words[0].1.name(),
            top_words[0].2 * 100.0,
            SYLLABLES[top_words[1].0],
            top_words[1].1.name(),
            top_words[1].2 * 100.0,
            SYLLABLES[top_words[2].0],
            top_words[2].1.name(),
            top_words[2].2 * 100.0,
        ));

        ui.add_space(3.0);
        ui.strong("Personal Life Chronicle:");
        for entry in snap.bio.iter().rev().take(4) {
            ui.small(entry);
        }

        ui.add_space(4.0);
        ui.heading("Live Neural Network (20->10)");
        ui.small(format!(
            "Hidden: {} | Links: {} | Complex: {:.1} | Spd:{:.2}x Rng:{:.0}",
            snap.brain.hidden_count(),
            snap.brain.active_connection_count(),
            snap.brain.complexity_score(),
            snap.speed_gene,
            snap.sensor_range
        ));
        draw_neural_graph(ui, &snap.brain);
        ui.small(format!(
            "Acts -> Turn:{:+.2} Mov:{:+.2} Eat:{:+.2} Build:{:+.2} Inv:{:+.2} | Hue:{:.2} Hair:{:?}",
            snap.last_outputs[0],
            snap.last_outputs[1],
            snap.last_outputs[2],
            snap.last_outputs[8],
            snap.last_outputs[9],
            snap.hue,
            snap.hair_color
        ));
    }

    fn draw_language_tab(&self, ui: &mut egui::Ui) {
        ui.heading("Emergent Lexicon (16 Syllables)");
        ui.label(format!(
            "Total Utterances: {}",
            self.sim.beings.language_tracker.total_utterances
        ));
        ui.label(format!(
            "Global Consensus: {:.1}% ({} established words)",
            self.sim.beings.language_tracker.consensus_score * 100.0,
            self.sim.beings.language_tracker.established_words
        ));
        ui.separator();

        egui::Grid::new("dict_grid")
            .num_columns(4)
            .spacing([8.0, 4.0])
            .striped(true)
            .show(ui, |ui| {
                ui.strong("Word");
                ui.strong("Meaning");
                ui.strong("Purity");
                ui.strong("Uses");
                ui.end_row();

                for entry in &self.sim.beings.dictionary {
                    ui.monospace(entry.syllable);
                    ui.colored_label(context_color(entry.dominant), entry.dominant.name());
                    ui.monospace(format!("{:.0}%", entry.purity * 100.0));
                    ui.monospace(format!("{}", entry.total_uses));
                    ui.end_row();
                }
            });
    }

    fn draw_civilization_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Villages, Cultures & Governments");
        if self.sim.civ.tribes.is_empty() {
            ui.small(
                "No villages founded yet. Groups of 8+ humanoids form settlements organically.",
            );
            return;
        }

        let mut clicked_tid = self.selected_tribe_id;
        for t in &self.sim.civ.tribes {
            let col = Color32::from_rgb(t.color[0], t.color[1], t.color[2]);
            let selected = clicked_tid == Some(t.id);
            let label = format!(
                "{} ({}) | Pop {} | E{}{}",
                t.name,
                t.culture.name(),
                t.member_count,
                t.era as usize,
                if t.has_launchpad { " 🚀" } else { "" }
            );
            ui.horizontal(|ui| {
                ui.colored_label(col, "■");
                if ui.selectable_label(selected, label).clicked() {
                    clicked_tid = Some(t.id);
                    self.earth_center = Vec2::new(t.center_x, t.center_y);
                    self.earth_zoom = self.earth_zoom.max(10.0);
                    self.follow_selected_being = false;
                }
            });
        }
        self.selected_tribe_id = clicked_tid.or_else(|| self.sim.civ.tribes.first().map(|t| t.id));

        if let Some(tid) = self.selected_tribe_id {
            if let Some(t) = self.sim.civ.tribes.iter().find(|tr| tr.id == tid) {
                ui.separator();
                let col = Color32::from_rgb(t.color[0], t.color[1], t.color[2]);
                ui.horizontal(|ui| {
                    ui.colored_label(col, "🏛");
                    ui.heading(format!("{} ({})", t.name, t.culture.name()));
                });

                egui::Grid::new("tribe_grid")
                    .num_columns(2)
                    .spacing([10.0, 3.0])
                    .show(ui, |ui| {
                        ui.label("Era:");
                        ui.monospace(t.era.name());
                        ui.end_row();

                        ui.label("Founded / Pop:");
                        ui.monospace(format!(
                            "Yr {:.1} / {} citizens",
                            t.founded_year, t.member_count
                        ));
                        ui.end_row();

                        ui.label("Government:");
                        ui.monospace(t.gov_type.name());
                        ui.end_row();

                        ui.label("Active Policy:");
                        ui.colored_label(Color32::from_rgb(130, 220, 255), t.policy.name());
                        ui.end_row();

                        ui.label("Leader / Approval:");
                        let lid = t
                            .leader_id
                            .map(|id| format!("#{}", id))
                            .unwrap_or("-".into());
                        ui.monospace(format!("{} ({:.0}%)", lid, t.approval * 100.0));
                        ui.end_row();

                        ui.label("Tax / Next Vote:");
                        ui.monospace(format!(
                            "{:.0}% / {:.0}d",
                            t.tax_rate * 100.0,
                            t.election_timer_days
                        ));
                        ui.end_row();

                        ui.label("Food / Mats:");
                        ui.monospace(format!("{:.0} / {:.0}", t.food_stock, t.materials));
                        ui.end_row();

                        ui.label("Wood / Ore / Goods:");
                        ui.colored_label(
                            Color32::from_rgb(245, 200, 95),
                            format!(
                                "{:.0} / {:.0} / {:.0}",
                                t.wood_stock, t.ore_stock, t.goods_stock
                            ),
                        );
                        ui.end_row();

                        ui.label("Homes / Tools:");
                        let homes = t.buildings.iter().filter(|b| b.kind.is_home()).count();
                        ui.monospace(format!("{} homes | {} tools", homes, t.tools_crafted));
                        ui.end_row();
                    });

                let known_names: Vec<&str> = Discovery::ALL
                    .iter()
                    .filter(|&&d| (t.known_discoveries & (d as u16)) != 0)
                    .map(|d| d.name())
                    .collect();
                ui.small(format!(
                    "Active Tech ({}/14, Archived: {}/14): {}",
                    known_names.len(),
                    t.archived_discoveries.count_ones(),
                    if known_names.is_empty() {
                        "None".to_string()
                    } else {
                        known_names.join(", ")
                    }
                ));

                ui.small(format!(
                    "Buildings: Total:{} (Farms:{} Clinics:{} Schools:{} Work:{} Mkt:{} Labs:{}{})",
                    t.buildings.len(),
                    t.farms,
                    t.clinics,
                    t.schools,
                    t.workshops,
                    t.markets,
                    t.labs,
                    if t.has_launchpad { " 🚀Pad" } else { "" }
                ));

                if let Some(el) = &t.last_election {
                    ui.add_space(4.0);
                    ui.label(format!(
                        "Last Election (Yr {:.1}, {} votes):",
                        el.year, el.turnout
                    ));
                    ui.small(format!(
                        "Winner: #{} ({}) | Prov:{} Schol:{} Prot:{}",
                        el.winner_id,
                        el.winner_archetype,
                        el.votes_provider,
                        el.votes_scholar,
                        el.votes_protector
                    ));
                }
            }
        }

        if !self.sim.civ.relations.is_empty() || !self.sim.civ.social_log.is_empty() {
            ui.add_space(6.0);
            ui.heading("Diplomacy, War & Language");
            ui.separator();
            let stats = self.sim.civ.social_stats;
            ui.small(format!(
                "Utterances {} | understood {} | wars {} | truces {} | gifts {} | teachings {} | wills {} | raids {} | negotiated {} | pending {}",
                stats.utterances, stats.understood, stats.wars, stats.peaces,
                stats.gifts, stats.teachings, stats.wills, stats.raids,
                stats.negotiations, self.sim.civ.pending_offers.len()
            ));
            ui.small(format!(
                "Shared vocabulary across neighbours: {:.0}%",
                stats.shared_terms * 100.0
            ));
            for r in self.sim.civ.relations.iter().take(8) {
                let a = self
                    .sim
                    .civ
                    .tribes
                    .iter()
                    .find(|t| t.id == r.a)
                    .map(|t| t.name.as_str())
                    .unwrap_or("?");
                let b = self
                    .sim
                    .civ
                    .tribes
                    .iter()
                    .find(|t| t.id == r.b)
                    .map(|t| t.name.as_str())
                    .unwrap_or("?");
                ui.small(format!(
                    "{} ↔ {} | trust {:.0}% | {} | wars {}",
                    a,
                    b,
                    r.trust * 100.0,
                    if r.at_war {
                        "AT WAR"
                    } else if r.truce_days > 0.0 {
                        "truce"
                    } else {
                        "peace"
                    },
                    r.wars
                ));
            }
            if let Some(t) = self
                .selected_tribe_id
                .and_then(|id| self.sim.civ.tribes.iter().find(|t| t.id == id))
            {
                ui.small(format!(
                    "Dialect sample: food='{}' water='{}' war='{}' peace='{}' will='{}'",
                    t.language.surface(crate::sim::social::concept_term(
                        crate::sim::social::Concept::Food
                    )),
                    t.language.surface(crate::sim::social::concept_term(
                        crate::sim::social::Concept::Water
                    )),
                    t.language.surface(crate::sim::social::act_term(
                        crate::sim::social::SpeechAct::DeclareWar
                    )),
                    t.language.surface(crate::sim::social::act_term(
                        crate::sim::social::SpeechAct::ProposePeace
                    )),
                    t.language.surface(crate::sim::social::act_term(
                        crate::sim::social::SpeechAct::Will
                    )),
                ));
            }
            for line in self.sim.civ.social_log.iter().rev().take(8) {
                ui.small(line);
            }
        }

        if !self.sim.civ.caravans.is_empty() || !self.sim.civ.trade_log.is_empty() {
            ui.add_space(6.0);
            ui.heading(format!(
                "Economy & Trade Caravans ({} active)",
                self.sim.civ.caravans.len()
            ));
            ui.separator();
            for c in self.sim.civ.caravans.iter().take(4) {
                ui.small(format!(
                    "🚚 #{} {} -> {}: {:.0} {}",
                    c.id,
                    c.from_name,
                    c.to_name,
                    c.amount,
                    c.cargo.name()
                ));
            }
            for line in self.sim.civ.trade_log.iter().rev().take(6) {
                ui.small(line);
            }
        }

        if !self.sim.civ.civ_log.is_empty() {
            ui.add_space(6.0);
            ui.heading("Civilization Chronicle");
            ui.separator();
            for line in self.sim.civ.civ_log.iter().rev().take(10) {
                ui.small(line);
            }
        }
    }

    fn draw_events_tab(&self, ui: &mut egui::Ui) {
        ui.heading("Active Natural Disasters");
        if self.sim.hazards.disasters.is_empty() {
            ui.small("No active disasters right now.");
        } else {
            for d in &self.sim.hazards.disasters {
                let c = d.kind.color();
                ui.colored_label(
                    Color32::from_rgb(c[0], c[1], c[2]),
                    format!(
                        "• {} at ({:.0},{:.0}) — {:.0}d left",
                        d.kind.name(),
                        d.x,
                        d.y,
                        d.remaining_days
                    ),
                );
            }
        }

        ui.add_space(6.0);
        ui.heading("Pathogen Strains");
        if self.sim.hazards.strains.is_empty() {
            ui.small("No pathogens have emerged yet.");
        } else {
            for s in &self.sim.hazards.strains {
                ui.label(format!(
                    "🦠 {} | Active: {} | Total: {} | Vir:{:.2} Ant:{:.2}",
                    s.name, s.active_cases, s.total_cases, s.virulence, s.antigen
                ));
            }
        }

        ui.add_space(6.0);
        ui.heading("World Chronicle");
        ui.separator();
        if self.sim.hazards.event_log.is_empty() {
            ui.small("No major events logged yet.");
        } else {
            for ev in self.sim.hazards.event_log.iter().rev() {
                ui.small(format!("[Yr {:.1}] {}", ev.year, ev.message));
            }
        }
    }

    fn draw_space_summary(&self, ui: &mut egui::Ui) {
        ui.heading("Interplanetary Space Program");
        ui.label(format!(
            "Launches: {} | Colonies: {} | Off-World Pop: {}",
            self.sim.space.total_launches,
            self.sim.space.colonies.len(),
            self.sim.space.total_space_population()
        ));

        ui.add_space(4.0);
        ui.strong("Active Spaceflights:");
        if self.sim.space.ships_in_transit.is_empty() {
            ui.small("No ships in transit. Wait for Rocketry discovery + Launchpad!");
        } else {
            for ship in &self.sim.space.ships_in_transit {
                let target_name = self.sim.solar.bodies[ship.target_body_idx].name;
                ui.colored_label(
                    Color32::from_rgb(ship.color[0], ship.color[1], ship.color[2]),
                    format!(
                        "🚀 {} (#{}, {}) -> {} ({:.0}% | {} crew)",
                        ship.name,
                        ship.id,
                        ship.kind.name(),
                        target_name,
                        ship.progress * 100.0,
                        ship.colonists
                    ),
                );
            }
        }

        ui.add_space(6.0);
        ui.strong("All Solar Colonies:");
        if self.sim.space.colonies.is_empty() {
            ui.small("None yet.");
        } else {
            for c in &self.sim.space.colonies {
                let bname = self.sim.solar.bodies[c.body_idx].name;
                ui.label(format!(
                    "🪐 {} on {} | Pop {:.0} | Domes: {} | Terra: {:.0}%",
                    c.name,
                    bname,
                    c.population,
                    c.domes,
                    c.terraforming * 100.0
                ));
            }
        }

        if !self.sim.space.space_log.is_empty() {
            ui.add_space(6.0);
            ui.strong("Space Chronicle:");
            for line in self.sim.space.space_log.iter().rev().take(10) {
                ui.small(line);
            }
        }
    }

    fn draw_history_chart(&self, ui: &mut egui::Ui) {
        let size = Vec2::new(ui.available_width(), 96.0);
        let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, Color32::from_rgb(16, 20, 30));
        painter.rect_stroke(
            rect,
            4.0,
            Stroke::new(1.0, Color32::from_rgb(45, 55, 75)),
            egui::StrokeKind::Inside,
        );

        let n = self.sim.history.len();
        if n < 2 {
            return;
        }

        let max_pop = self
            .sim
            .history
            .iter()
            .map(|s| s.herbivores.max(s.predators).max(s.beings))
            .max()
            .unwrap_or(100)
            .max(50) as f32;
        let max_comp = self
            .sim
            .history
            .iter()
            .map(|s| s.avg_complexity)
            .fold(12.0_f32, f32::max);
        let max_bio = self
            .sim
            .history
            .iter()
            .map(|s| s.biomass)
            .fold(100.0_f32, f32::max);

        let to_pos = |i: usize, norm_y: f32| -> Pos2 {
            let x = rect.left() + 4.0 + (i as f32 / (n - 1) as f32) * (rect.width() - 8.0);
            let y = rect.bottom() - 6.0 - norm_y.clamp(0.0, 1.0) * (rect.height() - 12.0);
            Pos2::new(x, y)
        };

        let bio_pts: Vec<Pos2> = self
            .sim
            .history
            .iter()
            .enumerate()
            .map(|(i, s)| to_pos(i, s.biomass / max_bio))
            .collect();
        let h_pts: Vec<Pos2> = self
            .sim
            .history
            .iter()
            .enumerate()
            .map(|(i, s)| to_pos(i, s.herbivores as f32 / max_pop))
            .collect();
        let p_pts: Vec<Pos2> = self
            .sim
            .history
            .iter()
            .enumerate()
            .map(|(i, s)| to_pos(i, s.predators as f32 / max_pop))
            .collect();
        let b_pts: Vec<Pos2> = self
            .sim
            .history
            .iter()
            .enumerate()
            .map(|(i, s)| to_pos(i, s.beings as f32 / max_pop))
            .collect();
        let inf_pts: Vec<Pos2> = self
            .sim
            .history
            .iter()
            .enumerate()
            .map(|(i, s)| to_pos(i, s.infected as f32 / max_pop))
            .collect();
        let c_pts: Vec<Pos2> = self
            .sim
            .history
            .iter()
            .enumerate()
            .map(|(i, s)| to_pos(i, s.avg_complexity / max_comp))
            .collect();

        painter.add(egui::Shape::line(
            bio_pts,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(100, 210, 110, 110)),
        ));
        painter.add(egui::Shape::line(
            h_pts,
            Stroke::new(1.2, Color32::from_rgba_unmultiplied(80, 235, 220, 150)),
        ));
        painter.add(egui::Shape::line(
            p_pts,
            Stroke::new(1.2, Color32::from_rgba_unmultiplied(255, 105, 80, 150)),
        ));
        painter.add(egui::Shape::line(
            inf_pts,
            Stroke::new(1.4, Color32::from_rgb(255, 95, 180)),
        ));
        painter.add(egui::Shape::line(
            c_pts,
            Stroke::new(1.6, Color32::from_rgb(195, 135, 255)),
        ));
        painter.add(egui::Shape::line(
            b_pts,
            Stroke::new(2.0, Color32::from_rgb(255, 210, 75)),
        ));
    }

    fn render_solar_system(&mut self, ui: &mut egui::Ui, rect: Rect, response: &egui::Response) {
        if self.follow_earth {
            self.solar_center = self.sim.solar.earth_pos();
        }
        if response.dragged() {
            self.follow_earth = false;
            let delta = response.drag_delta();
            self.solar_center.x -= (delta.x as f64) / self.solar_zoom;
            self.solar_center.y -= (delta.y as f64) / self.solar_zoom;
        }
        if response.hovered() {
            let scroll = ui.ctx().input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let factor = (1.0 + scroll as f64 * 0.0025).clamp(0.75, 1.35);
                self.solar_zoom = (self.solar_zoom * factor).clamp(30.0, 1200.0);
                let earth_pos = self.sim.solar.earth_pos();
                if self.solar_zoom > 850.0 && (self.solar_center - earth_pos).length() < 0.45 {
                    self.enter_earth_surface();
                    return;
                }
            }
        }

        let painter = ui.painter_at(rect);
        let center_screen = rect.center();
        for &(sx, sy, r, alpha) in &self.stars {
            let p = Pos2::new(
                rect.left() + sx * rect.width(),
                rect.top() + sy * rect.height(),
            );
            let tw = ((self.anim_time * 2.0 + sx * 20.0).sin() * 35.0) as i32;
            let a = (alpha as i32 + tw).clamp(40, 255) as u8;
            painter.circle_filled(p, r, Color32::from_rgba_unmultiplied(220, 232, 255, a));
        }

        let world_to_screen = |w: DVec2| -> Pos2 {
            let rel = (w - self.solar_center) * self.solar_zoom;
            Pos2::new(
                center_screen.x + rel.x as f32,
                center_screen.y + rel.y as f32,
            )
        };

        for body in &self.sim.solar.bodies {
            if body.orbit_radius <= 0.0 {
                continue;
            }
            let parent_pos = match body.parent_id {
                Some(pid) => self.sim.solar.bodies[pid].pos,
                None => DVec2::ZERO,
            };
            let p_screen = world_to_screen(parent_pos);
            let r_px = (body.orbit_radius * self.solar_zoom) as f32;
            let ring_col = if body.name == "Earth" {
                Color32::from_rgba_unmultiplied(80, 170, 255, 75)
            } else {
                Color32::from_rgba_unmultiplied(130, 145, 180, 38)
            };
            painter.circle_stroke(p_screen, r_px, Stroke::new(1.0, ring_col));
        }

        for ast in &self.sim.solar.asteroids {
            let pos = DVec2::new(ast.angle.cos(), ast.angle.sin()) * ast.orbit_radius;
            let sp = world_to_screen(pos);
            if rect.contains(sp) {
                painter.rect_filled(
                    Rect::from_center_size(sp, Vec2::splat(ast.size * 1.4)),
                    0.0,
                    Color32::from_rgba_unmultiplied(155, 148, 138, 170),
                );
            }
        }

        let atlas = self.atlas.as_ref();
        let mut clicked_body = None;
        let click_pos = if response.clicked() {
            response.interact_pointer_pos()
        } else {
            None
        };

        for (i, body) in self.sim.solar.bodies.iter().enumerate() {
            let sp = world_to_screen(body.pos);
            let radius_px = ((body.visual_radius * self.solar_zoom) as f32).max(
                if body.kind == BodyKind::Moon {
                    4.5
                } else {
                    7.0
                },
            );

            if body.kind == BodyKind::Star {
                painter.circle_filled(
                    sp,
                    radius_px * 1.9,
                    Color32::from_rgba_unmultiplied(255, 190, 60, 25),
                );
                painter.circle_filled(
                    sp,
                    radius_px * 1.35,
                    Color32::from_rgba_unmultiplied(255, 210, 80, 65),
                );
            }

            if let Some(at) = atlas {
                // Draw back half of Saturn's pixel rings
                if body.has_rings {
                    painter.circle_stroke(
                        sp,
                        radius_px * 1.75,
                        Stroke::new(
                            (radius_px * 0.22).max(1.8),
                            Color32::from_rgba_unmultiplied(218, 198, 150, 145),
                        ),
                    );
                    painter.circle_stroke(
                        sp,
                        radius_px * 1.42,
                        Stroke::new(
                            (radius_px * 0.14).max(1.2),
                            Color32::from_rgba_unmultiplied(185, 165, 125, 125),
                        ),
                    );
                }
                let p_sz = Vec2::splat(radius_px * 2.35);
                painter.image(
                    at.planets[i].id(),
                    Rect::from_center_size(sp, p_sz),
                    UV_NORMAL,
                    Color32::WHITE,
                );

                // Live Mars Terraforming pixel-art ocean & vegetation overlay!
                if body.name == "Mars" {
                    let terra = self.sim.space.mars_terraforming();
                    if terra > 0.04 {
                        let a = (terra.min(1.0) * 230.0) as u8;
                        painter.image(
                            at.mars_terra_overlay.id(),
                            Rect::from_center_size(sp, p_sz),
                            UV_NORMAL,
                            Color32::from_rgba_unmultiplied(255, 255, 255, a),
                        );
                    }
                }
            } else {
                painter.circle_filled(
                    sp,
                    radius_px,
                    Color32::from_rgb(body.color[0], body.color[1], body.color[2]),
                );
            }

            let body_col_count = self
                .sim
                .space
                .colonies
                .iter()
                .filter(|c| c.body_idx == i)
                .count();
            if body_col_count > 0 {
                painter.circle_stroke(
                    sp,
                    radius_px + 3.5,
                    Stroke::new(1.5, Color32::from_rgb(100, 245, 185)),
                );
                for k in 0..body_col_count.min(6) {
                    let a = (k as f32 / body_col_count.min(6) as f32) * std::f32::consts::TAU
                        + self.anim_time * 0.6;
                    let dp = sp + Vec2::new(a.cos(), a.sin()) * (radius_px + 6.0);
                    painter.rect_filled(
                        Rect::from_center_size(dp, Vec2::splat(4.0)),
                        0.0,
                        Color32::from_rgb(130, 250, 200),
                    );
                }
            }

            if self.selected_body_idx == Some(i) {
                painter.circle_stroke(
                    sp,
                    radius_px + 7.0,
                    Stroke::new(1.5, Color32::from_rgb(120, 230, 255)),
                );
            }
            if body.kind != BodyKind::Moon || self.solar_zoom > 180.0 || body_col_count > 0 {
                let lbl = if body_col_count > 0 {
                    format!("{} [{} Col]", body.name, body_col_count)
                } else {
                    body.name.to_string()
                };
                painter.text(
                    sp + Vec2::new(0.0, radius_px + 10.0),
                    egui::Align2::CENTER_TOP,
                    lbl,
                    egui::FontId::proportional(12.0),
                    Color32::from_gray(225),
                );
            }
            if let Some(cp) = click_pos {
                if cp.distance(sp) <= (radius_px + 10.0) {
                    clicked_body = Some(i);
                }
            }
        }

        // Pixel-art Spacecrafts flying between worlds
        for ship in &self.sim.space.ships_in_transit {
            let sp = world_to_screen(ship.pos);
            let tp = world_to_screen(self.sim.solar.bodies[ship.target_body_idx].pos);
            painter.line_segment(
                [sp, tp],
                Stroke::new(
                    1.0,
                    Color32::from_rgba_unmultiplied(
                        ship.color[0],
                        ship.color[1],
                        ship.color[2],
                        70,
                    ),
                ),
            );
            if let Some(at) = atlas {
                painter.image(
                    at.rockets[1].id(),
                    Rect::from_center_size(sp, Vec2::new(12.0, 18.0)),
                    UV_NORMAL,
                    Color32::WHITE,
                );
            }
            painter.text(
                sp + Vec2::new(8.0, -8.0),
                egui::Align2::LEFT_BOTTOM,
                format!("🚀 {} ({:.0}%)", ship.name, ship.progress * 100.0),
                egui::FontId::proportional(10.0),
                Color32::from_rgb(255, 230, 140),
            );
        }

        if let Some(idx) = clicked_body {
            if self.selected_body_idx == Some(idx) {
                match self.sim.solar.bodies[idx].name {
                    "Earth" => {
                        self.enter_earth_surface();
                        return;
                    }
                    "Moon" => {
                        self.enter_moon_surface();
                        return;
                    }
                    "Mars" => {
                        self.enter_mars_surface();
                        return;
                    }
                    _ => {}
                }
            }
            self.selected_body_idx = Some(idx);
        }
    }

    fn render_earth_surface(&mut self, ui: &mut egui::Ui, rect: Rect, response: &egui::Response) {
        if response.dragged() {
            self.follow_selected_being = false;
            let delta = response.drag_delta();
            self.earth_center.x =
                (self.earth_center.x - delta.x / self.earth_zoom).rem_euclid(GRID_W as f32);
            self.earth_center.y =
                (self.earth_center.y - delta.y / self.earth_zoom).clamp(0.0, GRID_H as f32);
        }

        if response.hovered() {
            let scroll = ui.ctx().input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let factor = (1.0 + scroll * 0.0025).clamp(0.75, 1.35);
                self.earth_zoom *= factor;
                if self.earth_zoom < 0.55 {
                    self.enter_solar_system();
                    return;
                }
                self.earth_zoom = self.earth_zoom.clamp(0.55, 48.0);
            }
        }

        let painter = ui.painter_at(rect);
        let center_screen = rect.center();
        let map_w_px = GRID_W as f32 * self.earth_zoom;
        let map_h_px = GRID_H as f32 * self.earth_zoom;
        let top_left = Pos2::new(
            center_screen.x - self.earth_center.x * self.earth_zoom,
            center_screen.y - self.earth_center.y * self.earth_zoom,
        );
        let map_rect = Rect::from_min_size(top_left, Vec2::new(map_w_px, map_h_px));

        if let Some(tex) = &self.earth_texture {
            painter.image(tex.id(), map_rect, UV_NORMAL, Color32::WHITE);
        }
        painter.rect_stroke(
            map_rect,
            0.0,
            Stroke::new(1.0, Color32::from_rgb(70, 115, 165)),
            egui::StrokeKind::Outside,
        );

        if let Some(at) = &self.atlas {
            draw_trees(
                &painter,
                at,
                &self.sim.planet,
                map_rect,
                rect,
                self.earth_zoom,
            );
            draw_disasters(&painter, &self.sim.hazards, map_rect, self.earth_zoom);
            if self.show_tribes {
                draw_villages_and_buildings(
                    &painter,
                    at,
                    &self.sim.civ,
                    self.selected_tribe_id,
                    map_rect,
                    rect,
                    self.earth_zoom,
                    self.anim_time,
                );
            }
        }

        if response.clicked() {
            if let Some(cp) = response.interact_pointer_pos() {
                let wx = ((cp.x - map_rect.left()) / self.earth_zoom).rem_euclid(GRID_W as f32);
                let wy =
                    ((cp.y - map_rect.top()) / self.earth_zoom).clamp(0.0, (GRID_H - 1) as f32);
                let tx = (wx.floor() as usize).min(GRID_W - 1);
                let ty = (wy.floor() as usize).min(GRID_H - 1);
                self.selected_tile = Some((tx, ty));

                let pick_radius = (16.0 / self.earth_zoom).clamp(1.4, 8.0);
                self.selected_building_id = None;
                let mut picked_building: Option<(u32, u32, f32)> = None;
                for t in &self.sim.civ.tribes {
                    for b in &t.buildings {
                        let dx = SpatialGrid::wrapped_dx(wx, b.x);
                        let dy = wy - b.y;
                        let d2 = dx * dx + dy * dy;
                        let reach = pick_radius + b.footprint_tiles * 0.6;
                        if d2 <= reach * reach
                            && picked_building.map(|(_, _, bd)| d2 < bd).unwrap_or(true)
                        {
                            picked_building = Some((t.id, b.id, d2));
                        }
                    }
                }
                if let Some(b_idx) = self.sim.beings.find_closest_at(wx, wy, pick_radius) {
                    self.selected_being_id = Some(self.sim.beings.ids[b_idx]);
                    self.selected_fauna_id = None;
                    self.inspector_tab = InspectorTab::Entity;
                } else if let Some((tid, bid, _)) = picked_building {
                    self.selected_tribe_id = Some(tid);
                    self.selected_building_id = Some(bid);
                    self.selected_being_id = None;
                    self.selected_fauna_id = None;
                    self.follow_selected_being = false;
                    self.inspector_tab = InspectorTab::Entity;
                } else if let Some(tid) = self.sim.civ.find_tribe_at(wx, wy) {
                    self.selected_tribe_id = Some(tid);
                    self.selected_being_id = None;
                    self.selected_fauna_id = None;
                    self.follow_selected_being = false;
                    self.inspector_tab = InspectorTab::Civilization;
                } else if let Some(f_idx) = self.sim.fauna.find_closest_at(wx, wy, pick_radius) {
                    self.selected_fauna_id = Some(self.sim.fauna.ids[f_idx]);
                    self.selected_being_id = None;
                    self.follow_selected_being = false;
                    self.inspector_tab = InspectorTab::Entity;
                } else {
                    self.selected_being_id = None;
                    self.selected_fauna_id = None;
                    self.follow_selected_being = false;
                }
            }
        }

        if let Some(at) = &self.atlas {
            draw_wildlife(
                &painter,
                at,
                &self.sim.fauna,
                self.selected_fauna_id,
                map_rect,
                rect,
                self.earth_zoom,
                self.anim_time,
            );
            draw_caravans(&painter, at, &self.sim.civ, map_rect, rect, self.earth_zoom);
            draw_humanoids(
                &painter,
                at,
                &self.sim.beings,
                self.selected_being_id,
                self.show_signals_and_vision,
                map_rect,
                rect,
                self.earth_zoom,
            );
            draw_earth_liftoffs(
                &painter,
                at,
                &self.sim.space,
                map_rect,
                self.earth_zoom,
                self.anim_time,
            );
            draw_weather_overlay(
                &painter,
                &self.sim.weather,
                &self.sim.planet,
                map_rect,
                rect,
                self.earth_zoom,
                self.anim_time,
            );
        }
    }

    fn render_offworld_surface(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        response: &egui::Response,
        is_mars: bool,
    ) {
        if response.dragged() {
            let delta = response.drag_delta();
            self.offworld_center.x = (self.offworld_center.x - delta.x / self.offworld_zoom)
                .rem_euclid(OFFWORLD_W as f32);
            self.offworld_center.y = (self.offworld_center.y - delta.y / self.offworld_zoom)
                .clamp(0.0, OFFWORLD_H as f32);
        }

        if response.hovered() {
            let scroll = ui.ctx().input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let factor = (1.0 + scroll * 0.0025).clamp(0.75, 1.35);
                self.offworld_zoom *= factor;
                if self.offworld_zoom < 1.2 {
                    self.enter_solar_system();
                    return;
                }
                self.offworld_zoom = self.offworld_zoom.clamp(1.2, 40.0);
            }
        }

        let painter = ui.painter_at(rect);
        let center_screen = rect.center();
        let map_w_px = OFFWORLD_W as f32 * self.offworld_zoom;
        let map_h_px = OFFWORLD_H as f32 * self.offworld_zoom;
        let top_left = Pos2::new(
            center_screen.x - self.offworld_center.x * self.offworld_zoom,
            center_screen.y - self.offworld_center.y * self.offworld_zoom,
        );
        let map_rect = Rect::from_min_size(top_left, Vec2::new(map_w_px, map_h_px));

        let tex_opt = if is_mars {
            &self.mars_texture
        } else {
            &self.moon_texture
        };
        if let Some(tex) = tex_opt {
            painter.image(tex.id(), map_rect, UV_NORMAL, Color32::WHITE);
        }
        let border_col = if is_mars {
            Color32::from_rgb(205, 105, 65)
        } else {
            Color32::from_rgb(160, 170, 190)
        };
        painter.rect_stroke(
            map_rect,
            0.0,
            Stroke::new(1.2, border_col),
            egui::StrokeKind::Outside,
        );

        if let Some(at) = &self.atlas {
            draw_offworld_surface(
                &painter,
                at,
                &self.sim.space,
                is_mars,
                map_rect,
                rect,
                self.offworld_zoom,
            );
        }
    }
}

fn draw_neural_graph(ui: &mut egui::Ui, brain: &NeuralBrain) {
    let size = Vec2::new(ui.available_width(), 300.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 5.0, Color32::from_rgb(12, 16, 24));
    painter.rect_stroke(
        rect,
        5.0,
        Stroke::new(1.0, Color32::from_rgb(50, 62, 85)),
        egui::StrokeKind::Inside,
    );

    let x_left = rect.left() + 58.0;
    let x_right = rect.right() - 62.0;
    let inner_w = (x_right - x_left).max(40.0);

    let mut node_pos = vec![Pos2::ZERO; brain.nodes.len()];
    let mut hidden_indices: Vec<usize> = Vec::new();
    for (i, node) in brain.nodes.iter().enumerate() {
        match node.kind {
            NodeKind::Input => {
                let t = (i as f32 + 0.5) / NUM_INPUTS as f32;
                node_pos[i] = Pos2::new(x_left, rect.top() + 8.0 + t * (rect.height() - 16.0));
            }
            NodeKind::Output => {
                let out_i = i - NUM_INPUTS;
                let t = (out_i as f32 + 0.5) / NUM_OUTPUTS as f32;
                node_pos[i] = Pos2::new(x_right, rect.top() + 16.0 + t * (rect.height() - 32.0));
            }
            NodeKind::Hidden => hidden_indices.push(i),
        }
    }

    let h_total = hidden_indices.len().max(1);
    for (k, &idx) in hidden_indices.iter().enumerate() {
        let layer = brain.nodes[idx].layer.clamp(0.12, 0.88);
        let x = x_left + layer * inner_w;
        let t = (k as f32 + 0.5) / h_total as f32;
        node_pos[idx] = Pos2::new(x, rect.top() + 18.0 + t * (rect.height() - 36.0));
    }

    for c in &brain.connections {
        if !c.enabled {
            continue;
        }
        let p1 = node_pos[c.from as usize];
        let p2 = node_pos[c.to as usize];
        let mag = (c.weight.abs() / 2.5).clamp(0.15, 1.0);
        let alpha = (40.0 + mag * 185.0) as u8;
        let col = if c.weight >= 0.0 {
            Color32::from_rgba_unmultiplied(70, 230, 175, alpha)
        } else {
            Color32::from_rgba_unmultiplied(245, 95, 95, alpha)
        };
        painter.line_segment([p1, p2], Stroke::new(0.7 + mag * 1.4, col));
    }

    for (i, node) in brain.nodes.iter().enumerate() {
        let p = node_pos[i];
        let a = brain.act.get(i).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
        let fill = if a >= 0.0 {
            Color32::from_rgb(55, (90.0 + a * 160.0) as u8, 120)
        } else {
            Color32::from_rgb((90.0 + (-a) * 160.0) as u8, 60, 70)
        };
        let r = match node.kind {
            NodeKind::Hidden => 4.8,
            _ => 4.0,
        };
        painter.circle_filled(p, r, fill);
        painter.circle_stroke(p, r, Stroke::new(1.0, Color32::from_gray(220)));

        match node.kind {
            NodeKind::Input => {
                painter.text(
                    p - Vec2::new(6.0, 0.0),
                    egui::Align2::RIGHT_CENTER,
                    INPUT_LABELS[i],
                    egui::FontId::proportional(8.8),
                    Color32::from_gray(195),
                );
            }
            NodeKind::Output => {
                painter.text(
                    p + Vec2::new(6.0, 0.0),
                    egui::Align2::LEFT_CENTER,
                    OUTPUT_LABELS[i - NUM_INPUTS],
                    egui::FontId::proportional(8.8),
                    Color32::from_gray(215),
                );
            }
            NodeKind::Hidden => {}
        }
    }
}
