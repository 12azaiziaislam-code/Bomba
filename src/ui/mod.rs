mod menu;
pub mod pixel_sprites;
pub mod render_world;

use crate::sim::beings::BeingSnapshot;
use crate::sim::brain::{
    Discovery, NeuralBrain, NodeKind, INPUT_LABELS, NUM_INPUTS, NUM_OUTPUTS, OUTPUT_LABELS,
};
use crate::sim::fauna::{SpatialGrid, Species};
use crate::sim::hazards::DisasterKind;
use crate::sim::planet::{
    MapOverlay, GRID_H, GRID_W, TEX_H, TEX_W,
};
use crate::sim::planetary_map::{
    PLANETARY_H, PLANETARY_TEX_H, PLANETARY_TEX_W, PLANETARY_W,
};
use crate::sim::solar_system::BodyKind;
use crate::sim::tech::TechId;
use crate::sim::world_map::{ZoomTier, MAX_DEEP_ZOOM};
use crate::sim::Simulation;
use eframe::egui::{
    self, Color32, ColorImage, Pos2, Rect, RichText, Stroke, TextureHandle, TextureOptions, Vec2,
};
use glam::DVec2;
use menu::MenuSettings;
use pixel_sprites::SpriteAtlas;
use rand::Rng;
use render_world::{
    context_color, draw_building_interiors, draw_caravans, draw_disasters, draw_earth_liftoffs,
    draw_humanoids, draw_infiltration_agents, draw_offworld_surface, draw_public_life, draw_trees,
    draw_villages_and_buildings, draw_weather_overlay, draw_wildlife,
};

const UV_NORMAL: Rect = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    SolarSystem,
    EarthSurface,
    BodySurface,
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

fn world_checkpoint_path() -> std::path::PathBuf {
    crate::sim::persistence::default_path().with_file_name("world.bin")
}

pub struct GenesisApp {
    screen: AppScreen,
    menu_cfg: MenuSettings,
    menu_settings_open: bool,
    menu_preview_seed: u64,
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
    surface_body_idx: usize,
    offworld_center: Vec2,
    offworld_zoom: f32,
    selected_being_id: Option<u64>,
    selected_fauna_id: Option<u64>,
    selected_tribe_id: Option<u32>,
    selected_building_id: Option<u32>,
    selected_tile: Option<(usize, usize)>,
    selected_surface_tile: Option<(usize, usize)>,
    follow_selected_being: bool,

    // Visual options & textures
    overlay: MapOverlay,
    show_day_night: bool,
    show_signals_and_vision: bool,
    show_tribes: bool,
    atlas: Option<SpriteAtlas>,
    earth_texture: Option<TextureHandle>,
    body_texture: Option<TextureHandle>,
    body_texture_idx: Option<usize>,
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
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert(
            "arabic_ui".to_owned(),
            egui::FontData::from_static(include_bytes!("../../assets/fonts/ArabicUI.ttf")).into(),
        );
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            fonts
                .families
                .entry(family)
                .or_default()
                .push("arabic_ui".to_owned());
        }
        cc.egui_ctx.set_fonts(fonts);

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

        let menu_preview_seed = menu_cfg.seed;
        Self {
            screen: AppScreen::Menu,
            menu_cfg,
            menu_settings_open: false,
            menu_preview_seed,
            sim,
            view_mode: ViewMode::SolarSystem,
            inspector_tab: InspectorTab::Entity,
            solar_center: DVec2::ZERO,
            solar_zoom: 120.0,
            follow_earth: false,
            selected_body_idx: Some(3),
            earth_center: Vec2::new(GRID_W as f32 * 0.5, GRID_H as f32 * 0.5),
            earth_zoom: 0.95,
            surface_body_idx: 4,
            offworld_center: Vec2::new(PLANETARY_W as f32 * 0.5, PLANETARY_H as f32 * 0.5),
            offworld_zoom: 2.8,
            selected_being_id: None,
            selected_fauna_id: None,
            selected_tribe_id: None,
            selected_building_id: None,
            selected_tile: None,
            selected_surface_tile: None,
            follow_selected_being: false,
            overlay: MapOverlay::Biome,
            show_day_night,
            show_signals_and_vision,
            show_tribes,
            atlas: None,
            earth_texture: None,
            body_texture: None,
            body_texture_idx: None,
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
        let world = world_checkpoint_path();
        self.sim = if fresh {
            Simulation::new_fresh(seed)
        } else if world.exists() {
            Simulation::load_world(&world).unwrap_or_else(|_| Simulation::new(seed))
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
        self.menu_preview_seed = seed;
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

    fn enter_body_surface(&mut self, body_idx: usize) {
        if body_idx == self.sim.solar.earth_index {
            self.enter_earth_surface();
            return;
        }
        if !self.sim.space.body_has_surface(body_idx) {
            return;
        }
        self.view_mode = ViewMode::BodySurface;
        self.surface_body_idx = body_idx;
        self.sim.space.set_active_surface(body_idx);
        self.offworld_center = Vec2::new(PLANETARY_W as f32 * 0.5, PLANETARY_H as f32 * 0.5);
        self.offworld_zoom = 2.8;
        self.offworld_dirty_timer = 1.0;
        self.body_texture_idx = None;
        self.selected_surface_tile = None;
    }

    fn enter_solar_system(&mut self) {
        self.view_mode = ViewMode::SolarSystem;
        self.solar_zoom = 130.0;
        self.solar_center = DVec2::ZERO;
        self.follow_earth = false;
    }

    /// Deep zoom target: selected building, then selected being, then the
    /// leading village. The camera tier API drives which chunk LOD streams.
    fn focus_deep_interior(&mut self) {
        let mut target: Option<(f32, f32)> = None;
        if let Some(bid) = self.selected_building_id {
            'outer: for t in &self.sim.civ.tribes {
                for b in &t.buildings {
                    if b.id == bid {
                        target = Some((b.x, b.y));
                        break 'outer;
                    }
                }
            }
        }
        if target.is_none() {
            if let Some(id) = self.selected_being_id {
                if let Some(snap) = self.sim.beings.snapshot_by_id(id) {
                    target = Some((snap.x, snap.y));
                }
            }
        }
        if target.is_none() {
            if let Some(t) = self.sim.civ.tribes.first() {
                target = Some((t.center_x, t.center_y));
            }
        }
        if let Some((x, y)) = target {
            self.view_mode = ViewMode::EarthSurface;
            self.earth_center = Vec2::new(x, y);
            self.earth_zoom = ZoomTier::Interior.zoom().max(MAX_DEEP_ZOOM * 0.25);
            self.follow_selected_being = false;
            self.tex_dirty_timer = 1.0;
        }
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
        if self.body_texture_idx == Some(self.surface_body_idx) && self.offworld_dirty_timer < 0.25 {
            return;
        }
        self.offworld_dirty_timer = 0.0;
        let idx = self.surface_body_idx;
        let Some(map) = self.sim.space.surface_map(idx) else {
            return;
        };
        let terra = self.sim.space.body_terraforming(idx);
        let rgba = map.render_rgba(terra);
        let img = ColorImage::from_rgba_unmultiplied([PLANETARY_TEX_W, PLANETARY_TEX_H], &rgba);
        match &mut self.body_texture {
            Some(t) => t.set(img, TextureOptions::NEAREST),
            None => {
                self.body_texture = Some(ctx.load_texture(
                    format!("body_surface_{idx}"),
                    img,
                    TextureOptions::NEAREST,
                ))
            }
        }
        self.body_texture_idx = Some(idx);
    }
}

impl eframe::App for GenesisApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.atlas.is_none() {
            self.atlas = Some(SpriteAtlas::build(ctx));
        }

        let dt = ctx.input(|i| i.unstable_dt).clamp(0.001, 0.1);
        self.anim_time += dt;

        if self.screen == AppScreen::Menu {
            self.draw_menu(ctx);
            ctx.request_repaint();
            return;
        }

        self.save_timer += dt;
        if self.save_timer >= 60.0 {
            self.save_timer = 0.0;
            let _ = self.sim.save_learning();
        }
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
            ViewMode::BodySurface => {
                self.update_offworld_textures(ctx, dt);
            }
            ViewMode::SolarSystem => {}
        }

        // Top Bar
        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.heading("GENESIS 2D");
                if ui
                    .button("Menu")
                    .on_hover_text("Save learning and return to the main menu")
                    .clicked()
                {
                    let _ = self.sim.save_world(world_checkpoint_path());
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
                let mut chosen_surface = None;
                ui.menu_button("🪐 Surfaces", |ui| {
                    for (idx, body) in self.sim.solar.bodies.iter().enumerate() {
                        if idx == self.sim.solar.earth_index
                            || !self.sim.space.body_has_surface(idx)
                        {
                            continue;
                        }
                        let selected = self.view_mode == ViewMode::BodySurface
                            && self.surface_body_idx == idx;
                        if ui.selectable_label(selected, body.name).clicked() {
                            chosen_surface = Some(idx);
                            ui.close_menu();
                        }
                    }
                });
                if let Some(idx) = chosen_surface {
                    self.enter_body_surface(idx);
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
                    ui.heading("Climate, Soil & Wildfires");
                    ui.separator();
                    let weather = &self.sim.weather;
                    ui.monospace(format!(
                        "Rain {:.0}% | Soil {:.0}% | Food stress {:.0}%",
                        weather.mean_rainfall * 100.0,
                        weather.mean_soil_moisture * 100.0,
                        weather.global_food_pressure * 100.0
                    ));
                    ui.monospace(format!(
                        "Fires {} | Drought days {:.0} | Flood days {:.0}",
                        weather.total_fires, weather.total_drought_days, weather.total_flood_days
                    ));
                    if weather.mean_soil_moisture < 0.30 {
                        ui.colored_label(
                            Color32::from_rgb(230, 170, 70),
                            "DROUGHT: soil moisture below survival threshold",
                        );
                    }
                    if weather.total_flood_days > 0.0 && weather.mean_rainfall > 0.55 {
                        ui.colored_label(
                            Color32::from_rgb(90, 170, 240),
                            "FLOOD RISK: heavy rain and saturated ground",
                        );
                    }
                    for event in weather.recent_events(4) {
                        ui.small(format!("Yr {:.1}: {}", event.year, event.message));
                    }
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Rain Storm").clicked() {
                            let x = GRID_W as f32 * 0.5;
                            let y = GRID_H as f32 * 0.5;
                            self.sim.weather.spawn_storm(x, y, 110.0, 0.9, 60.0, 0.0);
                        }
                        if ui.button("Drought").clicked() {
                            let x = GRID_W as f32 * 0.5;
                            let y = GRID_H as f32 * 0.5;
                            self.sim.weather.spawn_drought(
                                x,
                                y,
                                100.0,
                                0.9,
                                90.0,
                                self.sim.years(),
                            );
                        }
                    });

                    ui.add_space(8.0);
                    ui.heading("Hazard & Epidemic Lab");
                    ui.separator();
                    let cur_yr = self.sim.years();
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Volcano").clicked() {
                            self.sim.hazards.spawn_disaster(
                                &self.sim.planet,
                                DisasterKind::Volcano,
                                cur_yr,
                            );
                            self.enter_earth_surface();
                        }
                        if ui.button("Meteor").clicked() {
                            self.sim.hazards.spawn_disaster(
                                &self.sim.planet,
                                DisasterKind::Meteor,
                                cur_yr,
                            );
                            self.enter_earth_surface();
                        }
                        if ui.button("Blizzard").clicked() {
                            self.sim.hazards.spawn_disaster(
                                &self.sim.planet,
                                DisasterKind::Blizzard,
                                cur_yr,
                            );
                            self.enter_earth_surface();
                        }
                        if ui.button("Drought").clicked() {
                            self.sim.hazards.spawn_disaster(
                                &self.sim.planet,
                                DisasterKind::Drought,
                                cur_yr,
                            );
                            self.enter_earth_surface();
                        }
                        if ui.button("Outbreak").clicked() {
                            self.sim.hazards.spawn_pathogen(cur_yr);
                            self.enter_earth_surface();
                        }
                    });

                    ui.add_space(6.0);
                    ui.heading("Camera & World Controls");
                    ui.separator();

                    ui.horizontal(|ui| {
                        if ui.button("Smartest Citizen").clicked() {
                            self.focus_smartest_being();
                        }
                        if let Some(first_tribe) = self.sim.civ.tribes.first().cloned() {
                            if ui.button("Zoom Village").clicked() {
                                self.view_mode = ViewMode::EarthSurface;
                                self.earth_center =
                                    Vec2::new(first_tribe.center_x, first_tribe.center_y);
                                self.earth_zoom = ZoomTier::Settlement.zoom();
                                self.selected_tribe_id = Some(first_tribe.id);
                                self.inspector_tab = InspectorTab::Civilization;
                                self.follow_selected_being = false;
                            }
                        }
                        if ui.button("Deep Zoom Interior").clicked() {
                            self.focus_deep_interior();
                        }
                    });
                    // Live multi-scale LOD readout. The camera exposes planet,
                    // region, settlement, person and interior tiers; only the
                    // resident chunk set is kept in memory.
                    let tier = ZoomTier::from_zoom(self.earth_zoom);
                    let wm = &self.sim.world_map;
                    ui.small(format!(
                        "LOD: {} · zoom {:.2} · {}/{} chunks resident · {:.1} MB",
                        tier.label(),
                        self.earth_zoom,
                        wm.active_chunk_count(),
                        crate::sim::world_map::MAX_ACTIVE_CHUNKS,
                        wm.memory_estimate_bytes() as f32 / (1024.0 * 1024.0)
                    ));
                    ui.small(format!(
                        "Distant world: {} continents, {} oceans, {} landmarks · {} charted",
                        wm.continents().count(),
                        wm.oceans().count(),
                        wm.landmarks().len(),
                        wm.discovered_chunk_count()
                    ));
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

                    let lead = self
                        .sim
                        .civ
                        .tribes
                        .iter()
                        .max_by_key(|t| t.member_count);
                    if let Some(t) = lead {
                        let ctx = t.tech_context(0.5);
                        let next = t.tech.active_research(&ctx);
                        ui.small(format!(
                            "Tech DAG: {}/{} | Era: {} | {}",
                            t.tech.completed_count(),
                            TechId::COUNT,
                            t.era.name(),
                            next.map(|id| format!("researching {}", id.name()))
                                .unwrap_or_else(|| "all known technologies complete".to_string())
                        ));
                    }

                    if ui.button("New Earth Seed (1280x640)").clicked() {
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

                                    ui.label(format!("Mass: {:.3} M⊕ | Radius: {:.0} km", body.mass_earth, body.radius_km));
                                    ui.label(format!("Semi-major axis: {:.3} AU", body.semi_major_au));

                                    ui.add_space(6.0);
                                    let mut enter_body: Option<usize> = None;
                                    if body.name == "Earth" {
                                        if ui.button("🌍 Enter Earth Surface (1280x640)").clicked() {
                                            enter_body = Some(usize::MAX);
                                        }
                                    } else if self.sim.space.body_has_surface(idx) {
                                        if ui
                                            .button(format!(
                                                "🪐 Enter {} Surface ({}x{})",
                                                body.name, PLANETARY_W, PLANETARY_H
                                            ))
                                            .clicked()
                                        {
                                            enter_body = Some(idx);
                                        }
                                    }
                                    if let Some(b) = enter_body {
                                        if b == usize::MAX {
                                            self.enter_earth_surface();
                                        } else {
                                            self.enter_body_surface(b);
                                        }
                                    }

                                    if let Some(summary) =
                                        self.sim.space.body_surface_summary(idx)
                                    {
                                        ui.add_space(5.0);
                                        ui.label(format!(
                                            "Surface: {} | Habitability {:.0}% | Hazard {:.0}%",
                                            summary.class.name(),
                                            summary.mean_habitability * 100.0,
                                            summary.mean_hazard * 100.0
                                        ));
                                        ui.small(format!(
                                            "Resources: {}",
                                            summary
                                                .resources
                                                .iter()
                                                .take(4)
                                                .map(|r| r.kind.name())
                                                .collect::<Vec<_>>()
                                                .join(", ")
                                        ));
                                        ui.small(format!(
                                            "Hazards: {}",
                                            summary
                                                .hazards
                                                .iter()
                                                .take(3)
                                                .map(|h| h.kind.name())
                                                .collect::<Vec<_>>()
                                                .join(", ")
                                        ));
                                        ui.small(format!(
                                            "Surveyed landing sites: {}",
                                            summary.landing_site_count
                                        ));
                                        if idx != self.sim.solar.earth_index {
                                            if let Some(plan) =
                                                self.sim.space.travel_plan(&self.sim.solar, idx, 12)
                                            {
                                                ui.small(format!(
                                                    "Travel: {:.0} d | {:.0} t | fuel {:.0} | supplies {:.0} | equip {:.0} | risk {:.0}%",
                                                    plan.duration_days,
                                                    plan.launch_mass_tons,
                                                    plan.fuel_units,
                                                    plan.supply_units,
                                                    plan.equipment_units,
                                                    plan.risk * 100.0
                                                ));
                                            }
                                            if let Some(tribe) = self
                                                .sim
                                                .civ
                                                .tribes
                                                .iter()
                                                .max_by_key(|t| t.member_count)
                                            {
                                                let check = self.sim.space.assess_launch(
                                                    &self.sim.solar,
                                                    tribe,
                                                    idx,
                                                    12,
                                                );
                                                if check.can_launch {
                                                    ui.colored_label(
                                                        Color32::from_rgb(120, 240, 160),
                                                        "Launch ready from the leading tribe",
                                                    );
                                                } else {
                                                    ui.small(format!(
                                                        "Launch blocked: {}",
                                                        check.blockers.join("; ")
                                                    ));
                                                }
                                            }
                                        }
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
                                                "Founder: {} | Yr {:.1} | Pop: {:.0} | Domes: {} | Terra: {:.0}% | {}",
                                                c.founder_tribe, c.founded_year, c.population, c.domes, c.terraforming * 100.0, c.status.name()
                                            ));
                                            ui.small(format!(
                                                "Supplies: {:.0} ({:.0} d) | Equipment: {:.0} | Industry: {:.0}%",
                                                c.supplies, c.supply_days_left(), c.equipment, c.industry * 100.0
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
                        ViewMode::BodySurface => {
                            let b_idx = self.surface_body_idx;
                            let body_name = self
                                .sim
                                .solar
                                .bodies
                                .get(b_idx)
                                .map(|b| b.name)
                                .unwrap_or("Unknown");
                            ui.heading(format!("🪐 {} Surface", body_name));
                            if ui.button("☀ Back to Solar System").clicked() {
                                self.enter_solar_system();
                            }
                            ui.separator();
                            let terra = self.sim.space.body_terraforming(b_idx);
                            let col_cnt = self
                                .sim
                                .space
                                .colonies
                                .iter()
                                .filter(|c| c.body_idx == b_idx)
                                .count();
                            let bld_cnt = self.sim.space.buildings_on_body(b_idx).count();
                            let ast_cnt = self.sim.space.colonists_on_body(b_idx).count();
                            ui.label(format!("Active Colonies: {}", col_cnt));
                            ui.label(format!("Biodomes & Structures: {}", bld_cnt));
                            ui.label(format!("Visible Astronauts: {}", ast_cnt));
                            ui.add(egui::ProgressBar::new(terra).text(format!(
                                "Terraforming: {:.1}%",
                                terra * 100.0
                            )));

                            if let Some(map) = self.sim.space.surface_map(b_idx) {
                                ui.add_space(6.0);
                                ui.label(format!("Class: {}", map.summary.class.name()));
                                ui.label(format!(
                                    "Habitability: {:.0}% | Hazard: {:.0}% | Water/Ice: {:.0}%",
                                    map.summary.mean_habitability * 100.0,
                                    map.summary.mean_hazard * 100.0,
                                    map.summary.water_coverage * 100.0
                                ));
                                ui.strong("Landing Sites");
                                for site in &map.landing_sites {
                                    ui.small(format!(
                                        "• {} at ({},{}) — {} | quality {:.0}% | hazard {:.0}%",
                                        site.name,
                                        site.x,
                                        site.y,
                                        site.site_type.name(),
                                        site.quality * 100.0,
                                        site.hazard * 100.0
                                    ));
                                }
                                ui.strong("Resources");
                                for r in map.resources().iter().take(5) {
                                    ui.small(format!(
                                        "• {} — {} tiles | avg {:.0}% | max {:.0}%",
                                        r.kind.name(),
                                        r.tiles,
                                        r.avg_richness * 100.0,
                                        r.max_richness * 100.0
                                    ));
                                }
                                ui.strong("Hazards");
                                for h in map.hazards().iter().take(4) {
                                    ui.small(format!(
                                        "• {} — {:.0}% of surface | severity {:.0}%",
                                        h.kind.name(),
                                        h.coverage * 100.0,
                                        h.mean_severity * 100.0
                                    ));
                                }
                            }
                            if let Some((tx, ty)) = self.selected_surface_tile {
                                if let Some(info) =
                                    self.sim.space.inspect_surface_tile(b_idx, tx, ty)
                                {
                                    ui.add_space(6.0);
                                    ui.strong(format!("Selected Tile ({}, {})", tx, ty));
                                    ui.small(format!(
                                        "{} | {} | richness {:.0}%",
                                        info.primary_resource.name(),
                                        info.secondary_resource.name(),
                                        info.resource_richness * 100.0
                                    ));
                                    ui.small(format!(
                                        "Hazard: {} {:.0}% | Habitability {:.0}% | Temp {:.0} °C | Ice {:.0}%",
                                        info.hazard_kind.name(),
                                        info.hazard * 100.0,
                                        info.habitability * 100.0,
                                        info.temperature_c,
                                        info.ice * 100.0
                                    ));
                                }
                            }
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
                                ui.selectable_value(&mut self.inspector_tab, InspectorTab::Entity, "Citizen");
                                ui.selectable_value(&mut self.inspector_tab, InspectorTab::Language, "Dict");
                                ui.selectable_value(&mut self.inspector_tab, InspectorTab::Civilization, "Civ");
                                ui.selectable_value(&mut self.inspector_tab, InspectorTab::Space, "Space");
                                ui.selectable_value(&mut self.inspector_tab, InspectorTab::Events, "Events");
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
                                        ui.small("Tip: Click Zoom Village on the left to watch village life up close.");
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
                    ViewMode::BodySurface => self.render_body_surface(ui, rect, &response),
                }
            });

        ctx.request_repaint();
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        let _ = self.sim.save_world(world_checkpoint_path());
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
    fn ensure_menu_earth_preview(&mut self, ctx: &egui::Context) {
        let seed_changed =
            self.menu_preview_seed != self.menu_cfg.seed && !ctx.input(|i| i.pointer.any_down());
        if seed_changed {
            self.sim.planet = crate::sim::planet::Planet::generate(self.menu_cfg.seed);
            self.menu_preview_seed = self.menu_cfg.seed;
            self.tex_dirty_timer = 1.0;
        }
        if self.earth_texture.is_none() || self.tex_dirty_timer >= 0.9 {
            self.tex_dirty_timer = 0.0;
            let rgba = self.sim.planet.render_rgba(0.6, 0.0, MapOverlay::Biome);
            let img = ColorImage::from_rgba_unmultiplied([TEX_W, TEX_H], &rgba);
            match &mut self.earth_texture {
                Some(tex) => tex.set(img, TextureOptions::NEAREST),
                None => {
                    self.earth_texture =
                        Some(ctx.load_texture("earth_surface", img, TextureOptions::NEAREST));
                }
            }
        }
    }

    fn draw_menu_backdrop(&self, painter: &egui::Painter, rect: Rect) {
        let t = self.anim_time;

        // 1. Multi-stop astral twilight gradient sky
        let bands = 16usize;
        for b in 0..bands {
            let k0 = b as f32 / bands as f32;
            let k1 = (b + 1) as f32 / bands as f32;
            let y0 = rect.top() + k0 * rect.height();
            let y1 = rect.top() + k1 * rect.height() + 1.0;
            let km = (k0 + k1) * 0.5;
            let col = if km < 0.55 {
                let f = km / 0.55;
                Color32::from_rgb(
                    (5.0 + 9.0 * f) as u8,
                    (9.0 + 16.0 * f) as u8,
                    (20.0 + 28.0 * f) as u8,
                )
            } else {
                let f = (km - 0.55) / 0.45;
                Color32::from_rgb(
                    (14.0 + 20.0 * f) as u8,
                    (25.0 + 34.0 * f) as u8,
                    (48.0 + 40.0 * f) as u8,
                )
            };
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(rect.left(), y0), Pos2::new(rect.right(), y1)),
                0.0,
                col,
            );
        }

        // Soft drifting upper aurora arcs
        for i in 0..22 {
            let fx = (i as f32 + 0.5) / 22.0;
            let px = rect.left() + fx * rect.width();
            let wave = (fx * 5.2 + t * 0.35).sin() * 18.0 + (fx * 11.0 - t * 0.22).cos() * 8.0;
            let py = rect.top() + rect.height() * 0.16 + wave;
            let r = 34.0 + (i % 3) as f32 * 10.0;
            let col = if i % 2 == 0 {
                Color32::from_rgba_unmultiplied(45, 195, 165, 10)
            } else {
                Color32::from_rgba_unmultiplied(85, 145, 240, 10)
            };
            painter.circle_filled(Pos2::new(px, py), r, col);
        }

        // 2. Twinkling multi-tinted starfield + subtle shooting star
        for (idx, (x, y, r, a)) in self.stars.iter().enumerate() {
            let px = rect.left() + x * rect.width();
            let py = rect.top() + y * rect.height() * 0.84;
            let twinkle = (t * 2.1 + idx as f32 * 0.73).sin() * 48.0;
            let alpha = (*a as f32 + twinkle).clamp(35.0, 250.0) as u8;
            let col = match idx % 7 {
                0 => Color32::from_rgba_unmultiplied(255, 224, 155, alpha),
                1 | 2 => Color32::from_rgba_unmultiplied(165, 215, 255, alpha),
                _ => Color32::from_rgba_unmultiplied(228, 236, 252, alpha),
            };
            painter.circle_filled(Pos2::new(px, py), *r * 0.85, col);
        }

        let meteor_cycle = (t * 0.16).fract();
        if meteor_cycle < 0.22 {
            let p = meteor_cycle / 0.22;
            let head = Pos2::new(
                rect.left() + rect.width() * (0.18 + p * 0.36),
                rect.top() + rect.height() * (0.08 + p * 0.14),
            );
            let tail = head - Vec2::new(58.0, 22.0);
            painter.line_segment(
                [tail, head],
                Stroke::new(1.6, Color32::from_rgba_unmultiplied(185, 230, 255, 140)),
            );
            painter.circle_filled(head, 2.2, Color32::from_rgb(245, 250, 255));
        }

        // 3. Celestial Showcase using real pixel-art planets & spacecraft
        let ground_top = rect.bottom() - 92.0;
        let orb_center = Pos2::new(rect.right() - rect.width() * 0.13, rect.top() + 128.0);
        if let Some(at) = &self.atlas {
            // Distant Mars & Saturn upper-left / far sky accents
            let sat_pos = Pos2::new(rect.left() + rect.width() * 0.09, rect.top() + 94.0);
            painter.circle_stroke(
                sat_pos,
                34.0,
                Stroke::new(2.2, Color32::from_rgba_unmultiplied(218, 196, 146, 90)),
            );
            painter.image(
                at.planets[7].id(),
                Rect::from_center_size(sat_pos, Vec2::splat(38.0)),
                UV_NORMAL,
                Color32::from_rgba_unmultiplied(255, 255, 255, 210),
            );

            // Hero Earth globe + atmospheric glow + dotted orbit + Moon + flying Rocket
            painter.circle_filled(
                orb_center,
                74.0,
                Color32::from_rgba_unmultiplied(64, 155, 245, 16),
            );
            painter.circle_filled(
                orb_center,
                58.0,
                Color32::from_rgba_unmultiplied(92, 185, 255, 26),
            );
            let orbit_rx = 84.0;
            let orbit_ry = 46.0;
            for step in 0..36 {
                let a = step as f32 / 36.0 * std::f32::consts::TAU;
                let dp = orb_center + Vec2::new(a.cos() * orbit_rx, a.sin() * orbit_ry * 0.72);
                painter.circle_filled(dp, 1.0, Color32::from_rgba_unmultiplied(140, 195, 255, 55));
            }
            painter.image(
                at.planets[3].id(),
                Rect::from_center_size(orb_center, Vec2::splat(102.0)),
                UV_NORMAL,
                Color32::WHITE,
            );

            let moon_a = t * 0.34;
            let moon_pos =
                orb_center + Vec2::new(moon_a.cos() * orbit_rx, moon_a.sin() * orbit_ry * 0.72);
            painter.image(
                at.planets[4].id(),
                Rect::from_center_size(moon_pos, Vec2::splat(26.0)),
                UV_NORMAL,
                Color32::WHITE,
            );

            let rocket_a = moon_a + 2.3;
            let rocket_pos = orb_center
                + Vec2::new(
                    rocket_a.cos() * (orbit_rx + 18.0),
                    rocket_a.sin() * (orbit_ry + 8.0) * 0.72,
                );
            painter.circle_filled(
                rocket_pos + Vec2::new(0.0, 5.0),
                4.5,
                Color32::from_rgba_unmultiplied(255, 190, 75, 110),
            );
            painter.image(
                at.rockets[1].id(),
                Rect::from_center_size(rocket_pos, Vec2::new(14.0, 20.0)),
                UV_NORMAL,
                Color32::WHITE,
            );
        }

        // 4. Layered Mountain Silhouettes & Starlit Sea Horizon
        let mountain_peaks = [
            (0.00_f32, 0.0_f32),
            (0.08, 62.0),
            (0.17, 28.0),
            (0.28, 78.0),
            (0.39, 34.0),
            (0.51, 56.0),
            (0.64, 24.0),
            (0.75, 84.0),
            (0.87, 42.0),
            (0.95, 68.0),
            (1.00, 12.0),
        ];
        for i in 0..(mountain_peaks.len() - 1) {
            let (fx0, h0) = mountain_peaks[i];
            let (fx1, h1) = mountain_peaks[i + 1];
            let x0 = rect.left() + fx0 * rect.width();
            let x1 = rect.left() + fx1 * rect.width();
            let poly = vec![
                Pos2::new(x0, ground_top + 2.0),
                Pos2::new(x0, ground_top - h0),
                Pos2::new(x1, ground_top - h1),
                Pos2::new(x1, ground_top + 2.0),
            ];
            painter.add(egui::Shape::convex_polygon(
                poly,
                Color32::from_rgb(13, 25, 44),
                Stroke::NONE,
            ));
        }

        // Starlit bay & lower shoreline banks
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(rect.left(), ground_top), rect.right_bottom()),
            0.0,
            Color32::from_rgb(11, 30, 48),
        );
        // Shimmering ocean wave glints
        for w in 0..26 {
            let fx = (w as f32 + 0.3) / 26.0;
            let shift = (t * 0.8 + w as f32).sin() * 6.0;
            let wx = rect.left() + fx * rect.width() + shift;
            let wy = ground_top + 14.0 + ((w * 19) % 52) as f32;
            painter.rect_filled(
                Rect::from_min_size(Pos2::new(wx, wy), Vec2::new(14.0, 2.0)),
                0.0,
                Color32::from_rgba_unmultiplied(92, 168, 224, 38),
            );
        }

        // Left & Right Rolling Peninsulas with Real Pixel-Art Settlement Diorama
        let left_bank = Rect::from_min_max(
            Pos2::new(rect.left(), ground_top - 4.0),
            Pos2::new(rect.left() + rect.width() * 0.34, rect.bottom()),
        );
        let right_bank = Rect::from_min_max(
            Pos2::new(rect.right() - rect.width() * 0.34, ground_top - 4.0),
            rect.right_bottom(),
        );
        for bank in [left_bank, right_bank] {
            painter.rect_filled(bank, 0.0, Color32::from_rgb(15, 40, 32));
            painter.rect_filled(
                Rect::from_min_max(bank.min, Pos2::new(bank.max.x, bank.min.y + 4.0)),
                0.0,
                Color32::from_rgb(38, 92, 66),
            );
        }

        if let Some(at) = &self.atlas {
            use crate::sim::civilization::{BuildingKind, CultureStyle, TechEra};
            use crate::ui::pixel_sprites::ReactionEmote;

            let y_ground = ground_top - 2.0;
            // Left Village: Pine, Oak, House, Hearth (glow), Academy, Market
            for &(fx, tree_idx) in &[(0.035_f32, 1usize), (0.075, 0), (0.29, 0)] {
                let tp = Pos2::new(rect.left() + fx * rect.width(), y_ground - 12.0);
                painter.image(
                    at.trees[tree_idx].id(),
                    Rect::from_center_size(tp, Vec2::new(26.0, 32.0)),
                    UV_NORMAL,
                    Color32::WHITE,
                );
            }
            let hearth_pos = Pos2::new(rect.left() + rect.width() * 0.145, y_ground - 8.0);
            let pulse = (t * 5.0).sin() * 0.18 + 1.0;
            painter.circle_filled(
                hearth_pos,
                20.0 * pulse,
                Color32::from_rgba_unmultiplied(255, 160, 52, 42),
            );
            for &(fx, kind, cult) in &[
                (0.11_f32, BuildingKind::House, CultureStyle::Timberland),
                (0.145, BuildingKind::Hearth, CultureStyle::Timberland),
                (0.19, BuildingKind::Academy, CultureStyle::Timberland),
                (0.245, BuildingKind::Market, CultureStyle::Timberland),
            ] {
                let bp = Pos2::new(rect.left() + fx * rect.width(), y_ground - 13.0);
                painter.image(
                    at.building_tex(kind, cult).id(),
                    Rect::from_center_size(bp, Vec2::splat(34.0)),
                    UV_NORMAL,
                    Color32::WHITE,
                );
            }

            // Walking Citizen + Rolling Caravan on Left Village
            let walk_u = ((t * 0.08).sin() * 0.5 + 0.5) * 0.14 + 0.10;
            let frame = ((t * 6.0) as usize) % 2;
            let citizen_pos = Pos2::new(rect.left() + walk_u * rect.width(), y_ground - 6.0);
            painter.image(
                at.humanoid_tex(TechEra::Metallurgy, CultureStyle::Timberland, frame)
                    .id(),
                Rect::from_center_size(citizen_pos, Vec2::new(20.0, 28.0)),
                UV_NORMAL,
                Color32::WHITE,
            );
            if let Some(em) = at.emote_tex(ReactionEmote::Trade) {
                painter.image(
                    em.id(),
                    Rect::from_center_size(citizen_pos - Vec2::new(0.0, 20.0), Vec2::splat(13.0)),
                    UV_NORMAL,
                    Color32::WHITE,
                );
            }

            let car_u = (t * 0.025).fract() * 0.24 + 0.04;
            let car_pos = Pos2::new(rect.left() + car_u * rect.width(), y_ground - 5.0);
            painter.image(
                at.caravan[frame].id(),
                Rect::from_center_size(car_pos, Vec2::new(28.0, 22.0)),
                UV_NORMAL,
                Color32::WHITE,
            );

            // Right Village: Estate, Workshop, Lab, Launchpad, Palm/Pine, Grazing Deer
            for &(fx, kind, cult) in &[
                (0.71_f32, BuildingKind::Estate, CultureStyle::Highland),
                (0.765, BuildingKind::Workshop, CultureStyle::Highland),
                (0.825, BuildingKind::Lab, CultureStyle::Highland),
                (0.885, BuildingKind::Launchpad, CultureStyle::Highland),
            ] {
                let bp = Pos2::new(rect.left() + fx * rect.width(), y_ground - 13.0);
                painter.image(
                    at.building_tex(kind, cult).id(),
                    Rect::from_center_size(bp, Vec2::splat(36.0)),
                    UV_NORMAL,
                    Color32::WHITE,
                );
            }
            for &(fx, tree_idx) in &[(0.675_f32, 0usize), (0.945, 1)] {
                let tp = Pos2::new(rect.left() + fx * rect.width(), y_ground - 12.0);
                painter.image(
                    at.trees[tree_idx].id(),
                    Rect::from_center_size(tp, Vec2::new(26.0, 32.0)),
                    UV_NORMAL,
                    Color32::WHITE,
                );
            }
            let deer_pos = Pos2::new(rect.left() + rect.width() * 0.915, y_ground - 6.0);
            painter.image(
                at.wildlife_tex(Species::Deer, frame).id(),
                Rect::from_center_size(deer_pos, Vec2::new(22.0, 20.0)),
                UV_NORMAL,
                Color32::WHITE,
            );
        }

        // Subtle atmospheric ground scrim behind bottom footer text
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(rect.left(), rect.bottom() - 34.0),
                rect.right_bottom(),
            ),
            0.0,
            Color32::from_rgba_unmultiplied(6, 10, 18, 175),
        );
    }

    fn draw_menu(&mut self, ctx: &egui::Context) {
        self.ensure_menu_earth_preview(ctx);

        let has_save = world_checkpoint_path()
            .metadata()
            .map(|m| m.is_file() && m.len() > 0)
            .unwrap_or(false)
            || crate::sim::persistence::default_path()
                .metadata()
                .map(|m| m.is_file() && m.len() > 0)
                .unwrap_or(false);
        let mut start_new_world = false;
        let mut continue_world = false;

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::from_rgb(5, 9, 20)))
            .show(ctx, |ui| {
                let rect = ui.max_rect();
                self.draw_menu_backdrop(ui.painter(), rect);

                let gold = Color32::from_rgb(255, 215, 110);
                let sky_text = Color32::from_rgb(186, 210, 236);
                let muted = Color32::from_rgb(142, 160, 188);
                let green = Color32::from_rgb(112, 228, 158);
                let panel_fill = Color32::from_rgba_unmultiplied(10, 17, 32, 232);
                let panel_stroke = Stroke::new(1.2, Color32::from_rgba_unmultiplied(78, 126, 182, 130));
                let card_radius = egui::CornerRadius::same(12);
                let btn_radius = egui::CornerRadius::same(8);

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.vertical_centered(|ui| {
                            let top_pad = ((rect.height() - 560.0) * 0.34).clamp(18.0, 64.0);
                            ui.add_space(top_pad);

                            // Hero Header Badge + Title + Crisp English Subtitle
                            egui::Frame::NONE
                                .fill(Color32::from_rgba_unmultiplied(18, 36, 62, 210))
                                .stroke(Stroke::new(1.0, Color32::from_rgba_unmultiplied(92, 168, 226, 120)))
                                .corner_radius(egui::CornerRadius::same(14))
                                .inner_margin(egui::Margin::symmetric(14, 4))
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "NEURAL WORLD SANDBOX  |  v{}",
                                            env!("CARGO_PKG_VERSION")
                                        ))
                                        .size(11.0)
                                        .strong()
                                        .color(Color32::from_rgb(138, 210, 248)),
                                    );
                                });

                            ui.add_space(6.0);
                            let title_resp = ui.label(
                                RichText::new("GENESIS 2D")
                                    .size(58.0)
                                    .strong()
                                    .color(gold),
                            );
                            // Crisp subtle golden underline accent under hero title
                            let ul_y = title_resp.rect.bottom() + 2.0;
                            ui.painter().line_segment(
                                [
                                    Pos2::new(title_resp.rect.center().x - 84.0, ul_y),
                                    Pos2::new(title_resp.rect.center().x + 84.0, ul_y),
                                ],
                                Stroke::new(2.0, Color32::from_rgba_unmultiplied(255, 215, 110, 140)),
                            );

                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(
                                    "A living civilization shaped by neural minds, emergent language, trade & the stars",
                                )
                                .size(15.5)
                                .color(sky_text),
                            );
                            ui.add_space(22.0);

                            let two_col = rect.width() >= 860.0;
                            let content_w = if two_col { 796.0 } else { 390.0 };

                            ui.allocate_ui_with_layout(
                                Vec2::new(content_w, 0.0),
                                egui::Layout::top_down(egui::Align::Center),
                                |ui| {
                                    let render_nav_card = |ui: &mut egui::Ui,
                                                           start_new: &mut bool,
                                                           cont: &mut bool,
                                                           settings_open: &mut bool,
                                                           preview_seed: u64,
                                                           max_cit: usize,
                                                           init_spd: f64,
                                                           learned_n: usize| {
                                        egui::Frame::NONE
                                            .fill(panel_fill)
                                            .stroke(panel_stroke)
                                            .corner_radius(card_radius)
                                            .inner_margin(egui::Margin::same(20))
                                            .show(ui, |ui| {
                                                ui.set_width(316.0);
                                                ui.label(
                                                    RichText::new("COMMAND DECK")
                                                        .size(11.0)
                                                        .strong()
                                                        .color(Color32::from_rgb(130, 175, 220)),
                                                );
                                                ui.add_space(10.0);

                                                if ui
                                                    .add_sized(
                                                        [316.0, 48.0],
                                                        egui::Button::new(
                                                            RichText::new(">  New World")
                                                                .size(18.0)
                                                                .strong()
                                                                .color(Color32::from_rgb(238, 252, 244)),
                                                        )
                                                        .fill(Color32::from_rgb(24, 92, 68))
                                                        .stroke(Stroke::new(1.2, Color32::from_rgb(92, 212, 152)))
                                                        .corner_radius(btn_radius),
                                                    )
                                                    .clicked()
                                                {
                                                    *start_new = true;
                                                }
                                                ui.add_space(8.0);

                                                let cont_fill = if has_save {
                                                    Color32::from_rgb(26, 48, 82)
                                                } else {
                                                    Color32::from_rgb(20, 26, 38)
                                                };
                                                let cont_stroke = if has_save {
                                                    Stroke::new(1.1, Color32::from_rgb(96, 156, 228))
                                                } else {
                                                    Stroke::new(1.0, Color32::from_rgb(48, 58, 76))
                                                };
                                                let cont_txt = if has_save {
                                                    Color32::from_rgb(225, 240, 255)
                                                } else {
                                                    muted
                                                };
                                                let cont_btn = ui
                                                    .add_enabled(
                                                        has_save,
                                                        egui::Button::new(
                                                            RichText::new(">  Continue Checkpoint")
                                                                .size(16.5)
                                                                .color(cont_txt),
                                                        )
                                                        .fill(cont_fill)
                                                        .stroke(cont_stroke)
                                                        .corner_radius(btn_radius)
                                                        .min_size(Vec2::new(316.0, 44.0)),
                                                    )
                                                    .on_disabled_hover_text(
                                                        "No saved brain checkpoint yet — start a New World first.",
                                                    );
                                                if cont_btn.clicked() {
                                                    *cont = true;
                                                }
                                                if !has_save {
                                                    ui.small(
                                                        RichText::new("Start a New World first to create a checkpoint.")
                                                            .color(muted),
                                                    );
                                                }
                                                ui.add_space(8.0);

                                                let set_lbl = if *settings_open {
                                                    "[-]  World Settings (Active)"
                                                } else {
                                                    "[+]  World Settings"
                                                };
                                                let set_stroke = if *settings_open {
                                                    Stroke::new(1.2, Color32::from_rgb(95, 195, 240))
                                                } else {
                                                    Stroke::new(1.0, Color32::from_rgb(66, 86, 118))
                                                };
                                                if ui
                                                    .add_sized(
                                                        [316.0, 40.0],
                                                        egui::Button::new(
                                                            RichText::new(set_lbl)
                                                                .size(15.5)
                                                                .color(sky_text),
                                                        )
                                                        .fill(Color32::from_rgb(20, 31, 52))
                                                        .stroke(set_stroke)
                                                        .corner_radius(btn_radius),
                                                    )
                                                    .clicked()
                                                {
                                                    *settings_open = !*settings_open;
                                                }
                                                ui.add_space(8.0);

                                                if ui
                                                    .add_sized(
                                                        [316.0, 36.0],
                                                        egui::Button::new(
                                                            RichText::new("Exit")
                                                                .size(14.5)
                                                                .color(Color32::from_rgb(210, 178, 178)),
                                                        )
                                                        .fill(Color32::from_rgb(28, 22, 32))
                                                        .stroke(Stroke::new(1.0, Color32::from_rgb(82, 56, 68)))
                                                        .corner_radius(btn_radius),
                                                    )
                                                    .clicked()
                                                {
                                                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                                                }

                                                ui.add_space(12.0);
                                                ui.separator();
                                                ui.add_space(6.0);
                                                ui.small(
                                                    RichText::new(format!(
                                                        "Seed #{}  |  Cap {}  |  Start {:.0}x",
                                                        preview_seed,
                                                        max_cit,
                                                        init_spd / 0.2
                                                    ))
                                                    .color(muted),
                                                );
                                                if learned_n > 0 {
                                                    ui.small(
                                                        RichText::new(format!(
                                                            "Checkpoint ready: {} evolved minds",
                                                            learned_n
                                                        ))
                                                        .color(green),
                                                    );
                                                }
                                            });
                                    };

                                    if two_col {
                                        ui.horizontal_top(|ui| {
                                            render_nav_card(
                                                ui,
                                                &mut start_new_world,
                                                &mut continue_world,
                                                &mut self.menu_settings_open,
                                                self.menu_cfg.seed,
                                                self.menu_cfg.max_citizens,
                                                self.menu_cfg.initial_speed,
                                                self.sim.learning_loaded,
                                            );
                                            ui.add_space(16.0);
                                            if self.menu_settings_open {
                                                self.draw_menu_settings(ui);
                                            } else {
                                                self.draw_menu_world_preview(ui);
                                            }
                                        });
                                    } else {
                                        render_nav_card(
                                            ui,
                                            &mut start_new_world,
                                            &mut continue_world,
                                            &mut self.menu_settings_open,
                                            self.menu_cfg.seed,
                                            self.menu_cfg.max_citizens,
                                            self.menu_cfg.initial_speed,
                                            self.sim.learning_loaded,
                                        );
                                        ui.add_space(12.0);
                                        if self.menu_settings_open {
                                            self.draw_menu_settings(ui);
                                        } else {
                                            self.draw_menu_world_preview(ui);
                                        }
                                    }
                                },
                            );

                            ui.add_space(26.0);
                            ui.label(
                                RichText::new(
                                    "Genesis 2D  |  Rust + egui  |  Procedural Solar System, Hebbian Neural Minds, Emergent Language & Space Colonies",
                                )
                                .size(11.0)
                                .color(Color32::from_rgb(122, 138, 165)),
                            );
                            ui.add_space(16.0);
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

    fn draw_menu_world_preview(&mut self, ui: &mut egui::Ui) {
        let panel_fill = Color32::from_rgba_unmultiplied(10, 17, 32, 232);
        let panel_stroke = Stroke::new(1.2, Color32::from_rgba_unmultiplied(78, 126, 182, 130));
        let dim = Color32::from_rgb(142, 160, 188);

        egui::Frame::NONE
            .fill(panel_fill)
            .stroke(panel_stroke)
            .corner_radius(egui::CornerRadius::same(12))
            .inner_margin(egui::Margin::same(18))
            .show(ui, |ui| {
                ui.set_width(384.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("PROCEDURAL EARTH PREVIEW")
                            .size(11.0)
                            .strong()
                            .color(Color32::from_rgb(130, 175, 220)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Reroll Seed")
                                        .size(11.5)
                                        .color(Color32::from_rgb(230, 242, 255)),
                                )
                                .fill(Color32::from_rgb(28, 50, 84))
                                .stroke(Stroke::new(1.0, Color32::from_rgb(88, 146, 214)))
                                .corner_radius(egui::CornerRadius::same(6)),
                            )
                            .clicked()
                        {
                            self.menu_cfg.seed = rand::random();
                            self.persist_menu_settings();
                        }
                    });
                });
                ui.add_space(6.0);

                let map_size = Vec2::new(384.0, 192.0);
                let (map_rect, _) = ui.allocate_exact_size(map_size, egui::Sense::hover());
                if let Some(tex) = &self.earth_texture {
                    ui.painter()
                        .image(tex.id(), map_rect, UV_NORMAL, Color32::WHITE);
                } else {
                    ui.painter()
                        .rect_filled(map_rect, 4.0, Color32::from_rgb(14, 28, 48));
                }
                ui.painter().rect_stroke(
                    map_rect,
                    4.0,
                    Stroke::new(1.2, Color32::from_rgb(68, 114, 168)),
                    egui::StrokeKind::Outside,
                );

                ui.add_space(6.0);
                let land_pct =
                    (self.sim.planet.land_tiles as f32 / (GRID_W * GRID_H) as f32) * 100.0;
                ui.small(
                    RichText::new(format!(
                        "Seed #{}  |  {}x{} Tiles  |  Land {:.0}%  |  Mean {:.1} C",
                        self.menu_preview_seed,
                        GRID_W,
                        GRID_H,
                        land_pct,
                        self.sim.planet.mean_surface_temp_c
                    ))
                    .color(dim),
                );

                ui.add_space(8.0);
                for (title, desc, col) in [
                    (
                        "Neural Minds & Lexicon",
                        "20->10 Hebbian brains, personal skills & 16-syllable language",
                        Color32::from_rgb(122, 224, 168),
                    ),
                    (
                        "Society, Trade & Schools",
                        "Markets, caravans along cobblestone roads, academies & workshops",
                        Color32::from_rgb(248, 206, 108),
                    ),
                    (
                        "Space Age & Terraforming",
                        "Launchpads, rockets, Moon & Mars surface biodomes",
                        Color32::from_rgb(132, 206, 250),
                    ),
                ] {
                    egui::Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(16, 26, 46, 215))
                        .corner_radius(egui::CornerRadius::same(6))
                        .inner_margin(egui::Margin::symmetric(10, 5))
                        .show(ui, |ui| {
                            ui.set_width(364.0);
                            ui.horizontal(|ui| {
                                ui.colored_label(col, "■");
                                ui.strong(RichText::new(title).size(12.0).color(col));
                            });
                            ui.small(RichText::new(desc).color(dim));
                        });
                    ui.add_space(4.0);
                }
            });
    }

    fn draw_menu_settings(&mut self, ui: &mut egui::Ui) {
        let dim = Color32::from_rgb(145, 162, 190);
        let before = self.menu_cfg.clone();
        egui::Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(10, 17, 32, 236))
            .stroke(Stroke::new(
                1.2,
                Color32::from_rgba_unmultiplied(88, 166, 224, 145),
            ))
            .corner_radius(egui::CornerRadius::same(12))
            .inner_margin(egui::Margin::same(18))
            .show(ui, |ui| {
                ui.set_width(384.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("WORLD SETTINGS")
                            .size(11.0)
                            .strong()
                            .color(Color32::from_rgb(130, 195, 240)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Preview Map").size(11.5))
                                    .fill(Color32::from_rgb(24, 42, 68))
                                    .corner_radius(egui::CornerRadius::same(6)),
                            )
                            .clicked()
                        {
                            self.menu_settings_open = false;
                        }
                    });
                });
                ui.add_space(8.0);
                ui.checkbox(&mut self.menu_cfg.day_night, "Day / night shadow cycle");
                ui.checkbox(&mut self.menu_cfg.signals, "Speech signals & vision cones");
                ui.checkbox(&mut self.menu_cfg.tribes, "Villages, homes & buildings");
                ui.add_space(10.0);

                egui::Grid::new("menu_settings_grid")
                    .num_columns(2)
                    .spacing([14.0, 8.0])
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
                                .small_button("Random")
                                .on_hover_text("Generate a random seed and preview continents")
                                .clicked()
                            {
                                self.menu_cfg.seed = rand::random();
                            }
                        });
                        ui.end_row();
                    });

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.small(
                        RichText::new(format!(
                            "Speed: {:.0}x ({:.2} days/sec)",
                            self.menu_cfg.initial_speed / 0.2,
                            self.menu_cfg.initial_speed
                        ))
                        .color(Color32::from_rgb(138, 212, 180)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Reset Defaults").clicked() {
                            self.menu_cfg = MenuSettings::default();
                        }
                    });
                });
                ui.add_space(6.0);
                ui.small(
                    RichText::new(format!("Auto-saved · {}", MenuSettings::path().display()))
                        .color(dim),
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
        if matches!(
            b.kind,
            crate::sim::civilization::BuildingKind::Academy
                | crate::sim::civilization::BuildingKind::Lab
        ) {
            if let Some(lib) = self
                .sim
                .civ
                .knowledge
                .libraries
                .iter()
                .find(|l| l.building_id == b.id)
            {
                ui.separator();
                ui.label(format!(
                    "Library #{} — {}/{} shelves used | {} readers | {} volumes stolen",
                    lib.id,
                    lib.used_shelves(),
                    lib.shelves,
                    lib.readers,
                    lib.stolen_volumes
                ));
                for book in lib.books.iter().take(6) {
                    let origin = book
                        .stolen_from
                        .map(|t| format!(" [taken from T#{}]", t))
                        .unwrap_or_default();
                    ui.small(format!(
                        "'{}' {} x{}{}",
                        book.script_text(),
                        book.observer_translation(),
                        book.copies,
                        origin
                    ));
                }
                if lib.books.is_empty() {
                    ui.small("No volumes yet. Scholars write here once knowledge exists.");
                }
            }
        }

        if let Some(interior) = self.sim.civ.interior(b.id) {
            ui.separator();
            ui.label(format!(
                "Interior: {} rooms · {} furniture pieces",
                interior.rooms.len(),
                interior.furniture.len()
            ));
            let occupants = self.sim.civ.interior_occupants(b.id, &self.sim.beings);
            if occupants.is_empty() {
                ui.small("Nobody is indoors here right now.");
            } else {
                ui.label(format!("Inside now ({}):", occupants.len()));
                for occ in occupants.iter().take(14) {
                    let role = occ.role.name();
                    if occ.covert {
                        ui.colored_label(
                            Color32::from_rgb(210, 130, 255),
                            format!(
                                "🕵 {} — {} in {} ({})",
                                occ.name,
                                occ.activity.name(),
                                occ.room_kind.name(),
                                role
                            ),
                        );
                    } else {
                        ui.small(format!(
                            "{} — {} in {} ({})",
                            occ.name,
                            occ.activity.name(),
                            occ.room_kind.name(),
                            role
                        ));
                    }
                }
            }
            for room in interior.rooms.iter().take(6) {
                let furniture = interior.furniture_in(room.id).count();
                ui.small(format!(
                    "  · {} — {} seats, {} furniture",
                    room.kind.name(),
                    room.kind.capacity(),
                    furniture
                ));
            }
        }

        let watchers: Vec<_> = self
            .sim
            .civ
            .espionage
            .agents_at_building(b.id)
            .collect();
        if !watchers.is_empty() {
            ui.separator();
            ui.colored_label(
                Color32::from_rgb(215, 135, 255),
                format!("Covert presence: {} agent(s)", watchers.len()),
            );
            for agent in watchers.iter().take(4) {
                ui.small(format!(
                    "🕵 {} of T#{} — {} | skill {:.0}% cover {:.0}% suspicion {:.0}%",
                    agent.name,
                    agent.origin_tribe,
                    agent.state.name(),
                    agent.skill * 100.0,
                    agent.cover * 100.0,
                    agent.suspicion * 100.0
                ));
            }
        }
        ui.separator();
        ui.small("Click a citizen or animal to inspect it. Deep zoom draws the cutaway with rooms, furniture and occupants.");
    }

    fn draw_being_inspector(&mut self, ui: &mut egui::Ui, snap: &BeingSnapshot) {
        let skin = Color32::from_rgb(snap.skin_tone[0], snap.skin_tone[1], snap.skin_tone[2]);
        ui.horizontal(|ui| {
            ui.colored_label(skin, "■");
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
                    if snap.has_tool { " [Tool]" } else { "" }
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

                ui.label("Affection / Civic Trust:");
                ui.monospace(format!(
                    "{:.0}% / {:.0}%",
                    snap.affection * 100.0,
                    snap.civic_trust * 100.0
                ));
                ui.end_row();

                ui.label("Workplace / School:");
                let work = snap
                    .work_building_id
                    .map(|id| {
                        format!(
                            "Work #{}{}",
                            id,
                            if snap.working { " (In)" } else { "" }
                        )
                    })
                    .unwrap_or_else(|| "No workplace".to_string());
                let school = snap
                    .school_building_id
                    .map(|id| format!("School #{}", id))
                    .unwrap_or_else(|| "No school".to_string());
                ui.monospace(format!("{} | {}", work, school));
                ui.end_row();

                ui.label("Wealth / Education:");
                ui.colored_label(
                    Color32::from_rgb(245, 205, 95),
                    format!(
                        "{:.1}g | {:.0}%{}",
                        snap.wealth,
                        snap.education_level * 100.0,
                        if snap.studying_at_school {
                            " [Studying]"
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

                ui.label("Invented speech / Last heard:");
                let sp_txt = match (snap.speaking, snap.last_sound) {
                    (true, Some(sound)) => {
                        format!("{} ({})", sound.text(), snap.spoken_ctx.name())
                    }
                    (false, Some(sound)) => format!("silent (last: {})", sound.text()),
                    _ => "Silent".to_string(),
                };
                let hr_txt = match snap.heard_sound {
                    Some(sound) => format!("{} ({:+.2})", sound.text(), snap.heard_sound_reward),
                    None => "-".to_string(),
                };
                ui.monospace(format!("{} | {}", sp_txt, hr_txt));
                ui.end_row();

                ui.label("Sound context:");
                let sp_ctx = snap
                    .last_sound_context
                    .map(|c| c.summary())
                    .unwrap_or_else(|| "-".to_string());
                let hr_ctx = snap
                    .heard_sound_context
                    .map(|c| c.summary())
                    .unwrap_or_else(|| "-".to_string());
                ui.monospace(format!("said {} | heard {}", sp_ctx, hr_ctx));
                ui.end_row();

                ui.label("Social need / Trust:");
                ui.monospace(format!(
                    "{:.0}% / {:.0}%",
                    snap.social_need * 100.0,
                    snap.heard_trust * 100.0
                ));
                ui.end_row();
            });

        if let Some(agent) = self.sim.civ.espionage.agent_for_being(snap.id) {
            ui.separator();
            ui.colored_label(
                Color32::from_rgb(215, 135, 255),
                format!("🕵 Covert agent — {}", agent.state.name()),
            );
            ui.small(format!(
                "Target T#{} / building #{} | skill {:.0}% | cover {:.0}% | suspicion {:.0}%",
                agent.target_tribe,
                agent.target_building_id,
                agent.skill * 100.0,
                agent.cover * 100.0,
                agent.suspicion * 100.0
            ));
            if agent.stolen_discoveries != 0 || agent.books_stolen > 0 {
                ui.small(format!(
                    "Stolen: {} discovery bit(s), {} volume(s) | {}",
                    agent.stolen_discoveries.count_ones(),
                    agent.books_stolen,
                    agent.last_note
                ));
            } else {
                ui.small(&agent.last_note);
            }
        }

        if let Some(heard) = snap.heard_sound {
            match snap.proto_lexicon.nearest(heard) {
                Some(ctx) => ui.small(format!(
                    "Listener translation: \"{}\" ≈ {}",
                    heard.text(),
                    ctx.summary()
                )),
                None => ui.small(format!(
                    "Listener translation: \"{}\" (unknown sound)",
                    heard.text()
                )),
            };
        }
        if snap.speaking {
            let (dom, conf) = snap.lexicon.dominant_meaning(snap.spoken_word as usize);
            ui.small(format!(
                "Legacy diplomacy classifier: {} ({:.0}%)",
                dom.name(),
                conf * 100.0
            ));
        }
        if let Some(w) = snap.heard_word {
            let (dom, conf) = snap.lexicon.dominant_meaning(w as usize);
            ui.small(format!(
                "Legacy diplomacy heard: {} ({:.0}%, {:+.2})",
                dom.name(),
                conf * 100.0,
                snap.heard_meaning
            ));
        }
        if let Some(u) = snap.last_spoken {
            ui.small(format!(
                "Diplomacy said: \"{}\" → {} [{}%]",
                u.surface_text(),
                u.meaning_text(),
                (u.comprehension * 100.0).round() as u32
            ));
        }
        if let Some(u) = snap.heard_utterance {
            ui.small(format!(
                "Diplomacy heard: \"{}\" → {} [{}%]",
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

        ui.small(format!(
            "Invented lexicon: {} sounds ({} invented, {} learned)",
            snap.proto_lexicon.len(),
            snap.proto_lexicon.invented,
            snap.proto_lexicon.learned
        ));
        let mut top_sounds: Vec<&crate::sim::proto_language::LexEntry> =
            snap.proto_lexicon.entries.iter().collect();
        top_sounds.sort_by(|a, b| {
            b.uses
                .cmp(&a.uses)
                .then_with(|| b.strength.total_cmp(&a.strength))
        });
        for entry in top_sounds.into_iter().take(3) {
            ui.small(format!(
                "  \"{}\" · {} · {} uses",
                entry.sound.text(),
                entry.context.summary(),
                entry.uses
            ));
        }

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
        let beings = &self.sim.beings;
        let speakers_with_sound = beings.last_sound.iter().flatten().count();
        let invented_total: u64 = beings.proto_lexicons.iter().map(|lex| lex.invented).sum();
        let learned_total: u64 = beings.proto_lexicons.iter().map(|lex| lex.learned).sum();
        let held_total: usize = beings.proto_lexicons.iter().map(|lex| lex.len()).sum();
        let silent_lexicons = beings
            .proto_lexicons
            .iter()
            .filter(|lex| lex.is_empty())
            .count();
        ui.heading("Language");
        ui.label(format!(
            "Citizens {}  |  Spoken sounds {}  |  Associations {}",
            beings.len(),
            speakers_with_sound,
            held_total
        ));
        ui.small(format!(
            "{} invented, {} learned by hearing, {} silent lexicons.",
            invented_total, learned_total, silent_lexicons
        ));
        ui.small("Citizens invent sounds from their own needs, danger and social context; listeners learn what they can ground.");

        ui.collapsing("Legacy 16-syllable tracker", |ui| {
            ui.small(format!(
                "Utterances {} | Consensus {:.1}% | Established {}",
                self.sim.beings.language_tracker.total_utterances,
                self.sim.beings.language_tracker.consensus_score * 100.0,
                self.sim.beings.language_tracker.established_words
            ));
            egui::Grid::new("dict_grid")
                .num_columns(4)
                .spacing([8.0, 3.0])
                .striped(true)
                .show(ui, |ui| {
                    ui.strong("Word");
                    ui.strong("Meaning");
                    ui.strong("Purity");
                    ui.strong("Uses");
                    ui.end_row();
                    for entry in self.sim.beings.dictionary.iter().take(8) {
                        ui.monospace(entry.syllable);
                        ui.colored_label(context_color(entry.dominant), entry.dominant.name());
                        ui.monospace(format!("{:.0}%", entry.purity * 100.0));
                        ui.monospace(format!("{}", entry.total_uses));
                        ui.end_row();
                    }
                });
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
                if t.has_launchpad { " [Pad]" } else { "" }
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
                    ui.colored_label(col, "■");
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

                let known_names: Vec<&str> = TechId::ALL
                    .iter()
                    .filter(|&&id| t.tech.is_complete(id))
                    .map(|id| id.name())
                    .collect();
                ui.small(format!(
                    "Institutional Tech ({}/{}): {}",
                    known_names.len(),
                    TechId::COUNT,
                    if known_names.is_empty() {
                        "None".to_string()
                    } else {
                        known_names.join(", ")
                    }
                ));
                let tech_ctx = t.tech_context(0.5);
                if let Some(next) = t.tech.active_research(&tech_ctx) {
                    let missing = t.tech.missing(next, &tech_ctx);
                    ui.small(format!(
                        "Next: {} ({:.0}%){}",
                        next.name(),
                        t.tech.progress_fraction(next) * 100.0,
                        if missing.is_empty() {
                            format!(
                                " — ready, {:.0} mats",
                                next.node().materials
                            )
                        } else {
                            format!(
                                " — {}",
                                missing
                                    .iter()
                                    .take(3)
                                    .map(|r| r.describe())
                                    .collect::<Vec<_>>()
                                    .join("; ")
                            )
                        }
                    ));
                    ui.small(next.node().description);
                    if !next.node().unlocks.is_empty() {
                        ui.small(format!(
                            "Unlocks: {}",
                            next.node().unlocks.join(", ")
                        ));
                    }
                }

                ui.small(format!(
                    "Buildings: Total:{} (Farms:{} Barns:{} Clinics:{} Schools:{} Work:{} Mkt:{} Labs:{}{})",
                    t.buildings.len(),
                    t.farms,
                    t.buildings.iter().filter(|b| b.kind == crate::sim::civilization::BuildingKind::Barn && b.construction_left <= 0.0).count(),
                    t.clinics,
                    t.schools,
                    t.workshops,
                    t.markets,
                    t.labs,
                    if t.has_launchpad { " [Launchpad]" } else { "" }
                ));
                let fields = self.sim.civ.agri.fields.iter().filter(|f| f.tribe_id == t.id);
                let mut field_count = 0;
                let mut soil_sum = 0.0;
                let mut harvests = 0;
                for f in fields {
                    field_count += 1;
                    soil_sum += f.soil_quality();
                    harvests += f.harvests;
                }
                let heads: u32 = self
                    .sim
                    .civ
                    .agri
                    .herds
                    .iter()
                    .filter(|h| h.tribe_id == t.id)
                    .map(|h| h.head())
                    .sum();
                ui.small(format!(
                    "Agriculture: {} fields | soil {:.0}% | {} harvests | {} livestock",
                    field_count,
                    if field_count > 0 { soil_sum / field_count as f32 * 100.0 } else { 0.0 },
                    harvests,
                    heads
                ));

                if let Some(m) = self.sim.civ.media.settlement(t.id) {
                    ui.small(format!(
                        "Media: {} | trust {:.0}% | censorship {:.0}% | dominant {}",
                        m.summary(),
                        m.trust * 100.0,
                        m.censorship * 100.0,
                        m.dominant.map(|d| d.name()).unwrap_or("word of mouth")
                    ));
                    let locked: Vec<String> = crate::sim::media::Medium::ALL
                        .iter()
                        .filter(|medium| {
                            !m.has(**medium)
                                && !crate::sim::media::MediaSystem::can_build(t, **medium)
                        })
                        .map(|medium| {
                            format!(
                                "{} ({}, {} pop)",
                                medium.name(),
                                medium.required_building(),
                                medium.min_population()
                            )
                        })
                        .take(3)
                        .collect();
                    if !locked.is_empty() {
                        ui.small(format!("Locked media: {}", locked.join(" | ")));
                    }
                    if let Some(sig) = self.sim.civ.media.mood_signal(t.id) {
                        ui.small(format!(
                            "Public mood {:+.0}% | opinion {:+.0}% | unrest {:.0}% | celebrity affection {:.0}% | live stories {}",
                            sig.mood * 100.0,
                            sig.opinion * 100.0,
                            sig.unrest * 100.0,
                            sig.celebrity_affection * 100.0,
                            sig.active_stories
                        ));
                    }
                }

                let libraries: Vec<&crate::sim::knowledge::Library> =
                    self.sim.civ.knowledge.libraries_for(t.id).collect();
                let volumes = self.sim.civ.knowledge.volumes(t.id);
                if !libraries.is_empty() {
                    ui.add_space(4.0);
                    ui.label(format!(
                        "Libraries: {} | Volumes: {} | Scholars reading: {}",
                        self.sim.civ.knowledge.library_count(t.id),
                        volumes,
                        libraries.iter().map(|l| l.readers).sum::<usize>()
                    ));
                    for lib in libraries.iter().take(3) {
                        ui.small(format!(
                            "📚 Library #{} at ({:.0},{:.0}) — shelves {}/{} | reads {}",
                            lib.id,
                            lib.x,
                            lib.y,
                            lib.used_shelves(),
                            lib.shelves,
                            lib.total_reads
                        ));
                        for book in lib.books.iter().take(3) {
                            let readable = book.readability(&t.language, 0.8);
                            ui.small(format!(
                                "   · '{}' by {} (Yr {:.1}) {} | readable {:.0}% | x{}",
                                book.script_text(),
                                book.author_name,
                                book.written_day / 365.25,
                                book.observer_translation(),
                                readable * 100.0,
                                book.copies
                            ));
                        }
                    }
                    ui.small(format!(
                        "Knowledge: written {} | copied {} | lost {} | translated {} | reads {}",
                        self.sim.civ.knowledge.total_books_written,
                        self.sim.civ.knowledge.total_books_copied,
                        self.sim.civ.knowledge.total_books_lost,
                        self.sim.civ.knowledge.total_deciphered,
                        self.sim.civ.knowledge.total_reads
                    ));
                }

                let local_events: Vec<_> = self.sim.civ.public_events_for(t.id).collect();
                if !local_events.is_empty() {
                    ui.add_space(4.0);
                    ui.label("Public life right now:");
                    for ev in local_events.iter().take(5) {
                        ui.small(format!(
                            "{} {} — {} attendees for {:.1} more days ({})",
                            ev.kind.icon(),
                            ev.description,
                            ev.attendees,
                            ev.remaining_days,
                            ev.kind.name()
                        ));
                    }
                }

                let local_agents: Vec<_> = self
                    .sim
                    .civ
                    .espionage
                    .agents
                    .iter()
                    .filter(|a| a.origin_tribe == t.id || a.target_tribe == t.id)
                    .collect();
                if !local_agents.is_empty() {
                    ui.add_space(4.0);
                    ui.label("Covert networks:");
                    for a in local_agents.iter().take(5) {
                        let direction = if a.origin_tribe == t.id {
                            format!("-> T#{}", a.target_tribe)
                        } else {
                            format!("<- T#{}", a.origin_tribe)
                        };
                        ui.small(format!(
                            "🕵 {} {} | {} | skill {:.0}% cover {:.0}% suspicion {:.0}%",
                            a.name,
                            direction,
                            a.state.name(),
                            a.skill * 100.0,
                            a.cover * 100.0,
                            a.suspicion * 100.0
                        ));
                    }
                }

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

        let esp = &self.sim.civ.espionage;
        if !esp.agents.is_empty() || !esp.incidents.is_empty() {
            ui.add_space(6.0);
            ui.heading("Espionage & Accusations");
            ui.separator();
            ui.small(format!(
                "Agents {} | caught {} | books taken {} | techniques copied {} | accusations {} | wars from scandals {}",
                esp.active_agents().count(),
                esp.total_detections,
                esp.total_books_stolen,
                esp.total_knowledge_stolen,
                esp.total_accusations,
                esp.total_wars_from_spying
            ));
            for agent in esp.active_agents().take(6) {
                ui.small(format!(
                    "🕵 {} (T#{} -> T#{}) — {} | suspicion {:.0}% | {:.0}d",
                    agent.name,
                    agent.origin_tribe,
                    agent.target_tribe,
                    agent.state.name(),
                    agent.suspicion * 100.0,
                    agent.days_active
                ));
            }
            for incident in esp.recent_incidents(6) {
                let col = match incident.kind {
                    crate::sim::espionage::SpyIncidentKind::Accused
                    | crate::sim::espionage::SpyIncidentKind::Caught
                    | crate::sim::espionage::SpyIncidentKind::WarDeclared => {
                        Color32::from_rgb(255, 145, 145)
                    }
                    _ => Color32::from_rgb(205, 175, 235),
                };
                ui.colored_label(
                    col,
                    format!(
                        "[Yr {:.1}] {} — {} (trust {:+.2})",
                        incident.day / 365.25,
                        incident.kind.name(),
                        incident.detail,
                        incident.trust_delta
                    ),
                );
            }
            for line in esp.log.iter().rev().take(6) {
                ui.small(line);
            }
        }

        if !self.sim.civ.public_events.is_empty() || !self.sim.civ.event_log.is_empty() {
            ui.add_space(6.0);
            ui.heading("Daily Public Life");
            ui.separator();
            ui.small(format!(
                "Active events {} | recorded {}",
                self.sim.civ.active_public_events().count(),
                self.sim.civ.event_log.len()
            ));
            for ev in self.sim.civ.active_public_events().take(6) {
                ui.small(format!(
                    "{} {} — {} attendees | joy {:.0}% | {}",
                    ev.kind.icon(),
                    ev.description,
                    ev.attendees,
                    ev.joy * 100.0,
                    ev.kind.name()
                ));
            }
            for line in self.sim.civ.event_log.iter().rev().take(8) {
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

        let media = &self.sim.civ.media;
        if !media.event_log.is_empty() || !media.stories.is_empty() {
            ui.add_space(6.0);
            ui.heading("Media, Public Opinion & Unrest");
            ui.separator();
            let stats = &media.stats;
            ui.small(format!(
                "Stories {} | transmissions {} | censored {} | scandals {} | propaganda {} | protests {} | revolutions {}",
                stats.stories_created.saturating_sub(stats.stories_retired),
                stats.transmissions,
                stats.censorship_blocks,
                stats.scandals,
                stats.propaganda,
                stats.protests,
                stats.revolutions
            ));
            ui.small(format!(
                "Combined live audience {:.0} people across {} settlements",
                media.total_audience(),
                media.settlements.len()
            ));
            for sig in media.mood_signals().into_iter().take(4) {
                let name = self
                    .sim
                    .civ
                    .tribes
                    .iter()
                    .find(|t| t.id == sig.tribe_id)
                    .map(|t| t.name.as_str())
                    .unwrap_or("?");
                ui.small(format!(
                    "{}: mood {:+.0}% | unrest {:.0}% | trust {:.0}% | cens {:.0}% | {} | celebrity #{} @ {:.0}%",
                    name,
                    sig.mood * 100.0,
                    sig.unrest * 100.0,
                    sig.media_trust * 100.0,
                    sig.censorship * 100.0,
                    sig.dominant_medium
                        .map(|m| m.short_name())
                        .unwrap_or("word of mouth"),
                    sig.celebrity_id
                        .map(|id| id.to_string())
                        .unwrap_or_else(|| "-".to_string()),
                    sig.celebrity_affection * 100.0
                ));
            }
            for s in media.stories.iter().rev().take(4) {
                ui.small(format!(
                    "{} {} [{}] — reach {} | credibility {:.0}% | origin {}",
                    s.kind.icon(),
                    s.title,
                    s.kind.name(),
                    media.story_reach(s.id),
                    s.credibility * 100.0,
                    s.origin_medium
                        .map(|m| m.short_name())
                        .unwrap_or("word of mouth")
                ));
            }
            for line in media.event_log.iter().rev().take(8) {
                ui.small(line);
            }
        }
    }

    fn draw_events_tab(&self, ui: &mut egui::Ui) {
        ui.heading("Public Life & Daily Gatherings");
        ui.label(format!(
            "Births recorded: {} | active public events: {}",
            self.sim.beings.total_births,
            self.sim.civ.active_public_events().count()
        ));
        if self.sim.civ.public_events.is_empty() {
            ui.small("No gathering is active right now. Speeches, festivals and births appear as citizens socialise.");
        } else {
            for ev in self.sim.civ.active_public_events().take(10) {
                ui.small(format!(
                    "{} {} — {} attendees | {} | {:.1} days left",
                    ev.kind.icon(),
                    ev.description,
                    ev.attendees,
                    ev.kind.name(),
                    ev.remaining_days
                ));
            }
        }
        for line in self.sim.civ.event_log.iter().rev().take(8) {
            ui.small(line);
        }

        ui.add_space(6.0);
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
            ui.small("No ships in transit. Complete the Rocketry/Aerospace chain and an operational Launchpad.");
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
                    "🪐 {} on {} | Pop {:.0} | {} | Supplies {:.0} ({:.0} d)",
                    c.name,
                    bname,
                    c.population,
                    c.status.name(),
                    c.supplies,
                    c.supply_days_left()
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
                if idx == self.sim.solar.earth_index {
                    self.enter_earth_surface();
                    return;
                }
                if self.sim.space.body_has_surface(idx) {
                    self.enter_body_surface(idx);
                    return;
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
                self.earth_zoom = self.earth_zoom.clamp(0.55, MAX_DEEP_ZOOM);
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

        // Mirror the surface camera into the hierarchical map. Streaming only
        // materialises chunks for the active tier and evicts everything else,
        // so deep zoom stays bounded. Discovery is event-driven and idempotent.
        self.sim.world_map.stream_home(
            self.earth_center.x,
            self.earth_center.y,
            self.earth_zoom,
            [rect.width(), rect.height()],
            crate::sim::world_map::STREAM_BUDGET,
        );
        self.sim.world_map.auto_chart_visible(self.sim.total_ticks);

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
                    &self.sim.beings,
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
            draw_building_interiors(
                &painter,
                &self.sim.civ,
                &self.sim.beings,
                self.selected_building_id,
                map_rect,
                rect,
                self.earth_zoom,
                self.anim_time,
            );
            draw_public_life(
                &painter,
                &self.sim.civ,
                map_rect,
                rect,
                self.earth_zoom,
                self.anim_time,
            );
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
            draw_infiltration_agents(
                &painter,
                &self.sim.civ,
                map_rect,
                rect,
                self.earth_zoom,
                self.anim_time,
            );
            draw_humanoids(
                &painter,
                at,
                &self.sim.civ,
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

        let tier = ZoomTier::from_zoom(self.earth_zoom);
        let stats = self.sim.world_map.streaming_stats();
        let hud = format!(
            "{} LOD · {}/{} chunks · {} charted",
            tier.label(),
            stats.active,
            crate::sim::world_map::MAX_ACTIVE_CHUNKS,
            self.sim.world_map.discovered_chunk_count()
        );
        painter.text(
            rect.left_bottom() + Vec2::new(8.0, -8.0),
            egui::Align2::LEFT_BOTTOM,
            hud,
            egui::FontId::monospace(11.0),
            Color32::from_rgb(190, 224, 255),
        );
        if tier == ZoomTier::Interior {
            let layout = self
                .sim
                .world_map
                .interior_at(self.sim.world_map.camera().focus);
            painter.text(
                rect.left_bottom() + Vec2::new(8.0, -24.0),
                egui::Align2::LEFT_BOTTOM,
                format!(
                    "interior layout: {} rooms · {} entrances",
                    layout.rooms.len(),
                    layout.entrances
                ),
                egui::FontId::monospace(11.0),
                Color32::from_rgb(255, 220, 150),
            );
        }
    }

    fn render_body_surface(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        response: &egui::Response,
    ) {
        if response.dragged() {
            let delta = response.drag_delta();
            self.offworld_center.x = (self.offworld_center.x - delta.x / self.offworld_zoom)
                .rem_euclid(PLANETARY_W as f32);
            self.offworld_center.y = (self.offworld_center.y - delta.y / self.offworld_zoom)
                .clamp(0.0, PLANETARY_H as f32);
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
        let map_w_px = PLANETARY_W as f32 * self.offworld_zoom;
        let map_h_px = PLANETARY_H as f32 * self.offworld_zoom;
        let top_left = Pos2::new(
            center_screen.x - self.offworld_center.x * self.offworld_zoom,
            center_screen.y - self.offworld_center.y * self.offworld_zoom,
        );
        let map_rect = Rect::from_min_size(top_left, Vec2::new(map_w_px, map_h_px));

        if response.clicked() {
            if let Some(pos) = response.interact_pointer_pos() {
                if map_rect.contains(pos) {
                    let tx = ((pos.x - map_rect.left()) / self.offworld_zoom)
                        .floor()
                        .clamp(0.0, (PLANETARY_W - 1) as f32) as usize;
                    let ty = ((pos.y - map_rect.top()) / self.offworld_zoom)
                        .floor()
                        .clamp(0.0, (PLANETARY_H - 1) as f32) as usize;
                    self.selected_surface_tile = Some((tx, ty));
                    self.sim.space.set_active_surface(self.surface_body_idx);
                }
            }
        }

        if let Some(tex) = &self.body_texture {
            painter.image(tex.id(), map_rect, UV_NORMAL, Color32::WHITE);
        }
        let body_color = self
            .sim
            .solar
            .bodies
            .get(self.surface_body_idx)
            .map(|b| b.color)
            .unwrap_or([160, 170, 190]);
        painter.rect_stroke(
            map_rect,
            0.0,
            Stroke::new(
                1.2,
                Color32::from_rgb(body_color[0], body_color[1], body_color[2]),
            ),
            egui::StrokeKind::Outside,
        );

        if let Some(at) = &self.atlas {
            draw_offworld_surface(
                &painter,
                at,
                &self.sim.space,
                self.surface_body_idx,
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

fn suggest_world_name(seed: u64) -> &'static str {
    const NAMES: &[&str] = &[
        "Terra Nova",
        "Aurelia",
        "Elysium",
        "Kepler Prime",
        "Solara",
        "Valhalla",
        "Odyssey",
        "Hyperion",
        "New Eden",
        "Valkyrie",
        "Celestia",
        "Avalon",
    ];
    NAMES[(seed as usize) % NAMES.len()]
}

fn apply_pro_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(7.0, 5.0);
    style.spacing.button_padding = egui::vec2(9.0, 5.0);
    style.spacing.slider_width = 144.0;

    let mut v = egui::Visuals::dark();
    v.panel_fill = Color32::from_rgb(10, 15, 27);
    v.window_fill = Color32::from_rgb(12, 18, 34);
    v.faint_bg_color = Color32::from_rgb(15, 23, 40);
    v.extreme_bg_color = Color32::from_rgb(7, 11, 20);
    v.override_text_color = Some(Color32::from_rgb(218, 228, 244));

    let rad = egui::CornerRadius::same(6);
    v.widgets.noninteractive.corner_radius = rad;
    v.widgets.noninteractive.bg_fill = Color32::from_rgb(14, 21, 36);
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(38, 56, 86));
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, Color32::from_rgb(190, 206, 228));

    v.widgets.inactive.corner_radius = rad;
    v.widgets.inactive.bg_fill = Color32::from_rgb(20, 30, 50);
    v.widgets.inactive.weak_bg_fill = Color32::from_rgb(18, 27, 45);
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(52, 78, 116));
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, Color32::from_rgb(214, 226, 245));

    v.widgets.hovered.corner_radius = rad;
    v.widgets.hovered.bg_fill = Color32::from_rgb(30, 48, 80);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(28, 44, 74);
    v.widgets.hovered.bg_stroke = Stroke::new(1.2, Color32::from_rgb(92, 168, 236));
    v.widgets.hovered.fg_stroke = Stroke::new(1.2, Color32::WHITE);

    v.widgets.active.corner_radius = rad;
    v.widgets.active.bg_fill = Color32::from_rgb(26, 72, 118);
    v.widgets.active.bg_stroke = Stroke::new(1.4, Color32::from_rgb(112, 202, 255));
    v.widgets.active.fg_stroke = Stroke::new(1.5, Color32::WHITE);

    v.selection.bg_fill = Color32::from_rgb(28, 78, 128);
    v.selection.stroke = Stroke::new(1.0, Color32::from_rgb(96, 186, 246));
    v.window_corner_radius = egui::CornerRadius::same(10);
    v.window_stroke = Stroke::new(1.0, Color32::from_rgb(54, 84, 128));

    style.visuals = v;
    ctx.set_style(style);
}

fn pro_card<R>(
    ui: &mut egui::Ui,
    title: &str,
    accent: Color32,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    egui::Frame::NONE
        .fill(Color32::from_rgb(14, 21, 37))
        .stroke(Stroke::new(1.0, Color32::from_rgb(44, 68, 102)))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.colored_label(accent, "■");
                ui.label(RichText::new(title).size(11.0).strong().color(accent));
            });
            ui.add_space(4.0);
            add_contents(ui)
        })
        .inner
}
