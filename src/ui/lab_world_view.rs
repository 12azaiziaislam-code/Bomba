//! Live miniature world of the research core, rendered inside the RESEARCH tab.
//!
//! The panel owns a [`LabCore`] and advances it from the egui thread, but only
//! by a strictly bounded number of ticks per frame:
//!
//! * [`LiveSim::advance`] converts the frame delta and the speed multiplier
//!   into ticks, capped at [`MAX_TICKS_PER_FRAME`] and with the leftover
//!   accumulator clamped so a stall cannot cause a catch-up burst.
//! * The render loop additionally stops stepping after [`STEP_BUDGET_MS`] of
//!   wall-clock time.
//! * At most [`MAX_DRAW_AGENTS`] markers are copied out of the core through
//!   [`LabCore::write_agent_views`] and drawn; the 64×64 terrain is uploaded as
//!   a small texture only when the world tick changes.
//!
//! Everything that can be tested without an egui context lives in pure
//! functions: tick scheduling, camera fitting, terrain/agent colours and the
//! metric strings.

use std::time::{Duration, Instant};

use eframe::egui::{
    self, Color32, ColorImage, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle,
    TextureOptions, Vec2,
};

use crate::lab_core::{AgentView, CoreConfig, LabCore};
use crate::lab_gpu::LabRoute;
use crate::lab_world::FOOD_CAP;

use super::theme;

/// Edge of the live research world, in cells.
pub const WORLD_W: usize = 64;
/// Edge of the live research world, in cells.
pub const WORLD_H: usize = 64;
/// Lower bound of the agent-count control.
pub const MIN_AGENTS: usize = 300;
/// Upper bound of the agent-count control.
pub const MAX_AGENTS: usize = 1_000;
/// Agent count used by a fresh view.
pub const DEFAULT_AGENTS: usize = 600;
/// Default world seed for the view.
pub const DEFAULT_SEED: u64 = 7;
/// Hidden width of the live population's controller.
pub const LIVE_HIDDEN: usize = 12;
/// Hard cap on agent markers drawn in one frame.
pub const MAX_DRAW_AGENTS: usize = 1_000;
/// Hard cap on simulation ticks performed in one frame.
pub const MAX_TICKS_PER_FRAME: u32 = 8;
/// Tick rate at `1.0x` speed.
pub const BASE_TICKS_PER_SEC: f32 = 30.0;
/// Step time budget per frame; the loop stops after the first tick over it.
pub const STEP_BUDGET_MS: f64 = 6.0;
/// Slowest selectable speed multiplier.
pub const MIN_SPEED: f32 = 0.25;
/// Fastest selectable speed multiplier.
pub const MAX_SPEED: f32 = 16.0;
/// Speed presets offered by the combo box.
pub const SPEED_PRESETS: [f32; 6] = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0];
/// Largest terrain texture the view will upload.
pub const MAX_GRID_DIM: usize = 256;
/// Closest camera zoom.
pub const MIN_ZOOM: f32 = 0.55;
/// Farthest camera zoom.
pub const MAX_ZOOM: f32 = 8.0;

const DEFAULT_DT: f32 = 1.0 / 60.0;

/// Pure tick scheduler and metrics for the live world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveSim {
    pub running: bool,
    pub speed: f32,
    accumulator: f32,
    /// World tick shown in the metrics row.
    pub tick: u32,
    /// Ticks actually stepped on the previous frame.
    pub last_ticks: u32,
    /// Wall-clock milliseconds spent stepping the previous frame.
    pub last_step_ms: f64,
}

impl LiveSim {
    /// A paused clock at `1.0x`.
    pub fn new() -> Self {
        Self::with_running(false)
    }

    /// A clock that starts in the requested state at `1.0x`.
    pub fn with_running(running: bool) -> Self {
        Self {
            running,
            speed: 1.0,
            accumulator: 0.0,
            tick: 0,
            last_ticks: 0,
            last_step_ms: 0.0,
        }
    }

    /// Toggles Start/Pause. Pausing drops the fraction of a tick that was
    /// already accumulated, so resuming does not burst.
    pub fn toggle(&mut self) {
        self.running = !self.running;
        if !self.running {
            self.accumulator = 0.0;
            self.last_ticks = 0;
        }
    }

    /// Number of ticks to step for a frame of `dt` seconds.
    ///
    /// The result is always in `0..=MAX_TICKS_PER_FRAME`. While paused the
    /// accumulator is cleared and zero ticks are returned.
    pub fn advance(&mut self, dt: f32) -> u32 {
        if !self.running {
            self.accumulator = 0.0;
            self.last_ticks = 0;
            return 0;
        }
        let dt = if dt.is_finite() {
            dt.clamp(0.0, 0.1)
        } else {
            0.0
        };
        self.accumulator += dt * BASE_TICKS_PER_SEC * clamp_speed(self.speed);
        let mut ticks = self.accumulator.floor() as u32;
        if ticks > MAX_TICKS_PER_FRAME {
            ticks = MAX_TICKS_PER_FRAME;
            self.accumulator = 0.0;
        } else {
            self.accumulator -= ticks as f32;
        }
        self.last_ticks = ticks;
        ticks
    }

    /// Records the result of a stepping frame.
    pub fn record(&mut self, ticks: u32, elapsed_ms: f64) {
        self.tick = self.tick.saturating_add(ticks);
        self.last_ticks = ticks;
        self.last_step_ms = if elapsed_ms.is_finite() {
            elapsed_ms.max(0.0)
        } else {
            0.0
        };
    }

    /// Clears the clock and the last-frame metrics. Keeps running/speed.
    pub fn reset_clock(&mut self) {
        self.accumulator = 0.0;
        self.tick = 0;
        self.last_ticks = 0;
        self.last_step_ms = 0.0;
    }
}

impl Default for LiveSim {
    fn default() -> Self {
        Self::new()
    }
}

/// Pure zoom/pan camera for the world canvas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub zoom: f32,
    pub pan: Vec2,
}

impl Camera {
    pub fn new() -> Self {
        Self {
            zoom: 1.0,
            pan: Vec2::ZERO,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Multiplies zoom by `factor` and clamps it to
    /// [`MIN_ZOOM`]`..=`[`MAX_ZOOM`]. Non-finite factors are ignored.
    pub fn zoom_by(&mut self, factor: f32) {
        if factor.is_finite() && factor > 0.0 {
            self.zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        }
    }

    /// Clamps pan so the world can never be dragged completely off canvas.
    pub fn clamp_pan(&mut self, rect: Rect) {
        let limit = Vec2::new(rect.width(), rect.height()) * 0.75;
        self.pan.x = self.pan.x.clamp(-limit.x, limit.x);
        self.pan.y = self.pan.y.clamp(-limit.y, limit.y);
    }
}

impl Default for Camera {
    fn default() -> Self {
        Self::new()
    }
}

/// Screen mapping for the world grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldTransform {
    /// Screen pixels per world cell.
    pub scale: f32,
    /// Screen position of world coordinate `(0, 0)`.
    pub origin: Pos2,
}

impl WorldTransform {
    /// Fits a `world_w × world_h` torus into `rect`, centered, scaled by the
    /// camera zoom and offset by its pan.
    pub fn fit(world_w: usize, world_h: usize, rect: Rect, camera: Camera) -> Self {
        let w = world_w.max(1) as f32;
        let h = world_h.max(1) as f32;
        let zoom = if camera.zoom.is_finite() {
            camera.zoom.clamp(MIN_ZOOM, MAX_ZOOM)
        } else {
            1.0
        };
        let fit = (rect.width() / w).min(rect.height() / h) * 0.94;
        let scale = (fit * zoom).max(0.01);
        let center = rect.center() + camera.pan;
        let origin = center - Vec2::new(w * scale, h * scale) * 0.5;
        Self { scale, origin }
    }

    /// Screen position of a world point in cell units.
    pub fn point(&self, x: f32, y: f32) -> Pos2 {
        self.origin + Vec2::new(x * self.scale, y * self.scale)
    }

    /// Screen rect covered by the world.
    pub fn world_rect(&self, world_w: usize, world_h: usize) -> Rect {
        Rect::from_min_size(
            self.origin,
            Vec2::new(
                world_w.max(1) as f32 * self.scale,
                world_h.max(1) as f32 * self.scale,
            ),
        )
    }
}

/// Clamps a speed multiplier into the supported range, replacing junk values
/// with `1.0`.
pub fn clamp_speed(speed: f32) -> f32 {
    if speed.is_finite() {
        speed.clamp(MIN_SPEED, MAX_SPEED)
    } else {
        1.0
    }
}

/// Number of agent markers actually drawn for a population of `population`.
pub fn draw_cap(population: usize) -> usize {
    population.min(MAX_DRAW_AGENTS)
}

/// Terrain colour for one world cell.
///
/// Fertility shows as green intensity, stored food brightens the cell, and
/// hazards mix in red. Water and barren ground keep their own dark colours.
pub fn cell_color(food: f32, capacity: f32, hazard: f32, water: bool, barren: bool) -> Color32 {
    if water {
        return Color32::from_rgb(13, 30, 52);
    }
    if barren {
        return Color32::from_rgb(36, 33, 30);
    }
    let fert = if capacity.is_finite() {
        capacity.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let food = if food.is_finite() {
        (food / FOOD_CAP).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let hazard = if hazard.is_finite() {
        hazard.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let r = 18.0 + 18.0 * fert + 90.0 * hazard;
    let g = 30.0 + 92.0 * fert + 55.0 * food;
    let b = 26.0 + 30.0 * fert * (1.0 - 0.6 * hazard);
    Color32::from_rgb(
        r.clamp(0.0, 255.0) as u8,
        g.clamp(0.0, 255.0) as u8,
        b.clamp(0.0, 255.0) as u8,
    )
}

/// Trait-based marker colour: fast agents cool towards cyan, slow ones warm
/// towards amber, and low energy dims the marker.
pub fn agent_color(agent: &AgentView) -> Color32 {
    let speed = trait_unit(agent.speed);
    let metabolism = trait_unit(agent.metabolism);
    let energy = agent.energy_fraction();
    let r = agent_jitter(agent) * 70.0 + speed * 150.0 + 40.0;
    let g = 205.0 - metabolism * 55.0 + speed * 20.0;
    let b = 235.0 - speed * 145.0;
    let fade = 0.45 + 0.55 * energy;
    Color32::from_rgb(
        (r * fade).clamp(0.0, 255.0) as u8,
        (g * fade).clamp(0.0, 255.0) as u8,
        (b * fade).clamp(0.0, 255.0) as u8,
    )
}

/// Marker radius in screen pixels for a world scale.
pub fn agent_radius(scale: f32) -> f32 {
    if scale.is_finite() {
        (scale * 0.34).clamp(0.9, 4.2)
    } else {
        1.0
    }
}

/// `agent speed` display string.
pub fn format_speed(speed: f32) -> String {
    let speed = clamp_speed(speed);
    if (speed - speed.round()).abs() < 1e-3 {
        format!("{speed:.0}x")
    } else {
        format!("{speed:.2}x")
    }
}

/// `route` display string.
pub fn format_route(route: LabRoute) -> &'static str {
    match route {
        LabRoute::Gpu => "GPU",
        LabRoute::Cpu => "CPU",
    }
}

/// Millisecond display used by the performance chip.
pub fn format_ms(ms: f64) -> String {
    if !ms.is_finite() || ms < 0.0 {
        "n/a".to_string()
    } else if ms < 10.0 {
        format!("{ms:.2} ms")
    } else {
        format!("{ms:.1} ms")
    }
}

/// Compact population/terrain summary used by tests and the status row.
#[allow(dead_code)]
pub fn format_status(tick: u32, population: usize, drawn: usize, route: LabRoute, ms: f64) -> String {
    format!(
        "t{tick} | pop {population} | drawn {} | {} | {}",
        draw_cap(drawn.min(population)),
        format_route(route),
        format_ms(ms)
    )
}

fn trait_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn agent_jitter(agent: &AgentView) -> f32 {
    // A deterministic per-agent jitter keeps a dense crowd from looking flat.
    ((agent.id ^ agent.lineage) & 0xff) as f32 / 255.0
}

/// Live panel state: core, clock, camera and cached drawing resources.
pub struct LabWorldView {
    core: Option<LabCore>,
    sim: LiveSim,
    camera: Camera,
    seed: u64,
    agents: usize,
    views: Vec<AgentView>,
    grid_texture: Option<TextureHandle>,
    /// Tick of the terrain currently uploaded; `None` forces a rebuild.
    grid_tick: Option<u32>,
    grid_size: (usize, usize),
    /// Reused RGBA scratch for the terrain texture.
    grid_rgba: Vec<u8>,
    last_drawn: usize,
    last_route: LabRoute,
    gpu_available: bool,
}

impl Default for LabWorldView {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)]
impl LabWorldView {
    /// Creates an auto-running, core-less view. The world is built lazily the
    /// first time the panel is drawn, so app startup never pays for a GPU
    /// probe it does not need.
    pub fn new() -> Self {
        Self {
            core: None,
            sim: LiveSim::with_running(true),
            camera: Camera::new(),
            seed: DEFAULT_SEED,
            agents: DEFAULT_AGENTS,
            views: Vec::new(),
            grid_texture: None,
            grid_tick: None,
            grid_size: (WORLD_W, WORLD_H),
            grid_rgba: Vec::new(),
            last_drawn: 0,
            last_route: LabRoute::Cpu,
            gpu_available: false,
        }
    }

    pub fn is_running(&self) -> bool {
        self.sim.running
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn agents(&self) -> usize {
        self.agents
    }

    /// Live world tick (0 before the first step).
    pub fn tick(&self) -> u32 {
        self.sim.tick
    }

    pub fn last_drawn(&self) -> usize {
        self.last_drawn
    }

    pub fn route(&self) -> LabRoute {
        self.last_route
    }

    /// Number of ticks the last frame stepped.
    pub fn last_frame_ticks(&self) -> u32 {
        self.sim.last_ticks
    }

    /// Rebuilds the core from the current seed/agent controls. Deterministic:
    /// the same seed and agent count always produce the same opening state.
    pub fn reset(&mut self) {
        let config = CoreConfig {
            seed: self.seed,
            agents: self.agents.clamp(MIN_AGENTS, MAX_AGENTS),
            ticks: 0,
            world_w: WORLD_W,
            world_h: WORLD_H,
            food_density: 0.4,
            mutation: 0.08,
            hidden: LIVE_HIDDEN,
            // The bridge still serves the identical CPU reference when no
            // adapter exists; the status row reports the real route.
            use_gpu: true,
            report_every: 10,
        };
        let core = LabCore::new(config);
        self.last_route = core.route();
        self.gpu_available = core.gpu_available();
        self.core = Some(core);
        self.sim.reset_clock();
        self.views.clear();
        self.grid_tick = None;
        self.last_drawn = 0;
        self.camera.reset();
    }

    fn ensure_core(&mut self) {
        if self.core.is_none() {
            self.reset();
        }
    }

    /// Converts the frame delta into bounded ticks, steps the core and records
    /// the wall-clock cost.
    pub fn step_frame(&mut self, dt: f32) {
        self.ensure_core();
        let ticks = self.sim.advance(dt);
        if ticks == 0 {
            if let Some(core) = &self.core {
                self.last_route = core.route();
                self.gpu_available = core.gpu_available();
            }
            return;
        }
        let started = Instant::now();
        let mut stepped = 0u32;
        for _ in 0..ticks {
            let Some(core) = self.core.as_mut() else {
                break;
            };
            core.step();
            stepped += 1;
            if started.elapsed().as_secs_f64() * 1000.0 >= STEP_BUDGET_MS {
                break;
            }
        }
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        self.sim.record(stepped, elapsed_ms);
        if let Some(core) = &self.core {
            self.last_route = core.route();
            self.gpu_available = core.gpu_available();
        }
    }

    /// One explicit tick, independent of the scheduler. Pauses first so the
    /// frame scheduler cannot add more.
    pub fn step_once(&mut self) {
        self.ensure_core();
        self.sim.running = false;
        self.sim.accumulator = 0.0;
        let started = Instant::now();
        if let Some(core) = self.core.as_mut() {
            core.step();
        }
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        self.sim.record(1, elapsed_ms);
        if let Some(core) = &self.core {
            self.last_route = core.route();
            self.gpu_available = core.gpu_available();
        }
    }

    fn sync_views(&mut self) {
        self.views.clear();
        let Some(core) = &self.core else {
            self.last_drawn = 0;
            return;
        };
        core.write_agent_views(&mut self.views, MAX_DRAW_AGENTS);
        self.last_drawn = self.views.len();
        self.last_route = core.route();
        self.gpu_available = core.gpu_available();
    }

    fn refresh_grid(&mut self, ctx: &egui::Context) {
        let Some(core) = &self.core else {
            return;
        };
        let tick = core.tick();
        if self.grid_tick == Some(tick) {
            return;
        }
        let world = core.world();
        let w = world.width().min(MAX_GRID_DIM).max(1);
        let h = world.height().min(MAX_GRID_DIM).max(1);
        let rgba = &mut self.grid_rgba;
        rgba.clear();
        rgba.reserve(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                let color = cell_color(
                    world.food_at(x as i32, y as i32),
                    world.capacity_at(x as i32, y as i32),
                    world.hazard_at(x as i32, y as i32),
                    world.is_water(x as i32, y as i32),
                    world.is_barren(x as i32, y as i32),
                );
                rgba.extend_from_slice(&[color.r(), color.g(), color.b(), 255]);
            }
        }
        let image = ColorImage::from_rgba_unmultiplied([w, h], rgba);
        match &mut self.grid_texture {
            Some(tex) => tex.set(image, TextureOptions::NEAREST),
            None => {
                self.grid_texture =
                    Some(ctx.load_texture("lab_live_world_grid", image, TextureOptions::NEAREST));
            }
        }
        self.grid_size = (w, h);
        self.grid_tick = Some(tick);
    }

    /// Draws the full RESEARCH card: controls, metrics and the live canvas.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.ui_with_height(ui, 360.0);
    }

    fn ui_with_height(&mut self, ui: &mut egui::Ui, height: f32) {
        theme::section_card(ui, "Live world", theme::TEAL, |ui| {
            self.controls(ui);
            let ctx = ui.ctx().clone();
            let dt = ctx.input(|input| {
                if input.stable_dt.is_finite() && input.stable_dt > 0.0 {
                    input.stable_dt
                } else {
                    DEFAULT_DT
                }
            });
            self.step_frame(dt);
            self.sync_views();
            self.refresh_grid(&ctx);
            if self.sim.running {
                ctx.request_repaint_after(Duration::from_millis(16));
            }
            self.metrics(ui);
            self.canvas(ui, height);
        });
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let mut rebuild = false;
        let mut manual_step = false;
        ui.horizontal_wrapped(|ui| {
            let running = self.sim.running;
            let label = if running { "Pause" } else { "Start" };
            if theme::toolbar_button(ui, label, running).clicked() {
                self.sim.toggle();
                if self.sim.running {
                    self.ensure_core();
                }
            }
            if theme::toolbar_button(ui, "Step", false).clicked() {
                manual_step = true;
            }
            if theme::toolbar_button(ui, "Reset", false).clicked() {
                rebuild = true;
            }

            ui.separator();
            let mut speed = self.sim.speed;
            egui::ComboBox::from_id_salt("lab_live_world_speed")
                .width(64.0)
                .selected_text(format_speed(speed))
                .show_ui(ui, |ui| {
                    for preset in SPEED_PRESETS {
                        ui.selectable_value(&mut speed, preset, format_speed(preset));
                    }
                });
            self.sim.speed = clamp_speed(speed);

            ui.separator();
            ui.label(
                RichText::new("seed")
                    .size(theme::FONT_CAPTION)
                    .color(theme::TEXT_FAINT),
            );
            let mut seed = self.seed;
            let seed_changed = ui
                .add(
                    egui::DragValue::new(&mut seed)
                        .speed(1.0)
                        .max_decimals(0),
                )
                .changed();
            if seed_changed && seed != self.seed {
                self.seed = seed;
                rebuild = true;
            }

            ui.label(
                RichText::new("agents")
                    .size(theme::FONT_CAPTION)
                    .color(theme::TEXT_FAINT),
            );
            let mut agents = self.agents;
            let agents_changed = ui
                .add(
                    egui::DragValue::new(&mut agents)
                        .range(MIN_AGENTS..=MAX_AGENTS)
                        .speed(1.0),
                )
                .changed();
            if agents_changed {
                let clamped = agents.clamp(MIN_AGENTS, MAX_AGENTS);
                if clamped != self.agents {
                    self.agents = clamped;
                    rebuild = true;
                }
            }
        });

        if rebuild {
            self.reset();
        }
        if manual_step {
            self.step_once();
        }
    }

    fn metrics(&self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            theme::chip(ui, &format!("TICK {}", self.sim.tick), theme::TEXT_DIM);
            let population = self.core.as_ref().map(LabCore::population).unwrap_or(0);
            theme::chip(
                ui,
                &format!("POP {}", population),
                theme::TEXT,
            );
            theme::chip(
                ui,
                &format!("DRAWN {}", draw_cap(self.last_drawn.min(population))),
                theme::CYAN,
            );
            theme::chip(
                ui,
                &format!("ROUTE {}", format_route(self.last_route)),
                if self.last_route.is_gpu() {
                    theme::GREEN
                } else {
                    theme::AMBER
                },
            );
            if self.gpu_available {
                theme::chip(ui, "GPU READY", theme::GREEN);
            }
            theme::chip(ui, &format_ms(self.sim.last_step_ms), theme::TEAL);
            theme::chip(
                ui,
                &format!("{}/frame", self.sim.last_ticks),
                theme::TEXT_FAINT,
            );
        });
    }

    fn canvas(&mut self, ui: &mut egui::Ui, height: f32) {
        let ctx = ui.ctx().clone();
        let size = Vec2::new(ui.available_width().max(240.0), height);
        let (response, painter) = ui.allocate_painter(size, Sense::click_and_drag());
        let rect = response.rect;
        painter.rect_filled(rect, 4.0, theme::BG_INSET);

        if response.dragged() {
            self.camera.pan += response.drag_delta();
        }
        if response.hovered() {
            let scroll = ctx.input(|input| input.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                self.camera.zoom_by(1.0 + scroll * 0.0015);
            }
        }
        self.camera.clamp_pan(rect);

        let (world_w, world_h) = self.grid_size;
        let transform = WorldTransform::fit(world_w, world_h, rect, self.camera);
        let world_rect = transform.world_rect(world_w, world_h);

        if let Some(texture) = &self.grid_texture {
            painter.image(
                texture.id(),
                world_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }

        // Agents are drawn after the terrain, capped at MAX_DRAW_AGENTS.
        let limit = draw_cap(self.views.len());
        for agent in self.views.iter().take(limit) {
            let pos = transform.point(agent.x + 0.5, agent.y + 0.5);
            if !rect.contains(pos) {
                continue;
            }
            let color = agent_color(agent);
            let radius = agent_radius(transform.scale);
            painter.circle_filled(pos, radius, color);
            // A faint core makes dense clusters readable without another pass.
            if radius > 1.8 {
                painter.circle_filled(pos, radius * 0.4, Color32::WHITE.gamma_multiply(0.25));
            }
        }

        painter.rect_stroke(
            rect,
            4.0,
            Stroke::new(1.0, theme::STROKE),
            StrokeKind::Inside,
        );

        // Keep a small legend inside the canvas so the colour meaning is clear.
        painter.text(
            rect.left_bottom() + Vec2::new(8.0, -8.0),
            egui::Align2::LEFT_BOTTOM,
            "fertility · food · hazard",
            egui::FontId::monospace(9.0),
            theme::TEXT_FAINT,
        );
        painter.text(
            rect.right_bottom() + Vec2::new(-8.0, -8.0),
            egui::Align2::RIGHT_BOTTOM,
            format!("{}x", self.camera.zoom),
            egui::FontId::monospace(9.0),
            theme::TEXT_FAINT,
        );

        if let Some(core) = &self.core {
            if core.population() == 0 {
                painter.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "EXTINCT — reset or change seed",
                    egui::FontId::monospace(11.0),
                    theme::RED,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config(seed: u64, agents: usize) -> CoreConfig {
        CoreConfig {
            seed,
            agents,
            ticks: 0,
            world_w: 24,
            world_h: 24,
            food_density: 0.4,
            mutation: 0.1,
            hidden: 4,
            use_gpu: false,
            report_every: 10,
        }
    }

    #[test]
    fn formatting_is_stable() {
        assert_eq!(format_speed(1.0), "1x");
        assert_eq!(format_speed(0.5), "0.50x");
        assert_eq!(format_speed(f32::NAN), "1x");
        assert_eq!(format_route(LabRoute::Cpu), "CPU");
        assert_eq!(format_route(LabRoute::Gpu), "GPU");
        assert_eq!(format_ms(0.423), "0.42 ms");
        assert_eq!(format_ms(12.34), "12.3 ms");
        assert_eq!(format_ms(f64::NAN), "n/a");
        assert_eq!(
            format_status(2, 10, 7, LabRoute::Cpu, 0.5),
            "t2 | pop 10 | drawn 7 | CPU | 0.50 ms"
        );
        // The draw cap is echoed, never the raw count.
        assert!(format_status(2, 10_000, 5_000, LabRoute::Gpu, 1.0).contains("drawn 1000"));
    }

    #[test]
    fn start_pause_and_bounded_tick_schedule() {
        let mut sim = LiveSim::new();
        assert!(!sim.running);
        assert_eq!(sim.advance(1.0), 0, "paused never ticks");

        sim.toggle();
        assert!(sim.running);
        let mut total = 0;
        for _ in 0..120 {
            let ticks = sim.advance(1.0 / 60.0);
            assert!(ticks <= MAX_TICKS_PER_FRAME);
            total += ticks;
        }
        // ~2 seconds at 30 ticks/second, with at most 8 per frame.
        assert!((55..=65).contains(&total), "unexpected tick total {total}");

        sim.speed = MAX_SPEED;
        for _ in 0..120 {
            let ticks = sim.advance(1.0 / 60.0);
            assert_eq!(ticks, MAX_TICKS_PER_FRAME, "speed clamps at the frame cap");
        }

        // A huge dt cannot cause a catch-up burst.
        assert_eq!(sim.advance(10.0), MAX_TICKS_PER_FRAME);

        sim.toggle();
        assert!(!sim.running);
        assert_eq!(sim.advance(1.0), 0);
        assert_eq!(sim.last_ticks, 0);
    }

    #[test]
    fn draw_cap_is_bounded() {
        assert_eq!(draw_cap(0), 0);
        assert_eq!(draw_cap(MIN_AGENTS), MIN_AGENTS);
        assert_eq!(draw_cap(5_000), MAX_DRAW_AGENTS);
        assert_eq!(draw_cap(usize::MAX), MAX_DRAW_AGENTS);

        let core = LabCore::new(test_config(3, 700));
        let views = core.agent_views(usize::MAX);
        assert_eq!(views.len(), 700, "below the cap everything is visible");
        assert!(views.len() <= crate::lab_core::MAX_AGENT_VIEWS);
        assert_eq!(views[0].x.fract(), 0.0);

        let core = LabCore::new(test_config(4, 1_000));
        let views = core.agent_views(MAX_DRAW_AGENTS);
        assert_eq!(views.len(), MAX_DRAW_AGENTS);
        assert!(views.iter().all(|v| v.x >= 0.0 && v.y >= 0.0));
    }

    #[test]
    fn reset_is_deterministic() {
        let a = LabCore::new(test_config(21, 320));
        let b = LabCore::new(test_config(21, 320));
        let va = a.agent_views(MAX_DRAW_AGENTS);
        let vb = b.agent_views(MAX_DRAW_AGENTS);
        assert_eq!(va, vb, "same seed + count must open identically");
        assert_eq!(a.world().total_food(), b.world().total_food());

        let mut view = LabWorldView::new();
        view.seed = 21;
        view.agents = 320;
        view.reset();
        let first = view.views_snapshot_for_test();
        view.sim.tick = 0;
        view.reset();
        let second = view.views_snapshot_for_test();
        assert_eq!(first, second);
        assert_eq!(view.tick(), 0);
        assert_eq!(view.last_drawn(), 320.min(MAX_DRAW_AGENTS));

        // Different seeds must diverge.
        view.seed = 22;
        view.reset();
        assert_ne!(first, view.views_snapshot_for_test());
    }

    #[test]
    fn world_fit_keeps_world_centered_and_scaled() {
        let rect = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(400.0, 300.0));
        let camera = Camera::new();
        let t = WorldTransform::fit(WORLD_W, WORLD_H, rect, camera);
        assert!(t.scale > 0.0);
        let world = t.world_rect(WORLD_W, WORLD_H);
        assert!(rect.contains(world.center()));
        assert!((world.center() - rect.center()).length() < 1e-3);

        // Corners map inside the canvas at default zoom.
        assert!(rect.contains(t.point(0.0, 0.0)));
        assert!(rect.contains(t.point(WORLD_W as f32, WORLD_H as f32)));

        // Zoom in keeps the world centered and grows the scale.
        let mut zoomed = camera;
        zoomed.zoom_by(2.0);
        let t2 = WorldTransform::fit(WORLD_W, WORLD_H, rect, zoomed);
        assert!(t2.scale > t.scale);
        assert!((t2.world_rect(WORLD_W, WORLD_H).center() - rect.center()).length() < 1e-3);
    }

    #[test]
    fn camera_zoom_is_clamped() {
        let mut camera = Camera::new();
        assert_eq!(camera.zoom, 1.0);
        camera.zoom_by(1_000.0);
        assert_eq!(camera.zoom, MAX_ZOOM);
        camera.zoom_by(0.00001);
        assert_eq!(camera.zoom, MIN_ZOOM);
        camera.zoom_by(f32::NAN);
        assert_eq!(camera.zoom, MIN_ZOOM);
        camera.reset();
        assert_eq!(camera, Camera::new());

        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(100.0, 100.0));
        camera.pan = Vec2::new(10_000.0, -10_000.0);
        camera.clamp_pan(rect);
        assert!(camera.pan.x.abs() <= 75.0);
        assert!(camera.pan.y.abs() <= 75.0);
    }

    #[test]
    fn terrain_colors_distinguish_water_barren_fertile_and_hazard() {
        let water = cell_color(0.0, 0.0, 0.0, true, false);
        let barren = cell_color(0.0, 0.0, 0.0, false, true);
        let fertile = cell_color(0.0, 0.9, 0.0, false, false);
        let hazard = cell_color(0.0, 0.9, 1.0, false, false);
        assert_ne!(water, barren);
        assert_ne!(barren, fertile);
        assert!(fertile.g() > fertile.r());
        assert!(hazard.r() > fertile.r());
        assert_ne!(cell_color(1.0, 1.0, 0.0, false, false), fertile);
    }

    #[test]
    fn agent_color_tracks_traits_and_energy() {
        let mut agent = AgentView {
            id: 1,
            lineage: 1,
            x: 0.0,
            y: 0.0,
            energy: crate::lab_core::ENERGY_CAP,
            speed: 0.0,
            sensor_range: 0.5,
            metabolism: 0.0,
            fertility: 0.5,
            aggression: 0.0,
            curiosity: 0.0,
        };
        let slow = agent_color(&agent);
        agent.speed = 1.0;
        let fast = agent_color(&agent);
        assert_ne!(slow, fast);
        assert!(fast.b() < slow.b(), "fast agents shift towards warm");

        agent.energy = 0.0;
        let hungry = agent_color(&agent);
        assert_ne!(fast, hungry, "low energy dims the marker");
        assert!(agent_radius(0.0) >= 0.9);
        assert!(agent_radius(1e9) <= 4.2);
    }

    #[test]
    fn status_route_reports_gpu_availability() {
        let core = LabCore::new(test_config(5, 32));
        assert!(!core.gpu_available());
        assert_eq!(core.route(), LabRoute::Cpu);
        assert_eq!(format_route(core.route()), "CPU");
    }
}

#[cfg(test)]
impl LabWorldView {
    /// Test-only helper: a bounded snapshot of the current frame's agents.
    fn views_snapshot_for_test(&mut self) -> Vec<AgentView> {
        self.sync_views();
        self.views.clone()
    }
}
