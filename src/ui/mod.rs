pub mod actor_anim;
pub mod pixel_fx;
pub mod appearance;
mod arabic;
pub mod design_editor;
pub mod gpu_panel;
pub mod icon_atlas;
mod inspector_panels;
mod interior_view;
mod modern_city;
mod space_art;
mod free_env;
pub mod lab_dashboard;
pub mod lab_view;
pub mod lab_world_view;
mod left_panel;
mod lineage;
pub mod livestock_sprites;
pub mod map_screen;
pub(crate) mod menu;
pub mod outfit_variants;
pub mod pixel_sprites;
mod remnants_panel;
pub mod render_world;
pub mod systems_panels;
pub mod settings_panel;
pub mod space_icons;
pub mod space_panel;
mod tech_tree;
mod theme;

use crate::audio::{AudioEngine, AudioSettings, SimAudioCounters, SoundId};
use crate::sim::beings::BeingSnapshot;
use crate::sim::brain::{
    Discovery, NeuralBrain, NodeKind, INPUT_LABELS, NUM_INPUTS, NUM_OUTPUTS, OUTPUT_LABELS,
};
use crate::sim::fauna::{SpatialGrid, Species};
use crate::sim::hazards::DisasterKind;
use crate::sim::planet::{MapOverlay, GRID_H, GRID_W, TEX_H, TEX_W};
use crate::sim::planetary_map::{PLANETARY_H, PLANETARY_TEX_H, PLANETARY_TEX_W, PLANETARY_W};
use crate::sim::save_slots::{self, SaveSlot};
use crate::sim::solar_system::BodyKind;
use crate::sim::tech::{TechEra, TechId};
use crate::sim::terrain_25d::{sample_column, SunLight};
use crate::sim::tutorial::{
    TutorialEvent, TutorialObjective, TutorialProbe, TutorialState,
};
use crate::sim::world_map::{ZoomTier, MAX_DEEP_ZOOM};
use crate::sim::Simulation;
use eframe::egui::{
    self, Color32, ColorImage, Pos2, Rect, RichText, Stroke, TextureHandle, TextureOptions, Vec2,
};
use actor_anim::{
    citizen_view, CitizenAnimInput, PoseStabilizer, WildlifePoseStabilizer,
};
use glam::{DVec2, Vec3};
use icon_atlas::IconAtlas;
use menu::MenuSettings;
use outfit_variants::{OutfitEnvironment, OutfitStabilizer, Season};
use pixel_sprites::SpriteAtlas;
use rand::Rng;
use render_world::{
    context_color, draw_building_interiors, draw_caravans, draw_carcasses, draw_combat_vfx,
    draw_courtship, draw_disasters, draw_earth_liftoffs, draw_humanoids, draw_infiltration_agents,
    draw_close_ground, draw_offworld_surface, draw_public_life, draw_street_lamps,
    draw_terrain_25d, draw_trees, draw_water_shimmer, draw_villages_and_buildings,
    draw_weather_ground_overlay, draw_weather_overlay, draw_wildlife,
};

const UV_NORMAL: Rect = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    SolarSystem,
    Map,
    EarthSurface,
    BodySurface,
    TechTree,
    Lab,
}

impl ViewMode {
    fn icon_id(self) -> &'static str {
        match self {
            ViewMode::SolarSystem => "ui/view/solar_system",
            ViewMode::Map => "ui/hud/map",
            ViewMode::EarthSurface => "ui/view/earth_surface",
            ViewMode::BodySurface => "ui/view/body_surface",
            ViewMode::TechTree => "ui/view/tech_tree",
            ViewMode::Lab => "ui/inspector/tech",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InspectorTab {
    Entity,
    Language,
    Civilization,
    Tech,
    Space,
    Events,
    Chronicle,
    Systems,
}

impl InspectorTab {
    /// Stable per-tab scroll identity. The inspector reuses one ScrollArea;
    /// without a distinct salt, switching from a long tab to a short one kept
    /// the previous offset and opened the new tab halfway down.
    fn scroll_key(self) -> &'static str {
        match self {
            InspectorTab::Entity => "inspector_scroll_entity",
            InspectorTab::Language => "inspector_scroll_language",
            InspectorTab::Civilization => "inspector_scroll_civilization",
            InspectorTab::Tech => "inspector_scroll_tech",
            InspectorTab::Space => "inspector_scroll_space",
            InspectorTab::Events => "inspector_scroll_events",
            InspectorTab::Chronicle => "inspector_scroll_chronicle",
            InspectorTab::Systems => "inspector_scroll_systems",
        }
    }

    fn icon_id(self) -> &'static str {
        match self {
            InspectorTab::Entity => "ui/inspector/entity",
            InspectorTab::Language => "ui/inspector/language",
            InspectorTab::Civilization => "ui/inspector/civilization",
            InspectorTab::Tech => "ui/inspector/tech",
            InspectorTab::Space => "ui/inspector/space",
            InspectorTab::Events => "ui/inspector/events",
            InspectorTab::Chronicle => "ui/inspector/chronicle",
            InspectorTab::Systems => "ui/item_class/manufactured",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AppScreen {
    Menu,
    Playing,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MenuIcon {
    NewWorld,
    Tutorial,
    Continue,
    SaveSlots,
    Settings,
    Exit,
}

impl MenuIcon {
    fn icon_id(self) -> &'static str {
        match self {
            MenuIcon::NewWorld => "ui/menu/new_world",
            // Reuse the verified tech-flask glyph: the tutorial is a guided
            // research/observation tour and the atlas has no dedicated slot.
            MenuIcon::Tutorial => "ui/inspector/tech",
            MenuIcon::Continue => "ui/menu/continue",
            MenuIcon::SaveSlots => "ui/menu/save_slots",
            MenuIcon::Settings => "ui/menu/settings",
            MenuIcon::Exit => "ui/menu/exit",
        }
    }
}

/// Owned snapshot of the selected/leading tribe's research picture. Keeping it
/// owned lets the inspector and tech screen render without borrowing the whole
/// simulation while the player clicks target buttons.
struct TechFocusSnapshot {
    tribe_id: u32,
    name: String,
    era: TechEra,
    completed: usize,
    target: Option<TechId>,
    active: Option<TechId>,
    target_progress: f32,
    target_missing: Vec<String>,
    ready: Vec<TechId>,
    waiting: Vec<(TechId, String)>,
    locked_count: usize,
}

/// Pending destructive action, armed by the first click and executed by the
/// second one. Kept on the app so the confirmation survives a repaint.
#[derive(Clone, PartialEq, Eq)]
enum SaveConfirm {
    Overwrite(String),
    Delete(String),
}

enum SavePanelAction {
    SaveNew,
    Overwrite(String),
    Delete(String),
}

fn world_checkpoint_path() -> std::path::PathBuf {
    crate::sim::persistence::default_path().with_file_name("world.bin")
}

/// One cheap counter snapshot per frame. Only monotonic totals are needed;
/// [`crate::audio::AudioWatcher`] does the de-duplication.
fn sim_audio_counters(sim: &Simulation) -> SimAudioCounters {
    let completed_buildings = sim
        .civ
        .tribes
        .iter()
        .flat_map(|tribe| tribe.buildings.iter())
        .filter(|building| building.construction_left <= 0.0)
        .count() as u64;
    SimAudioCounters {
        births: sim.beings.total_births,
        deaths: sim.beings.total_deaths,
        wars: sim.conflict.total_wars_declared,
        raids: sim.civ.social_stats.raids,
        discoveries: sim.beings.innovation.total_discoveries,
        launches: sim.space.total_launches,
        completed_buildings,
    }
}

// ---------------------------------------------------------------------------
// Language inspector view models
// ---------------------------------------------------------------------------

/// One invented sound under a meaning, with the evidence the inspector shows.
#[derive(Clone, Debug, PartialEq)]
struct LexiconWord {
    sound: String,
    speakers: u32,
    uses: u32,
    confidence: f32,
}

/// Every sound the active citizens use for one situation. `total_uses` counts
/// all of them, including words hidden by the per-meaning display cap, so the
/// group order stays honest when only the top three forms are drawn.
#[derive(Clone, Debug, PartialEq)]
struct MeaningGroup {
    meaning: String,
    total_uses: u64,
    words: Vec<LexiconWord>,
}

#[derive(Default)]
struct WordTally {
    speakers: u32,
    uses: u32,
    confidence: f32,
}

/// Group private lexicons by the situation a sound was used in. The meaning is
/// the context, not the form, so the same sound can legitimately appear under
/// two meanings. Groups are ordered by real uses; each keeps its best-attested
/// `max_words_per_meaning` forms.
fn group_lexicon_by_meaning(
    lexicons: &[crate::sim::proto_language::ProtoLexicon],
    max_words_per_meaning: usize,
) -> Vec<MeaningGroup> {
    use std::collections::{HashMap, HashSet};

    if max_words_per_meaning == 0 {
        return Vec::new();
    }

    // (meaning, sound) -> evidence. Count each citizen once per pair even if
    // its lexicon contains the same association twice.
    let mut tallies: HashMap<(String, String), WordTally> = HashMap::new();
    for lex in lexicons {
        let mut seen: HashSet<(String, String)> = HashSet::new();
        for entry in &lex.entries {
            let key = (entry.context.describe(), entry.sound.text());
            let tally = tallies.entry(key.clone()).or_default();
            if seen.insert(key) {
                tally.speakers = tally.speakers.saturating_add(1);
            }
            tally.uses = tally.uses.saturating_add(entry.uses);
            tally.confidence = tally.confidence.max(entry.confidence);
        }
    }

    let mut by_meaning: HashMap<String, Vec<LexiconWord>> = HashMap::new();
    for ((meaning, sound), tally) in tallies {
        by_meaning.entry(meaning).or_default().push(LexiconWord {
            sound,
            speakers: tally.speakers,
            uses: tally.uses,
            confidence: tally.confidence,
        });
    }

    let mut groups: Vec<MeaningGroup> = by_meaning
        .into_iter()
        .map(|(meaning, mut words)| {
            let total_uses = words.iter().map(|word| u64::from(word.uses)).sum();
            words.sort_by(|a, b| {
                b.uses
                    .cmp(&a.uses)
                    .then_with(|| b.speakers.cmp(&a.speakers))
                    .then_with(|| b.confidence.total_cmp(&a.confidence))
                    .then_with(|| a.sound.cmp(&b.sound))
            });
            words.truncate(max_words_per_meaning);
            MeaningGroup {
                meaning,
                total_uses,
                words,
            }
        })
        .collect();
    groups.sort_by(|a, b| {
        b.total_uses
            .cmp(&a.total_uses)
            .then_with(|| a.meaning.cmp(&b.meaning))
    });
    groups
}

/// Two-line view model for one recent utterance. `sentence` is a
/// forward-compatible slot: today the simulation stores only the invented
/// sound, so the inspector passes `None`; a later dialogue merge can pass the
/// sentence without changing the meaning/listener lines.
#[derive(Clone, Debug, PartialEq)]
struct ConversationRow {
    headline: String,
    sentence: Option<String>,
    detail: String,
}

fn conversation_row(
    speaker: &str,
    sound: &str,
    meaning: &str,
    listeners: u16,
    year: f64,
    sentence: Option<&str>,
) -> ConversationRow {
    let sentence = sentence
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_owned);
    let listener_word = if listeners == 1 {
        "listener"
    } else {
        "listeners"
    };
    ConversationRow {
        headline: format!("{}: \"{}\"", speaker.trim(), sound.trim()),
        sentence,
        detail: format!(
            "meaning: {} | heard by {} {} | year {:.1}",
            meaning.trim(),
            listeners,
            listener_word,
            year
        ),
    }
}

/// Newest first, capped so the simple view stays short. Empty input gives an
/// empty list and the caller draws its own empty-state caption.
fn recent_conversation_rows(
    lines: &std::collections::VecDeque<crate::sim::beings::SpokenLine>,
    max_rows: usize,
) -> Vec<ConversationRow> {
    lines
        .iter()
        .rev()
        .take(max_rows)
        .map(|line| {
            conversation_row(
                &line.speaker,
                &line.sound,
                &line.meaning,
                line.listeners,
                line.year,
                None,
            )
        })
        .collect()
}

pub struct GenesisApp {
    screen: AppScreen,
    menu_cfg: MenuSettings,
    menu_settings_open: bool,
    /// In-game accessibility settings window (top-bar SETTINGS / F1).
    settings_open: bool,
    /// Last style pass actually written to egui; avoids restyling every frame.
    applied_ui: Option<settings_panel::UiFingerprint>,
    menu_saves_open: bool,
    menu_save_slots: Vec<SaveSlot>,
    menu_saves_loaded: bool,
    menu_save_name: String,
    menu_save_confirm: Option<SaveConfirm>,
    menu_save_status: Option<(String, bool)>,
    /// True once a real world has been launched or loaded. The menu keeps the
    /// last world in memory, so manual saves must not capture the idle preview.
    world_in_progress: bool,
    current_slot: Option<String>,
    menu_preview_seed: u64,
    pub sim: Simulation,
    pub view_mode: ViewMode,
    inspector_tab: InspectorTab,

    // Solar system camera
    solar_center: DVec2,
    solar_zoom: f64,
    /// Smoothed camera targets so panning and zooming ease instead of snapping.
    solar_center_target: DVec2,
    solar_zoom_target: f64,
    follow_earth: bool,
    selected_body_idx: Option<usize>,

    /// Full-planet strategic map (layers, cached texture, camera).
    map: map_screen::MapScreen,

    // Planet surface camera
    earth_center: Vec2,
    earth_zoom: f32,
    earth_fit_pending: bool,
    /// Size of the visible surface viewport in world tiles. Updated by the
    /// central map draw and consumed by the minimap's camera rectangle.
    last_world_view_tiles: Vec2,
    minimap_texture: Option<TextureHandle>,
    minimap_built_at: f64,
    minimap_seed: u64,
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
    /// Path of the most recent decision-trace CSV export, shown under the
    /// TRACE inspector card.
    trace_export_note: Option<String>,
    /// Path used by the PORTABLE MIND card for export and import.
    mind_export_path: String,
    /// Result of the most recent live mind export/import/evaluation.
    mind_transfer_note: Option<String>,

    // Visual options & textures
    overlay: MapOverlay,
    show_day_night: bool,
    show_signals_and_vision: bool,
    show_tribes: bool,
    /// REMNANTS overlay: massacre sites and ruined strategic sites today; the
    /// hook for future ruins, graves and migrant markers.
    show_remnants: bool,
    chronicle_filter: remnants_panel::ChronicleFilter,
    chronicle_search: String,
    /// Free-text filter for the compact Recent Chronicle card in the empty
    /// inspector. Kept separate from the full CHRONICLE tab's query.
    overview_chronicle_search: String,
    show_terrain_25d: bool,
    last_terrain_stats: render_world::Terrain25dStats,
    atlas: Option<SpriteAtlas>,
    /// Procedural 16x16 UI icon atlas: built once and shared by the menu, HUD
    /// and inspector so no panel re-uploads textures on repaint.
    icon_atlas: IconAtlas,
    earth_texture: Option<TextureHandle>,
    /// Unlit terrain bake, reused across day/night refreshes. Regenerating it
    /// is ~20 ms, so it only runs when the terrain itself (or the overlay)
    /// changed; the sun term is re-applied separately every refresh.
    earth_base: Vec<u8>,
    earth_lit: Vec<u8>,
    earth_base_overlay: MapOverlay,
    earth_base_day: f64,
    earth_base_valid: bool,
    earth_base_timer: f32,
    /// Smoothed CPU frame budget in milliseconds (simulation vs everything
    /// else, including UI layout and the surface texture refresh).
    frame_sim_ms: f32,
    frame_draw_ms: f32,
    body_texture: Option<TextureHandle>,
    body_texture_idx: Option<usize>,
    tex_dirty_timer: f32,
    save_timer: f32,
    offworld_dirty_timer: f32,
    last_overlay: MapOverlay,
    last_dn_state: bool,
    anim_time: f32,
    stars: Vec<(f32, f32, f32, u8)>,
    /// Cross-frame memory that keeps citizen outfits stable (disaster
    /// hysteresis + per-being change cooldown). Shared by the world pass and
    /// the inspector portrait so both resolve the same environment.
    outfits: OutfitStabilizer,
    /// Per-citizen pose memory: cross-fades idle <-> walk, work loops,
    /// court/kiss and birth/cradle without fading the gait cells themselves.
    poses: PoseStabilizer,
    /// Per-animal behaviour memory: graze/alert/run/stalk/glide/rest with
    /// hysteresis and a short cross-fade between states.
    wildlife_poses: WildlifePoseStabilizer,

    fps_smooth: f32,
    last_substeps: usize,
    tech_tree: tech_tree::TechTreeState,
    tech_notice: Option<String>,
    tech_notice_error: bool,
    /// Guided tutorial progress. Inactive in free play; only the final
    /// completion flag is persisted in `MenuSettings`.
    tutorial: TutorialState,
    /// In-game RESEARCH view: background lab runs + latest `lab_out` summary.
    lab_view: lab_view::LabView,
    /// Layered pixel design studio opened from the main menu (D).
    design_editor: design_editor::DesignEditor,
    systems: systems_panels::SystemsState,
    /// Space and colony management screen state. Shared by the SPACE tab and
    /// the detached management window so selection survives both views.
    space_panel: space_panel::SpacePanelState,
    space_open: bool,

    /// Procedural, runtime-synthesized audio. Stays silent and harmless when
    /// no output device exists.
    audio: AudioEngine,
}

impl GenesisApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        crate::startup_log("app new: start");
        theme::install_fonts(&cc.egui_ctx);
        crate::startup_log("app new: fonts installed");
        theme::apply_theme(&cc.egui_ctx);
        crate::startup_log("app new: theme applied");
        let icon_atlas = IconAtlas::build(&cc.egui_ctx);
        crate::startup_log("app new: UI icon atlas built");

        let menu_cfg = MenuSettings::load();
        crate::startup_log("app new: menu settings loaded");
        // Content is immutable after the first `defs::content()` call below.
        // Install the persisted pack selection before Simulation::new so the
        // settings.ini enable/disable state is honoured exactly once.
        if let Err(existing) =
            crate::sim::defs::set_mod_selection(menu_cfg.mod_selection())
        {
            crate::startup_log(&format!(
                "app new: content selection already set (active enabled={}); keeping it",
                existing.enabled
            ));
        }
        // Accessibility settings must reach the very first frame, not just the
        // first time the player opens the settings window.
        settings_panel::apply(&cc.egui_ctx, &menu_cfg);
        let applied_ui = Some(settings_panel::fingerprint(&menu_cfg));
        crate::startup_log("app new: accessibility settings applied");
        let initial_save_name = save_slots::suggest_name(menu_cfg.seed).to_string();
        let initial_slots = save_slots::list_slots(&save_slots::saves_dir());
        crate::startup_log("app new: save slots listed");
        crate::startup_log("app new: Simulation::new begin");
        let mut sim = Simulation::new(menu_cfg.seed);
        crate::startup_log("app new: Simulation::new done");
        // GPU compute is on by default. If no adapter can be opened the
        // accelerator stays on the CPU and the game continues unchanged.
        #[cfg(feature = "gpu")]
        {
            crate::startup_log("app new: set_gpu_enabled(true) begin");
            let info = sim.set_gpu_enabled(true);
            crate::startup_log("app new: set_gpu_enabled(true) done");
            if info.enabled {
                eprintln!(
                    "Genesis 2D: GPU compute enabled on {} ({})",
                    info.adapter.as_deref().unwrap_or("GPU"),
                    info.backend.as_deref().unwrap_or("unknown backend")
                );
            } else {
                eprintln!(
                    "Genesis 2D: GPU compute unavailable, using CPU ({})",
                    info.reason.as_deref().unwrap_or("no adapter")
                );
            }
        }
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
        crate::startup_log("app new: AudioEngine::new begin");
        let mut audio = AudioEngine::new(AudioSettings {
            enabled: menu_cfg.audio_enabled,
            volume: menu_cfg.audio_volume,
            ambient: menu_cfg.ambient_audio,
        });
        crate::startup_log("app new: AudioEngine::new done");
        audio.reset_events(sim_audio_counters(&sim));
        crate::startup_log("app new: counters reset");
        crate::startup_log("app new: constructing Self");
        let mut app = Self {
            screen: AppScreen::Menu,
            menu_cfg,
            menu_settings_open: false,
            settings_open: false,
            applied_ui,
            menu_saves_open: false,
            menu_save_slots: initial_slots,
            menu_saves_loaded: true,
            menu_save_name: initial_save_name,
            menu_save_confirm: None,
            menu_save_status: None,
            world_in_progress: false,
            current_slot: None,
            menu_preview_seed,
            sim,
            view_mode: ViewMode::SolarSystem,
            inspector_tab: InspectorTab::Entity,
            solar_center: DVec2::ZERO,
            solar_zoom: 120.0,
            solar_center_target: DVec2::ZERO,
            solar_zoom_target: 120.0,
            follow_earth: false,
            selected_body_idx: Some(3),
            map: map_screen::MapScreen::default(),
            earth_center: Vec2::new(GRID_W as f32 * 0.5, GRID_H as f32 * 0.5),
            earth_zoom: 0.95,
            last_world_view_tiles: Vec2::new(GRID_W as f32, GRID_H as f32),
            minimap_texture: None,
            minimap_built_at: f64::NEG_INFINITY,
            minimap_seed: 0,
            earth_fit_pending: true,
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
            trace_export_note: None,
            mind_export_path: String::new(),
            mind_transfer_note: None,
            overlay: MapOverlay::Biome,
            show_day_night,
            show_signals_and_vision,
            show_tribes,
            show_remnants: false,
            chronicle_filter: remnants_panel::ChronicleFilter::All,
            chronicle_search: String::new(),
            overview_chronicle_search: String::new(),
            show_terrain_25d: true,
            last_terrain_stats: render_world::Terrain25dStats::default(),
            atlas: None,
            icon_atlas,
            earth_texture: None,
            earth_base: Vec::new(),
            earth_lit: Vec::new(),
            earth_base_overlay: MapOverlay::Biome,
            earth_base_day: f64::NEG_INFINITY,
            earth_base_valid: false,
            earth_base_timer: 0.0,
            frame_sim_ms: 0.0,
            frame_draw_ms: 0.0,
            body_texture: None,
            body_texture_idx: None,
            tex_dirty_timer: 1.0,
            save_timer: 0.0,
            offworld_dirty_timer: 1.0,
            last_overlay: MapOverlay::Biome,
            last_dn_state: true,
            anim_time: 0.0,
            stars,
            outfits: OutfitStabilizer::new(),
            poses: PoseStabilizer::new(),
            wildlife_poses: WildlifePoseStabilizer::new(),
            fps_smooth: 60.0,
            last_substeps: 0,
            tech_tree: tech_tree::TechTreeState::default(),
            tech_notice: None,
            tech_notice_error: false,
            tutorial: TutorialState::default(),
            lab_view: lab_view::LabView::new(),
            design_editor: design_editor::DesignEditor::default(),
            systems: systems_panels::SystemsState::default(),
            space_panel: space_panel::SpacePanelState::default(),
            space_open: false,
            audio,
        };
        crate::startup_log("app new: complete");
        // Debug entry point for reproducing view-specific crashes headlessly.
        if std::env::var_os("GENESIS_START_SOLAR").is_some() {
            app.screen = AppScreen::Playing;
            app.view_mode = ViewMode::SolarSystem;
            app.world_in_progress = true;
            crate::startup_log("debug: starting directly in solar view");
        }
        app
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
        self.world_in_progress = true;
        self.current_slot = None;
        self.menu_save_confirm = None;
        self.menu_save_status = None;
        self.menu_save_name = save_slots::suggest_name(self.sim.seed).to_string();
        self.selected_being_id = None;
        self.selected_fauna_id = None;
        self.selected_tribe_id = None;
        self.selected_tile = None;
        self.follow_selected_being = false;
        self.menu_preview_seed = seed;
        self.inspector_tab = InspectorTab::Entity;
        self.systems = systems_panels::SystemsState::default();
        self.space_panel = space_panel::SpacePanelState::default();
        self.space_open = false;
        self.tutorial = TutorialState::default();
        self.tex_dirty_timer = 1.0;
        self.mark_earth_surface_changed();
        self.offworld_dirty_timer = 1.0;
        self.save_timer = 0.0;
        self.enter_earth_surface();
        self.screen = AppScreen::Playing;
        self.apply_audio_settings();
        // Never replay "births", "wars" and so on that the loaded world
        // inherited from a previous session.
        self.audio.reset_events(sim_audio_counters(&self.sim));
        self.persist_menu_settings();
    }

    /// Start the guided tutorial on a fresh, unlearned world. The tutorial is
    /// observational: it never issues build orders and never grants progress.
    fn launch_tutorial(&mut self) {
        self.launch_world(true);
        self.tutorial = TutorialState::tutorial_run();
        self.inspector_tab = InspectorTab::Entity;
        self.selected_being_id = None;
        // A guided run should reach its first village in tens of seconds, not
        // hours. This only changes the tutorial session's playback speed; the
        // user's saved initial speed is left alone.
        self.sim.time_scale = self.menu_cfg.initial_speed.max(200.0);
        self.sim.paused = false;
    }

    /// Read-only probe over the live world for the current tutorial objective.
    fn tutorial_probe(&self) -> TutorialProbe {
        let needs_open = self.view_mode == ViewMode::EarthSurface
            && self.inspector_tab == InspectorTab::Entity
            && self.selected_being_id.is_some();
        TutorialProbe::from_sim(
            &self.sim,
            self.selected_being_id,
            self.selected_tribe_id,
            needs_open,
        )
    }

    /// Advance the tutorial from real predicates only. This never writes to the
    /// simulation; the one persistent write is the completion flag in the
    /// settings INI.
    fn observe_tutorial(&mut self) {
        if !self.tutorial.active {
            return;
        }
        let probe = self.tutorial_probe();
        let event = self
            .tutorial
            .observe(&probe, &mut self.menu_cfg.tutorial_done);
        if event == TutorialEvent::Completed {
            self.persist_menu_settings();
        }
    }

    fn draw_tutorial_panel(&mut self, ctx: &egui::Context) {
        if !self.tutorial.panel_open
            || (!self.tutorial.active && !self.tutorial.completed)
        {
            return;
        }
        let probe = self.tutorial_probe();
        let total = TutorialState::total_objectives();
        let mut open = self.tutorial.panel_open;
        let mut restart = false;
        let mut skip = false;
        let mut free_play = false;
        let width = tutorial_card_width(ctx.screen_rect().width());
        let default_pos = Pos2::new(
            (ctx.screen_rect().center().x - width * 0.5).max(10.0),
            (ctx.screen_rect().bottom() - 300.0).max(72.0),
        );

        egui::Window::new("Tutorial")
            .id(egui::Id::new("scenario_tutorial_card"))
            .default_pos(default_pos)
            .default_width(width)
            .min_width(width)
            .max_width(width)
            .resizable(false)
            .collapsible(true)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.set_max_width(width - 10.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("GUIDED TUTORIAL")
                            .font(theme::pixel_soft_font(7.2))
                            .color(theme::CYAN),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "{} / {}",
                                (self.tutorial.objective_index + 1).min(total),
                                total
                            ))
                            .font(egui::FontId::monospace(10.0))
                            .color(theme::TEXT_DIM),
                        );
                    });
                });
                ui.add(
                    egui::ProgressBar::new(self.tutorial.progress_fraction())
                        .fill(theme::GREEN),
                );
                ui.add_space(4.0);

                if self.tutorial.completed {
                    ui.label(
                        RichText::new("Tutorial complete")
                            .size(14.0)
                            .strong()
                            .color(theme::GREEN),
                    );
                    theme::caption(
                        ui,
                        "Every objective was verified from the live simulation. You can keep playing this world in free play.",
                    );
                    ui.add_space(5.0);
                    ui.horizontal_wrapped(|ui| {
                        if theme::action_button(ui, "Continue in Free Play", theme::GREEN).clicked() {
                            free_play = true;
                        }
                        if theme::action_button(ui, "Restart Tutorial", theme::AMBER).clicked() {
                            restart = true;
                        }
                    });
                } else if let Some(objective) = self.tutorial.current_objective() {
                    ui.label(
                        RichText::new(objective.title())
                            .size(13.4)
                            .strong()
                            .color(theme::GOLD),
                    );
                    ui.label(
                        RichText::new(objective.hint())
                            .size(10.4)
                            .color(theme::TEXT_DIM),
                    );
                    ui.add_space(3.0);
                    theme::stat_row(
                        ui,
                        "Now",
                        &probe.current_value(objective),
                        if probe.objective_met(objective) {
                            theme::GREEN
                        } else {
                            theme::AMBER
                        },
                    );
                    theme::stat_row(ui, "Next", objective.next_action(), theme::CYAN);
                    if objective == TutorialObjective::StablePopulation {
                        theme::stat_row(
                            ui,
                            "Stable for",
                            &format!(
                                "{:.1} / {:.0} days",
                                self.tutorial.stable_days,
                                crate::sim::tutorial::STABLE_DAYS_REQUIRED
                            ),
                            theme::TEAL,
                        );
                    }
                    ui.add_space(5.0);
                    ui.horizontal_wrapped(|ui| {
                        if theme::action_button(ui, "Restart", theme::AMBER).clicked() {
                            restart = true;
                        }
                        if theme::action_button(ui, "Skip tutorial", theme::TEXT_DIM).clicked() {
                            skip = true;
                        }
                    });
                }
            });

        self.tutorial.panel_open = open;
        if restart {
            self.tutorial.restart(&mut self.menu_cfg.tutorial_done);
            self.persist_menu_settings();
        } else if skip {
            self.tutorial.skip();
        } else if free_play {
            self.tutorial.active = false;
            self.tutorial.panel_open = false;
        }
    }

    fn apply_audio_settings(&mut self) {
        self.audio.apply_settings(AudioSettings {
            enabled: self.menu_cfg.audio_enabled,
            volume: self.menu_cfg.audio_volume,
            ambient: self.menu_cfg.ambient_audio,
        });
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

    fn set_save_status(&mut self, message: impl Into<String>, ok: bool) {
        self.menu_save_status = Some((message.into(), ok));
    }

    fn refresh_save_slots(&mut self) {
        self.menu_save_slots = save_slots::list_slots(&save_slots::saves_dir());
        self.menu_saves_loaded = true;
    }

    /// Saves the in-memory world into a brand-new slot. Metadata is derived
    /// from the live simulation by `save_slots`, not from the preview seed.
    fn save_new_slot(&mut self) {
        if !self.world_in_progress {
            self.set_save_status("Launch or load a world before saving.", false);
            return;
        }
        self.refresh_save_slots();
        let now = save_slots::now_unix();
        let id = save_slots::new_slot_id(&self.menu_save_slots, now);
        match save_slots::save_to_slot(
            &save_slots::saves_dir(),
            &id,
            &self.menu_save_name,
            &self.sim,
            now,
        ) {
            Ok(slot) => {
                self.current_slot = Some(slot.id.clone());
                self.menu_save_name = slot.name.clone();
                self.set_save_status(format!("Saved '{}'.", slot.name), true);
                self.refresh_save_slots();
            }
            Err(err) => self.set_save_status(format!("Could not save world: {err}"), false),
        }
    }

    fn overwrite_save_slot(&mut self, id: &str) {
        if !self.world_in_progress {
            self.set_save_status("Launch or load a world before saving.", false);
            return;
        }
        self.refresh_save_slots();
        let name = self
            .menu_save_slots
            .iter()
            .find(|s| s.id == id)
            .map(|s| s.name.clone())
            .unwrap_or_else(|| self.menu_save_name.clone());
        let now = save_slots::now_unix();
        match save_slots::save_to_slot(&save_slots::saves_dir(), id, &name, &self.sim, now) {
            Ok(slot) => {
                self.current_slot = Some(slot.id.clone());
                self.set_save_status(format!("Overwrote '{}'.", slot.name), true);
                self.refresh_save_slots();
            }
            Err(err) => self.set_save_status(format!("Could not overwrite slot: {err}"), false),
        }
    }

    fn delete_save_slot(&mut self, id: &str) {
        let name = self
            .menu_save_slots
            .iter()
            .find(|s| s.id == id)
            .map(|s| s.name.clone())
            .unwrap_or_else(|| id.to_string());
        match save_slots::delete_slot(&save_slots::saves_dir(), id) {
            Ok(()) => {
                if self.current_slot.as_deref() == Some(id) {
                    self.current_slot = None;
                }
                self.set_save_status(format!("Deleted '{}'.", name), true);
                self.refresh_save_slots();
            }
            Err(err) => self.set_save_status(format!("Could not delete slot: {err}"), false),
        }
    }

    /// Loads a manual slot from the archive and enters its world immediately.
    fn load_save_slot(&mut self, id: &str) {
        let slot_name = self
            .menu_save_slots
            .iter()
            .find(|s| s.id == id)
            .map(|s| s.name.clone())
            .unwrap_or_else(|| save_slots::suggest_name(self.sim.seed).to_string());
        match save_slots::load_slot(&save_slots::saves_dir(), id) {
            Ok(sim) => {
                self.sim = sim;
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
                self.menu_cfg.seed = self.sim.seed;
                self.menu_preview_seed = self.sim.seed;
                self.inspector_tab = InspectorTab::Entity;
                self.systems = systems_panels::SystemsState::default();
                self.space_panel = space_panel::SpacePanelState::default();
                self.space_open = false;
                self.tutorial = TutorialState::default();
                self.tex_dirty_timer = 1.0;
                self.mark_earth_surface_changed();
                self.offworld_dirty_timer = 1.0;
                self.save_timer = 0.0;
                self.world_in_progress = true;
                self.current_slot = Some(id.to_string());
                self.menu_save_name = slot_name.clone();
                self.menu_save_confirm = None;
                self.enter_earth_surface();
                self.screen = AppScreen::Playing;
                self.persist_menu_settings();
                self.set_save_status(format!("Loaded '{slot_name}'."), true);
            }
            Err(err) => self.set_save_status(format!("Could not load save: {err}"), false),
        }
    }

    fn enter_earth_surface(&mut self) {
        self.view_mode = ViewMode::EarthSurface;
        self.earth_center = Vec2::new(GRID_W as f32 * 0.5, GRID_H as f32 * 0.5);
        self.earth_zoom = 0.95;
        self.earth_fit_pending = true;
        self.tex_dirty_timer = 1.0;
    }

    /// Open the strategic atlas. The camera refits on the next frame so it
    /// always accounts for the real central viewport size.
    fn enter_map(&mut self) {
        self.view_mode = ViewMode::Map;
        self.map.camera.fit_pending = true;
    }

    /// Shared zoom-in/out buttons for the top HUD. Each view keeps its own
    /// camera; the atlas is view-agnostic and only supplies the glyphs.
    fn nudge_zoom(&mut self, factor: f32) {
        let factor = factor.clamp(0.25, 4.0);
        match self.view_mode {
            ViewMode::SolarSystem => {
                self.solar_zoom_target =
                    (self.solar_zoom_target * factor as f64).clamp(18.0, 1600.0);
            }
            ViewMode::EarthSurface => {
                self.earth_zoom = (self.earth_zoom * factor).clamp(0.55, MAX_DEEP_ZOOM);
                self.earth_fit_pending = false;
            }
            ViewMode::BodySurface => {
                self.offworld_zoom = (self.offworld_zoom * factor).clamp(0.6, 14.0);
            }
            ViewMode::Map => {
                self.map.camera.zoom = (self.map.camera.zoom * factor).clamp(0.08, 12.0);
                self.map.camera.fit_pending = false;
            }
            ViewMode::TechTree | ViewMode::Lab => {}
        }
    }

    /// Jump from the atlas into the close Earth camera at a world position.
    fn focus_earth_at(&mut self, world: Vec2) {
        let x = world.x.rem_euclid(GRID_W as f32);
        let y = world.y.clamp(0.0, GRID_H as f32);
        self.earth_center = Vec2::new(x, y);
        self.earth_zoom = 6.0;
        self.earth_fit_pending = false;
        self.follow_selected_being = false;
        self.selected_building_id = None;
        self.selected_tile = Some(map_screen::tile_at(Vec2::new(x, y)));
        self.view_mode = ViewMode::EarthSurface;
        self.tex_dirty_timer = 1.0;
    }

    /// Apply a click/selection coming from the atlas or its side rail.
    fn apply_map_action(&mut self, action: map_screen::MapAction) {
        if let Some((tx, ty)) = action.select_tile {
            self.selected_tile = Some((tx.min(GRID_W - 1), ty.min(GRID_H - 1)));
            self.selected_building_id = None;
        }
        if let Some(id) = action.select_tribe {
            self.selected_tribe_id = Some(id);
            self.inspector_tab = InspectorTab::Civilization;
        }
        if let Some(world) = action.open_earth {
            self.focus_earth_at(world);
        }
    }

    /// Build a low-resolution terrain thumbnail for the minimap. The planet is
    /// static, but biomass and fire move; a 2.5-second wall-clock refresh is
    /// enough to keep the thumbnail alive without sampling 12k tiles per frame.
    fn ensure_minimap(&mut self, ctx: &egui::Context) {
        const MW: usize = 160;
        const MH: usize = 80;
        let now = ctx.input(|i| i.time);
        if self.minimap_texture.is_some()
            && self.minimap_seed == self.sim.seed
            && now - self.minimap_built_at < 2.5
        {
            return;
        }
        let planet = &self.sim.planet;
        let mut rgba = vec![0u8; MW * MH * 4];
        for y in 0..MH {
            let wy = (y as f32 + 0.5) * GRID_H as f32 / MH as f32;
            for x in 0..MW {
                let wx = (x as f32 + 0.5) * GRID_W as f32 / MW as f32;
                let idx = planet.idx_at(wx, wy);
                let biome = planet.biome[idx];
                let mut c = biome.base_color();
                if !biome.is_water() {
                    let t = planet.biomass[idx].clamp(0.0, 1.0) * 0.30;
                    c[0] = (c[0] as f32 * (1.0 - t) + 46.0 * t) as u8;
                    c[1] = (c[1] as f32 * (1.0 - t) + 108.0 * t) as u8;
                    c[2] = (c[2] as f32 * (1.0 - t) + 54.0 * t) as u8;
                }
                if planet.fire[idx] > 0.08 {
                    c = [228, 86, 58];
                }
                let o = (y * MW + x) * 4;
                rgba[o] = c[0];
                rgba[o + 1] = c[1];
                rgba[o + 2] = c[2];
                rgba[o + 3] = 255;
            }
        }
        let image = ColorImage::from_rgba_unmultiplied([MW, MH], &rgba);
        self.minimap_texture = Some(ctx.load_texture(
            "world_minimap",
            image,
            TextureOptions::NEAREST,
        ));
        self.minimap_seed = self.sim.seed;
        self.minimap_built_at = now;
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
        self.solar_zoom_target = 130.0;
        self.solar_center = DVec2::ZERO;
        self.solar_center_target = DVec2::ZERO;
        self.follow_earth = false;
    }

    /// Camera target for the inspector interior view: selected building, then
    /// selected being, then the leading village. The panel does the interior
    /// reveal; the camera only frames the lot at close range.
    fn focus_interior_panel(&mut self) {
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
            self.earth_zoom = 18.0;
            self.follow_selected_being = false;
            self.inspector_tab = InspectorTab::Entity;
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

    /// The planet itself was replaced (new seed / loaded save), so the cached
    /// unlit bake must be rebuilt before the next surface frame.
    fn mark_earth_surface_changed(&mut self) {
        self.tex_dirty_timer = 1.0;
        self.earth_base_valid = false;
    }

    fn update_earth_texture(&mut self, ctx: &egui::Context, dt: f32) {
        self.tex_dirty_timer += dt;
        self.earth_base_timer += dt;
        let settings_changed =
            self.overlay != self.last_overlay || self.show_day_night != self.last_dn_state;
        // A frozen world with an unchanged overlay cannot change a single texel;
        // skipping the refresh keeps a paused game at idle CPU cost. A pending
        // planet swap still has to bake through.
        if self.earth_texture.is_some()
            && !settings_changed
            && self.sim.paused
            && self.earth_base_valid
        {
            return;
        }
        if self.earth_texture.is_some() && !settings_changed && self.tex_dirty_timer < 0.1 {
            return;
        }
        self.tex_dirty_timer = 0.0;
        self.last_overlay = self.overlay;
        self.last_dn_state = self.show_day_night;

        let dn_base = if !self.show_day_night {
            0.0
        } else if self.sim.time_scale <= 1.0 {
            1.0
        } else {
            (1.0 - ((self.sim.time_scale - 1.0) / 3.0) as f32).clamp(0.0, 1.0)
        };
        // Soften the baked night darkening when the camera is close, so
        // ground detail, citizens and buildings stay readable.
        let dn_strength = dn_base * night_zoom_softening(self.earth_zoom);
        let days = self.sim.elapsed_days;
        // The terrain art only shifts when biomass, temperature, roads, rivers
        // or the overlay change. Re-baking is the ~17 ms step, so keep it on a
        // slow cadence (and rate-limit it at high warp); the sun term below is
        // cheap and still refreshes at 10 Hz.
        let base_stale = !self.earth_base_valid
            || self.overlay != self.earth_base_overlay
            || days - self.earth_base_day >= 2.0;
        let force_base = !self.earth_base_valid || self.overlay != self.earth_base_overlay;
        let mut rebaked = false;
        if base_stale && (force_base || self.earth_base_timer >= 0.5) {
            if self.earth_base.len() != TEX_W * TEX_H * 4 {
                self.earth_base.resize(TEX_W * TEX_H * 4, 255);
            }
            self.sim
                .planet
                .render_rgba_into(0.0, 0.0, self.overlay, &mut self.earth_base);
            self.earth_base_overlay = self.overlay;
            self.earth_base_day = days;
            self.earth_base_valid = true;
            self.earth_base_timer = 0.0;
            rebaked = true;
        }
        // With day/night off the lit image is just the base; nothing new to
        // upload unless the bake itself changed.
        if !rebaked && !settings_changed && dn_strength <= 0.01 && self.earth_texture.is_some() {
            return;
        }
        if self.earth_lit.len() != TEX_W * TEX_H * 4 {
            self.earth_lit.resize(TEX_W * TEX_H * 4, 255);
        }
        crate::sim::planet::Planet::apply_day_night_light(
            &self.earth_base,
            &mut self.earth_lit,
            self.sim.solar.earth_day_angle,
            dn_strength,
        );
        let img =
            ColorImage::from_rgba_unmultiplied([TEX_W, TEX_H], &self.earth_lit);
        // Linear sampling for the terrain only: the baked map is two texels
        // per tile, so NEAREST magnified one flat tile colour into a visible
        // square grid at close zoom. Sprites, fonts and UI icons stay NEAREST.
        match &mut self.earth_texture {
            Some(tex) => tex.set(img, TextureOptions::LINEAR),
            None => {
                self.earth_texture =
                    Some(ctx.load_texture("earth_surface", img, TextureOptions::LINEAR));
            }
        }
    }

    fn update_offworld_textures(&mut self, ctx: &egui::Context, dt: f32) {
        self.offworld_dirty_timer += dt;
        if self.body_texture_idx == Some(self.surface_body_idx) && self.offworld_dirty_timer < 0.25
        {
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
        let frame_start = std::time::Instant::now();
        if self.atlas.is_none() {
            self.atlas = Some(SpriteAtlas::build(ctx));
        }

        // A single comparison keeps the hot path cheap: the style is only
        // rebuilt when a display/accessibility value actually changed.
        settings_panel::apply_if_changed(ctx, &self.menu_cfg, &mut self.applied_ui);
        if self.screen == AppScreen::Playing
            && ctx.input(|i| i.key_pressed(egui::Key::F1))
            && !ctx.wants_keyboard_input()
        {
            self.settings_open = !self.settings_open;
        }

        let dt = ctx.input(|i| i.unstable_dt).clamp(0.001, 0.1);
        self.anim_time += dt;
        // Bounded outfit memory: only kicks in on very large, long-lived
        // populations and never touches recently drawn citizens.
        self.outfits.prune(self.sim.elapsed_days);
        // Pose blends live for 0.14 s; anything unseen for a minute is stale.
        self.poses.prune(self.anim_time, 60.0);
        self.wildlife_poses.prune(self.anim_time, 60.0);

        if self.screen == AppScreen::Menu {
            self.draw_menu(ctx);
            if self.design_editor.is_open() {
                self.design_editor.ui(ctx);
            }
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

        let sim_started = std::time::Instant::now();
        self.last_substeps = self.sim.advance(dt);
        // Combat effects are presentation-only and age in real seconds, not
        // simulated days, so pauses and warp speed do not freeze or stretch
        // their visual lifetime.
        self.sim.conflict.vfx.tick(dt);
        let sim_ms = sim_started.elapsed().as_secs_f32() * 1000.0;
        // Research experiments run off-thread; this only drains the result
        // channel and never blocks the render loop.
        self.lab_view.poll();
        // Event-driven cues: at most one sound per category per frame, with
        // per-sound cooldowns so high warp speeds stay listenable.
        self.audio.observe(sim_audio_counters(&self.sim));
        self.observe_tutorial();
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
            ViewMode::SolarSystem | ViewMode::TechTree | ViewMode::Lab | ViewMode::Map => {}
        }

        // Top Bar
        egui::TopBottomPanel::top("top_bar")
            .frame(
                egui::Frame::NONE
                    .fill(theme::BG_PANEL)
                    .inner_margin(egui::Margin::symmetric(12, 7)),
            )
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let (accent, _) =
                        ui.allocate_exact_size(Vec2::new(3.0, 26.0), egui::Sense::hover());
                    ui.painter().rect_filled(accent, 0.0, theme::GOLD);
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new("GENESIS 2D")
                                .font(theme::pixel_font(13.0))
                                .color(theme::GOLD),
                        );
                        ui.label(
                            RichText::new("NEURAL CIVILIZATION LAB")
                                .font(theme::pixel_soft_font(6.4))
                                .color(theme::TEXT_FAINT),
                        );
                    });
                    ui.add_space(10.0);
                    theme::badge(
                        ui,
                        if self.sim.paused {
                            "SIM PAUSED"
                        } else {
                            "SIM LIVE"
                        },
                        if self.sim.paused {
                            theme::AMBER
                        } else {
                            theme::GREEN
                        },
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if self.menu_cfg.show_fps {
                            theme::badge(
                                ui,
                                &format!("{:.0} FPS", self.fps_smooth),
                                if self.fps_smooth >= 45.0 {
                                    theme::GREEN
                                } else if self.fps_smooth >= 25.0 {
                                    theme::AMBER
                                } else {
                                    theme::RED
                                },
                            );
                            ui.add_space(4.0);
                        }
                        let muted = !self.menu_cfg.audio_enabled;
                        if theme::tab(ui, muted, if muted { "MUTED" } else { "SOUND" })
                            .on_hover_text("Mute or unmute procedural sound effects (volume in the menu settings)")
                            .clicked()
                        {
                            self.menu_cfg.audio_enabled = !self.menu_cfg.audio_enabled;
                            self.apply_audio_settings();
                            self.persist_menu_settings();
                            if self.menu_cfg.audio_enabled {
                                self.audio.play(SoundId::UiClick);
                            }
                        }
                        if theme::tab_icon(
                            ui,
                            self.sim.paused,
                            if self.sim.paused { "RESUME" } else { "PAUSE" },
                            self.icon_atlas.icon_ref(if self.sim.paused {
                                "ui/hud/play"
                            } else {
                                "ui/hud/pause"
                            }),
                        )
                        .on_hover_text("Pause or resume the simulation (Space)")
                        .clicked()
                        {
                            self.sim.paused = !self.sim.paused;
                            self.audio.play(SoundId::UiClick);
                        }
                        if theme::tab_icon(
                            ui,
                            self.tutorial.panel_open
                                && (self.tutorial.active || self.tutorial.completed),
                            "GUIDE",
                            self.icon_atlas.icon_ref("ui/inspector/tech"),
                        )
                        .on_hover_text("Show or hide the guided tutorial card")
                        .clicked()
                        {
                            self.tutorial.panel_open = !self.tutorial.panel_open;
                            self.audio.play(SoundId::UiClick);
                        }
                        if theme::tab_icon(
                            ui,
                            self.settings_open,
                            "SETTINGS",
                            self.icon_atlas.icon_ref("ui/menu/settings"),
                        )
                        .on_hover_text(
                            "Display, accessibility and keybindings (F1)",
                        )
                        .clicked()
                        {
                            self.settings_open = !self.settings_open;
                            self.audio.play(SoundId::UiClick);
                        }
                        if theme::icon_button_icon(
                            ui,
                            self.icon_atlas.icon_ref("ui/hud/save"),
                            "S",
                            "Save the running world to a new archive slot",
                        )
                        .clicked()
                        {
                            self.save_new_slot();
                            self.audio.play(SoundId::UiClick);
                        }
                        if theme::icon_button_icon(
                            ui,
                            self.icon_atlas.icon_ref("ui/hud/load"),
                            "L",
                            "Open the save archive and load a world",
                        )
                        .clicked()
                        {
                            let _ = self.sim.save_world(world_checkpoint_path());
                            let _ = self.sim.save_learning();
                            self.remember_runtime_settings();
                            self.sim.paused = true;
                            self.menu_saves_open = true;
                            self.screen = AppScreen::Menu;
                            self.audio.play(SoundId::UiClick);
                        }
                        if theme::tab_icon(
                            ui,
                            false,
                            "MENU",
                            self.icon_atlas.icon_ref("ui/menu/exit"),
                        )
                        .on_hover_text("Save learning and return to the main menu")
                        .clicked()
                        {
                            let _ = self.sim.save_world(world_checkpoint_path());
                            let _ = self.sim.save_learning();
                            self.remember_runtime_settings();
                            self.sim.paused = true;
                            self.screen = AppScreen::Menu;
                            self.audio.play(SoundId::UiClick);
                        }
                    });
                });

                ui.add_space(3.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                    let gpu = self.sim.gpu_info();
                    theme::badge(
                        ui,
                        gpu_panel::status_chip_label(&gpu),
                        gpu_panel::tone_color(gpu_panel::status_tone(&gpu)),
                    )
                    .on_hover_text(
                        gpu_panel::adapter_text(&gpu, 48),
                    );
                    let save_ok = self
                        .menu_save_status
                        .as_ref()
                        .map(|(_, ok)| *ok)
                        .unwrap_or(true);
                    theme::badge(
                        ui,
                        settings_panel::save_status_label(self.world_in_progress, save_ok),
                        if save_ok { theme::GREEN } else { theme::RED },
                    );
                    theme::badge(
                        ui,
                        &settings_panel::autosave_label(60.0 - self.save_timer),
                        theme::TEAL,
                    );
                    hud_rule(ui);
                    hud_group_label(ui, "TIME", theme::GOLD);
                    let years = self.sim.years();
                    let day_in_year = self.sim.elapsed_days % 365.25;
                    ui.label(
                        RichText::new(format!(
                            "YR {:04}  ·  DAY {:05.1}  ·  TICK {}",
                            years.floor() as u64,
                            day_in_year,
                            self.sim.total_ticks
                        ))
                        .font(egui::FontId::monospace(10.2))
                        .color(theme::TEXT),
                    );
                    hud_rule(ui);
                    hud_group_label(ui, "VIEW", theme::CYAN);
                    if theme::tab_icon(
                        ui,
                        self.view_mode == ViewMode::SolarSystem,
                        "SOLAR",
                        self.icon_atlas
                            .icon_ref(ViewMode::SolarSystem.icon_id()),
                    )
                    .clicked()
                    {
                        self.enter_solar_system();
                    }
                    if theme::tab_icon(
                        ui,
                        self.view_mode == ViewMode::EarthSurface,
                        "EARTH",
                        self.icon_atlas
                            .icon_ref(ViewMode::EarthSurface.icon_id()),
                    )
                    .clicked()
                    {
                        self.enter_earth_surface();
                    }
                    if theme::tab_icon(
                        ui,
                        self.space_open,
                        "COLONIES",
                        self.icon_atlas.icon_ref("ui/inspector/space"),
                    )
                    .on_hover_text(
                        "Open space and colony management: bodies, travel windows, \
                         readiness, stockpiles and launch orders",
                    )
                    .clicked()
                    {
                        self.space_open = !self.space_open;
                    }
                    if theme::tab_icon(
                        ui,
                        self.view_mode == ViewMode::Map,
                        "MAP",
                        self.icon_atlas.icon_ref(ViewMode::Map.icon_id()),
                    )
                    .on_hover_text("Full-planet strategic atlas with toggleable layers")
                    .clicked()
                    {
                        self.enter_map();
                    }
                    if theme::tab_icon(
                        ui,
                        self.view_mode == ViewMode::TechTree,
                        "TECH",
                        self.icon_atlas.icon_ref("ui/view/tech_tree"),
                    )
                    .on_hover_text("Open the institutional technology DAG")
                    .clicked()
                    {
                        self.view_mode = ViewMode::TechTree;
                        self.tech_notice = None;
                        self.tech_tree.reset();
                    }
                    if theme::tab_icon(
                        ui,
                        self.view_mode == ViewMode::Lab,
                        "RESEARCH",
                        self.icon_atlas.icon_ref("ui/inspector/tech"),
                    )
                    .on_hover_text("In-game headless lab: GPU route and experiment runs")
                    .clicked()
                    {
                        self.view_mode = ViewMode::Lab;
                    }
                    ui.add_space(4.0);
                    if theme::icon_button_icon(
                        ui,
                        self.icon_atlas.icon_ref("ui/hud/zoom_out"),
                        "-",
                        "Zoom out (mouse wheel also works)",
                    )
                    .clicked()
                    {
                        self.nudge_zoom(0.8);
                    }
                    if theme::icon_button_icon(
                        ui,
                        self.icon_atlas.icon_ref("ui/hud/zoom_in"),
                        "+",
                        "Zoom in (mouse wheel also works)",
                    )
                    .clicked()
                    {
                        self.nudge_zoom(1.25);
                    }
                    let mut chosen_surface = None;
                    ui.menu_button("SURFACES", |ui| {
                        ui.set_min_width(170.0);
                        ui.label(
                            RichText::new("OFF-WORLD SURFACES")
                                .font(theme::pixel_soft_font(7.4))
                                .color(theme::TEXT_FAINT),
                        );
                        ui.separator();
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
                    })
                    .response
                    .on_hover_text("Open a surveyed planet or moon surface");
                    if let Some(idx) = chosen_surface {
                        self.enter_body_surface(idx);
                    }
                    ui.menu_button("LAYERS", |ui| {
                        ui.set_min_width(210.0);
                        ui.label(
                            RichText::new("MAP OVERLAY")
                                .font(theme::pixel_soft_font(7.4))
                                .color(theme::TEXT_FAINT),
                        );
                        ui.separator();
                        let mut chosen = None;
                        for (overlay, label) in [
                            (MapOverlay::Biome, "Biomes"),
                            (MapOverlay::Temperature, "Temperature"),
                            (MapOverlay::Biomass, "Biomass"),
                        ] {
                            if ui
                                .selectable_label(self.overlay == overlay, label)
                                .clicked()
                            {
                                chosen = Some(overlay);
                                ui.close_menu();
                            }
                        }
                        if let Some(overlay) = chosen {
                            self.overlay = overlay;
                        }
                        ui.separator();
                        ui.label(
                            RichText::new("VISIBLE LAYERS")
                                .font(theme::pixel_soft_font(7.4))
                                .color(theme::TEXT_FAINT),
                        );
                        ui.separator();
                        ui.checkbox(&mut self.show_tribes, "Villages & buildings");
                        ui.checkbox(&mut self.show_remnants, "Remnants & massacre sites");
                        ui.checkbox(&mut self.show_signals_and_vision, "Speech & vision");
                        ui.checkbox(&mut self.show_terrain_25d, "2.5D relief");
                        ui.checkbox(&mut self.show_day_night, "Day / night cycle");
                    })
                    .response
                    .on_hover_text("Map overlay and visible simulation layers");
                    hud_rule(ui);
                    hud_group_label(ui, "WARP", theme::TEAL);
                    for &(label, speed) in &[
                        ("1x", 0.2),
                        ("10x", 2.0),
                        ("50x", 10.0),
                        ("250x", 50.0),
                        ("1000x", 200.0),
                        ("5000x", 1000.0),
                        ("25000x", 5000.0),
                    ] {
                        let selected =
                            !self.sim.paused && (self.sim.time_scale - speed).abs() < 0.01;
                        let speed_icon = if speed <= 2.0 {
                            "ui/hud/speed_1"
                        } else if speed <= 50.0 {
                            "ui/hud/speed_2"
                        } else {
                            "ui/hud/speed_3"
                        };
                        if theme::tab_icon(
                            ui,
                            selected,
                            label,
                            self.icon_atlas.icon_ref(speed_icon),
                        )
                        .on_hover_text(format!("{:.2} days per real second", speed))
                        .clicked()
                        {
                            self.sim.paused = false;
                            self.sim.time_scale = speed;
                        }
                    }
                });

                // Hairline with a gold brand tick, painted after layout so it
                // spans the real panel width at every DPI.
                let bottom = ui.min_rect().bottom() + 5.0;
                let left = ui.max_rect().left();
                let right = ui.max_rect().right();
                ui.painter().line_segment(
                    [Pos2::new(left, bottom), Pos2::new(right, bottom)],
                    Stroke::new(1.0, theme::STROKE_DIM),
                );
                ui.painter().line_segment(
                    [Pos2::new(left, bottom), Pos2::new(left + 120.0, bottom)],
                    Stroke::new(1.0, theme::GOLD.gamma_multiply(0.6)),
                );
            });

        // Bottom status bar
        egui::TopBottomPanel::bottom("status_bar")
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgb(7, 11, 19))
                    .inner_margin(egui::Margin::symmetric(12, 4)),
            )
            .show(ctx, |ui| {
                let detail = status_bar_detail(ctx.screen_rect().width());
                ui.horizontal(|ui| {
                    let mode = match self.view_mode {
                        ViewMode::SolarSystem => "ORBITAL VIEW",
                        ViewMode::Map => "STRATEGIC MAP",
                        ViewMode::EarthSurface => "EARTH SURFACE",
                        ViewMode::BodySurface => "PLANETARY SURFACE",
                        ViewMode::TechTree => "TECHNOLOGY DAG",
                        ViewMode::Lab => "RESEARCH LAB",
                    };
                    theme::badge(ui, mode, theme::CYAN);
                    if detail != StatusBarDetail::Minimal {
                        let hint = if detail == StatusBarDetail::Full {
                            "SPACE pause  ·  DRAG pan  ·  WHEEL zoom  ·  CLICK inspect"
                        } else {
                            "SPACE pause  ·  DRAG pan  ·  WHEEL zoom"
                        };
                        ui.label(
                            RichText::new(hint)
                                .font(theme::pixel_soft_font(6.6))
                                .color(theme::TEXT_FAINT),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let stamp = if detail == StatusBarDetail::Full {
                            format!(
                                "AUTOSAVE 60s  ·  v{}  ·  SEED {}",
                                env!("CARGO_PKG_VERSION"),
                                self.sim.seed
                            )
                        } else {
                            format!("v{}  ·  SEED {}", env!("CARGO_PKG_VERSION"), self.sim.seed)
                        };
                        ui.label(
                            RichText::new(theme::truncate_middle(&stamp, 72))
                                .font(egui::FontId::monospace(9.2))
                                .color(theme::TEXT_FAINT),
                        );
                    });
                });
            });

        // Accessibility settings window. Kept outside the side panels so it
        // floats above the world at every viewport size.
        let settings_changed =
            settings_panel::show_window(ctx, &mut self.menu_cfg, &mut self.settings_open);
        if settings_changed {
            self.menu_cfg.normalize();
            settings_panel::apply(ctx, &self.menu_cfg);
            self.applied_ui = Some(settings_panel::fingerprint(&self.menu_cfg));
            self.persist_menu_settings();
        }

        // Space and colony management window, opened from the top bar. The
        // SPACE inspector tab renders the same panel inline.
        if self.space_open {
            let mut open = self.space_open;
            egui::Window::new("Space & Colony Management")
                .id(egui::Id::new("space_management_window"))
                .open(&mut open)
                .default_width(620.0)
                .min_width(380.0)
                .max_height(ctx.screen_rect().height() * 0.82)
                .resizable(true)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("space_management_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            space_panel::show(
                                ui,
                                &mut self.sim,
                                &mut self.space_panel,
                                self.selected_tribe_id,
                            );
                        });
                });
            self.space_open = open;
        }

        let narrow_panels = ctx.screen_rect().width() < 900.0;

        // Left Panel: the atlas owns the rail while it is open; every other
        // view keeps the normal system telemetry.
        let mut map_action = None;
        if self.view_mode == ViewMode::Map {
            egui::SidePanel::left("map_controls_panel")
                .default_width(if narrow_panels { 218.0 } else { 286.0 })
                .width_range(if narrow_panels {
                    190.0..=250.0
                } else {
                    240.0..=360.0
                })
                .frame(theme::panel_frame())
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("map_controls_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            map_action = Some(self.map.controls(
                                ui,
                                &self.sim,
                                self.selected_tile,
                                self.selected_tribe_id,
                            ));
                        });
                });
        } else {
            egui::SidePanel::left("telemetry_panel")
                .default_width(if narrow_panels { 200.0 } else { 260.0 })
                .width_range(if narrow_panels {
                    170.0..=240.0
                } else {
                    220.0..=360.0
                })
                .frame(theme::panel_frame())
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        left_panel::show(ui, self);
                    });
                });
        }
        if let Some(action) = map_action {
            self.apply_map_action(action);
        }

        // Right Panel
        egui::SidePanel::right("inspector_panel")
            .default_width(if narrow_panels { 220.0 } else { 300.0 })
            .width_range(if narrow_panels {
                190.0..=280.0
            } else {
                260.0..=420.0
            })
            .frame(theme::panel_frame())
            .show(ctx, |ui| {
                // Never let a long space/report value widen the inspector past
                // its dock; wrapping is handled per row below.
                ui.set_max_width(ui.available_width());
                let scroll_key = match self.view_mode {
                    ViewMode::EarthSurface => self.inspector_tab.scroll_key(),
                    ViewMode::Map => "inspector_scroll_map",
                    ViewMode::SolarSystem => "inspector_scroll_solar",
                    ViewMode::BodySurface => "inspector_scroll_body",
                    ViewMode::TechTree => "inspector_scroll_tech_tree",
                    ViewMode::Lab => "inspector_scroll_lab",
                };
                egui::ScrollArea::vertical()
                    .id_salt(scroll_key)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                    let mode_label = match self.view_mode {
                        ViewMode::SolarSystem => "ORBITAL CONSOLE",
                        ViewMode::Map => "PLANETARY ATLAS",
                        ViewMode::EarthSurface => "PLANETARY LAB",
                        ViewMode::BodySurface => "PLANETARY LAB",
                        ViewMode::TechTree => "RESEARCH DIRECTORATE",
                        ViewMode::Lab => "HEADLESS RESEARCH LAB",
                    };
                    menu_panel_header(ui, "SCIENTIFIC INSPECTOR", mode_label, theme::CYAN);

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
                                    theme::content_heading(ui, body.name);
                                    // Authored body portrait; moons animate from
                                    // the 60-frame lunar atlas just like the map.
                                    if body.kind != BodyKind::AsteroidBelt {
                                        let (preview, _) = ui.allocate_exact_size(
                                            Vec2::splat(86.0),
                                            egui::Sense::hover(),
                                        );
                                        ui.painter().circle_filled(
                                            preview.center(),
                                            38.0,
                                            Color32::from_rgba_unmultiplied(12, 20, 38, 180),
                                        );
                                        if body.has_rings {
                                            draw_ring_arc(
                                                ui.painter(),
                                                preview.center(),
                                                42.0,
                                                0.38,
                                                2.0,
                                                Color32::from_rgba_unmultiplied(232, 214, 168, 150),
                                                false,
                                            );
                                        }
                                        let art = space_art::SpaceArt::get(ui.ctx());
                                        if let Some(authored) = art.body_art(
                                            idx,
                                            body.name,
                                            body.kind,
                                            self.anim_time,
                                        ) {
                                            solar_shaded_disc(
                                                ui.painter(),
                                                Some(authored.texture),
                                                authored.uv,
                                                preview.center(),
                                                34.0,
                                                Vec2::ZERO,
                                                body.color,
                                                authored.tint,
                                            );
                                        } else {
                                            let fallback = self
                                                .atlas
                                                .as_ref()
                                                .and_then(|a| a.planets.get(idx))
                                                .map(|t| t.id());
                                            solar_shaded_disc(
                                                ui.painter(),
                                                fallback,
                                                UV_NORMAL,
                                                preview.center(),
                                                30.0,
                                                Vec2::ZERO,
                                                body.color,
                                                Color32::WHITE,
                                            );
                                        }
                                        if body.has_rings {
                                            draw_ring_arc(
                                                ui.painter(),
                                                preview.center(),
                                                42.0,
                                                0.38,
                                                2.2,
                                                Color32::from_rgba_unmultiplied(244, 228, 184, 190),
                                                true,
                                            );
                                        }
                                    }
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
                                        theme::content_heading(ui, "Off-World Colonies");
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
                                                "Stock: O2 {:.0} | water {:.0} | food {:.0} | fuel {:.0} | parts {:.0} | {:.0} d",
                                                c.oxygen,
                                                c.water,
                                                c.food,
                                                c.fuel,
                                                c.parts,
                                                c.supply_days_left()
                                            ));
                                        }
                                    }
                                }
                            } else {
                                ui.label("Click any planet or moon to inspect.");
                            }

                            ui.add_space(8.0);
                            self.draw_space_panel(ui);
                        }
                        ViewMode::Map => {
                            self.map.inspector(
                                ui,
                                &self.sim,
                                self.selected_tile,
                                self.selected_tribe_id,
                            );
                        }
                        ViewMode::TechTree => self.draw_tech_side_panel(ui),
                        ViewMode::Lab => {
                            let gpu = self.sim.gpu_info();
                            self.lab_view.inspector(ui, &gpu);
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
                                    let label = format!(
                                        "{} — {} tiles | avg {:.0}% | max {:.0}%",
                                        r.kind.name(),
                                        r.tiles,
                                        r.avg_richness * 100.0,
                                        r.max_richness * 100.0
                                    );
                                    let icon = icon_atlas::resource_id(r.kind.name())
                                        .and_then(|id| self.icon_atlas.icon_ref(id));
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 4.0;
                                        if let Some(tex) = icon {
                                            ui.add(
                                                egui::Image::new(tex)
                                                    .fit_to_exact_size(Vec2::splat(12.0)),
                                            );
                                        }
                                        ui.small(label);
                                    });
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
                            self.draw_space_panel(ui);
                        }
                        ViewMode::EarthSurface => {
                            ui.horizontal_wrapped(|ui| {
                                if theme::action_button(ui, "☀ Solar System", theme::AMBER).clicked() {
                                    self.enter_solar_system();
                                }
                                if theme::action_button(ui, "Full Map", theme::CYAN).clicked() {
                                    self.follow_selected_being = false;
                                    self.earth_center = Vec2::new(GRID_W as f32 * 0.5, GRID_H as f32 * 0.5);
                                    self.earth_zoom = 0.95;
                                }
                            });
                            ui.add_space(5.0);
                            egui::Frame::NONE
                                .fill(theme::BG_INSET)
                                .stroke(Stroke::new(1.0, theme::STROKE_DIM))
                                .corner_radius(egui::CornerRadius::same(4))
                                .inner_margin(egui::Margin::symmetric(4, 3))
                                .show(ui, |ui| {
                                    ui.spacing_mut().button_padding = Vec2::new(6.0, 4.0);
                                    ui.spacing_mut().item_spacing.x = 3.0;
                                    ui.horizontal_wrapped(|ui| {
                                        for (tab, label) in [
                                            (InspectorTab::Entity, "CITIZEN"),
                                            (InspectorTab::Language, "LEXICON"),
                                            (InspectorTab::Civilization, "SOCIETY"),
                                            (InspectorTab::Tech, "TECH"),
                                            (InspectorTab::Space, "SPACE"),
                                            (InspectorTab::Events, "EVENTS"),
                                            (InspectorTab::Chronicle, "CHRONICLE"),
                                            (InspectorTab::Systems, "SYSTEMS"),
                                        ] {
                                            if theme::tab_icon(
                                                ui,
                                                self.inspector_tab == tab,
                                                label,
                                                self.icon_atlas.icon_ref(tab.icon_id()),
                                            )
                                            .clicked()
                                            {
                                                self.inspector_tab = tab;
                                            }
                                        }
                                    });
                                });
                            ui.add_space(2.0);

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
                                            let idx = self
                                                .sim
                                                .fauna
                                                .ids
                                                .iter()
                                                .position(|&id| id == fid)
                                                .unwrap_or(usize::MAX);
                                            let dossier = crate::sim::dossier::fauna_dossier(
                                                &self.sim.fauna,
                                                idx,
                                            );
                                            let extras = inspector_panels::FaunaExtras::collect(
                                                &self.sim.fauna,
                                                &snap,
                                                28.0,
                                            );
                                            inspector_panels::draw_fauna_dossier(
                                                ui,
                                                &snap,
                                                &dossier,
                                                &extras,
                                                self.atlas.as_ref(),
                                                self.anim_time,
                                            );
                                        } else {
                                            ui.label("Selected animal died.");
                                            self.selected_fauna_id = None;
                                        }
                                    } else {
                                        self.draw_inspector_overview(ui);
                                    }

                                    if let Some((tx, ty)) = self.selected_tile {
                                        ui.add_space(6.0);
                                        let idx = ty * GRID_W + tx;
                                        inspector_panels::card(
                                            ui,
                                            theme::GOLD,
                                            &format!("Tile {}, {}", tx, ty),
                                            |ui| {
                                                theme::stat_row(
                                                    ui,
                                                    "Biome",
                                                    &format!(
                                                        "{}{}{}",
                                                        self.sim.planet.biome[idx].name(),
                                                        if self.sim.planet.river[idx] {
                                                            " · River"
                                                        } else {
                                                            ""
                                                        },
                                                        if self.sim.planet.road[idx] >= 28 {
                                                            " · Road"
                                                        } else {
                                                            ""
                                                        }
                                                    ),
                                                    theme::GREEN,
                                                );
                                                theme::stat_row(
                                                    ui,
                                                    "Temperature",
                                                    &format!("{:.1} °C", self.sim.planet.temp[idx]),
                                                    theme::AMBER,
                                                );
                                                theme::stat_row(
                                                    ui,
                                                    "Ore",
                                                    &format!("{:.2}", self.sim.planet.ore[idx]),
                                                    theme::GOLD,
                                                );
                                                theme::stat_row(
                                                    ui,
                                                    "Elevation",
                                                    &format!("{:.2}", self.sim.planet.elevation[idx]),
                                                    theme::TEXT_DIM,
                                                );
                                                theme::stat_row(
                                                    ui,
                                                    "Moisture / biomass",
                                                    &format!(
                                                        "{:.2} / {:.2}",
                                                        self.sim.planet.moisture[idx],
                                                        self.sim.planet.biomass[idx]
                                                    ),
                                                    theme::TEAL,
                                                );
                                                let col = sample_column(
                                                    &self.sim.planet,
                                                    tx,
                                                    ty,
                                                    SunLight::DEFAULT,
                                                );
                                                theme::stat_row(
                                                    ui,
                                                    "Relief",
                                                    &format!(
                                                        "{} · {}",
                                                        col.height_class.label(),
                                                        col.relief.label()
                                                    ),
                                                    theme::VIOLET,
                                                );
                                                theme::stat_row(
                                                    ui,
                                                    "Slope S/E",
                                                    &format!(
                                                        "{} / {}",
                                                        col.south.kind.label(),
                                                        col.east.kind.label()
                                                    ),
                                                    theme::TEXT_DIM,
                                                );
                                            },
                                        );
                                    } else if self.selected_being_id.is_none()
                                        && self.selected_building_id.is_none()
                                        && self.selected_fauna_id.is_none()
                                    {
                                        ui.add_space(4.0);
                                        theme::caption(
                                            ui,
                                            "Click the map to read soil, biome, ore and 2.5D relief for a single tile.",
                                        );
                                    }
                                }
                                InspectorTab::Language => self.draw_language_tab(ui),
                                InspectorTab::Civilization => self.draw_civilization_tab(ui),
                                InspectorTab::Tech => self.draw_tech_tab(ui),
                                InspectorTab::Space => self.draw_space_panel(ui),
                                InspectorTab::Events => self.draw_events_tab(ui),
                                InspectorTab::Chronicle => self.draw_chronicle_tab(ui),
                                InspectorTab::Systems => self.draw_systems_tab(ui),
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
                if self.view_mode == ViewMode::TechTree {
                    self.render_tech_tree(ui, rect);
                } else if self.view_mode == ViewMode::Lab {
                    let gpu = self.sim.gpu_info();
                    self.lab_view.central(ui, &gpu);
                } else {
                    let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
                    match self.view_mode {
                        ViewMode::SolarSystem => self.render_solar_system(ui, rect, &response),
                        ViewMode::Map => self.render_map_screen(ui, rect, &response),
                        ViewMode::EarthSurface => self.render_earth_surface(ui, rect, &response),
                        ViewMode::BodySurface => self.render_body_surface(ui, rect, &response),
                        ViewMode::TechTree | ViewMode::Lab => unreachable!(),
                    }
                }
            });

        // Frame budget for the PERFORMANCE section: simulation vs the rest of
        // the CPU frame (layout, world passes, surface texture refresh).
        self.draw_tutorial_panel(ctx);
        let total_ms = frame_start.elapsed().as_secs_f32() * 1000.0;
        let draw_ms = (total_ms - sim_ms).max(0.0);
        self.frame_sim_ms = self.frame_sim_ms * 0.88 + sim_ms * 0.12;
        self.frame_draw_ms = self.frame_draw_ms * 0.88 + draw_ms * 0.12;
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
                Some(tex) => tex.set(img, TextureOptions::LINEAR),
                None => {
                    self.earth_texture =
                        Some(ctx.load_texture("earth_surface", img, TextureOptions::LINEAR));
                }
            }
        }
    }

    fn draw_menu_backdrop(&self, painter: &egui::Painter, rect: Rect) {
        let t = settings_panel::ambient_anim_time(self.menu_cfg.reduce_motion, self.anim_time);
        let horizon = rect.top() + rect.height() * 0.84;

        // 1. Dusk gradient, quantized into wide bands so it reads as pixel art
        // rather than a smooth CSS gradient.
        let bands = 28usize;
        for b in 0..bands {
            let k0 = b as f32 / bands as f32;
            let k1 = (b + 1) as f32 / bands as f32;
            let y0 = rect.top() + k0 * horizon.min(rect.height());
            let y1 = (rect.top() + k1 * horizon.min(rect.height()) + 1.0).min(rect.bottom());
            let km = (k0 + k1) * 0.5;
            let col = dusk_color(km);
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(rect.left(), y0), Pos2::new(rect.right(), y1)),
                0.0,
                col,
            );
        }

        // 2. A setting pixel sun with a dithered halo. Its horizontal strips are
        // deliberately snapped to whole pixels to sell the 16-bit aesthetic.
        let sun_pos = Pos2::new(
            rect.left() + rect.width() * 0.755,
            horizon - rect.height() * 0.105,
        );
        let sun_r = (rect.height() * 0.085).clamp(34.0, 72.0);
        for ring in (1..=7).rev() {
            let rr = sun_r * (1.0 + ring as f32 * 0.22);
            let alpha = (15 - ring * 2).max(2) as u8;
            let tint = if ring % 2 == 0 {
                Color32::from_rgba_unmultiplied(255, 171, 92, alpha)
            } else {
                Color32::from_rgba_unmultiplied(255, 211, 138, alpha)
            };
            painter.circle_filled(sun_pos, rr, tint);
        }
        let strips = 18;
        for s in 0..strips {
            let k = (s as f32 + 0.5) / strips as f32 * 2.0 - 1.0;
            let half = (1.0 - k * k).max(0.0).sqrt() * sun_r;
            let y = sun_pos.y + k * sun_r;
            let h = (sun_r * 2.0 / strips as f32).ceil();
            let wobble = if s % 3 == 1 { 2.0 } else { 0.0 };
            let col = if s % 5 == 0 {
                Color32::from_rgb(255, 226, 150)
            } else if s < strips / 2 {
                Color32::from_rgb(255, 183, 96)
            } else {
                Color32::from_rgb(255, 151, 86)
            };
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(sun_pos.x - half - wobble, y),
                    Pos2::new(sun_pos.x + half + wobble, y + h),
                ),
                0.0,
                col,
            );
        }
        // Thin cloud bars crossing the lower half of the sun.
        for (dy, wmul, alpha) in [
            (0.22_f32, 1.7_f32, 120u8),
            (0.44, 2.2, 90),
            (0.65, 1.5, 145),
        ] {
            let cy = sun_pos.y + sun_r * dy;
            let cw = sun_r * wmul;
            painter.rect_filled(
                Rect::from_center_size(Pos2::new(sun_pos.x - sun_r * 0.15, cy), Vec2::new(cw, 5.0)),
                0.0,
                Color32::from_rgba_unmultiplied(30, 30, 58, alpha),
            );
            painter.rect_filled(
                Rect::from_center_size(
                    Pos2::new(sun_pos.x + sun_r * 0.55, cy + 9.0),
                    Vec2::new(cw * 0.55, 3.0),
                ),
                0.0,
                Color32::from_rgba_unmultiplied(255, 212, 160, alpha / 2),
            );
        }

        // 3. Stars, aurora and a rare meteor.
        let aurora_cols = 56;
        for i in 0..aurora_cols {
            let fx = (i as f32 + 0.5) / aurora_cols as f32;
            let wave = (fx * 5.2 + t * 0.28).sin() * 22.0 + (fx * 11.0 - t * 0.19).cos() * 10.0;
            let band_y = rect.top() + rect.height() * 0.14 + wave;
            let col = if i % 2 == 0 {
                Color32::from_rgba_unmultiplied(48, 196, 168, 13)
            } else {
                Color32::from_rgba_unmultiplied(92, 143, 240, 11)
            };
            let cw = rect.width() / aurora_cols as f32 + 1.0;
            for row in 0..3 {
                let yy = band_y + row as f32 * 5.0;
                painter.rect_filled(
                    Rect::from_min_size(
                        Pos2::new(rect.left() + fx * rect.width(), yy),
                        Vec2::new(cw, 2.0),
                    ),
                    0.0,
                    Color32::from_rgba_unmultiplied(
                        col.r(),
                        col.g(),
                        col.b(),
                        col.a().saturating_sub(row as u8 * 3),
                    ),
                );
            }
        }

        for (idx, (x, y, r, a)) in self.stars.iter().enumerate() {
            if rect.top() + y * rect.height() * 0.82 > horizon {
                continue;
            }
            let px = (rect.left() + x * rect.width()).round();
            let py = (rect.top() + y * rect.height() * 0.82).round();
            let twinkle = (t * 2.1 + idx as f32 * 0.73).sin() * 48.0;
            let alpha = (*a as f32 + twinkle).clamp(35.0, 250.0) as u8;
            let col = match idx % 7 {
                0 => Color32::from_rgba_unmultiplied(255, 224, 155, alpha),
                1 | 2 => Color32::from_rgba_unmultiplied(165, 215, 255, alpha),
                _ => Color32::from_rgba_unmultiplied(228, 236, 252, alpha),
            };
            painter.rect_filled(
                Rect::from_center_size(Pos2::new(px, py), Vec2::splat(*r * 1.3)),
                0.0,
                col,
            );
        }

        let meteor_cycle = (t * 0.13).fract();
        if meteor_cycle < 0.16 {
            let p = meteor_cycle / 0.16;
            let head = Pos2::new(
                rect.left() + rect.width() * (0.22 + p * 0.30),
                rect.top() + rect.height() * (0.10 + p * 0.12),
            );
            let tail = head - Vec2::new(72.0, 26.0);
            painter.line_segment(
                [tail, head],
                Stroke::new(1.2, Color32::from_rgba_unmultiplied(185, 230, 255, 130)),
            );
            painter.rect_filled(
                Rect::from_center_size(head, Vec2::splat(3.0)),
                0.0,
                Color32::from_rgb(245, 250, 255),
            );
        }

        // 4. Drifting pixel cloud banks, layered for depth.
        for (idx, (fy, speed, width_mul, alpha)) in [
            (0.20_f32, 0.010_f32, 0.16_f32, 30u8),
            (0.31, 0.016, 0.22, 24),
            (0.47, 0.008, 0.30, 20),
            (0.60, 0.012, 0.20, 18),
        ]
        .into_iter()
        .enumerate()
        {
            let drift = ((t * speed + idx as f32 * 0.31).fract() * 1.4 - 0.2) * rect.width();
            let bx = rect.left() + drift;
            let by = rect.top() + rect.height() * fy;
            let bw = rect.width() * width_mul;
            let col = Color32::from_rgba_unmultiplied(190, 202, 236, alpha);
            painter.rect_filled(
                Rect::from_min_size(Pos2::new(bx, by), Vec2::new(bw, 3.0)),
                0.0,
                col,
            );
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(bx + bw * 0.18, by + 3.0),
                    Vec2::new(bw * 0.62, 3.0),
                ),
                0.0,
                col.gamma_multiply(0.7),
            );
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(bx + bw * 0.34, by - 3.0),
                    Vec2::new(bw * 0.30, 3.0),
                ),
                0.0,
                col.gamma_multiply(0.5),
            );
        }

        // 5. Distant city: a low, twinkling skyline tucked between the fog and
        // the mountain silhouettes.
        let city_base = horizon - 3.0;
        for i in 0..46 {
            let seed = ((i * 73 + 19) % 101) as f32 / 101.0;
            let seed2 = ((i * 37 + 7) % 61) as f32 / 61.0;
            let x = rect.left() + rect.width() * (0.035 + i as f32 * 0.0208);
            let w = 8.0 + seed * 14.0;
            let h = 12.0 + seed2 * 54.0 + if i % 7 == 0 { 22.0 } else { 0.0 };
            let b = Rect::from_min_max(Pos2::new(x, city_base - h), Pos2::new(x + w, city_base));
            painter.rect_filled(b, 0.0, Color32::from_rgb(13, 21, 38));
            painter.rect_filled(
                Rect::from_min_max(b.min, Pos2::new(b.max.x, b.min.y + 2.0)),
                0.0,
                Color32::from_rgb(27, 39, 62),
            );
            if i % 9 == 3 {
                painter.rect_filled(
                    Rect::from_min_size(
                        Pos2::new(x + w * 0.45, b.min.y - 8.0),
                        Vec2::new(2.0, 8.0),
                    ),
                    0.0,
                    Color32::from_rgb(18, 27, 46),
                );
                let bl = ((t * 1.8 + i as f32).sin() * 0.5 + 0.5) * 255.0;
                painter.rect_filled(
                    Rect::from_center_size(
                        Pos2::new(x + w * 0.45, b.min.y - 9.0),
                        Vec2::splat(2.0),
                    ),
                    0.0,
                    Color32::from_rgba_unmultiplied(255, 96, 84, (bl * 0.65) as u8),
                );
            }
            // Lit windows in warm and cool clusters.
            let cols = (w / 4.0) as usize;
            let rows = (h / 6.0) as usize;
            for gy in 0..rows {
                for gx in 0..cols {
                    let lit = (i * 17 + gx * 7 + gy * 13) % 11;
                    if lit < 2 {
                        continue;
                    }
                    let wx = x + 2.0 + gx as f32 * 4.0;
                    let wy = b.min.y + 4.0 + gy as f32 * 6.0;
                    let col = if lit % 5 == 0 {
                        Color32::from_rgba_unmultiplied(124, 211, 238, 185)
                    } else {
                        Color32::from_rgba_unmultiplied(255, 201, 112, 165)
                    };
                    painter.rect_filled(
                        Rect::from_min_size(Pos2::new(wx, wy), Vec2::new(1.5, 2.0)),
                        0.0,
                        col,
                    );
                }
            }
        }
        // Haze that separates the city from the foreground ridges.
        for band in 0..5 {
            let y = city_base - 50.0 + band as f32 * 13.0;
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(rect.left(), y), Pos2::new(rect.right(), y + 7.0)),
                0.0,
                Color32::from_rgba_unmultiplied(75, 104, 148, 8 + band as u8 * 2),
            );
        }

        // 6. Celestial Showcase using real pixel-art planets & spacecraft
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

        // 7. Three mountain ridges with atmospheric haze between them.
        let ridge_layers: [(f32, Color32); 3] = [
            (1.00, Color32::from_rgb(25, 37, 64)),
            (0.72, Color32::from_rgb(15, 25, 43)),
            (0.48, Color32::from_rgb(8, 15, 27)),
        ];
        let peaks = [
            (0.00_f32, 18.0_f32),
            (0.055, 58.0),
            (0.11, 34.0),
            (0.18, 76.0),
            (0.245, 44.0),
            (0.31, 88.0),
            (0.37, 36.0),
            (0.44, 66.0),
            (0.51, 42.0),
            (0.58, 82.0),
            (0.645, 30.0),
            (0.71, 62.0),
            (0.775, 40.0),
            (0.84, 74.0),
            (0.905, 32.0),
            (0.96, 56.0),
            (1.00, 22.0),
        ];
        for (layer, (scale, color)) in ridge_layers.iter().enumerate() {
            let base = ground_top + 3.0 + layer as f32 * 4.0;
            for i in 0..(peaks.len() - 1) {
                let (fx0, h0) = peaks[i];
                let (fx1, h1) = peaks[i + 1];
                // Shifted sampling gives each layer its own silhouette while
                // retaining the same authored rhythm.
                let s0 = (h0 * scale + (fx0 * 7.3 + layer as f32 * 1.7).sin() * 12.0).max(4.0);
                let s1 = (h1 * scale + (fx1 * 7.3 + layer as f32 * 1.7).sin() * 12.0).max(4.0);
                let x0 = rect.left() + fx0 * rect.width();
                let x1 = rect.left() + fx1 * rect.width();
                let poly = vec![
                    Pos2::new(x0, base),
                    Pos2::new(x0, base - s0),
                    Pos2::new(x1, base - s1),
                    Pos2::new(x1, base),
                ];
                painter.add(egui::Shape::convex_polygon(poly, *color, Stroke::NONE));
            }
            // Fog bank pooled at the foot of each ridge.
            let fog_alpha = 13 - layer as u8 * 2;
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(rect.left(), base - 18.0),
                    Pos2::new(rect.right(), base + 8.0),
                ),
                0.0,
                Color32::from_rgba_unmultiplied(118, 146, 180, fog_alpha),
            );
            for band in 0..3 {
                let y = base - 30.0 + band as f32 * 11.0;
                painter.rect_filled(
                    Rect::from_min_max(Pos2::new(rect.left(), y), Pos2::new(rect.right(), y + 4.0)),
                    0.0,
                    Color32::from_rgba_unmultiplied(110, 138, 178, 7 + layer as u8 * 2),
                );
            }
        }

        // Starlit bay & lower shoreline banks
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(rect.left(), ground_top), rect.right_bottom()),
            0.0,
            Color32::from_rgb(10, 28, 45),
        );
        // Warm sun reflection across the water.
        for r in 0..12 {
            let w = 70.0 - r as f32 * 4.5;
            let y = ground_top + 6.0 + r as f32 * 5.0;
            painter.rect_filled(
                Rect::from_center_size(
                    Pos2::new(sun_pos.x + (r as f32 * 1.7).sin() * 7.0, y),
                    Vec2::new(w.max(8.0), 2.0),
                ),
                0.0,
                Color32::from_rgba_unmultiplied(255, 175, 98, 30 - r as u8 * 2),
            );
        }
        // Shimmering ocean wave glints
        for w in 0..30 {
            let fx = (w as f32 + 0.3) / 30.0;
            let shift = (t * 0.8 + w as f32).sin() * 6.0;
            let wx = rect.left() + fx * rect.width() + shift;
            let wy = ground_top + 14.0 + ((w * 19) % 60) as f32;
            painter.rect_filled(
                Rect::from_min_size(Pos2::new(wx, wy), Vec2::new(14.0, 2.0)),
                0.0,
                Color32::from_rgba_unmultiplied(92, 168, 224, 38),
            );
        }
        // Low drifting fog over the bay.
        for band in 0..6 {
            let y = ground_top + 20.0 + band as f32 * 13.0;
            let drift = ((t * 0.006 + band as f32 * 0.17).fract() - 0.5) * 80.0;
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(rect.left() + drift, y),
                    Pos2::new(rect.right() + drift, y + 5.0),
                ),
                0.0,
                Color32::from_rgba_unmultiplied(126, 162, 198, 9),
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
                .unwrap_or(false)
            || !self.menu_save_slots.is_empty();

        let mut start_new_world = false;
        let mut start_tutorial = false;
        let mut continue_world = false;
        let mut exit_app = false;
        let mut settings_open = self.menu_settings_open;
        let mut saves_open = self.menu_saves_open;
        let mut load_slot_request: Option<String> = None;
        let settings_was_open = self.menu_settings_open;
        let editor_was_open = self.design_editor.is_open();
        let mut design_open = editor_was_open;

        // Keyboard-first access. No text fields are focused on this screen, so
        // plain key presses are safe and discoverable from the card badges.
        let (enter, c_key, l_key, s_key, d_key, t_key, escape) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::Enter),
                i.key_pressed(egui::Key::C),
                i.key_pressed(egui::Key::L),
                i.key_pressed(egui::Key::S),
                i.key_pressed(egui::Key::D),
                i.key_pressed(egui::Key::T),
                i.key_pressed(egui::Key::Escape),
            )
        });
        let typing = ctx.wants_keyboard_input();
        if enter && !settings_open && !saves_open && !typing && !editor_was_open {
            start_new_world = true;
        }
        if t_key && !settings_open && !saves_open && !typing && !editor_was_open {
            start_tutorial = true;
        }
        if c_key && has_save && !settings_open && !saves_open && !typing && !editor_was_open {
            continue_world = true;
        }
        if l_key && !typing && !editor_was_open {
            saves_open = !saves_open;
            if saves_open {
                settings_open = false;
            }
        }
        if s_key && !typing && !editor_was_open {
            settings_open = !settings_open;
            if settings_open {
                saves_open = false;
            }
        }
        if d_key && !typing && !settings_open && !saves_open {
            design_open = !design_open;
        }
        if escape && !editor_was_open && (settings_open || saves_open) {
            settings_open = false;
            saves_open = false;
        }

        let menu_cfg = self.menu_cfg.clone();
        let learned_n = self.sim.learning_loaded;
        let preview_seed = self.menu_cfg.seed;
        let max_cit = self.menu_cfg.max_citizens;
        let init_speed = self.menu_cfg.initial_speed;

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(theme::BG_VOID))
            .show(ctx, |ui| {
                let rect = ui.max_rect();
                self.draw_menu_backdrop(ui.painter(), rect);

                let avail_w = rect.width();
                let avail_h = rect.height();
                let layout = menu_layout(avail_w, avail_h);
                let content_w = layout.content_w;
                let dense = layout.dense;
                let top_pad = layout.top_pad;
                let two_col = layout.two_col;
                let single_w = layout.single_w;

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.vertical_centered(|ui| {
                            ui.add_space(top_pad);
                            ui.allocate_ui_with_layout(
                                Vec2::new(content_w, 0.0),
                                egui::Layout::top_down(egui::Align::Center),
                                |ui| {
                                    menu_hero(
                                        ui,
                                        preview_seed,
                                        max_cit,
                                        init_speed,
                                        learned_n,
                                        dense,
                                    );
                                    ui.add_space(if dense { 9.0 } else { 14.0 });

                                    if two_col {
                                        let gap = 18.0;
                                        let left_w = (content_w * 0.455).clamp(382.0, 500.0);
                                        let right_w = (content_w - left_w - gap).max(340.0);
                                        ui.horizontal_top(|ui| {
                                            // A zero gap here is inherited by every child,
                                            // which glued "WORLD #seed" to "CAP" on one line.
                                            ui.spacing_mut().item_spacing.x = gap;
                                            ui.allocate_ui_with_layout(
                                                Vec2::new(left_w, 0.0),
                                                egui::Layout::top_down(egui::Align::Min),
                                                |ui| {
                                                    menu_nav_card(
                                                        ui,
                                                        left_w,
                                                        has_save,
                                                        &mut settings_open,
                                                        &mut saves_open,
                                                        &mut start_new_world,
                                                        &mut start_tutorial,
                                                        &mut continue_world,
                                                        &mut exit_app,
                                                        &menu_cfg,
                                                        learned_n,
                                                        dense,
                                                        Some(&self.icon_atlas),
                                                    );
                                                },
                                            );
                                            ui.allocate_ui_with_layout(
                                                Vec2::new(right_w, 0.0),
                                                egui::Layout::top_down(egui::Align::Min),
                                                |ui| {
                                                    if saves_open {
                                                        load_slot_request = self
                                                            .draw_menu_saves(ui, right_w, dense);
                                                    } else if settings_open {
                                                        self.draw_menu_settings(ui, right_w);
                                                    } else {
                                                        self.draw_menu_world_preview(
                                                            ui, right_w, dense,
                                                        );
                                                    }
                                                },
                                            );
                                        });
                                    } else {
                                        ui.allocate_ui_with_layout(
                                            Vec2::new(single_w, 0.0),
                                            egui::Layout::top_down(egui::Align::Min),
                                            |ui| {
                                                menu_nav_card(
                                                    ui,
                                                    single_w,
                                                    has_save,
                                                    &mut settings_open,
                                                    &mut saves_open,
                                                    &mut start_new_world,
                                                    &mut start_tutorial,
                                                    &mut continue_world,
                                                    &mut exit_app,
                                                    &menu_cfg,
                                                    learned_n,
                                                    dense,
                                                    Some(&self.icon_atlas),
                                                );
                                                ui.add_space(12.0);
                                                if saves_open {
                                                    load_slot_request =
                                                        self.draw_menu_saves(ui, single_w, dense);
                                                } else if settings_open {
                                                    self.draw_menu_settings(ui, single_w);
                                                } else {
                                                    self.draw_menu_world_preview(
                                                        ui, single_w, dense,
                                                    );
                                                }
                                            },
                                        );
                                    }

                                    ui.add_space(12.0);
                                    if menu_studio_button(ui, content_w, design_open)
                                    {
                                        design_open = !design_open;
                                    }
                                    ui.add_space(10.0);
                                    menu_footer(ui);
                                    ui.add_space(16.0);
                                },
                            );
                        });
                    });
            });

        let opened_saves =
            saves_open && (!self.menu_saves_open || !self.menu_saves_loaded);
        self.menu_settings_open = settings_open;
        self.menu_saves_open = saves_open;
        if opened_saves {
            self.refresh_save_slots();
            if self.menu_save_name.trim().is_empty() {
                self.menu_save_name = save_slots::suggest_name(self.sim.seed).to_string();
            }
            self.menu_save_confirm = None;
        }
        let menu_acted = settings_open != settings_was_open
            || start_new_world
            || start_tutorial
            || continue_world
            || exit_app
            || design_open != editor_was_open;
        if design_open != editor_was_open {
            if design_open {
                self.design_editor.open();
            } else {
                self.design_editor.close();
            }
        }
        if menu_acted {
            self.audio.play(SoundId::UiClick);
        }
        if exit_app {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        if start_new_world || start_tutorial || continue_world || load_slot_request.is_some() {
            self.design_editor.close();
        }
        if let Some(id) = load_slot_request {
            self.load_save_slot(&id);
        } else if continue_world {
            self.launch_world(false);
        } else if start_tutorial {
            self.launch_tutorial();
        } else if start_new_world {
            self.launch_world(true);
        }
    }

    fn draw_menu_world_preview(&mut self, ui: &mut egui::Ui, width: f32, dense: bool) {
        let pad = if dense { 10.0 } else { 14.0 };
        let inner_w = (width - pad * 2.0).max(300.0);
        egui::Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(9, 15, 27, 243))
            .stroke(Stroke::new(1.1, theme::STROKE))
            .corner_radius(egui::CornerRadius::same(6))
            .inner_margin(egui::Margin::same(pad as i8))
            .show(ui, |ui| {
                ui.set_width(inner_w);
                ui.spacing_mut().item_spacing.x = 8.0;
                menu_panel_header(
                    ui,
                    "WORLD PREVIEW",
                    if self.sim.learning_loaded > 0 {
                        "CHECKPOINT READY"
                    } else {
                        "LIVE GENERATION"
                    },
                    theme::CYAN,
                );

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("SEED {:06}", self.menu_cfg.seed))
                            .font(egui::FontId::monospace(10.8))
                            .color(theme::TEXT_DIM),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if menu_small_button(ui, "REROLL", theme::CYAN).clicked() {
                            self.menu_cfg.seed = rand::random();
                            self.persist_menu_settings();
                        }
                    });
                });
                ui.add_space(7.0);

                let map_w = if dense {
                    (ui.available_width() - 2.0).clamp(220.0, 330.0)
                } else {
                    (ui.available_width() - 2.0).clamp(240.0, 420.0)
                };
                let map_h = if dense {
                    map_w * 0.47
                } else {
                    (map_w * 0.5).clamp(128.0, 210.0)
                };
                ui.vertical_centered(|ui| {
                    let (map_rect, map_resp) =
                        ui.allocate_exact_size(Vec2::new(map_w, map_h), egui::Sense::hover());
                    let p = ui.painter();
                    p.rect_filled(map_rect, 2.0, theme::BG_INSET);
                    if let Some(tex) = &self.earth_texture {
                        p.image(tex.id(), map_rect, UV_NORMAL, Color32::WHITE);
                    }
                    // Scanline texture keeps the preview tied to the pixel-art
                    // world rather than looking like a flat UI thumbnail.
                    for y in (map_rect.top() as i32..map_rect.bottom() as i32).step_by(5) {
                        p.line_segment(
                            [
                                Pos2::new(map_rect.left(), y as f32),
                                Pos2::new(map_rect.right(), y as f32),
                            ],
                            Stroke::new(1.0, Color32::from_rgba_unmultiplied(4, 8, 14, 14)),
                        );
                    }
                    p.rect_stroke(
                        map_rect,
                        2.0,
                        Stroke::new(1.1, theme::STROKE_HI),
                        egui::StrokeKind::Inside,
                    );
                    // Corner ticks.
                    for (corner, dir) in [
                        (map_rect.left_top(), Vec2::new(1.0, 1.0)),
                        (map_rect.right_top(), Vec2::new(-1.0, 1.0)),
                        (map_rect.left_bottom(), Vec2::new(1.0, -1.0)),
                        (map_rect.right_bottom(), Vec2::new(-1.0, -1.0)),
                    ] {
                        p.line_segment(
                            [corner, corner + Vec2::new(dir.x * 12.0, 0.0)],
                            Stroke::new(1.5, theme::CYAN),
                        );
                        p.line_segment(
                            [corner, corner + Vec2::new(0.0, dir.y * 12.0)],
                            Stroke::new(1.5, theme::CYAN),
                        );
                    }
                    let badge = Rect::from_min_size(
                        map_rect.left_top() + Vec2::new(6.0, 6.0),
                        Vec2::new(38.0, 14.0),
                    );
                    p.rect_filled(badge, 2.0, Color32::from_rgba_unmultiplied(5, 11, 20, 200));
                    p.rect_stroke(
                        badge,
                        2.0,
                        Stroke::new(1.0, theme::CYAN.gamma_multiply(0.6)),
                        egui::StrokeKind::Inside,
                    );
                    p.text(
                        badge.center(),
                        egui::Align2::CENTER_CENTER,
                        "LIVE",
                        theme::pixel_soft_font(7.0),
                        theme::CYAN,
                    );
                    map_resp.on_hover_text("Procedural terrain generated from the world seed");
                });

                ui.add_space(8.0);
                let land_pct =
                    (self.sim.planet.land_tiles as f32 / (GRID_W * GRID_H) as f32) * 100.0;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 14.0;
                    ui.label(
                        RichText::new(format!("{GRID_W}×{GRID_H}"))
                            .font(egui::FontId::monospace(12.0))
                            .color(theme::TEXT),
                    );
                    ui.label(
                        RichText::new("tiles")
                            .size(11.0)
                            .color(theme::TEXT_DIM),
                    );
                    ui.label(
                        RichText::new(format!("land {land_pct:.0}%"))
                            .font(egui::FontId::monospace(12.0))
                            .color(theme::TEAL),
                    );
                    ui.label(
                        RichText::new(format!("{:.1}°C", self.sim.planet.mean_surface_temp_c))
                            .font(egui::FontId::monospace(12.0))
                            .color(theme::GOLD),
                    );
                });
                ui.add_space(5.0);

                if dense {
                    ui.horizontal_wrapped(|ui| {
                        for (tint, title, desc) in [
                            (
                                theme::TEAL,
                                "NEURAL MINDS",
                                "20-to-10 Hebbian brains, skills and a 16-syllable language",
                            ),
                            (
                                theme::GOLD,
                                "SOCIETY & TRADE",
                                "Markets, caravans, academies and workshops on real roads",
                            ),
                            (
                                theme::BLUE,
                                "SPACE AGE",
                                "Launchpads, rockets, Moon and Mars surface biodomes",
                            ),
                        ] {
                            menu_feature_chip(ui, tint, title, desc);
                        }
                    });
                } else {
                    menu_feature_row(
                        ui,
                        theme::TEAL,
                        "Neural Minds & Lexicon",
                        "20-to-10 Hebbian brains, skills and a 16-syllable language",
                        dense,
                    );
                    menu_feature_row(
                        ui,
                        theme::GOLD,
                        "Society, Trade & Schools",
                        "Markets, caravans, academies and workshops on real roads",
                        dense,
                    );
                    menu_feature_row(
                        ui,
                        theme::BLUE,
                        "Space Age & Terraforming",
                        "Launchpads, rockets, Moon and Mars surface biodomes",
                        dense,
                    );
                }

                ui.add_space(5.0);
                theme::hairline(ui);
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(if self.sim.learning_loaded > 0 {
                            format!("{} evolved minds in checkpoint", self.sim.learning_loaded)
                        } else {
                            "Every world is generated locally".to_string()
                        })
                        .size(10.3)
                        .color(if self.sim.learning_loaded > 0 {
                            theme::GREEN
                        } else {
                            theme::TEXT_FAINT
                        }),
                    );
                });
            });
    }

    fn draw_menu_settings(&mut self, ui: &mut egui::Ui, width: f32) {
        let before = self.menu_cfg.clone();
        let inner_w = (width - 28.0).max(300.0);
        egui::Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(9, 15, 27, 243))
            .stroke(Stroke::new(1.1, theme::STROKE))
            .corner_radius(egui::CornerRadius::same(6))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.set_width(inner_w);
                menu_panel_header(ui, "WORLD SETTINGS", "AUTO-SAVED", theme::GOLD);
                ui.spacing_mut().item_spacing.y = 5.0;
                ui.style_mut().spacing.slider_width =
                    (ui.available_width() - 12.0).max(120.0);

                theme::subheading(ui, "Population & speed", theme::CYAN);
                theme::setting_row(
                    ui,
                    "Population cap",
                    &format!("{} citizens", fmt_thousands(self.menu_cfg.max_citizens)),
                    theme::GOLD,
                );
                ui.add(
                    egui::Slider::new(
                        &mut self.menu_cfg.max_citizens,
                        menu::MIN_CITIZENS..=menu::MAX_CITIZENS,
                    )
                    .show_value(false),
                );
                ui.add_space(3.0);
                theme::setting_row(
                    ui,
                    "Simulation speed",
                    &format!(
                        "{:.0}x · {:.2} days/s",
                        self.menu_cfg.initial_speed / 0.2,
                        self.menu_cfg.initial_speed
                    ),
                    theme::TEAL,
                );
                ui.add(
                    egui::Slider::new(
                        &mut self.menu_cfg.initial_speed,
                        menu::MIN_SPEED..=menu::MAX_SPEED,
                    )
                    .logarithmic(true)
                    .show_value(false),
                );
                theme::caption(
                    ui,
                    "Higher caps deepen the simulation but cost more CPU. Speed can be changed in-game from the WARP group.",
                );

                theme::hairline(ui);
                theme::subheading(ui, "World layers", theme::TEAL);
                ui.checkbox(&mut self.menu_cfg.day_night, "Day / night shadow cycle");
                ui.checkbox(&mut self.menu_cfg.signals, "Speech signals & vision cones");
                ui.checkbox(&mut self.menu_cfg.tribes, "Villages, homes & buildings");
                theme::caption(
                    ui,
                    "These only change what is drawn; the simulation runs identically either way.",
                );

                theme::hairline(ui);
                settings_panel::accessibility_section(ui, &mut self.menu_cfg);
                theme::hairline(ui);
                theme::subheading(ui, "Keybindings", theme::TEAL);
                settings_panel::keybind_section(ui, true);
                theme::caption(ui, "Full shortcut list is available in-game via SETTINGS or F1.");

                theme::hairline(ui);
                theme::subheading(ui, "Audio", theme::GOLD);
                ui.checkbox(&mut self.menu_cfg.audio_enabled, "Sound effects");
                theme::setting_row(
                    ui,
                    "Master volume",
                    &format!("{:.0}%", self.menu_cfg.audio_volume * 100.0),
                    theme::GOLD,
                );
                ui.add(
                    egui::Slider::new(&mut self.menu_cfg.audio_volume, 0.0..=1.0)
                        .show_value(false),
                );
                ui.checkbox(
                    &mut self.menu_cfg.ambient_audio,
                    "Ambient wind & birds (low volume)",
                );
                theme::caption(
                    ui,
                    if self.audio.available() {
                        "All sounds are synthesized at runtime from sine and noise oscillators — no audio files."
                    } else {
                        "No audio device detected: the game stays silent, and these settings are remembered for next time."
                    },
                );

                theme::hairline(ui);
                theme::subheading(ui, "Procedural seed", theme::GOLD);
                theme::setting_row(
                    ui,
                    "World seed",
                    &seed_display(self.menu_cfg.seed),
                    theme::GOLD,
                );
                ui.horizontal(|ui| {
                    ui.add(
                        egui::DragValue::new(&mut self.menu_cfg.seed)
                            .speed(1.0)
                            .max_decimals(0),
                    );
                    if menu_small_button(ui, "RANDOM", theme::GOLD).clicked() {
                        self.menu_cfg.seed = rand::random();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if menu_small_button(ui, "DEFAULTS", theme::TEXT_DIM).clicked() {
                            self.menu_cfg = MenuSettings::default();
                        }
                    });
                });
                theme::caption(ui, "A new seed previews a new planet immediately.");

                ui.add_space(3.0);
                theme::hairline(ui);
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("CHANGES SAVE INSTANTLY")
                            .font(theme::pixel_soft_font(6.6))
                            .color(theme::GREEN.gamma_multiply(0.8)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new("S to close")
                                .font(theme::pixel_soft_font(6.6))
                                .color(theme::TEXT_FAINT),
                        );
                    });
                });
                let path = MenuSettings::path().display().to_string();
                ui.add(
                    egui::Label::new(
                        RichText::new(theme::truncate_middle(&path, 58))
                            .size(9.6)
                            .color(theme::TEXT_FAINT),
                    )
                    .wrap(),
                )
                .on_hover_text(path);
            });

        self.menu_cfg.normalize();
        if self.menu_cfg != before {
            self.apply_audio_settings();
            settings_panel::apply(ui.ctx(), &self.menu_cfg);
            self.applied_ui = Some(settings_panel::fingerprint(&self.menu_cfg));
            self.persist_menu_settings();
        }
    }

    /// Full save-archive panel: name entry, newest-first slot cards, explicit
    /// load/overwrite/delete actions and two-click confirmations. Returns a
    /// slot id when the player asked to load one; the caller applies it after
    /// the UI closure so the world swap happens at a clean boundary.
    fn draw_menu_saves(&mut self, ui: &mut egui::Ui, width: f32, dense: bool) -> Option<String> {
        let pad = if dense { 10.0 } else { 14.0 };
        let inner_w = (width - pad * 2.0).max(300.0);
        let slots = self.menu_save_slots.clone();
        let mut load_request: Option<String> = None;
        let mut action: Option<SavePanelAction> = None;

        egui::Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(9, 15, 27, 243))
            .stroke(Stroke::new(1.1, theme::STROKE))
            .corner_radius(egui::CornerRadius::same(6))
            .inner_margin(egui::Margin::same(pad as i8))
            .show(ui, |ui| {
                ui.set_width(inner_w);
                menu_panel_header(
                    ui,
                    "SAVE ARCHIVE",
                    &format!("{} SLOTS", slots.len()),
                    theme::VIOLET,
                );
                ui.spacing_mut().item_spacing.y = 5.0;

                theme::subheading(ui, "Save current world", theme::GOLD);
                if self.world_in_progress {
                    ui.horizontal_wrapped(|ui| {
                        slot_meta_chip(
                            ui,
                            "SEED",
                            &seed_display(self.sim.seed),
                            theme::GOLD,
                        );
                        slot_meta_chip(
                            ui,
                            "YEAR",
                            &format!("{:.1}", self.sim.years()),
                            theme::CYAN,
                        );
                        slot_meta_chip(
                            ui,
                            "POP",
                            &fmt_thousands(self.sim.beings.len()),
                            theme::TEAL,
                        );
                    });
                    ui.add(
                        egui::TextEdit::singleline(&mut self.menu_save_name)
                            .hint_text("Name this world")
                            .desired_width(ui.available_width()),
                    );
                    let save_btn = egui::Button::new(
                        RichText::new("SAVE AS NEW SLOT")
                            .font(theme::pixel_soft_font(7.8))
                            .color(theme::TEXT),
                    )
                    .fill(theme::BG_CARD_HI)
                    .stroke(Stroke::new(1.0, theme::GREEN.gamma_multiply(0.6)))
                    .corner_radius(egui::CornerRadius::same(3));
                    if ui
                        .add_sized(Vec2::new(ui.available_width(), 27.0), save_btn)
                        .clicked()
                    {
                        self.menu_save_confirm = None;
                        action = Some(SavePanelAction::SaveNew);
                    }
                } else {
                    theme::caption(
                        ui,
                        "Launch a new world or load a slot below to enable manual saving.",
                    );
                }

                ui.add_space(4.0);
                theme::hairline(ui);
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    theme::subheading(ui, "Manual saves", theme::VIOLET);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new("NEWEST FIRST")
                                .font(theme::pixel_soft_font(6.4))
                                .color(theme::TEXT_FAINT),
                        );
                    });
                });

                if slots.is_empty() {
                    theme::empty_state(
                        ui,
                        "◇",
                        "NO MANUAL SAVES",
                        "Return here after launching a world to archive it under a name.",
                    );
                } else {
                    for slot in &slots {
                        let is_current = self.current_slot.as_deref() == Some(slot.id.as_str());
                        let confirming_overwrite = self.menu_save_confirm
                            == Some(SaveConfirm::Overwrite(slot.id.clone()));
                        let confirming_delete = self.menu_save_confirm
                            == Some(SaveConfirm::Delete(slot.id.clone()));

                        egui::Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(14, 22, 39, 220))
                            .stroke(Stroke::new(
                                1.0,
                                if is_current {
                                    theme::GREEN.gamma_multiply(0.45)
                                } else {
                                    theme::STROKE_DIM
                                },
                            ))
                            .corner_radius(egui::CornerRadius::same(4))
                            .inner_margin(egui::Margin::symmetric(9, 7))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(theme::truncate_middle(&slot.name, 28))
                                            .font(theme::pixel_soft_font(8.3))
                                            .color(theme::TEXT),
                                    )
                                    .on_hover_text(&slot.name);
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            ui.label(
                                                RichText::new(save_slots::format_saved_at(
                                                    slot.saved_at,
                                                ))
                                                .font(egui::FontId::monospace(9.2))
                                                .color(theme::TEXT_FAINT),
                                            );
                                            if is_current {
                                                theme::badge(ui, "CURRENT", theme::GREEN);
                                            }
                                        },
                                    );
                                });
                                ui.horizontal_wrapped(|ui| {
                                    slot_meta_chip(
                                        ui,
                                        "SEED",
                                        &seed_display(slot.seed),
                                        theme::GOLD,
                                    );
                                    slot_meta_chip(
                                        ui,
                                        "YEAR",
                                        &format!("{:.1}", slot.year),
                                        theme::CYAN,
                                    );
                                    slot_meta_chip(
                                        ui,
                                        "POP",
                                        &fmt_thousands(slot.population),
                                        theme::TEAL,
                                    );
                                    slot_meta_chip(
                                        ui,
                                        "SIZE",
                                        &format!("{:.1} MB", slot.bytes as f64 / 1_048_576.0),
                                        theme::TEXT_FAINT,
                                    );
                                });
                                ui.add_space(3.0);
                                ui.horizontal_wrapped(|ui| {
                                    if menu_small_button(ui, "LOAD", theme::BLUE).clicked() {
                                        self.menu_save_confirm = None;
                                        load_request = Some(slot.id.clone());
                                    }
                                    if self.world_in_progress {
                                        let label = if confirming_overwrite {
                                            "CONFIRM OVERWRITE"
                                        } else {
                                            "OVERWRITE"
                                        };
                                        if menu_small_button(ui, label, theme::GOLD).clicked() {
                                            if confirming_overwrite {
                                                self.menu_save_confirm = None;
                                                action = Some(SavePanelAction::Overwrite(
                                                    slot.id.clone(),
                                                ));
                                            } else {
                                                self.menu_save_confirm = Some(
                                                    SaveConfirm::Overwrite(slot.id.clone()),
                                                );
                                            }
                                        }
                                    }
                                    let delete_label = if confirming_delete {
                                        "CONFIRM DELETE"
                                    } else {
                                        "DELETE"
                                    };
                                    if menu_small_button(ui, delete_label, theme::RED).clicked() {
                                        if confirming_delete {
                                            self.menu_save_confirm = None;
                                            action =
                                                Some(SavePanelAction::Delete(slot.id.clone()));
                                        } else {
                                            self.menu_save_confirm =
                                                Some(SaveConfirm::Delete(slot.id.clone()));
                                        }
                                    }
                                    if (confirming_overwrite || confirming_delete)
                                        && menu_small_button(ui, "CANCEL", theme::TEXT_DIM)
                                            .clicked()
                                    {
                                        self.menu_save_confirm = None;
                                    }
                                });
                                if confirming_overwrite {
                                    ui.label(
                                        RichText::new(
                                            "Replaces this slot with the current world state.",
                                        )
                                        .size(9.7)
                                        .color(theme::AMBER),
                                    );
                                } else if confirming_delete {
                                    ui.label(
                                        RichText::new("This permanently removes the slot.")
                                            .size(9.7)
                                            .color(theme::RED),
                                    );
                                }
                            });
                        ui.add_space(4.0);
                    }
                }

                if let Some((message, ok)) = &self.menu_save_status {
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(message)
                            .size(10.2)
                            .color(if *ok { theme::GREEN } else { theme::RED }),
                    );
                }
                ui.add_space(2.0);
                theme::caption(
                    ui,
                    "The rolling autosave on the Command Deck stays separate from these named slots.",
                );
            });

        match action {
            Some(SavePanelAction::SaveNew) => self.save_new_slot(),
            Some(SavePanelAction::Overwrite(id)) => self.overwrite_save_slot(&id),
            Some(SavePanelAction::Delete(id)) => self.delete_save_slot(&id),
            None => {}
        }
        load_request
    }

    /// Export, import and cross-world evaluation of this citizen's real brain.
    ///
    /// The file carries the full RNN genome/phenotype or the NEAT topology and
    /// plastic state, plus provenance and an interface hash. Import validates
    /// the checksum, interface and brain bounds before replacing the citizen's
    /// brain, so a corrupt or incompatible file cannot reach the simulation.
    fn draw_live_mind_card(&mut self, ui: &mut egui::Ui, snap: &BeingSnapshot, idx: usize) {
        let mut do_export = false;
        let mut do_import = false;
        let mut do_evaluate = false;

        inspector_panels::card(ui, theme::VIOLET, "PORTABLE MIND", |ui| {
            ui.add(
                egui::Label::new(
                    RichText::new(
                        "Export this citizen's actual brain, or import a compatible mind from another citizen or world.",
                    )
                    .size(10.0)
                    .color(theme::TEXT_DIM),
                )
                .wrap(),
            );
            let arch = if snap.brain.is_recurrent() {
                "RNN 256"
            } else {
                "NEAT"
            };
            ui.label(
                RichText::new(format!(
                    "Live brain: {arch} · {NUM_INPUTS} sensors · {NUM_OUTPUTS} actions"
                ))
                .monospace()
                .size(9.5)
                .color(theme::TEXT_DIM),
            );
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("File")
                        .monospace()
                        .size(9.5)
                        .color(theme::TEXT_DIM),
                );
                ui.add(
                    egui::TextEdit::singleline(&mut self.mind_export_path)
                        .hint_text("path to a .glvm mind file")
                        .desired_width(f32::INFINITY),
                );
            });
            ui.horizontal(|ui| {
                do_export = ui.button("Export mind").clicked();
                do_import = ui.button("Import mind").clicked();
                do_evaluate = ui.button("Evaluate transfer").clicked();
            });
            if let Some(note) = &self.mind_transfer_note {
                ui.add(
                    egui::Label::new(
                        RichText::new(note.as_str())
                            .monospace()
                            .size(9.4)
                            .color(theme::TEXT_DIM),
                    )
                    .wrap(),
                );
            }
        });

        let path = if self.mind_export_path.trim().is_empty() {
            std::env::temp_dir().join(format!("genesis_live_mind_{}.glvm", snap.id))
        } else {
            std::path::PathBuf::from(self.mind_export_path.trim())
        };

        if do_export {
            let provenance = self.live_mind_provenance(snap, idx);
            match crate::live_mind::export_live_mind(&snap.brain, &provenance, &path) {
                Ok(interface) => {
                    self.mind_export_path = path.display().to_string();
                    self.mind_transfer_note = Some(format!(
                        "Exported citizen #{} ({interface:#018x}) to {}",
                        snap.id,
                        path.display()
                    ));
                }
                Err(error) => {
                    self.mind_transfer_note = Some(format!("Export failed: {error}"));
                }
            }
        }

        if do_import {
            match crate::live_mind::import_live_mind(&path, crate::live_mind::live_interface_hash())
            {
                Ok(mind) => {
                    if idx < self.sim.beings.brains.len() {
                        let provenance = mind.provenance.clone();
                        let arch = mind.arch_label();
                        self.sim.beings.brains[idx] = mind.brain;
                        self.mind_transfer_note = Some(format!(
                            "Imported {arch} from citizen #{} (lineage {}, gen {}) into citizen #{}.",
                            provenance.being_id,
                            provenance.lineage_id,
                            provenance.generation,
                            snap.id
                        ));
                    } else {
                        self.mind_transfer_note =
                            Some("Import failed: selected citizen no longer exists.".to_string());
                    }
                }
                Err(error) => {
                    self.mind_transfer_note = Some(format!("Import failed: {error}"));
                }
            }
        }

        if do_evaluate {
            let suite = crate::mind_transfer::SuiteConfig {
                eval: crate::mind_transfer::EvalConfig {
                    seed: 7,
                    agents: 24,
                    ticks: 120,
                    ..Default::default()
                },
                ..Default::default()
            };
            let report = crate::live_mind::evaluate_live_suite(&snap.brain, &suite);
            self.mind_transfer_note = Some(format!(
                "Transfer: {}",
                crate::live_mind::transfer_summary(&report)
            ));
        }
    }

    fn live_mind_provenance(
        &self,
        snap: &BeingSnapshot,
        idx: usize,
    ) -> crate::live_mind::LiveProvenance {
        let mut provenance = crate::live_mind::LiveProvenance::new(
            snap.id,
            snap.lineage_id,
            snap.generation,
            snap.name.clone(),
        );
        if let Some(genome) = self.sim.beings.genome.get(idx) {
            provenance.traits = [
                genome.speed_gene,
                genome.sensor_range,
                genome.immunity_gene,
                genome.longevity_gene,
                genome.mutation_rate,
                snap.energy,
                snap.age_days,
            ];
        }
        provenance
    }

    fn draw_building_inspector(
        &self,
        ui: &mut egui::Ui,
        t: &crate::sim::civilization::Tribe,
        b: &crate::sim::civilization::Building,
    ) {
        theme::content_heading(ui, format!("{:?} #{}", b.kind, b.id));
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

        if matches!(
            b.kind,
            crate::sim::civilization::BuildingKind::Market
                | crate::sim::civilization::BuildingKind::FarmPlot
                | crate::sim::civilization::BuildingKind::Barn
        ) {
            ui.separator();
            ui.label("Harvest produce");
            let art = free_env::FreeEnvArt::get(ui.ctx());
            ui.horizontal_wrapped(|ui| {
                for prop in free_env::produce_props() {
                    let (cell, response) = ui.allocate_exact_size(
                        Vec2::splat(22.0),
                        egui::Sense::hover(),
                    );
                    let sprite = art.sprite(prop);
                    let aspect = sprite.source.x / sprite.source.y.max(1.0);
                    let size = if aspect > 1.0 {
                        Vec2::new(20.0, 20.0 / aspect)
                    } else {
                        Vec2::new(20.0 * aspect, 20.0)
                    };
                    ui.painter().image(
                        sprite.texture,
                        Rect::from_center_size(cell.center(), size),
                        sprite.uv,
                        Color32::WHITE,
                    );
                    response.on_hover_text(prop.name());
                }
            });
            ui.small("Produce art from the uploaded FreeEnvironment pack. It is decoration; the settlement's real food stock remains authoritative.");
        }

        if let Some(interior) = self.sim.civ.interior(b.id) {
            ui.separator();
            let occupants = self.sim.civ.interior_occupants(b.id, &self.sim.beings);
            interior_view::draw_live_interior(ui, b, interior, &occupants, self.anim_time);
        }

        let watchers: Vec<_> = self.sim.civ.espionage.agents_at_building(b.id).collect();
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
        ui.small("Click a house or other building to open its furnished interior in this panel. The map keeps the exterior closed.");
    }

    fn draw_being_inspector(&mut self, ui: &mut egui::Ui, snap: &BeingSnapshot) {
        let idx = self.sim.beings.index_of_id(snap.id).unwrap_or(usize::MAX);
        let dossier =
            crate::sim::dossier::being_dossier(&self.sim.beings, &self.sim.civ, idx);
        let extras = inspector_panels::BeingExtras::collect(&self.sim, snap);
        let mut follow = self.follow_selected_being;
        // Resolve the same stabilised environment the world pass uses, so the
        // portrait can never show a different outfit than the map sprite.
        let season = Season::from_orbit_angle(self.sim.solar.earth_year_angle());
        let raw_env =
            OutfitEnvironment::sample_planet(&self.sim.planet, snap.x, snap.y, season);
        let outfit_env = self
            .outfits
            .resolve(snap.id, self.sim.elapsed_days, raw_env);
        // Resolve the exact animation view the world pass will draw for this
        // citizen, including the authored facing and court/kiss phase.
        let court_pose = self.sim.courtship.pose_for(snap.id);
        let walk_phase = if idx < self.sim.beings.len() {
            self.sim.beings.walk_phase[idx]
        } else {
            snap.walk_frame as f32 * std::f32::consts::FRAC_PI_2
        };
        let view = citizen_view(&CitizenAnimInput {
            walk_phase,
            working: snap.working,
            studying: snap.studying_at_school,
            carried_mats: snap.carried_mats,
            role: snap.role,
            age_days: snap.age_days,
            health: snap.health,
            emote: snap.emote,
            courting: court_pose.is_some(),
            court_phase: court_pose.map(|p| p.phase).unwrap_or(0.0),
            court_face: court_pose.map(|p| p.face).unwrap_or(1.0),
            pregnancy: self
                .sim
                .beings
                .pregnancies
                .progress_of(snap.id, self.sim.elapsed_days),
            angle: if idx < self.sim.beings.len() {
                self.sim.beings.angle[idx]
            } else {
                std::f32::consts::FRAC_PI_2
            },
            anim_time: self.anim_time,
            seed: snap.id,
        });
        inspector_panels::draw_being_dossier(
            ui,
            snap,
            &dossier,
            &extras,
            self.atlas.as_ref(),
            self.anim_time,
            outfit_env,
            view,
            &mut follow,
        );
        self.follow_selected_being = follow;

        let trace = self.sim.beings.traces.get(idx);
        inspector_panels::draw_trace_card(ui, trace, snap.id, &mut self.trace_export_note);

        self.draw_live_mind_card(ui, snap, idx);

        ui.add_space(4.0);
        egui::CollapsingHeader::new("Field Telemetry (simulation detail)")
            .default_open(false)
            .show(ui, |ui| {
        // Stacked rows instead of a two-column Grid: long telemetry values
        // (wounds, speech, workplaces) would otherwise push the value column
        // through the inspector border at 220-300 px panel widths.
        theme::stat_row_wide(
            ui,
            "Gen / Lineage",
            &format!("Gen {} (L#{})", snap.generation, snap.lineage_id),
            theme::TEXT_DIM,
        );
        let tribe_txt = match snap.tribe_id {
            Some(tid) => format!("T#{} ({})", tid, snap.role.name()),
            None => "Nomad".to_string(),
        };
        theme::stat_row_wide(
            ui,
            "Village / Role",
            &format!(
                "{}{}",
                tribe_txt,
                if snap.has_tool { " [Tool]" } else { "" }
            ),
            theme::TEXT_DIM,
        );
        let tool_txt = if snap.has_tool {
            format!(
                "{:.0}% dur{} · skill {:.0}% · {} uses",
                snap.tool_durability,
                if snap.tool_durability > 0.0 {
                    ""
                } else {
                    " (BROKEN)"
                },
                snap.tool_skill * 100.0,
                snap.tool_uses
            )
        } else {
            "none".to_string()
        };
        theme::stat_row_wide(ui, "Tool", &tool_txt, theme::TEXT_DIM);
        theme::stat_row_wide(
            ui,
            "Culture (live)",
            &format!(
                "best {:.0} · mean {:.0}",
                snap.culture_best, snap.culture_mean
            ),
            theme::TEXT_DIM,
        );
        let home_txt = match snap.home_id {
            Some(hid) => format!(
                "Home #{}{}",
                hid,
                if snap.inside_home { " (In)" } else { "" }
            ),
            None => "No Home".to_string(),
        };
        theme::stat_row_wide(
            ui,
            "Home / Carrying",
            &format!("{} | {:.1} mats", home_txt, snap.carried_mats),
            theme::TEXT_DIM,
        );
        theme::stat_row_wide(
            ui,
            "Affection / Civic Trust",
            &format!(
                "{:.0}% / {:.0}%",
                snap.affection * 100.0,
                snap.civic_trust * 100.0
            ),
            theme::TEXT_DIM,
        );
        let work = snap
            .work_building_id
            .map(|id| format!("Work #{}{}", id, if snap.working { " (In)" } else { "" }))
            .unwrap_or_else(|| "No workplace".to_string());
        let school = snap
            .school_building_id
            .map(|id| format!("School #{}", id))
            .unwrap_or_else(|| "No school".to_string());
        theme::stat_row_wide(
            ui,
            "Workplace / School",
            &format!("{} | {}", work, school),
            theme::TEXT_DIM,
        );
        theme::stat_row_wide(
            ui,
            "Wealth / Education",
            &format!(
                "{:.1}g | {:.0}%{}",
                snap.wealth,
                snap.education_level * 100.0,
                if snap.studying_at_school {
                    " [Studying]"
                } else {
                    ""
                }
            ),
            Color32::from_rgb(245, 205, 95),
        );
        ui.vertical(|ui| {
            ui.label(
                RichText::new("Bag (F/W/O/G)")
                    .size(10.0)
                    .color(theme::TEXT_FAINT),
            );
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for (id, value, tip) in [
                    ("ui/goods/food", snap.food_inv, "Food carried"),
                    ("ui/goods/wood", snap.wood_inv, "Wood carried"),
                    ("ui/goods/ore", snap.ore_inv, "Ore carried"),
                    ("ui/goods/goods", snap.goods_inv, "Manufactured goods carried"),
                ] {
                    if let Some(tex) = self.icon_atlas.icon_ref(id) {
                        ui.add(
                            egui::Image::new(tex).fit_to_exact_size(Vec2::splat(12.0)),
                        )
                        .on_hover_text(tip);
                    }
                    ui.label(
                        RichText::new(format!("{value:.1}"))
                            .font(egui::FontId::monospace(10.5))
                            .color(theme::TEXT_DIM),
                    );
                }
            });
        });
        theme::stat_row_wide(
            ui,
            "Age / Fitness",
            &format!(
                "{:.1}d / {:.1} (Era {})",
                snap.age_days, snap.fitness, snap.era as usize
            ),
            theme::TEXT_DIM,
        );
        let health = if let Some(sid) = snap.infected_strain {
            (format!("SICK (Strain #{})", sid), Color32::from_rgb(255, 95, 170))
        } else {
            (
                format!(
                    "Healthy ({:.0}% / +{:.0}%)",
                    snap.immunity_gene * 100.0,
                    snap.recovered_immunity * 100.0
                ),
                Color32::from_rgb(110, 225, 140),
            )
        };
        theme::stat_row_wide(ui, "Health / Immunity", &health.0, health.1);
        let wound_txt = if snap.injuries.is_empty() {
            "none".to_string()
        } else {
            snap.injuries
                .iter()
                .map(|w| {
                    format!(
                        "{} {} {:.0}%",
                        w.kind.name(),
                        w.location.name(),
                        w.severity * 100.0
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        theme::stat_row_wide(
            ui,
            "Wounds / Shock / Morale",
            &format!(
                "{} | shock {:.0}% | morale {:.0}%",
                wound_txt,
                snap.shock * 100.0,
                snap.morale * 100.0
            ),
            theme::TEXT_DIM,
        );
        theme::stat_row_wide(
            ui,
            "Food / Hunt / Kids",
            &format!(
                "{:.1} / {} / {}",
                snap.food_eaten, snap.prey_hunted, snap.offspring_count
            ),
            theme::TEXT_DIM,
        );
        theme::stat_row_wide(
            ui,
            "Plasticity / Memory",
            &format!(
                "{:.3} ({}u) | {:.0}%",
                snap.brain.plasticity,
                snap.brain.lifetime_updates,
                snap.mem_food_str * 100.0
            ),
            theme::TEXT_DIM,
        );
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
        theme::stat_row_wide(
            ui,
            "Invented speech / Last heard",
            &format!("{} | {}", sp_txt, hr_txt),
            theme::TEXT_DIM,
        );
        let sp_ctx = snap
            .last_sound_context
            .map(|c| c.summary())
            .unwrap_or_else(|| "-".to_string());
        let hr_ctx = snap
            .heard_sound_context
            .map(|c| c.summary())
            .unwrap_or_else(|| "-".to_string());
        theme::stat_row_wide(
            ui,
            "Sound context",
            &format!("said {} | heard {}", sp_ctx, hr_ctx),
            theme::TEXT_DIM,
        );
        theme::stat_row_wide(
            ui,
            "Social need / Trust",
            &format!(
                "{:.0}% / {:.0}%",
                snap.social_need * 100.0,
                snap.heard_trust * 100.0
            ),
            theme::TEXT_DIM,
        );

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

        ui.add_space(4.0);
        theme::content_heading(ui, "Live Neural Network (20->10)");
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
            });
    }

    /// Living-citizen literacy for one village, matching the formula the
    /// civilization tick uses for technology gating.
    fn tribe_literacy(&self, tribe_id: u32) -> f32 {
        let beings = &self.sim.beings;
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for i in 0..beings.len() {
            if beings.tribe_id.get(i).copied().flatten() == Some(tribe_id) {
                sum += beings.education_level.get(i).copied().unwrap_or(0.0);
                count += 1;
            }
        }
        if count == 0 {
            0.15
        } else {
            (0.15 + (sum / count as f32) * 0.85).clamp(0.0, 1.0)
        }
    }

    fn tech_focus_snapshot(&self) -> Option<TechFocusSnapshot> {
        let idx = self.sim.civ.research_focus_index(self.selected_tribe_id)?;
        let tribe = self.sim.civ.tribes.get(idx)?;
        let literacy = self.tribe_literacy(tribe.id);
        let ctx = tribe.tech_context(literacy);
        let target = tribe.tech.research_target();
        let active = tribe.tech.active_research(&ctx);
        let target_progress = target
            .map(|id| tribe.tech.progress_fraction(id))
            .unwrap_or(0.0);
        let target_missing = target
            .map(|id| {
                tribe
                    .tech
                    .missing(id, &ctx)
                    .iter()
                    .map(|r| r.describe())
                    .collect()
            })
            .unwrap_or_default();
        let mut ready = Vec::new();
        let mut waiting = Vec::new();
        let mut locked_count = 0usize;
        for id in TechId::ALL {
            if tribe.tech.is_complete(id) {
                continue;
            }
            if tribe.tech.can_target(id, &ctx) {
                let missing = tribe.tech.missing(id, &ctx);
                if missing.is_empty() {
                    ready.push(id);
                } else {
                    waiting.push((
                        id,
                        missing
                            .iter()
                            .take(2)
                            .map(|r| r.describe())
                            .collect::<Vec<_>>()
                            .join("; "),
                    ));
                }
            } else {
                locked_count += 1;
            }
        }
        Some(TechFocusSnapshot {
            tribe_id: tribe.id,
            name: tribe.name.clone(),
            era: tribe.era,
            completed: tribe.tech.completed_count(),
            target,
            active,
            target_progress,
            target_missing,
            ready,
            waiting,
            locked_count,
        })
    }

    fn set_tech_target(&mut self, id: TechId) {
        let Some(snapshot) = self.tech_focus_snapshot() else {
            self.tech_notice = Some("No village exists to receive a research order.".into());
            self.tech_notice_error = true;
            return;
        };
        let literacy = self.tribe_literacy(snapshot.tribe_id);
        match self
            .sim
            .civ
            .set_player_research_target(Some(snapshot.tribe_id), id, literacy)
        {
            Ok(_) => {
                self.tech_notice = Some(format!(
                    "{} will now prioritise {}.",
                    snapshot.name,
                    id.name()
                ));
                self.tech_notice_error = false;
            }
            Err(err) => {
                self.tech_notice = Some(err.describe());
                self.tech_notice_error = true;
            }
        }
    }

    fn clear_tech_target(&mut self) {
        let Some(snapshot) = self.tech_focus_snapshot() else {
            return;
        };
        self.sim
            .civ
            .clear_player_research_target(Some(snapshot.tribe_id));
        self.tech_notice = Some(format!(
            "{} returned to automatic research selection.",
            snapshot.name
        ));
        self.tech_notice_error = false;
    }

    fn render_tech_tree(&mut self, ui: &mut egui::Ui, rect: Rect) {
        ui.painter().rect_filled(rect, 0.0, theme::BG_VOID);
        let Some(idx) = self.sim.civ.research_focus_index(self.selected_tribe_id) else {
            theme::empty_state(
                ui,
                "◈",
                "NO VILLAGE TO RESEARCH",
                "Technology is owned by a real settlement. Once eight or more citizens settle, open this screen to steer their programme.",
            );
            return;
        };
        let tribe = &self.sim.civ.tribes[idx];
        let literacy = self.tribe_literacy(tribe.id);
        let ctx = tribe.tech_context(literacy);
        let notice = self.tech_notice.clone();
        let notice_error = self.tech_notice_error;
        let action = tech_tree::show(
            ui,
            &mut self.tech_tree,
            tech_tree::TechTreeView {
                tribe,
                ctx: &ctx,
                notice: notice.as_deref(),
                notice_error,
            },
        );
        if action.clear_target {
            self.clear_tech_target();
        }
        if let Some(id) = action.set_target {
            self.set_tech_target(id);
        }
    }

    fn draw_tech_side_panel(&mut self, ui: &mut egui::Ui) {
        let Some(snapshot) = self.tech_focus_snapshot() else {
            theme::empty_state(
                ui,
                "◈",
                "NO VILLAGE",
                "Research targets belong to a settlement. Wait for a village to form.",
            );
            return;
        };
        let mut wanted: Option<TechId> = None;
        let mut clear = false;

        theme::content_heading_accent(ui, "Research Directorate", theme::GOLD);
        ui.label(
            RichText::new(format!(
                "{} · {} · {}/{} technologies",
                snapshot.name,
                snapshot.era.name(),
                snapshot.completed,
                TechId::COUNT
            ))
            .size(11.2)
            .color(theme::TEXT_DIM),
        );
        ui.add_space(4.0);

        if let Some(target) = snapshot.target {
            theme::subheading(ui, "Player target", theme::GOLD);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(target.name()).size(13.0).strong().color(theme::GOLD));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::action_button(ui, "Auto", theme::AMBER).clicked() {
                        clear = true;
                    }
                });
            });
            ui.add(
                egui::ProgressBar::new(snapshot.target_progress)
                    .text(format!("{:.0}%", snapshot.target_progress * 100.0)),
            );
            if snapshot.target_missing.is_empty() {
                ui.colored_label(theme::GREEN, "All requirements met — progressing.");
            } else {
                for line in snapshot.target_missing.iter().take(4) {
                    ui.colored_label(theme::AMBER, format!("• {}", line));
                }
            }
        } else {
            theme::subheading(ui, "Automatic research", theme::TEXT_FAINT);
            if let Some(active) = snapshot.active {
                ui.label(RichText::new(active.name()).size(12.4).color(theme::CYAN));
                ui.small(active.node().description);
            } else {
                ui.small("All technologies complete.");
            }
            theme::caption(
                ui,
                "Pick any available node on the tree to give this village a priority.",
            );
        }

        ui.add_space(6.0);
        theme::subheading(ui, "Available now", theme::GREEN);
        if snapshot.ready.is_empty() {
            ui.small("No programme is fully ready; institutions or materials are still missing.");
        }
        for id in snapshot.ready.iter().take(8) {
            let label = format!("{}  ·  {:.0} RP", id.name(), id.node().cost);
            if theme::action_button(ui, &label, theme::GREEN).clicked() {
                wanted = Some(*id);
            }
        }

        ui.add_space(5.0);
        theme::subheading(ui, "Reachable, waiting on institutions", theme::AMBER);
        if snapshot.waiting.is_empty() {
            ui.small("Nothing is waiting on a school, lab, workshop or materials.");
        }
        for (id, missing) in snapshot.waiting.iter().take(5) {
            ui.label(RichText::new(id.name()).size(11.4).color(theme::TEXT_DIM));
            ui.small(missing);
        }
        ui.add_space(3.0);
        ui.small(format!(
            "{} nodes are still locked by DAG prerequisites or their era gate.",
            snapshot.locked_count
        ));

        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            if theme::action_button(ui, "Back to Map", theme::CYAN).clicked() {
                self.view_mode = ViewMode::EarthSurface;
            }
            if theme::action_button(ui, "Open Tech Tree", theme::GOLD).clicked() {
                self.view_mode = ViewMode::TechTree;
                self.tech_notice = None;
                self.tech_tree.reset();
            }
        });

        if let Some(id) = wanted {
            self.set_tech_target(id);
        }
        if clear {
            self.clear_tech_target();
        }
    }

    fn draw_tech_tab(&mut self, ui: &mut egui::Ui) {
        let Some(snapshot) = self.tech_focus_snapshot() else {
            theme::empty_state(
                ui,
                "◈",
                "NO VILLAGE",
                "Wait for a settlement to form before steering research.",
            );
            return;
        };
        let mut wanted: Option<TechId> = None;
        let mut clear = false;

        theme::content_heading(ui, "Technology & Research");
        ui.label(
            RichText::new(format!(
                "{} · Era {} · {}/{} complete",
                snapshot.name,
                snapshot.era.name(),
                snapshot.completed,
                TechId::COUNT
            ))
            .size(11.4)
            .color(theme::TEXT_DIM),
        );

        if let Some(target) = snapshot.target {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                theme::badge(ui, "PLAYER TARGET", theme::GOLD);
                ui.label(RichText::new(target.name()).size(12.2).color(theme::GOLD));
            });
            ui.add(
                egui::ProgressBar::new(snapshot.target_progress)
                    .text(format!("{:.0}%", snapshot.target_progress * 100.0)),
            );
            if snapshot.target_missing.is_empty() {
                ui.colored_label(theme::GREEN, "Requirements met.");
            } else {
                for line in snapshot.target_missing.iter().take(3) {
                    ui.small(format!("• {}", line));
                }
            }
            if theme::action_button(ui, "Clear Target / Auto Research", theme::AMBER).clicked() {
                clear = true;
            }
        } else if let Some(active) = snapshot.active {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                theme::badge(ui, "AUTO RESEARCH", theme::CYAN);
                ui.label(RichText::new(active.name()).size(12.2).color(theme::CYAN));
            });
            ui.small(active.node().description);
        }

        ui.add_space(6.0);
        theme::subheading(ui, "Available now", theme::GREEN);
        for id in snapshot.ready.iter().take(6) {
            if theme::action_button(
                ui,
                &format!("Target {}", id.name()),
                theme::TEAL,
            )
            .clicked()
            {
                wanted = Some(*id);
            }
        }
        if snapshot.ready.is_empty() {
            ui.small("Nothing fully ready right now.");
        }

        ui.add_space(4.0);
        theme::subheading(ui, "Waiting on institutions", theme::AMBER);
        for (id, missing) in snapshot.waiting.iter().take(3) {
            ui.small(format!("{} — {}", id.name(), missing));
        }
        if snapshot.waiting.is_empty() {
            ui.small("No reachable programme is waiting on buildings.");
        }

        ui.add_space(6.0);
        if theme::action_button(ui, "Open Interactive Tech Tree", theme::GOLD).clicked() {
            self.view_mode = ViewMode::TechTree;
            self.tech_notice = None;
            self.tech_tree.reset();
        }
        ui.add_space(2.0);
        theme::caption(
            ui,
            "The full tree shows every prerequisite, era gate, cost and unlock. Locked nodes explain exactly what is missing.",
        );

        if let Some(id) = wanted {
            self.set_tech_target(id);
        }
        if clear {
            self.clear_tech_target();
        }
    }

    /// Empty-inspector dashboard. Instead of a lone "nothing selected" box,
    /// the rail summarizes the living world, offers the common camera and
    /// archive actions, reports the research/compute state and lists the latest
    /// real chronicle entries, so an idle inspector still reads as a finished
    /// scientific instrument. Section presence and order live in
    /// [`inspector_panels::overview_sections`] so it can be unit-tested.
    fn draw_inspector_overview(&mut self, ui: &mut egui::Ui) {
        let seed = self.sim.seed;
        let time = inspector_panels::format_year_day(self.sim.elapsed_days);
        let citizens = self.sim.beings.len();
        let wildlife = self.sim.fauna.herbivore_count + self.sim.fauna.predator_count;
        let era = self
            .sim
            .civ
            .tribes
            .iter()
            .max_by_key(|t| t.member_count)
            .map(|t| t.era.name())
            .unwrap_or("Pre-settlement");
        let villages = self.sim.civ.tribes.len();
        let structures: usize = self.sim.civ.tribes.iter().map(|t| t.buildings.len()).sum();
        let consensus = self.sim.beings.language_tracker.consensus_score * 100.0;
        let launches = self.sim.space.total_launches;
        let colonies = self.sim.space.colonies.len();

        for (index, section) in inspector_panels::overview_sections(false).iter().enumerate() {
            if index > 0 {
                ui.add_space(6.0);
            }
            match section {
                inspector_panels::OverviewSection::WorldSummary => {
                    inspector_panels::card(ui, theme::CYAN, "World Summary", |ui| {
                        theme::stat_row(ui, "Seed", &seed.to_string(), theme::GOLD);
                        theme::stat_row(ui, "Year / day", &time, theme::TEXT);
                        theme::stat_row(
                            ui,
                            "Population",
                            &format!(
                                "{} citizens · {} wildlife",
                                fmt_thousands(citizens),
                                fmt_thousands(wildlife)
                            ),
                            theme::GREEN,
                        );
                        theme::stat_row(ui, "Era", era, theme::VIOLET);
                        theme::stat_row(
                            ui,
                            "Tribes",
                            &format!("{} villages · {} structures", villages, structures),
                            theme::AMBER,
                        );
                        theme::stat_row(
                            ui,
                            "Language",
                            &format!("{:.0}% shared", consensus),
                            theme::CYAN,
                        );
                        theme::stat_row(
                            ui,
                            "Launches",
                            &format!("{} · {} colonies", launches, colonies),
                            theme::BLUE,
                        );
                    });
                }
                inspector_panels::OverviewSection::QuickActions => {
                    inspector_panels::card(ui, theme::TEAL, "Quick Actions", |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                            if theme::action_button(ui, "Smartest Citizen", theme::GOLD).clicked()
                            {
                                self.focus_smartest_being();
                            }
                            if theme::action_button(ui, "Zoom Village", theme::TEAL).clicked() {
                                if let Some(t) = self.sim.civ.tribes.first().cloned() {
                                    self.view_mode = ViewMode::EarthSurface;
                                    self.earth_center = Vec2::new(t.center_x, t.center_y);
                                    self.earth_zoom = ZoomTier::Settlement.zoom();
                                    self.selected_tribe_id = Some(t.id);
                                    self.inspector_tab = InspectorTab::Civilization;
                                }
                            }
                            if theme::action_button(ui, "Open Interior", theme::VIOLET)
                                .clicked()
                            {
                                self.focus_interior_panel();
                            }
                            if theme::action_button(ui, "Chronicle", theme::AMBER).clicked() {
                                self.inspector_tab = InspectorTab::Chronicle;
                            }
                            if theme::action_button(ui, "Tech Tree", theme::BLUE).clicked() {
                                self.view_mode = ViewMode::TechTree;
                                self.tech_notice = None;
                                self.tech_tree.reset();
                            }
                        });
                        ui.checkbox(&mut self.follow_selected_being, "Follow camera")
                            .on_hover_text(
                                "Keep the camera locked on the selected citizen or animal.",
                            );
                    });
                }
                inspector_panels::OverviewSection::Research => {
                    let research = {
                        let labs: usize =
                            self.sim.civ.tribes.iter().map(|t| t.labs as usize).sum();
                        // Cheap direct read; the full readiness snapshot is only
                        // needed by the TECH tab, not by this per-frame card.
                        let (programme, completed) = self
                            .sim
                            .civ
                            .research_focus_index(self.selected_tribe_id)
                            .and_then(|idx| self.sim.civ.tribes.get(idx))
                            .map(|tribe| {
                                let literacy = self.tribe_literacy(tribe.id);
                                let ctx = tribe.tech_context(literacy);
                                (
                                    tribe
                                        .tech
                                        .research_target()
                                        .or_else(|| tribe.tech.active_research(&ctx))
                                        .map(|id| id.name().to_string()),
                                    tribe.tech.completed_count(),
                                )
                            })
                            .unwrap_or((None, 0));
                        inspector_panels::ResearchOverview {
                            labs,
                            villages,
                            programme,
                            completed,
                            total: TechId::COUNT,
                        }
                    };
                    let gpu = self.sim.gpu_info();
                    let route = format!(
                        "{} · {}",
                        gpu_panel::status_chip_label(&gpu),
                        gpu_panel::adapter_text(&gpu, 24)
                    );
                    let kernel =
                        gpu_panel::kernel_time_text(self.sim.beings.gpu.last_kernel_ms);
                    let digest = inspector_panels::latest_lab_digest();
                    let live_signal = self.sim.beings.live_signal_report();
                    // Live citizens, not a lab cohort: levels, lessons,
                    // losses and real task outcomes.
                    let live = self.sim.beings.live_culture_report(self.sim.elapsed_days);
                    // Real live novelty/MAP-Elites readings, not a lab cohort.
                    let openended = self.sim.beings.openended_report();

                    inspector_panels::card(ui, theme::GOLD, "Research", |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                            let tone = gpu_panel::status_tone(&gpu);
                            theme::chip(
                                ui,
                                gpu_panel::status_chip_label(&gpu),
                                gpu_panel::tone_color(tone),
                            );
                            theme::chip(
                                ui,
                                &if research.labs == 0 {
                                    "NO LAB".to_string()
                                } else {
                                    format!("{} LABS", research.labs)
                                },
                                if research.labs == 0 {
                                    theme::TEXT_FAINT
                                } else {
                                    theme::GREEN
                                },
                            );
                        });
                        theme::stat_row(
                            ui,
                            "Labs",
                            &research.availability(),
                            theme::TEAL,
                        );
                        theme::stat_row(
                            ui,
                            "Programme",
                            &research.programme_label(),
                            theme::GOLD,
                        );
                        theme::stat_row_wide(
                            ui,
                            "Compute route",
                            &format!("{} · last kernel {}", route, kernel),
                            theme::BLUE,
                        );
                        let experiment = digest
                            .as_ref()
                            .map(inspector_panels::lab_digest_line)
                            .unwrap_or_else(|| {
                                "No sweep in lab_out — run scripts\\lab_experiment.ps1"
                                    .to_string()
                            });
                        let signal_volume = format!(
                            "{} recent · {} total · {} symbols in use",
                            live_signal.recent.events,
                            live_signal.cumulative.events,
                            live_signal.cumulative.symbols_in_use
                        );
                        let signal_quality = format!(
                            "MI {:.2} bits · decode {:.0}% (chance {:.0}%)",
                            live_signal.recent.mi_bits,
                            live_signal.recent.accuracy * 100.0,
                            live_signal.recent.chance_accuracy * 100.0
                        );
                        let signal_tribes = format!(
                            "{} speaking tribes · {:.0}% mean consensus",
                            live_signal
                                .tribe_consensus
                                .iter()
                                .filter(|t| t.events > 0)
                                .count(),
                            live_signal.mean_tribe_consensus() * 100.0
                        );
                        theme::stat_row_wide(ui, "Live signals", &signal_volume, theme::CYAN);
                        theme::stat_row_wide(ui, "Signal code", &signal_quality, theme::TEAL);
                        theme::stat_row_wide(ui, "Signal tribes", &signal_tribes, theme::BLUE);
                        theme::stat_row_wide(
                            ui,
                            "Last experiment",
                            &experiment,
                            theme::VIOLET,
                        );
                        theme::stat_row_wide(
                            ui,
                            "Live culture",
                            &format!(
                                "best {:.0} · mean {:.0} · peak {:.0} ({})",
                                live.best_level,
                                live.mean_level,
                                live.peak_level,
                                live.best_trait
                            ),
                            theme::GREEN,
                        );
                        theme::stat_row_wide(
                            ui,
                            "Open-ended",
                            &format!(
                                "coverage {:.0}% ({}/{}) · QD {:.1} · novelty {:.2} mean / {:.2} peak · frontier {}",
                                openended.coverage * 100.0,
                                openended.filled,
                                openended.capacity,
                                openended.qd_score,
                                openended.novelty_mean,
                                openended.novelty_max,
                                openended.frontier
                            ),
                            theme::VIOLET,
                        );
                        theme::stat_row_wide(
                            ui,
                            "Niche archive",
                            &format!(
                                "{} / {} (+{}, {} replaced) · {} lineages · {} samples · {} targets",
                                openended.archive_size,
                                openended.archive_capacity,
                                openended.archive_growth,
                                openended.archive_replacements,
                                openended.lineages,
                                openended.samples,
                                openended.curriculum_targets
                            ),
                            theme::CYAN,
                        );
                        theme::stat_row_wide(
                            ui,
                            "Lessons / losses",
                            &format!(
                                "{} taught ({} kin, {} peer, {} book) · {} lost · {:.0}% fidelity",
                                live.transmissions,
                                live.vertical_transmissions,
                                live.peer_transmissions,
                                live.book_transmissions,
                                live.losses,
                                live.mean_fidelity * 100.0
                            ),
                            theme::CYAN,
                        );
                        theme::stat_row_wide(
                            ui,
                            "Words (live)",
                            &format!(
                                "{} transmissions · best {:.0} · mean {:.0} · {:.0}% fidelity",
                                live.word_transmissions,
                                live.word_best,
                                live.word_mean,
                                live.word_fidelity * 100.0
                            ),
                            theme::TEAL,
                        );
                        theme::stat_row_wide(
                            ui,
                            "Tools (live)",
                            &format!(
                                "{} working ({:.0}% carry) · {:.2} tasks/cit-day · {} with {:.0}% vs {} bare {:.0}%",
                                live.tools.working_tools,
                                live.tools.carrying_rate * 100.0,
                                live.tools.use_rate,
                                live.tools.uses_with,
                                live.tools.success_with_tool * 100.0,
                                live.tools.uses_without,
                                live.tools.success_without_tool * 100.0
                            ),
                            theme::AMBER,
                        );
                        theme::stat_row_wide(
                            ui,
                            "Tool upkeep",
                            &format!(
                                "{:.0}% mean durability · {} repairs ({} tried) · {} breaks",
                                live.tools.mean_durability,
                                live.tools.repairs,
                                live.tools.repair_attempts,
                                live.tools.breaks
                            ),
                            theme::TEXT_DIM,
                        );
                        ui.add_space(2.0);
                        if theme::action_button(ui, "Open Tech Tree", theme::GOLD).clicked() {
                            self.view_mode = ViewMode::TechTree;
                            self.tech_notice = None;
                            self.tech_tree.reset();
                        }
                    });
                }
                inspector_panels::OverviewSection::RecentChronicle => {
                    let mut entries =
                        inspector_panels::chronicle_from_log(self.sim.civ.event_log.iter(), "Society");
                    entries.extend(
                        self.sim
                            .hazards
                            .event_log
                            .iter()
                            .map(|ev| inspector_panels::ChronicleEntry {
                                year: ev.year,
                                source: "Hazards",
                                text: ev.message.clone(),
                            }),
                    );
                    entries.extend(inspector_panels::chronicle_from_log(
                        self.sim.space.space_log.iter(),
                        "Space",
                    ));
                    let total = entries.len();

                    inspector_panels::card(ui, theme::AMBER, "Recent Chronicle", |ui| {
                        ui.horizontal(|ui| {
                            let width = (ui.available_width() - 58.0).max(80.0);
                            ui.add(
                                egui::TextEdit::singleline(&mut self.overview_chronicle_search)
                                    .hint_text("Find an event…")
                                    .desired_width(width),
                            );
                            if theme::action_button(ui, "CLEAR", theme::TEXT_DIM).clicked() {
                                self.overview_chronicle_search.clear();
                            }
                        });
                        let matched = entries
                            .iter()
                            .filter(|entry| {
                                inspector_panels::chronicle_matches(
                                    entry,
                                    &self.overview_chronicle_search,
                                )
                            })
                            .count();
                        let recent = inspector_panels::filter_chronicle(
                            entries.clone(),
                            &self.overview_chronicle_search,
                            6,
                        );
                        theme::caption(
                            ui,
                            inspector_panels::chronicle_count_label(
                                recent.len(),
                                matched,
                                total,
                            ),
                        );
                        if total == 0 {
                            theme::caption(
                                ui,
                                "No events recorded yet — the timeline is still young.",
                            );
                        } else if recent.is_empty() {
                            theme::caption(
                                ui,
                                "No event matches this search. Clear it or wait for the next entry.",
                            );
                        } else {
                            for entry in &recent {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(inspector_panels::clamp_line(
                                            &entry.line(),
                                            96,
                                        ))
                                        .size(10.4)
                                        .color(theme::TEXT_DIM),
                                    )
                                    .wrap(),
                                );
                            }
                        }
                    });
                }
                inspector_panels::OverviewSection::HowToInspect => {
                    inspector_panels::card(ui, theme::BLUE, "How to Inspect", |ui| {
                        theme::caption(
                            ui,
                            "Click a house or other building to open its live furnished interior in this panel, with the people moving inside.",
                        );
                        theme::caption(
                            ui,
                            "Click open ground to read biome, temperature, ore and 2.5D relief for that tile.",
                        );
                        theme::caption(
                            ui,
                            "Lexicon, Society, Space and Events stay live above while the world runs.",
                        );
                        theme::caption(
                            ui,
                            "RESEARCH tracks labs and the compute route; open the tech tree to steer a programme.",
                        );
                    });
                }
            }
        }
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
        theme::content_heading(ui, "How Citizens Speak");
        ui.label(format!(
            "Citizens {}  |  Citizens with a sound {}  |  Associations {}",
            beings.len(),
            speakers_with_sound,
            held_total
        ));
        ui.small(format!(
            "{} invented, {} learned by hearing, {} silent lexicons.",
            invented_total, learned_total, silent_lexicons
        ));
        ui.small("Each citizen invents sound sequences from its own energy, food, predator, social, hazard, kin, tech and sickness state. Nearby listeners ground heard sounds against their own situation.");

        // ---- Vocabulary spread -------------------------------------------
        // Read-only metrics over the real active lexicons. The pass is bounded
        // and samples evenly on very large populations, so it is safe to run
        // while the world keeps simulating.
        ui.separator();
        theme::content_heading(ui, "Vocabulary spread");
        let active = beings.active_len().min(beings.proto_lexicons.len());
        let spread = crate::sim::proto_language::VocabularySpread::analyze(
            &beings.proto_lexicons[..active],
        );
        let convergence_text = spread
            .convergence
            .map(|share| format!("{:.0}% of uses", share * 100.0))
            .unwrap_or_else(|| "no uses yet".to_string());
        egui::Grid::new("vocabulary_spread_grid")
            .num_columns(2)
            .spacing([10.0, 2.0])
            .show(ui, |ui| {
                let label = |ui: &mut egui::Ui, text: &str| {
                    ui.add(egui::Label::new(RichText::new(text).color(theme::TEXT_FAINT)));
                };
                label(ui, "Shared words");
                ui.monospace(format!("{}", spread.shared_words));
                ui.end_row();
                label(ui, "Dialects");
                ui.monospace(format!("{}", spread.dialect_meanings));
                ui.end_row();
                label(ui, "Convergence");
                ui.monospace(&convergence_text);
                ui.end_row();
                label(ui, "Private words");
                ui.monospace(format!("{}", spread.private_words));
                ui.end_row();
            });
        theme::caption(
            ui,
            "Shared = held by 3+ citizens; private = held by 1. Dialects = meanings with more than one sound form. Convergence = share of recorded utterances on each meaning's most-used form.",
        );
        if spread.unclustered_entries > 0 {
            theme::caption(
                ui,
                &format!(
                    "{} entries fell outside the meaning cap; they still count as words, not as dialect or convergence evidence.",
                    spread.unclustered_entries
                ),
            );
        }
        theme::caption(
            ui,
            &format!(
                "Mean word confidence {:.2} across {} entries{}.",
                spread.mean_confidence,
                spread.entries,
                if spread.citizens_sampled < spread.citizens_total {
                    format!(
                        " from {} of {} citizens (bounded sample)",
                        spread.citizens_sampled, spread.citizens_total
                    )
                } else {
                    String::new()
                }
            ),
        );

        // ---- Plain-language view -----------------------------------------
        // Group the sounds active citizens actually invented by the situation
        // that produced them. This is the part a player can read; the
        // statistical metrics stay collapsed below.
        ui.separator();
        theme::content_heading(ui, "Words you can hear");
        theme::caption(
            ui,
            "Sounds are invented by citizens; the meaning is the situation they used them in.",
        );
        let active = beings.active_len().min(beings.proto_lexicons.len());
        let groups = group_lexicon_by_meaning(&beings.proto_lexicons[..active], 3);
        if groups.is_empty() {
            theme::caption(
                ui,
                "No words yet. Let citizens meet and live through a few needs; each one coins sounds for its own situation.",
            );
        } else {
            for group in &groups {
                ui.add_space(5.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    ui.label(RichText::new(&group.meaning).strong().color(theme::CYAN));
                    ui.label(
                        RichText::new(format!("{} uses", group.total_uses))
                            .size(theme::FONT_CAPTION)
                            .color(theme::TEXT_FAINT),
                    );
                });
                for word in &group.words {
                    let speaker_word = if word.speakers == 1 {
                        "speaker"
                    } else {
                        "speakers"
                    };
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.label(RichText::new(&word.sound).monospace().color(theme::TEXT));
                        ui.label(
                            RichText::new(format!("{} {}", word.speakers, speaker_word))
                                .size(theme::FONT_CAPTION)
                                .color(theme::TEXT_DIM),
                        );
                        ui.label(
                            RichText::new(format!("{} uses", word.uses))
                                .size(theme::FONT_CAPTION)
                                .color(theme::TEXT_DIM),
                        );
                        ui.label(
                            RichText::new(format!("{:.0}% confidence", word.confidence * 100.0))
                                .size(theme::FONT_CAPTION)
                                .color(theme::GREEN),
                        );
                    });
                }
            }
            ui.add_space(4.0);
            theme::caption(
                ui,
                "Up to three best-attested forms per meaning. Uses counts real utterances; confidence is how strongly hearing the sound in that situation supported the meaning.",
            );
        }

        ui.separator();
        theme::content_heading(ui, "Recent conversations");
        theme::caption(
            ui,
            "Newest first. Multi-word lines follow the speaker's learned grammar; the plain translation and real decoders are shown under each line.",
        );
        if beings.recent_speech.is_empty() {
            theme::caption(
                ui,
                "No conversation yet. Raise the speed so citizens meet and speak; lines appear here as they happen.",
            );
        } else {
            for line in beings.recent_speech.iter().rev().take(8) {
                ui.label(format!("{}: \u{201c}{}\u{201d}", line.speaker, line.sound));
                let heard = if line.listener_names.is_empty() {
                    format!("{} listener(s)", line.listeners)
                } else {
                    format!(
                        "{} listener(s): {}",
                        line.listeners,
                        line.listener_names.join(", ")
                    )
                };
                if let Some(sentence) = &line.sentence {
                    theme::caption(
                        ui,
                        &format!(
                            "roles: {}  \u{00b7}  order {}  \u{00b7}  year {:.0}",
                            sentence.roles_text(),
                            sentence.order.name(),
                            line.year
                        ),
                    );
                    theme::caption(ui, &format!("translation: {}", sentence.translation));
                    theme::caption(ui, &format!("decoded by {}", heard));
                } else {
                    theme::caption(
                        ui,
                        &format!(
                            "meaning: {}  \u{00b7}  decoded by {}  \u{00b7}  year {:.0}",
                            line.meaning, heard, line.year
                        ),
                    );
                }
                if let Some(reply) = &line.reply {
                    ui.label(format!(
                        "    \u{21b3} {} replies: \u{201c}{}\u{201d}",
                        reply.listener, reply.sound
                    ));
                    let reply_heard = if reply.listener_names.is_empty() {
                        format!("{} listener(s)", reply.listeners)
                    } else {
                        format!(
                            "{} listener(s): {}",
                            reply.listeners,
                            reply.listener_names.join(", ")
                        )
                    };
                    theme::caption(
                        ui,
                        &format!(
                            "      meaning: {}  \u{00b7}  decoded by {}  \u{00b7}  year {:.0}",
                            reply.meaning, reply_heard, reply.year
                        ),
                    );
                }
            }
        }

        ui.separator();
        egui::CollapsingHeader::new("Advanced statistics")
            .default_open(false)
            .show(ui, |ui| {
                theme::caption(
                    ui,
                    "Legacy diplomacy tracker, emergent grammar and the old dictionary. These are diagnostic numbers; the words above do not depend on them.",
                );

                theme::subheading(ui, "Legacy diplomacy tracker (16 syllables)", theme::TEXT_DIM);
                theme::stat_row(
                    ui,
                    "Total utterances",
                    &format!("{}", self.sim.beings.language_tracker.total_utterances),
                    theme::TEXT,
                );
                theme::stat_row(
                    ui,
                    "Global consensus",
                    &format!(
                        "{:.1}% ({} established words)",
                        self.sim.beings.language_tracker.consensus_score * 100.0,
                        self.sim.beings.language_tracker.established_words
                    ),
                    theme::GOLD,
                );

                theme::subheading(ui, "Emergent grammar", theme::TEXT_DIM);
                let metrics = self.sim.beings.language_tracker.grammar_metrics();
                if metrics.grammars == 0 {
                    theme::caption(
                        ui,
                        "No grammar observed yet. Role order and case marking appear once citizens talk in sequences.",
                    );
                } else {
                    ui.label(format!(
                        "Grammaticality {:.0}%  |  Parse accuracy {:.0}%  |  Word-order consensus {:.0}%  |  Compositionality {:.0}%",
                        metrics.grammaticality * 100.0,
                        metrics.parse_accuracy * 100.0,
                        metrics.word_order_consensus * 100.0,
                        metrics.compositionality * 100.0,
                    ));
                    ui.small(format!(
                        "Last parse: confidence {:.0}% | grammaticality {:.0}% | ambiguity {:.0}% | role accuracy {:.0}%",
                        self.sim.beings.language_tracker.last_parse_confidence * 100.0,
                        self.sim.beings.language_tracker.last_parse_grammaticality * 100.0,
                        self.sim.beings.language_tracker.last_parse_ambiguity * 100.0,
                        self.sim.beings.language_tracker.last_parse_accuracy * 100.0,
                    ));
                    for g in self
                        .sim
                        .beings
                        .language_tracker
                        .grammars
                        .tribes
                        .iter()
                        .filter(|g| g.observations > 0 || g.parse_trials > 0)
                        .take(4)
                    {
                        ui.small(format!(
                            "Tribe {}  words {}  roles {}  confidence {:.0}%  parse {:.0}%",
                            g.tribe_id,
                            g.word_order().name(),
                            g.role_order().name(),
                            g.confidence() * 100.0,
                            g.parse_accuracy() * 100.0,
                        ));
                    }
                }

                theme::subheading(ui, "Old dictionary", theme::TEXT_DIM);
                if self.sim.beings.dictionary.is_empty() {
                    theme::caption(ui, "No legacy dictionary entries yet.");
                } else {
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
                                ui.colored_label(
                                    context_color(entry.dominant),
                                    entry.dominant.name(),
                                );
                                ui.monospace(format!("{:.0}%", entry.purity * 100.0));
                                ui.monospace(format!("{}", entry.total_uses));
                                ui.end_row();
                            }
                        });
                }
            });
    }

    fn draw_civilization_tab(&mut self, ui: &mut egui::Ui) {
        theme::content_heading(ui, "Villages, Cultures & Governments");
        if self.sim.civ.tribes.is_empty() {
            theme::empty_state(
                ui,
                "⚑",
                "NO VILLAGES YET",
                "Groups of 8 or more humanoids settle organically. Use the left rail to zoom to a village once one forms.",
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
            ui.horizontal_wrapped(|ui| {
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
                    theme::content_heading(ui, format!("{} ({})", t.name, t.culture.name()));
                });

                theme::stat_row(ui, "Era", t.era.name(), theme::TEXT_DIM);
                theme::stat_row(
                    ui,
                    "Founded / Pop",
                    &format!("Yr {:.1} / {} citizens", t.founded_year, t.member_count),
                    theme::TEXT,
                );
                theme::stat_row(ui, "Government", t.gov_type.name(), theme::GOLD);
                theme::stat_row(
                    ui,
                    "Active Policy",
                    t.policy.name(),
                    Color32::from_rgb(130, 220, 255),
                );
                let lid = t
                    .leader_id
                    .map(|id| format!("#{}", id))
                    .unwrap_or("-".into());
                theme::stat_row(
                    ui,
                    "Leader / Approval",
                    &format!("{} ({:.0}%)", lid, t.approval * 100.0),
                    theme::TEXT_DIM,
                );
                theme::stat_row(
                    ui,
                    "Tax / Next Vote",
                    &format!(
                        "{:.0}% / {:.0}d",
                        t.tax_rate * 100.0,
                        t.election_timer_days
                    ),
                    theme::TEXT_DIM,
                );
                theme::stat_row_icon(
                    ui,
                    "Food / Mats",
                    &format!("{:.0} / {:.0}", t.food_stock, t.materials),
                    theme::AMBER,
                    self.icon_atlas.icon_ref("ui/goods/food"),
                );
                theme::stat_row_icon(
                    ui,
                    "Wood / Ore / Goods",
                    &format!(
                        "{:.0} / {:.0} / {:.0}",
                        t.wood_stock, t.ore_stock, t.goods_stock
                    ),
                    Color32::from_rgb(245, 200, 95),
                    self.icon_atlas.icon_ref("ui/goods/wood"),
                );
                let homes = t.buildings.iter().filter(|b| b.kind.is_home()).count();
                theme::stat_row(
                    ui,
                    "Homes / Tools",
                    &format!("{} homes | {} tools", homes, t.tools_crafted),
                    theme::TEXT_DIM,
                );
                modern_city::draw_city_card(ui, t.era, t.member_count);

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
                            format!(" — ready, {:.0} mats", next.node().materials)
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
                        ui.small(format!("Unlocks: {}", next.node().unlocks.join(", ")));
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

                // Read-only district summary derived from real building
                // positions. A tribe without a hearth has no plan and shows
                // nothing rather than inventing districts.
                let districts = crate::sim::zoning::district_summary(&self.sim.planet, t);
                if !districts.is_empty() {
                    ui.small("Districts (buildings | quality):");
                    for row in districts {
                        ui.small(format!(
                            "  {} — {} | {:.0}%{}",
                            row.name,
                            row.buildings,
                            row.quality * 100.0,
                            if row.buildings == row.operational {
                                String::new()
                            } else {
                                format!(" ({} operational)", row.operational)
                            }
                        ));
                    }
                }

                let school_effects = self.sim.beings.schools.effects(t.id);
                let school_records: Vec<_> = self.sim.beings.schools.records_for(t.id).collect();
                if school_effects.has_school() || !school_records.is_empty() {
                    ui.add_space(4.0);
                    ui.label("Academies — real teachers, curriculum and literacy");
                    let total_capacity: u32 = school_records.iter().map(|r| r.capacity).sum();
                    ui.small(format!(
                        "Teachers {} | Students {}/{} seats | Graduates {} | Dropouts {} | Literacy {:.0}% | Lessons {} | Attendance {:.0} student-days",
                        school_effects.teachers,
                        school_effects.students,
                        total_capacity,
                        school_effects.graduates,
                        school_effects.dropouts,
                        self.tribe_literacy(t.id) * 100.0,
                        self.sim.beings.schools.total_lessons,
                        self.sim.beings.schools.total_attendance_days
                    ));
                    let name_of = |id: u64| -> String {
                        self.sim
                            .beings
                            .ids
                            .iter()
                            .position(|candidate| *candidate == id)
                            .map(|idx| self.sim.beings.names[idx].clone())
                            .unwrap_or_else(|| format!("#{id}"))
                    };
                    for record in school_records.iter().take(3) {
                        ui.small(format!(
                            "Academy #{} at ({:.0},{:.0}) — {}/{} seats, {} waiting | teacher quality {:.0}% | {:.0}% attending | books {}",
                            record.building_id,
                            record.x,
                            record.y,
                            record.enrolled,
                            record.capacity,
                            record.waiting,
                            record.teacher_quality * 100.0,
                            if record.enrolled > 0 {
                                record.attending as f32 / record.enrolled as f32 * 100.0
                            } else {
                                0.0
                            },
                            record.books
                        ));
                        ui.small(format!("   Curriculum: {}", record.curriculum.summary()));
                        let teachers: Vec<String> = record
                            .teachers
                            .iter()
                            .take(4)
                            .map(|id| name_of(*id))
                            .collect();
                        ui.small(format!(
                            "   Teachers: {}",
                            if teachers.is_empty() {
                                "none (no lesson transfer)".to_string()
                            } else {
                                teachers.join(", ")
                            }
                        ));
                        let students: Vec<String> = record
                            .students
                            .iter()
                            .take(5)
                            .map(|id| name_of(*id))
                            .collect();
                        ui.small(format!(
                            "   Students: {}{}",
                            if students.is_empty() {
                                "none".to_string()
                            } else {
                                students.join(", ")
                            },
                            if record.students.len() > 5 {
                                format!(" (+{} more)", record.students.len() - 5)
                            } else {
                                String::new()
                            }
                        ));
                    }
                    ui.small(format!(
                        "School effects: research +{:.0}% | construction +{:.0}% | health +{:.0}% | administration +{:.0}% | literacy {:.0}%",
                        school_effects.research * 100.0,
                        school_effects.construction * 100.0,
                        school_effects.health * 100.0,
                        school_effects.administration * 100.0,
                        school_effects.literacy * 100.0
                    ));
                }

                let fields = self
                    .sim
                    .civ
                    .agri
                    .fields
                    .iter()
                    .filter(|f| f.tribe_id == t.id);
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
                    if field_count > 0 {
                        soil_sum / field_count as f32 * 100.0
                    } else {
                        0.0
                    },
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
            theme::content_heading(ui, "Diplomacy, War & Language");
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
            ui.add_space(8.0);
            theme::content_heading_accent(ui, "Espionage & Accusations", theme::VIOLET);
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
            ui.add_space(8.0);
            theme::content_heading_accent(ui, "Daily Public Life", theme::GOLD);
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
            theme::content_heading(
                ui,
                format!(
                    "Economy & Trade Caravans ({} active)",
                    self.sim.civ.caravans.len()
                ),
            );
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
            theme::content_heading(ui, "Civilization Chronicle");
            ui.separator();
            for line in self.sim.civ.civ_log.iter().rev().take(10) {
                ui.small(line);
            }
        }

        let media = &self.sim.civ.media;
        if !media.event_log.is_empty() || !media.stories.is_empty() {
            ui.add_space(8.0);
            theme::content_heading_accent(ui, "Media, Public Opinion & Unrest", theme::AMBER);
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
        ui.add_space(10.0);
    }

    fn draw_systems_tab(&mut self, ui: &mut egui::Ui) {
        systems_panels::show(
            ui,
            &mut self.sim,
            &mut self.systems,
            &mut self.overlay,
            Some(&self.icon_atlas),
        );
    }

    fn draw_chronicle_tab(&mut self, ui: &mut egui::Ui) {
        remnants_panel::show(
            ui,
            &self.sim,
            &mut self.chronicle_filter,
            &mut self.chronicle_search,
            &mut self.show_remnants,
        );
    }

    fn draw_events_tab(&self, ui: &mut egui::Ui) {
        theme::content_heading_accent(ui, "Active Natural Disasters", theme::RED);
        if self.sim.hazards.disasters.is_empty() {
            theme::empty_state(
                ui,
                "🜂",
                "ALL QUIET",
                "No wildfires, eruptions, meteors or blizzards are active. The world is between catastrophes.",
            );
        } else {
            for d in &self.sim.hazards.disasters {
                let c = d.kind.color();
                ui.colored_label(
                    Color32::from_rgb(c[0], c[1], c[2]),
                    format!(
                        "• {} at ({:.0}, {:.0}) — {:.0}d left",
                        d.kind.name(),
                        d.x,
                        d.y,
                        d.remaining_days
                    ),
                );
            }
        }

        ui.add_space(8.0);
        theme::content_heading_accent(ui, "Pathogen Strains", theme::AMBER);
        if self.sim.hazards.strains.is_empty() {
            theme::empty_state(
                ui,
                "🦠",
                "NO PATHOGENS",
                "No strains have emerged. Dense settlements and trade routes raise the chance of an outbreak.",
            );
        } else {
            for s in &self.sim.hazards.strains {
                ui.label(format!(
                    "🦠 {}  ·  active {}  ·  total {}",
                    s.name, s.active_cases, s.total_cases
                ));
                theme::stat_row(
                    ui,
                    "Virulence / Antigen",
                    &format!("{:.2} / {:.2}", s.virulence, s.antigen),
                    theme::VIOLET,
                );
            }
        }

        ui.add_space(8.0);
        theme::content_heading_accent(ui, "World Chronicle", theme::CYAN);
        if self.sim.hazards.event_log.is_empty() {
            theme::empty_state(
                ui,
                "▤",
                "NO ENTRIES YET",
                "Major disasters, outbreaks and recoveries will be recorded here as the timeline advances.",
            );
        } else {
            for ev in self.sim.hazards.event_log.iter().rev() {
                ui.add(
                    egui::Label::new(
                        RichText::new(format!("[Yr {:.1}] {}", ev.year, ev.message))
                            .size(10.6)
                            .color(theme::TEXT_DIM),
                    )
                    .wrap(),
                );
            }
        }
        ui.add_space(8.0);
    }

    fn draw_space_panel(&mut self, ui: &mut egui::Ui) {
        space_panel::show(
            ui,
            &mut self.sim,
            &mut self.space_panel,
            self.selected_tribe_id,
        );
    }

    fn draw_history_chart(&self, ui: &mut egui::Ui, height: f32) {
        // Leave a few pixels for the panel scrollbar so the chart border and
        // the rightmost sample never sit under it at narrow rail widths.
        let width = (ui.available_width() - 6.0).max(72.0);
        let size = Vec2::new(width, height);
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
        let dt = ui.ctx().input(|i| i.stable_dt).clamp(0.001, 0.1);
        let center_screen = rect.center();

        // --- Smooth, cursor-anchored camera --------------------------------
        if response.hovered() {
            let scroll = ui.ctx().input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let before = self.solar_zoom_target;
                let factor = (1.0 + scroll as f64 * 0.0025).clamp(0.75, 1.35);
                let after = (before * factor).clamp(34.0, 1400.0);
                if let Some(ptr) = response.hover_pos() {
                    let anchor = DVec2::new(
                        (ptr.x - center_screen.x) as f64,
                        (ptr.y - center_screen.y) as f64,
                    );
                    // Keep the world point under the cursor stationary.
                    self.solar_center_target +=
                        anchor * (1.0 / before - 1.0 / after);
                }
                self.solar_zoom_target = after;
                if self.solar_zoom_target > 850.0 {
                    let earth_pos = self.sim.solar.earth_pos();
                    if (self.solar_center_target - earth_pos).length() < 0.30 {
                        self.enter_earth_surface();
                        return;
                    }
                }
            }
        }
        if response.dragged() {
            self.follow_earth = false;
            let delta = response.drag_delta();
            self.solar_center_target.x -= (delta.x as f64) / self.solar_zoom_target;
            self.solar_center_target.y -= (delta.y as f64) / self.solar_zoom_target;
        }
        if self.follow_earth {
            self.solar_center_target = self.sim.solar.earth_pos();
        }
        // Exponential smoothing is frame-rate independent and bounded.
        let ease = (1.0 - (-dt as f64 * 14.0).exp()).clamp(0.0, 1.0);
        self.solar_zoom += (self.solar_zoom_target - self.solar_zoom) * ease;
        self.solar_center += (self.solar_center_target - self.solar_center) * ease;
        let zoom = self.solar_zoom;

        let painter = ui.painter_at(rect);
        let space_art = space_art::SpaceArt::get(painter.ctx());

        // Deep-space backdrop with a faint galactic band.
        painter.rect_filled(rect, 0.0, Color32::from_rgb(3, 5, 11));
        let band_dir = Vec2::new(0.82, -0.57);
        let band_n = Vec2::new(-band_dir.y, band_dir.x);
        for k in 0..10 {
            let off = (k as f32 - 4.5) * 9.0;
            let a = (26.0 - (k as f32 - 4.5).abs() * 4.5).clamp(4.0, 22.0) as u8;
            let c = center_screen + band_n * off;
            let pts = vec![
                c - band_dir * rect.width() * 0.8 - band_n * 14.0,
                c + band_dir * rect.width() * 0.8 - band_n * 14.0,
                c + band_dir * rect.width() * 0.8 + band_n * 14.0,
                c - band_dir * rect.width() * 0.8 + band_n * 14.0,
            ];
            painter.add(egui::Shape::convex_polygon(
                pts,
                Color32::from_rgba_unmultiplied(120, 140, 210, a),
                Stroke::NONE,
            ));
        }

        // Soft coloured nebulae: a few huge, very faint cloud clusters so the
        // backdrop has depth instead of a flat black field.
        const NEBULAE: [(f32, f32, f32, [u8; 3]); 5] = [
            (0.18, 0.28, 0.34, [92, 58, 170]),
            (0.78, 0.22, 0.28, [40, 110, 190]),
            (0.64, 0.78, 0.36, [170, 62, 110]),
            (0.28, 0.82, 0.24, [36, 150, 150]),
            (0.9, 0.6, 0.2, [120, 70, 190]),
        ];
        let neb_drift = (self.solar_center * zoom as f64 * 0.01).x as f32;
        for (n, &(nx, ny, nr, c)) in NEBULAE.iter().enumerate() {
            let cx = rect.left() + ((nx - neb_drift * 0.0004).rem_euclid(1.0)) * rect.width();
            let cy = rect.top() + ny * rect.height();
            let breathe = 1.0 + 0.04 * (self.anim_time * 0.15 + n as f32 * 1.9).sin();
            for (scale, a) in [(1.0_f32, 5u8), (0.72, 6), (0.46, 7), (0.24, 8)] {
                painter.circle_filled(
                    Pos2::new(cx, cy),
                    nr * rect.width().min(rect.height() * 1.6) * scale * breathe,
                    Color32::from_rgba_unmultiplied(c[0], c[1], c[2], a),
                );
            }
            // Sparse pixel dust breaks up the smooth clouds and keeps the
            // backdrop in the same pixel-art language as the planets.
            let radius = nr * rect.width().min(rect.height() * 1.6) * breathe;
            for k in 0..24u32 {
                let h = k
                    .wrapping_mul(0x9E37_79B9)
                    .wrapping_add((n as u32 + 1).wrapping_mul(0x85EB_CA6B));
                let fx = (h & 0xFFFF) as f32 / 65535.0 - 0.5;
                let fy = ((h >> 16) & 0xFFFF) as f32 / 65535.0 - 0.5;
                let p = Pos2::new(
                    cx + fx * radius * 1.25,
                    cy + fy * radius * 0.75,
                );
                let size = 1.0 + (h & 1) as f32;
                let alpha = 10 + ((h >> 4) & 0x0F) as u8;
                painter.rect_filled(
                    Rect::from_center_size(p, Vec2::splat(size)),
                    0.0,
                    Color32::from_rgba_unmultiplied(c[0], c[1], c[2], alpha),
                );
            }
        }

        // The uploaded black-hole concept sits in the far background, behind
        // every orbit and body. It is scenery, not a simulated object.
        space_art.draw_black_hole(
            &painter,
            rect,
            Vec2::new(
                (self.solar_center.x * zoom) as f32,
                (self.solar_center.y * zoom) as f32,
            ),
            zoom as f32,
            self.anim_time,
        );

        // Stars: temperature colours, depth layers that drift with the camera
        // (parallax) and diffraction spikes on the brightest ones.
        let cam_px = (self.solar_center * zoom as f64).x as f32 * 0.012;
        for (idx, &(sx, sy, r, alpha)) in self.stars.iter().enumerate() {
            let layer = (r - 0.7) / 1.5; // 0 far .. 1 near
            let fx = (sx - cam_px * (0.25 + layer) / rect.width().max(1.0)).rem_euclid(1.0);
            let p = Pos2::new(
                rect.left() + fx * rect.width(),
                rect.top() + sy * rect.height(),
            );
            let tw = ((self.anim_time * (1.2 + layer * 1.6) + sx * 20.0 + idx as f32).sin() * 35.0)
                as i32;
            let a = (alpha as i32 + tw).clamp(40, 255) as u8;
            // Hash the index into a stellar colour: blue-white .. yellow .. orange.
            let heat = ((idx as f32 * 0.618_034).fract() * 3.0) as u32;
            let (cr, cg, cb) = match heat {
                0 => (170, 200, 255),
                1 => (235, 240, 255),
                _ => (255, 224, 170),
            };
            painter.circle_filled(p, r, Color32::from_rgba_unmultiplied(cr, cg, cb, a));
            if r > 1.9 && a > 170 {
                let len = r * 3.4;
                let sp = Color32::from_rgba_unmultiplied(cr, cg, cb, a / 3);
                painter.line_segment([p - Vec2::new(len, 0.0), p + Vec2::new(len, 0.0)], Stroke::new(0.7, sp));
                painter.line_segment([p - Vec2::new(0.0, len), p + Vec2::new(0.0, len)], Stroke::new(0.7, sp));
                painter.circle_filled(p, r * 2.2, Color32::from_rgba_unmultiplied(cr, cg, cb, 18));
            }
        }

        // A shooting star every few seconds, streaking across a fixed corner.
        {
            let cycle = 7.5_f32;
            let t = (self.anim_time % cycle) / cycle;
            if t < 0.07 {
                let k = t / 0.07;
                let start = Pos2::new(rect.left() + rect.width() * 0.12, rect.top() + rect.height() * 0.1);
                let dir = Vec2::new(0.8, 0.45);
                let head = start + dir * (rect.width() * 0.5 * k);
                let tail = head - dir * (rect.width() * 0.07);
                painter.line_segment(
                    [tail, head],
                    Stroke::new(1.6, Color32::from_rgba_unmultiplied(230, 240, 255, ((1.0 - k) * 220.0) as u8)),
                );
                painter.circle_filled(head, 1.8, Color32::from_rgba_unmultiplied(255, 255, 255, ((1.0 - k) * 240.0) as u8));
            }
        }

        let world_to_screen = |w: DVec2| -> Pos2 {
            let rel = (w - self.solar_center) * zoom;
            Pos2::new(
                center_screen.x + rel.x as f32,
                center_screen.y + rel.y as f32,
            )
        };

        let sun_world = self.sim.solar.bodies[0].pos;
        let sun_screen = world_to_screen(sun_world);

        // --- Orbit paths (subtle ellipses, highlighted for selection) -------
        let mut orbit_points = Vec::with_capacity(160);
        for (i, body) in self.sim.solar.bodies.iter().enumerate() {
            if body.orbit_radius <= 0.0 {
                continue;
            }
            if body.kind == BodyKind::Moon && zoom < 190.0 && self.selected_body_idx != Some(i) {
                continue;
            }
            let parent_pos = match body.parent_id {
                Some(pid) => self.sim.solar.bodies[pid].pos,
                None => DVec2::ZERO,
            };
            let selected = self.selected_body_idx == Some(i);
            let r_px = (body.orbit_radius * zoom) as f32;
            if r_px < 2.0 {
                continue;
            }
            let segments = (48.0 + r_px * 0.12).clamp(48.0, 240.0) as usize;
            orbit_points.clear();
            for k in 0..=segments {
                let ang = k as f64 / segments as f64 * std::f64::consts::TAU;
                let r = body.visual_radius_at(ang);
                let wp = parent_pos + DVec2::new(ang.cos(), ang.sin()) * r;
                let sp = world_to_screen(wp);
                // Skip off-screen orbit work early once we leave the viewport.
                orbit_points.push(sp);
            }
            let (col, w) = if selected {
                (Color32::from_rgba_unmultiplied(120, 220, 255, 190), 1.7)
            } else if body.name == "Earth" {
                (Color32::from_rgba_unmultiplied(86, 166, 255, 110), 1.2)
            } else if body.kind == BodyKind::Moon {
                (Color32::from_rgba_unmultiplied(150, 160, 190, 70), 0.9)
            } else {
                (Color32::from_rgba_unmultiplied(130, 148, 182, 58), 1.0)
            };
            painter.add(egui::Shape::line(orbit_points.clone(), Stroke::new(w, col)));
        }

        // Gas-giant moon orbits appear only when zoomed close.
        if zoom > 320.0 {
            for sat in &self.sim.solar.satellites {
                let parent = &self.sim.solar.bodies[sat.parent_id];
                let r_px = (sat.orbit_radius * zoom) as f32;
                if r_px < 5.0 {
                    continue;
                }
                let c = world_to_screen(parent.pos);
                painter.circle_stroke(
                    c,
                    r_px,
                    Stroke::new(0.8, Color32::from_rgba_unmultiplied(160, 170, 200, 42)),
                );
            }
        }

        // --- Asteroid belt --------------------------------------------------
        for ast in &self.sim.solar.asteroids {
            let pos = DVec2::new(ast.angle.cos(), ast.angle.sin()) * ast.orbit_radius;
            let sp = world_to_screen(pos);
            if rect.expand(4.0).contains(sp) {
                space_art.draw_asteroid(&painter, sp, ast.size, ast.angle);
            }
        }

        let atlas = self.atlas.as_ref();
        let mut clicked_body: Option<usize> = None;
        let click_pos = if response.clicked() {
            response.interact_pointer_pos()
        } else {
            None
        };
        let hover_pos = response.hover_pos();
        let mut label_candidates: Vec<(u8, Pos2, String, Color32)> = Vec::new();

        for (i, body) in self.sim.solar.bodies.iter().enumerate() {
            let sp = world_to_screen(body.pos);
            let radius_px = ((body.visual_radius * zoom) as f32).max(match body.kind {
                BodyKind::Star => 16.0,
                BodyKind::Moon => {
                    if zoom > 260.0 {
                        2.8
                    } else {
                        2.0
                    }
                }
                _ => 4.0,
            });

            let sun_dir = if body.kind == BodyKind::Star {
                Vec2::ZERO
            } else {
                let d = sun_screen - sp;
                if d.length_sq() > 1.0 {
                    d.normalized()
                } else {
                    Vec2::new(-1.0, 0.0)
                }
            };

            if body.kind == BodyKind::Star {
                // Animated corona: layered translucent shells plus soft rays.
                let pulse = 1.0 + 0.03 * (self.anim_time * 1.3).sin();
                for (k, a) in [(2.6, 12u8), (1.95, 26), (1.45, 58), (1.18, 120)] {
                    painter.circle_filled(
                        sp,
                        radius_px * k * pulse,
                        Color32::from_rgba_unmultiplied(255, 196 + a / 4, 90, a),
                    );
                }
                for ray in 0..12 {
                    let ang = ray as f32 / 12.0 * std::f32::consts::TAU
                        + self.anim_time * 0.07;
                    let len = radius_px * (1.5 + 0.9 * ((self.anim_time * 0.6 + ray as f32).sin() * 0.5 + 0.5));
                    painter.line_segment(
                        [
                            sp + Vec2::new(ang.cos(), ang.sin()) * radius_px * 1.05,
                            sp + Vec2::new(ang.cos(), ang.sin()) * len,
                        ],
                        Stroke::new(1.2, Color32::from_rgba_unmultiplied(255, 205, 110, 28)),
                    );
                }
            }

            // Far half of the rings sits behind the disc. The near half is
            // drawn after the planet so the ring crosses in front.
            if body.has_rings {
                let tilt = body.axial_tilt_deg.to_radians();
                let squash = (0.34 + 0.12 * tilt.sin().abs()).clamp(0.2, 0.6);
                draw_ring_arc(
                    &painter,
                    sp,
                    radius_px * 2.15,
                    squash,
                    (radius_px * 0.18).max(1.8),
                    Color32::from_rgba_unmultiplied(232, 214, 168, 170),
                    false,
                );
                draw_ring_arc(
                    &painter,
                    sp,
                    radius_px * 1.72,
                    squash,
                    (radius_px * 0.07).max(1.0),
                    Color32::from_rgba_unmultiplied(120, 98, 72, 160),
                    false,
                );
            }

            // Authored assets replace the generated discs where the upload has
            // a world: Earth, rocky worlds, volcanic Io, icy Europa and the
            // animated Moon. Venus and the gas giants keep their procedural
            // banded art because the upload has no sheet for them.
            if body.kind != BodyKind::AsteroidBelt {
                let authored = space_art.body_art(i, body.name, body.kind, self.anim_time);
                let (tex, uv, tint) = match authored {
                    Some(art) => (Some(art.texture), art.uv, art.tint),
                    None => (
                        atlas
                            .and_then(|at| at.planets.get(i))
                            .map(|t| t.id()),
                        UV_NORMAL,
                        Color32::WHITE,
                    ),
                };
                solar_shaded_disc(
                    &painter,
                    tex,
                    uv,
                    sp,
                    radius_px,
                    sun_dir,
                    body.color,
                    tint,
                );
            }

            if body.has_rings {
                let tilt = body.axial_tilt_deg.to_radians();
                let squash = (0.34 + 0.12 * tilt.sin().abs()).clamp(0.2, 0.6);
                draw_ring_arc(
                    &painter,
                    sp,
                    radius_px * 2.15,
                    squash,
                    (radius_px * 0.18).max(1.8),
                    Color32::from_rgba_unmultiplied(236, 220, 176, 200),
                    true,
                );
                draw_ring_arc(
                    &painter,
                    sp,
                    radius_px * 1.72,
                    squash,
                    (radius_px * 0.07).max(1.0),
                    Color32::from_rgba_unmultiplied(96, 78, 58, 180),
                    true,
                );
            }

            // Atmospheric rim light on the sunlit side for bodies that have one.
            if radius_px > 5.0 && body.kind != BodyKind::Star {
                let air: Option<(u8, u8, u8)> = match body.name {
                    "Earth" => Some((110, 175, 255)),
                    "Venus" => Some((255, 205, 120)),
                    "Mars" => Some((240, 150, 100)),
                    "Titan" => Some((235, 170, 80)),
                    _ => None,
                };
                if let Some((ar, ag, ab)) = air {
                    for (k, a) in [(1.10_f32, 18u8), (1.06, 34), (1.025, 70)] {
                        painter.circle_stroke(
                            sp + sun_dir * (radius_px * 0.03),
                            radius_px * k,
                            Stroke::new(
                                (radius_px * 0.05).max(1.0),
                                Color32::from_rgba_unmultiplied(ar, ag, ab, a),
                            ),
                        );
                    }
                }
            }

            // Live Mars terraforming pixel-art ocean & vegetation overlay.
            if let (Some(at), true) = (atlas, body.name == "Mars") {
                let terra = self.sim.space.mars_terraforming();
                if terra > 0.04 {
                    let a = (terra.min(1.0) * 190.0) as u8;
                    painter.image(
                        at.mars_terra_overlay.id(),
                        Rect::from_center_size(sp, Vec2::splat(radius_px * 2.0)),
                        UV_NORMAL,
                        Color32::from_rgba_unmultiplied(255, 255, 255, a),
                    );
                }
            }

            // Axial tilt hint: a subtle spin-axis line when the body is large.
            if radius_px > 7.0 && body.kind != BodyKind::Star {
                let (ax, ay) = body.axis_hint();
                let half = radius_px * 1.28;
                painter.line_segment(
                    [
                        sp + Vec2::new(-ax, -ay) * half,
                        sp + Vec2::new(ax, ay) * half * 0.55,
                    ],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(220, 235, 255, 70)),
                );
                painter.circle_filled(
                    sp + Vec2::new(-ax, -ay) * half,
                    1.4,
                    Color32::from_rgba_unmultiplied(220, 235, 255, 110),
                );
            }

            // Hover / focus ring.
            let hovered = hover_pos
                .map(|hp| hp.distance(sp) <= radius_px + 9.0)
                .unwrap_or(false);
            if hovered && self.selected_body_idx != Some(i) {
                painter.circle_stroke(
                    sp,
                    radius_px + 5.0,
                    Stroke::new(1.2, Color32::from_rgba_unmultiplied(210, 230, 255, 90)),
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
                    Stroke::new(1.6, Color32::from_rgb(120, 230, 255)),
                );
                // Small selection ticks make the focus state read at a glance.
                for k in 0..4 {
                    let a = k as f32 * std::f32::consts::FRAC_PI_2
                        + std::f32::consts::FRAC_PI_4;
                    let d = Vec2::new(a.cos(), a.sin());
                    painter.line_segment(
                        [sp + d * (radius_px + 9.0), sp + d * (radius_px + 13.0)],
                        Stroke::new(1.4, Color32::from_rgb(120, 230, 255)),
                    );
                }
            }

            if body.kind != BodyKind::Moon || zoom > 210.0 || body_col_count > 0 {
                let lbl = if body_col_count > 0 {
                    format!("{}  [{}]", body.name, body_col_count)
                } else {
                    body.name.to_string()
                };
                let (prio, col) = if Some(i) == self.selected_body_idx {
                    (0u8, Color32::from_rgb(150, 240, 255))
                } else if body.kind == BodyKind::Star {
                    (4, Color32::from_rgb(255, 224, 160))
                } else if body.kind == BodyKind::Moon {
                    (3, Color32::from_rgb(200, 206, 216))
                } else {
                    (2, Color32::from_rgb(225, 232, 244))
                };
                label_candidates.push((prio, sp + Vec2::new(0.0, radius_px + 9.0), lbl, col));
            }

            if let Some(cp) = click_pos {
                if cp.distance(sp) <= (radius_px + 10.0) {
                    clicked_body = Some(i);
                }
            }
        }

        // --- Gas-giant moons -------------------------------------------------
        for (sat_idx, sat) in self.sim.solar.satellites.iter().enumerate() {
            let sp = world_to_screen(sat.pos);
            if !rect.expand(20.0).contains(sp) {
                continue;
            }
            let r = ((sat.visual_radius * zoom) as f32).max(1.3);
            let sun_dir = {
                let d = sun_screen - sp;
                if d.length_sq() > 1.0 {
                    d.normalized()
                } else {
                    Vec2::new(-1.0, 0.0)
                }
            };
            let frame = ((self.anim_time.max(0.0) * 4.0) as usize + sat_idx * 13) % 60;
            solar_shaded_disc(
                &painter,
                Some(space_art.moon_texture()),
                space_art::moon_uv(frame),
                sp,
                r,
                sun_dir,
                sat.color,
                Color32::from_rgb(sat.color[0], sat.color[1], sat.color[2]),
            );
            if zoom > 520.0 {
                label_candidates.push((
                    5,
                    sp + Vec2::new(0.0, r + 5.0),
                    sat.name.to_string(),
                    Color32::from_rgba_unmultiplied(190, 198, 212, 210),
                ));
            }
        }

        // --- Spacecraft in transit ------------------------------------------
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

        // --- De-cluttered labels --------------------------------------------
        // Draw high-priority labels first and skip any that would collide.
        label_candidates.sort_by_key(|(prio, _, _, _)| *prio);
        let mut placed: Vec<Rect> = Vec::new();
        for (_, pos, text, col) in label_candidates {
            let width = text.chars().count() as f32 * 6.4 + 6.0;
            let r = Rect::from_center_size(pos, Vec2::new(width, 14.0));
            if placed.iter().any(|p| p.intersects(r)) {
                continue;
            }
            placed.push(r);
            painter.text(
                pos,
                egui::Align2::CENTER_TOP,
                text,
                egui::FontId::proportional(12.0),
                col,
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
    fn render_map_screen(&mut self, ui: &mut egui::Ui, rect: Rect, response: &egui::Response) {
        let action = self.map.draw(
            ui,
            rect,
            response,
            &self.sim,
            self.selected_tile,
            self.selected_tribe_id,
        );
        self.apply_map_action(action);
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

        // On first entry, fit the map to cover the viewport so the world fills
        // the panel instead of floating between empty black bands.
        if self.earth_fit_pending && rect.width() > 80.0 && rect.height() > 80.0 {
            let cover = (rect.width() / GRID_W as f32).max(rect.height() / GRID_H as f32) * 1.02;
            self.earth_zoom = self.earth_zoom.max(cover).clamp(0.55, MAX_DEEP_ZOOM);
            self.earth_fit_pending = false;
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
        self.last_world_view_tiles =
            Vec2::new(rect.width(), rect.height()) / self.earth_zoom.max(0.001);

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
        // Night factor drives both the 2.5D sun intensity and the warm ground
        // grade below. The baked texture already carries the (softened) night
        // darkening; sprites are drawn after the grade so they stay readable.
        let night = if self.show_day_night {
            night_factor(self.sim.solar.earth_day_angle)
        } else {
            0.0
        };
        if self.show_terrain_25d {
            // Layer 0/1: ground + water relief. The base texture paints the
            // ground/water; this pass adds column light and south/east walls.
            let day = (1.0 - 0.55 * night).clamp(0.45, 1.0);
            let sun = crate::sim::terrain_25d::SunLight::DEFAULT.with_intensity(day);
            self.last_terrain_stats = draw_terrain_25d(
                &painter,
                &self.sim.planet,
                map_rect,
                rect,
                self.earth_zoom,
                sun,
            );
        } else {
            self.last_terrain_stats = render_world::Terrain25dStats::default();
        }
        if night > 0.002 {
            // Warm/neutral dusk grade, ground pass only. This replaces the
            // old flat cold wash and is painted before sprites, so buildings,
            // citizens, trees and animals keep their own colours.
            painter.rect_filled(map_rect, 0.0, dusk_ground_grade(night));
        }
        // Weather ground response also paints before sprites: wetness, snow,
        // drought tint and flood puddles belong to the land, not to actors.
        draw_weather_ground_overlay(
            &painter,
            &self.sim.weather,
            &self.sim.planet,
            map_rect,
            rect,
            self.earth_zoom,
        );
        painter.rect_stroke(
            map_rect,
            0.0,
            Stroke::new(1.0, Color32::from_rgb(70, 115, 165)),
            egui::StrokeKind::Outside,
        );

        // Reduced motion pins decorative animation to a fixed phase without
        // touching `anim_time` itself or any simulation state. Core actor
        // movement (citizens, wildlife) deliberately keeps the live clock.
        let ambient_time =
            settings_panel::ambient_anim_time(self.menu_cfg.reduce_motion, self.anim_time);
        if let Some(at) = &self.atlas {
            draw_close_ground(
                &painter,
                &self.sim.planet,
                map_rect,
                rect,
                self.earth_zoom,
                ambient_time,
            );
            if settings_panel::ambient_animation_enabled(self.menu_cfg.reduce_motion) {
                draw_water_shimmer(
                    &painter,
                    &self.sim.planet,
                    map_rect,
                    rect,
                    self.earth_zoom,
                    ambient_time,
                );
            }
            // Powered street lamps sit on the ground under trees, buildings
            // and citizens. The pass is a no-op outside paved powered towns,
            // in daylight it shows dark posts, and at night it adds small warm
            // pools only where the settlement really has coverage.
            draw_street_lamps(
                &painter,
                at,
                &self.sim.civ,
                map_rect,
                rect,
                self.earth_zoom,
                night,
            );
            draw_trees(
                &painter,
                at,
                &self.sim.planet,
                map_rect,
                rect,
                self.earth_zoom,
                ambient_time,
            );
            draw_disasters(&painter, &self.sim.hazards, map_rect, self.earth_zoom);
            if self.show_tribes {
                draw_villages_and_buildings(
                    &painter,
                    at,
                    &self.sim.civ,
                    &self.sim.beings,
                    &self.sim.planet,
                    self.selected_tribe_id,
                    map_rect,
                    rect,
                    self.earth_zoom,
                    ambient_time,
                    night,
                );
            }
        }

        if self.show_remnants {
            remnants_panel::draw_remnant_markers(&painter, &self.sim, map_rect, self.earth_zoom);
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
                at,
                &self.sim.civ,
                &self.sim.beings,
                self.selected_building_id,
                // The interior is shown in the inspector, never as a cutaway
                // painted over the selected house on the map.
                false,
                map_rect,
                rect,
                self.earth_zoom,
                ambient_time,
            );
            draw_public_life(
                &painter,
                &self.sim.civ,
                map_rect,
                rect,
                self.earth_zoom,
                ambient_time,
            );
            // Carrion sits on the ground under the living animals, so a
            // scavenger visibly stands over the remains it is stripping.
            draw_carcasses(
                &painter,
                &self.sim.fauna.carcasses,
                map_rect,
                rect,
                self.earth_zoom,
                self.anim_time,
            );
            // Ids actually painted this frame. Courtship hearts/rings only
            // draw when both members are in these lists, so a hidden partner
            // can never leave a ghost couple on screen.
            let mut drawn_people: Vec<u64> = Vec::with_capacity(256);
            let mut drawn_animals: Vec<u64> = Vec::with_capacity(256);
            draw_wildlife(
                &painter,
                at,
                &self.sim.fauna,
                self.selected_fauna_id,
                map_rect,
                rect,
                self.earth_zoom,
                self.anim_time,
                &mut self.wildlife_poses,
                &mut drawn_animals,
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
            // Seasons come from Earth's orbital (year) angle — one turn per
            // ~365 days — never from `earth_day_angle`, which cycles every
            // in-game day and used to repaint every citizen four times a day.
            let season = Season::from_orbit_angle(self.sim.solar.earth_year_angle());
            draw_humanoids(
                &painter,
                at,
                &self.sim.civ,
                &self.sim.beings,
                &self.sim.planet,
                season,
                self.selected_being_id,
                self.show_signals_and_vision,
                map_rect,
                rect,
                self.earth_zoom,
                &mut self.outfits,
                &mut self.poses,
                self.anim_time,
                self.sim.elapsed_days,
                &self.sim.courtship,
                &self.sim.beings.pregnancies,
                &mut drawn_people,
            );
            draw_courtship(
                &painter,
                &self.sim.courtship,
                &self.sim.planet,
                &drawn_people,
                &drawn_animals,
                map_rect,
                rect,
                self.earth_zoom,
                ambient_time,
            );
            draw_combat_vfx(
                &painter,
                &self.sim.conflict.vfx,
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
                self.menu_cfg.reduce_motion,
            );
        }

        // Subtle vignette instead of a flat colour wash: bounded alpha (<=10)
        // so sprites and labels near the viewport edge stay legible.
        paint_vignette(&painter, rect);

        let tier = ZoomTier::from_zoom(self.earth_zoom);
        let hud = format!(
            "{}   \u{2022}   {} CHUNKS CHARTED",
            tier.label().to_uppercase(),
            self.sim.world_map.discovered_chunk_count()
        );
        let chip_font = egui::FontId::monospace(10.5);
        let chip_galley =
            painter.layout_no_wrap(hud.clone(), chip_font, Color32::from_rgb(198, 226, 255));
        let chip_size = chip_galley.size() + Vec2::new(18.0, 8.0);
        let chip_rect = Rect::from_min_size(
            rect.left_bottom() + Vec2::new(10.0, -10.0 - chip_size.y),
            chip_size,
        );
        painter.rect_filled(
            chip_rect,
            egui::CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(6, 12, 22, 205),
        );
        painter.rect_stroke(
            chip_rect,
            egui::CornerRadius::same(4),
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(90, 140, 200, 120)),
            egui::StrokeKind::Inside,
        );
        painter.galley(
            chip_rect.min + Vec2::new(9.0, 4.0),
            chip_galley,
            Color32::WHITE,
        );
        if tier == ZoomTier::Interior {
            painter.text(
                rect.left_bottom() + Vec2::new(8.0, -40.0),
                egui::Align2::LEFT_BOTTOM,
                "select a building to open its interior in the inspector",
                egui::FontId::monospace(11.0),
                Color32::from_rgb(255, 220, 150),
            );
        }
    }

    fn render_body_surface(&mut self, ui: &mut egui::Ui, rect: Rect, response: &egui::Response) {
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

        // Landing-site beacons drawn on top of the surface sprite layer so the
        // surveyed pads stay legible at every zoom level.
        let body_name = self
            .sim
            .solar
            .bodies
            .get(self.surface_body_idx)
            .map(|b| b.name)
            .unwrap_or("World");
        let sites = self.sim.space.landing_sites(self.surface_body_idx);
        for (n, site) in sites.iter().enumerate() {
            let pos = Pos2::new(
                map_rect.left() + site.x as f32 * self.offworld_zoom,
                map_rect.top() + site.y as f32 * self.offworld_zoom,
            );
            if !rect.expand(20.0).contains(pos) {
                continue;
            }
            let rad = (self.offworld_zoom * 2.6).clamp(4.0, 13.0);
            // Beacon colour communicates survey quality: green is safe and
            // productive, amber is marginal, red is a hazardous site.
            let beacon = if site.quality >= 0.70 {
                Color32::from_rgb(140, 250, 190)
            } else if site.quality >= 0.45 {
                Color32::from_rgb(255, 210, 110)
            } else {
                Color32::from_rgb(255, 120, 96)
            };
            painter.circle_filled(
                pos,
                rad,
                Color32::from_rgba_unmultiplied(beacon.r(), beacon.g(), beacon.b(), 40),
            );
            painter.circle_stroke(pos, rad, Stroke::new(1.4, beacon));
            painter.circle_filled(pos, (rad * 0.22).max(1.2), Color32::from_rgb(235, 255, 244));
            painter.text(
                pos + Vec2::new(0.0, -rad - 3.0),
                egui::Align2::CENTER_BOTTOM,
                format!("{} {} ({:.0}%)", n + 1, site.name, site.quality * 100.0),
                egui::FontId::proportional(10.0),
                Color32::from_rgb(190, 255, 215),
            );
        }

        // A compact survey caption keeps the surface view self-explanatory.
        let terra = self.sim.space.body_terraforming(self.surface_body_idx);
        let stage = crate::sim::planet::OffworldMap::terraform_stage(terra);
        let caption = format!(
            "{}  ·  {}  ·  {} landing sites  ·  terraform {:.0}%",
            body_name,
            stage.name(),
            sites.len(),
            terra * 100.0
        );
        let cap_pos = Pos2::new(rect.left() + 10.0, rect.top() + 8.0);
        let galley = painter.layout_no_wrap(
            caption,
            egui::FontId::proportional(11.0),
            Color32::from_rgb(215, 226, 240),
        );
        painter.rect_filled(
            Rect::from_min_size(
                cap_pos - Vec2::new(5.0, 3.0),
                galley.size() + Vec2::new(10.0, 6.0),
            ),
            4.0,
            Color32::from_rgba_unmultiplied(8, 12, 20, 170),
        );
        painter.galley(cap_pos, galley, Color32::from_rgb(215, 226, 240));
    }
}

/// Draw a planet/lunar disc with a per-vertex terminator. Textured bodies use
/// the sprite atlas; untextured bodies fall back to their albedo colour. The
/// lighting model is a soft Lambert term with limb darkening, so the lit side
/// always faces the Sun and the far side falls into shadow.
/// One half of a tilted ring. `front` is the lower arc, drawn after the
/// planet so it crosses in front of the disc.
fn draw_ring_arc(
    painter: &egui::Painter,
    center: Pos2,
    radius_x: f32,
    squash: f32,
    width: f32,
    color: Color32,
    front: bool,
) {
    let steps = 28;
    let mut pts = Vec::with_capacity(steps + 1);
    for k in 0..=steps {
        let t = k as f32 / steps as f32;
        let a = if front {
            t * std::f32::consts::PI
        } else {
            std::f32::consts::PI + t * std::f32::consts::PI
        };
        pts.push(center + Vec2::new(a.cos() * radius_x, a.sin() * radius_x * squash));
    }
    painter.add(egui::Shape::line(pts, Stroke::new(width, color)));
}

fn solar_shaded_disc(
    painter: &egui::Painter,
    texture: Option<egui::TextureId>,
    uv: Rect,
    center: Pos2,
    radius: f32,
    sun_dir: Vec2,
    color: [u8; 3],
    tint: Color32,
) {
    let radius = radius.max(0.6);
    let mut mesh = egui::Mesh::default();
    let segments = (radius * 1.4).clamp(16.0, 56.0) as usize;

    // Light direction in view space, biased toward the camera so the disc keeps
    // a believable lit hemisphere rather than a flat sticker.
    let sun3 = if sun_dir.length_sq() < 1.0e-4 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(sun_dir.x, sun_dir.y, 0.55).normalize()
    };
    let ambient = 0.16f32;
    let diffuse = 0.92f32;
    let shade = |n: Vec3| -> Color32 {
        let l = (ambient + diffuse * n.dot(sun3).max(0.0)).clamp(0.0, 1.15);
        let base = if texture.is_some() {
            (l * 255.0).clamp(0.0, 255.0)
        } else {
            l.clamp(0.0, 1.3)
        };
        if texture.is_some() {
            Color32::from_rgba_unmultiplied(
                (base * tint.r() as f32 / 255.0) as u8,
                (base * tint.g() as f32 / 255.0) as u8,
                (base * tint.b() as f32 / 255.0) as u8,
                tint.a(),
            )
        } else {
            Color32::from_rgba_unmultiplied(
                (color[0] as f32 * base).clamp(0.0, 255.0) as u8,
                (color[1] as f32 * base).clamp(0.0, 255.0) as u8,
                (color[2] as f32 * base).clamp(0.0, 255.0) as u8,
                tint.a(),
            )
        }
    };

    if let Some(tex) = texture {
        mesh.texture_id = tex;
    }
    let center_uv = if texture.is_some() {
        uv.center()
    } else {
        egui::epaint::WHITE_UV
    };
    let center_normal = Vec3::new(0.0, 0.0, 1.0);
    mesh.vertices.push(egui::epaint::Vertex {
        pos: center,
        uv: center_uv,
        color: shade(center_normal),
    });

    for k in 0..=segments {
        let a = k as f32 / segments as f32 * std::f32::consts::TAU;
        let (s, c) = a.sin_cos();
        let n = Vec3::new(c, s, 0.72).normalize();
        let pos = center + Vec2::new(c, s) * radius;
        let tex_uv = if texture.is_some() {
            Pos2::new(
                uv.left() + uv.width() * (0.5 + c * 0.5),
                uv.top() + uv.height() * (0.5 + s * 0.5),
            )
        } else {
            egui::epaint::WHITE_UV
        };
        mesh.vertices.push(egui::epaint::Vertex {
            pos,
            uv: tex_uv,
            color: shade(n),
        });
    }
    for k in 0..segments {
        let a = 1 + k as u32;
        let b = 1 + (k as u32 + 1) % segments as u32;
        mesh.add_triangle(0, a, b);
    }
    painter.add(egui::Shape::mesh(mesh));
}

fn draw_neural_graph(ui: &mut egui::Ui, brain: &NeuralBrain) {
    if brain.is_recurrent() {
        draw_recurrent_graph(ui, brain);
        return;
    }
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

/// The recurrent brain has 256 neurons, too many for the labelled NEAT graph.
/// A 16x16 activation matrix shows the whole network at a glance: the first
/// two rows are sensors, the third is actions, the rest is recurrent memory.
fn draw_recurrent_graph(ui: &mut egui::Ui, brain: &NeuralBrain) {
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

    painter.text(
        rect.left_top() + Vec2::new(8.0, 6.0),
        egui::Align2::LEFT_TOP,
        "DEEP RECURRENT BRAIN · 256 neurons · 208 hidden · 512 genes",
        egui::FontId::monospace(10.0),
        Color32::from_rgb(190, 205, 225),
    );

    let cols = 16usize;
    let top = rect.top() + 24.0;
    let cell = ((rect.width() - 16.0) / cols as f32)
        .min((rect.height() - 42.0) / cols as f32)
        .max(4.0);
    for i in 0..256usize {
        let col = (i % cols) as f32;
        let row = (i / cols) as f32;
        let p = Pos2::new(rect.left() + 8.0 + col * cell, top + row * cell);
        let a = brain.rnn_activation(i).unwrap_or(0.0).clamp(-1.0, 1.0);
        let fill = if a >= 0.0 {
            Color32::from_rgb(40, (75.0 + a * 170.0) as u8, 110)
        } else {
            Color32::from_rgb((85.0 + (-a) * 165.0) as u8, 52, 62)
        };
        let square = egui::Rect::from_min_size(p, Vec2::splat((cell - 1.5).max(2.0)));
        painter.rect_filled(square, 1.0, fill);
        let edge = if i < NUM_INPUTS {
            Some(Color32::from_rgb(80, 205, 255))
        } else if (NUM_INPUTS..NUM_INPUTS + NUM_OUTPUTS).contains(&i) {
            Some(Color32::from_rgb(120, 240, 165))
        } else {
            None
        };
        if let Some(color) = edge {
            painter.rect_stroke(
                square,
                1.0,
                Stroke::new(1.0, color),
                egui::StrokeKind::Inside,
            );
        }
    }

    painter.text(
        rect.left_bottom() + Vec2::new(8.0, -8.0),
        egui::Align2::LEFT_BOTTOM,
        "cyan = sensors · green = actions · teal/red = live recurrent state",
        egui::FontId::proportional(9.0),
        Color32::from_gray(150),
    );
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

/// Night darkening baked into the ground texture is softened as the camera
/// moves in, so ground detail, citizens and buildings stay readable after
/// dark. At map scale the full cycle is kept; by ~36x it is 55%.
pub(crate) fn night_zoom_softening(zoom: f32) -> f32 {
    let close = ((zoom - 6.0) / 30.0).clamp(0.0, 1.0);
    1.0 - 0.45 * close
}

/// 0 = full day, 1 = deep night, from the solar orbit angle.
pub(crate) fn night_factor(day_angle: f64) -> f32 {
    let solar = (day_angle as f32).cos();
    1.0 - (solar * 0.5 + 0.5).clamp(0.0, 1.0)
}

/// Warm/neutral dusk grade for the ground pass. Amber at dusk fading toward a
/// warm grey at deep night, always low alpha so it can tint the terrain
/// without washing out sprites drawn on top.
pub(crate) fn dusk_ground_grade(night: f32) -> Color32 {
    let n = night.clamp(0.0, 1.0);
    Color32::from_rgba_unmultiplied(
        (255.0 - 72.0 * n) as u8,
        (176.0 - 38.0 * n) as u8,
        (104.0 + 22.0 * n) as u8,
        (n * 30.0).round() as u8,
    )
}

/// Soft edge vignette: nested frames with bounded alpha, replacing a flat
/// colour wash at the edge of the view. Subtle enough to keep sprites legible.
fn paint_vignette(painter: &egui::Painter, rect: Rect) {
    let reach = (rect.width().min(rect.height()) * 0.16).clamp(10.0, 190.0);
    let steps = 8;
    let step = reach / steps as f32;
    for i in 0..steps {
        let k = i as f32 / (steps - 1) as f32;
        let alpha = (9.0 * (1.0 - k)).round() as u8 + 1;
        let frame = rect.shrink(step * i as f32 + step * 0.5);
        painter.rect_stroke(
            frame,
            0.0,
            Stroke::new(step, Color32::from_rgba_unmultiplied(8, 7, 10, alpha)),
            egui::StrokeKind::Inside,
        );
    }
}

fn dusk_color(k: f32) -> Color32 {
    const STOPS: [(f32, [u8; 3]); 7] = [
        (0.00, [5, 8, 20]),
        (0.28, [10, 16, 36]),
        (0.48, [18, 28, 56]),
        (0.64, [38, 48, 82]),
        (0.79, [92, 73, 102]),
        (0.91, [162, 101, 98]),
        (1.00, [226, 141, 92]),
    ];
    let k = k.clamp(0.0, 1.0);
    let mut lo = STOPS[0];
    let mut hi = STOPS[STOPS.len() - 1];
    for pair in STOPS.windows(2) {
        if k >= pair[0].0 && k <= pair[1].0 {
            lo = pair[0];
            hi = pair[1];
            break;
        }
    }
    let t = ((k - lo.0) / (hi.0 - lo.0).max(0.0001)).clamp(0.0, 1.0);
    Color32::from_rgb(
        (lo.1[0] as f32 + (hi.1[0] as f32 - lo.1[0] as f32) * t) as u8,
        (lo.1[1] as f32 + (hi.1[1] as f32 - lo.1[1] as f32) * t) as u8,
        (lo.1[2] as f32 + (hi.1[2] as f32 - lo.1[2] as f32) * t) as u8,
    )
}

fn menu_hero(
    ui: &mut egui::Ui,
    seed: u64,
    max_cit: usize,
    init_speed: f64,
    learned_n: usize,
    dense: bool,
) {
    let badge_text = format!("NEURAL WORLD SANDBOX  //  v{}", env!("CARGO_PKG_VERSION"));
    let badge_font = theme::pixel_soft_font(8.2);
    let badge_galley = ui
        .painter()
        .layout_no_wrap(badge_text, badge_font, theme::CYAN);
    let badge_w = badge_galley.size().x + 36.0;
    let (badge_row, _) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 21.0), egui::Sense::hover());
    let badge_rect = Rect::from_center_size(
        badge_row.center(),
        Vec2::new(badge_w.min(badge_row.width()), 19.0),
    );
    let bp = ui.painter();
    bp.rect_filled(
        badge_rect,
        egui::CornerRadius::same(3),
        Color32::from_rgba_unmultiplied(11, 22, 39, 224),
    );
    bp.rect_stroke(
        badge_rect,
        egui::CornerRadius::same(3),
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(74, 151, 213, 130)),
        egui::StrokeKind::Inside,
    );
    bp.rect_filled(
        Rect::from_center_size(
            Pos2::new(badge_rect.left() + 11.0, badge_rect.center().y),
            Vec2::splat(4.0),
        ),
        0.0,
        theme::TEAL,
    );
    bp.rect_filled(
        Rect::from_center_size(
            Pos2::new(badge_rect.right() - 11.0, badge_rect.center().y),
            Vec2::splat(4.0),
        ),
        0.0,
        theme::GOLD,
    );
    bp.galley(
        Pos2::new(
            badge_rect.center().x - badge_galley.size().x * 0.5,
            badge_rect.center().y - badge_galley.size().y * 0.5,
        ),
        badge_galley,
        theme::CYAN,
    );

    ui.add_space(if dense { 3.0 } else { 6.0 });
    let title_size = if dense {
        if ui.available_width() >= 480.0 {
            32.0
        } else {
            27.0
        }
    } else if ui.available_width() >= 760.0 {
        46.0
    } else if ui.available_width() >= 480.0 {
        39.0
    } else {
        31.0
    };
    let (title_box, _) = ui.allocate_exact_size(
        Vec2::new(
            ui.available_width(),
            title_size * if dense { 1.18 } else { 1.31 },
        ),
        egui::Sense::hover(),
    );
    let center = title_box.center();
    let p = ui.painter();
    let shadow_offset = (title_size * 0.045).max(1.0);
    p.text(
        center + Vec2::new(shadow_offset, shadow_offset + 2.0),
        egui::Align2::CENTER_CENTER,
        "GENESIS 2D",
        theme::pixel_font(title_size),
        Color32::from_rgba_unmultiplied(2, 5, 11, 220),
    );
    let title_rect = p.text(
        center,
        egui::Align2::CENTER_CENTER,
        "GENESIS 2D",
        theme::pixel_font(title_size),
        theme::GOLD,
    );
    // Underline with square end-caps and a small center notch.
    let line_y = title_rect.bottom() + 3.0;
    let half = title_rect.width() * 0.33;
    p.line_segment(
        [
            Pos2::new(center.x - half, line_y),
            Pos2::new(center.x + half, line_y),
        ],
        Stroke::new(2.0, theme::GOLD.gamma_multiply(0.75)),
    );
    for dx in [-half, half] {
        p.rect_filled(
            Rect::from_center_size(Pos2::new(center.x + dx, line_y), Vec2::splat(4.0)),
            0.0,
            theme::GOLD,
        );
    }
    p.rect_filled(
        Rect::from_center_size(Pos2::new(center.x, line_y), Vec2::new(8.0, 3.0)),
        0.0,
        theme::TEAL,
    );

    ui.add_space(if dense { 4.0 } else { 7.0 });
    ui.add(
        egui::Label::new(
            RichText::new(
                "A living world of neural minds, emergent language and interstellar ambition.",
            )
            .size(if dense { 11.2 } else { 12.8 })
            .color(theme::TEAL),
        )
        .wrap(),
    );

    ui.add_space(if dense { 6.0 } else { 8.0 });
    let seed_label = seed_display(seed);
    let minds = if learned_n > 0 {
        format!("{} minds", fmt_thousands(learned_n))
    } else {
        format!("cap {}", fmt_thousands(max_cit))
    };
    let speed = format!("{:.0}×", init_speed / 0.2);
    let version = format!("v{}", env!("CARGO_PKG_VERSION"));
    menu_stat_pills(
        ui,
        &[
            (seed_label.as_str(), theme::GOLD),
            (minds.as_str(), theme::TEAL),
            (speed.as_str(), theme::TEXT),
            (version.as_str(), theme::TEXT_DIM),
        ],
    );
}

/// Centered read-outs under the title. Each pill keeps its own gap so the
/// seed never collides with the next label.
fn menu_stat_pills(ui: &mut egui::Ui, items: &[(&str, Color32)]) {
    let font = theme::pixel_soft_font(9.0);
    let row_w = ui.available_width();
    let mut widths = Vec::with_capacity(items.len());
    for (text, color) in items {
        widths.push(
            ui.painter()
                .layout_no_wrap((*text).to_owned(), font.clone(), *color)
                .size()
                .x
                + 16.0,
        );
    }
    let gap = 8.0;
    let total = widths.iter().sum::<f32>() + gap * (items.len().saturating_sub(1) as f32);
    let (row, _) = ui.allocate_exact_size(Vec2::new(row_w, 22.0), egui::Sense::hover());
    let p = ui.painter();
    let mut x = row.center().x - total * 0.5;
    for (i, (text, color)) in items.iter().enumerate() {
        let w = widths[i];
        let rect = Rect::from_min_size(Pos2::new(x, row.top()), Vec2::new(w, 20.0));
        p.rect_filled(
            rect,
            egui::CornerRadius::same(3),
            Color32::from_rgba_unmultiplied(8, 14, 26, 210),
        );
        p.rect_stroke(
            rect,
            egui::CornerRadius::same(3),
            Stroke::new(1.0, color.gamma_multiply(0.55)),
            egui::StrokeKind::Inside,
        );
        p.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            *text,
            font.clone(),
            *color,
        );
        x += w + gap;
    }
}

fn seed_display(seed: u64) -> String {
    format!("#{:06}", seed % 1_000_000)
}

/// Group integer digits with thin separators for readable scale read-outs.
fn fmt_thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn menu_panel_header(ui: &mut egui::Ui, title: &str, right: &str, accent: Color32) {
    let (rect, _) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 26.0), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(
        Rect::from_min_size(rect.min + Vec2::new(0.0, 2.0), Vec2::new(3.0, 12.0)),
        0.0,
        accent,
    );
    p.rect_filled(
        Rect::from_min_size(rect.min + Vec2::new(4.0, 5.0), Vec2::new(3.0, 3.0)),
        0.0,
        accent.gamma_multiply(0.4),
    );
    p.text(
        Pos2::new(rect.left() + 12.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        title,
        theme::pixel_font(10.0),
        theme::TEXT,
    );
    if !right.is_empty() {
        // Keep the status label inside the header instead of painting it over
        // the title when the side panel is narrow.
        let right_font = theme::pixel_soft_font(6.6);
        let right_w = p
            .layout_no_wrap(right.to_owned(), right_font.clone(), theme::TEXT_FAINT)
            .size()
            .x;
        let title_w = p
            .layout_no_wrap(title.to_owned(), theme::pixel_font(10.0), theme::TEXT)
            .size()
            .x;
        let per_char = (right_w / right.chars().count().max(1) as f32).max(1.0);
        let budget = theme::header_right_budget(rect.width(), title_w, per_char);
        if budget >= 4 {
            let label = theme::truncate_middle(right, budget.min(right.chars().count()));
            p.text(
                Pos2::new(rect.right(), rect.center().y),
                egui::Align2::RIGHT_CENTER,
                label,
                right_font,
                theme::TEXT_FAINT,
            );
        }
    }
    let y = rect.bottom() - 1.0;
    p.line_segment(
        [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
        Stroke::new(1.0, theme::STROKE_DIM),
    );
    p.line_segment(
        [Pos2::new(rect.left(), y), Pos2::new(rect.left() + 44.0, y)],
        Stroke::new(1.0, accent.gamma_multiply(0.65)),
    );
    ui.add_space(5.0);
}

fn menu_small_button(ui: &mut egui::Ui, label: &str, accent: Color32) -> egui::Response {
    let color = if accent == theme::TEXT_DIM {
        theme::TEXT_DIM
    } else {
        accent
    };
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .font(theme::pixel_soft_font(7.3))
                .color(theme::TEXT),
        )
        .fill(theme::BG_CARD_HI)
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.55)))
        .corner_radius(egui::CornerRadius::same(3))
        .min_size(Vec2::new(0.0, 20.0)),
    )
    .on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Compact `LABEL value` read-out used by save-slot cards.
fn slot_meta_chip(ui: &mut egui::Ui, label: &str, value: &str, color: Color32) {
    ui.label(
        RichText::new(format!("{label} {value}"))
            .font(egui::FontId::monospace(9.4))
            .color(color),
    );
}

fn menu_nav_card(
    ui: &mut egui::Ui,
    width: f32,
    has_save: bool,
    settings_open: &mut bool,
    saves_open: &mut bool,
    start_new: &mut bool,
    start_tutorial: &mut bool,
    cont: &mut bool,
    exit_app: &mut bool,
    cfg: &MenuSettings,
    learned_n: usize,
    dense: bool,
    icons: Option<&IconAtlas>,
) {
    let pad = if dense { 8.0 } else { 14.0 };
    let inner_w = (width - pad * 2.0).max(280.0);
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(9, 15, 27, 243))
        .stroke(Stroke::new(1.1, theme::STROKE))
        .corner_radius(egui::CornerRadius::same(6))
        .inner_margin(egui::Margin::same(pad as i8))
        .show(ui, |ui| {
            ui.set_width(inner_w);
            ui.spacing_mut().item_spacing.x = 8.0;
            menu_panel_header(
                ui,
                "COMMAND DECK",
                if has_save {
                    "SAVE DETECTED"
                } else {
                    "FRESH TIMELINE"
                },
                theme::GOLD,
            );
            ui.spacing_mut().item_spacing.y = if dense { 5.0 } else { 8.0 };
            let card_w = ui.available_width();
            let card_h = if dense { 70.0 } else { 84.0 };
            let exit_h = if dense { 44.0 } else { 58.0 };

            if menu_action_card(
                ui,
                card_w,
                card_h,
                MenuIcon::NewWorld,
                "Free Play",
                "Start an unguided sandbox world from a fresh seed.",
                "ENTER",
                theme::GOLD,
                true,
                icons,
            )
            .clicked()
            {
                *start_new = true;
            }

            if menu_action_card(
                ui,
                card_w,
                card_h,
                MenuIcon::Tutorial,
                if cfg.tutorial_done {
                    "Tutorial (completed)"
                } else {
                    "Tutorial"
                },
                "Guided objectives checked against live state. Starts at 1000×.",
                "T",
                theme::GREEN,
                true,
                icons,
            )
            .clicked()
            {
                *start_tutorial = true;
            }

            if menu_action_card(
                ui,
                card_w,
                card_h,
                MenuIcon::Continue,
                "Continue Checkpoint",
                if has_save {
                    "Resume the autosaved world and its evolved minds."
                } else {
                    "Start a New World first to create a checkpoint."
                },
                "C",
                theme::BLUE,
                has_save,
                icons,
            )
            .clicked()
            {
                *cont = true;
            }

            let (slot_title, slot_desc) = if *saves_open {
                (
                    "Close Save Archive",
                    "Return to the live world preview.",
                )
            } else {
                (
                    "Save / Load",
                    "Archive full worlds under names, load, overwrite or delete slots.",
                )
            };
            if menu_action_card(
                ui,
                card_w,
                card_h,
                MenuIcon::SaveSlots,
                slot_title,
                slot_desc,
                "L",
                theme::VIOLET,
                true,
                icons,
            )
            .clicked()
            {
                *saves_open = !*saves_open;
                if *saves_open {
                    *settings_open = false;
                }
            }

            let (set_title, set_desc) = if *settings_open {
                ("Close Settings", "Return to the live world preview.")
            } else {
                (
                    "World Settings",
                    "Tune population, speed, accessibility, audio and seed.",
                )
            };
            if menu_action_card(
                ui,
                card_w,
                card_h,
                MenuIcon::Settings,
                set_title,
                set_desc,
                "S",
                theme::CYAN,
                true,
                icons,
            )
            .clicked()
            {
                *settings_open = !*settings_open;
                if *settings_open {
                    *saves_open = false;
                }
            }

            if menu_action_card(
                ui,
                card_w,
                exit_h,
                MenuIcon::Exit,
                "Exit to Desktop",
                "",
                "",
                theme::RED,
                true,
                icons,
            )
            .clicked()
            {
                *exit_app = true;
            }

            if !dense {
                ui.add_space(4.0);
                theme::hairline(ui);
                ui.add_space(3.0);
                ui.label(
                    RichText::new(format!(
                        "World {}    ·    cap {}    ·    {:.0}×",
                        seed_display(cfg.seed),
                        fmt_thousands(cfg.max_citizens),
                        cfg.initial_speed / 0.2
                    ))
                    .font(egui::FontId::monospace(11.0))
                    .color(theme::TEXT_DIM),
                );
                if learned_n > 0 {
                    ui.label(
                        RichText::new(format!("Checkpoint ready  ·  {} evolved minds", learned_n))
                            .size(11.5)
                            .color(theme::GREEN),
                    );
                } else {
                    ui.label(
                        RichText::new("Autosave arms after the first launch.")
                            .size(10.0)
                            .color(theme::TEXT_FAINT),
                    );
                }
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn menu_action_card(
    ui: &mut egui::Ui,
    width: f32,
    height: f32,
    icon: MenuIcon,
    title: &str,
    description: &str,
    shortcut: &str,
    accent: Color32,
    enabled: bool,
    icons: Option<&IconAtlas>,
) -> egui::Response {
    let sense = if enabled {
        egui::Sense::click()
    } else {
        egui::Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width.max(220.0), height), sense);
    let hovered = enabled && response.hovered();
    let pressed = enabled && response.is_pointer_button_down_on();
    let focused = enabled && response.has_focus();

    let fill = if !enabled {
        Color32::from_rgb(10, 16, 28)
    } else if pressed {
        Color32::from_rgb(15, 28, 48)
    } else if hovered {
        theme::BG_CARD_HI
    } else {
        theme::BG_CARD
    };

    let p = ui.painter().with_clip_rect(rect.expand(3.0));
    p.rect_filled(
        Rect::from_min_size(rect.min + Vec2::new(2.5, 3.5), rect.size()),
        egui::CornerRadius::same(4),
        Color32::from_rgba_unmultiplied(0, 0, 0, 105),
    );
    p.rect_filled(rect, egui::CornerRadius::same(4), fill);
    if enabled {
        p.rect_filled(
            rect,
            egui::CornerRadius::same(4),
            theme::accent_tint(accent, if hovered { 24 } else { 9 }),
        );
    }
    p.rect_filled(
        Rect::from_min_size(
            rect.min + Vec2::new(0.0, 8.0),
            Vec2::new(3.0, height - 16.0),
        ),
        0.0,
        if enabled { accent } else { theme::STROKE_DIM },
    );
    let border = if focused {
        Stroke::new(1.6, theme::CYAN)
    } else if hovered {
        Stroke::new(1.2, accent)
    } else {
        Stroke::new(
            1.0,
            if enabled {
                theme::STROKE
            } else {
                theme::STROKE_DIM
            },
        )
    };
    p.rect_stroke(
        rect,
        egui::CornerRadius::same(4),
        border,
        egui::StrokeKind::Inside,
    );
    if focused {
        p.rect_stroke(
            rect.shrink(3.0),
            egui::CornerRadius::same(2),
            Stroke::new(1.0, theme::accent_tint(theme::CYAN, 90)),
            egui::StrokeKind::Inside,
        );
    }

    let icon_size = if height < 54.0 { 34.0 } else { 42.0 };
    let icon_rect = Rect::from_min_size(
        rect.left_top() + Vec2::new(14.0, (height - icon_size) * 0.5),
        Vec2::splat(icon_size),
    );
    p.rect_filled(icon_rect, egui::CornerRadius::same(3), theme::BG_INSET);
    p.rect_stroke(
        icon_rect,
        egui::CornerRadius::same(3),
        Stroke::new(
            1.0,
            if enabled {
                theme::accent_tint(accent, if hovered { 190 } else { 120 })
            } else {
                theme::STROKE_DIM
            },
        ),
        egui::StrokeKind::Inside,
    );
    // The atlas glyph is the primary art. The vector painter remains as a
    // fallback for a missing texture and for tests that build a card without
    // an atlas.
    if let Some(tex) = icons.and_then(|atlas| atlas.icon_ref(icon.icon_id())) {
        let glyph_rect = Rect::from_center_size(icon_rect.center(), Vec2::splat(icon_size - 8.0));
        p.image(
            tex.id(),
            glyph_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            if enabled {
                Color32::WHITE
            } else {
                Color32::from_white_alpha(120)
            },
        );
    } else {
        paint_menu_icon(
            &p,
            icon_rect.shrink(if icon_size < 40.0 { 5.5 } else { 7.0 }),
            icon,
            if enabled { accent } else { theme::TEXT_FAINT },
        );
    }

    let text_x = icon_rect.right() + 12.0;
    let badge_label = if !enabled {
        "NO SAVE"
    } else if shortcut.is_empty() {
        ""
    } else {
        shortcut
    };
    let badge_w = if badge_label.is_empty() {
        0.0
    } else {
        (badge_label.chars().count() as f32 * 5.2 + 10.0).max(28.0)
    };
    let badge_rect = if badge_label.is_empty() {
        Rect::NOTHING
    } else {
        Rect::from_min_size(
            Pos2::new(rect.right() - 12.0 - badge_w, rect.top() + 10.0),
            Vec2::new(badge_w, 15.0),
        )
    };
    if !badge_label.is_empty() {
        p.rect_filled(badge_rect, egui::CornerRadius::same(2), theme::BG_INSET);
        p.rect_stroke(
            badge_rect,
            egui::CornerRadius::same(2),
            Stroke::new(
                1.0,
                if enabled {
                    theme::accent_tint(accent, 120)
                } else {
                    theme::STROKE_DIM
                },
            ),
            egui::StrokeKind::Inside,
        );
        p.text(
            badge_rect.center(),
            egui::Align2::CENTER_CENTER,
            badge_label,
            theme::pixel_soft_font(6.6),
            if enabled { accent } else { theme::TEXT_FAINT },
        );
    }

    let text_right = if badge_label.is_empty() {
        rect.right() - 12.0
    } else {
        badge_rect.left() - 8.0
    };
    let text_clip = Rect::from_min_max(
        Pos2::new(text_x, rect.top() + 2.0),
        Pos2::new(text_right.max(text_x + 40.0), rect.bottom() - 6.0),
    );
    let tp = p.with_clip_rect(text_clip);
    let compact = height < 70.0;
    let title_color = if !enabled {
        theme::TEXT_FAINT
    } else if hovered {
        Color32::WHITE
    } else {
        theme::TEXT
    };
    let desc_color = if enabled {
        theme::TEXT_DIM
    } else {
        theme::TEXT_FAINT
    };
    let title_y = if description.is_empty() {
        rect.center().y
    } else if compact {
        rect.top() + 16.0
    } else {
        rect.top() + 22.0
    };
    tp.text(
        Pos2::new(text_x, title_y),
        egui::Align2::LEFT_CENTER,
        title,
        egui::FontId::proportional(if compact { 14.0 } else { 16.0 }),
        title_color,
    );
    if !description.is_empty() {
        let desc_w = (text_clip.width()).max(40.0);
        let desc_font = egui::FontId::proportional(if compact { 11.0 } else { 12.0 });
        let galley = tp.layout(description.to_owned(), desc_font, desc_color, desc_w);
        let desc_y = if compact {
            rect.top() + 26.0
        } else {
            rect.top() + 36.0
        };
        tp.galley(Pos2::new(text_x, desc_y), galley, desc_color);
    }

    if enabled {
        response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, title));
        response
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text(description)
    } else {
        response.on_hover_text("No saved checkpoint yet. Start a New World first.")
    }
}

fn paint_menu_icon(p: &egui::Painter, rect: Rect, icon: MenuIcon, color: Color32) {
    let cell = rect.width().min(rect.height()) / 8.0;
    let origin = Pos2::new(rect.center().x - cell * 4.0, rect.center().y - cell * 4.0);
    let mut cells: &[(u8, u8)] = &[];
    match icon {
        MenuIcon::NewWorld => {
            // Orbit line + a small planet and moon.
            p.line_segment(
                [
                    Pos2::new(rect.left(), origin.y + cell * 4.0),
                    Pos2::new(rect.right(), origin.y + cell * 4.0),
                ],
                Stroke::new(1.0, theme::accent_tint(color, 80)),
            );
            cells = &[
                (2, 1),
                (3, 1),
                (4, 1),
                (5, 1),
                (1, 2),
                (2, 2),
                (3, 2),
                (4, 2),
                (5, 2),
                (6, 2),
                (1, 3),
                (2, 3),
                (3, 3),
                (4, 3),
                (5, 3),
                (6, 3),
                (1, 4),
                (2, 4),
                (3, 4),
                (4, 4),
                (5, 4),
                (6, 4),
                (1, 5),
                (2, 5),
                (3, 5),
                (4, 5),
                (5, 5),
                (6, 5),
                (2, 6),
                (3, 6),
                (4, 6),
                (5, 6),
            ];
        }
        MenuIcon::Tutorial => {
            // Checklist: a bordered sheet with three checked rows.
            cells = &[
                (1, 1),
                (2, 1),
                (3, 1),
                (4, 1),
                (5, 1),
                (6, 1),
                (1, 2),
                (6, 2),
                (1, 3),
                (6, 3),
                (1, 4),
                (6, 4),
                (1, 5),
                (6, 5),
                (1, 6),
                (6, 6),
                (1, 7),
                (2, 7),
                (3, 7),
                (4, 7),
                (5, 7),
                (6, 7),
            ];
            p.line_segment(
                [
                    Pos2::new(origin.x + cell * 2.0, origin.y + cell * 2.6),
                    Pos2::new(origin.x + cell * 2.8, origin.y + cell * 3.4),
                ],
                Stroke::new(1.2, color),
            );
            p.line_segment(
                [
                    Pos2::new(origin.x + cell * 2.8, origin.y + cell * 3.4),
                    Pos2::new(origin.x + cell * 4.2, origin.y + cell * 1.8),
                ],
                Stroke::new(1.2, color),
            );
            p.line_segment(
                [
                    Pos2::new(origin.x + cell * 2.0, origin.y + cell * 4.8),
                    Pos2::new(origin.x + cell * 2.8, origin.y + cell * 5.6),
                ],
                Stroke::new(1.2, color),
            );
            p.line_segment(
                [
                    Pos2::new(origin.x + cell * 2.8, origin.y + cell * 5.6),
                    Pos2::new(origin.x + cell * 4.2, origin.y + cell * 4.0),
                ],
                Stroke::new(1.2, color),
            );
        }
        MenuIcon::Continue => {
            cells = &[
                (2, 1),
                (2, 2),
                (3, 2),
                (2, 3),
                (3, 3),
                (4, 3),
                (2, 4),
                (3, 4),
                (4, 4),
                (5, 4),
                (2, 5),
                (3, 5),
                (4, 5),
                (2, 6),
                (3, 6),
                (2, 7),
            ];
        }
        MenuIcon::SaveSlots => {
            // Floppy disk: outer shell, top shutter notch, label band.
            cells = &[
                (1, 1),
                (2, 1),
                (3, 1),
                (4, 1),
                (5, 1),
                (6, 1),
                (1, 2),
                (2, 2),
                (5, 2),
                (6, 2),
                (1, 3),
                (2, 3),
                (3, 3),
                (4, 3),
                (5, 3),
                (6, 3),
                (1, 4),
                (6, 4),
                (1, 5),
                (2, 5),
                (3, 5),
                (4, 5),
                (5, 5),
                (6, 5),
                (1, 6),
                (2, 6),
                (3, 6),
                (4, 6),
                (5, 6),
                (6, 6),
                (1, 7),
                (2, 7),
                (3, 7),
                (4, 7),
                (5, 7),
                (6, 7),
            ];
        }
        MenuIcon::Settings => {
            cells = &[
                (1, 0),
                (2, 0),
                (5, 0),
                (6, 0),
                (0, 1),
                (1, 1),
                (2, 1),
                (3, 1),
                (4, 1),
                (5, 1),
                (6, 1),
                (7, 1),
                (0, 2),
                (1, 2),
                (2, 2),
                (3, 2),
                (4, 2),
                (5, 2),
                (6, 2),
                (7, 2),
                (0, 3),
                (1, 3),
                (2, 3),
                (5, 3),
                (6, 3),
                (7, 3),
                (0, 4),
                (1, 4),
                (2, 4),
                (5, 4),
                (6, 4),
                (7, 4),
                (0, 5),
                (1, 5),
                (2, 5),
                (3, 5),
                (4, 5),
                (5, 5),
                (6, 5),
                (7, 5),
                (0, 6),
                (1, 6),
                (2, 6),
                (3, 6),
                (4, 6),
                (5, 6),
                (6, 6),
                (7, 6),
                (1, 7),
                (2, 7),
                (5, 7),
                (6, 7),
            ];
        }
        MenuIcon::Exit => {
            cells = &[
                (5, 0),
                (6, 0),
                (7, 0),
                (0, 1),
                (1, 1),
                (5, 1),
                (7, 1),
                (0, 2),
                (1, 2),
                (2, 2),
                (5, 2),
                (7, 2),
                (0, 3),
                (1, 3),
                (2, 3),
                (3, 3),
                (5, 3),
                (7, 3),
                (0, 4),
                (1, 4),
                (2, 4),
                (5, 4),
                (7, 4),
                (0, 5),
                (1, 5),
                (5, 5),
                (7, 5),
                (5, 6),
                (6, 6),
                (7, 6),
            ];
        }
    }
    for &(x, y) in cells {
        let r = Rect::from_min_size(
            Pos2::new(origin.x + x as f32 * cell, origin.y + y as f32 * cell),
            Vec2::splat(cell + 0.2),
        );
        p.rect_filled(r, 0.0, color);
    }
    if icon == MenuIcon::NewWorld {
        // Ocean highlight on the planet.
        for &(x, y) in &[(2u8, 3u8), (2, 4), (3, 2), (5, 4)] {
            p.rect_filled(
                Rect::from_min_size(
                    Pos2::new(origin.x + x as f32 * cell, origin.y + y as f32 * cell),
                    Vec2::splat(cell + 0.2),
                ),
                0.0,
                Color32::from_rgba_unmultiplied(225, 246, 255, 190),
            );
        }
        let moon = Rect::from_min_size(
            Pos2::new(origin.x + 6.4 * cell, origin.y + 1.2 * cell),
            Vec2::splat(cell * 1.2),
        );
        p.rect_filled(moon, 0.0, theme::accent_tint(color, 200));
    }
    if icon == MenuIcon::Settings {
        // Punch the center hole so the gear reads at small sizes.
        p.rect_filled(
            Rect::from_min_size(
                Pos2::new(origin.x + 3.0 * cell, origin.y + 3.0 * cell),
                Vec2::splat(cell * 2.0),
            ),
            0.0,
            theme::BG_INSET,
        );
    }
}

fn menu_feature_chip(ui: &mut egui::Ui, tint: Color32, title: &str, desc: &str) {
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(16, 26, 44, 160))
        .stroke(Stroke::new(1.0, tint.gamma_multiply(0.35)))
        .corner_radius(egui::CornerRadius::same(3))
        .inner_margin(egui::Margin::symmetric(7, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (marker, _) = ui.allocate_exact_size(Vec2::splat(6.0), egui::Sense::hover());
                ui.painter().rect_filled(marker, 0.0, tint);
                ui.label(
                    RichText::new(title)
                        .font(theme::pixel_soft_font(6.4))
                        .color(tint),
                );
            });
        })
        .response
        .on_hover_text(desc);
}

fn menu_feature_row(ui: &mut egui::Ui, tint: Color32, title: &str, desc: &str, dense: bool) {
    let response = egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(16, 26, 44, 150))
        .corner_radius(egui::CornerRadius::same(3))
        .inner_margin(egui::Margin::symmetric(8, if dense { 2 } else { 4 }))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                let (marker, _) = ui.allocate_exact_size(
                    Vec2::splat(if dense { 7.0 } else { 9.0 }),
                    egui::Sense::hover(),
                );
                let p = ui.painter();
                p.rect_filled(
                    Rect::from_center_size(
                        marker.center(),
                        Vec2::splat(if dense { 5.0 } else { 7.0 }),
                    ),
                    0.0,
                    theme::accent_tint(tint, 55),
                );
                p.rect_filled(
                    Rect::from_center_size(marker.center(), Vec2::splat(3.0)),
                    0.0,
                    tint,
                );
                if dense {
                    ui.label(RichText::new(title).size(10.5).strong().color(tint));
                } else {
                    ui.vertical(|ui| {
                        ui.label(RichText::new(title).size(13.0).strong().color(tint));
                        ui.add(
                            egui::Label::new(RichText::new(desc).size(11.5).color(theme::TEXT_DIM))
                                .wrap(),
                        );
                    });
                }
            });
        })
        .response;
    if dense {
        response.on_hover_text(desc);
    }
    ui.add_space(if dense { 2.0 } else { 3.0 });
}

fn menu_studio_button(ui: &mut egui::Ui, width: f32, open: bool) -> bool {
    let inner = (width - 32.0).max(240.0);
    let response = egui::Frame::NONE
        .fill(if open {
            theme::BG_CARD_HI
        } else {
            Color32::from_rgba_unmultiplied(14, 22, 38, 232)
        })
        .stroke(Stroke::new(
            1.0,
            theme::GOLD.gamma_multiply(if open { 0.9 } else { 0.55 }),
        ))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(14, 10))
        .show(ui, |ui| {
            ui.set_width(inner);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                ui.label(
                    RichText::new("PIXEL DESIGN STUDIO")
                        .font(theme::pixel_font(11.0))
                        .color(theme::GOLD),
                );
                if inner >= 560.0 {
                    ui.label(
                        RichText::new("Draw sprites, keep layers, export JSON and PNG")
                            .size(12.0)
                            .color(theme::TEXT_DIM),
                    );
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    theme::badge(ui, "D", theme::CYAN);
                    ui.label(
                        RichText::new("open")
                            .size(11.0)
                            .color(theme::TEXT_FAINT),
                    );
                });
            });
        })
        .response
        .interact(egui::Sense::click());
    if response.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    response.clicked()
}

fn menu_footer(ui: &mut egui::Ui) {
    ui.add_space(4.0);
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(4, 8, 15, 188))
        .stroke(Stroke::new(1.0, theme::STROKE_DIM))
        .corner_radius(egui::CornerRadius::same(3))
        .inner_margin(egui::Margin::symmetric(12, 5))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.vertical_centered(|ui| {
                ui.label(
                    RichText::new(format!(
                        "GENESIS 2D  |  v{}  |  RUST + EGUI  |  BOMBA LABS",
                        env!("CARGO_PKG_VERSION")
                    ))
                    .font(theme::pixel_soft_font(7.4))
                    .color(theme::TEXT_DIM),
                );
                ui.label(
                    RichText::new("Made with care for the curious.")
                        .size(10.0)
                        .color(theme::TEXT_FAINT),
                );
            });
        });
}

// ---------------------------------------------------------------------------
// Layout helpers (pure, unit-tested)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
struct MenuLayout {
    content_w: f32,
    single_w: f32,
    dense: bool,
    two_col: bool,
    top_pad: f32,
}

/// Pick the start-menu layout for the current viewport. Wide screens get a
/// two-column command deck; anything below ~900px collapses to one tidy
/// column, and short viewports switch to compact spacing. The bounds keep the
/// layout safe down to 768px wide without clipping card content.
fn menu_layout(avail_w: f32, avail_h: f32) -> MenuLayout {
    let content_w = (avail_w - 36.0).clamp(320.0, 1080.0);
    let dense = avail_h < 820.0;
    let top_pad = if dense {
        ((avail_h - 560.0) * 0.12).clamp(2.0, 10.0)
    } else {
        ((avail_h - 548.0) * 0.34).clamp(8.0, 48.0)
    };
    let two_col = content_w >= 900.0 && avail_h >= 540.0;
    MenuLayout {
        content_w,
        single_w: content_w.min(620.0),
        dense,
        two_col,
        top_pad,
    }
}

/// Width of the floating tutorial card. It stays compact on 1024x768 and
/// 1280x720 and never grows wider than the window minus a small gutter.
fn tutorial_card_width(screen_w: f32) -> f32 {
    let preferred = (screen_w * 0.34).clamp(300.0, 380.0);
    preferred.min((screen_w - 32.0).max(260.0))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StatusBarDetail {
    Full,
    Compact,
    Minimal,
}

/// How much hint/meta text the bottom bar can afford at a given window width.
/// `Compact` drops the long key list and autosave label so 1024px windows stay
/// on one clean line.
fn status_bar_detail(width: f32) -> StatusBarDetail {
    if width >= 1180.0 {
        StatusBarDetail::Full
    } else if width >= 820.0 {
        StatusBarDetail::Compact
    } else {
        StatusBarDetail::Minimal
    }
}

/// Small all-caps label that opens a control group in the HUD.
fn hud_group_label(ui: &mut egui::Ui, text: &str, color: Color32) {
    ui.label(
        RichText::new(text)
            .font(theme::pixel_soft_font(6.8))
            .color(color.gamma_multiply(0.82)),
    );
}

/// Vertical rule between HUD control groups; more legible than a full separator.
fn hud_rule(ui: &mut egui::Ui) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(9.0, 16.0), egui::Sense::hover());
    ui.painter().line_segment(
        [
            Pos2::new(rect.center().x, rect.top() + 2.0),
            Pos2::new(rect.center().x, rect.bottom() - 2.0),
        ],
        Stroke::new(1.0, theme::STROKE_DIM),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menu_layout_is_two_column_on_desktop() {
        let l = menu_layout(1440.0, 900.0);
        assert!(l.two_col);
        assert!(!l.dense);
        assert!((l.content_w - 1080.0).abs() < 0.1);
        assert!(l.single_w <= 620.0);
    }

    #[test]
    fn menu_layout_stays_single_column_at_1024() {
        // 1024 still fits two columns when tall enough...
        let wide = menu_layout(1024.0, 800.0);
        assert!(wide.two_col);
        // ...but collapses cleanly when the viewport is short.
        let short = menu_layout(1024.0, 520.0);
        assert!(!short.two_col);
        assert_eq!(short.single_w, 620.0);
    }

    #[test]
    fn menu_layout_fits_768_and_narrow() {
        let l = menu_layout(768.0, 600.0);
        assert!(!l.two_col);
        assert!(l.dense);
        assert!(l.content_w <= 732.0);
        assert!(l.single_w <= l.content_w);

        let tiny = menu_layout(600.0, 480.0);
        assert!(!tiny.two_col);
        assert_eq!(tiny.content_w, 564.0);
        assert!(tiny.single_w <= 564.0);
    }

    #[test]
    fn status_bar_adapts_to_width() {
        assert_eq!(status_bar_detail(1440.0), StatusBarDetail::Full);
        assert_eq!(status_bar_detail(1024.0), StatusBarDetail::Compact);
        assert_eq!(status_bar_detail(768.0), StatusBarDetail::Minimal);
    }

    #[test]
    fn tutorial_card_fits_1024_and_1280() {
        for w in [768.0, 1024.0, 1280.0] {
            let card = tutorial_card_width(w);
            assert!(card >= 260.0, "card too narrow at {w}: {card}");
            assert!(card <= w - 32.0 + 0.1, "card overflows at {w}: {card}");
        }
        assert!(tutorial_card_width(1280.0) >= tutorial_card_width(1024.0));
        assert!(tutorial_card_width(1024.0) >= 300.0);
    }

    #[test]
    fn inspector_tabs_have_distinct_scroll_identities() {
        let keys: Vec<&str> = [
            InspectorTab::Entity,
            InspectorTab::Language,
            InspectorTab::Civilization,
            InspectorTab::Tech,
            InspectorTab::Space,
            InspectorTab::Events,
            InspectorTab::Chronicle,
            InspectorTab::Systems,
        ]
        .iter()
        .map(|tab| tab.scroll_key())
        .collect();
        let mut unique = keys.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), keys.len());
        assert!(keys.iter().all(|key| key.starts_with("inspector_scroll_")));
    }

    #[test]
    fn thousands_separator_groups_digits() {
        assert_eq!(fmt_thousands(0), "0");
        assert_eq!(fmt_thousands(42), "42");
        assert_eq!(fmt_thousands(2_200), "2,200");
        assert_eq!(fmt_thousands(1_234_567), "1,234,567");
    }

    #[test]
    fn night_tint_softens_with_zoom_and_stays_bounded() {
        // Full cycle at map scale, softened at close range.
        assert!((night_zoom_softening(1.0) - 1.0).abs() < 1e-6);
        assert!(night_zoom_softening(20.0) < night_zoom_softening(8.0));
        assert!((night_zoom_softening(60.0) - 0.55).abs() < 1e-3);

        // Solar angle -> night factor.
        assert!(night_factor(0.0) < 0.01);
        assert!(night_factor(std::f64::consts::PI) > 0.99);

        // The ground grade is always low-alpha, warm/neutral, invisible by day.
        assert_eq!(dusk_ground_grade(0.0).a(), 0);
        for n in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
            let c = dusk_ground_grade(n);
            assert!(c.a() <= 30, "dusk grade alpha {} is a wash", c.a());
            assert!(c.r() >= c.b(), "dusk grade must not be a cold cast");
        }
    }

    // ---- Language inspector view-model tests -----------------------------

    const HUNGRY_CTX: [i16; 8] = [0, -800, 0, 0, 0, 0, 0, 0];
    const FULL_CTX: [i16; 8] = [0, 900, 0, 0, 0, 0, 0, 0];
    const DANGER_CTX: [i16; 8] = [0, 0, 0, 0, 900, 0, 0, 0];

    fn test_lex_entry(
        word: u16,
        context: [i16; 8],
        uses: u32,
        confidence: f32,
    ) -> crate::sim::proto_language::LexEntry {
        crate::sim::proto_language::LexEntry {
            sound: crate::sim::proto_language::SoundSeq::from_word(word),
            context: crate::sim::proto_language::ContextVec::new(context),
            strength: 0.5,
            uses,
            confidence,
        }
    }

    fn test_lexicon(
        entries: Vec<crate::sim::proto_language::LexEntry>,
    ) -> crate::sim::proto_language::ProtoLexicon {
        let mut lexicon = crate::sim::proto_language::ProtoLexicon::new();
        lexicon.entries = entries;
        lexicon
    }

    #[test]
    fn language_meaning_groups_are_ordered_by_real_uses() {
        let first = test_lexicon(vec![
            test_lex_entry(0x11, HUNGRY_CTX, 5, 0.4),
            test_lex_entry(0x12, DANGER_CTX, 2, 0.5),
        ]);
        let second = test_lexicon(vec![
            test_lex_entry(0x11, HUNGRY_CTX, 3, 0.7),
            test_lex_entry(0x13, FULL_CTX, 9, 0.6),
        ]);
        let groups = group_lexicon_by_meaning(&[first, second], 3);

        let names: Vec<&str> = groups.iter().map(|group| group.meaning.as_str()).collect();
        assert_eq!(names, vec!["full belly", "hungry", "in danger"]);

        let hungry = &groups[1];
        assert_eq!(hungry.total_uses, 8);
        assert_eq!(hungry.words.len(), 1);
        assert_eq!(hungry.words[0].speakers, 2);
        assert_eq!(hungry.words[0].uses, 8);
        assert!((hungry.words[0].confidence - 0.7).abs() < 1e-6);
    }

    #[test]
    fn language_meaning_groups_sort_words_and_truncate_to_three() {
        let lexicon = test_lexicon(vec![
            test_lex_entry(0x11, HUNGRY_CTX, 4, 0.4),
            test_lex_entry(0x12, HUNGRY_CTX, 1, 0.9),
            test_lex_entry(0x13, HUNGRY_CTX, 3, 0.5),
            test_lex_entry(0x14, HUNGRY_CTX, 2, 0.8),
        ]);
        let groups = group_lexicon_by_meaning(&[lexicon], 3);

        assert_eq!(groups.len(), 1);
        let group = &groups[0];
        // The header total keeps all four words even though one is hidden.
        assert_eq!(group.total_uses, 10);
        let uses: Vec<u32> = group.words.iter().map(|word| word.uses).collect();
        assert_eq!(uses, vec![4, 3, 2]);
        assert_eq!(group.words.len(), 3);
    }

    #[test]
    fn language_speakers_count_citizens_not_duplicate_entries() {
        let lexicon = test_lexicon(vec![
            test_lex_entry(0x11, HUNGRY_CTX, 2, 0.2),
            test_lex_entry(0x11, HUNGRY_CTX, 3, 0.8),
        ]);
        let groups = group_lexicon_by_meaning(&[lexicon], 3);

        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].total_uses, 5);
        assert_eq!(groups[0].words.len(), 1);
        assert_eq!(groups[0].words[0].speakers, 1);
        assert_eq!(groups[0].words[0].uses, 5);
        assert!((groups[0].words[0].confidence - 0.8).abs() < 1e-6);
    }

    #[test]
    fn language_empty_lexicons_have_no_meaning_groups() {
        assert!(group_lexicon_by_meaning(&[], 3).is_empty());
        assert!(
            group_lexicon_by_meaning(&[crate::sim::proto_language::ProtoLexicon::new()], 3)
                .is_empty()
        );
    }

    #[test]
    fn language_recent_conversations_are_newest_first_and_truncated() {
        use crate::sim::beings::SpokenLine;
        use std::collections::VecDeque;

        let mut lines = VecDeque::new();
        lines.push_back(SpokenLine {
            speaker_id: 1,
            speaker: "Ana".into(),
            sound: "ka".into(),
            meaning: "hungry".into(),
            year: 1.0,
            listeners: 0,
            listener_names: Vec::new(),
            reply: None,
            sentence: None,
        });
        lines.push_back(SpokenLine {
            speaker_id: 2,
            speaker: "Bo".into(),
            sound: "te".into(),
            meaning: "safe ground".into(),
            year: 2.0,
            listeners: 1,
            listener_names: Vec::new(),
            reply: None,
            sentence: None,
        });
        lines.push_back(SpokenLine {
            speaker_id: 3,
            speaker: "Cy".into(),
            sound: "mo".into(),
            meaning: "in danger".into(),
            year: 3.0,
            listeners: 3,
            listener_names: Vec::new(),
            reply: None,
            sentence: None,
        });

        let rows = recent_conversation_rows(&lines, 2);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].headline, "Cy: \"mo\"");
        assert_eq!(rows[1].headline, "Bo: \"te\"");
        assert!(rows[0].detail.contains("heard by 3 listeners"));
        assert!(rows[1].detail.contains("heard by 1 listener"));
        assert!(rows[1].detail.contains("year 2.0"));
        assert!(rows.iter().all(|row| row.detail.is_ascii()));

        let empty = std::collections::VecDeque::new();
        assert!(recent_conversation_rows(&empty, 8).is_empty());
    }

    #[test]
    fn language_conversation_row_degrades_without_sentence() {
        let row = conversation_row("Ana", "ka", "hungry", 1, 4.5, None);
        assert_eq!(row.headline, "Ana: \"ka\"");
        assert!(row.sentence.is_none());
        assert!(!row.detail.contains("says:"));
        assert!(row.detail.contains("meaning: hungry"));
        assert!(row.detail.contains("1 listener"));
        assert!(row.detail.contains("year 4.5"));

        let with_sentence =
            conversation_row("Bo", "te", "safe ground", 0, 5.0, Some("  all is well  "));
        assert_eq!(with_sentence.sentence.as_deref(), Some("all is well"));

        let blank = conversation_row("Cy", "mo", "in danger", 2, 6.0, Some("   "));
        assert!(blank.sentence.is_none());
    }
}
