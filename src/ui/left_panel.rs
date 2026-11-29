//! Left control rail: a calm, grouped dashboard for players.
//!
//! Everything a player needs day to day lives in five clearly titled,
//! collapsible sections. Diagnostics and world-editing cheats are folded into
//! a `PERFORMANCE` and a `DEVELOPER` section that start closed, so the default
//! view is short, aligned and free of clipped labels.

use super::*;
use eframe::egui::Sense;

/// One consistent vertical rhythm for every block in the rail.
const GAP: f32 = 8.0;

/// Entry point called from the side panel body.
pub(super) fn show(ui: &mut egui::Ui, app: &mut GenesisApp) {
    menu_panel_header(ui, "SYSTEM TELEMETRY", "LIVE FEED", theme::TEAL);

    // ---- OVERVIEW -----------------------------------------------------
    section(ui, "overview", "OVERVIEW", "●", theme::GOLD, section_default_open("OVERVIEW"), |ui| {
        overview(ui, app);
    });

    // ---- WORLD --------------------------------------------------------
    section(ui, "world", "WORLD", "◆", theme::AMBER, section_default_open("WORLD"), |ui| {
        world(ui, app);
    });

    // ---- CAMERA -------------------------------------------------------
    section(ui, "camera", "CAMERA", "○", theme::BLUE, section_default_open("CAMERA"), |ui| {
        camera(ui, app);
    });

    // ---- LAYERS -------------------------------------------------------
    section(ui, "layers", "LAYERS", "■", theme::TEAL, section_default_open("LAYERS"), |ui| {
        layers(ui, app);
    });

    // ---- PERFORMANCE (collapsed by default) ---------------------------
    section(
        ui,
        "performance",
        "PERFORMANCE",
        "▬",
        theme::TEXT_FAINT,
        section_default_open("PERFORMANCE"),
        |ui| performance(ui, app),
    );

    // ---- DEVELOPER (collapsed by default) -----------------------------
    section(
        ui,
        "developer",
        "DEVELOPER",
        "⚙",
        theme::RED,
        section_default_open("DEVELOPER"),
        |ui| developer(ui, app),
    );

    ui.add_space(GAP);
}

// ---------------------------------------------------------------------------
// Sections
// ---------------------------------------------------------------------------

fn overview(ui: &mut egui::Ui, app: &mut GenesisApp) {
    let era = app.sim.civ.highest_era.name();
    let land_pct =
        (app.sim.planet.land_tiles as f32 / (GRID_W * GRID_H) as f32) * 100.0;
    ui.horizontal_wrapped(|ui| {
        theme::badge(ui, era, theme::VIOLET);
        theme::badge(ui, &format!("YR {:.1}", app.sim.years()), theme::TEXT_FAINT);
    });

    theme::stat_row(
        ui,
        "Citizens",
        &fmt_thousands(app.sim.beings.len()),
        theme::GOLD,
    );
    theme::stat_row(
        ui,
        "Wildlife (H/P/Sea)",
        &wildlife_summary(
            app.sim.fauna.herbivore_count,
            app.sim.fauna.predator_count,
            app.sim.fauna.aquatic_aerial_count,
        ),
        theme::TEXT,
    );
    theme::stat_row(
        ui,
        "Temp / Land",
        &format!(
            "{:.1} C / {:.0}%",
            app.sim.planet.mean_surface_temp_c, land_pct
        ),
        theme::CYAN,
    );
    theme::stat_row(
        ui,
        "Villages / Era",
        &format!("{} / {}", app.sim.civ.tribes.len(), era),
        theme::BLUE,
    );
    theme::stat_row(
        ui,
        "Food / Health",
        &format!(
            "{:.0}% / {:.0}%",
            app.sim.weather.global_food_pressure * 100.0,
            app.sim.beings.avg_immunity * 100.0
        ),
        theme::GREEN,
    );
    theme::stat_row(
        ui,
        "Language",
        &format!(
            "{:.0}% · {}/16 words",
            app.sim.beings.language_tracker.consensus_score * 100.0,
            app.sim.beings.language_tracker.established_words
        ),
        theme::GREEN,
    );
    theme::stat_row(
        ui,
        "Inventions / Gen",
        &format!(
            "{} · G{}",
            app.sim.beings.total_inventions, app.sim.beings.max_generation
        ),
        theme::GOLD,
    );
    theme::stat_row(
        ui,
        "Sick / Speaking",
        &format!(
            "{} · {:.0}%",
            app.sim.beings.infected_count,
            app.sim.beings.signaling_ratio * 100.0
        ),
        theme::TEXT,
    );
    theme::stat_row(
        ui,
        "Colonies / Space pop",
        &format!(
            "{} · {}",
            app.sim.space.colonies.len(),
            app.sim.space.total_space_population()
        ),
        theme::GREEN,
    );

    // Fine-grained civ bookkeeping is useful but not essential, so it lives
    // behind a closed sub-section instead of padding the default view.
    sub_section(ui, "civic", "CIVIC LEDGER", theme::BLUE, |ui| {
        theme::stat_row(
            ui,
            "Homes / Votes / Tools",
            &format!(
                "{} / {} / {}",
                app.sim.civ.total_homes_built,
                app.sim.civ.total_elections_held,
                app.sim.civ.total_tools_crafted
            ),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Trades / Caravans",
            &format!(
                "{} / {}",
                app.sim.beings.total_p2p_trades, app.sim.civ.total_caravan_trades
            ),
            theme::GOLD,
        );
        theme::stat_row(
            ui,
            "Crafted goods / Academy",
            &format!(
                "{} / {}",
                app.sim.civ.total_goods_manufactured, app.sim.beings.total_school_graduations
            ),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Home births / Gen",
            &format!(
                "{} / G{}",
                app.sim.beings.home_births, app.sim.beings.max_generation
            ),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Seed / Launches",
            &format!("{} / {}", app.sim.seed, app.sim.space.total_launches),
            theme::TEXT_DIM,
        );
        if let Some(t) = app.sim.civ.tribes.iter().max_by_key(|t| t.member_count) {
            let ctx = t.tech_context(0.5);
            let next = t.tech.active_research(&ctx);
            theme::caption(
                ui,
                format!(
                    "Tech {}/{} · {}",
                    t.tech.completed_count(),
                    TechId::COUNT,
                    next.map(|id| format!("researching {}", id.name()))
                        .unwrap_or_else(|| "all known technologies complete".to_string())
                ),
            );
        }
    });

    // History keeps its legend and chart, just with a little breathing room.
    ui.add_space(GAP);
    ui.horizontal(|ui| {
        theme::subheading(ui, "History", theme::TEXT_FAINT);
        if let Some(last) = app.sim.history.back() {
            ui.label(
                RichText::new(format!("{:.1} yr", last.year))
                    .font(egui::FontId::monospace(9.4))
                    .color(theme::TEXT_FAINT),
            );
        }
    });
    legend(ui);
    app.draw_history_chart(ui);
}

fn world(ui: &mut egui::Ui, app: &mut GenesisApp) {
    let weather = &app.sim.weather;
    theme::stat_row(
        ui,
        "Rain / Soil",
        &format!(
            "{:.0}% / {:.0}%",
            weather.mean_rainfall * 100.0,
            weather.mean_soil_moisture * 100.0
        ),
        theme::CYAN,
    );
    theme::stat_row(
        ui,
        "Food stress",
        &format!("{:.0}%", weather.global_food_pressure * 100.0),
        theme::AMBER,
    );
    theme::stat_row(
        ui,
        "Fires / Flood days",
        &format!(
            "{} / {:.0}",
            weather.total_fires, weather.total_flood_days
        ),
        theme::TEXT,
    );
    theme::stat_row(
        ui,
        "Drought days",
        &format!("{:.0}", weather.total_drought_days),
        theme::AMBER,
    );

    let mut alerts = 0;
    ui.horizontal_wrapped(|ui| {
        if weather.mean_soil_moisture < 0.30 {
            theme::badge(ui, "DROUGHT", theme::AMBER);
            alerts += 1;
        }
        if weather.total_flood_days > 0.0 && weather.mean_rainfall > 0.55 {
            theme::badge(ui, "FLOOD RISK", theme::BLUE);
            alerts += 1;
        }
        if alerts == 0 {
            theme::badge(ui, "STABLE", theme::GREEN);
        }
    });
    // One newest headline only: no scrolling wall of event logs.
    if let Some(event) = weather.recent_events(1).next() {
        theme::caption(ui, format!("Yr {:.1} · {}", event.year, event.message));
    }

    theme::subheading(ui, "World rules", theme::TEXT_FAINT);
    check_row(
        ui,
        &mut app.sim.beings.nursery_enabled,
        "Nursery (prevent extinction)",
        "Keeps a breeding pair alive when a population collapses",
    );
    ui.add(egui::Slider::new(&mut app.sim.max_beings, 200..=3500).text("Humans"));
    ui.add(egui::Slider::new(&mut app.sim.max_population, 1000..=14000).text("Wildlife"));
}

fn camera(ui: &mut egui::Ui, app: &mut GenesisApp) {
    wide_button(ui, "Smartest Citizen", theme::GOLD, |app| {
        app.focus_smartest_being();
    }, app);
    if let Some(first_tribe) = app.sim.civ.tribes.first().cloned() {
        wide_button(ui, "Zoom Village", theme::TEAL, move |app| {
            app.view_mode = ViewMode::EarthSurface;
            app.earth_center = Vec2::new(first_tribe.center_x, first_tribe.center_y);
            app.earth_zoom = ZoomTier::Settlement.zoom();
            app.selected_tribe_id = Some(first_tribe.id);
            app.inspector_tab = InspectorTab::Civilization;
            app.follow_selected_being = false;
        }, app);
    }
    wide_button(ui, "Deep Zoom Interior", theme::VIOLET, |app| {
        app.focus_deep_interior();
    }, app);

    // Live multi-scale LOD readout.
    let tier = ZoomTier::from_zoom(app.earth_zoom);
    let wm = &app.sim.world_map;
    theme::caption(
        ui,
        format!(
            "LOD {} · zoom {:.2} · {}/{} chunks",
            tier.label(),
            app.earth_zoom,
            wm.active_chunk_count(),
            crate::sim::world_map::MAX_ACTIVE_CHUNKS
        ),
    );
    theme::caption(
        ui,
        format!(
            "{} continents · {} oceans · {} landmarks",
            wm.continents().count(),
            wm.oceans().count(),
            wm.landmarks().len()
        ),
    );
    theme::caption(
        ui,
        format!(
            "{:.1} MB chunks · {} charted",
            wm.memory_estimate_bytes() as f32 / (1024.0 * 1024.0),
            wm.discovered_chunk_count()
        ),
    );
}

fn layers(ui: &mut egui::Ui, app: &mut GenesisApp) {
    ui.horizontal_wrapped(|ui| {
        for (overlay, label) in [
            (MapOverlay::Biome, "Biomes"),
            (MapOverlay::Temperature, "Temp"),
            (MapOverlay::Biomass, "Biomass"),
        ] {
            if theme::tab(ui, app.overlay == overlay, label)
                .on_hover_text(format!("Colour the map by {label}"))
                .clicked()
            {
                app.overlay = overlay;
            }
        }
    });
    check_row(
        ui,
        &mut app.show_signals_and_vision,
        "Words, signals & vision",
        "Show speech bubbles, signals and vision cones",
    );
    check_row(
        ui,
        &mut app.show_tribes,
        "Villages, homes & buildings",
        "Show settlements and constructed buildings",
    );
    check_row(
        ui,
        &mut app.show_terrain_25d,
        "2.5D terrain relief",
        "Draw relief shading for terrain columns",
    );
    check_row(
        ui,
        &mut app.show_day_night,
        "Day / night cycle",
        "Shadow the surface with the local day cycle",
    );
    if app.show_day_night && app.sim.time_scale > 2.5 {
        theme::caption(ui, "Auto-dimmed at high warp.");
    }
}

fn performance(ui: &mut egui::Ui, app: &mut GenesisApp) {
    theme::stat_row(
        ui,
        "Render FPS / Substeps",
        &format!("{:.1} (x{})", app.fps_smooth, app.last_substeps),
        theme::GREEN,
    );
    let gpu = app.sim.gpu_info();
    let (gpu_label, gpu_color) = if gpu.enabled {
        (
            format!(
                "{} · {}",
                gpu.adapter.as_deref().unwrap_or("GPU"),
                gpu.backend.as_deref().unwrap_or("")
            ),
            theme::GREEN,
        )
    } else if gpu.available {
        ("Available · CPU".to_string(), theme::AMBER)
    } else if gpu.feature_compiled {
        ("CPU fallback".to_string(), theme::AMBER)
    } else {
        ("CPU only".to_string(), theme::TEXT_FAINT)
    };
    theme::stat_row(ui, "GPU Compute", &gpu_label, gpu_color);
    theme::stat_row(
        ui,
        "Step Wild / AI",
        &format!(
            "{:.2} / {:.2} ms",
            app.sim.fauna.last_step_ms, app.sim.beings.last_step_ms
        ),
        theme::TEXT,
    );
    theme::stat_row(
        ui,
        "Seed / Biomass",
        &format!("{} / {:.0}", app.sim.seed, app.sim.planet.total_biomass),
        theme::TEXT,
    );
    theme::stat_row(
        ui,
        "Hidden / Links",
        &format!(
            "{:.2} / {:.1}",
            app.sim.beings.avg_hidden_neurons, app.sim.beings.avg_connections
        ),
        theme::TEXT_DIM,
    );
    theme::stat_row(
        ui,
        "Complexity",
        &format!("{:.1}", app.sim.beings.avg_complexity),
        theme::TEXT_DIM,
    );
    gpu_panel::section(ui, app);
}

fn developer(ui: &mut egui::Ui, app: &mut GenesisApp) {
    theme::subheading(ui, "Hazards & epidemics", theme::TEXT_FAINT);
    let cur_yr = app.sim.years();
    ui.horizontal_wrapped(|ui| {
        if theme::action_button(ui, "Volcano", theme::RED).clicked() {
            app.sim
                .hazards
                .spawn_disaster(&app.sim.planet, DisasterKind::Volcano, cur_yr);
            app.enter_earth_surface();
        }
        if theme::action_button(ui, "Meteor", theme::AMBER).clicked() {
            app.sim
                .hazards
                .spawn_disaster(&app.sim.planet, DisasterKind::Meteor, cur_yr);
            app.enter_earth_surface();
        }
        if theme::action_button(ui, "Blizzard", theme::CYAN).clicked() {
            app.sim
                .hazards
                .spawn_disaster(&app.sim.planet, DisasterKind::Blizzard, cur_yr);
            app.enter_earth_surface();
        }
        if theme::action_button(ui, "Drought", theme::AMBER).clicked() {
            app.sim
                .hazards
                .spawn_disaster(&app.sim.planet, DisasterKind::Drought, cur_yr);
            app.enter_earth_surface();
        }
        if theme::action_button(ui, "Outbreak", theme::VIOLET).clicked() {
            app.sim.hazards.spawn_pathogen(cur_yr);
            app.enter_earth_surface();
        }
    });

    theme::subheading(ui, "Weather", theme::TEXT_FAINT);
    ui.horizontal_wrapped(|ui| {
        if theme::action_button(ui, "Rain Storm", theme::CYAN).clicked() {
            let x = GRID_W as f32 * 0.5;
            let y = GRID_H as f32 * 0.5;
            app.sim.weather.spawn_storm(x, y, 110.0, 0.9, 60.0, 0.0);
        }
        if theme::action_button(ui, "Drought", theme::AMBER).clicked() {
            let x = GRID_W as f32 * 0.5;
            let y = GRID_H as f32 * 0.5;
            app.sim
                .weather
                .spawn_drought(x, y, 100.0, 0.9, 90.0, app.sim.years());
        }
    });

    theme::subheading(ui, "Population", theme::TEXT_FAINT);
    ui.horizontal_wrapped(|ui| {
        if theme::action_button(ui, "+100 Humans", theme::GOLD).clicked() {
            app.sim.beings.spawn_proto_beings(&app.sim.planet, 100);
        }
        if theme::action_button(ui, "+600 Wildlife", theme::TEAL).clicked() {
            app.sim.fauna.spawn_batch(&app.sim.planet, Species::Deer, 200);
            app.sim.fauna.spawn_batch(&app.sim.planet, Species::Bison, 120);
            app.sim.fauna.spawn_batch(&app.sim.planet, Species::Boar, 100);
            app.sim.fauna.spawn_batch(&app.sim.planet, Species::Wolf, 80);
            app.sim.fauna.spawn_batch(&app.sim.planet, Species::Fish, 100);
        }
    });

    theme::subheading(ui, "World reset", theme::TEXT_FAINT);
    if theme::action_button(ui, "New Earth Seed (1280×640)", theme::RED).clicked() {
        let new_seed: u64 = rand::thread_rng().gen();
        app.sim.reset(new_seed);
        app.selected_being_id = None;
        app.selected_fauna_id = None;
        app.selected_tribe_id = None;
        app.selected_tile = None;
        app.tex_dirty_timer = 1.0;
        app.offworld_dirty_timer = 1.0;
    }
}

// ---------------------------------------------------------------------------
// Small widgets
// ---------------------------------------------------------------------------

/// A full-width section bar with an accent notch, an icon and a caret.
/// Open state is kept in egui memory, keyed by `key`.
fn section(
    ui: &mut egui::Ui,
    key: &str,
    title: &str,
    icon: &str,
    accent: Color32,
    default_open: bool,
    add: impl FnOnce(&mut egui::Ui),
) {
    let id = ui.make_persistent_id(("left_panel_section", key));
    let mut open = ui.data_mut(|d| d.get_temp::<bool>(id).unwrap_or(default_open));

    let width = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 24.0), Sense::click());
    let p = ui.painter();
    if resp.hovered() {
        p.rect_filled(rect, egui::CornerRadius::same(3), theme::BG_CARD);
    }
    // Accent bar.
    p.rect_filled(
        egui::Rect::from_min_size(rect.min + Vec2::new(0.0, 4.0), Vec2::new(3.0, 16.0)),
        0.0,
        accent,
    );
    // Caret.
    let cx = rect.left() + 11.0;
    let cy = rect.center().y;
    let stroke = Stroke::new(1.6, accent);
    if open {
        p.line_segment(
            [
                egui::Pos2::new(cx - 3.5, cy - 1.5),
                egui::Pos2::new(cx, cy + 2.0),
            ],
            stroke,
        );
        p.line_segment(
            [
                egui::Pos2::new(cx, cy + 2.0),
                egui::Pos2::new(cx + 3.5, cy - 1.5),
            ],
            stroke,
        );
    } else {
        p.line_segment(
            [
                egui::Pos2::new(cx - 1.5, cy - 3.5),
                egui::Pos2::new(cx + 2.0, cy),
            ],
            stroke,
        );
        p.line_segment(
            [
                egui::Pos2::new(cx + 2.0, cy),
                egui::Pos2::new(cx - 1.5, cy + 3.5),
            ],
            stroke,
        );
    }
    p.text(
        rect.min + Vec2::new(21.0, 12.0),
        egui::Align2::LEFT_CENTER,
        icon,
        theme::pixel_soft_font(9.0),
        accent,
    );
    p.text(
        rect.min + Vec2::new(36.0, 12.0),
        egui::Align2::LEFT_CENTER,
        title,
        theme::pixel_font(9.0),
        theme::TEXT,
    );
    // Fading rule under the header.
    let y = rect.bottom() - 1.0;
    p.line_segment(
        [
            egui::Pos2::new(rect.left(), y),
            egui::Pos2::new(rect.right(), y),
        ],
        Stroke::new(1.0, theme::STROKE_DIM),
    );
    p.line_segment(
        [
            egui::Pos2::new(rect.left(), y),
            egui::Pos2::new(rect.left() + 42.0, y),
        ],
        Stroke::new(1.0, accent.gamma_multiply(0.65)),
    );

    if resp.clicked() {
        open = !open;
        ui.data_mut(|d| d.insert_temp(id, open));
    }
    if open {
        ui.add_space(6.0);
        add(ui);
        ui.add_space(GAP);
    }
}

/// Lighter nested section used inside a parent section (e.g. the civic ledger).
fn sub_section(ui: &mut egui::Ui, key: &str, title: &str, accent: Color32, add: impl FnOnce(&mut egui::Ui)) {
    let id = ui.make_persistent_id(("left_panel_subsection", key));
    let mut open = ui.data_mut(|d| d.get_temp::<bool>(id).unwrap_or(false));
    let (rect, resp) = ui.allocate_exact_size(
        Vec2::new(ui.available_width(), 20.0),
        Sense::click(),
    );
    let p = ui.painter();
    if resp.hovered() {
        p.rect_filled(rect, egui::CornerRadius::same(3), theme::BG_CARD);
    }
    p.rect_filled(
        egui::Rect::from_min_size(rect.min + Vec2::new(0.0, 5.0), Vec2::new(2.0, 10.0)),
        0.0,
        accent,
    );
    let cx = rect.left() + 10.0;
    let cy = rect.center().y;
    let stroke = Stroke::new(1.4, accent);
    if open {
        p.line_segment(
            [
                egui::Pos2::new(cx - 3.0, cy - 1.5),
                egui::Pos2::new(cx, cy + 1.5),
            ],
            stroke,
        );
        p.line_segment(
            [
                egui::Pos2::new(cx, cy + 1.5),
                egui::Pos2::new(cx + 3.0, cy - 1.5),
            ],
            stroke,
        );
    } else {
        p.line_segment(
            [
                egui::Pos2::new(cx - 1.5, cy - 3.0),
                egui::Pos2::new(cx + 1.5, cy),
            ],
            stroke,
        );
        p.line_segment(
            [
                egui::Pos2::new(cx + 1.5, cy),
                egui::Pos2::new(cx - 1.5, cy + 3.0),
            ],
            stroke,
        );
    }
    p.text(
        rect.min + Vec2::new(20.0, 10.0),
        egui::Align2::LEFT_CENTER,
        title,
        theme::pixel_soft_font(7.4),
        accent,
    );
    if resp.clicked() {
        open = !open;
        ui.data_mut(|d| d.insert_temp(id, open));
    }
    if open {
        ui.add_space(4.0);
        add(ui);
        ui.add_space(4.0);
    }
}

/// Checkbox whose label wraps instead of being clipped at the panel edge.
fn check_row(ui: &mut egui::Ui, value: &mut bool, label: &str, hover: &str) {
    ui.horizontal(|ui| {
        ui.checkbox(value, "");
        let resp = ui.add(
            egui::Label::new(RichText::new(label).size(11.4).color(theme::TEXT_DIM))
                .wrap()
                .sense(Sense::click()),
        );
        if resp.clicked() {
            *value = !*value;
        }
        resp.on_hover_text(hover);
    });
}

/// Full-width action button so camera controls read as one aligned stack.
fn wide_button(
    ui: &mut egui::Ui,
    label: &str,
    accent: Color32,
    action: impl FnOnce(&mut GenesisApp),
    app: &mut GenesisApp,
) {
    let resp = ui.add_sized(
        Vec2::new(ui.available_width(), 24.0),
        egui::Button::new(RichText::new(label).size(11.4).color(theme::TEXT))
            .fill(theme::BG_CARD)
            .stroke(Stroke::new(1.0, accent.gamma_multiply(0.42)))
            .corner_radius(egui::CornerRadius::same(3)),
    );
    if resp
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .clicked()
    {
        action(app);
    }
}

/// History chart legend. Chips wrap to a second line on narrow panels instead
/// of running under the scrollbar.
fn legend(ui: &mut egui::Ui) {
    ui.horizontal_wrapped(|ui| {
        for (color, text) in [
            (theme::GOLD, "AI"),
            (theme::VIOLET, "Brain"),
            (theme::RED, "Sick"),
            (theme::TEAL, "Herb"),
            (Color32::from_rgb(255, 105, 80), "Pred"),
        ] {
            let (dot, _) = ui.allocate_exact_size(Vec2::splat(5.0), Sense::hover());
            ui.painter().rect_filled(dot, 0.0, color);
            ui.label(
                RichText::new(text)
                    .font(theme::pixel_soft_font(6.4))
                    .color(theme::TEXT_DIM),
            );
        }
    });
}

// ---------------------------------------------------------------------------
// Pure helpers (tested)
// ---------------------------------------------------------------------------

/// Sections that must start collapsed to keep the default view clean.
pub(super) fn section_default_open(title: &str) -> bool {
    matches!(title, "OVERVIEW" | "WORLD" | "CAMERA" | "LAYERS")
}

/// Compact one-line wildlife summary, narrowed for the left rail's width.
pub(super) fn wildlife_summary(herbivores: usize, predators: usize, aquatic_aerial: usize) -> String {
    format!("{herbivores} / {predators} / {aquatic_aerial}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostics_and_cheats_start_collapsed() {
        assert!(section_default_open("OVERVIEW"));
        assert!(section_default_open("LAYERS"));
        assert!(!section_default_open("PERFORMANCE"));
        assert!(!section_default_open("DEVELOPER"));
    }

    #[test]
    fn wildlife_summary_is_compact() {
        assert_eq!(wildlife_summary(12, 3, 40), "12 / 3 / 40");
        assert!(wildlife_summary(1234, 567, 890).len() <= 16);
    }
}
