//! Left control rail: a calm, grouped dashboard for players.
//!
//! Everything a player needs day to day lives in six clearly titled,
//! collapsible sections. Diagnostics and world-editing cheats are folded into
//! a `PERFORMANCE` and a `DEVELOPER` section that start closed, so the default
//! view is short, aligned and free of clipped labels.
//!
//! A compact status strip (ERA / GPU / LAB / population health) sits directly
//! under the rail header. All of its text and colour choices come from pure
//! helpers at the bottom of this module so they can be tested without an egui
//! context.

use super::*;
use crate::sim::gpu::GpuInfo;
use eframe::egui::Sense;

/// One consistent vertical rhythm for every block in the rail.
const GAP: f32 = 8.0;

/// Sections always shown, in order. Kept here so grouping can be tested.
pub(super) const SECTION_TITLES: [&str; 6] = [
    "OVERVIEW",
    "WORLD",
    "CAMERA",
    "LAYERS",
    "PERFORMANCE",
    "DEVELOPER",
];

/// Entry point called from the side panel body.
pub(super) fn show(ui: &mut egui::Ui, app: &mut GenesisApp) {
    let density = rail_density(ui.available_width());
    menu_panel_header(ui, "SYSTEM TELEMETRY", "LIVE FEED", theme::TEAL);
    status_chips(ui, app);
    ui.add_space(GAP);

    // ---- OVERVIEW -----------------------------------------------------
    section(ui, "overview", "OVERVIEW", "●", theme::GOLD, section_default_open("OVERVIEW"), |ui| {
        overview(ui, app, density);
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

/// Compact status strip: era, accelerator, research lab and population health.
/// Chips wrap at narrow rail widths instead of overflowing.
fn status_chips(ui: &mut egui::Ui, app: &GenesisApp) {
    let era = app.sim.civ.highest_era.name();
    let gpu = app.sim.gpu_info();
    let (active, completed) = match app.sim.civ.tribes.iter().max_by_key(|t| t.member_count) {
        Some(t) => {
            let ctx = t.tech_context(0.5);
            (
                t.tech.active_research(&ctx).is_some(),
                t.tech.completed_count(),
            )
        }
        None => (false, 0),
    };
    let lab = lab_state(active, completed, TechId::COUNT);
    let population = app.sim.beings.len();
    let infected_ratio = if population == 0 {
        0.0
    } else {
        app.sim.beings.infected_count as f32 / population as f32
    };
    let health = population_health(
        population,
        app.sim.beings.avg_immunity,
        app.sim.weather.global_food_pressure,
        infected_ratio,
    );

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = theme::SPACE_1;
        theme::badge(ui, &era_chip_text(era), theme::VIOLET);
        let (gpu_text, gpu_color) = gpu_chip(&gpu);
        theme::badge(ui, gpu_text, gpu_color);
        theme::badge(ui, lab_chip_text(lab), lab_color(lab));
        theme::badge(ui, pop_health_text(health), pop_health_color(health));
    });
}

// ---------------------------------------------------------------------------
// Sections
// ---------------------------------------------------------------------------

fn overview(ui: &mut egui::Ui, app: &mut GenesisApp, density: RailDensity) {
    let era = app.sim.civ.highest_era.name();
    let land_pct =
        (app.sim.planet.land_tiles as f32 / (GRID_W * GRID_H) as f32) * 100.0;
    // Era already lives in the status strip, so the overview badge keeps only
    // the timeline and the village count.
    ui.horizontal_wrapped(|ui| {
        theme::badge(ui, &format!("YR {:.1}", app.sim.years()), theme::TEXT_FAINT);
        theme::badge(
            ui,
            &format!("{} VILLAGES", app.sim.civ.tribes.len()),
            theme::BLUE,
        );
    });
    ui.add_space(theme::SPACE_1);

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
        "Curiosity / Competence",
        &format!(
            "{:.0}% / {:.0}%",
            app.sim.beings.avg_curiosity * 100.0,
            app.sim.beings.avg_competence * 100.0
        ),
        theme::VIOLET,
    );
    theme::stat_row(
        ui,
        "Learning / Exploring",
        &format!(
            "{:.0}% · {:.0}%",
            app.sim.beings.avg_learning_progress * 100.0,
            app.sim.beings.exploration_pct * 100.0
        ),
        theme::CYAN,
    );
    theme::stat_row(
        ui,
        "Goals won / Explore events",
        &format!(
            "{} / {}",
            app.sim.beings.goal_successes, app.sim.beings.total_explorations
        ),
        theme::TEXT,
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
        theme::stat_row_icon(
            ui,
            "Crafted goods / Academy",
            &format!(
                "{} / {}",
                app.sim.civ.total_goods_manufactured, app.sim.beings.total_school_graduations
            ),
            theme::TEXT,
            app.icon_atlas.icon_ref("ui/goods/goods"),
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

    // Living lineage census: one pass over the genomes, capped to eight rows.
    // It sits under the overview stats and just above the history chart.
    lineage::show(ui, app);

    // History keeps its legend and chart, sized from the current rail density
    // so it never runs under the scrollbar or off the panel edge.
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
    app.draw_history_chart(ui, history_chart_height(density));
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

    // Compact weather card: current front, intensity, duration and reach.
    // All values are read from the simulated front list; nothing is invented.
    let flood_pressure = weather
        .pressures
        .iter()
        .map(|p| p.flood)
        .sum::<f32>()
        / weather.pressures.len().max(1) as f32;
    theme::card(ui, theme::CYAN, "Weather front", |ui| {
        match weather.dominant_front() {
            Some(front) => {
                let accent = match front.kind {
                    crate::sim::weather::EpisodeKind::Storm => theme::BLUE,
                    crate::sim::weather::EpisodeKind::Drought => theme::AMBER,
                };
                theme::stat_row(ui, "Front", front.kind.front_name(), accent);
                theme::stat_row(
                    ui,
                    "Intensity",
                    &format!("{:.0}%", front.intensity * 100.0),
                    accent,
                );
                theme::stat_row(
                    ui,
                    "Remaining",
                    &format!("{:.0} d", front.remaining_days),
                    theme::TEXT,
                );
                theme::stat_row(
                    ui,
                    "Regions",
                    &format!("{}", front.affected_regions),
                    theme::TEXT_DIM,
                );
                theme::caption(
                    ui,
                    format!(
                        "Near ({:.0}, {:.0}) · {} active front{}",
                        front.x,
                        front.y,
                        weather.episodes.len(),
                        if weather.episodes.len() == 1 { "" } else { "s" }
                    ),
                );
            }
            None => {
                theme::stat_row(ui, "Front", "None", theme::TEXT_DIM);
                theme::caption(ui, "No regional storm or drought is active.");
            }
        }
        theme::stat_row(
            ui,
            "Ground",
            &format!(
                "soil {:.0}% · flood {:.0}%",
                weather.mean_soil_moisture * 100.0,
                flood_pressure * 100.0
            ),
            theme::TEXT_DIM,
        );
    });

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
    // Frame budget: the sim cost is measured around `Simulation::advance`, the
    // draw cost around everything else in the frame (layout, world passes and
    // the surface texture refresh).
    let budget_total = app.frame_sim_ms + app.frame_draw_ms;
    theme::stat_row(
        ui,
        "Frame sim / draw",
        &frame_budget_summary(app.frame_sim_ms, app.frame_draw_ms),
        frame_budget_tone(budget_total),
    );
    theme::stat_row(
        ui,
        "Frame total (16.7 = 60)",
        &format!("{budget_total:.1} ms"),
        frame_budget_tone(budget_total),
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
    let (neat, recurrent) = app.sim.beings.architecture_census();
    theme::stat_row(
        ui,
        "Brains NEAT / RNN",
        &format!("{neat} / {recurrent}"),
        if recurrent > 0 {
            theme::CYAN
        } else {
            theme::TEXT_DIM
        },
    );
    theme::stat_row(
        ui,
        "Complexity",
        &format!("{:.1}", app.sim.beings.avg_complexity),
        theme::TEXT_DIM,
    );
    ui.add_space(8.0);
    minimap(ui, app);
    gpu_panel::section(ui, app);
}

/// Strategic thumbnail for the surface view: terrain, tribal centres, the
/// selected citizen and the current camera rectangle. Click or drag to jump;
/// the minimap never mutates the simulation, only the camera.
fn minimap(ui: &mut egui::Ui, app: &mut GenesisApp) {
    if app.view_mode != ViewMode::EarthSurface {
        return;
    }
    app.ensure_minimap(ui.ctx());

    let width = ui.available_width().max(120.0);
    let height = (width * GRID_H as f32 / GRID_W as f32).clamp(54.0, 116.0);
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(width, height), Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, theme::BG_INSET);
    if let Some(texture) = &app.minimap_texture {
        painter.image(texture.id(), rect, super::UV_NORMAL, Color32::WHITE);
    }
    painter.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0, theme::STROKE),
        egui::StrokeKind::Inside,
    );

    let to_screen = |wx: f32, wy: f32| {
        Pos2::new(
            rect.left() + wx / GRID_W as f32 * rect.width(),
            rect.top() + wy / GRID_H as f32 * rect.height(),
        )
    };

    // Tribal centres are the strategic anchors. Their real colour is the same
    // one used by the territory overlay, so the two views agree.
    for tribe in &app.sim.civ.tribes {
        let p = to_screen(tribe.center_x, tribe.center_y);
        let r = (tribe.member_count as f32 / 60.0).clamp(1.6, 3.6);
        painter.circle_filled(p, r + 1.0, Color32::from_rgba_unmultiplied(6, 9, 14, 200));
        painter.circle_filled(
            p,
            r,
            Color32::from_rgb(tribe.color[0], tribe.color[1], tribe.color[2]),
        );
    }

    if let Some(id) = app.selected_being_id {
        if let Some(idx) = app.sim.beings.ids.iter().position(|&being| being == id) {
            let p = to_screen(app.sim.beings.x[idx], app.sim.beings.y[idx]);
            painter.circle_filled(p, 3.4, Color32::from_rgb(8, 12, 18));
            painter.circle_filled(p, 2.2, Color32::WHITE);
        }
    }

    // Camera rectangle in world tiles. It is clipped to the thumbnail so a
    // deep zoom near an edge does not paint outside the frame.
    let view = app.last_world_view_tiles;
    let half = view * 0.5;
    let x0 = (app.earth_center.x - half.x).rem_euclid(GRID_W as f32);
    let y0 = (app.earth_center.y - half.y).clamp(0.0, GRID_H as f32);
    let x1 = (x0 + view.x).min(GRID_W as f32);
    let y1 = (y0 + view.y).min(GRID_H as f32);
    let camera = Rect::from_min_max(to_screen(x0, y0), to_screen(x1, y1));
    painter.rect_stroke(
        camera.intersect(rect),
        0.0,
        Stroke::new(1.2, theme::GOLD),
        egui::StrokeKind::Inside,
    );

    if let Some(pos) = response.interact_pointer_pos() {
        if response.clicked() || response.dragged() {
            let wx = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0) * GRID_W as f32;
            let wy = ((pos.y - rect.top()) / rect.height()).clamp(0.0, 1.0) * GRID_H as f32;
            app.earth_center = Vec2::new(wx, wy);
            app.earth_fit_pending = false;
            app.follow_selected_being = false;
        }
    }

    ui.horizontal(|ui| {
        theme::caption(ui, "MINIMAP");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            theme::caption(ui, "CLICK TO JUMP");
        });
    });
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
        app.mark_earth_surface_changed();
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
        ui.add_space(theme::SPACE_1);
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
        ui.add_space(theme::SPACE_1);
        add(ui);
        ui.add_space(theme::SPACE_1);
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

/// Rail density bands. The side panel is resizable (220-360 px); these bands
/// keep chips and the history chart comfortable at the 1024/1100 window sizes,
/// where the rail sits near its 260 px default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RailDensity {
    /// Narrow rail (< 244 px): shorter chart, chips wrap onto two rows.
    Compact,
    /// Default rail (244-303 px): the standard layout.
    Regular,
    /// Wide rail (>= 304 px): a taller chart and roomier strips.
    Wide,
}

pub(super) fn rail_density(available_width: f32) -> RailDensity {
    if available_width < 244.0 {
        RailDensity::Compact
    } else if available_width < 304.0 {
        RailDensity::Regular
    } else {
        RailDensity::Wide
    }
}

/// History chart height per density. Multiples of four keep the 8 px rhythm
/// intact even when the chart grows.
pub(super) fn history_chart_height(density: RailDensity) -> f32 {
    match density {
        RailDensity::Compact => 76.0,
        RailDensity::Regular => 92.0,
        RailDensity::Wide => 108.0,
    }
}

/// Status strip: era label.
pub(super) fn era_chip_text(era: &str) -> String {
    format!("ERA {era}")
}

/// Status strip: accelerator label and tone, reusing the GPU panel so both
/// views always agree.
pub(super) fn gpu_chip(info: &GpuInfo) -> (&'static str, Color32) {
    (
        gpu_panel::status_chip_label(info),
        gpu_panel::tone_color(gpu_panel::status_tone(info)),
    )
}

/// State of the research lab inferred from the leading village's tech state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LabState {
    /// A technology is actively being researched.
    Running,
    /// The lab is available but idle.
    Idle,
    /// Every technology is complete.
    Complete,
}

pub(super) fn lab_state(active: bool, completed: usize, total: usize) -> LabState {
    if active {
        LabState::Running
    } else if total > 0 && completed >= total {
        LabState::Complete
    } else {
        LabState::Idle
    }
}

pub(super) fn lab_chip_text(state: LabState) -> &'static str {
    match state {
        LabState::Running => "LAB RUNNING",
        LabState::Idle => "LAB IDLE",
        LabState::Complete => "LAB COMPLETE",
    }
}

pub(super) fn lab_color(state: LabState) -> Color32 {
    match state {
        LabState::Running => theme::GREEN,
        LabState::Idle => theme::AMBER,
        LabState::Complete => theme::TEAL,
    }
}

/// Population health band derived from immunity, food stress and infection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PopHealth {
    Absent,
    Thriving,
    Stable,
    Strained,
    Critical,
}

pub(super) fn population_health(
    population: usize,
    avg_immunity: f32,
    food_pressure: f32,
    infected_ratio: f32,
) -> PopHealth {
    if population == 0 {
        return PopHealth::Absent;
    }
    let immunity = avg_immunity.clamp(0.0, 1.0);
    let food = food_pressure.clamp(0.0, 1.0);
    let infection = infected_ratio.clamp(0.0, 1.0);
    let score = immunity * 0.5 + (1.0 - food) * 0.3 + (1.0 - infection) * 0.2;
    if score >= 0.72 {
        PopHealth::Thriving
    } else if score >= 0.50 {
        PopHealth::Stable
    } else if score >= 0.30 {
        PopHealth::Strained
    } else {
        PopHealth::Critical
    }
}

pub(super) fn pop_health_text(health: PopHealth) -> &'static str {
    match health {
        PopHealth::Absent => "POP EMPTY",
        PopHealth::Thriving => "POP THRIVING",
        PopHealth::Stable => "POP STABLE",
        PopHealth::Strained => "POP STRAINED",
        PopHealth::Critical => "POP CRITICAL",
    }
}

pub(super) fn pop_health_color(health: PopHealth) -> Color32 {
    match health {
        PopHealth::Absent => theme::TEXT_FAINT,
        PopHealth::Thriving => theme::GREEN,
        PopHealth::Stable => theme::TEAL,
        PopHealth::Strained => theme::AMBER,
        PopHealth::Critical => theme::RED,
    }
}

/// Sections that must start collapsed to keep the default view clean.
pub(super) fn section_default_open(title: &str) -> bool {
    SECTION_TITLES[..4].contains(&title)
}

/// Compact one-line wildlife summary, narrowed for the left rail's width.
pub(super) fn wildlife_summary(herbivores: usize, predators: usize, aquatic_aerial: usize) -> String {
    format!("{herbivores} / {predators} / {aquatic_aerial}")
}

/// One-line frame budget: simulation milliseconds then everything else.
/// Pure so the PERFORMANCE readout can be unit tested.
pub(super) fn frame_budget_summary(sim_ms: f32, draw_ms: f32) -> String {
    format!("{:.1} / {:.1} ms", sim_ms.max(0.0), draw_ms.max(0.0))
}

/// Colour for the frame budget readout. 16.7 ms is one 60 Hz frame; going over
/// 20 ms means the frame is visibly late, and over 33 ms drops below 30 Hz.
pub(super) fn frame_budget_tone(total_ms: f32) -> Color32 {
    if total_ms <= 16.7 {
        theme::GREEN
    } else if total_ms <= 20.0 {
        theme::TEAL
    } else if total_ms <= 33.0 {
        theme::AMBER
    } else {
        theme::RED
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_six_groups_are_present_in_order() {
        assert_eq!(
            SECTION_TITLES,
            ["OVERVIEW", "WORLD", "CAMERA", "LAYERS", "PERFORMANCE", "DEVELOPER"]
        );
    }

    #[test]
    fn diagnostics_and_cheats_start_collapsed() {
        assert!(section_default_open("OVERVIEW"));
        assert!(section_default_open("WORLD"));
        assert!(section_default_open("CAMERA"));
        assert!(section_default_open("LAYERS"));
        assert!(!section_default_open("PERFORMANCE"));
        assert!(!section_default_open("DEVELOPER"));
        assert!(!section_default_open("UNKNOWN"));
    }

    #[test]
    fn frame_budget_readout_is_bounded_and_colour_coded() {
        assert_eq!(frame_budget_summary(9.5, 4.25), "9.5 / 4.2 ms");
        assert_eq!(frame_budget_summary(-1.0, -2.0), "0.0 / 0.0 ms");
        assert_eq!(frame_budget_tone(12.0), theme::GREEN);
        assert_eq!(frame_budget_tone(16.7), theme::GREEN);
        assert_eq!(frame_budget_tone(18.0), theme::TEAL);
        assert_eq!(frame_budget_tone(25.0), theme::AMBER);
        assert_eq!(frame_budget_tone(40.0), theme::RED);
    }

    #[test]
    fn wildlife_summary_is_compact() {
        assert_eq!(wildlife_summary(12, 3, 40), "12 / 3 / 40");
        assert!(wildlife_summary(1234, 567, 890).len() <= 16);
    }

    #[test]
    fn density_thresholds_match_panel_bands() {
        assert_eq!(rail_density(220.0), RailDensity::Compact);
        assert_eq!(rail_density(243.9), RailDensity::Compact);
        assert_eq!(rail_density(244.0), RailDensity::Regular);
        // The 1024/1100 px window layouts land in the regular band.
        assert_eq!(rail_density(260.0), RailDensity::Regular);
        assert_eq!(rail_density(300.0), RailDensity::Regular);
        assert_eq!(rail_density(303.9), RailDensity::Regular);
        assert_eq!(rail_density(304.0), RailDensity::Wide);
        assert_eq!(rail_density(360.0), RailDensity::Wide);
    }

    #[test]
    fn history_heights_fit_the_rhythm() {
        for density in [RailDensity::Compact, RailDensity::Regular, RailDensity::Wide] {
            let h = history_chart_height(density);
            assert!(h >= 72.0 && h <= 112.0);
            assert_eq!(h % 4.0, 0.0);
        }
        assert!(history_chart_height(RailDensity::Compact) < history_chart_height(RailDensity::Regular));
        assert!(history_chart_height(RailDensity::Regular) < history_chart_height(RailDensity::Wide));
    }

    #[test]
    fn era_chip_is_labeled_and_compact() {
        assert_eq!(era_chip_text("3: Metallurgy"), "ERA 3: Metallurgy");
        assert!(era_chip_text("0: Stone & Fire").len() <= 19);
    }

    #[test]
    fn gpu_chip_matches_gpu_panel_tones() {
        let mut info = GpuInfo {
            feature_compiled: true,
            available: true,
            enabled: true,
            adapter: Some("Test GPU".to_string()),
            ..GpuInfo::default()
        };
        assert_eq!(gpu_chip(&info).0, "GPU ACTIVE");
        info.enabled = false;
        assert_eq!(gpu_chip(&info).0, "GPU READY");
        info.available = false;
        assert_eq!(gpu_chip(&info).0, "CPU FALLBACK");
        info.feature_compiled = false;
        assert_eq!(gpu_chip(&info).0, "CPU ONLY");
    }

    #[test]
    fn lab_states_and_chip_text() {
        assert_eq!(lab_state(true, 3, 22), LabState::Running);
        assert_eq!(lab_state(false, 3, 22), LabState::Idle);
        assert_eq!(lab_state(false, 22, 22), LabState::Complete);
        assert_eq!(lab_state(false, 0, 0), LabState::Idle);
        assert_eq!(lab_chip_text(LabState::Running), "LAB RUNNING");
        assert_eq!(lab_chip_text(LabState::Idle), "LAB IDLE");
        assert_eq!(lab_chip_text(LabState::Complete), "LAB COMPLETE");
    }

    #[test]
    fn population_health_bands() {
        assert_eq!(population_health(0, 0.0, 0.0, 0.0), PopHealth::Absent);
        assert_eq!(population_health(100, 1.0, 0.0, 0.0), PopHealth::Thriving);
        assert_eq!(population_health(100, 0.5, 0.5, 0.5), PopHealth::Stable);
        assert_eq!(population_health(100, 0.4, 0.5, 0.5), PopHealth::Strained);
        assert_eq!(population_health(100, 0.2, 0.8, 0.8), PopHealth::Critical);
        // Out-of-range inputs are clamped rather than skewing the band.
        assert_eq!(population_health(100, 5.0, -1.0, -1.0), PopHealth::Thriving);
        assert_eq!(population_health(100, -1.0, 2.0, 2.0), PopHealth::Critical);
        assert_eq!(pop_health_text(PopHealth::Critical), "POP CRITICAL");
        assert_eq!(pop_health_text(PopHealth::Absent), "POP EMPTY");
    }
}
