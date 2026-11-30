//! Control screens for the simulation systems that used to be read-only
//! walls in the Society tab.
//!
//! Every number shown here is read from the live simulation. Buttons call the
//! same public APIs the AI and the tests already use. When a system has no
//! public action yet (quarantine, clinic funding, manual spy assignment,
//! censorship orders) the button is disabled and says why, instead of
//! pretending to change the world.

use crate::sim::civilization::TribePolicy;
use crate::sim::conflict::{CasusBelli, EnvoyPurpose};
use crate::sim::economy::{money_to_units, Money};
use crate::sim::espionage::MAX_AGENTS_PER_TRIBE;
use crate::sim::institutions::InstitutionEvent;
use crate::sim::law::LawArea;
use crate::sim::media::{
    Medium, StoryKind, StorySource, StorySpec, MAX_MEDIA_LEVEL, NUM_MEDIA,
};
use crate::sim::planet::MapOverlay;
use crate::sim::Simulation;
use crate::ui::{icon_atlas::IconAtlas, inspector_panels, theme};
use eframe::egui;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemsTab {
    Economy,
    Institutions,
    Conflict,
    Health,
    Media,
    Espionage,
    Faith,
    WorldMap,
}

impl SystemsTab {
    pub const ALL: [SystemsTab; 8] = [
        SystemsTab::Economy,
        SystemsTab::Institutions,
        SystemsTab::Conflict,
        SystemsTab::Health,
        SystemsTab::Media,
        SystemsTab::Espionage,
        SystemsTab::Faith,
        SystemsTab::WorldMap,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SystemsTab::Economy => "ECONOMY",
            SystemsTab::Institutions => "LAWS",
            SystemsTab::Conflict => "CONFLICT",
            SystemsTab::Health => "HEALTH",
            SystemsTab::Media => "MEDIA",
            SystemsTab::Espionage => "ESPIONAGE",
            SystemsTab::Faith => "FAITH",
            SystemsTab::WorldMap => "WORLD MAP",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            SystemsTab::Economy => "Economy & Treasury",
            SystemsTab::Institutions => "Institutions & Law",
            SystemsTab::Conflict => "Conflict & Diplomacy",
            SystemsTab::Health => "Public Health",
            SystemsTab::Media => "Media & Opinion",
            SystemsTab::Espionage => "Espionage",
            SystemsTab::Faith => "Faith, Ritual & Identity",
            SystemsTab::WorldMap => "World Map",
        }
    }

    #[allow(dead_code)]
    pub fn index(self) -> usize {
        match self {
            SystemsTab::Economy => 0,
            SystemsTab::Institutions => 1,
            SystemsTab::Conflict => 2,
            SystemsTab::Health => 3,
            SystemsTab::Media => 4,
            SystemsTab::Espionage => 5,
            SystemsTab::Faith => 6,
            SystemsTab::WorldMap => 7,
        }
    }

    #[allow(dead_code)]
    pub fn next(self) -> SystemsTab {
        SystemsTab::ALL[(self.index() + 1) % SystemsTab::ALL.len()]
    }
}

/// Cross-frame UI state. Drafts are user input; they are never written to the
/// simulation until the matching order button is pressed.
#[derive(Clone, Debug)]
pub struct SystemsState {
    pub tab: SystemsTab,
    pub selected_tribe: Option<u32>,
    pub peer_tribe: Option<u32>,
    pub tax_pct: f32,
    pub tax_tribe: Option<u32>,
    pub works_pct: f32,
    pub works_loaded: bool,
    pub independence_pct: f32,
    pub independence_tribe: Option<u32>,
    pub envoy_purpose: EnvoyPurpose,
    pub propaganda_title: String,
    pub last_action: Option<String>,
    pub last_action_ok: bool,
}

impl Default for SystemsState {
    fn default() -> Self {
        Self {
            tab: SystemsTab::Economy,
            selected_tribe: None,
            peer_tribe: None,
            tax_pct: 30.0,
            tax_tribe: None,
            works_pct: 15.0,
            works_loaded: false,
            independence_pct: 20.0,
            independence_tribe: None,
            envoy_purpose: EnvoyPurpose::ProposeTradePact,
            propaganda_title: "Public progress bulletin".to_string(),
            last_action: None,
            last_action_ok: true,
        }
    }
}

impl SystemsState {
    pub fn select_tab(&mut self, tab: SystemsTab) {
        self.tab = tab;
    }

    fn note(&mut self, ok: bool, message: impl Into<String>) {
        self.last_action = Some(message.into());
        self.last_action_ok = ok;
    }
}

/// Whether a UI order can be issued. Disabled controls carry a human reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControlAvailability {
    pub enabled: bool,
    pub reason: Option<String>,
}

impl ControlAvailability {
    pub fn enabled() -> Self {
        Self {
            enabled: true,
            reason: None,
        }
    }

    pub fn disabled(reason: impl Into<String>) -> Self {
        Self {
            enabled: false,
            reason: Some(reason.into()),
        }
    }
}

pub fn format_percent(fraction: f32) -> String {
    format!("{:.0}%", fraction * 100.0)
}

pub fn format_signed_percent(fraction: f32) -> String {
    format!("{:+.0}%", fraction * 100.0)
}

pub fn format_money(money: Money) -> String {
    format!("{:.1} coin", money_to_units(money))
}

pub fn format_year(year: f64) -> String {
    format!("Yr {:.1}", year)
}

pub fn overlay_label(overlay: MapOverlay) -> &'static str {
    match overlay {
        MapOverlay::Biome => "Biomes",
        MapOverlay::Temperature => "Temperature",
        MapOverlay::Biomass => "Biomass",
    }
}

pub fn tax_control_availability(has_tribe: bool) -> ControlAvailability {
    if has_tribe {
        ControlAvailability::enabled()
    } else {
        ControlAvailability::disabled("No village selected")
    }
}

pub fn war_control_availability(
    has_tribe: bool,
    has_peer: bool,
    at_war: bool,
    truce_days: f32,
) -> ControlAvailability {
    if !has_tribe {
        ControlAvailability::disabled("Select a village first")
    } else if !has_peer {
        ControlAvailability::disabled("Select another village as the target")
    } else if at_war {
        ControlAvailability::disabled("Already at war; offer peace instead")
    } else if truce_days > 0.0 {
        ControlAvailability::disabled(format!("Truce active for {:.0} more days", truce_days))
    } else {
        ControlAvailability::enabled()
    }
}

pub fn peace_control_availability(
    has_tribe: bool,
    has_peer: bool,
    at_war: bool,
) -> ControlAvailability {
    if !has_tribe {
        ControlAvailability::disabled("Select a village first")
    } else if !has_peer {
        ControlAvailability::disabled("Select another village as the target")
    } else if !at_war {
        ControlAvailability::disabled("No active war between these villages")
    } else {
        ControlAvailability::enabled()
    }
}

pub fn envoy_control_availability(
    has_tribe: bool,
    has_peer: bool,
    acceptance_chance: f32,
) -> ControlAvailability {
    if !has_tribe {
        ControlAvailability::disabled("Select a village first")
    } else if !has_peer {
        ControlAvailability::disabled("Select another village as the target")
    } else if acceptance_chance <= 0.0 {
        ControlAvailability::disabled("This offer is not currently acceptable")
    } else {
        ControlAvailability::enabled()
    }
}

pub fn media_build_availability(
    can_build: bool,
    level: u8,
    materials: f32,
    cost: f32,
) -> ControlAvailability {
    if !can_build {
        ControlAvailability::disabled("Technology, population or building prerequisite missing")
    } else if level >= MAX_MEDIA_LEVEL {
        ControlAvailability::disabled("Maximum infrastructure level reached")
    } else if materials < cost {
        ControlAvailability::disabled(format!(
            "Needs {:.0} materials (treasury has {:.0})",
            cost, materials
        ))
    } else {
        ControlAvailability::enabled()
    }
}

pub fn recruit_control_availability(
    tribe_count: usize,
    selected_agents: usize,
    citizens: usize,
) -> ControlAvailability {
    if tribe_count < 2 {
        ControlAvailability::disabled("Espionage needs at least two villages")
    } else if citizens == 0 {
        ControlAvailability::disabled("No citizens available to recruit")
    } else if selected_agents >= MAX_AGENTS_PER_TRIBE {
        ControlAvailability::disabled(format!(
            "This village already has {} agents",
            MAX_AGENTS_PER_TRIBE
        ))
    } else {
        ControlAvailability::enabled()
    }
}

pub fn quarantine_availability() -> ControlAvailability {
    ControlAvailability::disabled(
        "No quarantine order exists in the simulation API; clinics and treatment acceptance already slow outbreaks",
    )
}

pub fn clinic_funding_availability() -> ControlAvailability {
    ControlAvailability::disabled(
        "No direct clinic-funding API; villages build clinics themselves when prerequisites are met",
    )
}

pub fn censorship_availability() -> ControlAvailability {
    ControlAvailability::disabled(
        "No censorship-order API; censorship follows government type, unrest and existing media law",
    )
}

pub fn spy_assignment_availability() -> ControlAvailability {
    ControlAvailability::disabled(
        "Agents choose their own targets and missions; there is no manual assignment API",
    )
}

pub fn show(
    ui: &mut egui::Ui,
    sim: &mut Simulation,
    state: &mut SystemsState,
    overlay: &mut MapOverlay,
    icons: Option<&IconAtlas>,
) {
    ensure_selection(sim, state);
    if !state.works_loaded {
        state.works_pct = sim.civ.economy.tax_policy.public_works_rate * 100.0;
        state.works_loaded = true;
    }
    sync_tax_draft(sim, state);
    sync_independence_draft(sim, state);

    theme::content_heading(ui, format!("Systems Control: {}", state.tab.title()));
    theme::caption(
        ui,
        "Live cabinet readouts. Orders call the same simulation APIs as the AI.",
    );
    ui.add_space(4.0);

    egui::Frame::NONE
        .fill(theme::BG_INSET)
        .stroke(egui::Stroke::new(1.0, theme::STROKE_DIM))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(4, 3))
        .show(ui, |ui| {
            ui.spacing_mut().button_padding = egui::Vec2::new(6.0, 4.0);
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.horizontal_wrapped(|ui| {
                for tab in SystemsTab::ALL {
                    if theme::tab(ui, state.tab == tab, tab.label()).clicked() {
                        state.select_tab(tab);
                    }
                }
            });
        });
    ui.add_space(4.0);
    village_picker(ui, sim, state);
    ensure_selection(sim, state);
    sync_tax_draft(sim, state);
    sync_independence_draft(sim, state);
    if let Some(message) = &state.last_action {
        let color = if state.last_action_ok {
            theme::GREEN
        } else {
            theme::AMBER
        };
        ui.colored_label(color, message);
    }
    ui.add_space(2.0);

    match state.tab {
        SystemsTab::Economy => draw_economy(ui, sim, state, icons),
        SystemsTab::Institutions => draw_institutions(ui, sim, state),
        SystemsTab::Conflict => draw_conflict(ui, sim, state),
        SystemsTab::Health => draw_health(ui, sim, state),
        SystemsTab::Media => draw_media(ui, sim, state),
        SystemsTab::Espionage => draw_espionage(ui, sim, state),
        SystemsTab::Faith => draw_faith(ui, sim, state),
        SystemsTab::WorldMap => draw_world_map(ui, sim, state, overlay),
    }
}

fn ensure_selection(sim: &Simulation, state: &mut SystemsState) {
    let exists = state
        .selected_tribe
        .map(|id| sim.civ.tribes.iter().any(|t| t.id == id))
        .unwrap_or(false);
    if !exists {
        state.selected_tribe = sim
            .civ
            .tribes
            .iter()
            .max_by_key(|t| t.member_count)
            .map(|t| t.id);
        state.tax_tribe = None;
        state.independence_tribe = None;
    }
    let tid = state.selected_tribe;
    let peer_ok = state.peer_tribe != tid
        && state
            .peer_tribe
            .map(|id| sim.civ.tribes.iter().any(|t| t.id == id))
            .unwrap_or(false);
    if !peer_ok {
        state.peer_tribe = sim
            .civ
            .tribes
            .iter()
            .find(|t| Some(t.id) != tid)
            .map(|t| t.id);
    }
}

fn sync_tax_draft(sim: &Simulation, state: &mut SystemsState) {
    let Some(tid) = state.selected_tribe else {
        state.tax_tribe = None;
        return;
    };
    if state.tax_tribe == Some(tid) {
        return;
    }
    if let Some(t) = sim.civ.tribes.iter().find(|t| t.id == tid) {
        state.tax_pct = (t.tax_rate * 100.0).clamp(0.0, 100.0);
    }
    state.tax_tribe = Some(tid);
}

fn sync_independence_draft(sim: &Simulation, state: &mut SystemsState) {
    let Some(tid) = state.selected_tribe else {
        state.independence_tribe = None;
        return;
    };
    if state.independence_tribe == Some(tid) {
        return;
    }
    state.independence_pct = sim
        .civ
        .institutions
        .law
        .court(tid)
        .map(|c| c.independence * 100.0)
        .unwrap_or(20.0);
    state.independence_tribe = Some(tid);
}

fn village_picker(ui: &mut egui::Ui, sim: &Simulation, state: &mut SystemsState) {
    if sim.civ.tribes.is_empty() {
        theme::caption(
            ui,
            "No villages exist yet. Systems open once a village forms.",
        );
        return;
    }
    ui.horizontal(|ui| {
        ui.label("Village:");
        let current = state
            .selected_tribe
            .and_then(|id| sim.civ.tribes.iter().find(|t| t.id == id))
            .map(|t| t.name.as_str())
            .unwrap_or("none");
        let before = state.selected_tribe;
        egui::ComboBox::from_id_salt("systems_village_picker")
            .width(picker_width(ui.available_width()))
            .selected_text(current)
            .show_ui(ui, |ui| {
                for t in &sim.civ.tribes {
                    ui.selectable_value(&mut state.selected_tribe, Some(t.id), t.name.as_str());
                }
            });
        if state.selected_tribe != before {
            state.tax_tribe = None;
            state.independence_tribe = None;
        }
    });
}

/// Width of the village ComboBox after its "Village:" caption. The combo is
/// capped so a long settlement name cannot stretch the row past the inspector
/// border, and floored so it stays clickable in the 190 px minimum panel.
pub(super) fn picker_width(available: f32) -> f32 {
    if !available.is_finite() {
        return 96.0;
    }
    (available - 6.0).clamp(96.0, 320.0)
}

fn control_button(
    ui: &mut egui::Ui,
    label: &str,
    availability: &ControlAvailability,
    accent: egui::Color32,
) -> egui::Response {
    let response = ui
        .add_enabled_ui(availability.enabled, |ui| {
            theme::action_button(ui, label, accent)
        })
        .inner;
    if let Some(reason) = &availability.reason {
        theme::caption(ui, reason);
    }
    response
}

fn draw_economy(
    ui: &mut egui::Ui,
    sim: &mut Simulation,
    state: &mut SystemsState,
    icons: Option<&IconAtlas>,
) {
    let Some(tid) = state.selected_tribe else {
        theme::empty_state(
            ui,
            "⚖",
            "NO VILLAGE",
            "The economy cabinet opens when a village forms.",
        );
        return;
    };
    let Some(tribe) = sim.civ.tribes.iter().find(|t| t.id == tid) else {
        return;
    };
    let policy = sim.civ.economy.tax_policy;
    let treasury = sim.civ.economy.treasury(tid);
    let economy = sim.civ.economy.tribes.get(&tid);
    let firms = sim
        .civ
        .economy
        .firms
        .iter()
        .filter(|f| f.tribe_id == tid)
        .count();
    let routes = sim
        .civ
        .economy
        .routes
        .iter()
        .filter(|r| r.active && (r.from_tribe == tid || r.to_tribe == tid))
        .count();
    let market_volume = sim.civ.economy.market_volume(tid);
    let approval = tribe.approval;
    let election_timer_days = tribe.election_timer_days;
    let food_stock = tribe.food_stock;
    let materials = tribe.materials;
    let money_supply = sim.civ.economy.ledger.issued();
    let ledger_ok = sim.civ.economy.ledger.audit();
    let sector = sim.civ.economy.firm_sector_stats(tid);
    let credit = sim.civ.economy.credit_report(tid);
    let loss_makers = sim
        .civ
        .economy
        .firms
        .iter()
        .filter(|f| f.tribe_id == tid && f.profit_last < 0)
        .count();
    let input_blocked = sim
        .civ
        .economy
        .firms
        .iter()
        .filter(|f| f.tribe_id == tid && f.input_short)
        .count();
    let mut price_rows: Vec<(String, String, egui::Color32)> = Vec::new();
    if let Some(te) = economy {
        let mut defs: Vec<_> = sim.civ.economy.registry.iter().collect();
        defs.sort_by(|a, b| {
            b.base_price
                .partial_cmp(&a.base_price)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for def in defs {
            let Some(book) = te.market.book(def.id) else {
                continue;
            };
            let ratio = book.price / book.base_price.max(0.01);
            let color = if ratio > 1.15 {
                theme::RED
            } else if ratio < 0.9 {
                theme::TEAL
            } else {
                theme::TEXT
            };
            let flag = if book.shortage > 0.15 {
                "SHORT"
            } else if book.glut > 0.25 {
                "GLUT"
            } else {
                ""
            };
            price_rows.push((
                def.name.clone(),
                format!(
                    "{:.2} ({:+.0}%)  sup {:.0} / dem {:.0}  vol {:.0}  stock {:.0} {}",
                    book.price,
                    (ratio - 1.0) * 100.0,
                    book.supply,
                    book.demand,
                    book.volume,
                    te.market.stock.amount(def.id),
                    flag
                ),
                color,
            ));
        }
    }
    let inflation = economy.map(|t| t.inflation).unwrap_or(0.0);
    let cpi = economy.map(|t| t.cpi).unwrap_or(1.0);
    let wage_level = economy.map(|t| t.wage_level).unwrap_or(0.0);
    let mut active_routes = 0u32;
    let mut cargo_value = 0.0f32;
    let mut risk_sum = 0.0f32;
    let mut expected_margin: Money = 0;
    for r in sim
        .civ
        .economy
        .routes
        .iter()
        .filter(|r| r.active && (r.from_tribe == tid || r.to_tribe == tid))
    {
        active_routes += 1;
        cargo_value += r.quantity * r.unit_price;
        risk_sum += r.risk;
        expected_margin = expected_margin.saturating_add(r.expected_margin);
    }
    let avg_risk = if active_routes > 0 {
        risk_sum / active_routes as f32
    } else {
        0.0
    };
    let tariffs = economy.map(|t| t.tax_tariff).unwrap_or(0);
    let cargo_lost = economy.map(|t| t.cargo_lost).unwrap_or(0.0);
    let shortages: Vec<(String, String)> = sim
        .civ
        .economy
        .shortage_report(tid)
        .into_iter()
        .take(3)
        .map(|(item, price, shortage, stock)| {
            (
                sim.civ.economy.registry.get(item).name.clone(),
                format!(
                    "{:.2}  short {:.0}%  stock {:.0}",
                    price,
                    shortage * 100.0,
                    stock
                ),
            )
        })
        .collect();

    inspector_panels::card(ui, theme::GOLD, "Treasury & Output", |ui| {
        theme::stat_row_icon(
            ui,
            "Treasury",
            &format_money(treasury),
            theme::GOLD,
            icons.and_then(|a| a.icon_ref("ui/item_class/capital")),
        );
        theme::stat_row(
            ui,
            "Money supply",
            &format_money(money_supply),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Ledger audit",
            if ledger_ok { "Balanced" } else { "Broken" },
            if ledger_ok { theme::GREEN } else { theme::RED },
        );
        theme::stat_row(
            ui,
            "Last income tax",
            &economy
                .map(|e| format_money(e.last_tax))
                .unwrap_or_else(|| "-".into()),
            theme::GREEN,
        );
        theme::stat_row(
            ui,
            "Tax income total",
            &economy
                .map(|e| format_money(e.tax_income))
                .unwrap_or_else(|| "-".into()),
            theme::GREEN,
        );
        theme::stat_row_icon(
            ui,
            "Public capital",
            &economy
                .map(|e| format!("{:.1}", e.public_capital))
                .unwrap_or_else(|| "-".into()),
            theme::CYAN,
            icons.and_then(|a| a.icon_ref("ui/item_class/capital")),
        );
        theme::stat_row_icon(
            ui,
            "Food / materials",
            &format!("{:.0} / {:.0}", food_stock, materials),
            theme::AMBER,
            icons.and_then(|a| a.icon_ref("ui/goods/food")),
        );
        theme::stat_row(
            ui,
            "Firms / active routes",
            &format!("{} / {}", firms, routes),
            theme::VIOLET,
        );
        theme::stat_row_icon(
            ui,
            "Market volume",
            &format!("{:.0}", market_volume),
            theme::TEAL,
            icons.and_then(|a| a.icon_ref("ui/goods/goods")),
        );
        theme::stat_row(
            ui,
            "Food security",
            &economy
                .map(|e| format_percent(e.food_security))
                .unwrap_or_else(|| "-".into()),
            theme::GREEN,
        );
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::TEAL, "Prices & Inflation", |ui| {
        theme::stat_row(
            ui,
            "Basket index",
            &format!("{:.3}", cpi),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Annual inflation",
            &format!("{:+.1}%", inflation * 100.0),
            if inflation > 0.02 {
                theme::RED
            } else if inflation < -0.01 {
                theme::TEAL
            } else {
                theme::GREEN
            },
        );
        theme::stat_row(
            ui,
            "Average daily wage",
            &format!("{:.2} wealth", wage_level),
            theme::GOLD,
        );
        for (name, value, color) in &price_rows {
            theme::stat_row(ui, name, value, *color);
        }
        theme::caption(ui, "Price (vs reference)  supply/demand  merchant stock");
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::VIOLET, "Firm Health", |ui| {
        theme::stat_row(
            ui,
            "Firms / workers",
            &format!("{} / {}", sector.firms, sector.workers),
            theme::VIOLET,
        );
        theme::stat_row(
            ui,
            "Operating profit",
            &format_money(sector.profit_last),
            if sector.profit_last >= 0 {
                theme::GREEN
            } else {
                theme::RED
            },
        );
        theme::stat_row(
            ui,
            "Loss-making firms",
            &format!("{}", loss_makers),
            if loss_makers > 0 { theme::RED } else { theme::TEXT_DIM },
        );
        theme::stat_row(
            ui,
            "Input-blocked firms",
            &format!("{}", input_blocked),
            if input_blocked > 0 { theme::AMBER } else { theme::TEXT_DIM },
        );
        theme::stat_row(ui, "Firm cash", &format_money(sector.cash), theme::TEAL);
        theme::stat_row(ui, "Firm debt", &format_money(sector.debt), theme::AMBER);
        theme::stat_row(
            ui,
            "Lending rate",
            &format_percent(credit.lending_rate),
            theme::CYAN,
        );
        theme::stat_row(
            ui,
            "Bankruptcies (world)",
            &format!("{}", sim.civ.economy.stats.bankruptcies),
            theme::TEXT_DIM,
        );
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::AMBER, "Trade Routes & Tariffs", |ui| {
        theme::stat_row(
            ui,
            "Active routes",
            &format!("{}", active_routes),
            theme::AMBER,
        );
        theme::stat_row(
            ui,
            "Cargo value",
            &format!("{:.1} wealth", cargo_value),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Average transit risk",
            &format!("{:.1}%", avg_risk * 100.0),
            if avg_risk > 0.15 { theme::RED } else { theme::TEAL },
        );
        theme::stat_row(
            ui,
            "Expected margin",
            &format_money(expected_margin),
            if expected_margin >= 0 {
                theme::GREEN
            } else {
                theme::RED
            },
        );
        theme::stat_row(
            ui,
            "Realised route margin",
            &format_money(sim.civ.economy.stats.route_margin),
            theme::TEXT_DIM,
        );
        theme::stat_row(ui, "Tariffs collected", &format_money(tariffs), theme::GOLD);
        theme::stat_row(
            ui,
            "Cargo lost in transit",
            &format!("{:.1}", cargo_lost),
            if cargo_lost > 0.0 { theme::RED } else { theme::TEXT_DIM },
        );
    });

    if !shortages.is_empty() {
        ui.add_space(5.0);
        inspector_panels::card(ui, theme::RED, "Shortages", |ui| {
            for (name, value) in &shortages {
                theme::stat_row(ui, name, value, theme::RED);
            }
        });
    }

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::AMBER, "Tax Orders", |ui| {
        let availability = tax_control_availability(true);
        ui.add_enabled_ui(availability.enabled, |ui| {
            ui.add(
                egui::Slider::new(&mut state.tax_pct, 5.0..=90.0)
                    .text("Village tax rate")
                    .suffix("%"),
            );
        });
        if control_button(ui, "Apply tax rate", &availability, theme::AMBER).clicked() {
            let rate = (state.tax_pct / 100.0).clamp(0.0, 1.0);
            if let Some(t) = sim.civ.tribes.iter_mut().find(|t| t.id == tid) {
                t.tax_rate = rate;
            }
            sim.civ.economy.ensure_tribe(tid, rate).tax_rate = rate;
            state.note(
                true,
                format!(
                    "{} tax rate set to {}",
                    tribe_name(sim, tid),
                    format_percent(rate)
                ),
            );
        }
        theme::caption(
            ui,
            "Elections and regime changes can reset this rate. Current approval and election timer:",
        );
        theme::stat_row(ui, "Approval", &format_percent(approval), theme::CYAN);
        theme::stat_row(
            ui,
            "Next election",
            &format!("{:.0} days", election_timer_days),
            theme::TEXT_DIM,
        );

        ui.add_space(4.0);
        ui.add(
            egui::Slider::new(&mut state.works_pct, 0.0..=60.0)
                .text("Public works subsidy")
                .suffix("% of revenue"),
        );
        if theme::action_button(ui, "Apply works subsidy", theme::GOLD).clicked() {
            sim.civ.economy.tax_policy.public_works_rate =
                (state.works_pct / 100.0).clamp(0.0, 1.0);
            state.note(
                true,
                format!("Public works revenue share set to {:.0}%", state.works_pct),
            );
        }
        theme::caption(
            ui,
            "The subsidy reserves treasury revenue for wells, roads, granaries and schools.",
        );
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::CYAN, "Tax Policy", |ui| {
        theme::stat_row(
            ui,
            "Income tax",
            &format_percent(policy.income_rate),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Sales tax",
            &format_percent(policy.sales_rate),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Tariff",
            &format_percent(policy.tariff_rate),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Profit tax",
            &format_percent(policy.profit_rate),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Payroll withholding",
            &format_percent(policy.payroll_rate),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Public works share",
            &format_percent(policy.public_works_rate),
            theme::GOLD,
        );
    });

    if !sim.civ.economy.log.is_empty() {
        ui.add_space(5.0);
        inspector_panels::card(ui, theme::TEXT_DIM, "Treasury Log", |ui| {
            for line in sim.civ.economy.log.iter().rev().take(5) {
                theme::caption(ui, line);
            }
        });
    }
}

fn tribe_name(sim: &Simulation, id: u32) -> String {
    sim.civ
        .tribes
        .iter()
        .find(|t| t.id == id)
        .map(|t| t.name.clone())
        .unwrap_or_else(|| format!("#{}", id))
}

fn draw_institutions(ui: &mut egui::Ui, sim: &mut Simulation, state: &mut SystemsState) {
    let Some(tid) = state.selected_tribe else {
        theme::empty_state(
            ui,
            "⚖",
            "NO VILLAGE",
            "The institutions cabinet opens when a village forms.",
        );
        return;
    };
    let Some(tribe) = sim.civ.tribes.iter().find(|t| t.id == tid) else {
        return;
    };
    let year = sim.years();
    let tier = tribe.gov_type.tier();
    let polity = sim.civ.institutions.polity(tid).cloned();
    let parties = sim.civ.institutions.parties(tid).cloned();
    let readout = sim.civ.institutions.law.readout(tid);
    let court = sim.civ.institutions.law.court(tid).cloned();
    let book = sim.civ.institutions.law.book(tid).cloned();
    let (benches, prisons) = court
        .as_ref()
        .map(|c| (c.benches, c.prisons))
        .unwrap_or((0, 0));

    inspector_panels::card(ui, theme::VIOLET, "Regime & Consent", |ui| {
        theme::stat_row(ui, "Government", tribe.gov_type.name(), theme::VIOLET);
        theme::stat_row(ui, "Policy", tribe.policy.name(), theme::CYAN);
        if let Some(p) = &polity {
            theme::stat_row(ui, "Regime", p.regime.name(), theme::VIOLET);
            theme::stat_row(
                ui,
                "Legitimacy",
                &format_percent(p.legitimacy),
                theme::GREEN,
            );
            theme::stat_row(ui, "Corruption", &format_percent(p.corruption), theme::RED);
            theme::stat_row(
                ui,
                "Repression",
                &format_percent(p.repression),
                theme::AMBER,
            );
            theme::stat_row(
                ui,
                "Inequality",
                &format_percent(p.inequality),
                theme::AMBER,
            );
            theme::stat_row(ui, "Crime pressure", &format_percent(p.crime), theme::RED);
            theme::stat_row(
                ui,
                "Fiscal capacity",
                &format_percent(p.fiscal_capacity()),
                theme::GOLD,
            );
            theme::stat_row(
                ui,
                "Public goods",
                &format_percent(p.public_goods()),
                theme::GREEN,
            );
            theme::stat_row(
                ui,
                "Fiscal stress",
                &format_percent(p.fiscal_stress()),
                theme::RED,
            );
        }
        if let Some(laws) = polity.as_ref().map(|p| p.laws.clone()) {
            theme::stat_row(
                ui,
                "Property / taxes",
                &format!(
                    "{} / {}",
                    format_percent(laws.property_rights),
                    format_percent(laws.tax_progressivity)
                ),
                theme::CYAN,
            );
            theme::stat_row(
                ui,
                "Speech / courts",
                &format!(
                    "{} / {}",
                    format_percent(laws.speech_freedom),
                    format_percent(laws.court_independence)
                ),
                theme::CYAN,
            );
            theme::stat_row(
                ui,
                "Conscription",
                &format_percent(laws.conscription),
                theme::AMBER,
            );
        }
    });

    let effects = polity
        .as_ref()
        .map(|p| p.policy_effects(tribe.policy))
        .unwrap_or_default();
    ui.add_space(5.0);
    inspector_panels::card(ui, theme::CYAN, "Parties & Election", |ui| {
        theme::stat_row(
            ui,
            "Next election",
            &format!("{:.0} days", tribe.election_timer_days.max(0.0)),
            theme::GOLD,
        );
        if let Some(snapshot) = &parties {
            theme::stat_row(ui, "Projected winner", snapshot.winner.name(), theme::VIOLET);
            theme::stat_row(
                ui,
                "Projected turnout",
                &format_percent(snapshot.turnout),
                theme::GREEN,
            );
            for standing in &snapshot.standings {
                theme::stat_row(
                    ui,
                    standing.party.name(),
                    &format!(
                        "{} support",
                        format_percent(standing.support)
                    ),
                    theme::CYAN,
                );
                theme::caption(
                    ui,
                    &format!(
                        "{} · legitimacy {} · corruption {} · turnout {}",
                        standing.party.interest(),
                        format_percent(standing.legitimacy),
                        format_percent(standing.corruption),
                        format_percent(standing.turnout)
                    ),
                );
            }
            theme::caption(ui, format!("Mandate: {}", snapshot.winner.promise()));
        } else if let Some(election) = &tribe.last_election {
            let total = election.votes_provider
                + election.votes_protector
                + election.votes_scholar;
            if total > 0 {
                for (name, votes) in [
                    ("Hearth & Harvest", election.votes_provider),
                    ("Shield & Order", election.votes_protector),
                    ("Quill & Forge", election.votes_scholar),
                ] {
                    theme::stat_row(
                        ui,
                        name,
                        &format_percent(votes as f32 / total as f32),
                        theme::CYAN,
                    );
                }
            }
            theme::caption(ui, format!("Last winner: {}", election.winner_archetype));
        } else {
            theme::caption(
                ui,
                "No election has been held yet. Bloc standings appear after the first vote.",
            );
        }
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::GREEN, "Policy Consequences", |ui| {
        theme::stat_row(ui, "Governing policy", tribe.policy.name(), theme::CYAN);
        theme::stat_row(ui, "Food entering larder", &format!("{:.2}x", effects.food), theme::GREEN);
        theme::stat_row(ui, "Tax collected", &format!("{:.2}x", effects.tax), theme::GOLD);
        theme::stat_row(
            ui,
            "Crime pressure",
            &format_signed_percent(effects.crime),
            if effects.crime > 0.0 { theme::RED } else { theme::GREEN },
        );
        theme::stat_row(
            ui,
            "Daily unrest",
            &format_signed_percent(effects.unrest),
            if effects.unrest > 0.0 { theme::RED } else { theme::GREEN },
        );
        theme::stat_row(
            ui,
            "Construction labour",
            &format!("{:.2}x", effects.construction),
            theme::AMBER,
        );
        theme::stat_row(ui, "War mobilisation", &format!("{:.2}x", effects.war), theme::RED);
        theme::caption(
            ui,
            "These are the multipliers the simulation applies to real food, tax, building and army flows this tick.",
        );
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::AMBER, "Legal Orders", |ui| {
        match tier {
            Some(tier) => {
                let corruption = polity.as_ref().map(|p| p.corruption).unwrap_or(0.0);
                let availability = ControlAvailability::enabled();
                if control_button(ui, "Revise legal code", &availability, theme::AMBER).clicked() {
                    let revised = sim
                        .civ
                        .institutions
                        .law
                        .ensure_book(tid, tier, corruption, year);
                    let message = if revised {
                        format!("{} legal code revised", tribe_name(sim, tid))
                    } else {
                        format!("{} legal code already current", tribe_name(sim, tid))
                    };
                    state.note(true, message);
                }
            }
            None => {
                let availability = ControlAvailability::disabled(
                    "Emergency rule has no constitutional tier to codify",
                );
                let _ = control_button(ui, "Revise legal code", &availability, theme::AMBER);
            }
        }

        ui.add_space(3.0);
        ui.add(
            egui::Slider::new(&mut state.independence_pct, 0.0..=100.0)
                .text("Judicial independence")
                .suffix("%"),
        );
        if theme::action_button(ui, "Apply judicial order", theme::CYAN).clicked() {
            sim.civ.institutions.law.sync_court(
                tid,
                benches,
                prisons,
                (state.independence_pct / 100.0).clamp(0.0, 1.0),
            );
            state.note(
                true,
                format!(
                    "{} courts set to {} independence",
                    tribe_name(sim, tid),
                    format_percent(state.independence_pct / 100.0)
                ),
            );
        }
        theme::caption(
            ui,
            "Independence changes verdict bias. Benches and prisons are only changed by real construction.",
        );
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::GOLD, "Courts & Cases", |ui| {
        theme::stat_row(
            ui,
            "Benches / prisons",
            &format!("{} / {}", benches, prisons),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Bias / backlog",
            &format!(
                "{} / {}",
                court
                    .as_ref()
                    .map(|c| format_percent(c.bias))
                    .unwrap_or_else(|| "-".into()),
                court.as_ref().map(|c| c.backlog).unwrap_or(0)
            ),
            theme::AMBER,
        );
        theme::stat_row(ui, "Cases", &format!("{}", readout.cases), theme::TEXT);
        theme::stat_row(
            ui,
            "Convicted / acquitted",
            &format!("{} / {}", readout.convictions, readout.acquittals),
            theme::GREEN,
        );
        theme::stat_row(
            ui,
            "Dismissed / bribed",
            &format!("{} / {}", readout.dismissed, readout.bribed),
            theme::RED,
        );
        theme::stat_row(ui, "Fines", &format_money(readout.fines), theme::GOLD);
        theme::stat_row(
            ui,
            "Law development",
            &format_percent(readout.law_development),
            theme::VIOLET,
        );
        if let Some(book) = &book {
            theme::caption(
                ui,
                &format!("Last revision: {}", format_year(book.last_revision_year)),
            );
            for area in LawArea::ALL {
                if let Some(code) = book.code(area) {
                    theme::stat_row(
                        ui,
                        &format!("{} law", area.name()),
                        &format!(
                            "sev {} / cover {}",
                            format_percent(code.severity),
                            format_percent(code.coverage)
                        ),
                        theme::CYAN,
                    );
                } else {
                    theme::stat_row(
                        ui,
                        &format!("{} law", area.name()),
                        "not codified",
                        theme::TEXT_FAINT,
                    );
                }
            }
        }
        let recent: Vec<String> = sim
            .civ
            .institutions
            .law
            .outcomes
            .iter()
            .rev()
            .filter(|o| o.tribe_id == tid)
            .take(3)
            .map(|o| o.describe())
            .collect();
        if !recent.is_empty() {
            ui.add_space(3.0);
            theme::caption(ui, "Recent verdicts");
            for line in recent {
                theme::caption(ui, format!("• {}", line));
            }
        }
    });

    let corruption_now = polity.as_ref().map(|p| p.corruption).unwrap_or(0.0);
    let scandal_now = polity.as_ref().map(|p| p.scandal_pressure).unwrap_or(0.0);
    let leader_wealth = polity.as_ref().map(|p| p.leader_wealth).unwrap_or(0.0);
    let audit_treasury = sim.civ.economy.treasury(tid);
    let audit_cost: Money = (90 + benches as Money * 45).clamp(90, 600);
    ui.add_space(5.0);
    inspector_panels::card(ui, theme::RED, "Oversight & Graft", |ui| {
        theme::stat_row(ui, "Corruption", &format_percent(corruption_now), theme::RED);
        theme::stat_row(
            ui,
            "Scandal pressure",
            &format_percent(scandal_now),
            theme::AMBER,
        );
        theme::stat_row(
            ui,
            "Leader wealth",
            &format!("{:.1}", leader_wealth),
            theme::GOLD,
        );
        theme::stat_row(
            ui,
            "Audit capacity",
            &format!("{} benches", benches),
            theme::CYAN,
        );
        let availability = if benches == 0 {
            ControlAvailability::disabled("Build a courthouse before auditing the offices")
        } else if corruption_now < 0.03 {
            ControlAvailability::disabled("The administration is already clean")
        } else if audit_treasury < audit_cost {
            ControlAvailability::disabled(format!(
                "The treasury needs {} for an audit",
                format_money(audit_cost)
            ))
        } else {
            ControlAvailability::enabled()
        };
        if control_button(ui, "Audit graft", &availability, theme::RED).clicked() {
            if let Some(InstitutionEvent::Audit {
                cost,
                recovered,
                caught,
                ..
            }) = sim.civ.institutions.audit_graft(tid, year)
            {
                let _ = sim.civ.economy.spend_treasury(tid, cost);
                if recovered > 0 {
                    sim.civ.economy.credit_treasury(tid, recovered);
                }
                state.note(
                    true,
                    format!(
                        "Audit in {}: {} recovered{}",
                        tribe_name(sim, tid),
                        format_money(recovered),
                        if caught { ", officials cautioned" } else { "" }
                    ),
                );
            } else {
                state.note(false, "No audit was possible");
            }
        }
        theme::caption(
            ui,
            "Corruption rises with office and unequal wealth; funded courts and audits reduce it. Exposed graft can force a recall.",
        );
    });
}

fn draw_conflict(ui: &mut egui::Ui, sim: &mut Simulation, state: &mut SystemsState) {
    let Some(tid) = state.selected_tribe else {
        theme::empty_state(
            ui,
            "⚔",
            "NO VILLAGE",
            "The conflict cabinet opens when a village forms.",
        );
        return;
    };
    let year = sim.years();
    let readout = sim.diplomacy_readout();
    let state_snapshot = sim.conflict.state(tid).cloned();
    let peer = state.peer_tribe;

    inspector_panels::card(ui, theme::RED, "War Cabinet", |ui| {
        theme::stat_row(
            ui,
            "Active wars",
            &format!("{}", readout.active_wars),
            theme::RED,
        );
        theme::stat_row(
            ui,
            "Wars declared",
            &format!("{}", readout.wars_declared),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Treaties / alliances",
            &format!("{} / {}", readout.active_treaties, readout.alliances),
            theme::GREEN,
        );
        theme::stat_row(
            ui,
            "Envoys sent / accepted",
            &format!("{} / {}", readout.envoys_sent, readout.envoys_succeeded),
            theme::CYAN,
        );
        if let Some(s) = &state_snapshot {
            theme::stat_row(ui, "Army pool", &format!("{:.0}", s.army), theme::AMBER);
            theme::stat_row(
                ui,
                "Military industry",
                &format!("{:.0}", s.military_industry),
                theme::AMBER,
            );
            theme::stat_row(
                ui,
                "War exhaustion",
                &format_percent(s.war_exhaustion),
                theme::RED,
            );
            theme::stat_row(ui, "Morale", &format_percent(s.morale), theme::GREEN);
            theme::stat_row(
                ui,
                "Warheads / deterrence",
                &format!("{} / {}", s.warheads, format_percent(s.deterrence)),
                theme::VIOLET,
            );
            let companies: Vec<_> = sim.conflict.armies_of(tid).collect();
            if !companies.is_empty() {
                let total: f32 = companies.iter().map(|a| a.strength).sum();
                let supply = companies
                    .iter()
                    .map(|a| a.supply * a.strength)
                    .sum::<f32>()
                    / total.max(0.1);
                let equipment = companies
                    .iter()
                    .map(|a| a.equipment * a.strength)
                    .sum::<f32>()
                    / total.max(0.1);
                theme::stat_row(
                    ui,
                    "Field supply",
                    &format_percent(supply),
                    theme::CYAN,
                );
                theme::stat_row(
                    ui,
                    "Field equipment",
                    &format_percent(equipment),
                    theme::AMBER,
                );
            }
            theme::stat_row(
                ui,
                "Space launch clearance",
                if sim.conflict.space_launch_allowed(tid) {
                    "granted"
                } else {
                    "blocked by war"
                },
                if sim.conflict.space_launch_allowed(tid) {
                    theme::GREEN
                } else {
                    theme::RED
                },
            );
        }
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::CYAN, "Choose Counterpart", |ui| {
        let current = peer
            .and_then(|id| sim.civ.tribes.iter().find(|t| t.id == id))
            .map(|t| t.name.as_str())
            .unwrap_or("none");
        egui::ComboBox::from_id_salt("systems_peer_picker")
            .selected_text(current)
            .show_ui(ui, |ui| {
                for t in &sim.civ.tribes {
                    if t.id == tid {
                        continue;
                    }
                    ui.selectable_value(&mut state.peer_tribe, Some(t.id), t.name.as_str());
                }
            });
        if let Some(pid) = state.peer_tribe {
            let rel = sim.civ.get_relation(tid, pid);
            theme::stat_row(ui, "Trust", &format_percent(rel.trust), theme::CYAN);
            theme::stat_row(
                ui,
                "Status",
                if rel.at_war {
                    "AT WAR"
                } else if rel.truce_days > 0.0 {
                    "truce"
                } else if rel.trade_pact {
                    "trade pact"
                } else {
                    "peace"
                },
                if rel.at_war { theme::RED } else { theme::GREEN },
            );
            theme::stat_row(
                ui,
                "Wars / truce",
                &format!("{} / {:.0}d", rel.wars, rel.truce_days),
                theme::TEXT_DIM,
            );
        }
    });

    let Some(pid) = state.peer_tribe else {
        theme::caption(ui, "A second village is needed for diplomacy and war.");
        return;
    };
    let rel = sim.civ.get_relation(tid, pid);

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::AMBER, "Orders", |ui| {
        let war_avail = war_control_availability(true, true, rel.at_war, rel.truce_days);
        if control_button(ui, "Declare war", &war_avail, theme::RED).clicked() {
            let ok = sim.conflict.declare_war(
                &mut sim.civ,
                tid,
                pid,
                CasusBelli::PoliticalAmbition,
                year,
            );
            let message = if ok {
                format!(
                    "{} declared war on {}",
                    tribe_name(sim, tid),
                    tribe_name(sim, pid)
                )
            } else {
                "The declaration was refused: treaty, truce, deterrence or no casus belli"
                    .to_string()
            };
            state.note(ok, message);
        }

        ui.add_space(3.0);
        let peace_avail = peace_control_availability(true, true, rel.at_war);
        if control_button(ui, "Make peace", &peace_avail, theme::GREEN).clicked() {
            let ok = sim.conflict.make_peace(&mut sim.civ, tid, pid, year);
            let message = if ok {
                format!(
                    "{} and {} agreed a ceasefire",
                    tribe_name(sim, tid),
                    tribe_name(sim, pid)
                )
            } else {
                "No active war to end".to_string()
            };
            state.note(ok, message);
        }
        theme::caption(
            ui,
            "War declarations can still be blocked by alliances, truces and nuclear deterrence.",
        );

        ui.add_space(5.0);
        ui.label("Envoy purpose:");
        ui.horizontal_wrapped(|ui| {
            for purpose in [
                EnvoyPurpose::ProposeTradePact,
                EnvoyPurpose::ProposeAlliance,
                EnvoyPurpose::SueForPeace,
            ] {
                ui.selectable_value(
                    &mut state.envoy_purpose,
                    purpose,
                    envoy_purpose_label(purpose),
                );
            }
        });
        let chance =
            sim.conflict
                .envoy_acceptance_chance(&sim.civ, tid, pid, state.envoy_purpose, year);
        theme::stat_row(
            ui,
            "Acceptance chance",
            &format_percent(chance),
            theme::CYAN,
        );
        let envoy_avail = envoy_control_availability(true, true, chance);
        if control_button(ui, "Send envoy", &envoy_avail, theme::CYAN).clicked() {
            let ok = sim
                .conflict
                .dispatch_envoy(&mut sim.civ, tid, pid, state.envoy_purpose, year);
            let message = if ok {
                format!(
                    "{} accepted the {} envoy",
                    tribe_name(sim, pid),
                    envoy_purpose_label(state.envoy_purpose)
                )
            } else {
                format!("{} refused the envoy", tribe_name(sim, pid))
            };
            state.note(ok, message);
        }
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::VIOLET, "Active Wars", |ui| {
        let active: Vec<_> = sim.conflict.wars.iter().filter(|w| w.active).collect();
        if active.is_empty() {
            theme::caption(ui, "No active wars.");
        } else {
            for war in active.iter().take(6) {
                theme::caption(
                    ui,
                    &format!(
                        "{} vs {} — {} | battles {} | deaths {} / {}",
                        tribe_name(sim, war.attacker),
                        tribe_name(sim, war.defender),
                        war.cause.name(),
                        war.battles,
                        war.deaths_attacker,
                        war.deaths_defender
                    ),
                );
            }
        }
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::AMBER, "Armies", |ui| {
        let companies: Vec<_> = sim.conflict.armies_of(tid).collect();
        if companies.is_empty() {
            theme::caption(
                ui,
                "No field company. Recruit an army through the war economy first.",
            );
        } else {
            for army in companies.iter().take(6) {
                theme::caption(ui, &army.summary());
                theme::caption(
                    ui,
                    &format!(
                        "  battles {} | losses {} | experience {:.0}%",
                        army.battles,
                        army.casualties,
                        army.experience * 100.0
                    ),
                );
            }
        }
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::CYAN, "Fronts & Territory", |ui| {
        let fronts: Vec<_> = sim.conflict.fronts_of(tid).collect();
        if fronts.is_empty() {
            theme::caption(ui, "No active front.");
        } else {
            for front in fronts.iter().take(4) {
                let enemy = if front.a == tid { front.b } else { front.a };
                theme::stat_row(
                    ui,
                    &format!("Front vs {}", tribe_name(sim, enemy)),
                    &format!(
                        "{:.0}% held, {:.0} days, ({:.0}, {:.0})",
                        front.control_for(tid) * 100.0,
                        front.days,
                        front.x,
                        front.y
                    ),
                    theme::CYAN,
                );
            }
        }
        let changes: Vec<_> = sim
            .conflict
            .territory_changes
            .iter()
            .rev()
            .filter(|c| c.winner == tid || c.loser == tid)
            .take(5)
            .collect();
        for change in changes {
            theme::caption(
                ui,
                &format!(
                    "Yr {:.1}: {} — {} took {} sites from {}",
                    change.year,
                    change.kind.name(),
                    tribe_name(sim, change.winner),
                    change.sites,
                    tribe_name(sim, change.loser)
                ),
            );
        }
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::RED, "Sieges", |ui| {
        let sieges: Vec<_> = sim.conflict.sieges_of(tid).collect();
        if sieges.is_empty() {
            theme::caption(ui, "No siege in progress.");
        } else {
            for siege in sieges.iter().take(4) {
                let line = if siege.attacker == tid {
                    format!(
                        "Besieging {}: {:.0}% invested, supply cut",
                        tribe_name(sim, siege.defender),
                        siege.progress * 100.0
                    )
                } else {
                    format!(
                        "Under siege by {}: {:.0}% invested, food draining",
                        tribe_name(sim, siege.attacker),
                        siege.progress * 100.0
                    )
                };
                theme::caption(ui, &line);
            }
        }
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::VIOLET, "Battle Log", |ui| {
        let entries: Vec<_> = sim
            .conflict
            .battle_log
            .iter()
            .rev()
            .filter(|b| b.attacker == tid || b.defender == tid)
            .take(8)
            .collect();
        if entries.is_empty() {
            theme::caption(ui, "No battles recorded yet.");
        } else {
            for battle in entries {
                theme::caption(
                    ui,
                    &format!(
                        "Yr {:.1}: {}",
                        battle.year,
                        battle.summary(
                            &tribe_name(sim, battle.attacker),
                            &tribe_name(sim, battle.defender)
                        )
                    ),
                );
                theme::caption(
                    ui,
                    &format!(
                        "  terrain {:.2} | supply {:.0}% / {:.0}% | morale {:.0}% / {:.0}%",
                        battle.terrain,
                        battle.attacker_supply * 100.0,
                        battle.defender_supply * 100.0,
                        battle.attacker_morale * 100.0,
                        battle.defender_morale * 100.0
                    ),
                );
            }
        }
    });

    if rel.at_war {
        if let Some(war) = sim
            .conflict
            .wars
            .iter()
            .rev()
            .find(|w| w.active && w.involves(tid) && w.involves(pid))
        {
            let wid = war.id;
            if let Some(terms) = sim.conflict.peace_terms_for(wid, tid, year) {
                ui.add_space(5.0);
                inspector_panels::card(ui, theme::GREEN, "Peace Terms", |ui| {
                    theme::caption(
                        ui,
                        &terms.describe(&tribe_name(sim, tid), &tribe_name(sim, pid)),
                    );
                    let chance = sim.conflict.peace_offer_chance(wid, tid, year);
                    theme::stat_row(
                        ui,
                        "Acceptance chance",
                        &format_percent(chance),
                        theme::CYAN,
                    );
                    if ui.button("Offer peace").clicked() {
                        let ok =
                            sim.conflict
                                .offer_peace(&mut sim.civ, wid, tid, year);
                        state.note(
                            ok,
                            if ok {
                                format!(
                                    "{} accepted {}'s peace terms",
                                    tribe_name(sim, pid),
                                    tribe_name(sim, tid)
                                )
                            } else {
                                format!("{} refused the peace terms", tribe_name(sim, pid))
                            },
                        );
                    }
                    theme::caption(
                        ui,
                        "Terms are derived from front control, exhaustion and occupied sites.",
                    );
                });
            }
        }
    }

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::AMBER, "Combat Feed", |ui| {
        let feed: Vec<String> = sim
            .conflict
            .vfx
            .feed()
            .rev()
            .take(8)
            .map(|entry| entry.summary())
            .collect();
        if feed.is_empty() {
            theme::caption(ui, "No battles recorded yet.");
        } else {
            for line in &feed {
                theme::caption(ui, line);
            }
        }
    });

    if !sim.conflict.envoys.is_empty() {
        ui.add_space(5.0);
        inspector_panels::card(ui, theme::TEXT_DIM, "Recent Envoys", |ui| {
            for envoy in sim.conflict.envoys.iter().rev().take(5) {
                theme::caption(
                    ui,
                    &format!(
                        "{} -> {}: {} ({})",
                        tribe_name(sim, envoy.from),
                        tribe_name(sim, envoy.to),
                        envoy_purpose_label(envoy.purpose),
                        if envoy.success { "accepted" } else { "refused" }
                    ),
                );
            }
        });
    }
}

fn envoy_purpose_label(purpose: EnvoyPurpose) -> &'static str {
    match purpose {
        EnvoyPurpose::ProposeTradePact => "Trade Pact",
        EnvoyPurpose::ProposeAlliance => "Alliance",
        EnvoyPurpose::SueForPeace => "Peace",
    }
}

fn draw_health(ui: &mut egui::Ui, sim: &mut Simulation, state: &mut SystemsState) {
    let citizens = sim.beings.len();
    let infected = sim.beings.infected_count;
    let health_values = &sim.beings.health;
    let avg_health = if health_values.is_empty() {
        1.0
    } else {
        health_values.iter().copied().sum::<f32>() / health_values.len() as f32
    };
    let accepting = (0..citizens)
        .filter(|&i| sim.beings.accepts_treatment(i))
        .count();
    let strains = sim.hazards.strains.len();
    let active_cases: usize = sim.hazards.strains.iter().map(|s| s.active_cases).sum();
    let active_incidents = sim
        .hazards
        .incidents
        .iter()
        .filter(|i| i.is_active())
        .count();
    let active_disasters = sim.hazards.disasters.len();

    inspector_panels::card(ui, theme::GREEN, "Population Health", |ui| {
        theme::stat_row(ui, "Living citizens", &format!("{}", citizens), theme::TEXT);
        theme::stat_row(
            ui,
            "Infected",
            &format!(
                "{} ({})",
                infected,
                format_percent(if citizens > 0 {
                    infected as f32 / citizens as f32
                } else {
                    0.0
                })
            ),
            theme::RED,
        );
        theme::stat_row(
            ui,
            "Average health",
            &format_percent(avg_health),
            theme::GREEN,
        );
        theme::stat_row(
            ui,
            "Accepting treatment",
            &format!(
                "{} ({})",
                accepting,
                format_percent(if citizens > 0 {
                    accepting as f32 / citizens as f32
                } else {
                    0.0
                })
            ),
            theme::CYAN,
        );
        theme::stat_row(
            ui,
            "Pathogen strains",
            &format!("{} | {} active cases", strains, active_cases),
            theme::AMBER,
        );
        theme::stat_row(
            ui,
            "Incidents / disasters",
            &format!("{} / {}", active_incidents, active_disasters),
            theme::RED,
        );
    });

    if let Some(tid) = state.selected_tribe {
        if let Some(t) = sim.civ.tribes.iter().find(|t| t.id == tid) {
            let doctors = t
                .buildings
                .iter()
                .filter(|b| {
                    b.kind == crate::sim::civilization::BuildingKind::Clinic && b.is_operational()
                })
                .count();
            let per_clinic = if doctors > 0 {
                format!("{:.0}", t.member_count as f32 / doctors as f32)
            } else {
                "-".to_string()
            };
            ui.add_space(5.0);
            inspector_panels::card(ui, theme::CYAN, "Clinics", |ui| {
                theme::stat_row(
                    ui,
                    "Operational clinics",
                    &format!("{}", doctors),
                    theme::CYAN,
                );
                theme::stat_row(ui, "Citizens per clinic", &per_clinic, theme::AMBER);
                if doctors == 0 {
                    theme::caption(
                        ui,
                        "No clinic yet. Herb lore and treatment beliefs shape whether care is accepted.",
                    );
                }
            });
        }
    }

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::AMBER, "Health Orders", |ui| {
        let q = quarantine_availability();
        let _ = control_button(ui, "Quarantine settlement", &q, theme::RED);
        let f = clinic_funding_availability();
        let _ = control_button(ui, "Fund clinic from treasury", &f, theme::GREEN);

        ui.add_space(4.0);
        let Some(tid) = state.selected_tribe else {
            theme::caption(ui, "Select a village to set its policy focus.");
            return;
        };
        let Some(t) = sim.civ.tribes.iter().find(|t| t.id == tid) else {
            return;
        };
        let availability = if t.policy == TribePolicy::FocusDefenseAndMedicine {
            ControlAvailability::disabled("Medicine & Defense is already the policy focus")
        } else {
            ControlAvailability::enabled()
        };
        if control_button(
            ui,
            "Prioritise Medicine & Defense",
            &availability,
            theme::VIOLET,
        )
        .clicked()
        {
            if let Some(t) = sim.civ.tribes.iter_mut().find(|t| t.id == tid) {
                t.policy = TribePolicy::FocusDefenseAndMedicine;
            }
            state.note(
                true,
                format!(
                    "{} now prioritises Medicine & Defense",
                    tribe_name(sim, tid)
                ),
            );
        }
        theme::caption(
            ui,
            "Uses the existing village policy focus. Elections can replace it.",
        );
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::TEXT_DIM, "Pathogens & Outbreaks", |ui| {
        if sim.hazards.strains.is_empty() {
            theme::caption(ui, "No known pathogen strains.");
        } else {
            for strain in sim.hazards.strains.iter().take(4) {
                theme::caption(
                    ui,
                    &format!(
                        "{} — active {} / total {} | infect {} | virulence {}",
                        strain.name,
                        strain.active_cases,
                        strain.total_cases,
                        format_percent(strain.infectivity),
                        format_percent(strain.virulence)
                    ),
                );
            }
        }
    });
}

fn draw_media(ui: &mut egui::Ui, sim: &mut Simulation, state: &mut SystemsState) {
    let Some(tid) = state.selected_tribe else {
        theme::empty_state(
            ui,
            "📣",
            "NO VILLAGE",
            "The media cabinet opens when a village forms.",
        );
        return;
    };
    let Some(tribe) = sim.civ.tribes.iter().find(|t| t.id == tid) else {
        return;
    };
    let stats = sim.civ.media.stats;
    let settlement = sim.civ.media.settlement(tid).cloned();
    let signal = sim.civ.media.mood_signal(tid);
    let levels: [u8; NUM_MEDIA] = settlement
        .as_ref()
        .map(|s| s.levels)
        .unwrap_or([0; NUM_MEDIA]);
    let materials = tribe.materials;
    let media_can_build: Vec<(&Medium, bool, f32)> = Medium::ALL
        .iter()
        .map(|m| {
            (
                m,
                crate::sim::media::MediaSystem::can_build(tribe, *m),
                m.build_cost(),
            )
        })
        .collect();

    inspector_panels::card(ui, theme::AMBER, "Information System", |ui| {
        theme::stat_row(
            ui,
            "Media trust",
            &settlement
                .as_ref()
                .map(|s| format_percent(s.trust))
                .unwrap_or_else(|| "-".into()),
            theme::CYAN,
        );
        theme::stat_row(
            ui,
            "Censorship",
            &settlement
                .as_ref()
                .map(|s| format_percent(s.censorship))
                .unwrap_or_else(|| "-".into()),
            theme::RED,
        );
        theme::stat_row(
            ui,
            "Dominant medium",
            settlement
                .as_ref()
                .and_then(|s| s.best_medium())
                .map(|m| m.name())
                .unwrap_or("word of mouth"),
            theme::AMBER,
        );
        if let Some(sig) = signal {
            theme::stat_row(ui, "Mood", &format_signed_percent(sig.mood), theme::GREEN);
            theme::stat_row(
                ui,
                "Opinion",
                &format_signed_percent(sig.opinion),
                theme::CYAN,
            );
            theme::stat_row(ui, "Morale", &format_percent(sig.morale), theme::GREEN);
            theme::stat_row(
                ui,
                "War support",
                &format_percent(sig.war_support),
                theme::AMBER,
            );
            theme::stat_row(
                ui,
                "Election pressure",
                &format_signed_percent(sig.election_bias),
                theme::VIOLET,
            );
            theme::stat_row(ui, "Unrest", &format_percent(sig.unrest), theme::RED);
            theme::stat_row(
                ui,
                "Celebrity affection",
                &format_percent(sig.celebrity_affection),
                theme::VIOLET,
            );
        }
        theme::stat_row(
            ui,
            "Stories / transmissions",
            &format!(
                "{} / {}",
                stats.stories_created.saturating_sub(stats.stories_retired),
                stats.transmissions
            ),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Censored / scandals",
            &format!("{} / {}", stats.censorship_blocks, stats.scandals),
            theme::RED,
        );
        theme::stat_row(
            ui,
            "Propaganda / rumors",
            &format!("{} / {}", stats.propaganda, stats.rumors),
            theme::AMBER,
        );
        theme::stat_row(
            ui,
            "Exposed sources / protests",
            &format!("{} / {}", stats.source_exposures, stats.protests),
            theme::RED,
        );
        theme::stat_row(
            ui,
            "Combined audience",
            &format!("{:.0}", sim.civ.media.total_audience()),
            theme::TEAL,
        );
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::VIOLET, "Publish Propaganda", |ui| {
        ui.add(
            egui::TextEdit::singleline(&mut state.propaganda_title)
                .hint_text("Headline")
                .desired_width(f32::INFINITY),
        );
        let availability = ControlAvailability::enabled();
        let mut publish = |kind: StoryKind, source: StorySource, state: &mut SystemsState| {
            let title = state.propaganda_title.trim().to_string();
            let mut spec = StorySpec::new(kind, title);
            spec.source = source;
            let year = sim.years();
            let name = tribe_name(sim, tid);
            let civ = &mut sim.civ;
            let idx = civ.tribes.iter().position(|t| t.id == tid);
            let message = if let Some(idx) = idx {
                match civ.media.publish_story(&civ.tribes[idx], spec, year) {
                    Some(id) => {
                        state.last_action_ok = true;
                        format!("Story #{} published in {}", id, name)
                    }
                    None => {
                        state.last_action_ok = false;
                        "The story could not be published".to_string()
                    }
                }
            } else {
                state.last_action_ok = false;
                "Selected village no longer exists".to_string()
            };
            state.last_action = Some(message);
        };
        ui.horizontal_wrapped(|ui| {
            if control_button(ui, "Publish propaganda", &availability, theme::VIOLET).clicked() {
                publish(StoryKind::Propaganda, StorySource::State, state);
            }
            if control_button(ui, "Spread rumor", &availability, theme::AMBER).clicked() {
                publish(StoryKind::Rumor, StorySource::Rumor, state);
            }
            if control_button(ui, "Plant covert leak", &availability, theme::RED).clicked() {
                publish(StoryKind::Rumor, StorySource::Covert, state);
            }
        });
        theme::caption(
            ui,
            "Propaganda is attributed to the state. Rumors are cheap, travel fast and decay quickly; hidden sources can be exposed.",
        );
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::CYAN, "Communication Infrastructure", |ui| {
        for (medium, can_build, cost) in &media_can_build {
            let level = levels[medium.index()];
            let availability = media_build_availability(*can_build, level, materials, *cost);
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("{} {} (L{})", medium.icon(), medium.name(), level));
                if control_button(ui, "Build", &availability, theme::CYAN).clicked() {
                    let year = sim.years();
                    let civ = &mut sim.civ;
                    if let Some(idx) = civ.tribes.iter().position(|t| t.id == tid) {
                        let ok = civ.media.try_build(&mut civ.tribes[idx], **medium, year);
                        state.note(
                            ok,
                            if ok {
                                format!("{} infrastructure expanded", medium.name())
                            } else {
                                format!("{} construction failed", medium.name())
                            },
                        );
                    }
                }
            });
            theme::caption(
                ui,
                &format!(
                    "Cost {:.0} materials | needs {} + {} pop",
                    cost,
                    medium.required_building(),
                    medium.min_population()
                ),
            );
        }
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::RED, "Unavailable Orders", |ui| {
        let c = censorship_availability();
        let _ = control_button(ui, "Issue censorship order", &c, theme::RED);
    });

    if !sim.civ.media.stories.is_empty() {
        ui.add_space(5.0);
        inspector_panels::card(ui, theme::TEXT_DIM, "Recent Stories", |ui| {
            for story in sim.civ.media.stories.iter().rev().take(5) {
                theme::caption(
                    ui,
                    &format!(
                        "{} {} — {} | source {} | reach {} | credibility {}{}",
                        story.kind.icon(),
                        story.title,
                        story.kind.name(),
                        story.source.name(),
                        sim.civ.media.story_reach(story.id),
                        format_percent(story.credibility),
                        if story.exposed { " (EXPOSED)" } else { "" }
                    ),
                );
            }
        });
    }
}

fn draw_espionage(ui: &mut egui::Ui, sim: &mut Simulation, state: &mut SystemsState) {
    let esp = &sim.civ.espionage;
    let active = esp.active_agents().count();
    let selected_agents = state
        .selected_tribe
        .map(|id| esp.agents_for_origin(id).count())
        .unwrap_or(0);
    let tribe_count = sim.civ.tribes.len();
    let citizens = sim.beings.len();
    let availability = recruit_control_availability(tribe_count, selected_agents, citizens);

    inspector_panels::card(ui, theme::VIOLET, "Covert Network", |ui| {
        theme::stat_row(ui, "Active agents", &format!("{}", active), theme::VIOLET);
        theme::stat_row(
            ui,
            "Selected village agents",
            &format!("{}/{}", selected_agents, MAX_AGENTS_PER_TRIBE),
            theme::CYAN,
        );
        theme::stat_row(
            ui,
            "Caught / accusations",
            &format!("{} / {}", esp.total_detections, esp.total_accusations),
            theme::RED,
        );
        theme::stat_row(
            ui,
            "Books / techniques stolen",
            &format!(
                "{} / {}",
                esp.total_books_stolen, esp.total_knowledge_stolen
            ),
            theme::GOLD,
        );
        theme::stat_row(
            ui,
            "Missions succeeded",
            &format!("{} / {}", esp.total_missions_succeeded, esp.total_missions),
            theme::GREEN,
        );
        theme::stat_row(
            ui,
            "Intel reports",
            &format!("{}", esp.total_intel),
            theme::CYAN,
        );
        theme::stat_row(
            ui,
            "Sabotage / incitement",
            &format!("{} / {}", esp.total_sabotage, esp.total_incitements),
            theme::AMBER,
        );
        theme::stat_row(
            ui,
            "Extractions / captures",
            &format!("{} / {}", esp.total_extractions, esp.total_detections),
            theme::VIOLET,
        );
        theme::stat_row(
            ui,
            "Wars from scandals",
            &format!("{}", esp.total_wars_from_spying),
            theme::RED,
        );
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::AMBER, "Recruitment", |ui| {
        if control_button(
            ui,
            "Attempt covert recruitment",
            &availability,
            theme::VIOLET,
        )
        .clicked()
        {
            let year = sim.years();
            let result = {
                let esp = &mut sim.civ.espionage;
                esp.try_recruit(&sim.civ.tribes, &sim.civ.knowledge, &sim.beings, year)
            };
            match result {
                Some(id) => state.note(true, format!("Agent #{} recruited", id)),
                None => state.note(
                    false,
                    "Recruitment failed: no eligible citizen or cover was accepted",
                ),
            }
        }
        theme::caption(
            ui,
            "Recruitment picks a real citizen, origin and target. Missions are chosen from the origin's needs and the target's visible weaknesses; every mission can fail, be noticed or be captured.",
        );
        let assign = spy_assignment_availability();
        ui.add_space(3.0);
        let _ = control_button(ui, "Assign spy manually", &assign, theme::TEXT_FAINT);
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::CYAN, "Agents", |ui| {
        if active == 0 {
            theme::caption(ui, "No agents are currently in the field.");
        } else {
            for agent in sim.civ.espionage.active_agents().take(6) {
                theme::caption(
                    ui,
                    &format!(
                        "🕵 {} ({} -> {}) — {} {} | skill {} | cover {} | suspicion {} | exposure {} | intel {}",
                        agent.name,
                        tribe_name(sim, agent.origin_tribe),
                        tribe_name(sim, agent.target_tribe),
                        agent.mission.icon(),
                        agent.mission.name(),
                        format_percent(agent.skill),
                        format_percent(agent.cover),
                        format_percent(agent.suspicion),
                        format_percent(agent.exposure),
                        agent.intel_reports
                    ),
                );
            }
        }
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::CYAN, "Intelligence", |ui| {
        if let Some(origin) = state.selected_tribe {
            let (count, confidence) = sim.civ.espionage.intel_summary(origin);
            theme::stat_row(
                ui,
                "Actionable reports",
                &format!("{} (avg confidence {})", count, format_percent(confidence)),
                theme::CYAN,
            );
        }
        if sim.civ.espionage.intel.is_empty() {
            theme::caption(ui, "No verified intelligence has reached any village.");
        } else {
            for report in sim.civ.espionage.recent_intel(5) {
                theme::caption(
                    ui,
                    &format!(
                        "{} → {} | {} | {} confidence | fresh {} | {}",
                        tribe_name(sim, report.origin_tribe),
                        tribe_name(sim, report.target_tribe),
                        report.kind.name(),
                        report.confidence_band(),
                        format_percent(report.freshness),
                        report.summary
                    ),
                );
            }
        }
    });

    if !sim.civ.espionage.network_exposure.is_empty() {
        ui.add_space(5.0);
        inspector_panels::card(ui, theme::RED, "Counter-intelligence Exposure", |ui| {
            for exposure in sim.civ.espionage.network_exposure.iter().take(5) {
                theme::caption(
                    ui,
                    &format!(
                        "{} -> {} | network exposure {} | {:.0} days left",
                        tribe_name(sim, exposure.origin_tribe),
                        tribe_name(sim, exposure.target_tribe),
                        format_percent(exposure.level),
                        exposure.days_left
                    ),
                );
            }
        });
    }

    if !sim.civ.espionage.incidents.is_empty() {
        ui.add_space(5.0);
        inspector_panels::card(ui, theme::RED, "Incidents", |ui| {
            for incident in sim.civ.espionage.recent_incidents(5) {
                theme::caption(
                    ui,
                    &format!(
                        "{} — {} | trust {}",
                        incident.kind.name(),
                        incident.detail,
                        format_signed_percent(incident.trust_delta)
                    ),
                );
            }
        });
    }
}

fn draw_faith(ui: &mut egui::Ui, sim: &mut Simulation, state: &mut SystemsState) {
    let Some(tid) = state.selected_tribe else {
        theme::empty_state(
            ui,
            "✧",
            "NO VILLAGE",
            "Faith movements appear when a settlement faces real pressures.",
        );
        return;
    };
    let Some(tribe) = sim.civ.tribes.iter().find(|t| t.id == tid) else {
        return;
    };
    let Some(faith) = sim.civ.faith.tribe(tid) else {
        theme::empty_state(
            ui,
            "✧",
            "NO FAITH YET",
            "Movements are born from famine, war, plague, loss or prosperity. No belief is scripted.",
        );
        return;
    };
    let movements: Vec<&crate::sim::faith::Movement> =
        sim.civ.faith.movements_for(tid).collect();
    let community = tribe.member_count.max(1);
    let adherents: usize = movements.iter().map(|m| m.adherents.len()).sum();

    theme::content_heading(ui, format!("{}: faith and identity", tribe.name));
    inspector_panels::card(ui, theme::CYAN, "Shared identity", |ui| {
        theme::stat_row(
            ui,
            "Tribe / culture",
            &format!("{} / {}", tribe.name, tribe.culture.name()),
            theme::TEXT,
        );
        theme::stat_row(
            ui,
            "Faith identity",
            &format!("{:.0}%", faith.identity * 100.0),
            theme::CYAN,
        );
        theme::stat_row(
            ui,
            "Adherents",
            &format!("{} / {} citizens", adherents, community),
            theme::GOLD,
        );
        theme::stat_row(
            ui,
            "Tolerance / tension",
            &format!(
                "{:.0}% / {:.0}%",
                faith.tolerance * 100.0,
                faith.tension * 100.0
            ),
            if faith.tension > 0.5 {
                theme::RED
            } else {
                theme::TEXT_DIM
            },
        );
        theme::stat_row(
            ui,
            "Conversions / festivals",
            &format!("{} / {}", faith.conversions, faith.festivals),
            theme::TEXT_DIM,
        );
        if let Some(dominant) = faith
            .dominant
            .and_then(|id| sim.civ.faith.movement(id))
        {
            theme::stat_row(ui, "Dominant movement", &dominant.name, theme::GOLD);
        }
    });

    if movements.is_empty() {
        ui.add_space(4.0);
        theme::empty_state(
            ui,
            "✧",
            "NO MOVEMENTS",
            "This settlement has not yet turned a real hardship or good harvest into a shared doctrine.",
        );
        return;
    }

    for movement in movements {
        ui.add_space(4.0);
        let belief = movement.belief.name();
        let doctrine = movement.doctrine;
        let share = movement.adherents.len() as f32 / community as f32;
        inspector_panels::card(ui, theme::GOLD, &movement.name, |ui| {
            theme::stat_row(
                ui,
                "Doctrine",
                &format!(
                    "{} | austerity {:.0}% | charity {:.0}% | militancy {:.0}%",
                    doctrine.name(),
                    doctrine.austerity * 100.0,
                    doctrine.charity * 100.0,
                    doctrine.militancy * 100.0
                ),
                theme::TEXT,
            );
            theme::stat_row(
                ui,
                "Belief / origin",
                &format!("{} / {}", belief, movement.origin.name()),
                theme::TEXT_DIM,
            );
            theme::stat_row(
                ui,
                "Adherents",
                &format!(
                    "{} ({:.0}% of village) | zeal {:.0}% | tension {:.0}%",
                    movement.adherents.len(),
                    share * 100.0,
                    movement.zeal * 100.0,
                    movement.tension * 100.0
                ),
                theme::GOLD,
            );
            theme::stat_row(
                ui,
                "Founder / priest",
                &format!(
                    "{} / {}",
                    movement.founder_name,
                    if movement.priest_name.is_empty() {
                        "none"
                    } else {
                        movement.priest_name.as_str()
                    }
                ),
                theme::TEXT_DIM,
            );
            theme::stat_row(
                ui,
                "Conversions",
                &format!(
                    "{} total | teaching {} | trade {} | war {}",
                    movement.conversions,
                    movement.teaching_conversions,
                    movement.trade_conversions,
                    movement.war_conversions
                ),
                theme::TEXT_DIM,
            );
            let next_kind = doctrine.festival_for(movement.festivals_held);
            let days = (movement.next_festival_day() - sim.elapsed_days).max(0.0);
            theme::stat_row(
                ui,
                "Festivals",
                &format!(
                    "{} held | next {} in {:.0} days | tolerance {:.0}%",
                    movement.festivals_held,
                    next_kind.name(),
                    days,
                    movement.tolerance() * 100.0
                ),
                theme::TEXT_DIM,
            );
            if movement.has_monument {
                theme::caption(ui, "A monument of this movement stands in the settlement.");
            }
            if let Some(parent) = movement.parent {
                let parent_name = sim
                    .civ
                    .faith
                    .movement(parent)
                    .map(|m| m.name.as_str())
                    .unwrap_or("an older movement");
                theme::caption(ui, &format!("Lineage: descended from {}.", parent_name));
            }
        });
    }

    if faith.tension > 0.35 {
        ui.add_space(5.0);
        inspector_panels::card(ui, theme::RED, "Tensions", |ui| {
            for movement in sim
                .civ
                .faith
                .movements_for(tid)
                .filter(|m| m.tension >= 0.30)
            {
                theme::caption(
                    ui,
                    &format!(
                        "{}: tension {:.0}%, tolerance {:.0}%",
                        movement.name,
                        movement.tension * 100.0,
                        movement.tolerance() * 100.0
                    ),
                );
            }
            if faith.tension > 0.60 {
                theme::caption(
                    ui,
                    "Open rivalry: the movements disagree on doctrine and the village feels it.",
                );
            }
        });
    }

    let recent: Vec<&crate::sim::faith::FaithFestival> = sim
        .civ
        .faith
        .festivals
        .iter()
        .rev()
        .filter(|f| f.tribe_id == tid)
        .take(5)
        .collect();
    if !recent.is_empty() {
        ui.add_space(5.0);
        inspector_panels::card(ui, theme::GREEN, "Recent festivals", |ui| {
            for festival in recent {
                let name = sim
                    .civ
                    .faith
                    .movement(festival.movement_id)
                    .map(|m| m.name.as_str())
                    .unwrap_or("a movement");
                let description: String = festival.description.chars().take(150).collect();
                theme::caption(
                    ui,
                    &format!(
                        "{} — {} of {} | {} attendees | {}",
                        format_year(festival.year),
                        festival.kind.name(),
                        name,
                        festival.attendance,
                        description
                    ),
                );
            }
        });
    }
}

fn draw_world_map(
    ui: &mut egui::Ui,
    sim: &mut Simulation,
    _state: &mut SystemsState,
    overlay: &mut MapOverlay,
) {
    let stats = sim.world_map.streaming_stats();
    let camera = sim.world_map.camera();
    let infra = sim.world_map.infrastructure();
    let continents = sim.world_map.continents().count();
    let oceans = sim.world_map.oceans().count();

    inspector_panels::card(ui, theme::GREEN, "World Readout", |ui| {
        theme::stat_row(
            ui,
            "Seed",
            &format!("{}", sim.world_map.seed()),
            theme::TEXT_DIM,
        );
        theme::stat_row(ui, "Camera tier", camera.tier().label(), theme::CYAN);
        theme::stat_row(ui, "Zoom", &format!("{:.2}x", camera.zoom), theme::TEAL);
        theme::stat_row(
            ui,
            "Active / visible chunks",
            &format!("{} / {}", stats.active, stats.visible),
            theme::GREEN,
        );
        theme::stat_row(
            ui,
            "Chunks loaded / evicted",
            &format!("{} / {}", stats.loaded, stats.evicted),
            theme::AMBER,
        );
        theme::stat_row(
            ui,
            "Continents / oceans",
            &format!("{} / {}", continents, oceans),
            theme::BLUE,
        );
        theme::stat_row(
            ui,
            "Landmarks",
            &format!("{}", sim.world_map.landmarks().len()),
            theme::GOLD,
        );
        theme::stat_row(
            ui,
            "Discovered chunks",
            &format!("{}", sim.world_map.discovered_chunk_count()),
            theme::VIOLET,
        );
        theme::stat_row(
            ui,
            "Road / water / power nodes",
            &format!(
                "{} / {} / {}",
                infra.roads.nodes().len(),
                infra.water.nodes().len(),
                infra.power.nodes().len()
            ),
            theme::TEXT_DIM,
        );
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::AMBER, "Map Overlay", |ui| {
        theme::caption(
            ui,
            "Changes the planet surface overlay used by the live map renderer.",
        );
        ui.horizontal_wrapped(|ui| {
            for choice in [
                MapOverlay::Biome,
                MapOverlay::Temperature,
                MapOverlay::Biomass,
            ] {
                if ui
                    .selectable_label(*overlay == choice, overlay_label(choice))
                    .clicked()
                {
                    *overlay = choice;
                }
            }
        });
    });

    ui.add_space(5.0);
    inspector_panels::card(ui, theme::CYAN, "Landmarks", |ui| {
        if sim.world_map.landmarks().is_empty() {
            theme::caption(ui, "No named landmarks have been charted.");
        } else {
            for landmark in sim.world_map.landmarks().iter().take(6) {
                theme::caption(
                    ui,
                    &format!(
                        "{} — {} | {}",
                        landmark.name,
                        landmark.kind.name(),
                        if landmark.discovered {
                            "charted"
                        } else {
                            "unexplored"
                        }
                    ),
                );
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tab_labels_and_order_are_stable() {
        assert_eq!(SystemsTab::ALL.len(), 8);
        assert_eq!(SystemsTab::Economy.index(), 0);
        assert_eq!(SystemsTab::Faith.index(), 6);
        assert_eq!(SystemsTab::WorldMap.index(), 7);
        assert_eq!(SystemsTab::Economy.label(), "ECONOMY");
        assert_eq!(SystemsTab::Institutions.label(), "LAWS");
        assert_eq!(SystemsTab::Faith.label(), "FAITH");
        assert_eq!(SystemsTab::WorldMap.label(), "WORLD MAP");
        assert_eq!(SystemsTab::Economy.next(), SystemsTab::Institutions);
        assert_eq!(SystemsTab::Faith.next(), SystemsTab::WorldMap);
        assert_eq!(SystemsTab::WorldMap.next(), SystemsTab::Economy);
    }

    #[test]
    fn tab_state_starts_on_economy_and_selects() {
        let mut state = SystemsState::default();
        assert_eq!(state.tab, SystemsTab::Economy);
        state.select_tab(SystemsTab::Conflict);
        assert_eq!(state.tab, SystemsTab::Conflict);
        state.select_tab(SystemsTab::WorldMap);
        assert_eq!(state.tab, SystemsTab::WorldMap);
    }

    #[test]
    fn percentages_money_and_years_format() {
        assert_eq!(format_percent(0.426), "43%");
        assert_eq!(format_percent(1.0), "100%");
        assert_eq!(format_signed_percent(0.25), "+25%");
        assert_eq!(format_signed_percent(-0.25), "-25%");
        assert_eq!(format_money(12_300), "123.0 coin");
        assert_eq!(format_year(12.34), "Yr 12.3");
    }

    #[test]
    fn overlay_labels_cover_every_overlay() {
        assert_eq!(overlay_label(MapOverlay::Biome), "Biomes");
        assert_eq!(overlay_label(MapOverlay::Temperature), "Temperature");
        assert_eq!(overlay_label(MapOverlay::Biomass), "Biomass");
    }

    #[test]
    fn tax_needs_a_village() {
        assert!(tax_control_availability(true).enabled);
        let unavailable = tax_control_availability(false);
        assert!(!unavailable.enabled);
        assert!(unavailable.reason.unwrap().contains("No village"));
    }

    #[test]
    fn war_controls_report_their_blockers() {
        assert!(war_control_availability(true, true, false, 0.0).enabled);
        assert!(!war_control_availability(false, true, false, 0.0).enabled);
        assert!(!war_control_availability(true, false, false, 0.0).enabled);
        assert!(!war_control_availability(true, true, true, 0.0).enabled);
        let truce = war_control_availability(true, true, false, 42.0);
        assert!(!truce.enabled);
        assert!(truce.reason.unwrap().contains("42"));
    }

    #[test]
    fn peace_requires_an_active_war() {
        assert!(peace_control_availability(true, true, true).enabled);
        let no_war = peace_control_availability(true, true, false);
        assert!(!no_war.enabled);
        assert!(no_war.reason.unwrap().contains("No active war"));
    }

    #[test]
    fn envoy_requires_a_real_offer() {
        assert!(envoy_control_availability(true, true, 0.5).enabled);
        let refused = envoy_control_availability(true, true, 0.0);
        assert!(!refused.enabled);
        assert!(refused.reason.unwrap().contains("not currently acceptable"));
    }

    #[test]
    fn media_build_explains_each_blocker() {
        assert!(media_build_availability(true, 0, 100.0, 40.0).enabled);
        let locked = media_build_availability(false, 0, 100.0, 40.0);
        assert!(!locked.enabled);
        let maxed = media_build_availability(true, MAX_MEDIA_LEVEL, 100.0, 40.0);
        assert!(!maxed.enabled);
        let poor = media_build_availability(true, 0, 10.0, 40.0);
        assert!(!poor.enabled);
        assert!(poor.reason.unwrap().contains("Needs 40"));
    }

    #[test]
    fn recruitment_reports_real_limits() {
        assert!(recruit_control_availability(2, 0, 50).enabled);
        assert!(!recruit_control_availability(1, 0, 50).enabled);
        assert!(!recruit_control_availability(2, 0, 0).enabled);
        assert!(!recruit_control_availability(2, MAX_AGENTS_PER_TRIBE, 50).enabled);
    }

    #[test]
    fn missing_apis_are_disabled_with_reasons() {
        for availability in [
            quarantine_availability(),
            clinic_funding_availability(),
            censorship_availability(),
            spy_assignment_availability(),
        ] {
            assert!(!availability.enabled);
            assert!(!availability.reason.unwrap().is_empty());
        }
    }

    #[test]
    fn village_picker_respects_panel_width() {
        // Default 300 px inspector: the combo fills the row without spilling.
        let width = picker_width(276.0);
        assert!((240.0..=276.0).contains(&width));
        // Minimum 190 px inspector: still clickable, still inside the rail.
        let narrow = picker_width(166.0);
        assert!((150.0..=166.0).contains(&narrow));
        // Very wide panels are capped so a long settlement name cannot stretch
        // the whole inspector.
        assert_eq!(picker_width(1000.0), 320.0);
        assert_eq!(picker_width(f32::NAN), 96.0);
    }
}
