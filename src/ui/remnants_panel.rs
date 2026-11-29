//! Chronicle / Remnants view.
//!
//! Players see an area empty out but rarely learn why. This panel turns the
//! simulation's *existing* historical signals into one chronological list:
//!
//! * `civ.event_log`, `civ.civ_log` and `civ.trade_log` (civic + trade prose)
//! * `conflict.event_log` (wars, raids, occupations, famine)
//! * `hazards.event_log` and `weather.event_log` (disasters, outbreaks, drought)
//! * `public_events` (scanned for explicit loss wording; everyday festivals and
//!   births are intentionally not chronicle entries)
//! * `beings.injury.massacres` (structured mass-casualty memory)
//! * live tribe population, active wars, famine pressure and pathogen state
//!
//! Nothing here invents a second history. Every row is either parsed from a
//! real log line or derived from a real current state. When a richer aftermath
//! event source lands, `collect` is the single integration point: append its
//! entries and the UI, filtering, ordering and bounds keep working unchanged.
//!
//! The REMNANTS map toggle is a documented hook: for now it paints the
//! massacre/ruin memory we already own. Future ruin, grave and migrant drawing
//! can replace `draw_remnant_markers` without touching the rest of the panel.

use super::theme;
use crate::sim::Simulation;
use eframe::egui::{self, Color32, RichText, Ui};
use std::collections::HashSet;

/// Hard cap on rows handed to the UI. Logs are already bounded, but a future
/// aftermath feed must not be able to grow the panel without bound.
pub const MAX_ROWS: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChronicleKind {
    MassDeath,
    Plague,
    Famine,
    Migration,
    War,
    Abandonment,
}

impl ChronicleKind {
    pub fn label(self) -> &'static str {
        match self {
            ChronicleKind::MassDeath => "MASS DEATH",
            ChronicleKind::Plague => "PLAGUE",
            ChronicleKind::Famine => "FAMINE",
            ChronicleKind::Migration => "MIGRATION",
            ChronicleKind::War => "WAR",
            ChronicleKind::Abandonment => "ABANDONMENT",
        }
    }

    /// One-word cause used on compact cards. Structured sources (a war's casus
    /// belli, a massacre's kind) override this with a more precise reason.
    pub fn reason(self) -> &'static str {
        match self {
            ChronicleKind::MassDeath => "mass casualty",
            ChronicleKind::Plague => "disease",
            ChronicleKind::Famine => "food collapse",
            ChronicleKind::Migration => "displacement",
            ChronicleKind::War => "armed conflict",
            ChronicleKind::Abandonment => "settlement abandoned",
        }
    }

    pub fn color(self) -> Color32 {
        match self {
            ChronicleKind::MassDeath => theme::RED,
            ChronicleKind::Plague => theme::VIOLET,
            ChronicleKind::Famine => theme::AMBER,
            ChronicleKind::Migration => theme::CYAN,
            ChronicleKind::War => theme::GOLD,
            ChronicleKind::Abandonment => theme::TEXT_DIM,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChronicleFilter {
    All,
    Death,
    Plague,
    Migration,
    War,
    Abandon,
}

impl ChronicleFilter {
    pub const ALL: [ChronicleFilter; 6] = [
        ChronicleFilter::All,
        ChronicleFilter::Death,
        ChronicleFilter::Plague,
        ChronicleFilter::Migration,
        ChronicleFilter::War,
        ChronicleFilter::Abandon,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ChronicleFilter::All => "ALL",
            ChronicleFilter::Death => "DEATH",
            ChronicleFilter::Plague => "PLAGUE",
            ChronicleFilter::Migration => "MIGRATION",
            ChronicleFilter::War => "WAR",
            ChronicleFilter::Abandon => "ABANDON",
        }
    }

    pub fn matches(self, kind: ChronicleKind) -> bool {
        match self {
            ChronicleFilter::All => true,
            ChronicleFilter::Death => kind == ChronicleKind::MassDeath,
            ChronicleFilter::Plague => kind == ChronicleKind::Plague,
            ChronicleFilter::Migration => kind == ChronicleKind::Migration,
            ChronicleFilter::War => kind == ChronicleKind::War,
            ChronicleFilter::Abandon => kind == ChronicleKind::Abandonment,
        }
    }
}

impl Default for ChronicleFilter {
    fn default() -> Self {
        ChronicleFilter::All
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChronicleEntry {
    pub year: f64,
    pub kind: ChronicleKind,
    /// Settlement, region or map site the record belongs to.
    pub place: String,
    /// People killed, displaced, infected or otherwise affected. Zero means
    /// the source did not state a number (rendered as no count badge).
    pub count: u32,
    /// Why it happened, in a few words.
    pub cause: String,
    /// The one-line readable record.
    pub text: String,
}

// ---------------------------------------------------------------------------
// Pure helpers (unit tested)
// ---------------------------------------------------------------------------

/// Classify a log line or public-event description into a loss category.
///
/// Returns `None` for ordinary civic life so the panel stays a chronicle of
/// loss rather than a second event feed. Order matters: a famine line that
/// also says people fled is a famine, not a migration.
pub fn classify(text: &str) -> Option<ChronicleKind> {
    let t = text.to_ascii_lowercase();

    const PLAGUE: &[&str] = &[
        "plague",
        "pathogen",
        "outbreak",
        "epidemic",
        "pandemic",
        "strain",
        "infection",
        "infected",
        "lab leak",
        "disease",
        "cholera",
        "smallpox",
        "fever",
    ];
    const FAMINE: &[&str] = &[
        "famine",
        "starvation",
        "starved",
        "starving",
        "crop failure",
        "harvest failed",
        "drought",
        "hunger",
        "granary empty",
    ];
    const MIGRATION: &[&str] = &[
        "migrat",
        "refugee",
        "displaced",
        "displacement",
        "fled",
        "flee",
        "exodus",
        "emigrat",
        "relocat",
        "left their homes",
        "driven out",
    ];
    const ABANDON: &[&str] = &[
        "village abandoned",
        "settlement abandoned",
        "abandoned village",
        "abandoned settlement",
        "abandoned home",
        "deserted",
        "emptied",
        "no survivors",
        "ruins",
        "ruined",
        "razed",
        "burned to the ground",
        "destroyed village",
        "settlement destroyed",
    ];
    const WAR: &[&str] = &[
        "declared war",
        "war on",
        "war between",
        "at war",
        "battle",
        "siege",
        "occupation",
        "occupied",
        "invasion",
        "invaded",
        "nuclear strike",
        "raid",
        "ceasefire",
        "turned back: war",
    ];
    const DEATH: &[&str] = &[
        "massacre",
        "killed",
        "died",
        "dead",
        "deaths",
        "casualt",
        "perished",
        "slain",
        "bodies",
        "toll",
    ];

    let has = |needles: &[&str]| needles.iter().any(|n| t.contains(n));

    if has(PLAGUE) {
        return Some(ChronicleKind::Plague);
    }
    if has(FAMINE) {
        return Some(ChronicleKind::Famine);
    }
    if has(MIGRATION) {
        return Some(ChronicleKind::Migration);
    }
    if has(ABANDON) {
        return Some(ChronicleKind::Abandonment);
    }
    if has(WAR) {
        return Some(ChronicleKind::War);
    }
    if has(DEATH) {
        return Some(ChronicleKind::MassDeath);
    }
    None
}

/// Extract the year from the shared `[Yr 12.3] message` log prefix.
pub fn parse_year(text: &str) -> Option<f64> {
    let start = text.find("Yr ")? + 3;
    let rest = &text[start..];
    let end = rest.find(']')?;
    rest[..end].trim().parse::<f64>().ok()
}

/// Remove a `[Yr x]` prefix so cards do not repeat the year twice.
pub fn strip_year_prefix(text: &str) -> &str {
    if text.starts_with('[') {
        if let Some(end) = text.find(']') {
            return text[end + 1..].trim_start();
        }
    }
    text
}

/// First number attached to a casualty/displacement word. This avoids reading
/// a map coordinate such as `(320, 410)` as a death toll.
pub fn casualty_count(text: &str) -> u32 {
    const KEYS: &[&str] = &[
        "killed",
        "died",
        "dead",
        "deaths",
        "casualties",
        "casualty",
        "perished",
        "slain",
        "fled",
        "displaced",
        "refugees",
        "infected",
        "exposed",
        "injured",
    ];
    let tokens: Vec<String> = text
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_ascii_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    for pair in tokens.windows(2) {
        let value = pair[0].trim_matches(|c: char| !c.is_ascii_digit());
        if value.is_empty() {
            continue;
        }
        if KEYS.iter().any(|k| pair[1].starts_with(k)) {
            if let Ok(n) = value.parse::<u32>() {
                return n;
            }
        }
    }
    0
}

/// Best-effort place label: a known settlement name, then a coordinate pair,
/// then a neutral region label. Never panics on odd log text.
pub fn extract_place(text: &str, tribe_names: &[String], fallback: &str) -> String {
    // Longest name first so "New Kaelia" wins over "Kaelia".
    let mut best: Option<&String> = None;
    for name in tribe_names {
        if name.len() >= 3 && text.contains(name.as_str()) {
            if best.map(|b| name.len() > b.len()).unwrap_or(true) {
                best = Some(name);
            }
        }
    }
    if let Some(name) = best {
        return name.clone();
    }
    if let (Some(open), Some(close)) = (text.find('('), text.find(')')) {
        if close > open {
            let inner = &text[open + 1..close];
            let mut parts = inner.split(',');
            if let (Some(x), Some(y), None) = (parts.next(), parts.next(), parts.next()) {
                let numeric = |s: &str| {
                    let s = s.trim();
                    !s.is_empty()
                        && s.chars()
                            .all(|c| c.is_ascii_digit() || c == '-' || c == '.')
                };
                if numeric(x) && numeric(y) {
                    return format!("Near {},{}", x.trim(), y.trim());
                }
            }
        }
    }
    fallback.to_string()
}

/// Stable newest-first ordering. Equal years keep source order so the caller's
/// curation (structured records before prose echoes) is preserved.
pub fn sort_newest_first(entries: &mut [ChronicleEntry]) {
    entries.sort_by(|a, b| {
        b.year
            .partial_cmp(&a.year)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
}

/// Apply a filter chip plus a free-text settlement/cause/keyword search.
pub fn apply_filters<'a>(
    entries: &'a [ChronicleEntry],
    filter: ChronicleFilter,
    query: &str,
) -> Vec<&'a ChronicleEntry> {
    let needle = query.trim().to_ascii_lowercase();
    entries
        .iter()
        .filter(|e| filter.matches(e.kind))
        .filter(|e| {
            needle.is_empty()
                || e.place.to_ascii_lowercase().contains(&needle)
                || e.cause.to_ascii_lowercase().contains(&needle)
                || e.text.to_ascii_lowercase().contains(&needle)
        })
        .collect()
}

/// Enforce the row budget after sorting. Newest rows survive.
pub fn bounded(mut entries: Vec<ChronicleEntry>) -> Vec<ChronicleEntry> {
    entries.truncate(MAX_ROWS);
    entries
}

/// Collapse prose echoes of structured records. Two rows with the same year,
/// kind, place and count are the same historical event.
pub fn dedup(entries: &mut Vec<ChronicleEntry>) {
    let mut seen: HashSet<String> = HashSet::new();
    entries.retain(|e| {
        let key = format!(
            "{}|{:?}|{}|{}",
            (e.year * 10.0).round() as i64,
            e.kind,
            e.place,
            e.count
        );
        seen.insert(key)
    });
}

// ---------------------------------------------------------------------------
// Collection from real simulation state
// ---------------------------------------------------------------------------

fn push_log_line(
    out: &mut Vec<ChronicleEntry>,
    year: f64,
    raw: &str,
    tribe_names: &[String],
    source: &str,
) {
    let text = strip_year_prefix(raw);
    let Some(kind) = classify(text) else {
        return;
    };
    out.push(ChronicleEntry {
        year,
        kind,
        place: extract_place(text, tribe_names, "Uncharted lands"),
        count: casualty_count(text),
        cause: if source.is_empty() {
            kind.reason().to_string()
        } else {
            format!("{} · {}", kind.reason(), source)
        },
        text: text.to_string(),
    });
}

/// Build the complete chronicle from the live simulation snapshot.
pub fn collect(sim: &Simulation) -> Vec<ChronicleEntry> {
    let tribe_names: Vec<String> = sim
        .civ
        .tribes
        .iter()
        .map(|t| t.name.clone())
        .collect();
    let mut out: Vec<ChronicleEntry> = Vec::new();

    for line in &sim.civ.civ_log {
        let year = parse_year(line).unwrap_or(0.0);
        push_log_line(&mut out, year, line, &tribe_names, "civic record");
    }
    for line in &sim.civ.event_log {
        let year = parse_year(line).unwrap_or(0.0);
        push_log_line(&mut out, year, line, &tribe_names, "civic record");
    }
    for line in &sim.civ.trade_log {
        let year = parse_year(line).unwrap_or(0.0);
        push_log_line(&mut out, year, line, &tribe_names, "trade record");
    }
    for line in &sim.conflict.event_log {
        let year = parse_year(line).unwrap_or(0.0);
        push_log_line(&mut out, year, line, &tribe_names, "conflict record");
    }
    for ev in &sim.hazards.event_log {
        push_log_line(
            &mut out,
            ev.year,
            &ev.message,
            &tribe_names,
            "hazard record",
        );
    }
    for ev in &sim.weather.event_log {
        push_log_line(
            &mut out,
            ev.year,
            &ev.message,
            &tribe_names,
            "weather record",
        );
    }

    // Public life is normally births, speeches and festivals. It only enters
    // the chronicle when a description explicitly records loss; this keeps the
    // signal available for richer events without mislabelling celebrations.
    for ev in &sim.civ.public_events {
        let Some(kind) = classify(&ev.description) else {
            continue;
        };
        let place = sim
            .civ
            .tribes
            .iter()
            .find(|t| t.id == ev.tribe_id)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| "Uncharted lands".to_string());
        out.push(ChronicleEntry {
            year: ev.year,
            kind,
            place,
            count: ev.attendees as u32,
            cause: kind.reason().to_string(),
            text: ev.description.clone(),
        });
    }

    // Structured mass-casualty memory outranks prose echoes; dedup keeps one.
    for m in &sim.beings.injury.massacres {
        let place = m
            .victim
            .and_then(|id| sim.civ.tribes.iter().find(|t| t.id == id))
            .map(|t| t.name.clone())
            .unwrap_or_else(|| format!("Site {:.0},{:.0}", m.x, m.y));
        out.push(ChronicleEntry {
            year: m.year,
            kind: ChronicleKind::MassDeath,
            place,
            count: m.deaths,
            cause: m.kind.name().to_string(),
            text: m.summary(),
        });
    }

    let year = sim.years();

    // Live outbreak pressure: active cases are a real current consequence of a
    // pathogen, so surface it even when no new log line was written this tick.
    for strain in &sim.hazards.strains {
        if strain.active_cases == 0 {
            continue;
        }
        out.push(ChronicleEntry {
            year,
            kind: ChronicleKind::Plague,
            place: "Settlements & trade routes".to_string(),
            count: strain.active_cases as u32,
            cause: "active outbreak".to_string(),
            text: format!(
                "{} is still circulating: {} active cases, {} recorded in total.",
                strain.name, strain.active_cases, strain.total_cases
            ),
        });
    }

    // Active wars explain why a place keeps shrinking even between battles.
    for war in sim.conflict.wars.iter().filter(|w| w.active) {
        let attacker = sim
            .civ
            .tribes
            .iter()
            .find(|t| t.id == war.attacker)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| format!("#{}", war.attacker));
        let defender = sim
            .civ
            .tribes
            .iter()
            .find(|t| t.id == war.defender)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| format!("#{}", war.defender));
        let deaths = war.deaths_attacker + war.deaths_defender;
        out.push(ChronicleEntry {
            year: war.started_year,
            kind: ChronicleKind::War,
            place: defender.clone(),
            count: deaths.min(u32::MAX as u64) as u32,
            cause: war.cause.name().to_string(),
            text: format!(
                "{} is at war with {} — {} battles, {} dead so far.",
                attacker, defender, war.battles, deaths
            ),
        });
    }

    // Per-settlement hunger, using the same food-need formula as conflict.
    for t in &sim.civ.tribes {
        if t.member_count == 0 {
            out.push(ChronicleEntry {
                year,
                kind: ChronicleKind::Abandonment,
                place: t.name.clone(),
                count: 0,
                cause: "no citizens remain".to_string(),
                text: format!(
                    "{} stands empty. Its last residents are gone; buildings and fields remain as remnants.",
                    t.name
                ),
            });
            continue;
        }
        let need = t.member_count as f32 * 2.5 + 6.0;
        let ratio = (t.food_stock / need).clamp(0.0, 1.0);
        let at_war = sim.conflict.is_tribe_at_war(t.id);
        let broken_sites = sim
            .conflict
            .sites
            .iter()
            .any(|s| s.owner == t.id && !s.operational());
        if ratio < 0.12 && (at_war || broken_sites) {
            out.push(ChronicleEntry {
                year,
                kind: ChronicleKind::Famine,
                place: t.name.clone(),
                count: 0,
                cause: "food stores exhausted".to_string(),
                text: format!(
                    "{} has {:.0} food for a population of {} — famine pressure is {:.0}%.",
                    t.name,
                    t.food_stock,
                    t.member_count,
                    sim.conflict.last_famine_pressure * 100.0
                ),
            });
        }
    }

    dedup(&mut out);
    sort_newest_first(&mut out);
    bounded(out)
}

// ---------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------

fn count_label(kind: ChronicleKind, count: u32) -> Option<&'static str> {
    if count == 0 {
        return None;
    }
    Some(match kind {
        ChronicleKind::MassDeath | ChronicleKind::War => "dead",
        ChronicleKind::Plague => "active cases",
        ChronicleKind::Famine => "hunger deaths",
        ChronicleKind::Migration => "displaced",
        ChronicleKind::Abandonment => "remaining",
    })
}

fn explanation(ui: &mut Ui) {
    egui::Frame::NONE
        .fill(theme::BG_INSET)
        .stroke(egui::Stroke::new(1.0, theme::STROKE_DIM))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(9, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new("WHY A SETTLEMENT VANISHES")
                    .font(theme::pixel_soft_font(8.2))
                    .color(theme::TEXT_DIM),
            );
            ui.add_space(2.0);
            for line in [
                "War — raids, sieges and occupations kill residents or drive them out.",
                "Plague — outbreaks spread through crowded homes and trade routes.",
                "Famine — lost fields and empty granaries cannot feed the population.",
                "Abandonment — with no citizens left, buildings and fields become remnants.",
            ] {
                ui.add(
                    egui::Label::new(RichText::new(format!("• {line}")).size(10.2).color(theme::TEXT_FAINT))
                        .wrap(),
                );
            }
        });
}

fn draw_card(ui: &mut Ui, e: &ChronicleEntry) {
    let accent = e.kind.color();
    egui::Frame::NONE
        .fill(theme::BG_CARD)
        .stroke(egui::Stroke::new(1.0, accent.gamma_multiply(0.34)))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(9, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                theme::badge(ui, &format!("YR {:.1}", e.year), theme::TEXT_DIM);
                theme::badge(ui, e.kind.label(), accent);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some(unit) = count_label(e.kind, e.count) {
                        theme::badge(ui, &format!("{} {}", e.count, unit), accent);
                    }
                });
            });
            ui.add_space(2.0);
            ui.add(
                egui::Label::new(RichText::new(&e.text).size(10.8).color(theme::TEXT)).wrap(),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("◎ {}", e.place))
                        .size(9.6)
                        .color(theme::CYAN),
                );
                ui.label(
                    RichText::new(format!("· {}", e.cause))
                        .size(9.6)
                        .color(theme::TEXT_FAINT),
                );
            });
        });
}

/// Render the CHRONICLE inspector tab.
pub fn show(
    ui: &mut Ui,
    sim: &Simulation,
    filter: &mut ChronicleFilter,
    query: &mut String,
    show_remnants: &mut bool,
) {
    theme::content_heading_accent(ui, "Chronicle of Loss", theme::VIOLET);
    explanation(ui);
    ui.add_space(4.0);

    ui.horizontal(|ui| {
        let width = (ui.available_width() - 62.0).max(90.0);
        ui.add(
            egui::TextEdit::singleline(query)
                .hint_text("Filter settlement, cause or keyword…")
                .desired_width(width),
        );
        if theme::action_button(ui, "CLEAR", theme::TEXT_DIM).clicked() {
            query.clear();
            *filter = ChronicleFilter::All;
        }
    });

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        for chip in ChronicleFilter::ALL {
            if theme::tab(ui, *filter == chip, chip.label()).clicked() {
                *filter = chip;
            }
        }
    });

    ui.horizontal(|ui| {
        ui.checkbox(show_remnants, "Show remnants on map");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new("NEWEST FIRST")
                    .font(theme::pixel_soft_font(7.6))
                    .color(theme::TEXT_FAINT),
            );
        });
    });
    theme::hairline(ui);

    let entries = collect(sim);
    let visible = apply_filters(&entries, *filter, query);
    theme::stat_row(
        ui,
        "Records shown",
        &format!("{} / {}", visible.len(), entries.len()),
        theme::VIOLET,
    );

    if entries.is_empty() {
        theme::empty_state(
            ui,
            "▤",
            "NO LOSSES RECORDED",
            "No migration, plague, famine, war or abandonment has entered the record yet. This chronicle fills from real civic, conflict, hazard and massacre history as the timeline advances.",
        );
        return;
    }
    if visible.is_empty() {
        theme::empty_state(
            ui,
            "⌕",
            "NO MATCHING RECORDS",
            "Nothing in the chronicle matches this filter. Try ALL, clear the search, or wait for the settlement to appear in a later event.",
        );
        return;
    }

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for e in visible {
                draw_card(ui, e);
                ui.add_space(4.0);
            }
        });
}

/// REMNANTS map overlay pass.
///
/// This is deliberately a thin, data-driven marker pass: remembered massacre
/// sites and destroyed strategic sites. It is the hook where future ruin,
/// grave and migrant rendering belongs; the toggle and call site already
/// exist, so richer drawing can be dropped in without UI changes.
pub fn draw_remnant_markers(
    painter: &egui::Painter,
    sim: &Simulation,
    map_rect: egui::Rect,
    zoom: f32,
) {
    for m in sim.beings.injury.massacres.iter().rev().take(48) {
        let pos = egui::Pos2::new(map_rect.left() + m.x * zoom, map_rect.top() + m.y * zoom);
        if !map_rect.expand(24.0).contains(pos) {
            continue;
        }
        let c = theme::RED.gamma_multiply(0.8);
        painter.circle_stroke(pos, 4.5, egui::Stroke::new(1.0, c));
        let r = 3.0;
        painter.line_segment(
            [pos + egui::vec2(-r, -r), pos + egui::vec2(r, r)],
            egui::Stroke::new(1.4, c),
        );
        painter.line_segment(
            [pos + egui::vec2(-r, r), pos + egui::vec2(r, -r)],
            egui::Stroke::new(1.4, c),
        );
    }

    for site in sim.conflict.sites.iter().filter(|s| s.destroyed) {
        let pos = egui::Pos2::new(
            map_rect.left() + site.x * zoom,
            map_rect.top() + site.y * zoom,
        );
        if !map_rect.expand(24.0).contains(pos) {
            continue;
        }
        let c = theme::AMBER.gamma_multiply(0.7);
        painter.rect_stroke(
            egui::Rect::from_center_size(pos, egui::Vec2::splat(6.0)),
            0.0,
            egui::Stroke::new(1.2, c),
            egui::StrokeKind::Middle,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(year: f64, kind: ChronicleKind, place: &str) -> ChronicleEntry {
        ChronicleEntry {
            year,
            kind,
            place: place.to_string(),
            count: 3,
            cause: kind.reason().to_string(),
            text: format!("{place} lost people"),
        }
    }

    #[test]
    fn classifies_loss_events_from_log_text() {
        assert_eq!(
            classify("[Yr 12.0] Famine in Kaelia: 8 died, 4 fled"),
            Some(ChronicleKind::Famine)
        );
        assert_eq!(
            classify("[Yr 8.1] Pathogen 'Red Pox' emerged!"),
            Some(ChronicleKind::Plague)
        );
        assert_eq!(
            classify("Massacre near Kaelia: 20 killed and 3 injured"),
            Some(ChronicleKind::MassDeath)
        );
        assert_eq!(
            classify("Flood survivors displaced from the low fields"),
            Some(ChronicleKind::Migration)
        );
        assert_eq!(
            classify("Kaelia declared war on Veyra (border dispute)"),
            Some(ChronicleKind::War)
        );
        assert_eq!(
            classify("Village 'Kaelia' abandoned; only ruins remain"),
            Some(ChronicleKind::Abandonment)
        );
    }

    #[test]
    fn ignores_everyday_civic_life_and_alliance_wording() {
        assert_eq!(classify("Village 'Kaelia' founded"), None);
        assert_eq!(classify("Kaelia holds a festival — 30 attendees"), None);
        assert_eq!(classify("Kaelia abandoned its alliance with Veyra"), None);
        assert_eq!(classify("A child is welcomed in Kaelia"), None);
    }

    #[test]
    fn parses_year_and_casualty_count_without_reading_coordinates() {
        assert_eq!(parse_year("[Yr 12.5] Famine"), Some(12.5));
        assert_eq!(parse_year("no timestamp"), None);
        assert_eq!(
            strip_year_prefix("[Yr 12.5] Famine in Kaelia"),
            "Famine in Kaelia"
        );
        assert_eq!(casualty_count("Massacre near Kaelia: 20 killed, 4 injured"), 20);
        assert_eq!(casualty_count("Drought reported near (320, 410)"), 0);
        assert_eq!(casualty_count("12 displaced from the coast"), 12);
    }

    #[test]
    fn newest_entries_come_first() {
        let mut rows = vec![
            entry(1.0, ChronicleKind::Famine, "A"),
            entry(3.0, ChronicleKind::War, "B"),
            entry(2.0, ChronicleKind::Plague, "C"),
        ];
        sort_newest_first(&mut rows);
        let years: Vec<f64> = rows.iter().map(|e| e.year).collect();
        assert_eq!(years, vec![3.0, 2.0, 1.0]);
    }

    #[test]
    fn filter_chips_and_search_narrow_the_list() {
        let rows = vec![
            entry(4.0, ChronicleKind::MassDeath, "Kaelia"),
            entry(3.0, ChronicleKind::Plague, "Veyra"),
            entry(2.0, ChronicleKind::Migration, "Kaelia"),
            entry(1.0, ChronicleKind::Abandonment, "Solara"),
        ];
        let deaths = apply_filters(&rows, ChronicleFilter::Death, "");
        assert_eq!(deaths.len(), 1);
        assert_eq!(deaths[0].place, "Kaelia");

        let kaelia = apply_filters(&rows, ChronicleFilter::All, "kaelia");
        assert_eq!(kaelia.len(), 2);

        let plague_in_kaelia = apply_filters(&rows, ChronicleFilter::Plague, "kaelia");
        assert!(plague_in_kaelia.is_empty());

        let all = apply_filters(&rows, ChronicleFilter::All, "");
        assert_eq!(all.len(), rows.len());
    }

    #[test]
    fn row_budget_is_bounded_and_keeps_newest() {
        let mut rows: Vec<ChronicleEntry> = (0..(MAX_ROWS + 20))
            .map(|i| {
                entry(
                    i as f64,
                    ChronicleKind::MassDeath,
                    &format!("Site {i}"),
                )
            })
            .collect();
        sort_newest_first(&mut rows);
        let rows = bounded(rows);
        assert_eq!(rows.len(), MAX_ROWS);
        assert_eq!(rows.first().map(|e| e.year), Some((MAX_ROWS + 19) as f64));
        assert_eq!(rows.last().map(|e| e.year), Some(20.0));
    }

    #[test]
    fn place_extraction_prefers_longest_known_settlement() {
        let names = vec!["Kaelia".to_string(), "New Kaelia".to_string()];
        assert_eq!(
            extract_place("New Kaelia lost 4 people", &names, "wilds"),
            "New Kaelia"
        );
        assert_eq!(
            extract_place("a drought near (41, 88)", &names, "wilds"),
            "Near 41,88"
        );
        assert_eq!(extract_place("unknown place", &names, "wilds"), "wilds");
    }
}
