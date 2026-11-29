//! In-game RESEARCH view for the headless lab.
//!
//! The panel is deliberately split into two halves:
//!
//! * a pure, testable state machine ([`LabRunState`]) plus summary parsing
//!   helpers that only touch `std` (filesystem, JSON through `serde_json`);
//! * a thin egui layer that renders cards and polls a worker channel.
//!
//! Experiments always run on a background [`std::thread`]. The render thread
//! never calls into [`crate::lab_experiments::run_named`]; it only polls with
//! `try_recv`, so a slow run cannot freeze the game.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant, SystemTime};

use eframe::egui::{self, RichText};

use crate::lab_experiments::SweepReport;
use crate::sim::gpu::GpuInfo;

use super::theme;

/// Directory scanned for `lab_out/<name>/summary.json`.
pub const LAB_DIR: &str = "lab_out";
/// Name of the preset exposed by the in-game button.
pub const TINY_PRESET: &str = "tiny";
/// How often the latest-summary scan may touch the filesystem.
const SUMMARY_REFRESH: Duration = Duration::from_secs(2);

/// Aggregate numbers for one variant, parsed from `summary.json` or built
/// directly from a completed sweep.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VariantSnapshot {
    pub name: String,
    pub runs: usize,
    pub mean_final_population: f32,
    pub std_final_population: f32,
    pub learning_delta: f32,
    pub extinction_rate: f32,
}

/// Everything the UI needs from a sweep without holding the full report.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LabOutcome {
    pub name: String,
    pub output: String,
    pub runs: usize,
    pub variants: Vec<VariantSnapshot>,
    pub mean_final_population: f32,
    pub learning_delta: f32,
    pub extinctions: usize,
    pub summary_path: PathBuf,
    pub report_md: PathBuf,
    pub report_html: PathBuf,
}

impl LabOutcome {
    /// Compresses a [`SweepReport`] into the display fields. All numbers are
    /// means over the individual runs, so the card matches the report table.
    pub fn from_sweep(report: &SweepReport) -> Self {
        let runs = report.runs.len();
        let mean_final_population = if runs == 0 {
            0.0
        } else {
            report
                .runs
                .iter()
                .map(|run| run.final_population as f64)
                .sum::<f64>() as f32
                / runs as f32
        };
        let learning_delta = if report.variant_summaries.is_empty() {
            0.0
        } else {
            report
                .variant_summaries
                .iter()
                .map(|summary| summary.learning_delta())
                .sum::<f32>()
                / report.variant_summaries.len() as f32
        };
        let variants = report
            .variant_summaries
            .iter()
            .map(|summary| VariantSnapshot {
                name: summary.variant.clone(),
                runs: summary.runs(),
                mean_final_population: summary.mean_final_population(),
                std_final_population: summary.std_final_population(),
                learning_delta: summary.learning_delta(),
                extinction_rate: summary.extinction_rate(),
            })
            .collect();
        let output = PathBuf::from(&report.output);
        let summary_path = PathBuf::from(&report.summary_path);
        let report_md = PathBuf::from(&report.report_path);
        let report_html = output.join("report.html");
        Self {
            name: report.name.clone(),
            output: report.output.clone(),
            runs,
            variants,
            mean_final_population,
            learning_delta,
            extinctions: report.extinctions,
            summary_path,
            report_md,
            report_html,
        }
    }
}

/// Latest `lab_out/*/summary.json`, parsed without touching the lab modules.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SummarySnapshot {
    pub name: String,
    pub summary_path: PathBuf,
    pub report_md: PathBuf,
    pub report_html: PathBuf,
    pub runs: usize,
    pub variants: Vec<VariantSnapshot>,
    pub ticks: u32,
    pub agents: u32,
    pub mean_final_population: f32,
    pub learning_delta: f32,
    pub extinctions: usize,
    pub ranking: Vec<String>,
}

impl SummarySnapshot {
    /// One-line form used by the inspector.
    pub fn headline(&self) -> String {
        format!(
            "{} | {} variants | pop {} | delta {} | ext {}",
            self.name,
            self.variants.len(),
            format_metric(self.mean_final_population),
            format_delta(self.learning_delta),
            self.extinctions
        )
    }
}

/// Idle -> Running -> Done/Error. Running cannot be restarted until the
/// worker either delivers a result or disconnects.
#[derive(Clone, Debug, PartialEq)]
pub enum LabRunState {
    Idle,
    Running { started: Instant },
    Done { outcome: LabOutcome, elapsed: Duration },
    Error { message: String, elapsed: Duration },
}

impl Default for LabRunState {
    fn default() -> Self {
        Self::Idle
    }
}

impl LabRunState {
    pub fn is_running(&self) -> bool {
        matches!(self, Self::Running { .. })
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Idle => "IDLE",
            Self::Running { .. } => "RUNNING",
            Self::Done { .. } => "DONE",
            Self::Error { .. } => "ERROR",
        }
    }

    pub fn elapsed(&self) -> Option<Duration> {
        match self {
            Self::Idle => None,
            Self::Running { started } => Some(started.elapsed()),
            Self::Done { elapsed, .. } | Self::Error { elapsed, .. } => Some(*elapsed),
        }
    }

    /// Starts a run. Returns `false` when a worker is already in flight.
    pub fn begin(&mut self, now: Instant) -> bool {
        if self.is_running() {
            return false;
        }
        *self = Self::Running { started: now };
        true
    }

    /// Accepts a worker result. Stale results (for example after a reset) are
    /// ignored so a late message cannot overwrite a newer state.
    pub fn finish(&mut self, result: Result<LabOutcome, String>, now: Instant) -> bool {
        let started = match self {
            Self::Running { started } => *started,
            _ => return false,
        };
        let elapsed = now.saturating_duration_since(started);
        *self = match result {
            Ok(outcome) => Self::Done { outcome, elapsed },
            Err(message) => Self::Error { message, elapsed },
        };
        true
    }

}

/// Pure path resolution so tests do not depend on the process working
/// directory. `GENESIS_LAB_OUT` overrides the default `./lab_out`.
pub fn resolve_lab_root_from(cwd: Option<PathBuf>, env: Option<String>) -> PathBuf {
    if let Some(value) = env {
        if !value.trim().is_empty() {
            return PathBuf::from(value);
        }
    }
    cwd.unwrap_or_else(|| PathBuf::from(".")).join(LAB_DIR)
}

pub fn resolve_lab_root() -> PathBuf {
    resolve_lab_root_from(
        std::env::current_dir().ok(),
        std::env::var("GENESIS_LAB_OUT").ok(),
    )
}

/// `.../<experiment>/summary.json` -> `.../<experiment>/report.html`.
pub fn resolve_report_html(summary_path: &Path) -> PathBuf {
    summary_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("report.html")
}

pub fn resolve_report_md(summary_path: &Path) -> PathBuf {
    summary_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("report.md")
}

/// `file:///C:/...` or `file:///home/...`.
pub fn file_url(path: &Path) -> String {
    let text = path.display().to_string().replace('\\', "/");
    if text.starts_with('/') {
        format!("file://{text}")
    } else {
        format!("file:///{text}")
    }
}

fn json_f32(value: &serde_json::Value, key: &str) -> f32 {
    value
        .get(key)
        .and_then(serde_json::Value::as_f64)
        .filter(|number| number.is_finite())
        .unwrap_or(0.0) as f32
}

fn json_usize(value: &serde_json::Value, key: &str) -> usize {
    value
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0) as usize
}

fn parse_variant(value: &serde_json::Value) -> VariantSnapshot {
    let final_population = value.get("final_population");
    let mean = final_population
        .map(|stats| json_f32(stats, "mean"))
        .unwrap_or_else(|| json_f32(value, "mean_final_population"));
    let std = final_population
        .map(|stats| json_f32(stats, "std"))
        .unwrap_or_else(|| json_f32(value, "std_final_population"));
    VariantSnapshot {
        name: value
            .get("variant")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("variant")
            .to_string(),
        runs: json_usize(value, "runs"),
        mean_final_population: mean,
        std_final_population: std,
        learning_delta: json_f32(value, "learning_delta"),
        extinction_rate: json_f32(value, "extinction_rate"),
    }
}

/// Parses the documented `summary.json` shape. Missing optional keys default
/// to zero; malformed JSON or a non-object root is an error.
pub fn summary_from_json(path: &Path, json: &str) -> Result<SummarySnapshot, String> {
    let root: serde_json::Value =
        serde_json::from_str(json).map_err(|err| format!("invalid summary JSON: {err}"))?;
    if !root.is_object() {
        return Err("summary JSON root must be an object".to_string());
    }

    let variants: Vec<VariantSnapshot> = root
        .get("variants")
        .and_then(serde_json::Value::as_array)
        .map(|items| items.iter().map(parse_variant).collect())
        .unwrap_or_default();

    let runs = root
        .get("runs")
        .and_then(serde_json::Value::as_array)
        .map(Vec::len)
        .unwrap_or_else(|| variants.iter().map(|variant| variant.runs).sum());

    let mean_final_population = if !variants.is_empty() {
        variants
            .iter()
            .map(|variant| variant.mean_final_population)
            .sum::<f32>()
            / variants.len() as f32
    } else {
        root.get("runs")
            .and_then(serde_json::Value::as_array)
            .filter(|runs| !runs.is_empty())
            .map(|runs| {
                runs.iter()
                    .map(|run| json_f32(run, "final_population"))
                    .sum::<f32>()
                    / runs.len() as f32
            })
            .unwrap_or(0.0)
    };
    let learning_delta = if !variants.is_empty() {
        variants
            .iter()
            .map(|variant| variant.learning_delta)
            .sum::<f32>()
            / variants.len() as f32
    } else {
        root.get("runs")
            .and_then(serde_json::Value::as_array)
            .filter(|runs| !runs.is_empty())
            .map(|runs| {
                runs.iter()
                    .map(|run| json_f32(run, "learning_delta"))
                    .sum::<f32>()
                    / runs.len() as f32
            })
            .unwrap_or(0.0)
    };
    let ranking = root
        .get("ranking")
        .and_then(serde_json::Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let name = root
        .get("name")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            path.parent()
                .and_then(Path::file_name)
                .map(|name| name.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| "experiment".to_string());
    let extinctions = root
        .get("extinctions")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0) as usize;

    Ok(SummarySnapshot {
        name,
        summary_path: path.to_path_buf(),
        report_md: resolve_report_md(path),
        report_html: resolve_report_html(path),
        runs,
        variants,
        ticks: root
            .get("ticks")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as u32,
        agents: root
            .get("agents")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as u32,
        mean_final_population,
        learning_delta,
        extinctions,
        ranking,
    })
}

/// Reads one summary file with `std::fs`. Missing files are reported as an
/// error instead of silently producing an empty card.
pub fn load_summary(path: &Path) -> Result<SummarySnapshot, String> {
    let text = fs::read_to_string(path)
        .map_err(|err| format!("cannot read {}: {err}", path.display()))?;
    summary_from_json(path, &text)
}

/// Scans `root/*/summary.json` and returns the newest parseable one. The scan
/// is flat and bounded: only direct children are considered.
pub fn latest_summary(root: &Path) -> Option<SummarySnapshot> {
    let entries = fs::read_dir(root).ok()?;
    let mut candidates: Vec<(SystemTime, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path().join("summary.json");
        let Ok(metadata) = fs::metadata(&path) else {
            continue;
        };
        if !metadata.is_file() {
            continue;
        }
        let modified = metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        candidates.push((modified, path));
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0));
    candidates
        .into_iter()
        .find_map(|(_, path)| load_summary(&path).ok())
}

pub fn format_metric(value: f32) -> String {
    if value.is_finite() {
        format!("{value:.1}")
    } else {
        "n/a".to_string()
    }
}

pub fn format_delta(value: f32) -> String {
    if value.is_finite() {
        format!("{value:+.4}")
    } else {
        "n/a".to_string()
    }
}

pub fn format_percent(rate: f32) -> String {
    if rate.is_finite() {
        format!("{:.1}%", rate * 100.0)
    } else {
        "n/a".to_string()
    }
}

pub fn format_duration(elapsed: Duration) -> String {
    let seconds = elapsed.as_secs_f64();
    if seconds < 1.0 {
        format!("{:.0} ms", elapsed.as_millis())
    } else {
        format!("{seconds:.1} s")
    }
}

fn html_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Small self-contained HTML companion to `report.md`, so the in-game
/// `report.html` link always has a target after an in-game run.
pub fn render_html_report(report: &SweepReport) -> String {
    let mut html = String::with_capacity(1024 + report.variant_summaries.len() * 220);
    html.push_str("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">");
    html.push_str("<title>Genesis 2D lab - ");
    html.push_str(&html_escape(&report.name));
    html.push_str("</title><style>body{background:#0a0f1b;color:#e7effa;font-family:system-ui,sans-serif;margin:2rem;}");
    html.push_str("table{border-collapse:collapse;margin-top:1rem;}td,th{border:1px solid #344a6b;padding:.35rem .6rem;text-align:left;}");
    html.push_str("a{color:#76d6f8;}small{color:#9aaac2;}</style></head><body>");
    html.push_str(&format!(
        "<h1>Experiment: {}</h1><p>{} runs, {} seeds x {} variants, ticks={}, agents={}, world={}x{}.</p>",
        html_escape(&report.name),
        report.runs.len(),
        report.seeds.len(),
        report.variant_summaries.len(),
        report.ticks,
        report.agents,
        report.world.width,
        report.world.height,
    ));
    html.push_str("<table><tr><th>variant</th><th>runs</th><th>final population</th><th>learning delta</th><th>extinction rate</th></tr>");
    for summary in &report.variant_summaries {
        html.push_str(&format!(
            "<tr><td>{}</td><td>{}</td><td>{:.2} +/- {:.2}</td><td>{:+.4}</td><td>{:.1}%</td></tr>",
            html_escape(&summary.variant),
            summary.runs(),
            summary.mean_final_population(),
            summary.std_final_population(),
            summary.learning_delta(),
            summary.extinction_rate() * 100.0,
        ));
    }
    html.push_str("</table>");
    html.push_str(&format!(
        "<p>Overall extinctions: {}. Ranking: {}. </p>",
        report.extinctions,
        html_escape(&report.ranking.join(" > ")),
    ));
    if let Some(ab) = &report.ab {
        html.push_str(&format!("<p>A/B: {}</p>", html_escape(&ab.describe())));
    }
    html.push_str("<p><a href=\"summary.json\">summary.json</a> | <a href=\"report.md\">report.md</a></p>");
    html.push_str("<p><small>Generated by Genesis 2D in-game research view.</small></p></body></html>\n");
    html
}

pub fn write_html_report(report: &SweepReport, path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, render_html_report(report))
}

/// UI + worker channel. The state machine is shared with the tests; only this
/// struct owns OS handles.
pub struct LabView {
    root: PathBuf,
    state: LabRunState,
    rx: Option<Receiver<Result<LabOutcome, String>>>,
    latest: Option<SummarySnapshot>,
    latest_error: Option<String>,
    latest_checked: Option<Instant>,
    /// Live miniature world of the research core shown above the run cards.
    world: super::lab_world_view::LabWorldView,
    /// Five-card dashboard with real curves from bounded lab experiments.
    dashboard: super::lab_dashboard::LabDashboard,
}

impl Default for LabView {
    fn default() -> Self {
        Self::new()
    }
}

impl LabView {
    pub fn new() -> Self {
        Self {
            root: resolve_lab_root(),
            state: LabRunState::Idle,
            rx: None,
            latest: None,
            latest_error: None,
            latest_checked: None,
            world: super::lab_world_view::LabWorldView::new(),
            dashboard: super::lab_dashboard::LabDashboard::new(),
        }
    }

    /// Non-blocking channel poll. Called once per frame before drawing.
    pub fn poll(&mut self) {
        if !self.state.is_running() {
            return;
        }
        let Some(rx) = &self.rx else {
            self.finish(Err("lab worker channel missing".to_string()));
            return;
        };
        match rx.try_recv() {
            Ok(result) => {
                self.rx = None;
                self.finish(result);
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                self.rx = None;
                self.finish(Err("lab worker exited without a result".to_string()));
            }
        }
    }

    fn finish(&mut self, result: Result<LabOutcome, String>) {
        if self.state.finish(result, Instant::now()) {
            self.latest_checked = None;
            self.refresh_latest(true);
        }
    }

    /// Launches `run_named("tiny")` on a named worker thread. The returned
    /// receiver is bounded to one message; the render thread only polls.
    pub fn start_tiny(&mut self) {
        if !self.state.begin(Instant::now()) {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        let spawn = std::thread::Builder::new()
            .name("genesis-lab-tiny".to_string())
            .spawn(move || {
                let result = crate::lab_experiments::run_named(TINY_PRESET)
                    .map_err(|err| format!("lab run failed: {err}"))
                    .map(|report| {
                        let html_path = PathBuf::from(&report.output).join("report.html");
                        // A failed HTML write must not discard a good run; the
                        // card simply reports the missing file.
                        let _ = write_html_report(&report, &html_path);
                        LabOutcome::from_sweep(&report)
                    });
                let _ = tx.send(result);
            });
        if let Err(err) = spawn {
            self.rx = None;
            self.finish(Err(format!("could not spawn lab worker: {err}")));
        }
    }

    fn refresh_latest(&mut self, force: bool) {
        let now = Instant::now();
        if !force {
            if let Some(checked) = self.latest_checked {
                if now.saturating_duration_since(checked) < SUMMARY_REFRESH {
                    return;
                }
            }
        }
        self.latest_checked = Some(now);
        match latest_summary(&self.root) {
            Some(summary) => {
                self.latest = Some(summary);
                self.latest_error = None;
            }
            None => {
                self.latest = None;
                self.latest_error = Some(format!(
                    "No summary.json under {}",
                    self.root.display()
                ));
            }
        }
    }

    fn status_color(&self) -> egui::Color32 {
        match &self.state {
            LabRunState::Idle => theme::TEXT_FAINT,
            LabRunState::Running { .. } => theme::AMBER,
            LabRunState::Done { .. } => theme::GREEN,
            LabRunState::Error { .. } => theme::RED,
        }
    }

    fn draw_gpu_card(&self, ui: &mut egui::Ui, gpu: &GpuInfo) {
        theme::section_card(ui, "Compute route", theme::CYAN, |ui| {
            let route = if gpu.enabled {
                "GPU"
            } else if gpu.available {
                "CPU (GPU idle)"
            } else {
                "CPU"
            };
            theme::stat_row(ui, "Route", route, if gpu.enabled { theme::GREEN } else { theme::AMBER });
            theme::stat_row(
                ui,
                "Compiled with GPU",
                if gpu.feature_compiled { "yes" } else { "no" },
                theme::TEXT_DIM,
            );
            theme::stat_row(
                ui,
                "Adapter available",
                if gpu.available { "yes" } else { "no" },
                if gpu.available { theme::GREEN } else { theme::RED },
            );
            theme::stat_row(
                ui,
                "Adapter",
                gpu.adapter.as_deref().unwrap_or("none"),
                theme::TEXT,
            );
            theme::stat_row(
                ui,
                "Backend",
                gpu.backend.as_deref().unwrap_or("none"),
                theme::TEXT,
            );
            theme::stat_row(
                ui,
                "Device",
                gpu.device_type.as_deref().unwrap_or("none"),
                theme::TEXT,
            );
            theme::stat_row(
                ui,
                "Batch caps",
                &format!("{} queries / {} entries", gpu.max_queries, gpu.max_entries),
                theme::TEXT_DIM,
            );
            if let Some(reason) = &gpu.reason {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!("Fallback: {reason}"))
                        .size(theme::FONT_CAPTION)
                        .color(theme::AMBER),
                );
            }
        });
    }

    fn draw_availability_card(&self, ui: &mut egui::Ui) {
        let presets = crate::lab_experiments::PRESETS.join(", ");
        let root = self.root.display().to_string();
        let summary_count = fs::read_dir(&self.root)
            .ok()
            .map(|entries| {
                entries
                    .flatten()
                    .filter(|entry| entry.path().join("summary.json").is_file())
                    .count()
            })
            .unwrap_or(0);
        theme::section_card(ui, "Lab availability", theme::TEAL, |ui| {
            theme::stat_row(ui, "Headless lab", "available", theme::GREEN);
            theme::stat_row(ui, "Presets", &presets, theme::TEXT);
            theme::stat_row(
                ui,
                "GPU lab bridge",
                if cfg!(feature = "gpu") {
                    "compiled"
                } else {
                    "CPU only"
                },
                theme::TEXT_DIM,
            );
            theme::stat_row(
                ui,
                "Experiment folders",
                &summary_count.to_string(),
                theme::TEXT_DIM,
            );
            theme::stat_row(ui, "Output root", &root, theme::CYAN);
            ui.add_space(4.0);
            ui.label(
                RichText::new(
                    "Runs execute on a background thread; this view only polls for the result.",
                )
                .size(theme::FONT_CAPTION)
                .color(theme::TEXT_FAINT),
            );
        });
    }

    fn draw_variant_table(ui: &mut egui::Ui, variants: &[VariantSnapshot]) {
        if variants.is_empty() {
            return;
        }
        ui.add_space(6.0);
        egui::Grid::new("lab_variant_grid")
            .num_columns(5)
            .spacing([10.0, 3.0])
            .striped(false)
            .show(ui, |ui| {
                for header in ["VARIANT", "RUNS", "FINAL POP", "LEARNING", "EXTINCT"] {
                    ui.label(
                        RichText::new(header)
                            .font(theme::pixel_soft_font(6.8))
                            .color(theme::TEXT_FAINT),
                    );
                }
                ui.end_row();
                for variant in variants {
                    ui.label(RichText::new(&variant.name).size(theme::FONT_CAPTION).color(theme::TEXT));
                    ui.label(
                        RichText::new(variant.runs.to_string())
                            .size(theme::FONT_CAPTION)
                            .color(theme::TEXT_DIM),
                    );
                    ui.label(
                        RichText::new(format!(
                            "{} +/- {}",
                            format_metric(variant.mean_final_population),
                            format_metric(variant.std_final_population)
                        ))
                        .size(theme::FONT_CAPTION)
                        .color(theme::TEXT),
                    );
                    ui.label(
                        RichText::new(format_delta(variant.learning_delta))
                            .size(theme::FONT_CAPTION)
                            .color(theme::TEAL),
                    );
                    ui.label(
                        RichText::new(format_percent(variant.extinction_rate))
                            .size(theme::FONT_CAPTION)
                            .color(if variant.extinction_rate > 0.0 {
                                theme::RED
                            } else {
                                theme::GREEN
                            }),
                    );
                    ui.end_row();
                }
            });
    }

    fn draw_latest_card(&self, ui: &mut egui::Ui) {
        let Some(summary) = &self.latest else {
            theme::section_card(ui, "Latest experiment", theme::GOLD, |ui| {
                theme::empty_state_card(
                    ui,
                    "NO SUMMARY YET",
                    self.latest_error
                        .as_deref()
                        .unwrap_or("Run a tiny experiment to populate lab_out."),
                    |ui| {
                        ui.label(
                            RichText::new(format!("Expected at {}", self.root.display()))
                                .size(theme::FONT_CAPTION)
                                .color(theme::TEXT_FAINT),
                        );
                    },
                );
            });
            return;
        };
        theme::section_card(ui, "Latest experiment", theme::GOLD, |ui| {
            theme::stat_row(ui, "Experiment", &summary.name, theme::GOLD);
            theme::stat_row(
                ui,
                "Runs / variants",
                &format!("{} / {}", summary.runs, summary.variants.len()),
                theme::TEXT,
            );
            theme::stat_row(
                ui,
                "Final population",
                &format_metric(summary.mean_final_population),
                theme::TEXT,
            );
            theme::stat_row(
                ui,
                "Learning delta",
                &format_delta(summary.learning_delta),
                theme::TEAL,
            );
            theme::stat_row(
                ui,
                "Extinctions",
                &summary.extinctions.to_string(),
                if summary.extinctions > 0 {
                    theme::RED
                } else {
                    theme::GREEN
                },
            );
            theme::stat_row(
                ui,
                "Ticks / agents",
                &format!("{} / {}", summary.ticks, summary.agents),
                theme::TEXT_DIM,
            );
            if !summary.ranking.is_empty() {
                theme::stat_row(ui, "Ranking", &summary.ranking.join(" > "), theme::CYAN);
            }
            Self::draw_variant_table(ui, &summary.variants);
            ui.add_space(6.0);
            theme::hairline(ui);
            ui.add_space(6.0);
            if summary.report_html.is_file() {
                ui.hyperlink_to(
                    RichText::new("Open report.html").size(theme::FONT_BODY),
                    file_url(&summary.report_html),
                );
            } else {
                ui.label(
                    RichText::new(format!(
                        "report.html missing: {}",
                        summary.report_html.display()
                    ))
                    .size(theme::FONT_CAPTION)
                    .color(theme::TEXT_FAINT),
                );
            }
            if summary.report_md.is_file() {
                ui.hyperlink_to(
                    RichText::new("Open report.md").size(theme::FONT_BODY),
                    file_url(&summary.report_md),
                );
            }
            ui.hyperlink_to(
                RichText::new("Open summary.json").size(theme::FONT_BODY),
                file_url(&summary.summary_path),
            );
        });
    }

    fn draw_run_card(&mut self, ui: &mut egui::Ui, request_run: &mut bool) {
        let running = self.state.is_running();
        let state_label = self.state.label();
        let elapsed = self.state.elapsed();
        theme::section_card(ui, "Tiny experiment", theme::VIOLET, |ui| {
            ui.horizontal_wrapped(|ui| {
                theme::badge(ui, state_label, self.status_color());
                if let Some(elapsed) = elapsed {
                    ui.label(
                        RichText::new(format_duration(elapsed))
                            .font(egui::FontId::monospace(10.4))
                            .color(theme::TEXT_DIM),
                    );
                }
            });
            ui.add_space(4.0);
            ui.add_enabled_ui(!running, |ui| {
                if theme::action_button(
                    ui,
                    if running {
                        "Run tiny experiment (running)"
                    } else {
                        "Run tiny experiment"
                    },
                    theme::VIOLET,
                )
                .clicked()
                {
                    *request_run = true;
                }
            });
            ui.label(
                RichText::new("Preset: tiny (200 ticks, 10 agents, 3 variants, 2 seeds)")
                    .size(theme::FONT_CAPTION)
                    .color(theme::TEXT_FAINT),
            );
            match &self.state {
                LabRunState::Error { message, .. } => {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!("Error: {message}"))
                            .size(theme::FONT_CAPTION)
                            .color(theme::RED),
                    );
                }
                LabRunState::Done { outcome: done, .. } => {
                    ui.add_space(4.0);
                    theme::stat_row(
                        ui,
                        "Last run",
                        &format!(
                            "{} runs / {} variants / pop {} / delta {}",
                            done.runs,
                            done.variants.len(),
                            format_metric(done.mean_final_population),
                            format_delta(done.learning_delta)
                        ),
                        theme::TEXT_DIM,
                    );
                    theme::stat_row(
                        ui,
                        "Summary",
                        &done.summary_path.display().to_string(),
                        theme::CYAN,
                    );
                }
                _ => {}
            }
        });
    }

    /// Full central-panel research board.
    pub fn central(&mut self, ui: &mut egui::Ui, gpu: &GpuInfo) {
        self.poll();
        self.refresh_latest(false);
        let mut request_run = false;
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    theme::badge(ui, "RESEARCH", theme::GOLD);
                    ui.label(
                        RichText::new("HEADLESS LAB CONSOLE")
                            .font(theme::pixel_soft_font(7.0))
                            .color(theme::TEXT_FAINT),
                    );
                });
                ui.label(
                    RichText::new(
                        "Deterministic evolution experiments run off the render thread. \
                         Results are written to lab_out/<name>/.",
                    )
                    .size(theme::FONT_BODY)
                    .color(theme::TEXT_DIM),
                );
                ui.add_space(8.0);
                self.dashboard.ui(ui);
                ui.add_space(8.0);
                self.world.ui(ui);
                ui.add_space(8.0);
                self.draw_gpu_card(ui, gpu);
                ui.add_space(8.0);
                self.draw_availability_card(ui);
                ui.add_space(8.0);
                self.draw_latest_card(ui);
                ui.add_space(8.0);
                self.draw_run_card(ui, &mut request_run);
                ui.add_space(12.0);
            });
        if request_run {
            self.start_tiny();
        }
    }

    /// Compact version shown in the scientific inspector.
    pub fn inspector(&mut self, ui: &mut egui::Ui, gpu: &GpuInfo) {
        self.poll();
        self.refresh_latest(false);
        theme::content_heading_accent(ui, "Research Lab", theme::GOLD);
        ui.label(
            RichText::new(format!(
                "{} | GPU {} | {}",
                self.state.label(),
                if gpu.enabled { "route" } else { "CPU" },
                self.root.display()
            ))
            .size(theme::FONT_CAPTION)
            .color(theme::TEXT_DIM),
        );
        ui.add_space(6.0);
        let running = self.state.is_running();
        let mut request_run = false;
        ui.add_enabled_ui(!running, |ui| {
            if theme::action_button(
                ui,
                if running {
                    "Running tiny..."
                } else {
                    "Run tiny experiment"
                },
                theme::VIOLET,
            )
            .clicked()
            {
                request_run = true;
            }
        });
        if let Some(elapsed) = self.state.elapsed() {
            ui.label(
                RichText::new(format_duration(elapsed))
                    .font(egui::FontId::monospace(10.0))
                    .color(theme::TEXT_FAINT),
            );
        }
        match &self.state {
            LabRunState::Error { message, .. } => {
                ui.label(RichText::new(message).size(theme::FONT_CAPTION).color(theme::RED));
            }
            LabRunState::Done { outcome, .. } => {
                ui.label(
                    RichText::new(format!(
                        "{} runs | pop {} | delta {}",
                        outcome.runs,
                        format_metric(outcome.mean_final_population),
                        format_delta(outcome.learning_delta)
                    ))
                    .size(theme::FONT_CAPTION)
                    .color(theme::GREEN),
                );
            }
            _ => {}
        }
        ui.add_space(6.0);
        if let Some(summary) = &self.latest {
            ui.label(
                RichText::new(summary.headline())
                    .size(theme::FONT_CAPTION)
                    .color(theme::TEXT_DIM),
            );
            if summary.report_html.is_file() {
                ui.hyperlink_to(
                    RichText::new("report.html").size(theme::FONT_CAPTION),
                    file_url(&summary.report_html),
                );
            }
        } else {
            ui.label(
                RichText::new(
                    self.latest_error
                        .as_deref()
                        .unwrap_or("No experiment summary found."),
                )
                .size(theme::FONT_CAPTION)
                .color(theme::TEXT_FAINT),
            );
        }
        ui.add_space(6.0);
        ui.label(
            RichText::new("Experiments are CPU/GPU bundled with the binary; nothing is downloaded.")
                .size(theme::FONT_MICRO)
                .color(theme::TEXT_FAINT),
        );
        if request_run {
            self.start_tiny();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outcome(name: &str) -> LabOutcome {
        LabOutcome {
            name: name.to_string(),
            runs: 6,
            variants: vec![VariantSnapshot {
                name: "evolving".to_string(),
                runs: 2,
                mean_final_population: 12.5,
                std_final_population: 1.5,
                learning_delta: 0.0123,
                extinction_rate: 0.0,
            }],
            mean_final_population: 12.5,
            learning_delta: 0.0123,
            ..LabOutcome::default()
        }
    }

    fn temp_root(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "genesis_lab_view_{tag}_{}_{}",
            std::process::id(),
            nanos
        ))
    }

    const SAMPLE_SUMMARY: &str = r#"{
        "name": "tiny",
        "output": "lab_out/tiny",
        "ticks": 200,
        "agents": 10,
        "world": {"width": 24, "height": 24},
        "seeds": [1, 2],
        "extinctions": 1,
        "ranking": ["evolving", "no_evolution", "no_learning"],
        "ab": null,
        "variants": [
            {"variant": "evolving", "runs": 2, "final_population": {"n": 2, "mean": 12.5, "std": 1.5, "min": 11, "max": 14}, "learning_delta": 0.02, "extinction_rate": 0.0},
            {"variant": "no_learning", "runs": 2, "final_population": {"n": 2, "mean": 8.0, "std": 0.5, "min": 7, "max": 9}, "learning_delta": -0.01, "extinction_rate": 0.5}
        ],
        "runs": [{"seed": 1}, {"seed": 2}, {"seed": 1}, {"seed": 2}]
    }"#;

    #[test]
    fn state_machine_idle_running_done() {
        let start = Instant::now();
        let mut state = LabRunState::Idle;
        assert_eq!(state.label(), "IDLE");
        assert!(state.begin(start));
        assert_eq!(state.label(), "RUNNING");
        assert!(!state.begin(start), "a second start must be rejected");

        let finished = start + Duration::from_millis(1500);
        assert!(state.finish(Ok(outcome("tiny")), finished));
        assert_eq!(state.label(), "DONE");
        assert!(!state.is_running());
        match &state {
            LabRunState::Done { outcome, elapsed } => {
                assert_eq!(outcome.name, "tiny");
                assert_eq!(*elapsed, Duration::from_millis(1500));
            }
            other => panic!("expected Done, got {other:?}"),
        }
        // Done can start a fresh run.
        assert!(state.begin(finished));
        assert_eq!(state.label(), "RUNNING");
    }

    #[test]
    fn state_machine_reports_errors_and_ignores_stale_results() {
        let start = Instant::now();
        let mut state = LabRunState::Idle;
        assert!(!state.finish(Ok(outcome("late")), start), "idle ignores results");
        assert_eq!(state, LabRunState::Idle);

        state.begin(start);
        let end = start + Duration::from_millis(250);
        assert!(state.finish(Err("worker failed".to_string()), end));
        match &state {
            LabRunState::Error { message, elapsed } => {
                assert_eq!(message, "worker failed");
                assert_eq!(*elapsed, Duration::from_millis(250));
            }
            other => panic!("expected Error, got {other:?}"),
        }
        assert_eq!(state.label(), "ERROR");
    }

    #[test]
    fn summary_formatting_is_stable() {
        assert_eq!(format_metric(12.345), "12.3");
        assert_eq!(format_metric(f32::NAN), "n/a");
        assert_eq!(format_delta(0.01234), "+0.0123");
        assert_eq!(format_delta(-0.5), "-0.5000");
        assert_eq!(format_percent(0.333), "33.3%");
        assert_eq!(format_percent(f32::INFINITY), "n/a");
        assert_eq!(format_duration(Duration::from_millis(250)), "250 ms");
        assert_eq!(format_duration(Duration::from_millis(1500)), "1.5 s");
    }

    #[test]
    fn summary_json_parses_quick_metrics() {
        let path = Path::new("lab_out/tiny/summary.json");
        let summary = summary_from_json(path, SAMPLE_SUMMARY).expect("valid summary");
        assert_eq!(summary.name, "tiny");
        assert_eq!(summary.runs, 4);
        assert_eq!(summary.variants.len(), 2);
        assert_eq!(summary.ticks, 200);
        assert_eq!(summary.agents, 10);
        assert_eq!(summary.extinctions, 1);
        assert_eq!(summary.ranking, vec!["evolving", "no_evolution", "no_learning"]);
        // Mean across variants: (12.5 + 8.0) / 2.
        assert!((summary.mean_final_population - 10.25).abs() < 1e-4);
        assert!((summary.learning_delta - 0.005).abs() < 1e-4);
        assert_eq!(summary.variants[1].name, "no_learning");
        assert!((summary.variants[1].extinction_rate - 0.5).abs() < 1e-6);
        assert_eq!(summary.report_html, PathBuf::from("lab_out/tiny/report.html"));
        assert_eq!(summary.report_md, PathBuf::from("lab_out/tiny/report.md"));
    }

    #[test]
    fn summary_json_rejects_bad_documents() {
        let path = Path::new("summary.json");
        assert!(summary_from_json(path, "not json").is_err());
        assert!(summary_from_json(path, "[]").is_err());
        assert!(load_summary(path).is_err(), "missing files must be reported");
    }

    #[test]
    fn path_resolution_uses_env_and_report_siblings() {
        assert_eq!(
            resolve_lab_root_from(Some(PathBuf::from("work")), None),
            PathBuf::from("work").join(LAB_DIR)
        );
        assert_eq!(
            resolve_lab_root_from(
                Some(PathBuf::from("work")),
                Some("D:/elsewhere/lab".to_string())
            ),
            PathBuf::from("D:/elsewhere/lab")
        );
        assert_eq!(
            resolve_lab_root_from(None, None),
            PathBuf::from(".").join(LAB_DIR)
        );
        assert_eq!(
            resolve_report_html(Path::new("lab_out/tiny/summary.json")),
            PathBuf::from("lab_out/tiny/report.html")
        );
        assert_eq!(
            resolve_report_md(Path::new("summary.json")),
            PathBuf::from("report.md")
        );
        assert_eq!(
            file_url(Path::new("lab_out/tiny/report.html")),
            "file:///lab_out/tiny/report.html"
        );
    }

    #[test]
    fn latest_summary_picks_newest_and_skips_missing() {
        let root = temp_root("latest");
        assert!(latest_summary(&root).is_none(), "missing root is not an error");

        let old = root.join("old");
        let new = root.join("new");
        fs::create_dir_all(&old).expect("old dir");
        fs::create_dir_all(&new).expect("new dir");
        fs::write(old.join("summary.json"), SAMPLE_SUMMARY).expect("old summary");

        let mut newer = SAMPLE_SUMMARY.replace("\"name\": \"tiny\"", "\"name\": \"newer\"");
        newer = newer.replace("\"ticks\": 200", "\"ticks\": 400");
        fs::write(new.join("summary.json"), newer).expect("new summary");

        let old_file = fs::OpenOptions::new()
            .write(true)
            .open(old.join("summary.json"))
            .expect("open old");
        old_file
            .set_modified(SystemTime::now() - Duration::from_secs(60))
            .expect("set old mtime");

        let latest = latest_summary(&root).expect("latest summary");
        assert_eq!(latest.name, "newer");
        assert_eq!(latest.ticks, 400);

        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn html_report_is_escaped_and_linked() {
        let report = SweepReport {
            name: "tiny <script>".to_string(),
            output: "lab_out/tiny".to_string(),
            summary_path: "lab_out/tiny/summary.json".to_string(),
            report_path: "lab_out/tiny/report.md".to_string(),
            ticks: 200,
            agents: 10,
            world: crate::lab_experiments::WorldSize::square(24),
            seeds: vec![1, 2],
            runs: Vec::new(),
            variant_summaries: Vec::new(),
            ab: None,
            ranking: Vec::new(),
            best: None,
            worst: None,
            extinctions: 0,
        };
        let html = render_html_report(&report);
        assert!(html.contains("tiny &lt;script&gt;"));
        assert!(!html.contains("tiny <script>"));
        assert!(html.contains("report.md"));
        assert_eq!(html.matches("<html").count(), 1);
    }
}
