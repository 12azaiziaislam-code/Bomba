//! Lineage census: a species-like readout of the living population.
//!
//! LifeEngine's species cards are useful because they aggregate a whole clade
//! instead of one citizen. Genesis already stores every ingredient on a living
//! being: `genome.lineage_id`, `generation`, `genome.mutation_rate` and the
//! heritable `genome.hue`. This module folds those arrays into one bounded,
//! presentation-only census per frame. It never mutates simulation state.
//!
//! Aggregation rules:
//! * one row per distinct living `lineage_id`;
//! * population is the number of living citizens in that line;
//! * share is `population / total living population`;
//! * averages are arithmetic means over the line's living members;
//! * the swatch hue is the first living member's hue, wrapped to `[0, 1)`.
//!   That is a real citizen colour, not a synthetic average that could land
//!   between two hue families;
//! * rows sort by population (descending), then lineage id (ascending), so the
//!   card is deterministic and the dominant line is always first.

use super::*;
use std::collections::HashMap;

/// The rail only has room for the leading lines; the census keeps every row.
pub(super) const TOP_LINEAGES: usize = 8;

/// One living citizen's contribution to the census.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct LineageSample {
    pub lineage_id: u32,
    pub generation: u32,
    pub mutation_rate: f32,
    pub hue: f32,
}

/// Aggregated view of one living lineage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct LineageRow {
    pub lineage_id: u32,
    pub population: usize,
    pub share: f32,
    pub avg_generation: f32,
    pub avg_mutation_rate: f32,
    pub hue: f32,
}

/// Sorted census of every living lineage.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct LineageCensus {
    rows: Vec<LineageRow>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Accumulator {
    population: usize,
    generation_sum: u64,
    mutation_sum: f64,
    hue: f32,
    has_hue: bool,
}

/// A hue that is safe for `theme::lineage_color`: finite and in `[0, 1)`.
fn sanitize_hue(hue: f32) -> f32 {
    if !hue.is_finite() {
        return 0.0;
    }
    let wrapped = hue.rem_euclid(1.0);
    // `rem_euclid` can round a tiny negative value up to exactly 1.0.
    if wrapped >= 1.0 {
        0.0
    } else {
        wrapped
    }
}

/// Clamp a mutation rate into a real probability and discard NaN/infinity.
fn sanitize_mutation_rate(rate: f32) -> f64 {
    if rate.is_finite() {
        f64::from(rate.clamp(0.0, 1.0))
    } else {
        0.0
    }
}

impl LineageCensus {
    /// Fold living citizens into lineage rows. This is the only pass over the
    /// population and it allocates one small accumulator per lineage, not one
    /// item per citizen.
    pub(super) fn from_samples(samples: impl IntoIterator<Item = LineageSample>) -> Self {
        let mut accumulators: HashMap<u32, Accumulator> = HashMap::new();
        let mut total_population = 0usize;

        for sample in samples {
            let acc = accumulators.entry(sample.lineage_id).or_default();
            acc.population += 1;
            acc.generation_sum = acc
                .generation_sum
                .saturating_add(u64::from(sample.generation));
            acc.mutation_sum += sanitize_mutation_rate(sample.mutation_rate);
            if !acc.has_hue {
                acc.hue = sanitize_hue(sample.hue);
                acc.has_hue = true;
            }
            total_population += 1;
        }

        let mut rows: Vec<LineageRow> = accumulators
            .into_iter()
            .map(|(lineage_id, acc)| {
                let population = acc.population;
                let denom = population.max(1) as f64;
                let share = if total_population > 0 {
                    population as f32 / total_population as f32
                } else {
                    0.0
                };
                LineageRow {
                    lineage_id,
                    population,
                    share,
                    avg_generation: (acc.generation_sum as f64 / denom) as f32,
                    avg_mutation_rate: (acc.mutation_sum / denom) as f32,
                    hue: acc.hue,
                }
            })
            .collect();

        rows.sort_by(|a, b| {
            b.population
                .cmp(&a.population)
                .then_with(|| a.lineage_id.cmp(&b.lineage_id))
        });
        Self { rows }
    }

    /// Number of distinct living lineages, including rows below the top-eight
    /// display cap.
    pub(super) fn len(&self) -> usize {
        self.rows.len()
    }

    /// The leading rows that fit in the control rail.
    pub(super) fn top(&self) -> &[LineageRow] {
        &self.rows[..self.rows.len().min(TOP_LINEAGES)]
    }

    /// Highest-population living lineage (rows are already sorted).
    pub(super) fn dominant(&self) -> Option<&LineageRow> {
        self.rows.first()
    }

    /// Lineage with the deepest average generation. Ties favour the larger
    /// population, then the lower lineage id, so the fossil line is stable.
    pub(super) fn oldest(&self) -> Option<&LineageRow> {
        self.rows.iter().max_by(|a, b| {
            a.avg_generation
                .total_cmp(&b.avg_generation)
                .then_with(|| a.population.cmp(&b.population))
                .then_with(|| b.lineage_id.cmp(&a.lineage_id))
        })
    }

    /// Row index for a lineage id. Used to highlight the selected citizen's
    /// line and to tell whether that line falls outside the top-eight cap.
    pub(super) fn index_of(&self, lineage_id: u32) -> Option<usize> {
        self.rows
            .iter()
            .position(|row| row.lineage_id == lineage_id)
    }
}

/// Honest lost-lineage label. `FamilyRegistry` drops a citizen's row on death
/// and `ensure_living` prunes stale rows, so no dead-lineage ledger survives to
/// count. When a future registry does retain one, pass its count here.
pub(super) fn lost_lineages_note(retained: Option<usize>) -> String {
    match retained {
        Some(n) => format!("Lost lineages: {n}"),
        None => "Lost lineages \u{2014} not retained".to_string(),
    }
}

/// Draw the LINEAGES block inside OVERVIEW. One pass over the living genome and
/// generation arrays feeds the pure census; drawing only touches the top eight.
pub(super) fn show(ui: &mut egui::Ui, app: &GenesisApp) {
    let beings = &app.sim.beings;
    let census =
        LineageCensus::from_samples(beings.genome.iter().zip(beings.generation.iter()).map(
            |(genome, &generation)| LineageSample {
                lineage_id: genome.lineage_id,
                generation,
                mutation_rate: genome.mutation_rate,
                hue: genome.hue,
            },
        ));
    let selected = selected_lineage(app);

    ui.add_space(theme::SPACE_1);
    ui.horizontal(|ui| {
        theme::subheading(ui, "Lineages", theme::TEAL);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            theme::caption(ui, &format!("{} LIVE", census.len()));
        });
    });

    if census.len() == 0 {
        theme::caption(ui, "No living lineages yet.");
        theme::caption(ui, lost_lineages_note(None));
        return;
    }

    ui.scope(|ui| {
        ui.spacing_mut().item_spacing.y = theme::SPACE_1;
        for row in census.top() {
            draw_row(ui, row, selected == Some(row.lineage_id));
        }
    });

    ui.add_space(theme::SPACE_1);
    if let Some(dominant) = census.dominant() {
        theme::stat_row(
            ui,
            "Living / Dominant",
            &format!(
                "{} / L{} {:.0}%",
                census.len(),
                dominant.lineage_id,
                dominant.share * 100.0
            ),
            theme::TEAL,
        );
    }
    // Real fossil evidence already present in the simulation: the living line
    // with the deepest average generation. No extinct count is invented.
    if let Some(oldest) = census.oldest() {
        theme::stat_row(
            ui,
            "FOSSIL \u{00B7} oldest line",
            &format!(
                "L{} \u{00B7} G{:.1}",
                oldest.lineage_id, oldest.avg_generation
            ),
            theme::TEXT_FAINT,
        );
    }
    if let Some(id) = selected {
        let in_top = census
            .index_of(id)
            .map_or(false, |index| index < TOP_LINEAGES);
        if !in_top {
            theme::caption(
                ui,
                format!("Selected L{id} \u{00B7} outside top {TOP_LINEAGES}"),
            );
        }
    }
    theme::caption(ui, lost_lineages_note(None));
}

/// Stable-id lookup for the highlighted citizen's lineage. This avoids building
/// a full `BeingSnapshot` just to read one genome column.
fn selected_lineage(app: &GenesisApp) -> Option<u32> {
    let id = app.selected_being_id?;
    let idx = app.sim.beings.ids.iter().position(|&being| being == id)?;
    app.sim
        .beings
        .genome
        .get(idx)
        .map(|genome| genome.lineage_id)
}

/// One compact row: swatch, id, count, share bar, share percentage and average
/// generation. The numeric block stays anchored to the right; narrow rails
/// shorten the bar before dropping any field.
fn draw_row(ui: &mut egui::Ui, row: &LineageRow, selected: bool) {
    let width = ui.available_width().max(96.0);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 18.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    let cy = rect.center().y;
    let color = theme::lineage_color(row.hue);

    if selected {
        painter.rect_filled(rect, 3.0, theme::CYAN.gamma_multiply(0.10));
        painter.rect_stroke(
            rect.shrink(0.5),
            3.0,
            Stroke::new(1.0, theme::CYAN.gamma_multiply(0.65)),
            egui::StrokeKind::Inside,
        );
    }

    let swatch = Rect::from_min_size(Pos2::new(rect.left() + 3.0, cy - 4.0), Vec2::splat(8.0));
    painter.rect_filled(swatch, 1.5, color);
    if selected {
        painter.rect_stroke(
            swatch.expand(1.0),
            2.0,
            Stroke::new(1.0, theme::TEXT),
            egui::StrokeKind::Inside,
        );
    }
    painter.text(
        Pos2::new(rect.left() + 15.0, cy),
        egui::Align2::LEFT_CENTER,
        format!("L{}", row.lineage_id),
        egui::FontId::monospace(10.2),
        if selected {
            theme::TEXT
        } else {
            theme::TEXT_DIM
        },
    );

    let right = rect.right() - 3.0;
    let (bar_w, gen_w, pct_w) = if rect.width() < 190.0 {
        (24.0, 28.0, 25.0)
    } else {
        (36.0, 32.0, 28.0)
    };

    let gen_x = right - gen_w;
    painter.text(
        Pos2::new(right, cy),
        egui::Align2::RIGHT_CENTER,
        format!("G{:.1}", row.avg_generation),
        egui::FontId::monospace(9.4),
        theme::TEXT_FAINT,
    );

    let pct_x = gen_x - theme::SPACE_1 - pct_w;
    painter.text(
        Pos2::new(pct_x + pct_w, cy),
        egui::Align2::RIGHT_CENTER,
        format!("{:.0}%", row.share * 100.0),
        egui::FontId::monospace(9.4),
        color,
    );

    let bar_right = pct_x - theme::SPACE_1;
    let bar = Rect::from_min_size(
        Pos2::new(bar_right - bar_w, cy - 1.5),
        Vec2::new(bar_w, 3.0),
    );
    painter.rect_filled(bar, 1.5, theme::BG_INSET);
    let filled = (bar_w * row.share.clamp(0.0, 1.0)).clamp(0.0, bar_w);
    if filled > 0.0 {
        painter.rect_filled(
            Rect::from_min_size(bar.min, Vec2::new(filled, bar.height())),
            1.5,
            color,
        );
    }

    painter.text(
        Pos2::new(bar.left() - theme::SPACE_1, cy),
        egui::Align2::RIGHT_CENTER,
        fmt_thousands(row.population),
        egui::FontId::monospace(9.6),
        theme::TEXT,
    );

    response.on_hover_text(format!(
        "L{} \u{00B7} {} citizens \u{00B7} {:.0}% \u{00B7} avg G{:.1} \u{00B7} mutation {:.2}",
        row.lineage_id,
        row.population,
        row.share * 100.0,
        row.avg_generation,
        row.avg_mutation_rate,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(lineage_id: u32, generation: u32, mutation_rate: f32, hue: f32) -> LineageSample {
        LineageSample {
            lineage_id,
            generation,
            mutation_rate,
            hue,
        }
    }

    #[test]
    fn lineage_census_sorts_by_population_then_id() {
        let census = LineageCensus::from_samples([
            sample(9, 1, 0.2, 0.10),
            sample(3, 1, 0.2, 0.20),
            sample(3, 2, 0.2, 0.20),
            sample(7, 1, 0.2, 0.30),
            sample(3, 3, 0.2, 0.20),
            sample(7, 2, 0.2, 0.30),
        ]);

        assert_eq!(census.len(), 3);
        let ids: Vec<u32> = census.rows.iter().map(|row| row.lineage_id).collect();
        assert_eq!(ids, vec![3, 7, 9]);
        assert_eq!(census.dominant().unwrap().lineage_id, 3);
        assert_eq!(census.dominant().unwrap().population, 3);
        assert_eq!(census.rows[1].population, 2);
    }

    #[test]
    fn lineage_census_breaks_population_ties_by_low_id() {
        let census = LineageCensus::from_samples([
            sample(8, 1, 0.2, 0.1),
            sample(2, 1, 0.2, 0.2),
            sample(8, 2, 0.2, 0.1),
            sample(2, 2, 0.2, 0.2),
        ]);

        let ids: Vec<u32> = census.rows.iter().map(|row| row.lineage_id).collect();
        assert_eq!(ids, vec![2, 8]);
    }

    #[test]
    fn lineage_shares_sum_to_one() {
        let census = LineageCensus::from_samples([
            sample(1, 1, 0.2, 0.1),
            sample(1, 1, 0.2, 0.1),
            sample(1, 1, 0.2, 0.1),
            sample(2, 1, 0.2, 0.2),
            sample(2, 1, 0.2, 0.2),
            sample(3, 1, 0.2, 0.3),
        ]);

        let sum: f32 = census.rows.iter().map(|row| row.share).sum();
        assert!((sum - 1.0).abs() < 1e-6, "share sum was {sum}");
        assert!((census.rows[0].share - 0.5).abs() < 1e-6);
    }

    #[test]
    fn lineage_averages_follow_living_members() {
        let census = LineageCensus::from_samples([
            sample(4, 2, 0.10, 0.15),
            sample(4, 4, 0.30, 0.15),
            sample(4, 6, 0.20, 0.15),
        ]);

        let row = &census.rows[0];
        assert_eq!(row.avg_generation, 4.0);
        assert!((row.avg_mutation_rate - 0.20).abs() < 1e-6);
        assert_eq!(row.hue, 0.15);
    }

    #[test]
    fn lineage_hues_wrap_and_non_finite_values_are_sanitized() {
        let census = LineageCensus::from_samples([
            sample(1, 1, f32::NAN, -0.25),
            sample(2, 1, -5.0, f32::NAN),
            sample(3, 1, 9.0, 1.75),
            sample(4, 1, f32::INFINITY, f32::INFINITY),
            sample(5, 1, 0.2, 1.0),
        ]);

        for row in &census.rows {
            assert!(row.hue >= 0.0 && row.hue < 1.0, "hue escaped: {row:?}");
            assert!(
                row.avg_mutation_rate >= 0.0 && row.avg_mutation_rate <= 1.0,
                "mutation escaped: {row:?}"
            );
        }
        assert_eq!(census.rows[census.index_of(1).unwrap()].hue, 0.75);
        assert_eq!(census.rows[census.index_of(2).unwrap()].hue, 0.0);
        assert_eq!(census.rows[census.index_of(3).unwrap()].hue, 0.75);
        assert_eq!(census.rows[census.index_of(4).unwrap()].hue, 0.0);
        assert_eq!(census.rows[census.index_of(5).unwrap()].hue, 0.0);
    }

    #[test]
    fn empty_population_produces_an_empty_census() {
        let census = LineageCensus::from_samples(std::iter::empty());

        assert_eq!(census.len(), 0);
        assert!(census.top().is_empty());
        assert!(census.dominant().is_none());
        assert!(census.oldest().is_none());
        assert_eq!(census.index_of(1), None);
    }

    #[test]
    fn top_eight_cap_keeps_every_row_counted() {
        let samples: Vec<LineageSample> = (0..12)
            .map(|lineage_id| sample(lineage_id, 1, 0.2, 0.1))
            .collect();
        let census = LineageCensus::from_samples(samples);

        assert_eq!(census.len(), 12);
        assert_eq!(census.top().len(), TOP_LINEAGES);
        assert_eq!(census.top()[0].lineage_id, 0);
        assert_eq!(census.top()[TOP_LINEAGES - 1].lineage_id, 7);
    }

    #[test]
    fn selected_lineage_lookup_finds_the_row() {
        let census = LineageCensus::from_samples([
            sample(5, 1, 0.2, 0.1),
            sample(5, 1, 0.2, 0.1),
            sample(9, 1, 0.2, 0.2),
            sample(5, 1, 0.2, 0.1),
            sample(1, 1, 0.2, 0.3),
        ]);

        assert_eq!(census.index_of(5), Some(0));
        assert_eq!(census.index_of(9), Some(2));
        assert_eq!(census.index_of(404), None);
        let selected = census.index_of(9).map(|index| &census.rows[index]).unwrap();
        assert_eq!(selected.lineage_id, 9);
    }

    #[test]
    fn oldest_line_prefers_deepest_average_generation() {
        let census = LineageCensus::from_samples([
            sample(1, 1, 0.2, 0.1),
            sample(2, 10, 0.2, 0.2),
            sample(2, 10, 0.2, 0.2),
            sample(3, 5, 0.2, 0.3),
        ]);

        assert_eq!(census.oldest().unwrap().lineage_id, 2);
        assert_eq!(census.oldest().unwrap().avg_generation, 10.0);
    }

    #[test]
    fn lost_lineage_note_is_honest_about_retention() {
        assert_eq!(
            lost_lineages_note(None),
            "Lost lineages \u{2014} not retained"
        );
        assert_eq!(lost_lineages_note(Some(7)), "Lost lineages: 7");
    }
}
