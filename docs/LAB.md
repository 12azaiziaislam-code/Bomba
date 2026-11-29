# Lab experiments and the static dashboard

The lab is a headless harness for measuring evolution and learning without opening the game. A run
is a pure function of its configuration and seed, so a sweep can be re-run, diffed and shared. The
dashboard turns the resulting CSVs into one self-contained HTML page with inline SVG charts.

Nothing here needs a network connection, a notebook server or a plotting package: the dashboard is
Python standard library only.

## Quick start

Run the small preset (2 seeds x 3 variants x 40 ticks):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\lab_experiment.ps1 -Config tiny
```

Build the report:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\lab_dashboard.ps1 -Root lab_out
```

Open `lab_out\report.html` in a browser. The `baseline` preset (8 seeds x 3 variants x 300 ticks) is
the next step up:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\lab_experiment.ps1 -Config baseline
powershell -ExecutionPolicy Bypass -File scripts\lab_dashboard.ps1 -Root lab_out
```

Both scripts accept `-TargetDir` / `-Python` when the defaults are wrong for your machine. The
experiment script honours `CARGO_TARGET_DIR`, so it can share a target directory with a worktree.

### Running the binary directly

```powershell
cargo run --release --quiet --bin lab_experiment -- --config tiny
```

The binary writes `lab_out\<name>\` relative to the current directory and prints the output path,
the `summary.json` path and the variant ranking.

### Rendering the checked-in sample

The repository ships a small, deliberately imperfect fixture so the dashboard can be exercised
without compiling:

```powershell
python tools/lab_dashboard.py --root tools\fixtures\lab_sample --out tools\fixtures\lab_sample\report.html
```

That fixture includes a truncated run, a `NaN` energy cell and an experiment with no
`summary.json`; the report is expected to render cleanly anyway.

## Output layout

```text
lab_out/
  tiny/
    summary.json                 cross-seed aggregation for the sweep
    no_learning/
      seed_1.csv
      seed_2.csv
    learning/
      seed_1.csv
      seed_2.csv
    learning_evolution/
      seed_1.csv
      seed_2.csv
```

`lab_out\` is git-ignored. Copy a sweep somewhere else (or run the dashboard with `--root` pointing
at that tree) if you want to keep it.

The dashboard accepts any of these roots:

| Root | Behaviour |
| --- | --- |
| `lab_out` | one section per experiment directory |
| `lab_out\tiny` | a single experiment; its folder name becomes the experiment name |
| a folder of loose `*.csv` files | treated as one experiment named after the folder |

Any `summary.json` found at `<root>\<experiment>\summary.json` (or directly in the root) is read
as optional metadata. Aggregates are always recomputed from the CSVs.

## CSV schema

Every run is one file, one row per sampled tick. The header is fixed and written by
`RunReport::to_csv` in `src/lab_metrics.rs`; the experiment writer uses the same layout.

```text
tick,population,mean_energy,food,births,deaths,mean_age,act_north,act_south,act_east,act_west,act_eat,mean_weight_norm,diversity,extinct
```

| Column | Type | Meaning |
| --- | --- | --- |
| `tick` | integer | Simulation tick of the sample. Rows are sorted by this when read. |
| `population` | integer | Living agents at this tick. `0` means the run has collapsed. |
| `mean_energy` | float | Mean agent energy. The main learning signal. |
| `food` | float | Available or consumed food, depending on the harness mode. |
| `births` | integer | Births observed in the window ending at this tick. |
| `deaths` | integer | Deaths observed in the window ending at this tick. |
| `mean_age` | float | Mean agent age in ticks. |
| `act_north` ... `act_eat` | integer | Action counts in the same window, in fixed order. |
| `mean_weight_norm` | float | Mean normalised genome/network weight magnitude. |
| `diversity` | float | Behavioural diversity in `0..=1`. |
| `extinct` | `0` / `1` | Convenience flag; population `0` also counts as extinct. |

Numbers are printed with six decimals, except integer columns. Non-finite readings may appear as
`NaN` or `inf` (the Rust writer preserves them so the raw data stays honest). The dashboard treats
any non-finite or unparseable cell as missing: the point is skipped, the row is ignored only when
`tick` or `population` is unusable, and the count of skipped rows is shown under **Data quality**.

Sampling cadence comes from `LabConfig::report_every` (the experiment presets use
`ticks / 20`), so a 300-tick baseline has about 20 rows per run.

## summary.json

`summary.json` is a `SweepReport`: experiment name and dimensions, the seed list, per-run
aggregates, per-variant aggregates, a ranking by mean final population, the best/worst run and the
extinction count. The fields used by the dashboard are:

- `name`, `ticks`, `agents`, `world`, `seeds`
- `runs[]`: `seed`, `variant`, `final_population`, `peak_population`, `births`, `deaths`,
  `extinct`, `mean_energy`, `csv`
- `variant_summaries[]`: `variant`, `runs`, `mean_final_population`, `std_final_population`,
  `total_births`, `total_deaths`, `mean_births`, `mean_deaths`, `extinctions`, `best_seed`,
  `worst_seed`
- `ranking[]`, `best`, `worst`, `extinctions`

The dashboard survives a missing, truncated or malformed summary. When a summary is missing it
still renders every chart from the CSVs; when only a summary exists (CSVs deleted), variant
comparison bars fall back to the summary values and the page says so.

## Report sections

| Section | Contents |
| --- | --- |
| **Overview** | Run/variant/sample counts, summed births and deaths, extinction rate, and one row per experiment with its summary status. |
| **Population per seed** | One line per seed, one chart per variant. Gaps and short lines are visible immediately. |
| **Mean energy per seed** | Same layout for energy. An upward slope is the primary learning signal. |
| **Births and deaths** | Grouped bars of per-seed event totals, plus a per-seed table. |
| **Variant comparison** | Horizontal bars per experiment for mean final population, mean final energy and extinction rate, grouped bars for mean events per run, and a table with mean +/- std. |
| **Learning curves** | Mean energy bucketed over normalised run progress (0-1), one line per variant. Runs of different lengths are comparable because each contributes along its own timeline. Early/late windows (first and last 25% of each run) are tabulated with a delta. |
| **Extinction table** | Every run, extinct first, with final/peak population, last tick and outcome (`survived`, `extinct`, `truncated`, `no samples`). A second table gives the extinction rate per variant. |
| **Data quality** | Parsed files, skipped rows, ignored non-run files and the status of each summary file. |

## Reading the results

- **Compare variants within an experiment.** Each experiment has one world size, agent count and
  tick budget. Bars from different experiments are shown separately on purpose.
- **One seed is an anecdote.** The per-seed charts exist to show spread; use at least the 8 seeds of
  `baseline` before treating a ranking as real.
- **Energy slope, not energy level.** A variant can start with more energy for reasons unrelated to
  learning. The learning curve and the early/late delta are the cleaner comparison.
- **Births minus deaths explains the population trend.** A live run with near-zero births is
  shrinking; a run with deaths but no births cannot recover (evolution is disabled in
  `learning`, so that is expected).
- **Extinction is data, not a crash.** A seed that reaches population 0 is reported as extinct, its
  later rows (if any) stay in the CSV and the charts draw zeros. A short run with no extinction flag
  is marked `truncated` when a longer run exists for the same variant.
- **`n/a` means "not computable".** Empty files, all-NaN columns and one-row runs produce `n/a`
  rather than a fabricated zero. The page never prints `NaN` or `Infinity`.

## Determinism and reproducibility

- Discovery and table order are sorted; the report contains no timestamps and no absolute paths.
  Re-running the dashboard on unchanged inputs produces a byte-identical HTML file.
- A run is a pure function of `(config, seed, variant)`, so re-running a sweep should reproduce the
  same CSVs.
- The dashboard itself is read-only: it never modifies a CSV, a summary or the game.

## Adding or extending a sweep

1. Add a preset in `src/lab_experiments.rs` (`seeds`, `ticks`, `agents`, `world`, `variants`).
2. Run it with `scripts\lab_experiment.ps1 -Config <name>`.
3. Re-render with `scripts\lab_dashboard.ps1 -Root lab_out`.

If you add a CSV column, keep the existing 15 in place and append new ones. The dashboard reads by
header name, tolerates extra columns and defaults missing ones to zero/`n/a`.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `no run CSVs found` | Point `--root` at the folder that contains the `<experiment>\<variant>\` tree. |
| Empty charts | Check **Data quality** for skipped rows; confirm the CSV header starts with `tick,`. |
| `summary.json invalid` | The CSVs are still used; regenerate the sweep to rebuild the summary. |
| Python not found | Pass `-Python py` or the full path to `python.exe` to the PowerShell wrapper. |
| Report is stale | Re-run `lab_dashboard.ps1` after every sweep; it does not watch for changes. |

## File map

| Path | Purpose |
| --- | --- |
| `src/lab_runner.rs` | Headless simulation loop and `LabReport`/`Sample` types. |
| `src/lab_metrics.rs` | CSV schema, writer/reader, summary aggregation, learning curve. |
| `src/lab_experiments.rs` | Presets, variant matrix, sweep writer and `summary.json`. |
| `src/bin/lab_experiment.rs` | `cargo run --bin lab_experiment` entry point. |
| `scripts/lab_experiment.ps1` | Runs a named preset. |
| `scripts/lab_dashboard.ps1` | Wrapper around the dashboard generator. |
| `tools/lab_dashboard.py` | Scanner, aggregation and HTML/SVG renderer. |
| `tools/fixtures/lab_sample/` | Checked-in sample sweep used to test the renderer. |
