#!/usr/bin/env python3
"""Static, dependency-free dashboard for Genesis lab experiments.

Scans a results tree for per-run CSV files (the ``lab_runner`` schema) and
optional ``summary.json`` files, then writes a single self-contained HTML
report with inline SVG charts.

* Python standard library only - no third-party packages, no network access.
* Output is deterministic: sorted discovery, no timestamps, no absolute paths.
* Missing, truncated or non-finite data is tolerated; charts skip gaps instead
  of drawing ``NaN``/``Infinity``.

Usage::

    python tools/lab_dashboard.py --root lab_out
    python tools/lab_dashboard.py --root lab_out --out lab_out/report.html
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Schema and presentation constants
# ---------------------------------------------------------------------------

CSV_HEADER_PREFIX = "tick,"
ACTION_LABELS = ("north", "south", "east", "west", "eat")
VARIANT_ORDER = {"no_learning": 0, "learning": 1, "learning_evolution": 2}
PALETTE = (
    "#2f6fb3",
    "#d0743c",
    "#4b8f5a",
    "#9a5bb5",
    "#b5473f",
    "#5b7f94",
    "#8a7b2f",
    "#5f6b73",
)
LEARNING_WINDOW = 0.25
CURVE_BUCKETS = 12
MAX_VARIANT_CHARTS = 6
SEED_RE = re.compile(r"seed[_-]?(\d+)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------

def _finite(value):
    """Return ``value`` as a finite float, or ``None``."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def fmt(value, digits=2, missing="n/a"):
    """Human-readable number; never emits NaN/Inf."""
    number = _finite(value)
    if number is None:
        return missing
    if abs(number) < 0.5 * (10 ** -digits):
        number = 0.0
    text = f"{number:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("", "-0"):
        text = "0"
    return text


def fmt_int(value, missing="n/a"):
    number = _finite(value)
    if number is None:
        return missing
    return f"{int(round(number)):,}"


def _coord(value):
    """Compact finite SVG coordinate."""
    number = _finite(value)
    if number is None:
        number = 0.0
    text = f"{number:.2f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def esc(value):
    return html.escape(str(value), quote=True)


class Raw(str):
    """Cell/HTML snippet that is already trusted markup."""


def _cell(value):
    return str(value) if isinstance(value, Raw) else esc(value)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Sample:
    tick: int
    population: int
    mean_energy: float | None = None
    food: float | None = None
    births: int = 0
    deaths: int = 0
    mean_age: float | None = None
    actions: tuple[int, ...] = (0, 0, 0, 0, 0)
    mean_weight_norm: float | None = None
    diversity: float | None = None
    extinct_flag: bool = False

    @property
    def extinct(self) -> bool:
        return self.extinct_flag or self.population == 0


@dataclass
class Run:
    experiment: str
    variant: str
    seed: int
    rel_path: str
    samples: list[Sample] = field(default_factory=list)
    skipped_rows: int = 0


@dataclass
class RunStats:
    run: Run
    samples: int
    last_tick: int
    final_population: int
    peak_population: int
    births: int
    deaths: int
    final_energy: float | None
    early_energy: float | None
    late_energy: float | None
    learning_delta: float | None
    extinct: bool

    @property
    def experiment(self) -> str:
        return self.run.experiment

    @property
    def variant(self) -> str:
        return self.run.variant

    @property
    def seed(self) -> int:
        return self.run.seed

    @property
    def points_population(self):
        return [(s.tick, float(s.population)) for s in self.run.samples]

    @property
    def points_energy(self):
        return [(s.tick, s.mean_energy) for s in self.run.samples if _finite(s.mean_energy) is not None]


@dataclass
class VariantStats:
    experiment: str
    variant: str
    runs: list[RunStats]
    mean_final_population: float | None
    std_final_population: float | None
    mean_final_energy: float | None
    mean_learning_delta: float | None
    extinctions: int
    mean_births: float | None
    mean_deaths: float | None

    @property
    def extinction_rate(self) -> float:
        observed = [run for run in self.runs if run.samples]
        if not observed:
            return 0.0
        return sum(1 for run in observed if run.extinct) / len(observed)

    @property
    def label(self) -> str:
        return f"{self.experiment} / {self.variant}"


def _mean(values):
    finite = [_finite(v) for v in values]
    finite = [v for v in finite if v is not None]
    if not finite:
        return None
    return sum(finite) / len(finite)


def _std(values):
    finite = [_finite(v) for v in values]
    finite = [v for v in finite if v is not None]
    if not finite:
        return None
    mean = sum(finite) / len(finite)
    return math.sqrt(sum((v - mean) ** 2 for v in finite) / len(finite))


def _sum_int(values):
    return int(sum(int(v) for v in values if isinstance(v, int)))


def _extinction_rate(runs):
    """Fraction of runs with samples that ended extinct (empty runs unknown)."""
    observed = [run for run in runs if run.samples]
    if not observed:
        return 0.0
    return sum(1 for run in observed if run.extinct) / len(observed)


def _window_len(n: int) -> int:
    if n < 2:
        return n
    return max(1, min(int(n * LEARNING_WINDOW + 0.5), n // 2))


def build_run_stats(run: Run) -> RunStats:
    samples = run.samples
    energies = [s.mean_energy for s in samples if _finite(s.mean_energy) is not None]
    final = samples[-1] if samples else None
    final_energy = _finite(final.mean_energy) if final else None
    window = _window_len(len(samples))
    early = _mean([s.mean_energy for s in samples[:window]]) if samples else None
    late = _mean([s.mean_energy for s in samples[-window:]]) if samples else None
    if early is None or late is None or len(samples) < 2:
        delta = 0.0 if samples else None
    else:
        delta = late - early
    return RunStats(
        run=run,
        samples=len(samples),
        last_tick=final.tick if final else 0,
        final_population=final.population if final else 0,
        peak_population=max((s.population for s in samples), default=0),
        births=_sum_int(s.births for s in samples),
        deaths=_sum_int(s.deaths for s in samples),
        final_energy=final_energy,
        early_energy=early,
        late_energy=late,
        learning_delta=delta,
        extinct=bool(final and final.extinct),
    )


def build_variant_stats(experiment: str, variant: str, runs: list[RunStats]) -> VariantStats:
    return VariantStats(
        experiment=experiment,
        variant=variant,
        runs=runs,
        mean_final_population=_mean(r.final_population for r in runs),
        std_final_population=_std(r.final_population for r in runs),
        mean_final_energy=_mean(r.final_energy for r in runs),
        mean_learning_delta=_mean(r.learning_delta for r in runs),
        extinctions=sum(1 for r in runs if r.extinct),
        mean_births=_mean(r.births for r in runs),
        mean_deaths=_mean(r.deaths for r in runs),
    )


# ---------------------------------------------------------------------------
# Discovery + parsing
# ---------------------------------------------------------------------------

def _to_int(text):
    number = _finite(text)
    if number is None or number < 0:
        return None
    return int(round(number))


def parse_csv_rows(path: Path) -> tuple[list[Sample], int, bool]:
    """Parse one run CSV. Returns ``(samples, skipped_rows, has_header)``."""
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return [], 0, False
    reader = csv.reader(text.splitlines())
    try:
        header_row = next(reader)
    except StopIteration:
        return [], 0, False
    header = [cell.strip().lower() for cell in header_row]
    if not header or not header[0].startswith("tick"):
        return [], 0, False
    index = {}
    for position, name in enumerate(header):
        if name and name not in index:
            index[name] = position

    samples: list[Sample] = []
    skipped = 0
    for row in reader:
        if not row or all(not str(cell).strip() for cell in row):
            continue

        def get(name):
            position = index.get(name)
            if position is None or position >= len(row):
                return None
            return row[position].strip()

        tick = _to_int(get("tick"))
        population = _to_int(get("population"))
        if tick is None or population is None:
            skipped += 1
            continue

        actions = []
        for label in ACTION_LABELS:
            value = _to_int(get("act_" + label))
            actions.append(value or 0)
        extinct_text = (get("extinct") or "").lower()
        samples.append(
            Sample(
                tick=tick,
                population=population,
                mean_energy=_finite(get("mean_energy")),
                food=_finite(get("food")),
                births=_to_int(get("births")) or 0,
                deaths=_to_int(get("deaths")) or 0,
                mean_age=_finite(get("mean_age")),
                actions=tuple(actions),
                mean_weight_norm=_finite(get("mean_weight_norm")),
                diversity=_finite(get("diversity")),
                extinct_flag=extinct_text in ("1", "true", "yes"),
            )
        )
    samples.sort(key=lambda sample: sample.tick)
    return samples, skipped, True


def _variant_key(name: str):
    return (VARIANT_ORDER.get(name, 99), name)


def discover(root: Path, skip_paths=()) -> tuple[list[Run], dict[str, dict], list[str], int]:
    """Scan ``root`` for run CSVs and summaries.

    Returns ``(runs, summaries, ignored_files, skipped_rows)`` where
    ``summaries`` maps experiment name -> parsed summary (or ``{"_error": ...}``).
    Paths in ``skip_paths`` (usually the report being written) are ignored.
    """
    runs: list[Run] = []
    summaries: dict[str, dict] = {}
    ignored: list[str] = []
    skipped_total = 0
    skip = set()
    for item in skip_paths:
        try:
            skip.add(Path(item).resolve())
        except OSError:
            continue
    if not root.exists():
        return runs, summaries, ignored, skipped_total

    files = sorted(
        (path for path in root.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(root).as_posix().lower(),
    )
    for path in files:
        try:
            if skip and path.resolve() in skip:
                continue
        except OSError:
            pass
        rel = path.relative_to(root)
        parts = rel.parts
        if path.name.lower() == "summary.json":
            experiment = parts[0] if len(parts) > 1 else root.name
            summaries[experiment] = load_summary(path)
            continue
        if path.suffix.lower() in (".html", ".htm"):
            # Previous dashboards are not run data and would pollute the
            # ignored-file list on a re-render.
            continue
        if path.suffix.lower() != ".csv":
            ignored.append(rel.as_posix())
            continue

        samples, skipped, has_header = parse_csv_rows(path)
        if not has_header:
            ignored.append(rel.as_posix())
            continue

        if len(parts) >= 3:
            experiment, variant = parts[0], parts[1]
        elif len(parts) == 2:
            experiment, variant = root.name, parts[0]
        else:
            experiment, variant = root.name, "default"

        match = SEED_RE.search(path.stem)
        if match:
            seed = int(match.group(1))
        else:
            digits = re.findall(r"\d+", path.stem)
            seed = int(digits[-1]) if digits else 0

        runs.append(
            Run(
                experiment=experiment,
                variant=variant,
                seed=seed,
                rel_path=rel.as_posix(),
                samples=samples,
                skipped_rows=skipped,
            )
        )
        skipped_total += skipped

    runs.sort(key=lambda run: (run.experiment, _variant_key(run.variant), run.seed, run.rel_path))
    return runs, summaries, ignored, skipped_total


def load_summary(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
    except (OSError, ValueError) as error:
        return {"_error": str(error)}
    if not isinstance(data, dict):
        return {"_error": "summary.json is not an object"}
    return data


def _summary_variant_rows(summary: dict):
    """Normalise ``summary.json`` variant aggregations, tolerating variants."""
    rows = summary.get("variant_summaries")
    if not isinstance(rows, list):
        return []
    out = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("variant")
        if not isinstance(name, str) or not name:
            continue
        out.append(
            {
                "variant": name,
                "runs": _to_int(row.get("runs")) or 0,
                "mean_final_population": _finite(row.get("mean_final_population")),
                "mean_final_energy": None,
                "extinction_rate": (
                    (_to_int(row.get("extinctions")) or 0) / max(1, _to_int(row.get("runs")) or 0)
                ),
                "mean_births": _finite(row.get("mean_births")),
                "mean_deaths": _finite(row.get("mean_deaths")),
            }
        )
    out.sort(key=lambda row: _variant_key(row["variant"]))
    return out


# ---------------------------------------------------------------------------
# SVG primitives
# ---------------------------------------------------------------------------

def _nice_ticks(low, high, count=5):
    low = _finite(low)
    high = _finite(high)
    if low is None or high is None:
        return [0.0]
    if high < low:
        low, high = high, low
    if high - low < 1e-12:
        pad = abs(high) * 0.1 or 1.0
        low -= pad
        high += pad
    raw = (high - low) / max(1, count)
    magnitude = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1.0
    step = 10 * magnitude
    for multiple in (1, 2, 2.5, 5, 10):
        step = multiple * magnitude
        if step >= raw:
            break
    start = math.floor(low / step) * step
    end = math.ceil(high / step) * step
    ticks = []
    value = start
    guard = 0
    while value <= end + step * 0.5 and guard < 64:
        rounded = round(value, 10)
        if rounded == 0:
            rounded = 0.0
        ticks.append(rounded)
        value += step
        guard += 1
    return ticks or [0.0]


def _axis_label(value, span, digits=None):
    """Tick label with enough decimals for the axis span."""
    if digits is None:
        if span >= 20:
            digits = 0
        elif span >= 2:
            digits = 1
        else:
            digits = 2
    return fmt(value, digits)


def empty_chart(message="no data for this section", width=640, height=170):
    return (
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{esc(message)}" xmlns="http://www.w3.org/2000/svg">'
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#fafbfc" rx="6"/>'
        f'<text x="{width / 2}" y="{height / 2}" text-anchor="middle" '
        f'class="empty-label">{esc(message)}</text></svg>'
    )


def line_chart(series, *, y_label, x_label="tick", width=660, height=260,
               include_zero=False, aria="line chart"):
    """Render several point series as one inline SVG line chart."""
    cleaned = []
    for item in series:
        points = []
        for x, y in item.get("points", []):
            x = _finite(x)
            y = _finite(y)
            if x is not None and y is not None:
                points.append((x, y))
        if points:
            points.sort(key=lambda pair: pair[0])
            cleaned.append({**item, "points": points})
    if not cleaned:
        return empty_chart()

    xs = [x for item in cleaned for x, _ in item["points"]]
    ys = [y for item in cleaned for _, y in item["points"]]
    x_low, x_high = min(xs), max(xs)
    if include_zero:
        ys = ys + [0.0]
    y_ticks = _nice_ticks(min(ys), max(ys), 4)
    y_low, y_high = y_ticks[0], y_ticks[-1]
    if x_high <= x_low:
        x_high = x_low + 1.0
    if y_high <= y_low:
        y_high = y_low + 1.0

    left, right, top, bottom = 58, 14, 20, 36
    plot_w = max(10.0, width - left - right)
    plot_h = max(10.0, height - top - bottom)

    def sx(x):
        return left + (x - x_low) / (x_high - x_low) * plot_w

    def sy(y):
        return top + (y_high - y) / (y_high - y_low) * plot_h

    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{esc(aria)}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="6"/>',
    ]
    for tick in y_ticks:
        y = sy(tick)
        parts.append(
            f'<line class="grid" x1="{_coord(left)}" y1="{_coord(y)}" '
            f'x2="{_coord(left + plot_w)}" y2="{_coord(y)}"/>'
        )
        parts.append(
            f'<text class="tick" x="{_coord(left - 8)}" y="{_coord(y + 3.5)}" '
            f'text-anchor="end">{esc(fmt(tick, 2))}</text>'
        )

    x_ticks = _nice_ticks(x_low, x_high, 5)
    x_span = x_high - x_low
    for tick in x_ticks:
        if tick < x_low - 1e-9 or tick > x_high + 1e-9:
            continue
        x = sx(tick)
        parts.append(
            f'<line class="grid" x1="{_coord(x)}" y1="{_coord(top)}" '
            f'x2="{_coord(x)}" y2="{_coord(top + plot_h)}"/>'
        )
        parts.append(
            f'<text class="tick" x="{_coord(x)}" y="{_coord(top + plot_h + 16)}" '
            f'text-anchor="middle">{esc(_axis_label(tick, x_span))}</text>'
        )

    if y_low < 0 < y_high:
        zero_y = sy(0)
        parts.append(
            f'<line class="zero" x1="{_coord(left)}" y1="{_coord(zero_y)}" '
            f'x2="{_coord(left + plot_w)}" y2="{_coord(zero_y)}"/>'
        )

    parts.append(
        f'<line class="axis" x1="{_coord(left)}" y1="{_coord(top + plot_h)}" '
        f'x2="{_coord(left + plot_w)}" y2="{_coord(top + plot_h)}"/>'
    )
    parts.append(
        f'<line class="axis" x1="{_coord(left)}" y1="{_coord(top)}" '
        f'x2="{_coord(left)}" y2="{_coord(top + plot_h)}"/>'
    )
    parts.append(
        f'<text class="axis-label" transform="translate(14 {_coord(top + plot_h / 2)}) rotate(-90)" '
        f'text-anchor="middle">{esc(y_label)}</text>'
    )
    parts.append(
        f'<text class="axis-label" x="{_coord(left + plot_w / 2)}" y="{height - 6}" '
        f'text-anchor="middle">{esc(x_label)}</text>'
    )

    for number, item in enumerate(cleaned):
        color = item.get("color") or PALETTE[number % len(PALETTE)]
        points = item["points"]
        coords = " ".join(f"{_coord(sx(x))},{_coord(sy(y))}" for x, y in points)
        dash = ' stroke-dasharray="5 4"' if item.get("dash") else ""
        parts.append(
            f'<polyline class="series" points="{coords}" fill="none" '
            f'stroke="{esc(color)}"{dash}/>'
        )
        if len(points) <= 40:
            for x, y in points:
                parts.append(
                    f'<circle class="dot" cx="{_coord(sx(x))}" cy="{_coord(sy(y))}" '
                    f'r="2.2" fill="{esc(color)}"/>'
                )
    parts.append("</svg>")
    return "".join(parts)


def grouped_bar_chart(categories, groups, *, y_label, width=660, height=270, aria="bar chart"):
    """Vertical grouped bars. ``groups`` = [{label, color, values}]."""
    groups = [
        {"label": group.get("label", "value"), "color": group.get("color", PALETTE[i % len(PALETTE)]),
         "values": [_finite(v) for v in group.get("values", [])]}
        for i, group in enumerate(groups)
    ]
    values = [v for group in groups for v in group["values"] if v is not None]
    if not categories or not values:
        return empty_chart()
    high = max(values) if max(values) > 0 else 1.0
    low = min(0.0, min(values))
    ticks = _nice_ticks(low, high, 4)
    y_low, y_high = ticks[0], ticks[-1]
    if y_high <= y_low:
        y_high = y_low + 1.0

    left, right, top, bottom = 58, 14, 20, 50
    plot_w = max(10.0, width - left - right)
    plot_h = max(10.0, height - top - bottom)

    def sy(y):
        return top + (y_high - y) / (y_high - y_low) * plot_h

    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{esc(aria)}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="6"/>',
    ]
    for tick in ticks:
        y = sy(tick)
        parts.append(
            f'<line class="grid" x1="{_coord(left)}" y1="{_coord(y)}" '
            f'x2="{_coord(left + plot_w)}" y2="{_coord(y)}"/>'
        )
        parts.append(
            f'<text class="tick" x="{_coord(left - 8)}" y="{_coord(y + 3.5)}" '
            f'text-anchor="end">{esc(fmt(tick, 1))}</text>'
        )
    parts.append(
        f'<line class="axis" x1="{_coord(left)}" y1="{_coord(sy(0))}" '
        f'x2="{_coord(left + plot_w)}" y2="{_coord(sy(0))}"/>'
    )
    parts.append(
        f'<text class="axis-label" transform="translate(14 {_coord(top + plot_h / 2)}) rotate(-90)" '
        f'text-anchor="middle">{esc(y_label)}</text>'
    )

    band = plot_w / max(1, len(categories))
    group_count = max(1, len(groups))
    bar_w = max(2.0, min(26.0, band * 0.72 / group_count))
    for index, category in enumerate(categories):
        center = left + band * (index + 0.5)
        total = bar_w * group_count
        start = center - total / 2
        for group_index, group in enumerate(groups):
            value = group["values"][index] if index < len(group["values"]) else None
            if value is None:
                continue
            x = start + group_index * bar_w
            y = sy(max(value, 0.0))
            h = abs(sy(value) - sy(0.0))
            parts.append(
                f'<rect class="bar" x="{_coord(x)}" y="{_coord(y)}" '
                f'width="{_coord(bar_w - 1)}" height="{_coord(max(h, 0.5))}" '
                f'fill="{esc(group["color"])}" rx="1.5"/>'
            )
        parts.append(
            f'<text class="tick" x="{_coord(center)}" y="{_coord(top + plot_h + 16)}" '
            f'text-anchor="middle">{esc(category)}</text>'
        )

    legend_y = height - 16
    cursor = left
    for group in groups:
        parts.append(
            f'<rect x="{_coord(cursor)}" y="{_coord(legend_y - 8)}" width="10" height="10" '
            f'fill="{esc(group["color"])}" rx="2"/>'
        )
        parts.append(
            f'<text class="tick" x="{_coord(cursor + 15)}" y="{_coord(legend_y)}">'
            f'{esc(group["label"])}</text>'
        )
        cursor += 15 + 8 * len(str(group["label"])) + 20
    parts.append("</svg>")
    return "".join(parts)


def h_bar_chart(rows, *, value_label="", digits=1, width=560, aria="bar chart"):
    """Horizontal bars for a single metric across variants."""
    rows = [(label, _finite(value)) for label, value in rows]
    values = [value for _, value in rows if value is not None]
    if not rows or not values:
        return empty_chart()
    high = max(values)
    if high <= 0:
        high = 1.0
    height = 34 + 30 * len(rows)
    left, right = 158, 74
    plot_w = max(20.0, width - left - right)

    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{esc(aria)}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="6"/>',
    ]
    for index, (label, value) in enumerate(rows):
        y = 18 + index * 30
        parts.append(
            f'<text class="tick" x="{left - 10}" y="{_coord(y + 13)}" text-anchor="end">'
            f'{esc(label)}</text>'
        )
        if value is None:
            parts.append(
                f'<text class="tick" x="{_coord(left + 4)}" y="{_coord(y + 13)}" '
                f'fill="#8a949c">no data</text>'
            )
            continue
        bar_w = max(0.0, value / high * plot_w)
        color = PALETTE[index % len(PALETTE)]
        parts.append(
            f'<rect class="bar" x="{_coord(left)}" y="{_coord(y + 2)}" '
            f'width="{_coord(bar_w)}" height="16" fill="{esc(color)}" rx="2"/>'
        )
        parts.append(
            f'<text class="value" x="{_coord(left + bar_w + 6)}" y="{_coord(y + 14)}">'
            f'{esc(fmt(value, digits))}{esc(value_label)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def legend(items):
    if not items:
        return ""
    chips = []
    for label, color, dashed in items:
        style = f"background:{color}"
        if dashed:
            style += ";background:repeating-linear-gradient(90deg,{0} 0 5px,#fff 5px 9px)".format(color)
        chips.append(
            f'<span class="legend-item"><span class="swatch" style="{esc(style)}"></span>'
            f"{esc(label)}</span>"
        )
    return '<div class="legend">' + "".join(chips) + "</div>"


# ---------------------------------------------------------------------------
# HTML fragments
# ---------------------------------------------------------------------------

def stat_card(label, value, detail=""):
    detail_html = f'<div class="stat-detail">{esc(detail)}</div>' if detail else ""
    return (
        f'<div class="stat"><div class="stat-label">{esc(label)}</div>'
        f'<div class="stat-value">{esc(value)}</div>{detail_html}</div>'
    )


def table(headers, rows, *, caption=""):
    out = ['<div class="table-wrap"><table>']
    if caption:
        out.append(f"<caption>{esc(caption)}</caption>")
    out.append("<thead><tr>" + "".join(f"<th>{esc(h)}</th>" for h in headers) + "</tr></thead><tbody>")
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{_cell(cell)}</td>" for cell in row) + "</tr>")
    if not rows:
        out.append(f'<tr><td class="empty" colspan="{len(headers)}">no rows</td></tr>')
    out.append("</tbody></table></div>")
    return "".join(out)


def _status_pill(text, kind="ok"):
    return Raw(f'<span class="pill {esc(kind)}">{esc(text)}</span>')


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def build_report(root: Path, runs: list[Run], summaries, ignored, skipped_rows, title):
    all_stats = [build_run_stats(run) for run in runs]
    by_experiment: dict[str, list[RunStats]] = {}
    for stats in all_stats:
        by_experiment.setdefault(stats.experiment, []).append(stats)
    experiment_names = sorted(set(by_experiment) | set(summaries))

    variants: dict[tuple[str, str], list[RunStats]] = {}
    for stats in all_stats:
        variants.setdefault((stats.experiment, stats.variant), []).append(stats)
    variant_stats = [
        build_variant_stats(experiment, variant, sorted(items, key=lambda r: r.seed))
        for (experiment, variant), items in sorted(
            variants.items(), key=lambda pair: (pair[0][0], _variant_key(pair[0][1]))
        )
    ]

    total_births = sum(stats.births for stats in all_stats)
    total_deaths = sum(stats.deaths for stats in all_stats)
    total_extinct = sum(1 for stats in all_stats if stats.extinct)
    total_samples = sum(stats.samples for stats in all_stats)
    extinction_rate = _extinction_rate(all_stats)
    root_label = root.name or "lab_out"

    # ----- header + overview -------------------------------------------------
    parts = ['<!DOCTYPE html>', '<html lang="en">', "<head>", '<meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             f"<title>Lab dashboard - {esc(title)}</title>", f"<style>{_CSS}</style>",
             "</head>", "<body>"]
    parts.append('<header class="page-head">')
    parts.append(f"<h1>Lab dashboard <span class=\"muted\">{esc(title)}</span></h1>")
    parts.append(
        f'<p class="lede">Static report for runs under <code>{esc(root_label)}</code>. '
        "Every chart is inline SVG generated by <code>tools/lab_dashboard.py</code>; "
        "the file needs no network access and no JavaScript.</p>"
    )
    parts.append(
        '<nav class="toc">'
        '<a href="#overview">Overview</a>'
        '<a href="#population">Population</a>'
        '<a href="#energy">Energy</a>'
        '<a href="#reproduction">Births &amp; deaths</a>'
        '<a href="#variants">Variants</a>'
        '<a href="#learning">Learning</a>'
        '<a href="#extinctions">Extinctions</a>'
        '<a href="#quality">Data quality</a>'
        "</nav>"
    )
    parts.append("</header>")

    parts.append('<section id="overview">')
    parts.append("<h2>Overview</h2>")
    parts.append('<div class="stats">')
    parts.append(stat_card("Experiments", fmt_int(len(experiment_names))))
    parts.append(stat_card("Runs", fmt_int(len(all_stats))))
    parts.append(stat_card("Variants", fmt_int(len(variant_stats))))
    parts.append(stat_card("Samples", fmt_int(total_samples)))
    parts.append(stat_card("Births / deaths", f"{fmt_int(total_births)} / {fmt_int(total_deaths)}",
                           "summed across sampled windows"))
    parts.append(stat_card("Extinctions", fmt_int(total_extinct), f"{fmt(extinction_rate * 100, 1)}% of runs"))
    parts.append("</div>")

    overview_rows = []
    for name in experiment_names:
        stats = by_experiment.get(name, [])
        summary = summaries.get(name)
        variant_names = sorted({s.variant for s in stats}, key=_variant_key)
        seeds = sorted({s.seed for s in stats})
        if summary is None:
            source = _status_pill("summary.json missing", "warn")
        elif "_error" in summary:
            source = _status_pill("summary.json invalid", "bad")
        else:
            source = _status_pill("summary.json ok", "ok")
        ticks = summary.get("ticks") if isinstance(summary, dict) else None
        overview_rows.append([
            name,
            fmt_int(len(stats)),
            ", ".join(variant_names) or "n/a",
            fmt_int(len(seeds)),
            fmt_int(ticks),
            fmt(_mean(s.final_population for s in stats), 1),
            f"{fmt(_extinction_rate(stats) * 100, 1)}%" if stats else "n/a",
            source,
        ])
    if not experiment_names:
        overview_rows.append(["n/a"] * 8)
    parts.append(
        table(
            ["Experiment", "Runs", "Variants", "Seeds", "Ticks", "Mean final pop", "Extinction rate", "Summary"],
            overview_rows,
        )
    )
    parts.append("</section>")

    if not all_stats:
        parts.append('<section id="empty-state"><h2>No run data</h2><p>')
        parts.append(
            "No CSV files with the <code>lab_runner</code> header were found under "
            f"<code>{esc(root_label)}</code>. Run an experiment first, for example "
            "<code>powershell -ExecutionPolicy Bypass -File scripts/lab_experiment.ps1 -Config tiny</code>."
        )
        parts.append("</p></section>")

    # ----- per-seed line charts ---------------------------------------------
    def chart_grid(kind):
        blocks = []
        for experiment in experiment_names:
            grouped: dict[str, list[RunStats]] = {}
            for stats in by_experiment.get(experiment, []):
                grouped.setdefault(stats.variant, []).append(stats)
            variant_names = sorted(grouped, key=_variant_key)[:MAX_VARIANT_CHARTS]
            for variant in variant_names:
                items = sorted(grouped[variant], key=lambda r: r.seed)
                series = []
                items_legend = []
                for index, stats in enumerate(items):
                    color = PALETTE[index % len(PALETTE)]
                    if kind == "population":
                        points = stats.points_population
                        y_label = "population"
                    else:
                        points = stats.points_energy
                        y_label = "mean energy"
                    series.append({"label": f"seed {stats.seed}", "color": color, "points": points})
                    items_legend.append((f"seed {stats.seed}", color, False))
                blocks.append(
                    '<figure class="chart-card">'
                    f'<figcaption><span>{esc(experiment)} / {esc(variant)}</span>'
                    f'<span class="muted">{len(items)} run(s)</span></figcaption>'
                    + line_chart(series, y_label=y_label, aria=f"{kind} per seed for {experiment} {variant}")
                    + legend(items_legend)
                    + "</figure>"
                )
        if not blocks:
            blocks.append('<p class="muted">No per-run series to plot.</p>')
        return "".join(blocks)

    parts.append('<section id="population"><h2>Population per seed</h2>')
    parts.append('<p class="section-note">One line per seed; a line that stops early means the run is shorter or was truncated.</p>')
    parts.append('<div class="chart-grid">' + chart_grid("population") + "</div></section>")

    parts.append('<section id="energy"><h2>Mean energy per seed</h2>')
    parts.append('<p class="section-note">Upward slopes are the primary signal of lifetime learning. Missing or non-finite samples are skipped.</p>')
    parts.append('<div class="chart-grid">' + chart_grid("energy") + "</div></section>")

    # ----- births / deaths per seed -----------------------------------------
    parts.append('<section id="reproduction"><h2>Births and deaths per seed</h2>')
    parts.append('<p class="section-note">Totals over every sampled window. Live runs should show both; a rising death-only run is collapsing.</p>')
    birth_blocks = []
    for experiment in experiment_names:
        grouped: dict[str, list[RunStats]] = {}
        for stats in by_experiment.get(experiment, []):
            grouped.setdefault(stats.variant, []).append(stats)
        for variant in sorted(grouped, key=_variant_key)[:MAX_VARIANT_CHARTS]:
            items = sorted(grouped[variant], key=lambda r: r.seed)
            birth_blocks.append(
                '<figure class="chart-card">'
                f'<figcaption><span>{esc(experiment)} / {esc(variant)}</span>'
                f'<span class="muted">totals</span></figcaption>'
                + grouped_bar_chart(
                    [f"seed {s.seed}" for s in items],
                    [
                        {"label": "births", "color": "#4b8f5a", "values": [s.births for s in items]},
                        {"label": "deaths", "color": "#b5473f", "values": [s.deaths for s in items]},
                    ],
                    y_label="events",
                    aria=f"births and deaths per seed for {experiment} {variant}",
                )
                + "</figure>"
            )
    if not birth_blocks:
        birth_blocks.append('<p class="muted">No run data.</p>')
    parts.append('<div class="chart-grid">' + "".join(birth_blocks) + "</div>")
    seed_rows = []
    for stats in sorted(all_stats, key=lambda r: (r.experiment, _variant_key(r.variant), r.seed)):
        seed_rows.append([
            stats.experiment, stats.variant, fmt_int(stats.seed),
            fmt_int(stats.births), fmt_int(stats.deaths),
            fmt_int(stats.final_population), fmt_int(stats.peak_population),
        ])
    parts.append(
        table(
            ["Experiment", "Variant", "Seed", "Births", "Deaths", "Final pop", "Peak pop"],
            seed_rows,
            caption="Per-seed reproduction totals",
        )
    )
    parts.append("</section>")

    # ----- variant comparison ------------------------------------------------
    parts.append('<section id="variants"><h2>Variant comparison</h2>')
    parts.append('<p class="section-note">Aggregated per experiment so conditions with different worlds are not mixed. '
                 'Error bars are not drawn; the table below lists the spread.</p>')
    if variant_stats:
        comparison_blocks = []
        for experiment in experiment_names:
            items = [v for v in variant_stats if v.experiment == experiment]
            if not items:
                continue
            labels = [v.variant for v in items]
            comparison_blocks.append(
                '<figure class="chart-card">'
                f'<figcaption><span>{esc(experiment)}</span><span class="muted">mean final population</span></figcaption>'
                + h_bar_chart(list(zip(labels, [v.mean_final_population for v in items])),
                              digits=1, aria=f"mean final population for {experiment}")
                + "</figure>"
            )
            comparison_blocks.append(
                '<figure class="chart-card">'
                f'<figcaption><span>{esc(experiment)}</span><span class="muted">mean final energy</span></figcaption>'
                + h_bar_chart(list(zip(labels, [v.mean_final_energy for v in items])),
                              digits=2, aria=f"mean final energy for {experiment}")
                + "</figure>"
            )
            comparison_blocks.append(
                '<figure class="chart-card">'
                f'<figcaption><span>{esc(experiment)}</span><span class="muted">extinction rate</span></figcaption>'
                + h_bar_chart([(v.variant, v.extinction_rate * 100) for v in items],
                              value_label="%", digits=1, aria=f"extinction rate for {experiment}")
                + "</figure>"
            )
            comparison_blocks.append(
                '<figure class="chart-card">'
                f'<figcaption><span>{esc(experiment)}</span><span class="muted">events per run</span></figcaption>'
                + grouped_bar_chart(
                    labels,
                    [
                        {"label": "births", "color": "#4b8f5a",
                         "values": [v.mean_births for v in items]},
                        {"label": "deaths", "color": "#b5473f",
                         "values": [v.mean_deaths for v in items]},
                    ],
                    y_label="mean events",
                    aria=f"mean births and deaths per variant for {experiment}",
                )
                + "</figure>"
            )
        parts.append('<div class="chart-grid">' + "".join(comparison_blocks) + "</div>")
    else:
        fallback_blocks = []
        for experiment in experiment_names:
            summary = summaries.get(experiment) or {}
            rows = _summary_variant_rows(summary)
            if not rows:
                continue
            fallback_blocks.append(
                '<figure class="chart-card">'
                f'<figcaption><span>{esc(experiment)}</span>'
                '<span class="muted">from summary.json</span></figcaption>'
                + h_bar_chart([(row["variant"], row["mean_final_population"]) for row in rows],
                              digits=1, aria=f"mean final population for {experiment} from summary")
                + "</figure>"
            )
        if fallback_blocks:
            parts.append('<p class="section-note">No run CSVs were found; these bars come from '
                         "<code>summary.json</code> only.</p>")
            parts.append('<div class="chart-grid">' + "".join(fallback_blocks) + "</div>")
        else:
            parts.append('<p class="muted">No variant aggregates available.</p>')

    variant_rows = []
    for item in variant_stats:
        variant_rows.append([
            item.experiment, item.variant, fmt_int(len(item.runs)),
            f"{fmt(item.mean_final_population, 1)} +/- {fmt(item.std_final_population, 1)}",
            fmt(item.mean_final_energy, 2),
            f"{fmt(item.mean_learning_delta, 2)}",
            f"{item.extinctions}/{len(item.runs)} ({fmt(item.extinction_rate * 100, 1)}%)",
            f"{fmt(item.mean_births, 1)} / {fmt(item.mean_deaths, 1)}",
        ])
    parts.append(
        table(
            ["Experiment", "Variant", "Runs", "Final pop (mean +/- std)", "Final energy",
             "Learning delta", "Extinctions", "Births / deaths (mean)"],
            variant_rows,
            caption="Variant aggregates",
        )
    )
    parts.append("</section>")

    # ----- learning curves ---------------------------------------------------
    parts.append('<section id="learning"><h2>Learning curves</h2>')
    parts.append(
        '<p class="section-note">Mean energy bucketed over normalised run progress '
        f"({CURVE_BUCKETS} buckets). Each run contributes at its own pace, so runs of "
        "different lengths stay comparable. A rising late section suggests learning; "
        "a flat or falling curve does not.</p>"
    )
    curve_blocks = []
    for experiment in experiment_names:
        items = [v for v in variant_stats if v.experiment == experiment]
        if not items:
            continue
        series = []
        legend_items = []
        for index, item in enumerate(items):
            buckets = learning_curve(item.runs, CURVE_BUCKETS)
            points = [(point["progress"], point["mean_energy"]) for point in buckets
                      if point["mean_energy"] is not None]
            color = PALETTE[index % len(PALETTE)]
            series.append({"label": item.variant, "color": color, "points": points})
            legend_items.append((item.variant, color, False))
        curve_blocks.append(
            '<figure class="chart-card wide">'
            f'<figcaption><span>{esc(experiment)}</span><span class="muted">mean energy vs run progress</span></figcaption>'
            + line_chart(series, y_label="mean energy", x_label="run progress (0-1)",
                         aria=f"learning curves for {experiment}")
            + legend(legend_items)
            + "</figure>"
        )
    if curve_blocks:
        parts.append('<div class="chart-grid">' + "".join(curve_blocks) + "</div>")
    else:
        parts.append('<p class="muted">No energy samples to build learning curves.</p>')
    curve_rows = []
    for item in variant_stats:
        curve_rows.append([
            item.experiment, item.variant,
            fmt(item.mean_final_energy, 3),
            fmt(_mean(r.early_energy for r in item.runs), 3),
            fmt(_mean(r.late_energy for r in item.runs), 3),
            fmt(item.mean_learning_delta, 3),
            Raw(_delta_pill(item.mean_learning_delta)),
        ])
    parts.append(
        table(
            ["Experiment", "Variant", "Final energy", "Early window", "Late window", "Delta", "Signal"],
            curve_rows,
            caption="Learning windows (first vs last 25% of each run)",
        )
    )
    parts.append("</section>")

    # ----- extinctions -------------------------------------------------------
    parts.append('<section id="extinctions"><h2>Extinction table</h2>')
    parts.append('<p class="section-note">A run is extinct when its last sample has population 0 '
                 'or the <code>extinct</code> flag is set. Runs that ended early are marked '
                 "<em>truncated</em> only when a longer run exists for the same variant.</p>")
    longest = {}
    for stats in all_stats:
        key = (stats.experiment, stats.variant)
        longest[key] = max(longest.get(key, 0), stats.last_tick)
    extinction_rows = []
    ordered = sorted(all_stats, key=lambda r: (not r.extinct, r.experiment, _variant_key(r.variant), r.seed))
    for stats in ordered:
        note = "extinct" if stats.extinct else "survived"
        if stats.samples == 0:
            note = "no samples"
        elif stats.last_tick < longest.get((stats.experiment, stats.variant), 0):
            note = note + ", truncated"
        extinction_rows.append([
            stats.experiment, stats.variant, fmt_int(stats.seed),
            fmt_int(stats.final_population), fmt_int(stats.peak_population),
            fmt_int(stats.last_tick),
            Raw(_outcome_pill(note)),
        ])
    parts.append(
        table(
            ["Experiment", "Variant", "Seed", "Final pop", "Peak pop", "Last tick", "Outcome"],
            extinction_rows,
            caption="All runs, extinct first",
        )
    )
    rate_rows = []
    for item in variant_stats:
        rate_rows.append([
            item.experiment, item.variant, fmt_int(len(item.runs)),
            fmt_int(item.extinctions), f"{fmt(item.extinction_rate * 100, 1)}%",
        ])
    parts.append(
        table(
            ["Experiment", "Variant", "Runs", "Extinctions", "Rate"],
            rate_rows,
            caption="Extinction rate per variant",
        )
    )
    parts.append("</section>")

    # ----- data quality ------------------------------------------------------
    parts.append('<section id="quality"><h2>Data quality</h2>')
    parts.append(
        f'<p class="section-note">{fmt_int(len(runs))} run CSV(s) parsed, '
        f"{fmt_int(skipped_rows)} row(s) skipped, {fmt_int(len(ignored))} non-run file(s) ignored. "
        "Summary files are optional: aggregates are recomputed from the CSVs so a stale or "
        "missing summary never hides new runs.</p>"
    )
    quality_rows = []
    for stats in sorted(all_stats, key=lambda r: r.run.rel_path):
        summary = summaries.get(stats.experiment)
        summary_state = "missing"
        if isinstance(summary, dict):
            summary_state = "invalid" if "_error" in summary else "ok"
        quality_rows.append([
            stats.experiment, stats.variant, fmt_int(stats.seed),
            Raw(f'<code class="path">{esc(stats.run.rel_path)}</code>'),
            fmt_int(stats.samples), fmt_int(stats.run.skipped_rows), summary_state,
        ])
    parts.append(
        table(
            ["Experiment", "Variant", "Seed", "File", "Samples", "Skipped rows", "summary.json"],
            quality_rows,
            caption="Parsed inputs",
        )
    )
    summary_rows = []
    for name in experiment_names:
        summary = summaries.get(name)
        if summary is None:
            summary_rows.append([name, _status_pill("missing", "warn"), "n/a", "n/a"])
        elif "_error" in summary:
            summary_rows.append([
                name, _status_pill("invalid", "bad"), "n/a", summary["_error"],
            ])
        else:
            ranking = summary.get("ranking")
            ranking_text = " > ".join(str(item) for item in ranking) if isinstance(ranking, list) else "n/a"
            runs_in_summary = summary.get("runs")
            if isinstance(runs_in_summary, list):
                runs_in_summary = len(runs_in_summary)
            else:
                runs_in_summary = _to_int(runs_in_summary)
            summary_rows.append([
                name, _status_pill("ok", "ok"),
                fmt_int(runs_in_summary), ranking_text,
            ])
    parts.append(
        table(
            ["Experiment", "summary.json", "Runs in summary", "Ranking (best first)"],
            summary_rows,
            caption="Summary files",
        )
    )
    if ignored:
        shown = ignored[:40]
        more = f" (+{len(ignored) - len(shown)} more)" if len(ignored) > len(shown) else ""
        parts.append(
            '<details class="ignored"><summary>Ignored files'
            f"{more}</summary><ul>"
            + "".join(f"<li><code>{esc(item)}</code></li>" for item in shown)
            + "</ul></details>"
        )
    parts.append("</section>")

    parts.append(
        '<footer class="page-foot"><p>Generated by <code>tools/lab_dashboard.py</code>. '
        "Reproduce with <code>python tools/lab_dashboard.py --root "
        f"{esc(root_label)}</code>.</p></footer>"
    )
    parts.append("</body></html>")
    return "\n".join(parts)


def learning_curve(runs, buckets=CURVE_BUCKETS):
    buckets = max(1, min(int(buckets), 64))
    sums = [0.0] * buckets
    counts = [0] * buckets
    for stats in runs:
        samples = stats.run.samples
        total = len(samples)
        if total == 0:
            continue
        for index, sample in enumerate(samples):
            energy = _finite(sample.mean_energy)
            if energy is None:
                continue
            fraction = 0.0 if total == 1 else index / (total - 1)
            bucket = min(int(fraction * buckets), buckets - 1)
            sums[bucket] += energy
            counts[bucket] += 1
    return [
        {
            "progress": (index + 0.5) / buckets,
            "mean_energy": (sums[index] / counts[index]) if counts[index] else None,
            "samples": counts[index],
        }
        for index in range(buckets)
    ]


def _delta_pill(delta):
    value = _finite(delta)
    if value is None:
        return '<span class="pill muted">n/a</span>'
    if abs(value) < 1e-9:
        return '<span class="pill">flat</span>'
    if value > 0:
        return f'<span class="pill ok">+{esc(fmt(value, 3))}</span>'
    return f'<span class="pill bad">{esc(fmt(value, 3))}</span>'


def _outcome_pill(note):
    if note.startswith("extinct"):
        return f'<span class="pill bad">{esc(note)}</span>'
    if "truncated" in note or "no samples" in note:
        return f'<span class="pill warn">{esc(note)}</span>'
    return f'<span class="pill ok">{esc(note)}</span>'


_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; padding: 0 24px 48px; background: #f4f6f8; color: #1d252c;
  font: 15px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
.page-head { max-width: 1180px; margin: 0 auto; padding: 32px 0 8px; }
h1 { font-size: 30px; margin: 0 0 6px; letter-spacing: -0.02em; }
h1 .muted { font-weight: 400; color: #5f6b73; }
h2 { font-size: 21px; margin: 0 0 6px; }
h3 { font-size: 16px; margin: 22px 0 8px; }
.lede { max-width: 780px; color: #3c4852; margin: 0 0 14px; }
.muted { color: #6b7780; }
code { font-family: "Cascadia Mono", Consolas, "SF Mono", monospace; font-size: 0.92em;
  background: #e9edf1; padding: 1px 5px; border-radius: 4px; }
.toc { display: flex; flex-wrap: wrap; gap: 6px 18px; padding: 12px 0; border-top: 1px solid #dbe1e6;
  border-bottom: 1px solid #dbe1e6; margin-bottom: 8px; }
.toc a { color: #235c94; text-decoration: none; font-weight: 600; font-size: 14px; }
.toc a:hover { text-decoration: underline; }
section { max-width: 1180px; margin: 26px auto 0; background: #fff; border: 1px solid #dde3e8;
  border-radius: 10px; padding: 22px 24px 24px; }
.section-note { color: #4d5a63; max-width: 900px; margin: 4px 0 16px; font-size: 14px; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 14px 0 18px; }
.stat { background: #f7f9fb; border: 1px solid #e3e8ed; border-radius: 8px; padding: 12px 14px; }
.stat-label { font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: #63707a; }
.stat-value { font-size: 24px; font-weight: 650; font-variant-numeric: tabular-nums; margin-top: 2px; }
.stat-detail { font-size: 12px; color: #6b7780; margin-top: 2px; }
.chart-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(430px, 1fr)); gap: 16px; }
.chart-card { margin: 0; border: 1px solid #e3e8ed; border-radius: 8px; padding: 10px 12px 8px; background: #fff; }
.chart-card.wide { grid-column: 1 / -1; }
.chart-card figcaption { display: flex; justify-content: space-between; gap: 10px; font-size: 13px;
  font-weight: 600; color: #2b3640; margin-bottom: 4px; }
.chart { display: block; width: 100%; height: auto; }
.chart .grid { stroke: #e6ebf0; stroke-width: 1; }
.chart .axis { stroke: #9aa5ae; stroke-width: 1; }
.chart .zero { stroke: #c6ced5; stroke-width: 1; stroke-dasharray: 3 3; }
.chart .tick { fill: #63707a; font-size: 10.5px; }
.chart .axis-label { fill: #4d5a63; font-size: 10.5px; }
.chart .series { stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.chart .dot { opacity: 0.75; }
.chart .value { fill: #3c4852; font-size: 11px; font-variant-numeric: tabular-nums; }
.chart .empty-label { fill: #7a858e; font-size: 12px; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 14px; padding: 6px 2px 0; font-size: 12px; color: #4d5a63; }
.legend-item { display: inline-flex; align-items: center; gap: 5px; }
.swatch { width: 12px; height: 4px; border-radius: 2px; display: inline-block; }
.table-wrap { overflow-x: auto; margin-top: 12px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
caption { text-align: left; font-size: 12.5px; color: #63707a; padding: 10px 0 6px; }
th, td { padding: 6px 10px; border-bottom: 1px solid #e8edf1; text-align: left; white-space: nowrap; }
th { background: #f3f6f8; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: #55626c; }
tbody tr:hover { background: #f8fafb; }
td.empty { color: #7a858e; font-style: italic; }
.path { font-size: 12px; }
.pill { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 11.5px;
  font-weight: 600; background: #eef1f4; color: #43505a; }
.pill.ok { background: #e4f2e8; color: #22683a; }
.pill.warn { background: #fbf0da; color: #7a5410; }
.pill.bad { background: #fbe6e4; color: #8c2f27; }
.pill.muted { background: #eef1f4; color: #6b7780; }
details.ignored { margin-top: 16px; font-size: 13px; color: #4d5a63; }
details.ignored summary { cursor: pointer; font-weight: 600; }
.page-foot { max-width: 1180px; margin: 22px auto 0; color: #6b7780; font-size: 12.5px; }
@media (max-width: 560px) {
  body { padding: 0 12px 32px; }
  section { padding: 16px; }
  .chart-grid { grid-template-columns: 1fr; }
}
"""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def render(root: Path, out: Path, title: str | None = None) -> str:
    runs, summaries, ignored, skipped_rows = discover(root, skip_paths=(out,))
    report = build_report(
        root, runs, summaries, ignored, skipped_rows, title or root.name or "lab results"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8", newline="\n")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a static HTML dashboard for Genesis lab CSVs."
    )
    parser.add_argument("--root", default="lab_out", help="results tree to scan (default: lab_out)")
    parser.add_argument("--out", default=None, help="output HTML (default: <root>/report.html)")
    parser.add_argument("--title", default=None, help="report title (default: root folder name)")
    args = parser.parse_args(argv)

    root = Path(args.root)
    out = Path(args.out) if args.out else root / "report.html"
    try:
        report = render(root, out, args.title)
    except OSError as error:
        print(f"lab_dashboard: {error}", file=sys.stderr)
        return 1

    runs, summaries, _ignored, _skipped = discover(root, skip_paths=(out,))
    experiments = sorted({run.experiment for run in runs} | set(summaries))
    print(
        f"lab dashboard: {len(experiments)} experiment(s), {len(runs)} run(s) "
        f"-> {out} ({len(report):,} bytes)"
    )
    if not runs:
        print("lab dashboard: no run CSVs found; wrote an empty-state report", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
