#!/usr/bin/env python3
"""Tests for tools/import_assets.py.

Run from the repository root:

    python tools/test_import_assets.py
    python -m unittest tools.test_import_assets  # if tools is on sys.path

The tests build tiny synthetic manifests and PNGs in a temp directory so they
do not depend on the repository's generated art, except for one integration
test that runs the real fixtures against the real 5,938-entry manifest.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import import_assets as ia  # noqa: E402


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------


def blank(width: int, height: int) -> bytearray:
    return bytearray(width * height * 4)


def draw(
    rgba: bytearray,
    width: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    colour: tuple,
) -> None:
    pixel = bytes(colour if len(colour) == 4 else (*colour, 255))
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            offset = (y * width + x) * 4
            rgba[offset : offset + 4] = pixel


def write_png(
    path: Path,
    width: int,
    height: int,
    rgba: bytearray,
    text: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(ia.encode_png(width, height, bytes(rgba), text=text))


def icon_rgba(colour: tuple = (255, 128, 0)) -> bytearray:
    """A valid 16x16 icon: transparent 4px margin, 5 visible colours."""

    rgba = blank(16, 16)
    draw(rgba, 16, 4, 4, 11, 11, (32, 32, 40))
    draw(rgba, 16, 5, 5, 10, 10, colour)
    draw(rgba, 16, 6, 6, 8, 8, (255, 240, 200))
    draw(rgba, 16, 7, 7, 8, 8, (255, 255, 255))
    draw(rgba, 16, 9, 5, 10, 6, (0, 0, 0))
    return rgba


def building_rgba(colour: tuple = (180, 140, 90)) -> bytearray:
    rgba = blank(32, 32)
    draw(rgba, 32, 2, 6, 29, 29, (90, 60, 40))
    draw(rgba, 32, 3, 7, 28, 28, colour)
    draw(rgba, 32, 12, 20, 19, 29, (70, 45, 30))
    draw(rgba, 32, 6, 10, 11, 15, (120, 180, 220))
    draw(rgba, 32, 20, 10, 25, 15, (240, 220, 140))
    return rgba


def deer_strip() -> bytearray:
    """A valid 2-frame 18x16 strip, 36x16 total."""

    rgba = blank(36, 16)
    for frame in range(2):
        ox = frame * 18
        draw(rgba, 36, ox + 3, 5, ox + 13, 12, (150, 104, 62))
        draw(rgba, 36, ox + 11, 3, ox + 14, 7, (150, 104, 62))
        draw(rgba, 36, ox + 4, 13, ox + 5, 14, (110, 72, 42))
        draw(rgba, 36, ox + 11, 13, ox + 12, 14, (110, 72, 42))
        draw(rgba, 36, ox + 12, 4, ox + 12, 4, (20, 20, 20))
    return rgba


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------


def entry(
    entry_id: str,
    size: tuple,
    frames: int = 1,
    sheet: str = "",
) -> dict:
    category = entry_id.split("/")[0]
    return {
        "id": entry_id,
        "category": category,
        "size": list(size),
        "frames": frames,
        "sheet": sheet,
        "status": "missing",
        "source": "tests",
    }


MINI_SHEETS = [
    {"name": "ui_icons_planned", "cell": [16, 16]},
    {"name": "wildlife", "cell": [18, 16]},
    {"name": "building_variants", "cell": [32, 32]},
    {"name": "humanoid_parts", "cell": [20, 24]},
]

MINI_ENTRIES = [
    entry("ui/view/solar_system", (16, 16), sheet="ui_icons_planned"),
    entry("animal/deer", (18, 16), frames=2, sheet="wildlife"),
    entry("building/hearth/hide/timberland/humble", (32, 32), sheet="building_variants"),
    entry("tool/stone_and_fire/forager", (16, 22), frames=4, sheet="humanoid_parts"),
]


def write_manifest(path: Path, entries=None, sheets=None, summary=None) -> Path:
    data = {
        "schema_version": 1,
        "generated_by": "tests",
        "entries": entries if entries is not None else MINI_ENTRIES,
        "sheets": sheets if sheets is not None else MINI_SHEETS,
    }
    if summary is not None:
        data["summary"] = summary
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class ImportTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="ai_import_")
        self.root = Path(self.tmp.name)
        self.input = self.root / "in"
        self.out = self.root / "out"
        self.input.mkdir()
        self.manifest = write_manifest(self.root / "manifest.json")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_import(self, *flags: str, manifest: Path | None = None):
        argv = [
            "--input",
            str(self.input),
            "--out",
            str(self.out),
            "--manifest",
            str(manifest or self.manifest),
            *flags,
        ]
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = ia.main(argv)
        report_path = self.out / ia.REPORT_NAME
        report = None
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))
        return code, report, stdout.getvalue(), stderr.getvalue()

    def reject_reason(self, report: dict) -> str:
        self.assertEqual(len(report["failures"]), 1, report)
        return " ".join(report["failures"][0]["errors"])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class ValidImportTests(ImportTestCase):
    def test_accepts_valid_icon(self) -> None:
        write_png(self.input / "ui__view__solar_system.png", 16, 16, icon_rgba())
        code, report, _, _ = self.run_import()

        self.assertEqual(code, 0)
        self.assertEqual(report["counts"]["ok"], 1)
        asset = report["assets"]["ui/view/solar_system"]
        self.assertEqual(asset["status"], "ok")
        self.assertEqual(asset["colours"], 5)
        self.assertEqual(asset["size"], [16, 16])
        self.assertEqual(asset["output_size"], [16, 16])
        self.assertEqual(len(asset["sha256"]), 64)
        self.assertEqual(asset["path"], "ui/view/solar_system.png")
        self.assertTrue((self.out / "ui" / "view" / "solar_system.png").is_file())

    def test_accepts_nested_folder_names(self) -> None:
        path = self.input / "ui" / "view" / "solar_system.png"
        write_png(path, 16, 16, icon_rgba())
        code, report, _, _ = self.run_import()
        self.assertEqual(code, 0)
        self.assertIn("ui/view/solar_system", report["assets"])

    def test_accepts_valid_multiframe_strip(self) -> None:
        write_png(self.input / "animal__deer.png", 36, 16, deer_strip())
        code, report, _, _ = self.run_import()
        self.assertEqual(code, 0)
        asset = report["assets"]["animal/deer"]
        self.assertEqual(asset["frames"], 2)
        self.assertEqual(asset["output_size"], [36, 16])
        decoded = ia.decode_png_stdlib(self.out / "animal" / "deer.png")
        self.assertEqual((decoded.width, decoded.height), (36, 16))

    def test_dry_run_writes_nothing(self) -> None:
        write_png(self.input / "ui__view__solar_system.png", 16, 16, icon_rgba())
        code, report, stdout, _ = self.run_import("--dry-run")
        self.assertEqual(code, 0)
        self.assertIsNone(report)
        self.assertFalse(self.out.exists())
        self.assertIn("Dry run", stdout)

    def test_pads_frames_to_sheet_cell(self) -> None:
        # 16x22 content x 4 frames in a 20x24 cell -> 80x24 output strip.
        rgba = blank(64, 22)
        for frame in range(4):
            ox = frame * 16
            draw(rgba, 64, ox + 2, 2, ox + 5, 5, (255, 128, 0))
            draw(rgba, 64, ox + 8, 10, ox + 12, 13, (0, 128, 255))
        write_png(self.input / "tool__stone_and_fire__forager.png", 64, 22, rgba)

        code, report, _, _ = self.run_import("--pad-to-cell")
        self.assertEqual(code, 0)
        asset = report["assets"]["tool/stone_and_fire/forager"]
        self.assertEqual(asset["output_size"], [80, 24])
        self.assertTrue(any("padded" in warning for warning in asset["warnings"]))

        decoded = ia.decode_png_stdlib(self.out / "tool" / "stone_and_fire" / "forager.png")
        self.assertEqual((decoded.width, decoded.height), (80, 24))
        # Frame 0 content sits at cell offset (2, 1), plus its own (2, 2) inset.
        offset = (3 * 80 + 4) * 4
        self.assertEqual(tuple(decoded.rgba[offset : offset + 4]), (255, 128, 0, 255))

    def test_downscale_nearest(self) -> None:
        rgba = blank(64, 64)
        draw(rgba, 64, 8, 8, 55, 55, (40, 80, 120))
        draw(rgba, 64, 20, 20, 43, 43, (240, 200, 80))
        write_png(self.input / "building__hearth__hide__timberland__humble.png", 64, 64, rgba)

        code, report, _, _ = self.run_import("--downscale")
        self.assertEqual(code, 0)
        asset = report["assets"]["building/hearth/hide/timberland/humble"]
        self.assertEqual(asset["output_size"], [32, 32])
        self.assertTrue(any("downscaled 64x64" in warning for warning in asset["warnings"]))

        first = (self.out / "building" / "hearth" / "hide" / "timberland" / "humble.png").read_bytes()
        decoded = ia.decode_png_stdlib(self.out / "building" / "hearth" / "hide" / "timberland" / "humble.png")
        self.assertEqual((decoded.width, decoded.height), (32, 32))
        self.assertEqual(first, ia.encode_png(32, 32, bytes(decoded.rgba)))


class RejectionTests(ImportTestCase):
    def test_rejects_wrong_size(self) -> None:
        write_png(self.input / "ui__view__solar_system.png", 8, 8, blank(8, 8))
        code, report, _, _ = self.run_import()
        self.assertEqual(code, 1)
        self.assertIn("wrong size", self.reject_reason(report))
        self.assertIn("expected 16x16", self.reject_reason(report))

    def test_rejects_wrong_strip_width(self) -> None:
        write_png(self.input / "animal__deer.png", 18, 16, deer_strip()[: 18 * 16 * 4])
        code, report, _, _ = self.run_import()
        self.assertEqual(code, 1)
        self.assertIn("expected 36x16", self.reject_reason(report))

    def test_rejects_opaque_image(self) -> None:
        rgba = bytearray(b"\xff\x00\x00\xff" * (16 * 16))
        write_png(self.input / "ui__view__solar_system.png", 16, 16, rgba)
        code, report, _, _ = self.run_import()
        self.assertEqual(code, 1)
        self.assertIn("fully opaque", self.reject_reason(report))

    def test_rejects_empty_alpha(self) -> None:
        write_png(self.input / "ui__view__solar_system.png", 16, 16, blank(16, 16))
        code, report, _, _ = self.run_import()
        self.assertEqual(code, 1)
        self.assertIn("no visible pixels", self.reject_reason(report))

    def test_rejects_oversized_without_flag(self) -> None:
        rgba = blank(32, 32)
        draw(rgba, 32, 1, 1, 30, 30, (10, 20, 30))
        write_png(self.input / "ui__view__solar_system.png", 32, 32, rgba)
        code, report, _, _ = self.run_import()
        self.assertEqual(code, 1)
        self.assertIn("oversized", self.reject_reason(report))
        self.assertIn("--downscale", self.reject_reason(report))

    def test_rejects_non_png(self) -> None:
        (self.input / "ui__view__solar_system.png").write_bytes(b"not a png")
        code, report, _, _ = self.run_import()
        self.assertEqual(code, 1)
        self.assertIn("PNG", self.reject_reason(report))

    def test_rejects_watermark_metadata(self) -> None:
        path = self.input / "ui__view__solar_system.png"
        write_png(path, 16, 16, icon_rgba(), text={"Comment": "Preview - Shutterstock"})
        code, report, _, _ = self.run_import()
        self.assertEqual(code, 1)
        self.assertIn("watermark metadata", self.reject_reason(report))
        self.assertIn("shutterstock", self.reject_reason(report))

    def test_accepts_benign_metadata(self) -> None:
        path = self.input / "ui__view__solar_system.png"
        write_png(path, 16, 16, icon_rgba(), text={"Software": "Aseprite"})
        code, _, _, _ = self.run_import()
        self.assertEqual(code, 0)

    def test_rejects_unmatched_filename(self) -> None:
        write_png(self.input / "mystery_sprite.png", 16, 16, icon_rgba())
        code, report, _, _ = self.run_import()
        self.assertEqual(code, 1)
        self.assertIsNone(report["failures"][0]["id"])
        self.assertIn("does not match any manifest id", self.reject_reason(report))

    def test_rejects_duplicate_id(self) -> None:
        write_png(self.input / "ui__view__solar_system.png", 16, 16, icon_rgba())
        write_png(self.input / "ui" / "view" / "solar_system.png", 16, 16, icon_rgba())
        code, report, _, _ = self.run_import()
        self.assertEqual(code, 1)
        self.assertEqual(len(report["assets"]), 1)
        self.assertEqual(len(report["failures"]), 1)
        self.assertIn("duplicate id", self.reject_reason(report))

    def test_padding_warning_and_strict_mode(self) -> None:
        rgba = blank(32, 32)
        draw(rgba, 32, 0, 4, 8, 20, (120, 80, 40))  # touches the left edge
        write_png(self.input / "building__hearth__hide__timberland__humble.png", 32, 32, rgba)

        code, report, _, _ = self.run_import()
        self.assertEqual(code, 0)
        asset = report["assets"]["building/hearth/hide/timberland/humble"]
        self.assertEqual(asset["status"], "warn")
        self.assertTrue(any("touches the frame edge" in warning for warning in asset["warnings"]))

        code, report, _, _ = self.run_import("--strict")
        self.assertEqual(code, 1)
        self.assertIn("strict", self.reject_reason(report))


class PaletteTests(ImportTestCase):
    def _many_colour_building(self) -> bytearray:
        rgba = blank(32, 32)
        for index in range(40):
            x = 2 + (index % 8) * 3
            y = 2 + (index // 8) * 3
            draw(rgba, 32, x, y, x + 1, y + 1, (index * 5, 255 - index * 4, index * 3))
        return rgba

    def test_reports_palette_above_limit(self) -> None:
        write_png(
            self.input / "building__hearth__hide__timberland__humble.png",
            32,
            32,
            self._many_colour_building(),
        )
        code, report, _, _ = self.run_import()
        self.assertEqual(code, 0)
        asset = report["assets"]["building/hearth/hide/timberland/humble"]
        self.assertEqual(asset["status"], "warn")
        self.assertEqual(asset["colours"], 40)
        self.assertTrue(any("40 colours" in warning for warning in asset["warnings"]))

    def test_quantize_respects_limit(self) -> None:
        write_png(
            self.input / "building__hearth__hide__timberland__humble.png",
            32,
            32,
            self._many_colour_building(),
        )
        code, report, _, _ = self.run_import("--quantize", "--max-colours", "8")
        self.assertEqual(code, 0)
        asset = report["assets"]["building/hearth/hide/timberland/humble"]
        self.assertLessEqual(asset["colours"], 8)
        self.assertTrue(any("quantised" in warning for warning in asset["warnings"]))


class DeterminismTests(ImportTestCase):
    def test_same_input_same_bytes(self) -> None:
        write_png(self.input / "ui__view__solar_system.png", 16, 16, icon_rgba())
        write_png(self.input / "animal__deer.png", 36, 16, deer_strip())

        code, _, _, _ = self.run_import()
        self.assertEqual(code, 0)
        first_report = (self.out / ia.REPORT_NAME).read_bytes()
        first_icon = (self.out / "ui" / "view" / "solar_system.png").read_bytes()
        first_deer = (self.out / "animal" / "deer.png").read_bytes()

        second_out = self.root / "out2"
        argv = [
            "--input", str(self.input),
            "--out", str(second_out),
            "--manifest", str(self.manifest),
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            code = ia.main(argv)
        self.assertEqual(code, 0)

        self.assertEqual(first_report, (second_out / ia.REPORT_NAME).read_bytes())
        self.assertEqual(first_icon, (second_out / "ui" / "view" / "solar_system.png").read_bytes())
        self.assertEqual(first_deer, (second_out / "animal" / "deer.png").read_bytes())

    def test_report_paths_are_relative_to_report(self) -> None:
        write_png(self.input / "ui__view__solar_system.png", 16, 16, icon_rgba())
        self.run_import()
        report = json.loads((self.out / ia.REPORT_NAME).read_text(encoding="utf-8"))
        path = report["assets"]["ui/view/solar_system"]["path"]
        self.assertEqual(path, "ui/view/solar_system.png")
        self.assertFalse(Path(path).is_absolute())
        self.assertTrue((self.out / path).is_file())


class BadManifestTests(ImportTestCase):
    def test_missing_manifest(self) -> None:
        code, report, _, stderr = self.run_import(manifest=self.root / "nope.json")
        self.assertEqual(code, 2)
        self.assertIsNone(report)
        self.assertIn("bad manifest", stderr)

    def test_invalid_json(self) -> None:
        bad = self.root / "bad.json"
        bad.write_text("{ not json", encoding="utf-8")
        code, report, _, stderr = self.run_import(manifest=bad)
        self.assertEqual(code, 2)
        self.assertIsNone(report)
        self.assertIn("not valid UTF-8 JSON", stderr)

    def test_missing_entries(self) -> None:
        bad = self.root / "bad.json"
        bad.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
        code, _, _, stderr = self.run_import(manifest=bad)
        self.assertEqual(code, 2)
        self.assertIn("entries", stderr)

    def test_duplicate_ids(self) -> None:
        duplicate = [MINI_ENTRIES[0], dict(MINI_ENTRIES[0])]
        bad = write_manifest(self.root / "bad.json", entries=duplicate)
        code, _, _, stderr = self.run_import(manifest=bad)
        self.assertEqual(code, 2)
        self.assertIn("duplicate entry id", stderr)

    def test_summary_mismatch(self) -> None:
        bad = write_manifest(
            self.root / "bad.json",
            summary={"entry_count": 99},
        )
        code, _, _, stderr = self.run_import(manifest=bad)
        self.assertEqual(code, 2)
        self.assertIn("entry_count", stderr)

    def test_unsafe_id(self) -> None:
        bad_entry = entry("../escape", (16, 16))
        bad = write_manifest(self.root / "bad.json", entries=[bad_entry])
        code, _, _, stderr = self.run_import(manifest=bad)
        self.assertEqual(code, 2)
        self.assertIn("unsafe entry id", stderr)


class StdlibDecoderTests(unittest.TestCase):
    def test_stdlib_decoder_matches_pillow(self) -> None:
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")

        with tempfile.TemporaryDirectory(prefix="ai_decode_") as tmp:
            path = Path(tmp) / "deer.png"
            write_png(path, 36, 16, deer_strip())
            via_pillow = ia.decode_png(path)
            via_stdlib = ia.decode_png_stdlib(path)

        self.assertEqual(
            (via_stdlib.width, via_stdlib.height),
            (via_pillow.width, via_pillow.height),
        )
        self.assertEqual(bytes(via_stdlib.rgba), bytes(via_pillow.rgba))

    def test_encoder_is_byte_stable(self) -> None:
        rgba = icon_rgba()
        first = ia.encode_png(16, 16, bytes(rgba))
        second = ia.encode_png(16, 16, bytes(rgba))
        self.assertEqual(first, second)
        # Stored deflate blocks make the bytes independent of zlib version.
        self.assertIn(b"\x78\x01", first)


class RealFixtureTests(unittest.TestCase):
    """The committed fixtures must import cleanly against the real manifest."""

    def test_real_fixtures_import(self) -> None:
        fixtures = ROOT / "tools" / "fixtures" / "ai_sample"
        manifest = ROOT / "design" / "atlas_manifest.json"
        self.assertTrue(fixtures.is_dir())
        self.assertTrue(manifest.is_file())

        with tempfile.TemporaryDirectory(prefix="ai_fixtures_") as tmp:
            out = Path(tmp) / "ai"
            argv = [
                "--input", str(fixtures),
                "--out", str(out),
                "--manifest", str(manifest),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                code = ia.main(argv)

            self.assertEqual(code, 0)
            report = json.loads((out / ia.REPORT_NAME).read_text(encoding="utf-8"))
            self.assertEqual(report["counts"]["total"], 3)
            self.assertEqual(report["counts"]["error"], 0)
            self.assertEqual(report["counts"]["ok"], 3)
            self.assertEqual(
                sorted(report["assets"]),
                [
                    "animal/deer",
                    "building/hearth/hide/timberland/humble",
                    "ui/view/solar_system",
                ],
            )
            for asset in report["assets"].values():
                self.assertEqual(len(asset["sha256"]), 64)
                self.assertLessEqual(asset["colours"], 16)
                self.assertTrue((out / asset["path"]).is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
