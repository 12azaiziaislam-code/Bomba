#!/usr/bin/env python3
"""Build the full bulk pixel-art pack from design/atlas_manifest.json.

The exporter is a deterministic Rust binary (src/bin/export_ai_assets.rs).
This wrapper renders every manifest id, runs the normal importer over the
result, and writes assets/ai/bulk/checksums.json so the exact pack can be
verified without committing ~30 MiB of PNG bytes.

Usage
-----
    python tools/build_bulk_assets.py                 # build into assets/ai/bulk
    python tools/build_bulk_assets.py --check         # build in a temp dir and compare
    python tools/build_bulk_assets.py --no-quantize   # keep source palettes (warn >16)
    python tools/build_bulk_assets.py --out build/pack

`--check` rebuilds the pack in a temporary directory and fails if any hash or
dimension differs from the committed checksums. It never writes into assets/.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "design" / "atlas_manifest.json"
IMPORTER = ROOT / "tools" / "import_assets.py"
EXPORTER = "export_ai_assets"
DEFAULT_OUT = ROOT / "assets" / "ai" / "bulk"
DEFAULT_SRC = ROOT / "target" / "bulk_assets_src"


def run(cmd: list[str], cwd: Path = ROOT) -> None:
    print(" ".join(str(part) for part in cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def checksums_from_import(imported: dict, out_root: Path) -> dict:
    assets = {}
    png_bytes = 0
    for entry_id, asset in sorted(imported["assets"].items()):
        path = out_root / asset["path"]
        png_bytes += path.stat().st_size
        assets[entry_id] = {
            "path": asset["path"],
            "status": asset["status"],
            "colours": asset["colours"],
            "sha256": asset["sha256"],
            "size": asset["size"],
            "frames": asset["frames"],
            "output_size": asset["output_size"],
        }
    return {
        "schema_version": 1,
        "generated_by": "src/bin/export_ai_assets.rs + tools/import_assets.py",
        "manifest": imported["manifest"],
        "settings": imported["settings"],
        "counts": imported["counts"],
        "pack": {
            "png_files": len(assets),
            "png_bytes": png_bytes,
        },
        "assets": assets,
    }


def write_checksums(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")


def compare(expected: dict, actual: dict) -> list[str]:
    problems = []
    if expected["counts"]["total"] != actual["counts"]["total"]:
        problems.append(
            f"count {expected['counts']['total']} != {actual['counts']['total']}"
        )
    expected_assets = expected["assets"]
    actual_assets = actual["assets"]
    missing = sorted(set(expected_assets) - set(actual_assets))
    extra = sorted(set(actual_assets) - set(expected_assets))
    if missing:
        problems.append(f"missing {len(missing)} ids, first: {missing[0]}")
    if extra:
        problems.append(f"extra {len(extra)} ids, first: {extra[0]}")
    for entry_id in sorted(set(expected_assets) & set(actual_assets)):
        left = expected_assets[entry_id]
        right = actual_assets[entry_id]
        for field in ("sha256", "size", "frames", "output_size", "colours", "status", "path"):
            if left[field] != right[field]:
                problems.append(
                    f"{entry_id}: {field} {left[field]!r} != {right[field]!r}"
                )
                break
        if len(problems) >= 20:
            problems.append("... stopping after 20 mismatches")
            break
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="pack output root")
    parser.add_argument("--src", default=str(DEFAULT_SRC), help="exporter PNG staging root")
    parser.add_argument("--max-colours", type=int, default=16)
    parser.add_argument("--no-quantize", action="store_true")
    parser.add_argument(
        "--check",
        action="store_true",
        help="build in a temp dir and compare with the committed checksums",
    )
    parser.add_argument("--keep", action="store_true", help="keep the staging PNGs")
    args = parser.parse_args(argv)

    out_root = Path(args.out)
    src_root = Path(args.src)
    temp_dir = None
    if args.check:
        temp_dir = Path(tempfile.mkdtemp(prefix="genesis_bulk_check_"))
        out_root = temp_dir / "pack"
        src_root = temp_dir / "src"
        print(f"check mode: {temp_dir}")

    if src_root.exists():
        shutil.rmtree(src_root)

    try:
        run(
            [
                "cargo",
                "run",
                "--release",
                "--bin",
                EXPORTER,
                "--",
                "--manifest",
                str(MANIFEST),
                "--out",
                str(src_root),
            ]
        )
        run(
            [
                sys.executable,
                str(IMPORTER),
                "--input",
                str(src_root),
                "--out",
                str(out_root),
                "--manifest",
                str(MANIFEST),
                "--max-colours",
                str(args.max_colours),
                "--quiet",
            ]
            + ([] if args.no_quantize else ["--quantize"])
        )
        imported_path = out_root / "imported.json"
        imported = json.loads(imported_path.read_text(encoding="utf-8"))
        actual = checksums_from_import(imported, out_root)
        print(
            f"pack: {actual['counts']['total']} entries, "
            f"{actual['counts']['ok']} ok, {actual['counts']['warn']} warn, "
            f"{actual['counts']['error']} error, "
            f"{actual['pack']['png_bytes']} PNG bytes"
        )

        if args.check:
            committed_path = DEFAULT_OUT / "checksums.json"
            committed = json.loads(committed_path.read_text(encoding="utf-8"))
            problems = compare(committed, actual)
            if problems:
                print("check FAILED:", file=sys.stderr)
                for problem in problems:
                    print(f"  {problem}", file=sys.stderr)
                return 1
            print(f"check OK: {committed_path.relative_to(ROOT)} matches the rebuilt pack")
        else:
            write_checksums(DEFAULT_OUT / "checksums.json", actual)
        return 0
    finally:
        if not args.keep and src_root.exists() and src_root == Path(args.src):
            shutil.rmtree(src_root, ignore_errors=True)
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
