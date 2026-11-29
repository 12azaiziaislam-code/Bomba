#!/usr/bin/env python3
"""Import external pixel art into the design manifest's asset tree.

The manifest in ``design/atlas_manifest.json`` is the contract: one entry per
art slot, with an exact content ``size`` and ``frames`` count.  This tool takes
a folder of PNGs named after manifest ids, validates them, optionally cleans
them up (palette quantisation, nearest downscale, centred cell padding), and
writes the accepted images under ``assets/ai/`` plus a machine-readable
``imported.json`` report.  It never edits the manifest or the packed atlas, so
a bad import can never break the shipped sprite atlas.

Usage
-----
    python tools/import_assets.py --input tools/fixtures/ai_sample
    python tools/import_assets.py --input C:\\art\\drop --quantize --downscale
    python tools/import_assets.py --input drop --strict --dry-run

Input naming
------------
Every PNG maps to exactly one manifest id.  Because ids contain ``/`` and
filenames on Windows cannot, either mirror the id as folders::

    <input>/building/hearth/hide/timberland/humble.png

or flatten it with a double underscore::

    <input>/building__hearth__hide__timberland__humble.png

Multi-frame entries are one horizontal strip, left to right, with each frame
exactly ``size`` pixels::

    width = size[0] * frames, height = size[1]

Output
------
Images are written to ``<out>/<id>.png`` (the id already starts with its
category, so this is ``assets/ai/<category>/...``).  The report is
``<out>/imported.json`` with a stable, sorted schema; ``path`` is relative to
the report file so a checkout can be moved without rewriting it.

Pillow is used to decode PNGs when available (it handles 16-bit, interlaced
and unusual palette files).  Without Pillow, a built-in stdlib decoder handles
the common 8-bit non-interlaced pixel-art variants and fails with a clear
message for anything else.  All transforms and the PNG encoder are stdlib so
the output bytes are deterministic: no timestamps, no ancillary metadata.

Exit codes: 0 = all files imported (warnings allowed), 1 = one or more files
were rejected (or a strict warning), 2 = bad arguments or bad manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "design" / "atlas_manifest.json"
DEFAULT_OUT = ROOT / "assets" / "ai"
DEFAULT_INPUT = ROOT / "tools" / "fixtures" / "ai_sample"
REPORT_NAME = "imported.json"
SCHEMA_VERSION = 1

# A hard cap on decoded pixels so a stray huge stock photo cannot exhaust RAM.
MAX_PIXELS = 16_777_216

# Categories whose art intentionally fills the frame (autotiles, tiles, full
# celestial bodies, full-frame effects).  They are exempt from the transparent
# margin warning; everything else should keep a 1px transparent border.
FULL_BLEED_CATEGORIES = frozenset(
    {"road", "bridge", "terrain", "fire", "space", "effect", "ui"}
)

# Metadata strings only stock agencies and watermarked previews put in a PNG.
# Matching is case-insensitive and substring-based.  This is a cheap gate, not
# an image classifier; manual review is still part of accepting third-party art.
WATERMARK_TOKENS = (
    "watermark",
    "shutterstock",
    "gettyimages",
    "getty images",
    "istockphoto",
    "istock photo",
    "dreamstime",
    "depositphotos",
    "alamy",
    "freepik",
    "vecteezy",
    "adobe stock",
    "stock photo",
)

# Alpha is expected to be binary in pixel art.  A lot of semi-transparency
# usually means a watermarked preview or a scaled/AI-smoothed source.
MAX_TRANSLUCENT_RATIO = 0.25

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ManifestError(Exception):
    """The manifest is missing, unreadable or structurally invalid."""


class ImageError(Exception):
    """A PNG could not be decoded or is an unsupported variant."""


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Entry:
    id: str
    category: str
    width: int
    height: int
    frames: int
    sheet: str

    @property
    def expected_width(self) -> int:
        return self.width * self.frames


@dataclass
class Manifest:
    path: Path
    sha256: str
    summary: dict
    entries: dict
    cells: dict

    def cell_for(self, entry: Entry):
        return self.cells.get(entry.sheet)


def _as_int(value, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{field} must be an integer")
    return value


def _safe_id(value) -> str:
    if not isinstance(value, str) or not value:
        raise ManifestError("entry id must be a non-empty string")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ManifestError(f"unsafe entry id: {value!r}")
    if any("\\" in part or ":" in part for part in parts):
        raise ManifestError(f"unsafe entry id: {value!r}")
    return value


def load_manifest(path: Path) -> Manifest:
    """Read and structurally validate the manifest.

    Only the fields the importer relies on are enforced: ids, categories,
    sizes, frame counts and sheet cells.  The full atlas invariants stay in
    ``tools/gen_atlas_manifest.py`` so this tool can also run on a trimmed
    manifest in tests.
    """

    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ManifestError(f"cannot read manifest {path}: {exc}") from exc

    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"manifest is not valid UTF-8 JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ManifestError("manifest root must be a JSON object")

    if "schema_version" in data:
        _as_int(data["schema_version"], "schema_version")

    raw_entries = data.get("entries")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise ManifestError("manifest.entries must be a non-empty list")

    raw_sheets = data.get("sheets", [])
    if not isinstance(raw_sheets, list):
        raise ManifestError("manifest.sheets must be a list")

    cells = {}
    for sheet in raw_sheets:
        if not isinstance(sheet, dict):
            raise ManifestError("manifest.sheets[] must be objects")
        name = sheet.get("name")
        if not isinstance(name, str) or not name:
            raise ManifestError("sheet.name must be a non-empty string")
        cell = sheet.get("cell")
        if (
            not isinstance(cell, list)
            or len(cell) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in cell)
        ):
            raise ManifestError(f"sheet {name!r} cell must be [width, height]")
        if name in cells:
            raise ManifestError(f"duplicate sheet name: {name!r}")
        cells[name] = (cell[0], cell[1])

    entries = {}
    for index, item in enumerate(raw_entries):
        if not isinstance(item, dict):
            raise ManifestError(f"entries[{index}] must be an object")

        entry_id = _safe_id(item.get("id"))
        parts = entry_id.split("/")
        category = item.get("category") or parts[0]
        if not isinstance(category, str) or not category:
            raise ManifestError(f"{entry_id}: category must be a non-empty string")
        if category != parts[0]:
            raise ManifestError(
                f"{entry_id}: category {category!r} must match the id prefix"
            )

        size = item.get("size")
        if (
            not isinstance(size, list)
            or len(size) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in size)
        ):
            raise ManifestError(f"{entry_id}: size must be [width, height]")
        width, height = size

        frames = _as_int(item.get("frames", 1), f"{entry_id}.frames")
        if frames < 1:
            raise ManifestError(f"{entry_id}: frames must be >= 1")

        sheet = item.get("sheet", "")
        if not isinstance(sheet, str):
            raise ManifestError(f"{entry_id}: sheet must be a string")
        if sheet and cells and sheet not in cells:
            raise ManifestError(f"{entry_id}: unknown sheet {sheet!r}")

        if entry_id in entries:
            raise ManifestError(f"duplicate entry id: {entry_id}")
        entries[entry_id] = Entry(
            id=entry_id,
            category=category,
            width=width,
            height=height,
            frames=frames,
            sheet=sheet,
        )

    summary = data.get("summary")
    if summary is None:
        summary = {}
    if not isinstance(summary, dict):
        raise ManifestError("manifest.summary must be an object")
    if isinstance(summary.get("entry_count"), int) and not isinstance(
        summary["entry_count"], bool
    ):
        if summary["entry_count"] != len(entries):
            raise ManifestError(
                "manifest.summary.entry_count does not match entries "
                f"({summary['entry_count']} != {len(entries)})"
            )

    return Manifest(
        path=path,
        sha256=hashlib.sha256(raw).hexdigest(),
        summary=summary,
        entries=entries,
        cells=cells,
    )


# ---------------------------------------------------------------------------
# PNG decoding
# ---------------------------------------------------------------------------


@dataclass
class Raster:
    width: int
    height: int
    rgba: bytearray
    meta: dict
    mode: str


def _parse_png_text(chunk_type: bytes, data: bytes) -> tuple[str, str] | None:
    try:
        if chunk_type == b"tEXt":
            keyword, _, text = data.partition(b"\x00")
            return keyword.decode("latin-1"), text.decode("latin-1")
        if chunk_type == b"zTXt":
            keyword, _, rest = data.partition(b"\x00")
            if not rest:
                return None
            body = zlib.decompress(rest[1:])
            return keyword.decode("latin-1"), body.decode("latin-1")
        if chunk_type == b"iTXt":
            keyword, _, rest = data.partition(b"\x00")
            if len(rest) < 2:
                return None
            compressed = rest[0] == 1
            body = rest[2:]
            body = body.split(b"\x00", 2)[-1]
            if compressed:
                body = zlib.decompress(body)
            return keyword.decode("latin-1"), body.decode("utf-8", "replace")
    except (zlib.error, UnicodeDecodeError):
        return None
    return None


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter(raw: bytes, width: int, height: int, bpp: int) -> bytearray:
    stride = width * bpp
    if len(raw) < (stride + 1) * height:
        raise ImageError("truncated PNG image data")
    out = bytearray(stride * height)
    pos = 0
    for y in range(height):
        filter_type = raw[pos]
        pos += 1
        line = bytearray(raw[pos : pos + stride])
        pos += stride
        prev = out[(y - 1) * stride : y * stride] if y else b"\x00" * stride
        if filter_type == 0:
            pass
        elif filter_type == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif filter_type == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif filter_type == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filter_type == 4:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                up_left = prev[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + _paeth(left, prev[i], up_left)) & 0xFF
        else:
            raise ImageError(f"unsupported PNG filter type {filter_type}")
        out[y * stride : (y + 1) * stride] = line
    return out


def decode_png_stdlib(path: Path) -> Raster:
    """Decode common PNGs without Pillow.

    8-bit non-interlaced grayscale, RGB, palette, gray+alpha and RGBA are
    supported; anything else raises ImageError with an actionable message.
    """

    try:
        blob = path.read_bytes()
    except OSError as exc:
        raise ImageError(f"cannot read file: {exc}") from exc

    if not blob.startswith(PNG_SIGNATURE):
        raise ImageError("not a PNG (bad signature)")

    pos = len(PNG_SIGNATURE)
    width = height = bit_depth = color_type = interlace = None
    palette = None
    trns = b""
    idat = bytearray()
    meta: dict = {}

    while pos + 8 <= len(blob):
        (length,) = struct.unpack(">I", blob[pos : pos + 4])
        chunk_type = blob[pos + 4 : pos + 8]
        start = pos + 8
        end = start + length
        if end + 4 > len(blob):
            raise ImageError("truncated PNG chunk")
        data = blob[start:end]
        (crc,) = struct.unpack(">I", blob[end : end + 4])
        if zlib.crc32(chunk_type + data) & 0xFFFFFFFF != crc:
            raise ImageError(f"bad CRC in {chunk_type!r} chunk")
        pos = end + 4

        if chunk_type == b"IHDR":
            if length != 13:
                raise ImageError("bad IHDR length")
            (
                width,
                height,
                bit_depth,
                color_type,
                _compression,
                _filter,
                interlace,
            ) = struct.unpack(">IIBBBBB", data)
        elif chunk_type == b"PLTE":
            palette = data
        elif chunk_type == b"tRNS":
            trns = data
        elif chunk_type == b"IDAT":
            idat += data
        elif chunk_type in (b"tEXt", b"zTXt", b"iTXt"):
            parsed = _parse_png_text(chunk_type, data)
            if parsed:
                meta[parsed[0]] = parsed[1]
        elif chunk_type == b"IEND":
            break

    if width is None or height is None:
        raise ImageError("PNG has no IHDR chunk")
    if width < 1 or height < 1:
        raise ImageError("PNG has zero dimensions")
    if width * height > MAX_PIXELS:
        raise ImageError(f"PNG is too large ({width}x{height})")
    if interlace != 0:
        raise ImageError("interlaced PNG requires Pillow (pip install pillow)")
    if bit_depth != 8:
        raise ImageError(
            f"{bit_depth}-bit PNG requires Pillow (pip install pillow)"
        )

    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type)
    if channels is None:
        raise ImageError(f"unsupported PNG colour type {color_type}")
    if color_type == 3 and not palette:
        raise ImageError("palette PNG has no PLTE chunk")

    try:
        raw = zlib.decompress(bytes(idat))
    except zlib.error as exc:
        raise ImageError(f"corrupt PNG image data: {exc}") from exc

    samples = _unfilter(raw, width, height, channels)
    rgba = bytearray(width * height * 4)

    if color_type == 3:
        palette_entries = [
            (palette[i], palette[i + 1], palette[i + 2])
            for i in range(0, len(palette) - 2, 3)
        ]
        alphas = list(trns)
        for i, index in enumerate(samples):
            if index >= len(palette_entries):
                raise ImageError("palette index out of range")
            r, g, b = palette_entries[index]
            a = alphas[index] if index < len(alphas) else 255
            rgba[i * 4 : i * 4 + 4] = bytes((r, g, b, a))
    else:
        for i in range(width * height):
            base = i * channels
            if color_type == 0:
                v = samples[base]
                rgba[i * 4 : i * 4 + 4] = bytes((v, v, v, 255))
            elif color_type == 2:
                rgba[i * 4 : i * 4 + 4] = bytes(
                    (samples[base], samples[base + 1], samples[base + 2], 255)
                )
            elif color_type == 4:
                v = samples[base]
                rgba[i * 4 : i * 4 + 4] = bytes((v, v, v, samples[base + 1]))
            else:  # color_type == 6
                rgba[i * 4 : i * 4 + 4] = samples[base : base + 4]

    mode = {
        0: "L",
        2: "RGB",
        3: "P",
        4: "LA",
        6: "RGBA",
    }[color_type]
    return Raster(width=width, height=height, rgba=rgba, meta=meta, mode=mode)


def decode_png(path: Path) -> Raster:
    """Decode with Pillow when present, otherwise use the stdlib decoder."""

    try:
        from PIL import Image  # type: ignore
    except ImportError:
        return decode_png_stdlib(path)

    try:
        with Image.open(path) as img:
            if img.width * img.height > MAX_PIXELS:
                raise ImageError(f"PNG is too large ({img.width}x{img.height})")
            mode = img.mode
            meta = {
                str(key): str(value)
                for key, value in (img.info or {}).items()
                if isinstance(value, str)
            }
            img.load()
            converted = img.convert("RGBA")
            return Raster(
                width=converted.width,
                height=converted.height,
                rgba=bytearray(converted.tobytes()),
                meta=meta,
                mode=mode,
            )
    except ImageError:
        raise
    except Exception as exc:  # Pillow raises a zoo of exception types.
        raise ImageError(f"cannot decode PNG: {exc}") from exc


# ---------------------------------------------------------------------------
# PNG encoding (stdlib, deterministic)
# ---------------------------------------------------------------------------


def _zlib_store(data: bytes) -> bytes:
    """zlib stream with stored deflate blocks: same bytes on every zlib build."""

    out = bytearray(b"\x78\x01")
    if not data:
        out += b"\x01\x00\x00\xff\xff"
    else:
        offset = 0
        while offset < len(data):
            size = min(65535, len(data) - offset)
            final = 1 if offset + size >= len(data) else 0
            out.append(final)
            out += struct.pack("<HH", size, size ^ 0xFFFF)
            out += data[offset : offset + size]
            offset += size
    out += struct.pack(">I", zlib.adler32(data) & 0xFFFFFFFF)
    return bytes(out)


def encode_png(width: int, height: int, rgba: bytes, text=None) -> bytes:
    """Encode RGBA bytes as a deterministic PNG.

    ``text`` (keyword -> value) exists for tests and fixtures; the importer
    itself never writes metadata.
    """

    if len(rgba) != width * height * 4:
        raise ValueError("rgba buffer does not match dimensions")

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)  # filter: None
        raw += rgba[y * stride : (y + 1) * stride]

    out = bytearray(PNG_SIGNATURE)
    out += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
    if text:
        for keyword in sorted(text):
            value = str(text[keyword])
            out += chunk(
                b"tEXt",
                keyword.encode("latin-1") + b"\x00" + value.encode("latin-1"),
            )
    out += chunk(b"IDAT", _zlib_store(bytes(raw)))
    out += chunk(b"IEND", b"")
    return bytes(out)


# ---------------------------------------------------------------------------
# Image analysis and transforms
# ---------------------------------------------------------------------------


@dataclass
class AlphaStats:
    transparent: int
    translucent: int
    visible: int

    @property
    def total(self) -> int:
        return self.transparent + self.translucent + self.visible

    @property
    def translucent_ratio(self) -> float:
        return self.translucent / self.total if self.total else 0.0


def alpha_stats(rgba: bytes) -> AlphaStats:
    transparent = translucent = visible = 0
    for i in range(3, len(rgba), 4):
        a = rgba[i]
        if a == 0:
            transparent += 1
        elif a == 255:
            visible += 1
        else:
            translucent += 1
    return AlphaStats(transparent, translucent, visible)


def count_colours(rgba: bytes) -> int:
    """Distinct visible RGBA colours (fully transparent pixels are ignored)."""

    colours = set()
    for i in range(0, len(rgba), 4):
        if rgba[i + 3]:
            colours.add(bytes(rgba[i : i + 4]))
    return len(colours)


def content_margins(rgba: bytes, width: int, height: int) -> tuple[int, int, int, int]:
    """Transparent border around the content, as (left, top, right, bottom)."""

    min_x, min_y = width, height
    max_x = max_y = -1
    for y in range(height):
        row = y * width * 4
        for x in range(width):
            if rgba[row + x * 4 + 3]:
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    if max_x < 0:
        return (width, height, width, height)
    return (min_x, min_y, width - 1 - max_x, height - 1 - max_y)


def resize_nearest(rgba: bytes, width: int, height: int, new_width: int, new_height: int) -> bytes:
    if (width, height) == (new_width, new_height):
        return bytes(rgba)
    out = bytearray(new_width * new_height * 4)
    for y in range(new_height):
        src_y = min(height - 1, y * height // new_height)
        for x in range(new_width):
            src_x = min(width - 1, x * width // new_width)
            src = (src_y * width + src_x) * 4
            dst = (y * new_width + x) * 4
            out[dst : dst + 4] = rgba[src : src + 4]
    return bytes(out)


def crop_frame(rgba: bytes, width: int, height: int, index: int, frames: int) -> bytes:
    """Slice one frame out of a horizontal strip. ``width`` spans all frames."""

    frame_width = width // frames
    out = bytearray(frame_width * height * 4)
    for y in range(height):
        src = (y * width + index * frame_width) * 4
        dst = y * frame_width * 4
        out[dst : dst + frame_width * 4] = rgba[src : src + frame_width * 4]
    return bytes(out)


def join_frames(frames: list[bytes], frame_width: int, height: int) -> bytes:
    out = bytearray(frame_width * len(frames) * height * 4)
    stride = frame_width * 4
    for index, frame in enumerate(frames):
        for y in range(height):
            src = y * stride
            dst = (y * frame_width * len(frames) + index * frame_width) * 4
            out[dst : dst + stride] = frame[src : src + stride]
    return bytes(out)


def pad_frames(
    rgba: bytes,
    frame_width: int,
    height: int,
    frames: int,
    cell_width: int,
    cell_height: int,
) -> bytes:
    """Centre each frame inside a cell; the new strip is cell-sized per frame."""

    pad_x = (cell_width - frame_width) // 2
    pad_y = (cell_height - height) // 2
    out = bytearray(cell_width * frames * cell_height * 4)
    src_stride = frame_width * 4
    dst_stride = cell_width * frames * 4
    for index in range(frames):
        for y in range(height):
            src = (y * frame_width * frames + index * frame_width) * 4
            dst = ((y + pad_y) * cell_width * frames + index * cell_width + pad_x) * 4
            out[dst : dst + src_stride] = rgba[src : src + src_stride]
    return bytes(out)


# ---------------------------------------------------------------------------
# Palette quantisation (median cut, deterministic)
# ---------------------------------------------------------------------------


def _median_cut(items, max_colours: int):
    """items: list of (r, g, b, count); returns list of (r, g, b)."""

    boxes = [list(items)]
    while len(boxes) < max_colours:
        best_index = -1
        best_key = None
        for index, box in enumerate(boxes):
            if len(box) < 2:
                continue
            ranges = [
                max(pixel[channel] for pixel in box)
                - min(pixel[channel] for pixel in box)
                for channel in range(3)
            ]
            population = sum(pixel[3] for pixel in box)
            key = (max(ranges), population, -index)
            if best_key is None or key > best_key:
                best_key = key
                best_index = index
        if best_index < 0:
            break

        box = boxes[best_index]
        ranges = [
            max(pixel[channel] for pixel in box)
            - min(pixel[channel] for pixel in box)
            for channel in range(3)
        ]
        channel = ranges.index(max(ranges))
        box.sort(key=lambda pixel: (pixel[channel], pixel[0], pixel[1], pixel[2]))
        total = sum(pixel[3] for pixel in box)
        running = 0
        split = 1
        for position, pixel in enumerate(box, start=1):
            running += pixel[3]
            if running * 2 >= total:
                split = min(max(position, 1), len(box) - 1)
                break
        boxes[best_index : best_index + 1] = [box[:split], box[split:]]

    palette = []
    seen = set()
    for box in boxes:
        total = sum(pixel[3] for pixel in box)
        if not total:
            continue
        colour = tuple(
            sum(pixel[channel] * pixel[3] for pixel in box) // total
            for channel in range(3)
        )
        if colour not in seen:
            seen.add(colour)
            palette.append(colour)
    return palette


def quantise(rgba: bytes, max_colours: int) -> tuple[bytes, int, bool]:
    """Map visible RGB values to at most ``max_colours``; alpha is preserved."""

    counts: Counter = Counter()
    for i in range(0, len(rgba), 4):
        if rgba[i + 3]:
            counts[(rgba[i], rgba[i + 1], rgba[i + 2])] += 1

    if len(counts) <= max_colours:
        return bytes(rgba), len(counts), False

    items = [(r, g, b, count) for (r, g, b), count in sorted(counts.items())]
    palette = _median_cut(items, max_colours)
    if not palette:
        return bytes(rgba), 0, False

    cache: dict = {}
    out = bytearray(len(rgba))
    for i in range(0, len(rgba), 4):
        alpha = rgba[i + 3]
        if not alpha:
            continue  # leave fully transparent pixels as (0, 0, 0, 0)
        key = (rgba[i], rgba[i + 1], rgba[i + 2])
        index = cache.get(key)
        if index is None:
            best_distance = None
            for candidate, (pr, pg, pb) in enumerate(palette):
                dr = key[0] - pr
                dg = key[1] - pg
                db = key[2] - pb
                distance = dr * dr + dg * dg + db * db
                if best_distance is None or distance < best_distance:
                    best_distance = distance
                    index = candidate
            cache[key] = index
        pr, pg, pb = palette[index]
        out[i : i + 4] = bytes((pr, pg, pb, alpha))

    return bytes(out), count_colours(out), True


# ---------------------------------------------------------------------------
# Import pipeline
# ---------------------------------------------------------------------------


@dataclass
class ImportSettings:
    quantize: bool
    max_colours: int
    downscale: bool
    pad_to_cell: bool
    strict: bool
    dry_run: bool


@dataclass
class FileResult:
    source: str
    entry_id: str | None
    status: str  # "ok" | "warn" | "error"
    errors: list
    warnings: list
    path: str | None = None
    sha256: str | None = None
    colours: int | None = None
    size: tuple | None = None
    output_size: tuple | None = None


def resolve_entry_id(relative_stem: str, entries: dict) -> str | None:
    """Map an input path stem (no suffix, forward slashes) to a manifest id."""

    cleaned = relative_stem.replace("\\", "/").strip("/")
    candidates = [cleaned]

    parent, _, base = cleaned.rpartition("/")
    if "__" in base:
        flattened = base.replace("__", "/")
        candidates.append(f"{parent}/{flattened}" if parent else flattened)
    if "__" in cleaned and cleaned not in candidates:
        candidates.append(cleaned.replace("__", "/"))

    for candidate in candidates:
        if candidate in entries:
            return candidate
    return None


def _metadata_watermark(meta: dict) -> str | None:
    haystack = " ".join(
        f"{key} {value}" for key, value in meta.items() if isinstance(value, str)
    ).lower()
    for token in WATERMARK_TOKENS:
        if token in haystack:
            return token
    return None


def _frame_margins(rgba: bytes, width: int, height: int, frames: int):
    frame_width = width // frames
    return [
        content_margins(
            crop_frame(rgba, width, height, index, frames), frame_width, height
        )
        for index in range(frames)
    ]


def import_file(
    path: Path,
    relative: Path,
    manifest: Manifest,
    out_root: Path,
    settings: ImportSettings,
) -> FileResult:
    source = relative.as_posix()
    stem = relative.with_suffix("").as_posix()
    entry_id = resolve_entry_id(stem, manifest.entries)
    result = FileResult(source=source, entry_id=entry_id, status="error", errors=[], warnings=[])

    if entry_id is None:
        result.errors.append(
            "filename does not match any manifest id "
            "(use <category>/<...>.png or category__...__.png)"
        )
        return result

    entry = manifest.entries[entry_id]
    expected_w = entry.expected_width
    expected_h = entry.height

    try:
        raster = decode_png(path)
    except ImageError as exc:
        result.errors.append(str(exc))
        return result

    watermark = _metadata_watermark(raster.meta)
    if watermark:
        result.errors.append(f"watermark metadata found: {watermark!r}")
        return result

    if raster.width * raster.height > MAX_PIXELS:
        result.errors.append(f"image is too large ({raster.width}x{raster.height})")
        return result

    rgba = raster.rgba
    width, height = raster.width, raster.height
    frames = entry.frames

    if (width, height) != (expected_w, expected_h):
        oversized = width > expected_w or height > expected_h
        if settings.downscale and oversized and width >= expected_w and height >= expected_h:
            if frames > 1 and width % frames:
                result.errors.append(
                    f"source width {width} is not divisible by {frames} frames"
                )
                return result
            frame_src_w = width // frames
            frame_src_h = height
            frames_out = []
            for index in range(frames):
                frame = crop_frame(rgba, width, height, index, frames)
                frames_out.append(
                    resize_nearest(frame, frame_src_w, frame_src_h, entry.width, entry.height)
                )
            rgba = join_frames(frames_out, entry.width, entry.height)
            width, height = expected_w, expected_h
            result.warnings.append(
                f"downscaled {raster.width}x{raster.height} -> {expected_w}x{expected_h} (nearest)"
            )
        else:
            reason = "oversized" if oversized else "wrong size"
            hint = " (use --downscale for nearest downscale)" if oversized and not settings.downscale else ""
            result.errors.append(
                f"{reason}: expected {expected_w}x{expected_h} "
                f"({entry.width}x{entry.height} x {frames} frame(s)), got {width}x{height}{hint}"
            )
            return result

    stats = alpha_stats(rgba)
    if stats.visible == 0:
        result.errors.append("image has no visible pixels")
        return result
    if stats.transparent == 0:
        result.errors.append(
            "image is fully opaque: alpha channel must contain transparent background"
        )
        return result
    if stats.translucent_ratio > MAX_TRANSLUCENT_RATIO:
        result.warnings.append(
            f"{stats.translucent_ratio:.0%} of pixels are semi-transparent "
            "(possible scaled/AI-smoothed art or a watermark preview)"
        )

    frame_margins = _frame_margins(rgba, width, height, frames)
    if entry.category not in FULL_BLEED_CATEGORIES:
        touched = []
        for index, margins in enumerate(frame_margins):
            sides = [
                name
                for name, value in zip(("left", "top", "right", "bottom"), margins)
                if value < 1
            ]
            if sides:
                touched.append(f"frame {index}: {', '.join(sides)}")
        if touched:
            result.warnings.append(
                "content touches the frame edge, keep >=1 transparent pixel "
                f"({'; '.join(touched)})"
            )

    colours = count_colours(rgba)
    if settings.quantize and settings.max_colours > 0 and colours > settings.max_colours:
        before = colours
        rgba, colours, _changed = quantise(rgba, settings.max_colours)
        result.warnings.append(
            f"quantised {before} -> {colours} colours (limit {settings.max_colours})"
        )
    elif settings.max_colours > 0 and colours > settings.max_colours:
        result.warnings.append(
            f"palette has {colours} colours, above the {settings.max_colours} target "
            "(re-run with --quantize to reduce)"
        )

    output_width, output_height = width, height
    if settings.pad_to_cell:
        cell = manifest.cell_for(entry)
        if cell is None:
            result.warnings.append(f"sheet {entry.sheet!r} has no cell size; not padded")
        elif cell[0] < entry.width or cell[1] < entry.height:
            result.warnings.append(
                f"sheet cell {cell[0]}x{cell[1]} is smaller than content; not padded"
            )
        else:
            rgba = pad_frames(rgba, entry.width, height, frames, cell[0], cell[1])
            output_width, output_height = cell[0] * frames, cell[1]
            result.warnings.append(
                f"padded to {cell[0]}x{cell[1]} cells "
                f"(offset {((cell[0] - entry.width) // 2, (cell[1] - entry.height) // 2)})"
            )

    if settings.strict and result.warnings:
        result.errors.extend(f"strict: {warning}" for warning in result.warnings)
        result.errors.append("strict mode rejects warnings")
        return result

    png = encode_png(output_width, output_height, rgba)
    result.sha256 = hashlib.sha256(png).hexdigest()
    result.colours = colours
    result.size = (width, height)
    result.output_size = (output_width, output_height)

    destination = out_root.joinpath(*entry_id.split("/")).with_suffix(".png")
    try:
        destination.resolve().relative_to(out_root.resolve())
    except ValueError:
        result.errors.append("refusing to write outside the output directory")
        return result

    if not settings.dry_run:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(png)

    result.path = destination.relative_to(out_root).as_posix()
    result.status = "warn" if result.warnings else "ok"
    return result


def _display_path(path: Path) -> str:
    """Repo-relative when possible, so the report does not embed a machine path."""

    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _collect_inputs(input_root: Path, out_root: Path) -> list[Path]:
    files = []
    out_resolved = out_root.resolve()
    for path in input_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".png":
            continue
        try:
            path.resolve().relative_to(out_resolved)
            continue  # never re-import our own output tree
        except ValueError:
            pass
        files.append(path)
    files.sort(key=lambda p: (p.relative_to(input_root).as_posix().lower(), p.relative_to(input_root).as_posix()))
    return files


def run(input_root: Path, out_root: Path, manifest: Manifest, settings: ImportSettings) -> dict:
    files = _collect_inputs(input_root, out_root)

    results = []
    seen = {}
    for path in files:
        relative = path.relative_to(input_root)
        result = import_file(path, relative, manifest, out_root, settings)
        if result.entry_id is not None:
            previous = seen.get(result.entry_id)
            if previous is not None:
                result.status = "error"
                result.errors.append(
                    f"duplicate id {result.entry_id!r}; already supplied by {previous}"
                )
                result.sha256 = None
                result.path = None
            else:
                seen[result.entry_id] = result.source
        results.append(result)

    assets = {}
    failures = []
    for result in sorted(results, key=lambda item: (item.entry_id or "", item.source)):
        if result.status == "error":
            failures.append(
                {
                    "source": result.source,
                    "id": result.entry_id,
                    "errors": result.errors,
                }
            )
            continue
        entry = manifest.entries[result.entry_id]
        assets[result.entry_id] = {
            "category": entry.category,
            "path": result.path,
            "source": result.source,
            "status": result.status,
            "colours": result.colours,
            "sha256": result.sha256,
            "size": list(result.size),
            "frames": entry.frames,
            "output_size": list(result.output_size),
            "warnings": result.warnings,
        }

    counts = Counter(result.status for result in results)
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "tools/import_assets.py",
        "manifest": {
            "path": _display_path(manifest.path),
            "sha256": manifest.sha256,
            "entry_count": len(manifest.entries),
        },
        "settings": {
            "max_colours": settings.max_colours,
            "quantize": settings.quantize,
            "downscale": settings.downscale,
            "pad_to_cell": settings.pad_to_cell,
            "strict": settings.strict,
            "dry_run": settings.dry_run,
        },
        "counts": {
            "ok": counts.get("ok", 0),
            "warn": counts.get("warn", 0),
            "error": counts.get("error", 0),
            "total": len(results),
        },
        "assets": assets,
        "failures": failures,
    }

    if not settings.dry_run:
        out_root.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        (out_root / REPORT_NAME).write_text(text, encoding="utf-8")

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and import external pixel art for the design manifest.",
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="folder of PNGs named by manifest id (default: tools/fixtures/ai_sample)",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="output root (default: assets/ai)",
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST),
        help="design manifest path (default: design/atlas_manifest.json)",
    )
    parser.add_argument(
        "--max-colours",
        type=int,
        default=16,
        help="palette target; 0 disables the check (default: 16)",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="reduce palettes above --max-colours with deterministic median cut",
    )
    parser.add_argument(
        "--downscale",
        action="store_true",
        help="nearest-resize oversized images to the manifest size",
    )
    parser.add_argument(
        "--pad-to-cell",
        action="store_true",
        help="centre each frame in its sheet cell (padded output)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="treat warnings (padding, palette, semi-transparency) as errors",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and report to stdout without writing files",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="only print the final summary line",
    )
    return parser


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.max_colours < 0:
        parser.error("--max-colours must be >= 0")

    input_root = Path(args.input).expanduser()
    out_root = Path(args.out).expanduser()
    manifest_path = Path(args.manifest).expanduser()

    if not input_root.is_dir():
        print(f"error: input folder not found: {input_root}", file=sys.stderr)
        return 2

    try:
        manifest = load_manifest(manifest_path)
    except ManifestError as exc:
        print(f"error: bad manifest: {exc}", file=sys.stderr)
        return 2

    settings = ImportSettings(
        quantize=args.quantize,
        max_colours=args.max_colours,
        downscale=args.downscale,
        pad_to_cell=args.pad_to_cell,
        strict=args.strict,
        dry_run=args.dry_run,
    )

    report = run(input_root, out_root, manifest, settings)

    if not args.quiet:
        print("AI asset import")
        print(f"  manifest: {manifest_path} ({len(manifest.entries)} entries)")
        print(f"  input:    {input_root}")
        print(f"  output:   {'(dry run)' if settings.dry_run else out_root}")
        print()
        for entry_id in sorted(report["assets"]):
            asset = report["assets"][entry_id]
            marker = "ok  " if asset["status"] == "ok" else "warn"
            print(
                f"  {marker} {entry_id:<46} "
                f"{asset['colours']:>3} colours  "
                f"{asset['output_size'][0]:>3}x{asset['output_size'][1]:<3}"
            )
        for failure in report["failures"]:
            print(f"  FAIL {failure['source']}: {'; '.join(failure['errors'])}")
        if report["assets"] or report["failures"]:
            print()

    counts = report["counts"]
    print(
        "imported "
        f"{counts['ok']} ok, {counts['warn']} warning(s), "
        f"{counts['error']} rejected"
    )
    if not settings.dry_run:
        print(f"Wrote {(out_root / REPORT_NAME)}")
    else:
        print("Dry run: no files written")

    return 1 if counts["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
