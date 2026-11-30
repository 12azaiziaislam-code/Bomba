//! In-game pixel design studio.
//!
//! A real editor rather than a manifest: a layered 16x16 or 32x32 canvas with
//! pencil, eraser, flood fill, picker, X mirror, undo/redo and a fixed
//! 16-colour palette plus binary alpha. Documents save as deterministic JSON;
//! the canvas exports as an 8-bit RGBA PNG that the existing
//! `tools/import_assets.py` decoder can read. The importer still maps files by
//! manifest id, so the JSON report states that a manual id mapping is required
//! (the editor intentionally does not pretend to be a manifest writer).
//!
//! Every path is built from a strict slug (`a-z 0-9 _ -`) and a single
//! extension, so `..`, separators, drive letters and absolute paths are
//! rejected before touching the filesystem.

use eframe::egui::{
    self, Color32, ColorImage, Pos2, Rect, Response, RichText, Sense, Stroke, TextureHandle,
    TextureOptions, Vec2,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const PALETTE_ID: &str = "genesis16";
pub const SCHEMA_VERSION: u32 = 1;
pub const SMALL: usize = 16;
pub const LARGE: usize = 32;
pub const MAX_NAME_LEN: usize = 48;
pub const MAX_UNDO: usize = 64;
pub const MIN_ZOOM: f32 = 4.0;
pub const MAX_ZOOM: f32 = 16.0;

/// Index 0 is transparent; indices 1..=16 address this table.
pub const PALETTE_RGB: [(u8, u8, u8); 16] = [
    (11, 15, 26),    // ink
    (29, 43, 69),    // navy
    (37, 74, 99),    // deep teal
    (47, 122, 106),  // teal
    (92, 143, 58),   // green
    (154, 184, 74),  // lime
    (217, 199, 106), // sand
    (242, 230, 201), // bone
    (122, 74, 47),   // brown
    (184, 107, 58),  // clay
    (138, 59, 59),   // rust
    (208, 91, 74),   // red
    (91, 63, 138),   // violet
    (139, 107, 184), // lilac
    (74, 122, 168),  // blue
    (240, 244, 248), // white
];

pub const IMPORTER_NOTE: &str = "PNG is 8-bit RGBA, non-interlaced, no metadata, and decodes with tools/import_assets.py. The importer still resolves files by manifest id: copy the PNG to <input>/<category>/.../<id>.png (or <category>__<id>.png) before running it. This JSON and its report are studio files; the importer does not read them, so mapping the sprite to a manifest id remains manual.";

pub fn palette_rgb(index: u8) -> Option<(u8, u8, u8)> {
    if (1..=16).contains(&index) {
        Some(PALETTE_RGB[(index - 1) as usize])
    } else {
        None
    }
}

pub fn palette_color(index: u8) -> Color32 {
    match palette_rgb(index) {
        Some((r, g, b)) => Color32::from_rgb(r, g, b),
        None => Color32::TRANSPARENT,
    }
}

// ---------------------------------------------------------------------------
// Document model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Layer {
    Base,
    Overlay,
    Accent,
}

impl Layer {
    pub const ALL: [Self; 3] = [Self::Base, Self::Overlay, Self::Accent];

    pub fn label(self) -> &'static str {
        match self {
            Self::Base => "BASE",
            Self::Overlay => "OVERLAY",
            Self::Accent => "ACCENT",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Overlay => "overlay",
            Self::Accent => "accent",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layers {
    pub base: Vec<u8>,
    pub overlay: Vec<u8>,
    pub accent: Vec<u8>,
}

impl Layers {
    pub fn get(&self, layer: Layer) -> &Vec<u8> {
        match layer {
            Layer::Base => &self.base,
            Layer::Overlay => &self.overlay,
            Layer::Accent => &self.accent,
        }
    }

    pub fn get_mut(&mut self, layer: Layer) -> &mut Vec<u8> {
        match layer {
            Layer::Base => &mut self.base,
            Layer::Overlay => &mut self.overlay,
            Layer::Accent => &mut self.accent,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Document {
    pub schema_version: u32,
    pub name: String,
    pub size: usize,
    pub palette: String,
    pub layers: Layers,
}

impl Document {
    pub fn new(size: usize, name: &str) -> Result<Self, String> {
        if size != SMALL && size != LARGE {
            return Err(format!(
                "canvas size must be {SMALL} or {LARGE}, got {size}"
            ));
        }
        validate_name(name)?;
        Ok(Self {
            schema_version: SCHEMA_VERSION,
            name: name.to_string(),
            size,
            palette: PALETTE_ID.to_string(),
            layers: Layers {
                base: vec![0; size * size],
                overlay: vec![0; size * size],
                accent: vec![0; size * size],
            },
        })
    }

    /// Validate an index without writing. 0 is transparent, 1..=16 palette.
    pub fn value_ok(value: u8) -> bool {
        value <= 16
    }

    pub fn get(&self, layer: Layer, x: usize, y: usize) -> u8 {
        if x >= self.size || y >= self.size {
            return 0;
        }
        self.layers.get(layer)[y * self.size + x]
    }

    /// Bounds-checked write. Returns true when the cell changed.
    pub fn set_pixel(&mut self, layer: Layer, x: i32, y: i32, value: u8) -> bool {
        if !Self::value_ok(value) {
            return false;
        }
        let size = self.size as i32;
        if x < 0 || y < 0 || x >= size || y >= size {
            return false;
        }
        let index = y as usize * self.size + x as usize;
        let slot = self.layers.get_mut(layer);
        if slot[index] == value {
            return false;
        }
        slot[index] = value;
        true
    }

    /// Paint one cell and optionally its X mirror. Returns changed cells.
    pub fn paint(&mut self, layer: Layer, x: usize, y: usize, value: u8, mirror: bool) -> usize {
        let mut changed = 0;
        if self.set_pixel(layer, x as i32, y as i32, value) {
            changed += 1;
        }
        if mirror {
            let mx = self.size.saturating_sub(1 + x);
            if mx != x && self.set_pixel(layer, mx as i32, y as i32, value) {
                changed += 1;
            }
        }
        changed
    }

    /// Four-way flood fill inside one layer, optionally mirrored. Returns the
    /// number of changed pixels; out-of-bounds or same-colour fills do none.
    pub fn flood_fill(
        &mut self,
        layer: Layer,
        x: usize,
        y: usize,
        value: u8,
        mirror: bool,
    ) -> usize {
        let mut changed = self.flood_fill_one(layer, x, y, value);
        if mirror {
            let mx = self.size.saturating_sub(1 + x);
            if mx != x {
                changed += self.flood_fill_one(layer, mx, y, value);
            }
        }
        changed
    }

    fn flood_fill_one(&mut self, layer: Layer, x: usize, y: usize, value: u8) -> usize {
        if !Self::value_ok(value) || x >= self.size || y >= self.size {
            return 0;
        }
        let target = self.get(layer, x, y);
        if target == value {
            return 0;
        }
        let size = self.size;
        let mut stack = vec![(x, y)];
        let mut changed = 0;
        while let Some((cx, cy)) = stack.pop() {
            if cx >= size || cy >= size || self.get(layer, cx, cy) != target {
                continue;
            }
            self.layers.get_mut(layer)[cy * size + cx] = value;
            changed += 1;
            if cx > 0 {
                stack.push((cx - 1, cy));
            }
            if cy > 0 {
                stack.push((cx, cy - 1));
            }
            if cx + 1 < size {
                stack.push((cx + 1, cy));
            }
            if cy + 1 < size {
                stack.push((cx, cy + 1));
            }
        }
        changed
    }

    pub fn clear(&mut self) {
        for layer in Layer::ALL {
            self.layers.get_mut(layer).fill(0);
        }
    }

    /// Top-most opaque colour: accent, then overlay, then base.
    pub fn composed_index(&self, x: usize, y: usize) -> u8 {
        for layer in [Layer::Accent, Layer::Overlay, Layer::Base] {
            let value = self.get(layer, x, y);
            if value != 0 {
                return value;
            }
        }
        0
    }

    pub fn composed_rgba(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.size * self.size * 4);
        for y in 0..self.size {
            for x in 0..self.size {
                let index = self.composed_index(x, y);
                match palette_rgb(index) {
                    Some((r, g, b)) => out.extend_from_slice(&[r, g, b, 255]),
                    None => out.extend_from_slice(&[0, 0, 0, 0]),
                }
            }
        }
        out
    }

    pub fn layer_opaque(&self, layer: Layer) -> usize {
        self.layers.get(layer).iter().filter(|v| **v != 0).count()
    }

    pub fn colours_used(&self) -> usize {
        let mut seen = [false; 17];
        for layer in Layer::ALL {
            for &value in self.layers.get(layer) {
                if (1..=16).contains(&value) {
                    seen[value as usize] = true;
                }
            }
        }
        seen.iter().filter(|used| **used).count()
    }

    /// Copy the overlapping top-left region into a new canvas size.
    pub fn resized(&self, size: usize) -> Result<Self, String> {
        let mut next = Self::new(size, &self.name)?;
        let copy = self.size.min(size);
        for layer in Layer::ALL {
            for y in 0..copy {
                for x in 0..copy {
                    next.set_pixel(layer, x as i32, y as i32, self.get(layer, x, y));
                }
            }
        }
        Ok(next)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "schema_version must be {SCHEMA_VERSION}, got {}",
                self.schema_version
            ));
        }
        if self.size != SMALL && self.size != LARGE {
            return Err(format!("canvas size must be {SMALL} or {LARGE}"));
        }
        if self.palette != PALETTE_ID {
            return Err(format!("palette must be {PALETTE_ID}"));
        }
        validate_name(&self.name)?;
        let expected = self.size * self.size;
        for layer in Layer::ALL {
            let cells = self.layers.get(layer);
            if cells.len() != expected {
                return Err(format!(
                    "layer {} has {} cells, expected {expected}",
                    layer.key(),
                    cells.len()
                ));
            }
            if let Some((index, value)) = cells
                .iter()
                .enumerate()
                .find(|(_, value)| !Self::value_ok(**value))
            {
                return Err(format!(
                    "layer {} cell {index} has palette index {value} (max 16)",
                    layer.key()
                ));
            }
        }
        validate_alpha(&self.composed_rgba())?;
        Ok(())
    }

    pub fn to_json_string(&self) -> Result<String, String> {
        self.validate()?;
        let mut text =
            serde_json::to_string_pretty(self).map_err(|err| format!("serialize: {err}"))?;
        text.push('\n');
        Ok(text)
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let doc: Document =
            serde_json::from_str(text).map_err(|err| format!("invalid design JSON: {err}"))?;
        doc.validate()?;
        Ok(doc)
    }

    pub fn save_to_dir(&self, dir: &Path) -> Result<PathBuf, String> {
        self.validate()?;
        std::fs::create_dir_all(dir).map_err(|err| format!("create {}: {err}", dir.display()))?;
        let path = output_path(dir, &self.name, "json")?;
        std::fs::write(&path, self.to_json_string()?)
            .map_err(|err| format!("write {}: {err}", path.display()))?;
        Ok(path)
    }

    pub fn load_from_dir(dir: &Path, name: &str) -> Result<Self, String> {
        let path = output_path(dir, name, "json")?;
        let text = std::fs::read_to_string(&path)
            .map_err(|err| format!("read {}: {err}", path.display()))?;
        let doc = Self::from_json_str(&text)?;
        if doc.name != name {
            return Err(format!(
                "file name {name} does not match document name {}",
                doc.name
            ));
        }
        Ok(doc)
    }

    /// 8-bit RGBA, non-interlaced, filter 0, zlib stored blocks. No timestamps
    /// or ancillary chunks, so repeated exports are byte-identical.
    pub fn export_png_bytes(&self) -> Result<Vec<u8>, String> {
        let rgba = self.composed_rgba();
        validate_alpha(&rgba)?;
        Ok(encode_png(self.size as u32, self.size as u32, &rgba))
    }

    pub fn export_png_to_dir(&self, dir: &Path) -> Result<PathBuf, String> {
        std::fs::create_dir_all(dir).map_err(|err| format!("create {}: {err}", dir.display()))?;
        let path = output_path(dir, &self.name, "png")?;
        let bytes = self.export_png_bytes()?;
        std::fs::write(&path, bytes).map_err(|err| format!("write {}: {err}", path.display()))?;
        Ok(path)
    }

    // -- content report ---------------------------------------------------

    pub fn report_json(&self, dir: &Path) -> Result<String, String> {
        self.validate()?;
        let json_name = format!("{}.json", self.name);
        let png_name = format!("{}.png", self.name);
        let report_name = format!("{}.report.json", self.name);
        let report = ContentReport {
            schema_version: SCHEMA_VERSION,
            name: self.name.clone(),
            size: self.size,
            palette: self.palette.clone(),
            alpha: "binary (0 or 255)".to_string(),
            layers: Layer::ALL
                .iter()
                .map(|layer| {
                    (
                        layer.key().to_string(),
                        LayerStats {
                            opaque: self.layer_opaque(*layer),
                            transparent: self.size * self.size - self.layer_opaque(*layer),
                            colours_used: self
                                .layers
                                .get(*layer)
                                .iter()
                                .filter(|v| **v != 0)
                                .map(|v| *v as usize)
                                .collect::<std::collections::BTreeSet<_>>()
                                .len(),
                        },
                    )
                })
                .collect(),
            totals: Totals {
                layer_cells: self.size * self.size * Layer::ALL.len(),
                composed_opaque: (0..self.size)
                    .flat_map(|y| (0..self.size).map(move |x| (x, y)))
                    .filter(|(x, y)| self.composed_index(*x, *y) != 0)
                    .count(),
                composed_transparent: (0..self.size)
                    .flat_map(|y| (0..self.size).map(move |x| (x, y)))
                    .filter(|(x, y)| self.composed_index(*x, *y) == 0)
                    .count(),
                colours_used: self.colours_used(),
            },
            files: ReportFiles {
                json: file_if_exists(dir, &json_name),
                png: file_if_exists(dir, &png_name),
                report: report_name,
            },
            importer: ImporterNote {
                png_decoder_ok: true,
                manifest_id_required: true,
                json_consumed: false,
                note: IMPORTER_NOTE.to_string(),
            },
            checks: BTreeMap::from([
                ("bounds".to_string(), "ok".to_string()),
                ("palette".to_string(), format!("{PALETTE_ID} (16 colours)")),
                ("alpha".to_string(), "binary".to_string()),
                ("path".to_string(), "slug only".to_string()),
            ]),
        };
        let mut text =
            serde_json::to_string_pretty(&report).map_err(|err| format!("serialize: {err}"))?;
        text.push('\n');
        Ok(text)
    }

    pub fn write_report(&self, dir: &Path) -> Result<PathBuf, String> {
        std::fs::create_dir_all(dir).map_err(|err| format!("create {}: {err}", dir.display()))?;
        let path = output_path(dir, &self.name, "report.json")?;
        std::fs::write(&path, self.report_json(dir)?)
            .map_err(|err| format!("write {}: {err}", path.display()))?;
        Ok(path)
    }
}

#[derive(Debug, Serialize)]
struct LayerStats {
    opaque: usize,
    transparent: usize,
    colours_used: usize,
}

#[derive(Debug, Serialize)]
struct Totals {
    layer_cells: usize,
    composed_opaque: usize,
    composed_transparent: usize,
    colours_used: usize,
}

#[derive(Debug, Serialize)]
struct ReportFiles {
    #[serde(skip_serializing_if = "Option::is_none")]
    json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    png: Option<String>,
    report: String,
}

#[derive(Debug, Serialize)]
struct ImporterNote {
    png_decoder_ok: bool,
    manifest_id_required: bool,
    json_consumed: bool,
    note: String,
}

#[derive(Debug, Serialize)]
struct ContentReport {
    schema_version: u32,
    name: String,
    size: usize,
    palette: String,
    alpha: String,
    layers: BTreeMap<String, LayerStats>,
    totals: Totals,
    files: ReportFiles,
    importer: ImporterNote,
    checks: BTreeMap<String, String>,
}

fn file_if_exists(dir: &Path, name: &str) -> Option<String> {
    dir.join(name).is_file().then(|| name.to_string())
}

// ---------------------------------------------------------------------------
// Path and alpha validation
// ---------------------------------------------------------------------------

/// File names are strict lowercase slugs. This rejects traversal, separators,
/// drive letters, hidden names and platform-reserved characters.
pub fn validate_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("name is empty".to_string());
    }
    if name.len() > MAX_NAME_LEN {
        return Err(format!("name is longer than {MAX_NAME_LEN} characters"));
    }
    if name == "." || name == ".." {
        return Err("name must not be . or ..".to_string());
    }
    let mut chars = name.chars();
    let first = chars.next().unwrap_or(' ');
    if !first.is_ascii_lowercase() && !first.is_ascii_digit() {
        return Err("name must start with a lowercase letter or digit".to_string());
    }
    for ch in name.chars() {
        if !ch.is_ascii_lowercase() && !ch.is_ascii_digit() && ch != '_' && ch != '-' {
            return Err(format!(
                "name contains {ch:?}; use lowercase letters, digits, _ or -"
            ));
        }
    }
    Ok(())
}

/// Build one file inside `dir`. Name validation makes traversal impossible;
/// the lexical parent check keeps that invariant explicit.
pub fn output_path(dir: &Path, name: &str, ext: &str) -> Result<PathBuf, String> {
    validate_name(name)?;
    let file = match ext {
        "json" => format!("{name}.json"),
        "png" => format!("{name}.png"),
        "report.json" => format!("{name}.report.json"),
        _ => return Err(format!("unsupported extension {ext}")),
    };
    let path = dir.join(&file);
    if path.parent() != Some(dir) {
        return Err("resolved path escaped the output directory".to_string());
    }
    Ok(path)
}

pub fn validate_alpha(rgba: &[u8]) -> Result<(), String> {
    if rgba.len() % 4 != 0 {
        return Err("RGBA buffer length is not divisible by 4".to_string());
    }
    for (index, pixel) in rgba.chunks_exact(4).enumerate() {
        if pixel[3] != 0 && pixel[3] != 255 {
            return Err(format!(
                "pixel {index} has alpha {} (pixel art must be binary)",
                pixel[3]
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// PNG encoder (no external dependencies)
// ---------------------------------------------------------------------------

fn adler32(data: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + byte as u32) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                0xEDB8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

fn zlib_store(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + raw.len() / 1024 + 16);
    out.extend_from_slice(&[0x78, 0x01]);
    let mut chunks = raw.chunks(65_535).peekable();
    while let Some(chunk) = chunks.next() {
        let last = chunks.peek().is_none();
        out.push(if last { 1 } else { 0 });
        let len = chunk.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

/// Minimal deterministic RGBA8 PNG encoder (filter 0, stored deflate blocks).
pub fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    assert_eq!(
        rgba.len(),
        width as usize * height as usize * 4,
        "RGBA buffer does not match the image size"
    );
    let stride = width as usize * 4;
    let mut filtered = Vec::with_capacity(height as usize * (stride + 1));
    for row in 0..height as usize {
        filtered.push(0);
        filtered.extend_from_slice(&rgba[row * stride..(row + 1) * stride]);
    }

    let mut out = Vec::new();
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_chunk(&mut out, b"IHDR", &ihdr);
    push_chunk(&mut out, b"IDAT", &zlib_store(&filtered));
    push_chunk(&mut out, b"IEND", &[]);
    out
}

// ---------------------------------------------------------------------------
// Editor state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Pencil,
    Eraser,
    Fill,
    Picker,
}

impl Tool {
    pub const ALL: [Self; 4] = [Self::Pencil, Self::Eraser, Self::Fill, Self::Picker];

    pub fn label(self) -> &'static str {
        match self {
            Self::Pencil => "PENCIL",
            Self::Eraser => "ERASER",
            Self::Fill => "FILL",
            Self::Picker => "PICKER",
        }
    }

    pub fn shortcut(self) -> &'static str {
        match self {
            Self::Pencil => "B",
            Self::Eraser => "E",
            Self::Fill => "G",
            Self::Picker => "I",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputTarget {
    AssetsAi,
    ModsEditor,
}

impl OutputTarget {
    pub const ALL: [Self; 2] = [Self::AssetsAi, Self::ModsEditor];

    pub fn label(self) -> &'static str {
        match self {
            Self::AssetsAi => "assets/ai/editor",
            Self::ModsEditor => "mods/editor",
        }
    }

    pub fn relative_dir(self) -> &'static str {
        self.label()
    }
}

/// Repository root used for the relative output folders. Searching parents
/// makes the editor work when the game is launched from `target/release`.
pub fn project_root() -> PathBuf {
    let start = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    for candidate in start.ancestors() {
        if candidate.join("assets").is_dir()
            && candidate.join("tools").join("import_assets.py").is_file()
        {
            return candidate.to_path_buf();
        }
    }
    for candidate in start.ancestors() {
        if candidate.join("Cargo.toml").is_file() && candidate.join("assets").is_dir() {
            return candidate.to_path_buf();
        }
    }
    start
}

pub struct DesignEditor {
    open: bool,
    pub doc: Document,
    name_input: String,
    tool: Tool,
    color: u8,
    alpha: u8,
    layer: Layer,
    mirror_x: bool,
    zoom: f32,
    undo: Vec<Document>,
    redo: Vec<Document>,
    stroke_active: bool,
    texture: Option<TextureHandle>,
    texture_dirty: bool,
    target: OutputTarget,
    status: Option<(String, bool)>,
}

impl Default for DesignEditor {
    fn default() -> Self {
        let doc = Document::new(SMALL, "untitled").expect("16x16 untitled is valid");
        Self {
            open: false,
            name_input: doc.name.clone(),
            doc,
            tool: Tool::Pencil,
            color: 15,
            alpha: 255,
            layer: Layer::Base,
            mirror_x: false,
            zoom: 12.0,
            undo: Vec::new(),
            redo: Vec::new(),
            stroke_active: false,
            texture: None,
            texture_dirty: true,
            target: OutputTarget::AssetsAi,
            status: None,
        }
    }
}

impl DesignEditor {
    pub fn is_open(&self) -> bool {
        self.open
    }

    pub fn open(&mut self) {
        self.open = true;
        self.texture_dirty = true;
    }

    pub fn close(&mut self) {
        self.open = false;
        self.stroke_active = false;
    }

    pub fn output_dir(&self) -> PathBuf {
        project_root().join(self.target.relative_dir())
    }

    fn push_undo(&mut self) {
        self.undo.push(self.doc.clone());
        if self.undo.len() > MAX_UNDO {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    pub fn undo(&mut self) -> bool {
        let Some(previous) = self.undo.pop() else {
            return false;
        };
        self.redo.push(std::mem::replace(&mut self.doc, previous));
        self.name_input = self.doc.name.clone();
        self.texture_dirty = true;
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo.pop() else {
            return false;
        };
        self.undo.push(std::mem::replace(&mut self.doc, next));
        self.name_input = self.doc.name.clone();
        self.texture_dirty = true;
        true
    }

    fn set_status(&mut self, message: impl Into<String>, ok: bool) {
        self.status = Some((message.into(), ok));
    }

    fn change_size(&mut self, size: usize) {
        if self.doc.size == size {
            return;
        }
        match self.doc.resized(size) {
            Ok(next) => {
                self.push_undo();
                self.doc = next;
                self.texture_dirty = true;
                self.set_status(format!("Canvas resized to {size} x {size}"), true);
            }
            Err(err) => self.set_status(err, false),
        }
    }

    fn clear_canvas(&mut self) {
        self.push_undo();
        self.doc.clear();
        self.texture_dirty = true;
        self.set_status("Canvas cleared (Ctrl+Z restores it)", true);
    }

    fn save_json(&mut self) {
        let name = self.name_input.trim().to_string();
        if let Err(err) = validate_name(&name) {
            self.set_status(err, false);
            return;
        }
        let previous = self.doc.name.clone();
        self.doc.name = name.clone();
        if let Err(err) = self.doc.validate() {
            self.doc.name = previous;
            self.set_status(err, false);
            return;
        }
        let dir = self.output_dir();
        match self.doc.save_to_dir(&dir) {
            Ok(path) => {
                let report = self.doc.write_report(&dir);
                let mut message = format!("Saved {}", path.display());
                if let Err(err) = report {
                    message.push_str(&format!(" (report failed: {err})"));
                }
                self.set_status(message, true);
            }
            Err(err) => self.set_status(err, false),
        }
    }

    fn load_json(&mut self) {
        let name = self.name_input.trim().to_string();
        if let Err(err) = validate_name(&name) {
            self.set_status(err, false);
            return;
        }
        let dir = self.output_dir();
        match Document::load_from_dir(&dir, &name) {
            Ok(doc) => {
                self.doc = doc;
                self.name_input = name;
                self.undo.clear();
                self.redo.clear();
                self.texture_dirty = true;
                self.set_status(
                    format!(
                        "Loaded {}",
                        dir.join(format!("{}.json", self.doc.name)).display()
                    ),
                    true,
                );
            }
            Err(err) => self.set_status(err, false),
        }
    }

    fn export_png(&mut self) {
        let name = self.name_input.trim().to_string();
        if let Err(err) = validate_name(&name) {
            self.set_status(err, false);
            return;
        }
        let previous = self.doc.name.clone();
        self.doc.name = name;
        if let Err(err) = self.doc.validate() {
            self.doc.name = previous;
            self.set_status(err, false);
            return;
        }
        let dir = self.output_dir();
        match self.doc.export_png_to_dir(&dir) {
            Ok(path) => {
                let report = self.doc.write_report(&dir);
                let mut message = format!(
                    "Exported {} x {} RGBA to {}",
                    self.doc.size,
                    self.doc.size,
                    path.display()
                );
                if let Err(err) = report {
                    message.push_str(&format!(" (report failed: {err})"));
                }
                self.set_status(message, true);
            }
            Err(err) => self.set_status(err, false),
        }
    }

    fn ensure_texture(&mut self, ctx: &egui::Context) {
        if !self.texture_dirty && self.texture.is_some() {
            return;
        }
        let size = self.doc.size;
        let rgba = self.doc.composed_rgba();
        let image = ColorImage::from_rgba_unmultiplied([size, size], &rgba);
        match &mut self.texture {
            Some(texture) => texture.set(image, TextureOptions::NEAREST),
            None => {
                self.texture =
                    Some(ctx.load_texture("design_editor_preview", image, TextureOptions::NEAREST));
            }
        }
        self.texture_dirty = false;
    }

    fn cell_at(&self, rect: Rect, pos: Pos2) -> Option<(usize, usize)> {
        if !rect.contains(pos) {
            return None;
        }
        let x = ((pos.x - rect.left()) / self.zoom).floor() as isize;
        let y = ((pos.y - rect.top()) / self.zoom).floor() as isize;
        if x < 0 || y < 0 || x as usize >= self.doc.size || y as usize >= self.doc.size {
            return None;
        }
        Some((x as usize, y as usize))
    }

    /// Apply the active tool at one canvas cell. Undo is the caller's job.
    fn apply_at(&mut self, x: usize, y: usize) -> bool {
        match self.tool {
            Tool::Pencil => {
                let value = if self.alpha == 0 { 0 } else { self.color };
                self.doc.paint(self.layer, x, y, value, self.mirror_x) > 0
            }
            Tool::Eraser => self.doc.paint(self.layer, x, y, 0, self.mirror_x) > 0,
            Tool::Fill => {
                let value = if self.alpha == 0 { 0 } else { self.color };
                self.doc.flood_fill(self.layer, x, y, value, self.mirror_x) > 0
            }
            Tool::Picker => {
                let picked = self.doc.composed_index(x, y);
                if picked == 0 {
                    self.tool = Tool::Eraser;
                    self.set_status("Picked transparency: eraser selected", true);
                } else {
                    self.color = picked;
                    self.alpha = 255;
                    self.set_status(
                        format!(
                            "Picked palette index {picked} (#{:02X}{:02X}{:02X})",
                            palette_rgb(picked).unwrap().0,
                            palette_rgb(picked).unwrap().1,
                            palette_rgb(picked).unwrap().2
                        ),
                        true,
                    );
                }
                false
            }
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        let (b, e, g, i, m, undo, redo) = ctx.input(|input| {
            let ctrl = input.modifiers.ctrl;
            let shift = input.modifiers.shift;
            (
                input.key_pressed(egui::Key::B),
                input.key_pressed(egui::Key::E),
                input.key_pressed(egui::Key::G),
                input.key_pressed(egui::Key::I),
                input.key_pressed(egui::Key::M),
                ctrl && !shift && input.key_pressed(egui::Key::Z),
                ctrl && (input.key_pressed(egui::Key::Y)
                    || (shift && input.key_pressed(egui::Key::Z))),
            )
        });
        if b {
            self.tool = Tool::Pencil;
        }
        if e {
            self.tool = Tool::Eraser;
        }
        if g {
            self.tool = Tool::Fill;
        }
        if i {
            self.tool = Tool::Picker;
        }
        if m {
            self.mirror_x = !self.mirror_x;
        }
        if undo && self.undo() {
            self.set_status("Undo", true);
        }
        if redo && self.redo() {
            self.set_status("Redo", true);
        }
    }

    pub fn ui(&mut self, ctx: &egui::Context) {
        if !self.open {
            return;
        }
        if ctx.input(|input| input.key_pressed(egui::Key::Escape)) {
            self.close();
            return;
        }
        self.handle_shortcuts(ctx);

        let mut open = true;
        egui::Window::new("PIXEL DESIGN STUDIO")
            .id(egui::Id::new("genesis_design_editor_window"))
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(980.0)
            .default_height(690.0)
            .min_width(900.0)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                self.body(ui);
            });
        if !open {
            self.close();
        }
    }

    fn body(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(
                Vec2::new(164.0, 0.0),
                egui::Layout::top_down(egui::Align::Min),
                |ui| self.left_panel(ui),
            );
            ui.add_space(6.0);
            ui.allocate_ui_with_layout(
                Vec2::new(520.0, 0.0),
                egui::Layout::top_down(egui::Align::Min),
                |ui| self.canvas_panel(ui),
            );
            ui.add_space(6.0);
            ui.allocate_ui_with_layout(
                Vec2::new(238.0, 0.0),
                egui::Layout::top_down(egui::Align::Min),
                |ui| self.right_panel(ui),
            );
        });
    }

    fn left_panel(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("TOOLS").size(10.0).strong());
        for tool in Tool::ALL {
            let text = format!("{}  [{}]", tool.label(), tool.shortcut());
            if ui
                .selectable_label(self.tool == tool, text)
                .on_hover_text(tool_hint(tool))
                .clicked()
            {
                self.tool = tool;
            }
        }

        ui.add_space(4.0);
        ui.separator();
        ui.label(RichText::new("PALETTE (16)").size(10.0).strong());
        egui::Grid::new("design_editor_palette")
            .num_columns(4)
            .spacing([5.0, 5.0])
            .show(ui, |ui| {
                for index in 1..=16u8 {
                    if palette_swatch(ui, index, self.color == index && self.alpha == 255).clicked()
                    {
                        self.color = index;
                        self.alpha = 255;
                    }
                    if index % 4 == 0 {
                        ui.end_row();
                    }
                }
            });

        ui.add_space(2.0);
        ui.label(RichText::new("ALPHA").size(10.0).strong());
        ui.horizontal(|ui| {
            if ui.selectable_label(self.alpha == 255, "OPAQUE").clicked() {
                self.alpha = 255;
            }
            if ui.selectable_label(self.alpha == 0, "CLEAR").clicked() {
                self.alpha = 0;
            }
        });

        ui.add_space(4.0);
        ui.separator();
        ui.label(RichText::new("LAYER").size(10.0).strong());
        for layer in Layer::ALL {
            if ui
                .selectable_label(self.layer == layer, layer.label())
                .clicked()
            {
                self.layer = layer;
            }
        }

        ui.add_space(4.0);
        ui.separator();
        ui.label(RichText::new("SIZE").size(10.0).strong());
        ui.horizontal(|ui| {
            if ui
                .selectable_label(self.doc.size == SMALL, "16 x 16")
                .clicked()
            {
                self.change_size(SMALL);
            }
            if ui
                .selectable_label(self.doc.size == LARGE, "32 x 32")
                .clicked()
            {
                self.change_size(LARGE);
            }
        });

        ui.add_space(4.0);
        ui.checkbox(&mut self.mirror_x, "Mirror X  [M]");
        ui.horizontal(|ui| {
            if ui.button("UNDO").on_hover_text("Ctrl+Z").clicked() {
                if self.undo() {
                    self.set_status("Undo", true);
                }
            }
            if ui.button("REDO").on_hover_text("Ctrl+Y").clicked() {
                if self.redo() {
                    self.set_status("Redo", true);
                }
            }
        });
        if ui.button("CLEAR LAYERS").clicked() {
            self.clear_canvas();
        }
    }

    fn canvas_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("CANVAS {} x {}", self.doc.size, self.doc.size))
                    .size(10.0)
                    .strong(),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add(
                    egui::Slider::new(&mut self.zoom, MIN_ZOOM..=MAX_ZOOM)
                        .integer()
                        .suffix("x"),
                );
            });
        });

        let pixel = self.doc.size as f32 * self.zoom;
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(pixel), Sense::click_and_drag());

        if response.hovered() {
            let scroll = ui.input(|input| input.raw_scroll_delta.y);
            if scroll.abs() > 0.5 {
                let before = self.zoom;
                self.zoom = (self.zoom + scroll.signum()).clamp(MIN_ZOOM, MAX_ZOOM);
                if (before - self.zoom).abs() > f32::EPSILON {
                    ui.ctx().request_repaint();
                }
            }
        }

        let mut changed = false;
        if response.is_pointer_button_down_on() {
            if let Some(pos) = response.interact_pointer_pos() {
                if let Some((x, y)) = self.cell_at(rect, pos) {
                    match self.tool {
                        Tool::Pencil | Tool::Eraser => {
                            if !self.stroke_active {
                                self.push_undo();
                                self.stroke_active = true;
                            }
                            changed |= self.apply_at(x, y);
                        }
                        Tool::Fill | Tool::Picker => {}
                    }
                }
            }
        } else {
            self.stroke_active = false;
        }
        if response.clicked() {
            if let Some(pos) = response.interact_pointer_pos() {
                if let Some((x, y)) = self.cell_at(rect, pos) {
                    if self.tool == Tool::Fill {
                        self.push_undo();
                        let value = if self.alpha == 0 { 0 } else { self.color };
                        changed |= self.doc.flood_fill(self.layer, x, y, value, self.mirror_x) > 0;
                    } else if self.tool == Tool::Picker {
                        self.apply_at(x, y);
                    }
                }
            }
        }
        if changed {
            self.texture_dirty = true;
        }

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::from_rgb(10, 14, 22));
        for y in 0..self.doc.size {
            for x in 0..self.doc.size {
                let cell = Rect::from_min_size(
                    Pos2::new(
                        rect.left() + x as f32 * self.zoom,
                        rect.top() + y as f32 * self.zoom,
                    ),
                    Vec2::splat(self.zoom),
                );
                let value = self.doc.composed_index(x, y);
                let color = if value == 0 {
                    if (x + y) % 2 == 0 {
                        Color32::from_rgb(25, 31, 43)
                    } else {
                        Color32::from_rgb(19, 24, 34)
                    }
                } else {
                    palette_color(value)
                };
                painter.rect_filled(cell, 0.0, color);
            }
        }
        if self.zoom >= 6.0 {
            let grid = Stroke::new(1.0, Color32::from_rgba_unmultiplied(120, 145, 180, 38));
            for step in 0..=self.doc.size {
                let offset = step as f32 * self.zoom;
                painter.line_segment(
                    [
                        Pos2::new(rect.left() + offset, rect.top()),
                        Pos2::new(rect.left() + offset, rect.bottom()),
                    ],
                    grid,
                );
                painter.line_segment(
                    [
                        Pos2::new(rect.left(), rect.top() + offset),
                        Pos2::new(rect.right(), rect.top() + offset),
                    ],
                    grid,
                );
            }
        }
        painter.rect_stroke(
            rect,
            0.0,
            Stroke::new(1.0, Color32::from_rgb(120, 145, 180)),
            egui::StrokeKind::Inside,
        );
        if let Some(pos) = response.hover_pos() {
            if let Some((x, y)) = self.cell_at(rect, pos) {
                let cell = Rect::from_min_size(
                    Pos2::new(
                        rect.left() + x as f32 * self.zoom,
                        rect.top() + y as f32 * self.zoom,
                    ),
                    Vec2::splat(self.zoom),
                );
                painter.rect_stroke(
                    cell,
                    0.0,
                    Stroke::new(1.5, Color32::WHITE),
                    egui::StrokeKind::Inside,
                );
            }
        }

        ui.add_space(3.0);
        let mut legend = format!(
            "{} x {}  ·  {} active  ·  {}% zoom  ·  {}",
            self.doc.size,
            self.doc.size,
            self.layer.label(),
            (self.zoom / MIN_ZOOM * 100.0).round(),
            if self.mirror_x {
                "MIRROR ON"
            } else {
                "MIRROR OFF"
            }
        );
        if let Some((x, y)) = response.hover_pos().and_then(|pos| self.cell_at(rect, pos)) {
            legend.push_str(&format!("  ·  cell {},{}", x, y));
        }
        ui.label(
            RichText::new(legend)
                .size(9.0)
                .color(Color32::from_gray(150)),
        );
    }

    fn right_panel(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("PREVIEW").size(10.0).strong());
        self.ensure_texture(ui.ctx());
        if let Some(texture) = &self.texture {
            ui.horizontal(|ui| {
                let (small, _) =
                    ui.allocate_exact_size(Vec2::splat(self.doc.size as f32), Sense::hover());
                draw_checker(ui.painter(), small, 4.0);
                ui.painter().image(
                    texture.id(),
                    small,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new("1:1 ACTUAL")
                            .size(8.5)
                            .color(Color32::from_gray(150)),
                    );
                    ui.label(
                        RichText::new(format!("{} x {} px", self.doc.size, self.doc.size))
                            .size(8.5)
                            .color(Color32::from_gray(150)),
                    );
                });
            });
            ui.add_space(3.0);
            let side = 128.0;
            let (large, _) = ui.allocate_exact_size(Vec2::splat(side), Sense::hover());
            draw_checker(ui.painter(), large, 8.0);
            ui.painter().image(
                texture.id(),
                large,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
            ui.label(
                RichText::new("4x GAME PREVIEW")
                    .size(8.5)
                    .color(Color32::from_gray(150)),
            );
        }

        ui.add_space(4.0);
        ui.separator();
        ui.label(RichText::new("FILE (a-z 0-9 _ -)").size(10.0).strong());
        ui.add(
            egui::TextEdit::singleline(&mut self.name_input)
                .desired_width(f32::INFINITY)
                .hint_text("my_sprite"),
        );
        egui::ComboBox::from_id_salt("design_editor_target")
            .selected_text(self.target.label())
            .width(210.0)
            .show_ui(ui, |ui| {
                for target in OutputTarget::ALL {
                    ui.selectable_value(&mut self.target, target, target.label());
                }
            });
        ui.horizontal(|ui| {
            if ui.button("SAVE JSON").clicked() {
                self.save_json();
            }
            if ui.button("LOAD").clicked() {
                self.load_json();
            }
        });
        if ui.button("EXPORT PNG RGBA").clicked() {
            self.export_png();
        }
        ui.label(
            RichText::new(self.output_dir().display().to_string())
                .size(8.5)
                .color(Color32::from_gray(140)),
        );

        if let Some((message, ok)) = &self.status {
            ui.add_space(2.0);
            ui.label(RichText::new(message).size(9.0).color(if *ok {
                Color32::from_rgb(120, 210, 140)
            } else {
                Color32::from_rgb(230, 120, 110)
            }));
        }

        ui.add_space(4.0);
        ui.separator();
        ui.label(RichText::new("IMPORTER").size(10.0).strong());
        ui.label(
            RichText::new(IMPORTER_NOTE)
                .size(8.5)
                .color(Color32::from_gray(155)),
        );
        ui.add_space(3.0);
        ui.label(
            RichText::new("Esc closes  ·  Ctrl+Z undo  ·  Ctrl+Y redo  ·  wheel zooms")
                .size(8.5)
                .color(Color32::from_gray(130)),
        );
    }
}

fn tool_hint(tool: Tool) -> &'static str {
    match tool {
        Tool::Pencil => "Paint the selected palette colour (B)",
        Tool::Eraser => "Clear pixels to transparent alpha (E)",
        Tool::Fill => "Flood fill the connected region (G)",
        Tool::Picker => "Sample the top composited colour (I)",
    }
}

fn palette_swatch(ui: &mut egui::Ui, index: u8, selected: bool) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(29.0), Sense::click());
    let (r, g, b) = palette_rgb(index).unwrap_or((0, 0, 0));
    ui.painter()
        .rect_filled(rect, 2.0, Color32::from_rgb(r, g, b));
    let stroke = if selected {
        Stroke::new(2.0, Color32::WHITE)
    } else {
        Stroke::new(1.0, Color32::from_rgb(70, 82, 100))
    };
    ui.painter()
        .rect_stroke(rect, 2.0, stroke, egui::StrokeKind::Inside);
    response.on_hover_text(format!("#{:02X}{:02X}{:02X}  palette {}", r, g, b, index))
}

fn draw_checker(painter: &egui::Painter, rect: Rect, cell: f32) {
    painter.rect_filled(rect, 2.0, Color32::from_rgb(30, 36, 48));
    let cols = (rect.width() / cell).ceil() as usize;
    let rows = (rect.height() / cell).ceil() as usize;
    for y in 0..rows {
        for x in 0..cols {
            if (x + y) % 2 == 0 {
                let min = Pos2::new(rect.left() + x as f32 * cell, rect.top() + y as f32 * cell);
                let max = Pos2::new(
                    (min.x + cell).min(rect.right()),
                    (min.y + cell).min(rect.bottom()),
                );
                painter.rect_filled(
                    Rect::from_min_max(min, max),
                    0.0,
                    Color32::from_rgb(42, 50, 64),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "genesis_design_editor_{}_{}",
            std::process::id(),
            label
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn sample() -> Document {
        let mut doc = Document::new(SMALL, "test_sprite").unwrap();
        doc.set_pixel(Layer::Base, 1, 1, 2);
        doc.set_pixel(Layer::Base, 2, 1, 6);
        doc.set_pixel(Layer::Overlay, 1, 1, 10);
        doc
    }

    #[test]
    fn canvas_bounds_reject_outside_writes_and_fills() {
        let mut doc = Document::new(SMALL, "bounds").unwrap();
        assert!(!doc.set_pixel(Layer::Base, -1, 0, 1));
        assert!(!doc.set_pixel(Layer::Base, 0, -1, 1));
        assert!(!doc.set_pixel(Layer::Base, SMALL as i32, 0, 1));
        assert!(!doc.set_pixel(Layer::Base, 0, SMALL as i32, 1));
        assert!(!doc.set_pixel(Layer::Base, 0, 0, 17));
        assert!(doc.set_pixel(Layer::Base, SMALL as i32 - 1, SMALL as i32 - 1, 16));
        assert_eq!(doc.flood_fill(Layer::Base, SMALL, 0, 3, false), 0);
        assert_eq!(doc.get(Layer::Base, SMALL, 0), 0);
        assert_eq!(doc.get(Layer::Base, SMALL - 1, SMALL - 1), 16);
    }

    #[test]
    fn undo_redo_restores_document_state() {
        let mut editor = DesignEditor::default();
        let before = editor.doc.clone();
        editor.push_undo();
        editor.doc.set_pixel(Layer::Base, 4, 4, 8);
        assert_eq!(editor.doc.get(Layer::Base, 4, 4), 8);
        assert!(editor.undo());
        assert_eq!(editor.doc, before);
        assert!(editor.redo());
        assert_eq!(editor.doc.get(Layer::Base, 4, 4), 8);
        assert!(!editor.redo());
    }

    #[test]
    fn flood_fill_is_bounded_and_respects_walls() {
        let mut doc = Document::new(SMALL, "fill").unwrap();
        for y in 0..SMALL {
            doc.set_pixel(Layer::Base, 8, y as i32, 1);
        }
        let changed = doc.flood_fill(Layer::Base, 0, 0, 5, false);
        assert_eq!(changed, 8 * SMALL);
        assert_eq!(doc.get(Layer::Base, 7, 0), 5);
        assert_eq!(doc.get(Layer::Base, 8, 0), 1);
        assert_eq!(doc.get(Layer::Base, 9, 0), 0);
        assert_eq!(doc.flood_fill(Layer::Base, 0, 0, 5, false), 0);
    }

    #[test]
    fn mirror_paints_both_sides_exactly_once() {
        let mut doc = Document::new(SMALL, "mirror").unwrap();
        assert_eq!(doc.paint(Layer::Base, 2, 3, 4, true), 2);
        assert_eq!(doc.get(Layer::Base, 2, 3), 4);
        assert_eq!(doc.get(Layer::Base, SMALL - 3, 3), 4);
        assert_eq!(doc.paint(Layer::Base, 2, 3, 4, true), 0);
    }

    #[test]
    fn save_load_json_round_trip() {
        let dir = temp_dir("round_trip");
        let doc = sample();
        let path = doc.save_to_dir(&dir).unwrap();
        assert!(path.is_file());
        let loaded = Document::load_from_dir(&dir, "test_sprite").unwrap();
        assert_eq!(loaded, doc);
        let text = doc.to_json_string().unwrap();
        assert_eq!(text, loaded.to_json_string().unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn png_header_and_dimensions_are_exact() {
        for size in [SMALL, LARGE] {
            let doc = Document::new(size, "png_size").unwrap();
            let png = doc.export_png_bytes().unwrap();
            assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
            assert_eq!(&png[12..16], b"IHDR");
            let width = u32::from_be_bytes(png[16..20].try_into().unwrap());
            let height = u32::from_be_bytes(png[20..24].try_into().unwrap());
            assert_eq!(width as usize, size);
            assert_eq!(height as usize, size);
            assert_eq!(png[24], 8);
            assert_eq!(png[25], 6);
            assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
        }
    }

    #[test]
    fn invalid_paths_and_names_are_rejected() {
        for name in [
            "",
            ".",
            "..",
            "../escape",
            "a/b",
            "a\\b",
            "C:evil",
            "/abs",
            "UPPER",
            "a b",
        ] {
            assert!(validate_name(name).is_err(), "accepted {name:?}");
        }
        let dir = Path::new("out");
        assert!(output_path(dir, "../evil", "png").is_err());
        assert!(output_path(dir, "good_name", "exe").is_err());
        assert_eq!(
            output_path(dir, "good_name", "png").unwrap(),
            PathBuf::from("out").join("good_name.png")
        );
    }

    #[test]
    fn deterministic_export_and_report() {
        let dir = temp_dir("deterministic");
        let doc = sample();
        let first = doc.export_png_bytes().unwrap();
        let second = doc.export_png_bytes().unwrap();
        assert_eq!(first, second);
        assert_eq!(doc.to_json_string().unwrap(), doc.to_json_string().unwrap());
        assert_eq!(
            doc.report_json(&dir).unwrap(),
            doc.report_json(&dir).unwrap()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validation_rejects_bad_size_palette_and_cells() {
        assert!(Document::new(20, "bad_size").is_err());
        let mut doc = Document::new(SMALL, "valid_name").unwrap();
        doc.layers.base[0] = 17;
        assert!(doc.validate().is_err());
        let mut doc = Document::new(SMALL, "valid_name2").unwrap();
        doc.palette = "other".to_string();
        assert!(doc.validate().is_err());
        let mut doc = Document::new(SMALL, "valid_name3").unwrap();
        doc.layers.overlay.pop();
        assert!(doc.validate().is_err());
    }

    #[test]
    fn layers_compose_from_top_to_bottom() {
        let mut doc = Document::new(SMALL, "layers").unwrap();
        doc.set_pixel(Layer::Base, 0, 0, 1);
        doc.set_pixel(Layer::Overlay, 0, 0, 2);
        doc.set_pixel(Layer::Accent, 0, 0, 3);
        assert_eq!(doc.composed_index(0, 0), 3);
        doc.set_pixel(Layer::Accent, 0, 0, 0);
        assert_eq!(doc.composed_index(0, 0), 2);
        doc.set_pixel(Layer::Overlay, 0, 0, 0);
        assert_eq!(doc.composed_index(0, 0), 1);
        assert_eq!(doc.composed_index(1, 1), 0);
    }

    #[test]
    fn exported_alpha_is_binary() {
        let doc = sample();
        let rgba = doc.composed_rgba();
        validate_alpha(&rgba).unwrap();
        for pixel in rgba.chunks_exact(4) {
            assert!(pixel[3] == 0 || pixel[3] == 255);
        }
        assert!(validate_alpha(&[10, 20, 30, 128]).is_err());
        assert!(validate_alpha(&[0, 0, 0]).is_err());
    }

    #[test]
    fn clear_and_resize_are_undoable_and_bounded() {
        let mut editor = DesignEditor::default();
        editor.doc.set_pixel(Layer::Base, 0, 0, 5);
        editor.clear_canvas();
        assert_eq!(editor.doc.layer_opaque(Layer::Base), 0);
        assert!(editor.undo());
        assert_eq!(editor.doc.get(Layer::Base, 0, 0), 5);
        editor.change_size(LARGE);
        assert_eq!(editor.doc.size, LARGE);
        assert_eq!(editor.doc.get(Layer::Base, 0, 0), 5);
        assert_eq!(editor.doc.get(Layer::Base, LARGE - 1, LARGE - 1), 0);
        assert!(editor.doc.set_pixel(Layer::Base, LARGE as i32, 0, 1) == false);
    }
}
