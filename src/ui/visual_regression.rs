//! Golden-hash visual regression tests for the procedural pixel art.
//!
//! Every rendered contact sheet is hashed (SHA-256 over its PPM bytes) and the
//! digest is compared against `tests/golden_art.txt`. Full images are never
//! committed, so the golden file stays tiny and reviewable. On an intentional
//! art change, regenerate the hashes with:
//!
//! ```text
//! GENESIS_UPDATE_GOLDEN=1 cargo test --release visual_regression -- --test-threads=1
//! ```
//!
//! on PowerShell: `$env:GENESIS_UPDATE_GOLDEN = "1"; cargo test ...` or use
//! `scripts/art_regression.ps1 -Update`.
//!
//! The sheets are rendered from the same pure CPU canvas code the game uses,
//! with no `egui::Context`, GPU adapter or window. Rendering is deterministic
//! and bounded: roughly a thousand small canvases across seven sheets.

use super::*;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const GOLDEN_REL: &str = "tests/golden_art.txt";
const UPDATE_ENV: &str = "GENESIS_UPDATE_GOLDEN";
const SHEET_BG: [u8; 3] = [22, 24, 29];
const HASH_HEX_LEN: usize = 64;

// ===========================================================================
// Contact sheet
// ===========================================================================

/// Opaque RGB canvas assembled from pixel-art cells, one sheet per art family.
struct ContactSheet {
    name: &'static str,
    cols: usize,
    rows: usize,
    cell_w: usize,
    cell_h: usize,
    w: usize,
    h: usize,
    data: Vec<u8>,
}

impl ContactSheet {
    fn new(
        name: &'static str,
        cols: usize,
        rows: usize,
        cell_w: usize,
        cell_h: usize,
        bg: [u8; 3],
    ) -> Self {
        let w = cols * cell_w;
        let h = rows * cell_h;
        let mut data = vec![0_u8; w * h * 3];
        for px in data.chunks_exact_mut(3) {
            px.copy_from_slice(&bg);
        }
        Self {
            name,
            cols,
            rows,
            cell_w,
            cell_h,
            w,
            h,
            data,
        }
    }

    /// Blit one sprite cell at an integer scale, centred in its grid cell. The
    /// source-over blend matches the existing preview dumps so the sheets are
    /// directly comparable when dumped as PPM artifacts.
    fn blit(&mut self, col: usize, row: usize, canvas: &PixelCanvas, tint: [u8; 3], scale: usize) {
        let cw = canvas.w * scale;
        let ch = canvas.h * scale;
        assert!(
            col < self.cols && row < self.rows,
            "cell ({col}, {row}) outside {} sheet grid {}x{}",
            self.name,
            self.cols,
            self.rows
        );
        assert!(
            cw <= self.cell_w && ch <= self.cell_h,
            "canvas {}x{} at {scale}x does not fit {}x{} cell of {}",
            canvas.w,
            canvas.h,
            self.cell_w,
            self.cell_h,
            self.name
        );
        let ox = col * self.cell_w + (self.cell_w - cw) / 2;
        let oy = row * self.cell_h + (self.cell_h - ch) / 2;

        for y in 0..canvas.h {
            for x in 0..canvas.w {
                let si = (y * canvas.w + x) * 4;
                let alpha = canvas.data[si + 3] as u32;
                if alpha == 0 {
                    continue;
                }
                let sr = (canvas.data[si] as u32 * tint[0] as u32 / 255) as u32;
                let sg = (canvas.data[si + 1] as u32 * tint[1] as u32 / 255) as u32;
                let sb = (canvas.data[si + 2] as u32 * tint[2] as u32 / 255) as u32;
                for sy in 0..scale {
                    for sx in 0..scale {
                        let px = ox + x * scale + sx;
                        let py = oy + y * scale + sy;
                        let di = (py * self.w + px) * 3;
                        self.data[di] =
                            ((sr * alpha + self.data[di] as u32 * (255 - alpha)) / 255) as u8;
                        self.data[di + 1] =
                            ((sg * alpha + self.data[di + 1] as u32 * (255 - alpha)) / 255) as u8;
                        self.data[di + 2] =
                            ((sb * alpha + self.data[di + 2] as u32 * (255 - alpha)) / 255) as u8;
                    }
                }
            }
        }
    }

    fn to_ppm(&self) -> Vec<u8> {
        let header = format!("P6\n{} {}\n255\n", self.w, self.h);
        let mut out = Vec::with_capacity(header.len() + self.data.len());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&self.data);
        out
    }

    fn hash_hex(&self) -> String {
        to_hex(&sha256(&self.to_ppm()))
    }
}

// ===========================================================================
// Sheets
// ===========================================================================

const ERAS: [TechEra; 8] = [
    TechEra::StoneAndFire,
    TechEra::Agriculture,
    TechEra::Medicine,
    TechEra::Metallurgy,
    TechEra::WritingAndSchools,
    TechEra::Engineering,
    TechEra::Computing,
    TechEra::Aerospace,
];

const ROLES: [CitizenRole; 4] = [
    CitizenRole::Forager,
    CitizenRole::Builder,
    CitizenRole::Scholar,
    CitizenRole::Healer,
];

fn render_humanoids() -> ContactSheet {
    const SCALE: usize = 3;
    const COLS: usize = 12;
    const CELL_W: usize = 16 * SCALE;
    const CELL_H: usize = 22 * SCALE;
    let total = ERAS.len() * ROLES.len() * WealthTier::ALL.len();
    let rows = total.div_ceil(COLS);
    let mut sheet = ContactSheet::new("humanoids", COLS, rows, CELL_W, CELL_H, SHEET_BG);

    let mut n = 0;
    for era in ERAS {
        let tier = era_visual_tier(era);
        for role in ROLES {
            for wealth in WealthTier::ALL {
                let culture = ALL_CULTURES[n % ALL_CULTURES.len()];
                let col = n % COLS;
                let row = n / COLS;
                n += 1;

                let body = make_humanoid_body_layer(tier, culture, role, wealth, 0, [0; 4]);
                sheet.blit(col, row, &body, [255; 3], SCALE);

                let head = make_humanoid_head_layer(n % 4, [0; 4]);
                sheet.blit(col, row, &head, [222, 178, 144], SCALE);

                if let Some(hat) = humanoid_hat_index(era, role, wealth) {
                    let hat = make_humanoid_hat_layer(hat, [0; 4]);
                    sheet.blit(col, row, &hat, [255; 3], SCALE);
                } else {
                    let hair = make_humanoid_hair_layer(n % 8);
                    sheet.blit(col, row, &hair, [78, 48, 30], SCALE);
                }

                let tool = make_humanoid_tool_layer(tier, role, true, n % 4, [0; 4]);
                sheet.blit(col, row, &tool, [255; 3], SCALE);
            }
        }
    }
    sheet
}

/// Authored north/side bodies, the front pose set and the back/side heads and
/// hair. This sheet is the golden guard for the view/pose atlas: a front
/// recolour slipping into the north cell changes its hash.
fn render_humanoid_views() -> ContactSheet {
    const SCALE: usize = 3;
    const COLS: usize = 8;
    const CELL_W: usize = 16 * SCALE;
    const CELL_H: usize = 22 * SCALE;
    let outline = [18, 16, 22, 255];
    let tier = 2;
    let cult = CultureStyle::Timberland;
    let role = CitizenRole::Builder;
    let wealth = WealthTier::Comfortable;
    let skin = [222, 178, 144];
    let hair_col = [78, 48, 30];

    let mut canvases: Vec<(PixelCanvas, [u8; 3])> = Vec::new();
    for frame in 0..HUMAN_WALK_FRAMES {
        canvases.push((
            make_humanoid_back_body_layer(tier, cult, role, wealth, frame, outline),
            [255; 3],
        ));
    }
    for frame in 0..HUMAN_WALK_FRAMES {
        canvases.push((
            make_humanoid_side_body_layer(tier, cult, role, wealth, frame, outline),
            [255; 3],
        ));
    }
    for pose in FrontPose::ALL {
        canvases.push((
            make_humanoid_pose_body_layer(tier, cult, role, wealth, pose, outline),
            [255; 3],
        ));
    }
    for style in 0..5 {
        canvases.push((make_humanoid_back_head_layer(style, outline), skin));
    }
    for style in 0..5 {
        canvases.push((make_humanoid_side_head_layer(style, outline), skin));
    }
    for style in 0..4 {
        canvases.push((make_humanoid_back_hair_layer(style), hair_col));
    }
    for style in 0..4 {
        canvases.push((make_humanoid_side_hair_layer(style), hair_col));
    }
    for role in [
        CitizenRole::Forager,
        CitizenRole::Builder,
        CitizenRole::Scholar,
        CitizenRole::Healer,
    ] {
        canvases.push((
            make_humanoid_side_tool_layer(tier, role, true, 0, outline),
            [255; 3],
        ));
    }

    let rows = canvases.len().div_ceil(COLS);
    let mut sheet = ContactSheet::new("humanoid_views", COLS, rows, CELL_W, CELL_H, SHEET_BG);
    for (i, (canvas, tint)) in canvases.iter().enumerate() {
        sheet.blit(i % COLS, i / COLS, canvas, *tint, SCALE);
    }
    sheet
}

fn render_animals() -> ContactSheet {
    const SCALE: usize = 3;
    const COLS: usize = 14;
    const ROWS: usize = WILDLIFE_WALK_FRAMES;
    const CELL_W: usize = 18 * SCALE;
    const CELL_H: usize = 16 * SCALE;
    let mut sheet = ContactSheet::new("animals", COLS, ROWS, CELL_W, CELL_H, SHEET_BG);

    for (si, species) in Species::ALL.iter().enumerate() {
        for frame in 0..WILDLIFE_WALK_FRAMES {
            let canvas = make_animal_sprite(*species, frame, [0; 4]);
            sheet.blit(si, frame, &canvas, [255; 3], SCALE);
        }
    }
    sheet
}

fn render_buildings() -> ContactSheet {
    const SCALE: usize = 2;
    const COLS: usize = BuildingMaterial::ALL.len() * ALL_CULTURES.len();
    const CELL_W: usize = 28 * SCALE;
    const CELL_H: usize = 28 * SCALE;
    let mut sheet = ContactSheet::new(
        "buildings",
        COLS,
        ALL_BUILDING_KINDS.len(),
        CELL_W,
        CELL_H,
        SHEET_BG,
    );

    for (ki, kind) in ALL_BUILDING_KINDS.iter().enumerate() {
        for (mi, material) in BuildingMaterial::ALL.iter().enumerate() {
            for (ci, culture) in ALL_CULTURES.iter().enumerate() {
                let wealth = WealthTier::ALL[(mi + ci) % WealthTier::ALL.len()];
                let canvas = make_building_variant(*kind, *material, *culture, wealth, [0; 4]);
                let col = mi * ALL_CULTURES.len() + ci;
                sheet.blit(col, ki, &canvas, [255; 3], SCALE);
            }
        }
    }
    sheet
}

fn render_construction() -> ContactSheet {
    const SCALE: usize = 2;
    let families = ConstructionFamily::ALL;
    let stages = BuildingStage::ALL;
    let cols = stages.len() * families.len();
    const CELL: usize = 28 * SCALE;
    let mut sheet = ContactSheet::new(
        "construction_stages",
        cols,
        ALL_CONSTRUCTION_KINDS.len(),
        CELL,
        CELL,
        SHEET_BG,
    );

    for (ki, kind) in ALL_CONSTRUCTION_KINDS.iter().enumerate() {
        for (fi, family) in families.iter().enumerate() {
            let culture = ALL_CULTURES[(ki + fi) % ALL_CULTURES.len()];
            let wealth = WealthTier::ALL[(ki + fi) % WealthTier::ALL.len()];
            for (si, stage) in stages.iter().enumerate() {
                let canvas = if *stage == BuildingStage::Complete {
                    make_building_variant(*kind, family.stage_material(), culture, wealth, [0; 4])
                } else {
                    make_construction_stage(*stage, *kind, *family, culture, wealth, [0; 4])
                };
                let col = fi * stages.len() + si;
                sheet.blit(col, ki, &canvas, [255; 3], SCALE);
            }
        }
    }
    sheet
}

fn render_fire() -> ContactSheet {
    const SCALE: usize = 3;
    const COLS: usize = 8;
    const CELL_W: usize = FIRE_CELL_W * SCALE;
    const CELL_H: usize = FIRE_CELL_H * SCALE;

    let mut frames: Vec<PixelCanvas> = Vec::new();
    for size in FlameSize::ALL {
        for frame in 0..size.frame_count() {
            frames.push(make_flame_frame(size, frame));
        }
    }
    for frame in 0..CROWN_FIRE_FRAMES {
        frames.push(make_crown_fire_frame(frame));
    }
    for frame in 0..GROUND_FIRE_FRAMES {
        frames.push(make_ground_fire_frame(frame));
    }
    for frame in 0..EMBER_FRAMES {
        frames.push(make_ember_frame(frame));
    }
    for frame in 0..SMOKE_FRAMES {
        frames.push(make_smoke_frame(frame));
    }
    for frame in 0..EMBER_BED_FRAMES {
        frames.push(make_ember_bed_frame(frame));
    }
    for variant in CharOverlay::ALL {
        frames.push(make_char_overlay_sprite(variant));
    }

    let rows = frames.len().div_ceil(COLS);
    let mut sheet = ContactSheet::new("fire", COLS, rows, CELL_W, CELL_H, SHEET_BG);
    for (i, canvas) in frames.iter().enumerate() {
        sheet.blit(i % COLS, i / COLS, canvas, [255; 3], SCALE);
    }
    sheet
}

fn render_ruins() -> ContactSheet {
    const SCALE: usize = 2;
    const COLS: usize = 14;
    const CELL: usize = 28 * SCALE;

    let mut canvases: Vec<PixelCanvas> = Vec::new();
    for (ki, kind) in ALL_BUILDING_KINDS.iter().enumerate() {
        for cause in RuinCause::ALL {
            for decay in 0..RUIN_DECAY_LEVELS {
                let material = BuildingMaterial::ALL
                    [(ki + decay + cause.index()) % BuildingMaterial::ALL.len()];
                let culture = ALL_CULTURES[(ki + cause.index()) % ALL_CULTURES.len()];
                canvases.push(make_ruin(
                    *kind,
                    material,
                    culture,
                    decay as u8,
                    cause,
                    [0; 4],
                ));
            }
        }
    }
    for remnant in RemnantSprite::ALL {
        canvases.push(make_remnant(remnant, [0; 4]));
    }

    let rows = canvases.len().div_ceil(COLS);
    let mut sheet = ContactSheet::new("ruins", COLS, rows, CELL, CELL, SHEET_BG);
    for (i, canvas) in canvases.iter().enumerate() {
        sheet.blit(i % COLS, i / COLS, canvas, [255; 3], SCALE);
    }
    sheet
}

/// Unlit and lit street-lamp cells. This pins the two-variant atlas so a glass
/// recolour or a post silhouette change cannot pass unnoticed.
fn render_street_lamps() -> ContactSheet {
    const SCALE: usize = 6;
    const COLS: usize = LAMP_SHEET_COLS;
    const ROWS: usize = LAMP_SHEET_ROWS;
    const CELL_W: usize = LAMP_CELL_W * SCALE;
    const CELL_H: usize = LAMP_CELL_H * SCALE;
    let outline = [18, 16, 22, 255];
    let mut sheet = ContactSheet::new("street_lamps", COLS, ROWS, CELL_W, CELL_H, SHEET_BG);
    for (frame, lit) in [(LAMP_UNLIT_FRAME, false), (LAMP_LIT_FRAME, true)] {
        let canvas = make_street_lamp_sprite(lit, outline);
        sheet.blit(frame % COLS, frame / COLS, &canvas, [255; 3], SCALE);
    }
    sheet
}

fn render_terrain() -> ContactSheet {
    const SCALE: usize = 4;
    const COLS: usize = 13;
    const CELL_W: usize = 16 * SCALE;
    const CELL_H: usize = 20 * SCALE;

    let mut canvases: Vec<PixelCanvas> = GroundDetail::ALL
        .iter()
        .map(|detail| make_ground_detail_sprite(*detail, [0; 4]))
        .collect();
    for kind in 0..3 {
        canvases.push(make_tree_sprite(kind, [0; 4]));
    }

    let rows = canvases.len().div_ceil(COLS);
    let mut sheet = ContactSheet::new("terrain", COLS, rows, CELL_W, CELL_H, SHEET_BG);
    for (i, canvas) in canvases.iter().enumerate() {
        sheet.blit(i % COLS, i / COLS, canvas, [255; 3], SCALE);
    }
    sheet
}

fn all_sheets() -> Vec<ContactSheet> {
    vec![
        render_humanoids(),
        render_humanoid_views(),
        render_animals(),
        render_buildings(),
        render_construction(),
        render_fire(),
        render_ruins(),
        render_terrain(),
        render_street_lamps(),
    ]
}

// ===========================================================================
// Golden file handling
// ===========================================================================

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(GOLDEN_REL)
}

fn update_requested() -> bool {
    std::env::var(UPDATE_ENV)
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn parse_golden(text: &str) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split_whitespace();
        let name = fields
            .next()
            .ok_or_else(|| format!("line {}: empty golden entry", lineno + 1))?;
        let hash = fields
            .next()
            .ok_or_else(|| format!("line {}: missing hash for `{name}`", lineno + 1))?;
        if fields.next().is_some() {
            return Err(format!("line {}: trailing fields after hash", lineno + 1));
        }
        if hash.len() != HASH_HEX_LEN || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "line {}: `{hash}` is not a 64-character hex SHA-256 digest",
                lineno + 1
            ));
        }
        map.insert(name.to_string(), hash.to_ascii_lowercase());
    }
    Ok(map)
}

fn write_golden(sheets: &[ContactSheet], path: &Path) -> Result<(), String> {
    let mut rows: Vec<(&str, String)> = sheets
        .iter()
        .map(|sheet| (sheet.name, sheet.hash_hex()))
        .collect();
    rows.sort_by_key(|(name, _)| *name);

    let mut text = String::from(
        "# Genesis 2D golden art hashes (SHA-256 of the PPM contact sheet).\n\
         # Generated by src/ui/visual_regression.rs; do not edit by hand.\n\
         # Update intentionally with GENESIS_UPDATE_GOLDEN=1 or scripts/art_regression.ps1 -Update.\n\
         # name hash\n",
    );
    for (name, hash) in rows {
        writeln!(text, "{name} {hash}").expect("writing to a String cannot fail");
    }

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    std::fs::write(path, text).map_err(|e| format!("write {}: {e}", path.display()))?;
    println!(
        "updated {} golden art hashes in {}",
        sheets.len(),
        path.display()
    );
    Ok(())
}

fn check_sheets(sheets: &[ContactSheet], path: &Path, update: bool) -> Result<(), String> {
    if update {
        return write_golden(sheets, path);
    }

    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(format!(
                "missing golden file {}; run `GENESIS_UPDATE_GOLDEN=1 cargo test --release \
                 visual_regression -- --test-threads=1` (PowerShell: \
                 `scripts/art_regression.ps1 -Update`) to create it",
                path.display()
            ));
        }
        Err(err) => return Err(format!("read {}: {err}", path.display())),
    };
    let golden = parse_golden(&text)?;

    let mut problems = Vec::new();
    for sheet in sheets {
        let actual = sheet.hash_hex();
        match golden.get(sheet.name) {
            None => problems.push(format!(
                "missing golden entry `{}` in {}",
                sheet.name,
                path.display()
            )),
            Some(expected) if *expected != actual => problems.push(format!(
                "art changed for `{}`: golden {expected}, rendered {actual}",
                sheet.name
            )),
            Some(_) => {}
        }
    }

    if problems.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{}\n\nIf this change is intentional, update the goldens with \
             `GENESIS_UPDATE_GOLDEN=1 cargo test --release visual_regression -- \
             --test-threads=1` (PowerShell: `scripts/art_regression.ps1 -Update`).",
            problems.join("\n")
        ))
    }
}

/// Write the rendered sheets next to the build output on a mismatch so a
/// reviewer can inspect the new art without rerunning with a special flag.
fn dump_artifacts(sheets: &[ContactSheet]) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/visual_regression");
    if let Err(err) = std::fs::create_dir_all(&dir) {
        eprintln!(
            "could not create visual regression artifact dir {}: {err}",
            dir.display()
        );
        return;
    }
    for sheet in sheets {
        let path = dir.join(format!("{}.ppm", sheet.name));
        if let Err(err) = std::fs::write(&path, sheet.to_ppm()) {
            eprintln!("could not write {}: {err}", path.display());
        }
    }
    eprintln!("visual regression artifacts written to {}", dir.display());
}

fn temp_golden_path(tag: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "genesis_visual_regression_{}_{tag}_{n}.txt",
        std::process::id()
    ))
}

// ===========================================================================
// SHA-256 (small, dependency-free implementation)
// ===========================================================================

fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(s, "{byte:02x}").expect("writing to a String cannot fail");
    }
    s
}

// ===========================================================================
// Tests
// ===========================================================================

#[test]
fn golden_contact_sheets_match() {
    let sheets = all_sheets();
    let path = golden_path();
    let update = update_requested();
    if let Err(message) = check_sheets(&sheets, &path, update) {
        if !update {
            dump_artifacts(&sheets);
        }
        panic!("{message}");
    }
}

#[test]
fn repeated_renders_are_deterministic() {
    let a = render_terrain().hash_hex();
    let b = render_terrain().hash_hex();
    assert_eq!(a, b, "terrain contact sheet is not deterministic");
}

#[test]
fn changed_pixel_fails_golden_comparison() {
    let mut sheet = render_terrain();
    let path = temp_golden_path("changed");
    check_sheets(std::slice::from_ref(&sheet), &path, true).expect("seed temp golden");

    // Flip one pixel in the middle of the sheet: the SHA-256 must change and
    // the comparison must report it instead of silently passing.
    let mid = sheet.data.len() / 2;
    sheet.data[mid] ^= 0x01;
    let err = check_sheets(std::slice::from_ref(&sheet), &path, false)
        .expect_err("a changed pixel must fail the golden comparison");
    assert!(
        err.contains("art changed for `terrain`"),
        "unexpected diagnostic: {err}"
    );

    let _ = std::fs::remove_file(path);
}

#[test]
fn missing_golden_is_reported_and_update_can_create_it() {
    let path = temp_golden_path("missing");
    let _ = std::fs::remove_file(&path);
    let sheet = ContactSheet::new("missing_probe", 2, 2, 8, 8, SHEET_BG);

    let err = check_sheets(std::slice::from_ref(&sheet), &path, false)
        .expect_err("a missing golden file must be reported");
    assert!(
        err.contains("missing golden file"),
        "unexpected diagnostic: {err}"
    );

    std::fs::write(&path, "# empty golden\n").expect("write empty temp golden");
    let err = check_sheets(std::slice::from_ref(&sheet), &path, false)
        .expect_err("a missing entry must be reported");
    assert!(
        err.contains("missing golden entry `missing_probe`"),
        "unexpected diagnostic: {err}"
    );

    check_sheets(std::slice::from_ref(&sheet), &path, true).expect("update mode creates goldens");
    let text = std::fs::read_to_string(&path).expect("read updated temp golden");
    assert!(
        text.contains("missing_probe "),
        "golden was not written: {text}"
    );

    let _ = std::fs::remove_file(path);
}
