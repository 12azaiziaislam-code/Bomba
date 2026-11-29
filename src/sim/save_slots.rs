//! Named manual save slots.
//!
//! The automatic checkpoint (`world.bin`) keeps a single rolling world state;
//! this module adds a small archive of user-named full-world saves. Each slot
//! is a pair of files in the user-data `saves` directory:
//!
//!   `<id>.gsv`   the full world checkpoint written by [`world_save`]
//!   `<id>.meta`  a compact, versioned metadata record for fast listing
//!
//! Writes go to a temporary file first and are then renamed over the target, so
//! an interrupted save can never leave a half-written slot visible. Listing
//! validates the metadata against the world file size and silently ignores
//! unreadable, truncated or foreign files instead of panicking.
//!
//! Slot ids are restricted to ASCII letters, digits, `-` and `_`, which keeps
//! them safe as file stems and prevents path traversal from UI input.

use crate::sim::world_save;
use crate::sim::Simulation;
use std::fs::{self, File};
use std::io::{self, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const META_MAGIC: &[u8; 8] = b"GENSLOT1";
const META_VERSION: u16 = 1;
const SLOT_EXT: &str = "gsv";
const META_EXT: &str = "meta";
const MAX_SLOTS: usize = 200;
const MAX_ID_LEN: usize = 64;
const MAX_NAME_CHARS: usize = 64;
const MAX_NAME_BYTES: usize = 120;
const MAX_META_BYTES: u64 = 512;
const MAX_POPULATION: u64 = 10_000_000;
const MAX_YEAR: f64 = 1_000_000_000.0;

/// A visible manual save, ordered newest-first by [`list_slots`].
#[derive(Clone, Debug, PartialEq)]
pub struct SaveSlot {
    /// Stable file stem and lookup key.
    pub id: String,
    /// User-facing world/save name.
    pub name: String,
    pub seed: u64,
    /// Simulated year at the moment of saving.
    pub year: f64,
    /// Living citizens at the moment of saving.
    pub population: usize,
    pub total_ticks: u64,
    /// Unix seconds (UTC).
    pub saved_at: u64,
    /// Size of the underlying world checkpoint.
    pub bytes: u64,
}

struct SlotMeta {
    name: String,
    seed: u64,
    year: f64,
    population: u64,
    total_ticks: u64,
    saved_at: u64,
    world_bytes: u64,
}

/// Directory that stores manual saves, alongside the autosave checkpoint.
pub fn saves_dir() -> PathBuf {
    crate::sim::persistence::default_path()
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("saves")
}

/// Current UTC time as Unix seconds.
pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Deterministic fallback name for a fresh world seed.
pub fn suggest_name(seed: u64) -> &'static str {
    const NAMES: &[&str] = &[
        "Terra Nova",
        "Aurelia",
        "Elysium",
        "Kepler Prime",
        "Solara",
        "Valhalla",
        "Odyssey",
        "Hyperion",
        "New Eden",
        "Valkyrie",
        "Celestia",
        "Avalon",
    ];
    NAMES[(seed as usize) % NAMES.len()]
}

/// Lists readable slots, newest first. Corrupt, truncated, foreign and
/// half-written entries are skipped rather than reported as errors.
pub fn list_slots(dir: &Path) -> Vec<SaveSlot> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some(SLOT_EXT) {
            continue;
        }
        let Some(id) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if !valid_id(id) {
            continue;
        }
        let Ok(world_bytes) = fs::metadata(&path).map(|m| m.len()) else {
            continue;
        };
        if world_bytes == 0 {
            continue;
        }
        let Ok(meta) = read_meta(&meta_path(dir, id)) else {
            continue;
        };
        // A stale metadata sidecar (for example after a crash between the two
        // renames) describes the previous world; hide the slot instead of
        // showing invented numbers for it.
        if meta.world_bytes != world_bytes {
            continue;
        }
        out.push(SaveSlot {
            id: id.to_string(),
            name: meta.name,
            seed: meta.seed,
            year: meta.year,
            population: meta.population as usize,
            total_ticks: meta.total_ticks,
            saved_at: meta.saved_at,
            bytes: world_bytes,
        });
    }
    out.sort_by(|a, b| {
        b.saved_at
            .cmp(&a.saved_at)
            .then_with(|| b.id.cmp(&a.id))
    });
    out.truncate(MAX_SLOTS);
    out
}

/// Returns a unique id for a new slot saved at `now`.
pub fn new_slot_id(existing: &[SaveSlot], now: u64) -> String {
    let base = format!("slot-{now}");
    if !existing.iter().any(|s| s.id == base) {
        return base;
    }
    for n in 2..=9_999u32 {
        let candidate = format!("{base}-{n}");
        if !existing.iter().any(|s| s.id == candidate) {
            return candidate;
        }
    }
    format!("{base}-overflow")
}

/// Saves `sim` to `id`, replacing any existing slot with that id atomically.
///
/// Metadata is derived from the live simulation (seed, year, population,
/// ticks), never supplied by the caller. An empty name falls back to a
/// seed-derived suggestion, and long names are truncated on a character
/// boundary.
pub fn save_to_slot(
    dir: &Path,
    id: &str,
    name: &str,
    sim: &Simulation,
    saved_at: u64,
) -> io::Result<SaveSlot> {
    validate_id(id)?;
    fs::create_dir_all(dir)?;

    let name = clean_name(name, sim.seed);
    let world_path = slot_path(dir, id);
    let meta_path = meta_path(dir, id);
    let tmp_world = temp_path(dir, id, SLOT_EXT);
    let tmp_meta = temp_path(dir, id, META_EXT);

    let cleanup = || {
        let _ = fs::remove_file(&tmp_world);
        let _ = fs::remove_file(&tmp_meta);
    };

    if let Err(err) = world_save::save_world(&tmp_world, sim) {
        cleanup();
        return Err(err);
    }
    let bytes = match fs::metadata(&tmp_world) {
        Ok(metadata) if metadata.len() > 0 => metadata.len(),
        Ok(_) => {
            cleanup();
            return Err(invalid("saved world is empty"));
        }
        Err(err) => {
            cleanup();
            return Err(err);
        }
    };

    let year = sim.years();
    let meta = SlotMeta {
        name: name.clone(),
        seed: sim.seed,
        year: if year.is_finite() {
            year.clamp(0.0, MAX_YEAR)
        } else {
            0.0
        },
        population: sim.beings.len().min(MAX_POPULATION as usize) as u64,
        total_ticks: sim.total_ticks,
        saved_at,
        world_bytes: bytes,
    };
    if let Err(err) = write_meta(&tmp_meta, &meta) {
        cleanup();
        return Err(err);
    }

    // Rename the world first, then its metadata. If the process dies in
    // between, the stale sidecar fails the size check above and the slot is
    // hidden rather than advertised with wrong numbers.
    if let Err(err) = fs::rename(&tmp_world, &world_path) {
        cleanup();
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_meta, &meta_path) {
        cleanup();
        return Err(err);
    }

    Ok(SaveSlot {
        id: id.to_string(),
        name,
        seed: meta.seed,
        year: meta.year,
        population: meta.population as usize,
        total_ticks: meta.total_ticks,
        saved_at,
        bytes,
    })
}

/// Loads a slot by id. Never panics on corrupt or truncated input; the world
/// reader validates magic, version, bounds and seed before applying state.
pub fn load_slot(dir: &Path, id: &str) -> io::Result<Simulation> {
    validate_id(id)?;
    let path = slot_path(dir, id);
    if !path.is_file() {
        return Err(io::Error::new(
            ErrorKind::NotFound,
            format!("save slot '{id}' does not exist"),
        ));
    }
    Simulation::load_world(path)
}

/// Deletes a slot's world and metadata. Deleting an absent slot succeeds so
/// the UI stays idempotent.
pub fn delete_slot(dir: &Path, id: &str) -> io::Result<()> {
    validate_id(id)?;
    let world = fs::remove_file(slot_path(dir, id));
    let meta = fs::remove_file(meta_path(dir, id));
    match world {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == ErrorKind::NotFound => match meta {
            Ok(()) => Ok(()),
            Err(meta_err) if meta_err.kind() == ErrorKind::NotFound => Ok(()),
            Err(meta_err) => Err(meta_err),
        },
        Err(err) => Err(err),
    }
}

/// Compact UTC rendering for slot cards: `2026-11-29 14:03 UTC`.
pub fn format_saved_at(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02} UTC",
        year,
        month,
        day,
        rem / 3_600,
        (rem % 3_600) / 60
    )
}

fn slot_path(dir: &Path, id: &str) -> PathBuf {
    dir.join(format!("{id}.{SLOT_EXT}"))
}

fn meta_path(dir: &Path, id: &str) -> PathBuf {
    dir.join(format!("{id}.{META_EXT}"))
}

fn temp_path(dir: &Path, id: &str, ext: &str) -> PathBuf {
    dir.join(format!("{id}.{ext}.tmp"))
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_ID_LEN
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn validate_id(id: &str) -> io::Result<()> {
    if valid_id(id) {
        Ok(())
    } else {
        Err(io::Error::new(
            ErrorKind::InvalidInput,
            "invalid save slot id",
        ))
    }
}

fn clean_name(raw: &str, seed: u64) -> String {
    let base = if raw.trim().is_empty() {
        suggest_name(seed)
    } else {
        raw.trim()
    };
    let mut out = String::new();
    for ch in base.chars() {
        if out.chars().count() >= MAX_NAME_CHARS || out.len() + ch.len_utf8() > MAX_NAME_BYTES {
            break;
        }
        out.push(if ch.is_control() { ' ' } else { ch });
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        suggest_name(seed).to_string()
    } else {
        trimmed.to_string()
    }
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, msg.to_string())
}

fn write_meta(path: &Path, meta: &SlotMeta) -> io::Result<()> {
    let mut buf = Vec::with_capacity(64 + meta.name.len());
    buf.extend_from_slice(META_MAGIC);
    buf.extend_from_slice(&META_VERSION.to_le_bytes());
    buf.extend_from_slice(&(meta.name.len() as u16).to_le_bytes());
    buf.extend_from_slice(meta.name.as_bytes());
    buf.extend_from_slice(&meta.seed.to_le_bytes());
    buf.extend_from_slice(&meta.year.to_le_bytes());
    buf.extend_from_slice(&meta.population.to_le_bytes());
    buf.extend_from_slice(&meta.total_ticks.to_le_bytes());
    buf.extend_from_slice(&meta.saved_at.to_le_bytes());
    buf.extend_from_slice(&meta.world_bytes.to_le_bytes());

    let mut file = File::create(path)?;
    file.write_all(&buf)?;
    file.flush()?;
    file.sync_all()
}

fn read_meta(path: &Path) -> io::Result<SlotMeta> {
    let size = fs::metadata(path)?.len();
    if size == 0 || size > MAX_META_BYTES {
        return Err(invalid("save metadata has an invalid size"));
    }
    let mut bytes = Vec::with_capacity(size as usize);
    File::open(path)?.read_to_end(&mut bytes)?;
    let mut r = Bytes::new(&bytes);

    if r.take::<8>()? != *META_MAGIC {
        return Err(invalid("unknown save metadata"));
    }
    let version = r.u16()?;
    if version == 0 || version > META_VERSION {
        return Err(invalid("unsupported save metadata version"));
    }
    let name_len = r.u16()? as usize;
    if name_len > MAX_NAME_BYTES {
        return Err(invalid("save name is too long"));
    }
    let name = String::from_utf8(r.bytes(name_len)?.to_vec())
        .map_err(|_| invalid("invalid UTF-8 in save name"))?;
    let name = name
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>();
    let seed = r.u64()?;
    let year = r.f64()?;
    if !year.is_finite() {
        return Err(invalid("save year is not finite"));
    }
    let population = r.u64()?;
    if population > MAX_POPULATION {
        return Err(invalid("save population exceeds limit"));
    }
    let total_ticks = r.u64()?;
    let saved_at = r.u64()?;
    let world_bytes = r.u64()?;
    if world_bytes == 0 {
        return Err(invalid("save world size is zero"));
    }
    Ok(SlotMeta {
        name,
        seed,
        year: year.clamp(0.0, MAX_YEAR),
        population,
        total_ticks,
        saved_at,
        world_bytes,
    })
}

struct Bytes<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bytes<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bytes(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&end| end <= self.data.len())
            .ok_or_else(|| invalid("truncated save metadata"))?;
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn take<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.bytes(N)?);
        Ok(out)
    }

    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.take::<2>()?))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take::<8>()?))
    }

    fn f64(&mut self) -> io::Result<f64> {
        Ok(f64::from_le_bytes(self.take::<8>()?))
    }
}

/// Howard Hinnant's civil-from-days algorithm (proleptic Gregorian, UTC).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if month <= 2 { year + 1 } else { year }, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "genesis2d_save_slots_{}_{}_{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn save_list_load_delete_round_trip_with_real_metadata() {
        let dir = temp_dir("roundtrip");
        let mut sim = Simulation::new_fresh(42);
        sim.elapsed_days = 730.5;
        let expected_population = sim.beings.len();

        let saved = save_to_slot(&dir, "slot-1", "Aurelia", &sim, 1_700_000_000).unwrap();
        assert_eq!(saved.seed, 42);
        assert_eq!(saved.name, "Aurelia");
        assert_eq!(saved.population, expected_population);
        assert!((saved.year - 2.0).abs() < 1e-9);
        assert!(saved.bytes > 0);

        let slots = list_slots(&dir);
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0], saved);

        let loaded = load_slot(&dir, "slot-1").unwrap();
        assert_eq!(loaded.seed, 42);
        assert!((loaded.elapsed_days - 730.5).abs() < 1e-6);
        assert_eq!(loaded.beings.len(), expected_population);

        delete_slot(&dir, "slot-1").unwrap();
        assert!(list_slots(&dir).is_empty());
        assert!(!slot_path(&dir, "slot-1").exists());
        assert!(!meta_path(&dir, "slot-1").exists());
        // Deleting again is idempotent.
        delete_slot(&dir, "slot-1").unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn slots_order_newest_first_and_overwrite_replaces_atomically() {
        let dir = temp_dir("order");
        let mut sim = Simulation::new_fresh(7);
        sim.elapsed_days = 100.0;
        save_to_slot(&dir, "slot-a", "First", &sim, 100).unwrap();
        sim.elapsed_days = 500.0;
        save_to_slot(&dir, "slot-b", "Second", &sim, 200).unwrap();

        let slots = list_slots(&dir);
        assert_eq!(
            slots.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
            vec!["slot-b", "slot-a"]
        );

        sim.elapsed_days = 1_100.0;
        let overwritten = save_to_slot(&dir, "slot-a", "First Revised", &sim, 300).unwrap();
        let slots = list_slots(&dir);
        assert_eq!(
            slots.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
            vec!["slot-a", "slot-b"]
        );
        assert_eq!(slots[0].name, "First Revised");
        assert_eq!(slots[0].saved_at, 300);
        assert!((slots[0].year - overwritten.year).abs() < 1e-9);
        assert!(slots.iter().all(|s| s.id != "slot-a.gsv.tmp"));
        assert!(!temp_path(&dir, "slot-a", SLOT_EXT).exists());
        assert!(!temp_path(&dir, "slot-a", META_EXT).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_and_foreign_files_are_ignored_without_panicking() {
        let dir = temp_dir("corrupt");
        let sim = Simulation::new_fresh(11);
        save_to_slot(&dir, "good", "Good Slot", &sim, 10).unwrap();

        // A garbage metadata file, an orphan world and an unrelated file must
        // not make listing fail.
        let broken_meta = save_to_slot(&dir, "broken-meta", "Broken", &sim, 20).unwrap();
        fs::write(meta_path(&dir, "broken-meta"), b"not metadata").unwrap();
        assert!(!list_slots(&dir).iter().any(|s| s.id == broken_meta.id));

        let truncated = save_to_slot(&dir, "truncated", "Cut", &sim, 30).unwrap();
        // Keep the sidecar but truncate the world: size mismatch hides it.
        fs::write(slot_path(&dir, "truncated"), b"").unwrap();
        assert!(!list_slots(&dir).iter().any(|s| s.id == truncated.id));
        assert!(load_slot(&dir, "truncated").is_err());

        fs::write(dir.join("foreign.txt"), b"hello").unwrap();
        fs::write(dir.join("evil.name.gsv"), b"x").unwrap();
        let ids: Vec<String> = list_slots(&dir).into_iter().map(|s| s.id).collect();
        assert_eq!(ids, vec!["good"]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_unsafe_ids_and_normalizes_names() {
        let dir = temp_dir("ids");
        let sim = Simulation::new_fresh(3);
        assert!(save_to_slot(&dir, "../escape", "Nope", &sim, 1).is_err());
        assert!(save_to_slot(&dir, "bad/name", "Nope", &sim, 1).is_err());
        assert!(save_to_slot(&dir, "", "Nope", &sim, 1).is_err());
        assert!(delete_slot(&dir, "../escape").is_err());
        assert!(load_slot(&dir, "../escape").is_err());

        let slot = save_to_slot(&dir, "valid_1", "  ", &sim, 1).unwrap();
        assert_eq!(slot.name, suggest_name(3));
        assert!(slot.name.chars().count() <= MAX_NAME_CHARS);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn new_ids_are_unique_and_timestamps_render_as_utc() {
        let dir = temp_dir("ids2");
        let sim = Simulation::new_fresh(5);
        let now = 1_700_000_000;
        let first = new_slot_id(&[], now);
        save_to_slot(&dir, &first, "One", &sim, now).unwrap();
        let slots = list_slots(&dir);
        let second = new_slot_id(&slots, now);
        assert_ne!(first, second);
        save_to_slot(&dir, &second, "Two", &sim, now).unwrap();
        assert_eq!(list_slots(&dir).len(), 2);
        assert_eq!(format_saved_at(0), "1970-01-01 00:00 UTC");
        let _ = fs::remove_dir_all(&dir);
    }
}
