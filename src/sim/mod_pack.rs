//! Content-pack discovery, manifests, enable/disable state and `.zip` support.
//!
//! The seven content JSON files are validated and merged by [`super::defs`].
//! This module owns the packaging layer around them:
//!
//! * a folder pack is `mods/<folder>/mod.json` plus `data/*.json`;
//! * a zip pack is `mods/<file>.zip` containing the same layout (an optional
//!   single top-level folder is stripped);
//! * every pack declares a tiny [`ModManifest`] and an explicit `format`;
//! * pack ids and versions are validated, duplicate ids are rejected as a group,
//!   required dependencies are resolved before loading and the final order is
//!   deterministic (topological, then configured order, then id).
//!
//! Pack paths are never used as output paths. Only `mod.json` and direct
//! `data/<known-file>.json` entries are read; archive entries that escape the
//! pack root are rejected before any data is used.
//!
//! ZIP support is intentionally small: stored and deflate entries, no ZIP64 and
//! no encryption. That is enough for a content pack and avoids a second,
//! heavyweight archive dependency. `flate2` is already in the dependency graph
//! through the renderer's PNG decoder.

use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use super::defs::{CONTENT_FILES, PACK_DATA_DIR};

pub const MOD_MANIFEST_FILE: &str = "mod.json";
/// Manifest format understood by this build. Bump only for incompatible
/// manifest/data layout changes.
pub const PACK_FORMAT: u32 = 1;
pub const MAX_MANIFEST_BYTES: u64 = 64 * 1024;
pub const MAX_DATA_FILE_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_ZIP_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_ZIP_ENTRIES: usize = 4_096;
pub const MAX_ZIP_UNCOMPRESSED: u64 = 128 * 1024 * 1024;

/// Reserved ids that would make error messages or future core packs ambiguous.
/// Packs may not claim them even though they are otherwise valid strings.
const RESERVED_IDS: [&str; 4] = ["base", "core", "game", "genesis"];

/// Parsed and validated `mod.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModManifest {
    pub id: String,
    pub name: String,
    pub version: String,
    pub format: u32,
    pub author: String,
    pub description: String,
    /// Minimum game version required by the pack, as `MAJOR[.MINOR[.PATCH]]`.
    pub game_version: Option<String>,
    pub dependencies: Vec<String>,
    pub optional_dependencies: Vec<String>,
}

impl ModManifest {
    /// Manifest synthesised for a legacy pack that has no `mod.json`.
    fn legacy(id: String, name: String) -> Self {
        Self {
            id,
            name,
            version: "0.0.0".to_string(),
            format: PACK_FORMAT,
            author: String::new(),
            description: "Legacy pack without mod.json".to_string(),
            game_version: None,
            dependencies: Vec::new(),
            optional_dependencies: Vec::new(),
        }
    }
}

/// Settings that control which packs load and in what relative order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModSelection {
    /// Global switch. When false the mods directory is not scanned at all.
    pub enabled: bool,
    /// Pack ids that must not load. Stored in `settings.ini`.
    pub disabled: BTreeSet<String>,
    /// Preferred pack ids, first to last. Dependencies still come first; ids not
    /// listed here follow in stable alphabetical order.
    pub order: Vec<String>,
}

impl Default for ModSelection {
    fn default() -> Self {
        Self {
            enabled: true,
            disabled: BTreeSet::new(),
            order: Vec::new(),
        }
    }
}

impl ModSelection {
    pub fn all_enabled() -> Self {
        Self::default()
    }

    /// A selection with the given ids disabled.
    #[allow(dead_code)]
    pub fn with_disabled(ids: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let mut selection = Self::default();
        selection.disabled = ids.into_iter().map(Into::into).collect();
        selection
    }

    pub fn is_enabled(&self, id: &str) -> bool {
        self.enabled && !self.disabled.contains(id)
    }

    /// Lower-case, trim and de-duplicate user-edited id lists.
    pub fn normalized(mut self) -> Self {
        self.disabled = self
            .disabled
            .into_iter()
            .map(|id| id.trim().to_ascii_lowercase())
            .filter(|id| !id.is_empty())
            .collect();
        let mut seen = BTreeSet::new();
        self.order = self
            .order
            .into_iter()
            .map(|id| id.trim().to_ascii_lowercase())
            .filter(|id| !id.is_empty() && seen.insert(id.clone()))
            .collect();
        self
    }
}

/// A pack that passed manifest, path and data-file validation and is ready to
/// be appended to the content database.
#[derive(Clone, Debug)]
pub struct PackCandidate {
    pub manifest: ModManifest,
    pub path: PathBuf,
    /// Parsed JSON arrays, keyed by the canonical content filename.
    pub files: BTreeMap<&'static str, Vec<serde_json::Value>>,
    /// True when the pack has no `mod.json`; it receives a synthesised id from
    /// its folder/file name for backwards compatibility.
    pub legacy: bool,
}

/// A pack that could not be read or whose manifest was invalid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RejectedCandidate {
    /// Folder name or zip filename, used before a manifest id is known.
    pub name: String,
    pub path: PathBuf,
    pub reasons: Vec<String>,
}

/// A valid pack that the persisted settings disable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisabledPack {
    pub id: String,
    pub name: String,
    pub path: PathBuf,
}

/// Result of scanning a mods directory.
#[derive(Clone, Debug, Default)]
pub struct PackDiscovery {
    /// Valid, enabled packs in deterministic load order.
    pub candidates: Vec<PackCandidate>,
    pub rejected: Vec<RejectedCandidate>,
    pub disabled: Vec<DisabledPack>,
    pub mods_enabled: bool,
}

/// Discover and order all packs under `mods_dir`.
///
/// A missing directory is not an error: mods are optional. Per-pack failures
/// are returned in [`PackDiscovery::rejected`] so the caller can keep the base
/// game and all other packs running.
pub fn load_packs(
    mods_dir: &Path,
    selection: &ModSelection,
) -> Result<PackDiscovery, String> {
    if !selection.enabled {
        return Ok(PackDiscovery {
            mods_enabled: false,
            ..PackDiscovery::default()
        });
    }
    if !mods_dir.exists() {
        return Ok(PackDiscovery {
            mods_enabled: true,
            ..PackDiscovery::default()
        });
    }
    if !mods_dir.is_dir() {
        return Err(format!("{} is not a directory", mods_dir.display()));
    }

    let mut sources = Vec::new();
    let entries = std::fs::read_dir(mods_dir)
        .map_err(|err| format!("cannot read {}: {err}", mods_dir.display()))?;
    for entry in entries {
        let path = entry
            .map_err(|err| format!("cannot read {}: {err}", mods_dir.display()))?
            .path();
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        if name.starts_with('.') {
            continue;
        }
        let is_zip = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"));
        if path.is_dir() || is_zip {
            sources.push((name, path));
        }
    }
    // Directory iteration order is platform dependent. Sort once, here.
    sources.sort_by(|a, b| a.0.cmp(&b.0));

    let mut rejected = Vec::new();
    let mut valid = Vec::new();
    for (name, path) in sources {
        let result = if path.is_dir() {
            read_folder_pack(&name, &path)
        } else {
            read_zip_pack(&name, &path)
        };
        match result {
            Ok(candidate) => valid.push(candidate),
            Err(reasons) => rejected.push(RejectedCandidate {
                name,
                path,
                reasons,
            }),
        }
    }

    // Duplicate ids are ambiguous: reject every pack claiming that id rather
    // than letting directory order decide which one wins.
    let mut by_id: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, candidate) in valid.iter().enumerate() {
        by_id
            .entry(candidate.manifest.id.clone())
            .or_default()
            .push(idx);
    }
    let mut duplicate_ids = BTreeSet::new();
    for (id, indices) in &by_id {
        if indices.len() > 1 {
            duplicate_ids.insert(id.clone());
            let paths = indices
                .iter()
                .map(|idx| valid[*idx].path.display().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            for idx in indices {
                rejected.push(RejectedCandidate {
                    name: valid[*idx].manifest.name.clone(),
                    path: valid[*idx].path.clone(),
                    reasons: vec![format!(
                        "duplicate pack id '{}' (also used by {paths})",
                        id
                    )],
                });
            }
        }
    }
    valid.retain(|candidate| !duplicate_ids.contains(&candidate.manifest.id));

    // Apply enable/disable state before dependency resolution: a disabled pack
    // must not satisfy another pack's required dependency.
    let mut disabled = Vec::new();
    let mut enabled = Vec::new();
    for candidate in valid {
        let id = candidate.manifest.id.clone();
        if !selection.is_enabled(&id) {
            disabled.push(DisabledPack {
                id,
                name: candidate.manifest.name.clone(),
                path: candidate.path,
            });
        } else {
            enabled.push(candidate);
        }
    }
    disabled.sort_by(|a, b| a.id.cmp(&b.id));
    rejected.sort_by(|a, b| a.path.cmp(&b.path));

    // Required dependencies, including transitive ones. Iterate until stable so
    // a pack whose dependency was itself removed is also reported.
    let mut available: BTreeMap<String, PackCandidate> = enabled
        .into_iter()
        .map(|candidate| (candidate.manifest.id.clone(), candidate))
        .collect();
    loop {
        let ids: BTreeSet<String> = available.keys().cloned().collect();
        let mut remove = Vec::new();
        for (id, candidate) in &available {
            for dependency in &candidate.manifest.dependencies {
                if !ids.contains(dependency) {
                    let why = if selection.disabled.contains(dependency) {
                        format!("requires pack '{dependency}', which is disabled")
                    } else {
                        format!("requires pack '{dependency}', which is missing or rejected")
                    };
                    remove.push((id.clone(), why));
                    break;
                }
            }
        }
        if remove.is_empty() {
            break;
        }
        for (id, why) in remove {
            if let Some(candidate) = available.remove(&id) {
                rejected.push(RejectedCandidate {
                    name: candidate.manifest.name.clone(),
                    path: candidate.path,
                    reasons: vec![why],
                });
            }
        }
    }

    let ordered = order_candidates(available, selection, &mut rejected)?;
    rejected.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(PackDiscovery {
        candidates: ordered,
        rejected,
        disabled,
        mods_enabled: true,
    })
}

/// Topologically order packs by required dependencies plus optional
/// dependencies that are present. Ties are broken by the persisted order list,
/// then by id, so the merge result is stable across runs and platforms.
fn order_candidates(
    available: BTreeMap<String, PackCandidate>,
    selection: &ModSelection,
    rejected: &mut Vec<RejectedCandidate>,
) -> Result<Vec<PackCandidate>, String> {
    let rank: BTreeMap<&str, usize> = selection
        .order
        .iter()
        .enumerate()
        .map(|(idx, id)| (id.as_str(), idx))
        .collect();
    let key = |id: &str| (rank.get(id).copied().unwrap_or(usize::MAX), id.to_string());

    let ids: BTreeSet<String> = available.keys().cloned().collect();
    let mut edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut indegree: BTreeMap<String, usize> = BTreeMap::new();
    for id in &ids {
        edges.insert(id.clone(), BTreeSet::new());
        indegree.insert(id.clone(), 0);
    }
    for (id, candidate) in &available {
        let mut deps: BTreeSet<&str> = candidate
            .manifest
            .dependencies
            .iter()
            .map(String::as_str)
            .collect();
        for optional in &candidate.manifest.optional_dependencies {
            if ids.contains(optional) {
                deps.insert(optional);
            }
        }
        for dependency in deps {
            edges
                .entry(dependency.to_string())
                .or_default()
                .insert(id.clone());
            *indegree.entry(id.clone()).or_default() += 1;
        }
    }

    let mut ready: BTreeSet<(usize, String)> = indegree
        .iter()
        .filter(|(_, degree)| **degree == 0)
        .map(|(id, _)| key(id))
        .collect();
    let mut ordered = Vec::with_capacity(available.len());
    while let Some((_, id)) = ready.pop_first() {
        if let Some(candidate) = available.get(&id) {
            ordered.push(candidate.clone());
        }
        if let Some(dependents) = edges.get(&id) {
            for dependent in dependents {
                if let Some(degree) = indegree.get_mut(dependent) {
                    *degree = degree.saturating_sub(1);
                    if *degree == 0 {
                        ready.insert(key(dependent));
                    }
                }
            }
        }
    }

    if ordered.len() != available.len() {
        let loaded: BTreeSet<&str> = ordered
            .iter()
            .map(|candidate| candidate.manifest.id.as_str())
            .collect();
        let cycle: Vec<String> = available
            .keys()
            .filter(|id| !loaded.contains(id.as_str()))
            .cloned()
            .collect();
        for id in &cycle {
            if let Some(candidate) = available.get(id) {
                rejected.push(RejectedCandidate {
                    name: candidate.manifest.name.clone(),
                    path: candidate.path.clone(),
                    reasons: vec![format!(
                        "dependency cycle or unresolved dependency involving {}",
                        cycle.join(", ")
                    )],
                });
            }
        }
    }
    Ok(ordered)
}

// ---------------------------------------------------------------------------
// Folder packs
// ---------------------------------------------------------------------------

fn read_folder_pack(dir_name: &str, path: &Path) -> Result<PackCandidate, Vec<String>> {
    let metadata = std::fs::symlink_metadata(path)
        .map_err(|err| vec![format!("cannot read {}: {err}", path.display())])?;
    if metadata.file_type().is_symlink() {
        return Err(vec![format!(
            "pack path {} is a symbolic link; packs must be real folders",
            path.display()
        )]);
    }
    if !metadata.is_dir() {
        return Err(vec![format!("{} is not a folder", path.display())]);
    }

    let manifest_path = path.join(MOD_MANIFEST_FILE);
    let (manifest, legacy) = match read_optional_text(&manifest_path, MAX_MANIFEST_BYTES) {
        Ok(Some(text)) => (
            parse_manifest(&text, dir_name).map_err(|reason| {
                vec![format!("{MOD_MANIFEST_FILE}: {reason}")]
            })?,
            false,
        ),
        Ok(None) => (legacy_manifest(dir_name, path)?, true),
        Err(reason) => return Err(vec![format!("{MOD_MANIFEST_FILE}: {reason}")]),
    };

    let data_dir = path.join(PACK_DATA_DIR);
    let data_meta = std::fs::symlink_metadata(&data_dir).map_err(|err| {
        vec![format!(
            "missing {PACK_DATA_DIR}/ directory in {}: {err}",
            path.display()
        )]
    })?;
    if data_meta.file_type().is_symlink() {
        return Err(vec![format!(
            "{}/ in {} is a symbolic link; packs must contain real files",
            PACK_DATA_DIR,
            path.display()
        )]);
    }
    if !data_meta.is_dir() {
        return Err(vec![format!(
            "{}/ in {} is not a directory",
            PACK_DATA_DIR,
            path.display()
        )]);
    }

    let entries = std::fs::read_dir(&data_dir)
        .map_err(|err| vec![format!("cannot read {}: {err}", data_dir.display())])?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|err| {
            vec![format!("cannot read {}: {err}", data_dir.display())]
        })?;
        paths.push(entry.path());
    }
    paths.sort();

    let mut files = BTreeMap::new();
    let mut errors = Vec::new();
    for file_path in paths {
        let file_name = file_path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let meta = match std::fs::symlink_metadata(&file_path) {
            Ok(meta) => meta,
            Err(err) => {
                errors.push(format!("cannot read {}: {err}", file_path.display()));
                continue;
            }
        };
        if meta.file_type().is_symlink() {
            errors.push(format!(
                "{} is a symbolic link; pack data must be regular files",
                file_path.display()
            ));
            continue;
        }
        if meta.is_dir() {
            errors.push(format!(
                "unexpected directory {} inside {}/",
                file_path.display(),
                PACK_DATA_DIR
            ));
            continue;
        }
        if !file_name.ends_with(".json") {
            continue;
        }
        let Some(canonical) = CONTENT_FILES
            .iter()
            .copied()
            .find(|known| *known == file_name)
        else {
            errors.push(format!(
                "unknown data file '{}' (expected one of {})",
                file_path.display(),
                CONTENT_FILES.join(", ")
            ));
            continue;
        };
        if meta.len() > MAX_DATA_FILE_BYTES {
            errors.push(format!(
                "{} is too large ({} bytes, maximum {})",
                file_path.display(),
                meta.len(),
                MAX_DATA_FILE_BYTES
            ));
            continue;
        }
        match std::fs::read_to_string(&file_path) {
            Ok(text) => match serde_json::from_str::<Vec<serde_json::Value>>(&text) {
                Ok(values) => {
                    files.insert(canonical, values);
                }
                Err(err) => errors.push(format!(
                    "{}: expected a JSON array of objects: {err}",
                    file_path.display()
                )),
            },
            Err(err) => errors.push(format!("cannot read {}: {err}", file_path.display())),
        }
    }
    if files.is_empty() && errors.is_empty() {
        errors.push(format!(
            "no content files in {} (expected at least one of {})",
            data_dir.display(),
            CONTENT_FILES.join(", ")
        ));
    }
    if !errors.is_empty() {
        return Err(errors);
    }
    Ok(PackCandidate {
        manifest,
        path: path.to_path_buf(),
        files,
        legacy,
    })
}

fn read_optional_text(path: &Path, max: u64) -> Result<Option<String>, String> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("cannot read {}: {err}", path.display())),
    };
    if meta.file_type().is_symlink() {
        return Err(format!(
            "{} is a symbolic link; pack files must be regular files",
            path.display()
        ));
    }
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    if meta.len() > max {
        return Err(format!(
            "{} is too large ({} bytes, maximum {max})",
            path.display(),
            meta.len()
        ));
    }
    std::fs::read_to_string(path)
        .map(Some)
        .map_err(|err| format!("cannot read {}: {err}", path.display()))
}

fn legacy_manifest(dir_name: &str, path: &Path) -> Result<ModManifest, Vec<String>> {
    let id = dir_name.to_ascii_lowercase();
    if let Err(reason) = validate_id(&id) {
        return Err(vec![format!(
            "pack {} has no {MOD_MANIFEST_FILE}; the folder name cannot be used as an id \
             ({reason}). Add {MOD_MANIFEST_FILE} with an explicit id.",
            path.display()
        )]);
    }
    Ok(ModManifest::legacy(
        id,
        dir_name.to_string(),
    ))
}

// ---------------------------------------------------------------------------
// ZIP packs
// ---------------------------------------------------------------------------

fn read_zip_pack(file_name: &str, path: &Path) -> Result<PackCandidate, Vec<String>> {
    let data = read_limited_bytes(path, MAX_ZIP_BYTES)
        .map_err(|err| vec![format!("cannot read {}: {err}", path.display())])?;
    let archive = ZipArchive::parse(&data).map_err(|reason| {
        vec![format!("{}: {reason}", path.display())]
    })?;
    let root = archive.detect_root();
    let lookup = |name: &str| -> Option<&ZipEntry> {
        match &root {
            Some(prefix) => archive.entries.get(&format!("{prefix}/{name}")),
            None => archive.entries.get(name),
        }
    };

    let (manifest, legacy) = match lookup(MOD_MANIFEST_FILE) {
        Some(entry) => {
            if entry.uncompressed_size > MAX_MANIFEST_BYTES {
                return Err(vec![format!(
                    "{MOD_MANIFEST_FILE} is too large ({} bytes, maximum {MAX_MANIFEST_BYTES})",
                    entry.uncompressed_size
                )]);
            }
            let text = archive.read_text(entry).map_err(|reason| {
                vec![format!("{MOD_MANIFEST_FILE}: {reason}")]
            })?;
            (
                parse_manifest(&text, file_name).map_err(|reason| {
                    vec![format!("{MOD_MANIFEST_FILE}: {reason}")]
                })?,
                false,
            )
        }
        None => {
            let stem = file_name
                .rsplit_once('.')
                .map(|(stem, _)| stem)
                .unwrap_or(file_name)
                .to_ascii_lowercase();
            if let Err(reason) = validate_id(&stem) {
                return Err(vec![format!(
                    "{} has no {MOD_MANIFEST_FILE}; the archive name cannot be used as an id \
                     ({reason}). Add {MOD_MANIFEST_FILE} with an explicit id.",
                    path.display()
                )]);
            }
            (ModManifest::legacy(stem, file_name.to_string()), true)
        }
    };

    let data_prefix = format!("{PACK_DATA_DIR}/");
    let mut files = BTreeMap::new();
    let mut errors = Vec::new();
    let mut saw_data_dir = false;
    for entry in archive.entries.values() {
        let relative = match &root {
            Some(prefix) => match entry.name.strip_prefix(prefix.as_str()) {
                Some(rest) => rest.strip_prefix('/').unwrap_or(rest),
                None => continue,
            },
            None => entry.name.as_str(),
        };
        if relative == PACK_DATA_DIR || relative == data_prefix {
            saw_data_dir = true;
            continue;
        }
        let Some(file_name) = relative.strip_prefix(&data_prefix) else {
            continue;
        };
        if file_name.is_empty() || file_name.ends_with('/') {
            saw_data_dir = true;
            continue;
        }
        saw_data_dir = true;
        if file_name.contains('/') {
            errors.push(format!(
                "nested path '{relative}' is not allowed in {PACK_DATA_DIR}/"
            ));
            continue;
        }
        if !file_name.ends_with(".json") {
            continue;
        }
        let Some(canonical) = CONTENT_FILES
            .iter()
            .copied()
            .find(|known| *known == file_name)
        else {
            errors.push(format!(
                "unknown data file '{relative}' (expected one of {})",
                CONTENT_FILES.join(", ")
            ));
            continue;
        };
        if entry.uncompressed_size > MAX_DATA_FILE_BYTES {
            errors.push(format!(
                "{relative} is too large ({} bytes, maximum {MAX_DATA_FILE_BYTES})",
                entry.uncompressed_size
            ));
            continue;
        }
        match archive.read_text(entry) {
            Ok(text) => match serde_json::from_str::<Vec<serde_json::Value>>(&text) {
                Ok(values) => {
                    files.insert(canonical, values);
                }
                Err(err) => errors.push(format!(
                    "{relative}: expected a JSON array of objects: {err}"
                )),
            },
            Err(err) => errors.push(format!("{relative}: {err}")),
        }
    }
    if !saw_data_dir {
        errors.push(format!(
            "missing {PACK_DATA_DIR}/ directory in {}",
            path.display()
        ));
    }
    if files.is_empty() && errors.is_empty() {
        errors.push(format!(
            "no content files in {} (expected at least one of {})",
            path.display(),
            CONTENT_FILES.join(", ")
        ));
    }
    if !errors.is_empty() {
        return Err(errors);
    }
    Ok(PackCandidate {
        manifest,
        path: path.to_path_buf(),
        files,
        legacy,
    })
}

#[derive(Clone, Debug)]
struct ZipEntry {
    name: String,
    method: u16,
    crc32: u32,
    compressed_size: u64,
    uncompressed_size: u64,
    local_offset: u64,
}

struct ZipArchive<'a> {
    data: &'a [u8],
    entries: BTreeMap<String, ZipEntry>,
}

impl<'a> ZipArchive<'a> {
    fn parse(data: &'a [u8]) -> Result<Self, String> {
        if data.len() < 22 {
            return Err("not a ZIP archive (too short)".to_string());
        }
        let eocd = find_eocd(data)
            .ok_or_else(|| "not a ZIP archive (no end-of-central-directory record)".to_string())?;
        let disk = le_u16(data, eocd + 4);
        let central_disk = le_u16(data, eocd + 6);
        let entries_on_disk = le_u16(data, eocd + 8);
        let total_entries = le_u16(data, eocd + 10);
        let central_size = le_u32(data, eocd + 12) as u64;
        let central_offset = le_u32(data, eocd + 16) as u64;
        if disk != 0 || central_disk != 0 || entries_on_disk != total_entries {
            return Err("multi-volume ZIP archives are not supported".to_string());
        }
        if total_entries == u16::MAX || central_size == u32::MAX as u64 || central_offset == u32::MAX as u64 {
            return Err("ZIP64 archives are not supported".to_string());
        }
        if total_entries as usize > MAX_ZIP_ENTRIES {
            return Err(format!(
                "archive has {total_entries} entries; maximum is {MAX_ZIP_ENTRIES}"
            ));
        }
        let central_end = central_offset
            .checked_add(central_size)
            .ok_or_else(|| "corrupt ZIP central directory (offset overflow)".to_string())?;
        if central_end > data.len() as u64 {
            return Err("corrupt ZIP central directory (extends past end of file)".to_string());
        }

        let mut entries = BTreeMap::new();
        let mut total_uncompressed = 0u64;
        let mut offset = central_offset as usize;
        for _ in 0..total_entries {
            if offset + 46 > data.len() {
                return Err("corrupt ZIP central directory (truncated header)".to_string());
            }
            if le_u32(data, offset) != 0x0201_4b50 {
                return Err("corrupt ZIP central directory (bad entry signature)".to_string());
            }
            let flags = le_u16(data, offset + 8);
            let method = le_u16(data, offset + 10);
            let crc32 = le_u32(data, offset + 16);
            let compressed_size = le_u32(data, offset + 20) as u64;
            let uncompressed_size = le_u32(data, offset + 24) as u64;
            let name_len = le_u16(data, offset + 28) as usize;
            let extra_len = le_u16(data, offset + 30) as usize;
            let comment_len = le_u16(data, offset + 32) as usize;
            let local_offset = le_u32(data, offset + 42) as u64;
            let name_start = offset + 46;
            let name_end = name_start
                .checked_add(name_len)
                .ok_or_else(|| "corrupt ZIP entry name length".to_string())?;
            if name_end > data.len() {
                return Err("corrupt ZIP entry name (past end of file)".to_string());
            }
            let name = std::str::from_utf8(&data[name_start..name_end])
                .map_err(|_| "ZIP entry name is not valid UTF-8".to_string())?
                .to_string();
            validate_archive_path(&name)?;
            if entries.contains_key(&name) {
                return Err(format!("duplicate ZIP entry '{name}'"));
            }
            if flags & 0x0001 != 0 {
                return Err(format!("encrypted ZIP entry '{name}' is not supported"));
            }
            if method != 0 && method != 8 {
                return Err(format!(
                    "ZIP entry '{name}' uses unsupported compression method {method} \
                     (stored and deflate are supported)"
                ));
            }
            total_uncompressed = total_uncompressed
                .checked_add(uncompressed_size)
                .ok_or_else(|| "ZIP uncompressed size overflow".to_string())?;
            if total_uncompressed > MAX_ZIP_UNCOMPRESSED {
                return Err(format!(
                    "archive expands to more than {MAX_ZIP_UNCOMPRESSED} bytes"
                ));
            }
            entries.insert(
                name.clone(),
                ZipEntry {
                    name,
                    method,
                    crc32,
                    compressed_size,
                    uncompressed_size,
                    local_offset,
                },
            );
            offset = name_end
                .checked_add(extra_len)
                .and_then(|end| end.checked_add(comment_len))
                .ok_or_else(|| "corrupt ZIP central directory (entry overflow)".to_string())?;
        }
        Ok(Self { data, entries })
    }

    /// If the pack lives below one top-level folder, return that folder.
    /// Archives without a wrapper keep their root. Unrelated root files such as
    /// `README.txt` are ignored when looking for the wrapper.
    fn detect_root(&self) -> Option<String> {
        let at_root = |name: &str| {
            name == MOD_MANIFEST_FILE || name == PACK_DATA_DIR || name.starts_with("data/")
        };
        if self.entries.keys().any(|name| at_root(name)) {
            return None;
        }
        let mut candidates = BTreeSet::new();
        for name in self.entries.keys() {
            let Some((top, rest)) = name.split_once('/') else {
                continue;
            };
            if !rest.is_empty() && at_root(rest) {
                candidates.insert(top);
            }
        }
        if candidates.len() == 1 {
            candidates.into_iter().next().map(str::to_string)
        } else {
            None
        }
    }

    fn read_text(&self, entry: &ZipEntry) -> Result<String, String> {
        let header = entry.local_offset as usize;
        if header + 30 > self.data.len() {
            return Err("corrupt ZIP local header (past end of file)".to_string());
        }
        if le_u32(self.data, header) != 0x0403_4b50 {
            return Err("corrupt ZIP local header (bad signature)".to_string());
        }
        let name_len = le_u16(self.data, header + 26) as usize;
        let extra_len = le_u16(self.data, header + 28) as usize;
        let start = header
            .checked_add(30)
            .and_then(|value| value.checked_add(name_len))
            .and_then(|value| value.checked_add(extra_len))
            .ok_or_else(|| "corrupt ZIP local header (offset overflow)".to_string())?;
        let end = start
            .checked_add(entry.compressed_size as usize)
            .ok_or_else(|| "corrupt ZIP entry (size overflow)".to_string())?;
        if end > self.data.len() {
            return Err("corrupt ZIP entry (data past end of file)".to_string());
        }
        let compressed = &self.data[start..end];

        let expected = entry.uncompressed_size as usize;
        let mut output = Vec::with_capacity(expected.min(MAX_DATA_FILE_BYTES as usize));
        match entry.method {
            0 => {
                if compressed.len() != expected {
                    return Err("stored ZIP entry has inconsistent sizes".to_string());
                }
                output.extend_from_slice(compressed);
            }
            8 => {
                let decoder = flate2::read::DeflateDecoder::new(compressed);
                decoder
                    .take(entry.uncompressed_size.saturating_add(1))
                    .read_to_end(&mut output)
                    .map_err(|err| format!("cannot inflate ZIP entry: {err}"))?;
            }
            other => {
                return Err(format!(
                    "ZIP entry '{}' uses unsupported compression method {other}",
                    entry.name
                ))
            }
        }
        if output.len() != expected {
            return Err(format!(
                "ZIP entry '{}' expands to {} bytes but declares {}",
                entry.name,
                output.len(),
                expected
            ));
        }
        let actual_crc = crc32fast::hash(&output);
        if actual_crc != entry.crc32 {
            return Err(format!(
                "ZIP entry '{}' failed its CRC-32 check",
                entry.name
            ));
        }
        String::from_utf8(output)
            .map_err(|_| format!("ZIP entry '{}' is not valid UTF-8", entry.name))
    }
}

fn validate_archive_path(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("ZIP archive contains an empty entry name".to_string());
    }
    if name.len() > 512 {
        return Err("ZIP entry name is longer than 512 bytes".to_string());
    }
    if name.contains('\0') || name.chars().any(char::is_control) {
        return Err("ZIP entry name contains control characters".to_string());
    }
    if name.contains('\\') {
        return Err(format!(
            "ZIP entry '{name}' contains a backslash; use forward slashes"
        ));
    }
    if name.starts_with('/') {
        return Err(format!(
            "ZIP entry '{name}' is an absolute path (path traversal is not allowed)"
        ));
    }
    if name.len() >= 2 && name.as_bytes()[1] == b':' {
        return Err(format!(
            "ZIP entry '{name}' has a drive prefix (path traversal is not allowed)"
        ));
    }
    // Explicit directory entries (the common `data/` suffix) are allowed, but
    // the path before the final slash is validated exactly like a file path.
    let path = name.strip_suffix('/').unwrap_or(name);
    if path.is_empty() {
        return Err(format!("ZIP entry '{name}' is not a valid path"));
    }
    for segment in path.split('/') {
        if segment.is_empty() {
            return Err(format!("ZIP entry '{name}' contains an empty path segment"));
        }
        if segment == "." || segment == ".." {
            return Err(format!(
                "ZIP entry '{name}' contains path traversal ('{segment}')"
            ));
        }
    }
    Ok(())
}

fn find_eocd(data: &[u8]) -> Option<usize> {
    let min = data.len().saturating_sub(65_535 + 22);
    for offset in (min..=data.len().saturating_sub(22)).rev() {
        if le_u32(data, offset) == 0x0605_4b50 {
            let comment_len = le_u16(data, offset + 20) as usize;
            if offset + 22 + comment_len == data.len() {
                return Some(offset);
            }
        }
    }
    None
}

fn le_u16(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}

fn le_u32(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

fn read_limited_bytes(path: &Path, max: u64) -> Result<Vec<u8>, String> {
    let meta = std::fs::symlink_metadata(path).map_err(|err| err.to_string())?;
    if meta.file_type().is_symlink() {
        return Err("is a symbolic link; zip packs must be regular files".to_string());
    }
    if !meta.is_file() {
        return Err("not a regular file".to_string());
    }
    if meta.len() > max {
        return Err(format!(
            "file is too large ({} bytes, maximum {max})",
            meta.len()
        ));
    }
    std::fs::read(path).map_err(|err| err.to_string())
}

// ---------------------------------------------------------------------------
// Manifest parsing and validation
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawManifest {
    id: String,
    name: String,
    version: String,
    format: u32,
    #[serde(default)]
    author: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    game_version: Option<String>,
    #[serde(default)]
    dependencies: Vec<String>,
    #[serde(default)]
    optional_dependencies: Vec<String>,
}

/// Parse and validate a manifest. `fallback_name` is only used for error text;
/// a manifest must always contain its own id and name.
pub fn parse_manifest(text: &str, fallback_name: &str) -> Result<ModManifest, String> {
    let raw: RawManifest = serde_json::from_str(text)
        .map_err(|err| format!("invalid JSON in {fallback_name}: {err}"))?;
    let manifest = ModManifest {
        id: raw.id,
        name: raw.name,
        version: raw.version,
        format: raw.format,
        author: raw.author,
        description: raw.description,
        game_version: raw.game_version,
        dependencies: raw.dependencies,
        optional_dependencies: raw.optional_dependencies,
    };
    validate_manifest(&manifest)?;
    Ok(manifest)
}

fn validate_manifest(manifest: &ModManifest) -> Result<(), String> {
    validate_id(&manifest.id)?;
    if RESERVED_IDS.contains(&manifest.id.as_str()) {
        return Err(format!("pack id '{}' is reserved", manifest.id));
    }
    if manifest.name.trim().is_empty() {
        return Err("name must not be empty".to_string());
    }
    if manifest.name.chars().count() > 80 {
        return Err("name is longer than 80 characters".to_string());
    }
    if manifest.name.chars().any(|ch| ch.is_control()) {
        return Err("name contains control characters".to_string());
    }
    parse_version(&manifest.version)
        .ok_or_else(|| format!("version '{}' is not MAJOR[.MINOR[.PATCH]]", manifest.version))?;
    if manifest.format != PACK_FORMAT {
        return Err(format!(
            "pack format {} is not supported by this build (expected format {PACK_FORMAT})",
            manifest.format
        ));
    }
    if manifest.author.chars().count() > 200 {
        return Err("author is longer than 200 characters".to_string());
    }
    if manifest.description.chars().count() > 2_000 {
        return Err("description is longer than 2000 characters".to_string());
    }
    if let Some(required) = &manifest.game_version {
        let required = parse_version(required).ok_or_else(|| {
            format!("game_version '{required}' is not MAJOR[.MINOR[.PATCH]]")
        })?;
        let current = parse_version(env!("CARGO_PKG_VERSION")).unwrap_or((0, 0, 0));
        if required > current {
            return Err(format!(
                "requires game version {} but this build is {}",
                manifest.game_version.as_deref().unwrap_or("?"),
                env!("CARGO_PKG_VERSION")
            ));
        }
    }

    let mut required = BTreeSet::new();
    for dependency in &manifest.dependencies {
        validate_id(dependency)?;
        if dependency == &manifest.id {
            return Err("dependencies must not contain the pack itself".to_string());
        }
        if !required.insert(dependency.as_str()) {
            return Err(format!("duplicate dependency '{dependency}'"));
        }
    }
    let mut optional = BTreeSet::new();
    for dependency in &manifest.optional_dependencies {
        validate_id(dependency)?;
        if dependency == &manifest.id {
            return Err("optional_dependencies must not contain the pack itself".to_string());
        }
        if required.contains(dependency.as_str()) {
            return Err(format!(
                "'{dependency}' is listed in both dependencies and optional_dependencies"
            ));
        }
        if !optional.insert(dependency.as_str()) {
            return Err(format!("duplicate optional dependency '{dependency}'"));
        }
    }
    Ok(())
}

/// Pack ids are also settings keys, so keep them to a conservative, portable
/// alphabet. In particular they can never contain path separators or dots.
pub fn validate_id(id: &str) -> Result<(), String> {
    if id.is_empty() || id.len() > 64 {
        return Err(format!("id '{id}' must be 1-64 characters"));
    }
    let mut chars = id.chars();
    let first = chars.next().unwrap();
    if !first.is_ascii_alphanumeric() {
        return Err(format!(
            "id '{id}' must start with a lowercase letter or digit"
        ));
    }
    for ch in id.chars() {
        if !(ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '-' || ch == '_') {
            return Err(format!(
                "id '{id}' may only contain lowercase letters, digits, '-' and '_'"
            ));
        }
    }
    Ok(())
}

fn parse_version(raw: &str) -> Option<(u32, u32, u32)> {
    if raw.is_empty() || raw.len() > 32 {
        return None;
    }
    let mut parts = raw.split('.');
    let major = parse_component(parts.next()?)?;
    let minor = match parts.next() {
        Some(part) => parse_component(part)?,
        None => 0,
    };
    let patch = match parts.next() {
        Some(part) => parse_component(part)?,
        None => 0,
    };
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

fn parse_component(raw: &str) -> Option<u32> {
    if raw.is_empty() || raw.len() > 10 || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    raw.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest_text(id: &str, format: u32) -> String {
        format!(
            r#"{{"id":"{id}","name":"{id} pack","version":"1.2.3","format":{format},
                 "author":"Tester","description":"Test pack"}}"#
        )
    }

    #[test]
    fn manifest_parses_and_validates() {
        let manifest = parse_manifest(&manifest_text("clayworks", PACK_FORMAT), "clayworks")
            .expect("valid manifest");
        assert_eq!(manifest.id, "clayworks");
        assert_eq!(manifest.version, "1.2.3");
        assert_eq!(manifest.format, PACK_FORMAT);
    }

    #[test]
    fn manifest_rejects_bad_ids_versions_and_formats() {
        let bad_id = manifest_text("Clay Works", PACK_FORMAT);
        assert!(parse_manifest(&bad_id, "x").unwrap_err().contains("id"));
        let bad_version = manifest_text("clay", PACK_FORMAT).replace("1.2.3", "one.two");
        assert!(parse_manifest(&bad_version, "x")
            .unwrap_err()
            .contains("version"));
        let bad_format = manifest_text("clay", PACK_FORMAT + 1);
        assert!(parse_manifest(&bad_format, "x")
            .unwrap_err()
            .contains("format"));
        let traversal = manifest_text("../clay", PACK_FORMAT);
        assert!(parse_manifest(&traversal, "x").is_err());
    }

    #[test]
    fn manifest_dependencies_are_checked() {
        let text = r#"{"id":"a","name":"A","version":"1.0.0","format":1,
                       "dependencies":["b"],"optional_dependencies":["c"]}"#;
        let manifest = parse_manifest(text, "a").unwrap();
        assert_eq!(manifest.dependencies, vec!["b"]);
        let self_dep = r#"{"id":"a","name":"A","version":"1.0.0","format":1,
                           "dependencies":["a"]}"#;
        assert!(parse_manifest(self_dep, "a").unwrap_err().contains("itself"));
        let duplicate = r#"{"id":"a","name":"A","version":"1.0.0","format":1,
                            "dependencies":["b","b"]}"#;
        assert!(parse_manifest(duplicate, "a")
            .unwrap_err()
            .contains("duplicate"));
    }

    #[test]
    fn archive_paths_reject_traversal() {
        assert!(validate_archive_path("data/goods.json").is_ok());
        assert!(validate_archive_path("pack-1/data/goods.json").is_ok());
        assert!(validate_archive_path("data/").is_ok());
        for bad in [
            "../evil.json",
            "data/../../evil.json",
            "/absolute/goods.json",
            "C:/temp/goods.json",
            "data//goods.json",
            "data\\goods.json",
            "",
        ] {
            assert!(
                validate_archive_path(bad).is_err(),
                "{bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn selection_normalizes_ids() {
        let selection = ModSelection::with_disabled([" Example ", "example", ""]).normalized();
        assert_eq!(selection.disabled.len(), 1);
        assert!(selection.disabled.contains("example"));
        assert!(!selection.is_enabled("example"));
        assert!(selection.is_enabled("other"));
    }
}
