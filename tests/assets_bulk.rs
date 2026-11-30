//! Integration tests for the bulk pixel-art pack.
//!
//! The pack itself is too large to commit (~30 MiB of importer-normalised
//! RGBA PNGs), so the repository commits `assets/ai/bulk/checksums.json`
//! instead. These tests rebuild the pack in a temporary directory, prove that
//! two runs are byte-identical, validate every PNG, and compare the importer
//! report with the committed checksums.
//!
//! Run with:
//!   cargo test --release assets -- --test-threads=1

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

const MANIFEST_REL: &str = "design/atlas_manifest.json";
const CHECKSUMS_REL: &str = "assets/ai/bulk/checksums.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read_json(path: &Path) -> Value {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()))
}

fn manifest_entries() -> Vec<Value> {
    let manifest = read_json(&root().join(MANIFEST_REL));
    manifest["entries"]
        .as_array()
        .expect("manifest entries")
        .clone()
}

fn python() -> String {
    std::env::var("PYTHON").unwrap_or_else(|_| "python".to_string())
}

fn temp_dir(tag: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "genesis_bulk_assets_{}_{}",
        std::process::id(),
        tag
    ));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).expect("create temp dir");
    path
}

fn run_exporter(out: &Path) {
    let status = Command::new(env!("CARGO_BIN_EXE_export_ai_assets"))
        .arg("--manifest")
        .arg(root().join(MANIFEST_REL))
        .arg("--out")
        .arg(out)
        .status()
        .expect("spawn export_ai_assets");
    assert!(status.success(), "exporter failed for {}", out.display());
}

fn run_importer(src: &Path, out: &Path) {
    let status = Command::new(python())
        .arg(root().join("tools/import_assets.py"))
        .arg("--input")
        .arg(src)
        .arg("--out")
        .arg(out)
        .arg("--manifest")
        .arg(root().join(MANIFEST_REL))
        .arg("--max-colours")
        .arg("16")
        .arg("--quantize")
        .arg("--quiet")
        .status()
        .expect("spawn tools/import_assets.py (is Python installed?)");
    assert!(status.success(), "importer failed for {}", src.display());
}

fn collect_files(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(base: &Path, dir: &Path, files: &mut BTreeMap<String, Vec<u8>>) {
        for entry in fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display())) {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            if path.is_dir() {
                walk(base, &path, files);
            } else {
                let rel = path
                    .strip_prefix(base)
                    .expect("relative path")
                    .to_string_lossy()
                    .replace('\\', "/");
                let bytes = fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
                files.insert(rel, bytes);
            }
        }
    }
    let mut files = BTreeMap::new();
    walk(root, root, &mut files);
    files
}

fn decode_rgba(bytes: &[u8]) -> (u32, u32, usize, usize, usize) {
    let decoder = png::Decoder::new(Cursor::new(bytes));
    let mut reader = decoder.read_info().expect("png read_info");
    let mut buffer = vec![0u8; reader.output_buffer_size().expect("png output size")];
    let info = reader.next_frame(&mut buffer).expect("png next_frame");
    assert_eq!(
        info.color_type,
        png::ColorType::Rgba,
        "expected RGBA output, got {:?}",
        info.color_type
    );
    let data = &buffer[..info.buffer_size()];
    let mut transparent = 0usize;
    let mut opaque = 0usize;
    let mut colours = BTreeSet::new();
    for px in data.chunks_exact(4) {
        if px[3] == 0 {
            transparent += 1;
        } else {
            opaque += 1;
            colours.insert([px[0], px[1], px[2], px[3]]);
        }
    }
    (info.width, info.height, transparent, opaque, colours.len())
}

fn assert_valid_art(path: &str, bytes: &[u8], width: u32, height: u32) {
    let (w, h, transparent, opaque, colours) = decode_rgba(bytes);
    assert_eq!((w, h), (width, height), "{path}: dimensions");
    assert!(transparent > 0, "{path}: no transparent pixels");
    assert!(opaque > 0, "{path}: no visible pixels");
    assert!(colours > 1, "{path}: only {colours} visible colour");
}

#[test]
fn assets_bulk_checksums_cover_manifest() {
    let entries = manifest_entries();
    let checksums = read_json(&root().join(CHECKSUMS_REL));
    let assets = checksums["assets"].as_object().expect("assets object");
    let total = checksums["counts"]["total"].as_u64().unwrap_or(0) as usize;

    assert!(total >= 5000, "bulk pack only covers {total} entries");
    assert_eq!(total, entries.len(), "checksum/entry count mismatch");
    assert_eq!(assets.len(), entries.len(), "checksum asset count mismatch");
    assert_eq!(
        checksums["counts"]["error"].as_u64().unwrap_or(1),
        0,
        "committed checksums contain rejected entries"
    );
    assert_eq!(
        checksums["pack"]["png_files"].as_u64().unwrap_or(0) as usize,
        entries.len()
    );
    assert!(
        checksums["pack"]["png_bytes"].as_u64().unwrap_or(0) > 0,
        "pack byte count missing"
    );

    let mut seen = BTreeSet::new();
    for entry in &entries {
        let id = entry["id"].as_str().expect("id");
        assert!(seen.insert(id.to_string()), "duplicate manifest id {id}");
        let asset = assets.get(id).unwrap_or_else(|| panic!("missing checksum for {id}"));
        let size = entry["size"].as_array().expect("size");
        let frames = entry["frames"].as_u64().expect("frames");
        let expected_w = size[0].as_u64().unwrap() * frames;
        let expected_h = size[1].as_u64().unwrap();
        assert_eq!(
            asset["size"].as_array().unwrap()[0].as_u64().unwrap(),
            expected_w,
            "{id}: strip width"
        );
        assert_eq!(
            asset["size"].as_array().unwrap()[1].as_u64().unwrap(),
            expected_h,
            "{id}: strip height"
        );
        assert_eq!(asset["frames"].as_u64().unwrap(), frames, "{id}: frames");
        assert_eq!(
            asset["output_size"].as_array().unwrap()[0].as_u64().unwrap(),
            expected_w,
            "{id}: output width"
        );
        assert_eq!(
            asset["output_size"].as_array().unwrap()[1].as_u64().unwrap(),
            expected_h,
            "{id}: output height"
        );
        assert!(
            asset["colours"].as_u64().unwrap_or(0) >= 2,
            "{id}: fewer than two colours"
        );
        let sha = asset["sha256"].as_str().expect("sha256");
        assert_eq!(sha.len(), 64, "{id}: bad sha256 length");
        assert!(
            sha.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "{id}: sha256 is not lowercase hex"
        );
        assert!(
            matches!(asset["status"].as_str(), Some("ok") | Some("warn")),
            "{id}: unexpected status"
        );
        assert_eq!(
            asset["path"].as_str().unwrap(),
            format!("{id}.png"),
            "{id}: path mapping"
        );
    }
}

#[test]
fn assets_bulk_pipeline_is_deterministic_and_imported() {
    let entries = manifest_entries();
    let work = temp_dir("pipeline");
    let run_a = work.join("a");
    let run_b = work.join("b");
    let imported = work.join("imported");

    run_exporter(&run_a);
    run_exporter(&run_b);

    let files_a = collect_files(&run_a);
    let files_b = collect_files(&run_b);
    assert_eq!(files_a.len(), entries.len(), "exporter file count");
    assert_eq!(
        files_a.keys().collect::<Vec<_>>(),
        files_b.keys().collect::<Vec<_>>(),
        "exporter file set changed between runs"
    );
    for (path, bytes) in &files_a {
        assert_eq!(
            bytes,
            files_b.get(path).expect("second run file"),
            "{path}: rerun is not byte-identical"
        );
    }

    let by_id: BTreeMap<&str, &Value> = entries
        .iter()
        .map(|entry| (entry["id"].as_str().expect("id"), entry))
        .collect();
    for (path, bytes) in &files_a {
        let id = path.trim_end_matches(".png");
        let entry = by_id.get(id).unwrap_or_else(|| panic!("unknown id {id}"));
        assert_eq!(
            path,
            &format!("{id}.png"),
            "exporter filename does not match id"
        );
        let frames = entry["frames"].as_u64().unwrap() as u32;
        let size = entry["size"].as_array().unwrap();
        assert_valid_art(
            path,
            bytes,
            size[0].as_u64().unwrap() as u32 * frames,
            size[1].as_u64().unwrap() as u32,
        );
    }

    run_importer(&run_a, &imported);
    let report = read_json(&imported.join("imported.json"));
    let report_assets = report["assets"].as_object().expect("report assets");
    assert_eq!(
        report["counts"]["total"].as_u64().unwrap() as usize,
        entries.len(),
        "importer did not see every entry"
    );
    assert_eq!(
        report["counts"]["error"].as_u64().unwrap(),
        0,
        "importer rejected entries: {}",
        report["failures"]
    );
    assert_eq!(report_assets.len(), entries.len(), "imported asset count");
    assert_eq!(
        report["counts"]["ok"].as_u64().unwrap()
            + report["counts"]["warn"].as_u64().unwrap(),
        entries.len() as u64,
        "importer accepted count"
    );

    let checksums = read_json(&root().join(CHECKSUMS_REL));
    let committed = checksums["assets"].as_object().expect("checksums assets");
    let mut pack_bytes = 0u64;
    for (id, asset) in report_assets {
        let committed_asset = committed
            .get(id)
            .unwrap_or_else(|| panic!("{id}: missing from committed checksums"));
        for field in ["sha256", "size", "frames", "output_size", "colours", "status", "path"] {
            assert_eq!(
                asset[field], committed_asset[field],
                "{id}: {field} differs from committed checksums"
            );
        }
        let rel = asset["path"].as_str().expect("path");
        let bytes = fs::read(imported.join(rel))
            .unwrap_or_else(|e| panic!("read imported {rel}: {e}"));
        pack_bytes += bytes.len() as u64;
        let output = asset["output_size"].as_array().unwrap();
        assert_valid_art(
            rel,
            &bytes,
            output[0].as_u64().unwrap() as u32,
            output[1].as_u64().unwrap() as u32,
        );
        assert!(
            asset["colours"].as_u64().unwrap_or(0) <= 16,
            "{id}: quantised palette still above 16 colours"
        );
    }
    assert_eq!(
        pack_bytes,
        checksums["pack"]["png_bytes"].as_u64().unwrap(),
        "total pack size differs from committed checksums"
    );

    fs::remove_dir_all(&work).ok();
}
