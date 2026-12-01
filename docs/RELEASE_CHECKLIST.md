# Release checklist

Pre-tag verification for Genesis 2D `1.0.0` on Windows. Run every item from the repository root in
a clean worktree. This checklist is a gate, not a claim that every item has already passed on every
machine: record the machine and results you actually observe. The current honest gaps and their
evidence are in [`CURRENT_GAPS.md`](CURRENT_GAPS.md).

## 1. Worktree and static checks

- [ ] Confirm the branch and commit to release: `git status`, `git log --oneline -1`.
- [ ] Working tree is clean except for the intended documentation/release changes.
- [ ] `cargo check --release --locked` succeeds.
- [ ] `cargo fmt --all -- --check` is reviewed. Formatting is advisory in CI and does not block.
- [ ] `Cargo.toml` version is the intended release version (`1.0.0`).
- [ ] `README.md`, `CHANGELOG.md`, `docs/CONTROLS.md` and this checklist describe the same version,
      save format and known gaps.

## 2. Full test suite

- [ ] Run the release suite single-threaded:

  ```powershell
  cargo test --release --locked -- --test-threads=1
  ```

- [ ] If LLVM runs out of memory while linking the test binary, use the CI workaround:

  ```powershell
  $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "16"
  $env:CARGO_PROFILE_RELEASE_DEBUG = "0"
  cargo test --release --locked -- --test-threads=1
  ```

- [ ] Record the pass/fail/ignored counts in the release notes.
- [ ] Confirm the previously failing scenario is green, or document it as a known release blocker:

  ```powershell
  cargo test --release no_rocket_in_a_normal_world_for_fifty_years -- --test-threads=1
  ```

- [ ] Do not tag while the suite is red. `scripts\test-fast.ps1` is useful during iteration, but the
      final gate uses the real `release` profile (`scripts\test-fast.ps1 -Full`).

## 3. Art and design coverage

- [ ] Golden-hash art regression:

  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\art_regression.ps1
  ```

- [ ] If the art change was intentional, refresh and review the goldens, then commit them with the
      art change:

  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\art_regression.ps1 -Update
  git diff -- tests\golden_art.txt
  ```

- [ ] Design coverage report:

  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\design_coverage.ps1
  ```

- [ ] Review the regeneration diff. Expected state: 5,954 manifest entries, 9,975 slots, 100.00%
      implemented, and zero reserved missing Stone & Fire hat slots. The threshold is 98.00%.
- [ ] Confirm the report still states that external PNG import is 3 sample overrides, not a
      production 5,000-image import.
- [ ] Do not count a runtime stand-in as completed art; the Stone & Fire bands are packed frames,
      not hair.

## 4. Save migration and checkpoints

- [ ] Fast save/load integrity tests:

  ```powershell
  cargo test --release save_ -- --test-threads=1
  ```

- [ ] Confirm the reader accepts versions 1 through 18 and the writer is 18
      (`WORLD_VERSION`, `MIN_WORLD_VERSION` in `src/sim/world_save.rs`).
- [ ] Confirm the representative migration tests are present and green: v2, v7-v16,
      the v15 bit-exact packed-layer path, and current v18 terraforming/shipyard state.
- [ ] There is no committed v1 fixture. If a v1 file exists in the release archive, load it manually
      and record the result; otherwise note that v1 is inside the accepted reader range but is not
      covered by a dedicated committed test.
- [ ] Verify v17 behavior: a v17 file loads the terraforming tail and starts with an empty shipyard.
- [ ] Verify v18 round-trips ship blueprints, physical hulls and build orders.
- [ ] Reject corrupt, truncated and future-version files without a panic:

  ```powershell
  cargo test --release save_corrupt_and_truncated_files_are_rejected_without_panic -- --test-threads=1
  ```

- [ ] Save benchmark (ignored, about a minute). `scripts\save_bench.ps1` still targets the legacy
      v12 benchmark; use the v15 command from `docs/SAVE_BENCH.md`:

  ```powershell
  cargo test --release --bin genesis_sim_gpu save_bench_v15_2500_roundtrip_reports_cost -- --ignored --nocapture --test-threads=1
  ```

- [ ] Record size and save/load timings on the release machine. Do not copy the old v12 table into
      the release notes as if it were current.
- [ ] Verify learning checkpoint version 4 / minimum readable 2 (`src/sim/persistence.rs`).

## 5. Performance

- [ ] 2,500-citizen frame benchmark:

  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\perf_2500.ps1
  ```

- [ ] 10,000-total-citizen benchmark:

  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\perf_10k.ps1
  ```

- [ ] Record the machine, build profile and per-seed results in `docs/PERF_2500.md` or
      `docs/PERF_10K.md`. Do not claim 60 FPS unless the measured result supports it.
- [ ] Spot-check the live application: FPS badge, substeps, wild/AI step times, LOD/chunk line and
      GPU telemetry.
- [ ] Optional GPU parity and benchmark:

  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\test-gpu.ps1 -Bench
  ```

- [ ] Optional graphics benchmark (CPU vs GPU nearest-context kernel):

  ```powershell
  cargo bench --features gpu -- --quick
  ```

## 6. Release build and smoke test

- [ ] Build the shipped binary:

  ```powershell
  cargo build --release --locked
  ```

  or, for the fast local path that copies the executable to `target\release`:

  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\build-fast.ps1
  ```

- [ ] Confirm `target\release\genesis_sim_gpu.exe` exists and its timestamp matches the build.
- [ ] Launch the binary with no debugger attached and check the startup log for the renderer and GPU
      route. Expected default: wgpu/DX12 with GPU compute active, or an explicit CPU fallback.
- [ ] Menu smoke test: world preview, `Enter` new world, `S` settings, `L` archive, `D` design
      editor, `Esc` close.
- [ ] In-game smoke test: `Space` pause/resume, drag pan, wheel zoom, click selection, all eight
      inspector tabs, `F1` settings, `SURFACES`, `LAYERS` and every `WARP` preset.
- [ ] Run at `25000x` for several minutes and confirm the application stays responsive and the
      climate/warp caveat is visible but not fatal.
- [ ] Space smoke test: open `COLONIES`, select a body, inspect readiness/blockers, save a
      blueprint, build a hull, plan a mission, found or reinforce a colony, send supplies, and
      verify the terraforming readout.
- [ ] Save/load smoke test: save a named slot, return to the menu, load that slot, then `Continue`
      the rolling checkpoint. Confirm population, year, seed and selected panel state are sane.
- [ ] CPU fallback smoke test: run with `$env:GENESIS_RENDERER = "glow"` and, separately, build with
      `--no-default-features`; the game must start and simulate without a GPU adapter.
- [ ] Check for panics, error dialogs, missing assets and missing fonts in the console/log.
- [ ] Verify `world.bin` and `learning.bin` are written under `%APPDATA%\Genesis2D\` and named slots
      under `saves\`. Do not ship a package containing user saves.

## 7. Package the release

- [ ] Assemble a clean package directory containing at least:

  - `genesis_sim_gpu.exe`;
  - `assets\data\` (the seven JSON files);
  - `assets\fonts\` and the licence texts;
  - `LICENSE`;
  - `README.md`, `CHANGELOG.md` and `docs\` (or the release notes that replace them).

- [ ] Do not include `target\`, local `world.bin`/`learning.bin`, `saves\`, lab output or personal
      paths.
- [ ] Create the zip with a versioned name, for example:

  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\package_windows.ps1
  ```

  The script writes `dist\Genesis2D-1.0.0-win64.zip`, and
  `dist\Genesis2D-1.0.0-win64-setup.exe` plus `dist\SHA256SUMS.txt` when Inno Setup 6 is installed.
  It reads the version from `Cargo.toml`.

- [ ] **Installer:** `installer\genesis2d.iss` and `scripts\package_windows.ps1` are present.
      Build the installer, then test install, launch, uninstall and save-directory creation. The
      fallback version in the `.iss` file must match `Cargo.toml` (`1.0.0`).
- [ ] Extract the zip to a clean directory on a machine without the repository and repeat the menu,
      new-world and save/load smoke tests.
- [ ] Generate checksums for the zip/installer and publish them with the release notes.

## 8. Tag and release notes

- [ ] Update `CHANGELOG.md` with the final measured results and any last fixes.
- [ ] Confirm the known-gaps section in `README.md` still matches reality (3 missing hats, sample
      PNG import, no guaranteed 60 FPS, procedural-only audio, installer present and unsigned).
- [ ] Create an annotated tag only after sections 1-7 pass:

  ```powershell
  git tag -a v1.0.0 -m "Genesis 2D 1.0.0"
  ```

- [ ] Release notes live in `docs/RELEASE_NOTES_1.0.md`; confirm they summarize the headline
      systems, install paths, save format v18 (reads v1-v18), the 10k/2,500 performance results and
      the honest limitations (procedural-only audio, no 60 FPS guarantee, procedural/pack import).
- [ ] Attach the zip/installer, checksums and any captured screenshots.
- [ ] Push the branch and tag only after the release owner approves. This worktree is not pushed as
      part of documentation preparation.

## 9. Post-release checks

- [ ] Download the published artifact and verify the checksum.
- [ ] Launch from the downloaded artifact, start a new world and load the saved world.
- [ ] Confirm the release notes link to existing files only and that no placeholder screenshot is
      presented as a real capture.
- [ ] Archive the release machine results and the v15/v18 save benchmark output with the release.
