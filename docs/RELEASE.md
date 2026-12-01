# Release packaging

Genesis 2D ships as a Windows x64 zip containing the executable, runtime data and
documentation. Packaging is handled by the same script locally and in CI. The
current release is `1.0.0`; user-facing notes are in
[`RELEASE_NOTES_1.0.md`](RELEASE_NOTES_1.0.md) and install steps in
[`INSTALL.md`](INSTALL.md).

`scripts/release_package.ps1` (used by CI) builds the portable zip and checksum.
`scripts/package_windows.ps1` builds the same zip and, when Inno Setup 6 is
installed, compiles `installer/genesis2d.iss` into
`Genesis2D-<version>-win64-setup.exe` plus `SHA256SUMS.txt`. Both scripts read
the version from `Cargo.toml`, so a version bump does not require editing either
script.

## Tag release

Push a tag that starts with `v`:

```powershell
git tag v1.0.0
git push origin v1.0.0
```

[`.github/workflows/release.yml`](../.github/workflows/release.yml) then:

1. builds `cargo build --release --locked` on `windows-latest`,
2. runs the full `cargo test --release --locked -- --test-threads=1` suite,
3. packages the zip and SHA-256 checksum with `scripts/release_package.ps1 -SkipBuild`,
4. uploads the artifact and creates a GitHub Release with the zip, checksum and
   generated release notes attached.

`workflow_dispatch` runs the same build, test and artifact upload without
creating a GitHub Release. Use it to validate packaging or to attach files
manually.

The workflow needs `contents: write` to publish releases. It uses a single job
with a 120 minute timeout, and a manual run is never cancelled by a concurrent
release build for the same ref.

## Local package

From the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/release_package.ps1
```

The script reads the version from `Cargo.toml`, builds the release executable
with the active `CARGO_TARGET_DIR` (or `target/`), and writes:

```text
dist/
  Genesis2D-<version>-win64.zip
  Genesis2D-<version>-win64.zip.sha256
```

The zip has one top-level folder:

```text
Genesis2D-<version>-win64/
  genesis_sim_gpu.exe
  README.md
  LICENSE
  assets/    # data pack, fonts and AI overrides
  docs/      # architecture, modding, GPU and performance notes
```

`assets/data` is shipped because the loader checks it next to the executable
before falling back to the embedded pack (see "Content modding" in the README).
The embedded fonts still work if `assets/` is removed.

Useful options:

```powershell
# Package an existing target\release\genesis_sim_gpu.exe without rebuilding
powershell -ExecutionPolicy Bypass -File scripts/release_package.ps1 -SkipBuild

# Write somewhere other than dist/
powershell -ExecutionPolicy Bypass -File scripts/release_package.ps1 -OutDir out

# Limit parallel build jobs
powershell -ExecutionPolicy Bypass -File scripts/release_package.ps1 -Jobs 2
```

The script verifies required zip members, writes the checksum and prints the
file size. It only overwrites its own output files in `dist/` and never deletes
unrelated files. `dist/` is ignored by git.

Verify a download on Windows:

```powershell
Get-FileHash .\Genesis2D-<version>-win64.zip -Algorithm SHA256
Get-Content .\Genesis2D-<version>-win64.zip.sha256
```

## Related CI

- `ci.yml` runs the release build and test suite on Windows and Linux for every
  push and pull request.
- `fast-ci.yml` runs the CPU-only checks and benchmark compile on Linux.
- `gpu-nightly.yml` runs opt-in GPU benchmarks on a self-hosted runner.

## Token scope for the release workflow

GitHub rejects pushes that add or change files under `.github/workflows/`
unless the credential has the `workflow` scope. This checkout's token does not,
so the tag-release workflow is kept as a template at `docs/ci/release.yml`
instead of an active file.

To enable it, copy the template into place and push with a workflow-scoped
token (or add the file through the GitHub web UI):

```powershell
Copy-Item docs\ci\release.yml .github\workflows\release.yml
git add .github/workflows/release.yml
git commit -m "CI: enable tag release workflow"
git push origin main
```

All other release steps (local packaging, checksums, installer) work without
that token scope.
