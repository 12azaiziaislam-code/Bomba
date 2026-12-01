# Installing Genesis 2D on Windows

Genesis 2D ships in two forms:

| Artifact | Best for |
| --- | --- |
| `Genesis2D-<version>-win64.zip` | A portable copy with no installer and no administrator rights. |
| `Genesis2D-<version>-win64-setup.exe` | A normal per-user install with Start Menu integration and an uninstall entry. |

Both are built from the same release executable and assets. The installer does not download
anything from the network, and neither package requires a separate runtime installation.

## System requirements

- **Windows 10 (version 21H2 or newer) or Windows 11, 64-bit.** Windows on ARM64 can run the
  x64 build through emulation.
- **A DirectX 12-capable GPU is recommended**, with current vendor drivers. The default build
  renders through `wgpu` and asks for the high-performance adapter.
- **CPU fallback:** the simulation itself always has CPU kernels, and GPU compute is optional.
  If no suitable GPU adapter is available, the game logs the fallback and continues on the CPU.
  Rendering still needs a working graphics driver; a machine without any usable GPU driver may
  not be able to open the window.
- **Memory and disk:** 4 GB RAM or more is recommended. Allow roughly 200 MB of free disk space
  for the installed copy, temporary extraction and save files.
- **Audio:** optional. The game runs without a working audio device.

## Portable zip

1. Verify the download against `SHA256SUMS.txt` (see [Verifying downloads](#verifying-downloads)).
2. Extract the whole zip to a folder you can write to, for example
   `C:\Games\Genesis2D`. Do not run the executable from inside the zip preview.
3. Keep the extracted layout together. `genesis_sim_gpu.exe` looks for `assets\data` next to itself,
   and the modding workflow expects that folder to remain writable.
4. Run `genesis_sim_gpu.exe`.

No installer, registry entry, service or administrator permission is used. To remove the portable
copy, close the game and delete the extracted folder. Save files live outside that folder (see
[Save files](#save-files)), so deleting the game folder does not delete a civilisation.

The portable build is still a normal Windows application: saves and settings are stored in
`%APPDATA%\Genesis2D`, not beside the executable.

## Installer

Run `Genesis2D-<version>-win64-setup.exe`.

- The default installation is **per-user** and needs **no administrator rights**. It installs to
  `%LOCALAPPDATA%\Programs\Genesis 2D` by default.
- Setup creates a **Start Menu** entry and an uninstall entry. A **desktop shortcut** is offered
  as an optional task and is unchecked by default.
- If Genesis 2D is running, Setup asks Windows to close it before replacing files. Close the game
  yourself if you prefer to save first; unsaved progress is lost when Setup closes it.
- Setup offers to launch the game when it finishes.
- The license page displays the project's MIT license.

Common command-line options (standard Inno Setup switches) include:

```powershell
# Unattended install for a single user
.\Genesis2D-1.0.0-win64-setup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART

# Write an install log for troubleshooting
.\Genesis2D-1.0.0-win64-setup.exe /LOG="$env:TEMP\genesis2d-install.log"
```

Upgrading over an existing per-user install keeps the same install directory and uninstall entry.
Existing saves in `%APPDATA%\Genesis2D` are not touched.

## SmartScreen and unsigned builds

Release packages are not currently code-signed. Windows SmartScreen may therefore show
**"Windows protected your PC"** the first time the installer or executable is run.

1. Verify the SHA-256 hash against the published `SHA256SUMS.txt` first.
2. If it matches, choose **More info**, then **Run anyway**.

Do not disable SmartScreen or Microsoft Defender globally. If the hash does not match, delete the
download and obtain a fresh copy. A future release may be code-signed; the absence of a signature
does not by itself indicate tampering, but the checksum is the authoritative check.

## Save files

Genesis 2D stores user data in:

```text
%APPDATA%\Genesis2D\
```

| File | Contents |
| --- | --- |
| `world.bin` | Full world checkpoint: terrain state, citizens, civilisation, economy, space and climate. |
| `learning.bin` | Learned citizen brains, language and policy state. |
| `settings.ini` | Menu settings such as seed, population cap, starting speed and layer defaults. |

The same location is used by both the portable zip and the installer. Back up the folder before
updating if a civilisation matters to you. World and learning formats are versioned and are
readable across the versions documented in [`ARCHITECTURE.md`](ARCHITECTURE.md); downgrading to an
older game build may not be able to read a newer checkpoint.

To start completely fresh, close the game and delete `world.bin` and `learning.bin`. Deleting only
`learning.bin` clears learned minds on the next start while keeping the world.

## Uninstall and cleanup

### Installed copy

1. Close Genesis 2D.
2. Open **Settings > Apps > Installed apps** (Windows 11) or **Settings > Apps & features**
   (Windows 10), find **Genesis 2D**, and choose **Uninstall**.
3. The per-user uninstaller removes the program files, Start Menu entry, optional desktop
   shortcut and uninstall registration. It does not request administrator rights.

The uninstaller deliberately leaves `%APPDATA%\Genesis2D` in place so saves are not destroyed by
an uninstall or reinstall. To remove everything, delete that folder manually after uninstalling.

### Portable copy

Close the game, delete the extracted folder, and optionally delete `%APPDATA%\Genesis2D`.

If a file is locked, make sure no `genesis_sim_gpu.exe` process is still running in Task Manager.

## Verifying downloads

`scripts\package_windows.ps1` writes `SHA256SUMS.txt` next to the zip and installer. The CI release
workflow (`scripts\release_package.ps1`) writes `Genesis2D-<version>-win64.zip.sha256` for the zip.
Either form contains the same SHA-256 value:

```text
<sha256>  Genesis2D-<version>-win64.zip
<sha256>  Genesis2D-<version>-win64-setup.exe
```

On Windows PowerShell:

```powershell
Get-FileHash .\Genesis2D-1.0.0-win64.zip -Algorithm SHA256
Get-FileHash .\Genesis2D-1.0.0-win64-setup.exe -Algorithm SHA256
```

Compare the output with `SHA256SUMS.txt` (or the CI `.sha256` file for the zip). Both hashes are
generated after the files are written.

## Building the packages (maintainers)

Requirements:

- Windows 10 or 11.
- Rust stable with the MSVC toolchain, plus Visual Studio Build Tools with the
  **Desktop development with C++** workload.
- [Inno Setup 6](https://jrsoftware.org/isdl.php) is optional. Without it, the script still builds
  the portable zip.

From the repository root:

```powershell
# Build release, stage files, create the zip, then compile the installer if ISCC is installed.
powershell -ExecutionPolicy Bypass -File scripts\package_windows.ps1

# Reuse an existing release executable.
powershell -ExecutionPolicy Bypass -File scripts\package_windows.ps1 -SkipBuild

# Fail instead of silently skipping the installer.
powershell -ExecutionPolicy Bypass -File scripts\package_windows.ps1 -RequireInstaller
```

The script:

1. Reads the version from `[package]` in `Cargo.toml`.
2. Runs `cargo build --release` unless `-SkipBuild` is given, honouring `CARGO_TARGET_DIR`.
3. Stages `genesis_sim_gpu.exe`, `LICENSE`, `README.md`, `assets\` and selected `docs\` files into
   `dist\stage\Genesis2D-<version>-win64`.
4. Creates `dist\Genesis2D-<version>-win64.zip` with that folder as the archive root.
5. Looks for `ISCC.exe` in the standard Inno Setup 6 locations (and on `PATH`). If found, it
   compiles `installer\genesis2d.iss` into
   `dist\Genesis2D-<version>-win64-setup.exe`; otherwise it prints an English notice and succeeds
   with the zip only.
6. Writes `dist\SHA256SUMS.txt` covering every artifact that was produced.

The packaging step itself performs no network downloads. The `cargo build --release` step uses the
local Cargo registry and cache, so the first build on a new machine may fetch Rust dependencies in
the normal way.

To compile the installer manually:

```powershell
& "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" `
  /DMyAppVersion=1.0.0 `
  /DStageDir="$PWD\dist\stage\Genesis2D-1.0.0-win64" `
  /DOutputDir="$PWD\dist" `
  installer\genesis2d.iss
```

`installer\genesis2d.iss` also contains fallback values so it can be opened directly in the Inno
Setup IDE. All setup text is English only. The AppId is stable, so upgrades replace the existing
per-user install and reuse its uninstall entry.

## Troubleshooting

| Symptom | What to try |
| --- | --- |
| SmartScreen blocks the download | Verify the SHA-256, then **More info > Run anyway**. |
| "Failed to create graphics context" or a blank window | Update the GPU driver. The default renderer needs a working DirectX 12 or compatible adapter. |
| Setup says files are in use | Close Genesis 2D, then retry. Setup normally offers to close it. |
| Modded content is ignored | Keep the complete `assets\data` pack next to the executable, with all seven JSON files present and valid. See [`MODDING.md`](MODDING.md). |
| A save fails to load after changing builds | Restore the backup of `%APPDATA%\Genesis2D`; newer checkpoints are not guaranteed to load in older builds. |
