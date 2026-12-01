; Genesis 2D - Inno Setup 6 installer script.
;
; Build it through scripts/package_windows.ps1, which supplies the version,
; staging directory and output directory:
;
;   iscc /DMyAppVersion=1.0.0 /DStageDir=C:\path\to\dist\stage\Genesis2D-1.0.0-win64 ^
;        /DOutputDir=C:\path\to\dist installer\genesis2d.iss
;
; The defines below are fallbacks so the script also opens sensibly in the
; Inno Setup IDE. English is the only language offered.

#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif

#ifndef MyAppName
  #define MyAppName "Genesis 2D"
#endif

#ifndef StageDir
  #define StageDir "..\dist\stage\Genesis2D-1.0.0-win64"
#endif

#ifndef OutputDir
  #define OutputDir "..\dist"
#endif

[Setup]
; Keep this AppId stable: it identifies upgrades and the uninstall entry.
AppId={{B7E2F5A1-6C43-4D7B-9F2A-3E9A0C5D1F42}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher=Genesis 2D contributors
AppCopyright=Copyright (C) 2026 Genesis 2D contributors
VersionInfoCompany=Genesis 2D contributors
VersionInfoDescription={#MyAppName} installer
VersionInfoProductName={#MyAppName}
VersionInfoProductVersion={#MyAppVersion}
VersionInfoVersion={#MyAppVersion}

; Per-user installation by default: no administrator rights are required.
; This installs under %LOCALAPPDATA%\Programs and creates per-user shortcuts.
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\Genesis 2D
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
AllowNoIcons=yes
UsePreviousAppDir=yes

; Windows 10 and 11, 64-bit. ARM64 runs the x64 build under emulation.
MinVersion=10.0
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

; Let Setup use the Restart Manager to close a running copy gracefully instead
; of failing on locked files. The game is not restarted automatically.
CloseApplications=yes
RestartApplications=no
SetupLogging=yes

LicenseFile={#StageDir}\LICENSE
OutputDir={#OutputDir}
OutputBaseFilename=Genesis2D-{#MyAppVersion}-win64-setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern

UninstallDisplayName={#MyAppName} {#MyAppVersion}
UninstallDisplayIcon={app}\genesis_sim_gpu.exe

[Languages]
; English only, by design.
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; The staging directory already has the final layout:
;   genesis_sim_gpu.exe, LICENSE, README.md, assets\, docs\
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\genesis_sim_gpu.exe"; WorkingDir: "{app}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\genesis_sim_gpu.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\genesis_sim_gpu.exe"; Description: "{cm:LaunchProgram,{#MyAppName}}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Installed files and shortcuts are tracked and removed by Inno Setup itself.
; These rules only clean up logs and empty directories, and never remove
; user-modified assets or save files in %APPDATA%\Genesis2D.
Type: files; Name: "{app}\*.log"
Type: dirifempty; Name: "{app}\assets\data"
Type: dirifempty; Name: "{app}\assets\fonts"
Type: dirifempty; Name: "{app}\assets\ai"
Type: dirifempty; Name: "{app}\assets"
Type: dirifempty; Name: "{app}\docs"
Type: dirifempty; Name: "{app}"
