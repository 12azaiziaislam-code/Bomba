# Controls

This reference lists the controls that are implemented in the current tree. It is based on
`src/ui/mod.rs`, `src/ui/settings_panel.rs`, `src/ui/left_panel.rs`, `src/ui/space_panel.rs`,
`src/ui/map_screen.rs`, `src/ui/tech_tree.rs` and `src/ui/design_editor.rs`. If a gesture is not
listed here, it is not a documented game control rather than an intentionally hidden one.

## Main menu

| Input | Action | Notes |
| --- | --- | --- |
| `Enter` | Free Play | Starts a fresh, unguided world from the current seed and does not load saved brains. |
| `T` | Tutorial | Starts the guided tutorial on a fresh world. It opens at 1000× speed or the chosen starting speed, whichever is higher. |
| `C` | Continue | Loads the rolling `world.bin` checkpoint (or the learned checkpoint when no world exists). Only acts when a checkpoint, learning file or archive slot exists. |
| `L` | Save archive | Opens or closes the named-save archive. |
| `S` | Settings | Opens or closes the settings card. |
| `D` | Design editor | Opens or closes the pixel design editor. |
| `Esc` | Close | Closes settings or the save archive. |

`C` resumes `world.bin`, not a named archive slot. To load a named slot, open the archive with
`L` and use the slot's **LOAD** button.

## Tutorial card

The tutorial card is a floating window in the play screen. It can be moved, collapsed with its
title-bar control, or hidden with the top-bar `GUIDE` button. `GUIDE` appears only while a tutorial
run is active or its completion summary is available.

| Control | Effect |
| --- | --- |
| `GUIDE` | Show or hide the tutorial card. |
| **Restart** | Reset every objective and clear the saved `tutorial_done` flag. |
| **Skip tutorial** | Close the card and continue this world without guidance. The completion flag is not changed. |
| **Continue in Free Play** | Leave the completed tutorial summary. The world keeps running unchanged. |

The objectives are read-only checks over the live simulation. Selecting a citizen, opening `TECH`,
changing WARP and waiting for construction are the only actions that advance them; the card never
issues build or research orders itself.

## In-game global controls

| Input | Action | Notes |
| --- | --- | --- |
| `Space` | Pause / resume | The top-bar `PAUSE` / `RESUME` button does the same. |
| `F1` | Settings window | Display, accessibility and the keybinding sheet. |
| Left-drag | Pan | Works in the orbital, Earth, off-world and strategic-map views. |
| Mouse wheel | Zoom at the cursor | The top-bar `-` / `+` buttons zoom without moving the cursor anchor. |
| Left-click | Select / inspect | The selection rules differ by view; see below. |

No other global keyboard shortcut is implemented in the play screen. In particular, the `S` and
`L` labels on the in-game top bar are button captions for **save to a new archive slot** and
**save + return to the menu + open archive**, not global keyboard shortcuts.

## Selection

On the Earth surface, a click always updates the tile readout, then tries to select in this order:

1. Citizen (nearest within the pick radius).
2. Building (nearest building footprint within reach; also selects its village).
3. Village (the tile's owning tribe; opens the `SOCIETY` tab).
4. Animal (nearest within the pick radius).
5. Nothing: only the tile readout remains.

Citizen, building and animal selections open `CITIZEN`; a village opens `SOCIETY`. The selected
agent bypasses the render cap so it stays visible at low zoom.

On the orbital view, click a body to open its dossier. On an off-world surface, click a tile to read
its resource, hazard, habitability, temperature and ice data. On the strategic map, click a tile to
select it (and its owning tribe), click a settlement dot to fly to it, or double-click a tile to
open the Earth view at that location.

## Camera

### Left rail: CAMERA

| Button | Effect |
| --- | --- |
| **Smartest Citizen** | Centres and zooms on the highest-skill living citizen. |
| **Zoom Village** | Centres on the first (leading) village in the tribe list and selects it. |
| **Open Interior** | Targets the selected building, then the selected citizen, then the leading village at close range and opens the inspector's live interior view. |

The minimap in the left rail is clickable and draggable: clicking or dragging inside it moves the
Earth camera to that position. The caption reads **CLICK TO JUMP**.

### Zoom thresholds

The Earth view uses five presentation tiers: **Planet** (below 0.75 px/tile), **Region**
(0.75-3.0), **Settlement** (3.0-12.0), **Person** (12.0-48.0) and **Close-up** (48.0 and above).
Zooming the Earth view below 0.55 px/tile switches back to the orbital view. Zooming the orbital
view deeply into Earth switches to the Earth surface. A close-up never shows a building interior;
click a building to open its furnished plan in the inspector.

## Top bar

Left to right, the top bar contains:

- **GENESIS 2D** brand and a `SIM LIVE` / `SIM PAUSED` badge, plus an optional FPS badge.
- `SOUND` / `MUTED`.
- `PAUSE` / `RESUME`.
- `SETTINGS` (same window as `F1`).
- Save icon labelled `S`: save the running world to a new archive slot.
- Load icon labelled `L`: save, return to the menu and open the save archive.
- `MENU`: save the world and learning checkpoint, then return to the main menu.
- **VIEW** tabs: `SOLAR`, `EARTH`, `COLONIES`, `MAP`, `TECH`, `RESEARCH`.
- Zoom `-` / `+` buttons.
- `SURFACES` dropdown: every non-Earth body with a generated surface.
- `LAYERS` dropdown: map overlay (`Biomes`, `Temperature`, `Biomass`) and visible layers
  (`Villages & buildings`, `Remnants & massacre sites`, `Speech & vision`, `2.5D relief`,
  `Day / night cycle`).
- **WARP** presets: `1x`, `10x`, `50x`, `250x`, `1000x`, `5000x`, `25000x`.

The `COLONIES` tab opens the space and colony management screen. `RESEARCH` opens the in-game
headless lab panel. `SURFACES` is the fastest way to return to a colony surface.

### Warp values

| Button | Simulated days per real second |
| --- | --- |
| `1x` | 0.2 |
| `10x` | 2 |
| `50x` | 10 |
| `250x` | 50 |
| `1000x` | 200 |
| `5000x` | 1,000 |
| `25000x` | 5,000 |

The selected value is a target. CPU pressure reduces the effective rate, and climate advances at
most one simulated day per rendered advance.

## Left rail

The rail is headed **SYSTEM TELEMETRY**. Its status strip shows era, GPU state, research-lab state
and population health. The collapsible sections are:

| Section | Contents |
| --- | --- |
| `OVERVIEW` | Population, biomass, infection, faction and history charts. |
| `WORLD` | Weather, hazards, agriculture and world readouts. |
| `CAMERA` | The three camera shortcuts and the minimap. |
| `LAYERS` | Layer and overlay toggles. |
| `PERFORMANCE` | FPS, substeps, step times, LOD/chunk readout, population ceilings and `GPU TELEMETRY`. |
| `DEVELOPER` | Sandbox hazards, spawn buttons, **New Earth Seed (1280x640)** and debug tools. |

Sandbox actions in `DEVELOPER` include **Volcano**, **Meteor**, **Blizzard**, **Drought**,
**Outbreak** and **Rain Storm**. **+100 Humans** and **+600 Wildlife** add population.
**New Earth Seed (1280x640)** replaces the simulation with a random seed.

The population sliders are **Humans** (200-3,500) and **Wildlife** (1,000-14,000). The
**Nursery (prevent extinction)** switch respawns a founding population if citizens die out.

## Inspector tabs

The right panel is the **SCIENTIFIC INSPECTOR**. It has eight tabs:

| Tab | What it shows |
| --- | --- |
| `CITIZEN` | Selected building, citizen, animal and tile. Citizen dossiers include needs, personality, goals, skills, health, family and biography; the **Vital Signs** card reports live food/hunger and is the source of the tutorial's food/water step. Building dossiers include construction, stockpiles, rooms and occupants; the tile card includes biome, temperature, ore, elevation, moisture, biomass and 2.5D relief. |
| `LEXICON` | Proto-language size, invented versus learned sounds, silent lexicons, grammar evidence and the legacy 16-syllable dictionary. |
| `SOCIETY` | Village list, era, government, policy, leader/approval, taxes, election timer, stocks, technologies, buildings, agriculture, media, libraries/books, public events, covert networks, diplomacy, war and language statistics. |
| `TECH` | The selected/leading village's 22-node technology DAG, current research, missing requirements and research targeting. |
| `SPACE` | Launch count, colonies, off-world population, ships in transit, the space chronicle and the **COLONIES** action panel. |
| `EVENTS` | World event and civilisation logs. |
| `CHRONICLE` | Narrative history and chronicle entries. |
| `SYSTEMS` | Economy, institutions/law, conflict/diplomacy, health, media and espionage system screens. |

Clicking a building opens its live interior plan in the inspector: authoritative rooms, furniture and the citizens currently inside, with movement and covert agents shown. The map keeps the finished exterior shell at every zoom.
Clicking the map with nothing selected leaves the tile readout visible below the dossier.

## Space and colony actions

Open the space screen with the top-bar **COLONIES** tab or the inspector's `SPACE` tab.

### Research priority

The **Launch Research Priority** card lists the launch-chain technologies with `COMPLETE`,
`PRIORITY`, `AVAILABLE` or `LOCKED` state. **Prioritise** only steers the existing technology DAG;
it never grants a technology.

### Shipyard

The **Shipyard** card provides:

- Ship-class selection (`ShipClass::ALL`) with a role description and module-slot count.
- Module toggles for the selected class, up to the class slot limit.
- Live mass, delta-v, crew/cargo, build/upkeep and recovery readouts.
- **Save blueprint** to store a design.
- Blueprint list with **Build** for each design. Construction pays the full module cost up front;
  only a finished hull can launch.

### Missions and colonies

Select a body in **Solar Bodies**. The selected-body card shows the travel window, crew, packages,
landing site and arrival risk, followed by:

- **Plan mission**: opens the mission plan for that body.
- **Found colony**, **Launch built hull** or **Reinforce colony**: the label depends on whether a
  hull design is selected and whether the village already has an active colony there.
- Readiness line (`LAUNCH READY` or `LAUNCH BLOCKED - <first blocker>`) and explicit blockers.

The **Colonies** card lists population/domes, stock, supply horizon, fuel/parts days, next
resupply, mining yield (for mining outposts) and terraforming stage/progress. Actions are
**Send supplies** (or **Reopen with supplies**) and **Abandon**.

Terraforming is not a button: it progresses automatically from working colonies on a terraformable
body, consuming volatile stock and fuel power, and is gated by the previous stage.

## Strategic map

Top-bar `MAP` opens the full-planet atlas.

| Input | Action |
| --- | --- |
| Left-drag | Pan. |
| Mouse wheel | Zoom around the cursor. |
| Click a settlement dot | Select the settlement and fly to its Earth position. |
| Click another tile | Select the tile and its owning tribe. |
| Double-click a tile | Open the Earth view at that tile. |
| **OPEN ON EARTH** | Fly to the selected settlement or tile. |

Layer toggles: `Biomes`, `Rivers & Lakes`, `Roads & Bridges`, `Settlements`, `State Borders`,
`Ore Deposits`, `Hazards & Weather`, `Charted Chunks`.

## Technology tree

Top-bar `TECH` opens the institutional DAG.

| Input | Action |
| --- | --- |
| Left- or middle-drag | Pan. |
| Mouse wheel | Pan vertically or horizontally (the scroll delta is added to the pan). |
| `Ctrl` + wheel | Zoom. |
| Click an available node | Set the selected village's research target. |

Buttons include **Reset View**, **Auto Research**, **Set as Research Target** and **Clear Research
Target**. A target only steers research; prerequisites and institutions still gate completion.

## Research lab

Top-bar `RESEARCH` opens the in-game headless lab. The dashboard runs five small deterministic
experiments off the UI thread (evolution, signaling, culture, tools and open-ended probes). The
visible controls are experiment-card selection, **Export visible CSV** and **Retry experiments**.
The panel also reports the GPU route and adapter. Experiment runs do not mutate the live world.

## Design editor

Open the editor from the main menu with `D`.

| Input | Action |
| --- | --- |
| `B` | Pencil. |
| `E` | Eraser. |
| `G` | Fill. |
| `I` | Picker. |
| `M` | Toggle horizontal mirror. |
| `Ctrl+Z` | Undo. |
| `Ctrl+Y` or `Ctrl+Shift+Z` | Redo. |
| `Esc` | Close the editor. |
| Mouse wheel | Zoom the canvas. |

## Saving, loading and quitting

| Action | How |
| --- | --- |
| Autosave learned state | Automatic every 60 seconds. The top bar shows an `AUTOSAVE` countdown. |
| Save the rolling world | `MENU`, the top-bar save button, or a normal application exit. |
| Save a named slot | Top-bar save icon (`S`) creates a new archive slot; the archive can also overwrite an existing slot. |
| Load a named slot | Main menu `L` to open the archive, then **LOAD** on a slot. |
| Continue the rolling save | Main menu `C`. |
| Return to the menu | `MENU` (saves world and learning first). |

The save files live in `%APPDATA%\Genesis2D\` on Windows, with named slots under `saves\`. See the
README's save section for the version and migration details.
