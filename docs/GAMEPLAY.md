# Gameplay guide

Genesis 2D is an observation sandbox. You do not command units or issue build orders. You choose a
seed, set a population ceiling and a warp speed, then watch a neural civilisation find its own way
from stone tools to orbit. Your tools are inspection, time control, map layers and a small set of
sandbox interventions.

This guide describes the current UI and rules at version `1.0.0`.

## Starting a world

The main menu offers these starting actions:

| Input | Action | Notes |
| --- | --- | --- |
| `Enter` | Free Play | Starts a fresh, unguided world from the current seed and does not load saved brains. |
| `T` | Tutorial | Starts a guided world from the current seed at 1000× speed or your chosen speed, whichever is higher. |
| `C` | Continue | Loads `world.bin` if it exists. |
| `L` | Save archive | Opens the named-save archive. |
| `S` | Settings | Edits the seed, population cap, starting speed and default layers. |
| `Esc` | Close settings | Returns to the menu actions. |

The settings panel writes `settings.ini` immediately. The seed field determines the planet, the
asteroid field, wildlife placement and all procedural off-world surfaces. The population cap sets
`max_beings`; wildlife has its own ceiling and can be changed in-game. The starting speed is the
same multiplier grid used by the WARP controls.

A new world begins with roughly 380 neural citizens, about 2,200 herbivores and 520 predators, plus
birds and fish. Predators are initially abundant; civilisation, habitat loss and hunting gradually
push them back. The **Nursery (Prevent Extinction)** option in the left rail respawns a founding
population if citizens die out completely. It is enabled by default and can be switched off for a
harsher world.

### Guided tutorial

The **Tutorial** menu entry starts the same simulation as free play but opens a compact tutorial
card that walks through six ordered objectives:

1. Select a living citizen and keep the `CITIZEN` tab open. The needs card must be visible.
2. Read the citizen's carried food, hunger and the distance to the nearest real water tile.
3. Wait for an operational `Hut`, `House` or `Estate` in the citizen's village.
4. Complete a first technology node in the `TECH` DAG.
5. Wait for an operational `Farm Plot` (it requires Agriculture and delivered materials).
6. Keep a village with at least 10 residents, positive food stock and a finished home for 10
   simulated days.

Each step advances only when its predicate is true in the live simulation. Clicking **Restart** or
**Skip tutorial** cannot complete an objective, and the tutorial never builds, researches, feeds or
moves anything for the player. The objective card shows the exact current values (for example
`Hut 1 operational`, `Fire 42%`, `24 / 10 residents · food 1622`) and the next action. Use the
top-bar **GUIDE** button or the window collapse control to hide it; it never permanently covers the
inspector or telemetry rail.

Only the final completion flag is saved, in `settings.ini` as `tutorial_done = true`. Intermediate
progress is re-derived from the live world, so a loaded or free-play world never inherits tutorial
progress. **Restart** clears the flag; **Skip tutorial** leaves it unchanged.

## The screen

### Top bar

Left to right:

- **GENESIS 2D** brand and a live **SIM LIVE / SIM PAUSED** badge.
- **PAUSE / RESUME** (`Space`) and **MENU**. MENU saves the world and learning checkpoint, then
  returns to the main menu. In a tutorial run, **GUIDE** shows or hides the objective card.
- **TIME**: year, day within the year and total simulation ticks.
- **VIEW**: `SOLAR`, `EARTH`, `COLONIES`, `MAP`, `TECH`, `RESEARCH`, plus the `SURFACES` dropdown.
- **LAYERS**: colour overlay and visible simulation layers.
- **WARP**: simulation-speed presets.

`SOLAR` is the orbital view. `EARTH` is the 1280 x 640 home surface. `SURFACES` lists every
non-Earth body with a landable surface; selecting one opens its 320 x 160 tile map. These
procedural surfaces come from the world seed and can be inspected before any colony or spacecraft
exists.

### Status bar

The bottom bar shows the current view, the mouse/keyboard hint and the seed. The FPS badge is
colour-coded (green at 45+ FPS, amber at 25-44, red below 25).

### Left telemetry rail

The left panel is the world dashboard and sandbox console. It includes:

- live FPS, substeps, fauna/AI step time, population, generation, biomass, infection and faction
  counters;
- history charts for population, biomass and other telemetry;
- weather and hazard logs;
- **Rain Storm**, **Drought**, **Volcano**, **Meteor**, **Blizzard** and **Outbreak** buttons;
- **Smartest Citizen**, **Zoom Village** and **Open Interior** camera shortcuts;
- a live LOD line showing the current zoom tier, resident/available chunks and estimated memory;
- **+100 Humans** and **+600 Wildlife** spawn controls;
- population-ceiling sliders for humans and wildlife;
- layer toggles and overlay buttons;
- the leading tribe's technology progress and next research target;
- **New Earth Seed**, which regenerates the planet with a random seed.

Sandbox disasters are real simulation events. They damage terrain, biomass, buildings and citizens,
and they alter the subsequent history rather than playing a cosmetic animation.

## Camera and views

The viewport uses the same interaction in every mode:

| Input | Action |
| --- | --- |
| Left-drag | Pan |
| Mouse wheel | Zoom toward the cursor |
| Left-click | Select a citizen, animal, building, village or tile |
| `Space` | Pause/resume |
| `F1` | Open/close display, accessibility and keybinding settings |

See [`CONTROLS.md`](CONTROLS.md) for the full, source-verified control reference.

### Orbital view

The solar view draws the star, planets, moons, rings and orbit paths. Zooming in reveals moon
orbits and finer body detail. Earth, Mercury, Mars, Io, Europa and the rocky moons use the
uploaded `Planets` pixel-art worlds; the 60-frame `Moon` rotation drives the animated moons.
Every planet now has a 24-frame spherical rotation sheet, including authored banded Venus,
Jupiter and Saturn. The old axial-tilt line that cut across the disc was removed, and Saturn's
rings use multiple thin bands with a Cassini-like gap. Asteroids are real cratered rocks, and the
uploaded black-hole concept sits in the far background as scenery. Click a body to open its dossier: class, orbit radius and period,
gravity, mean temperature, atmosphere, habitability, mass, radius and semi-major axis. For Earth and
any surveyed body, the dossier offers a button to enter its surface. The right panel can lock the
camera to Earth or reset the orbital view.

### Earth surface

The Earth view streams terrain and draws villages, buildings, citizens, animals, speech/vision
markers and 2.5D relief. At low zoom, individual agents collapse into settlement markers. Zooming
in moves through **Planet**, **Region**, **Settlement**, **Person** and **Close-up** tiers:

- **Planet**: the whole home region, terrain and aggregate settlement markers.
- **Region**: terrain, roads, rivers, villages and building clusters.
- **Settlement**: individual buildings, fields, herds and simplified citizens.
- **Person**: full pixel-art sprites, outfits, speech and vision cues.
- **Close-up**: the finished exterior shell. Click a building to open its live, furnished interior in the inspector panel; the map itself never cuts the roof away.

The left rail's LOD line reports the active tier and how many of the 64 chunk slots are resident.

Once a tribe reaches the Engineering era with at least 20 citizens, its
completed urban buildings begin using modern facades from the uploaded
`galletcity` city sheet; at Computing/Aerospace with 50+ citizens, glass towers
appear. The change is a renderer skin: footprints, occupancy, power and saves
are unchanged. The SOCIETY tab also shows the city sheet as a design reference
for modern tribes.

### Authored ground tiles

At settlement/close zoom the baked terrain (2 x 2 texels per tile) is covered
by the authored 32 x 32 biome tiles from the bulk terrain pack
(`assets/ground/biome_atlas.png`, derived from
`assets/ai/bulk/terrain/biome/`). One batched mesh draws the clean grass,
forest, savanna, desert, tundra and mountain interiors; roads, shorelines,
buildings, rivers and weather stay on top of it. The old per-tile grass-blade
carpet was reduced to a light scatter so the ground reads as texture rather than
noise.

### FreeEnvironment nature

The uploaded `FreeEnvironment/FreePack.png` is used as a real biome atlas. Its
pines, snow pines, teal/green pines and dead trees are depth-sorted trees in
taiga, forest, grassland, savanna and tundra; cacti populate deserts. Agave,
desert grass, flowering cactus, grey rocks, ice rocks and three coral colours
are deterministic ground/water props. Tree canopies sway with the existing wind
pass. Markets, farms and barns show the authored apple, carrot, grape, corn and
tomato art in their inspector card.

The shipped `FreePack.png` contains only this environment atlas: it has no
animal or path frames. Wildlife therefore stays on the simulation's existing
animated species art, and trails/roads stay on the terrain-derived road system
instead of pasting a static path image over the map.

### Off-world surfaces

A landable planet or moon opens a separate surface map with its own camera and visible resource and
hazard data. Click a tile to read its primary/secondary resource, richness, hazard, habitability,
temperature and ice. The right panel reports the number of colonies, biodomes/structures, visible
astronauts and the body's terraforming percentage. `SURFACES` is the fastest way back to a colony.

## Reading the map

### Overlays

`LAYERS` switches the map colouring between:

- **Biomes** — the eleven biome classes.
- **Temperature** — current tile temperature.
- **Biomass** — vegetation density.

The same menu toggles villages/buildings, speech and vision, 2.5D relief and the day/night cycle.
The day/night shadow automatically dims at high warp so it does not obscure the map. The left rail
also exposes the layer toggles and a nursery switch.

### Tile inspector

With nothing else selected, clicking the Earth map reads the tile:

- biome, river and road flags;
- temperature and ore;
- elevation, moisture and biomass;
- 2.5D height/relief class and the south/east neighbour classes.

This is the fastest way to understand why a village chose a site, why a field is failing, or where
ore is concentrated.

## Inspector tabs

The right-hand **SCIENTIFIC INSPECTOR** has eight tabs: `CITIZEN`, `LEXICON`, `SOCIETY`, `TECH`,
`SPACE`, `EVENTS`, `CHRONICLE` and `SYSTEMS`.

### CITIZEN

The selection priority is citizen, then building, then village, then animal. A click always updates
the selected tile, which is shown below the dossier.

A citizen dossier covers identity, age, generation, personality, needs, energy, health, skills,
role, goals, relationships, biography and, where relevant, neural and language details. The **Vital
Signs** card is the live source of the tutorial's food/water reading: it shows carried food, hunger,
health, safety and morale. An animal dossier covers species, diet, age, energy, state, nearby
threats/prey and its ecological role. A building dossier covers kind, construction progress,
delivered materials, stockpile, rooms, a live furnished interior plan and whether it is operational.

Click a building to open its live interior plan in the inspector: rooms, furniture and the citizens
currently inside are visible, with their real activity. The map keeps the exterior closed.

### LEXICON

Two language systems are reported:

1. **Invented proto-language** — how many citizens currently hold a spoken sound, how many
   associations exist in total, how many were invented versus learned by hearing, and how many
   citizens still have a silent lexicon. Each citizen grounds sound sequences against its own
   energy, food, predator, social, hazard, kin, technology and sickness state. Nearby listeners
   compare heard sounds with their own situation, which is how shared vocabulary emerges.
2. **Legacy 16-syllable tracker** — total utterances, global consensus, established words and a
   table of word, meaning, purity and use count. This tracker remains useful as a coarse measure of
   diplomatic vocabulary convergence.

### SOCIETY

The most information-dense tab. It lists every village with culture, population, era and launchpad
status. Selecting one shows:

- era, founding year, population, government and active policy;
- leader id, approval, tax rate and days until the next election;
- food, materials, wood, ore and goods stocks;
- homes and tools;
- completed institutional technologies, the current research target, progress and missing
  requirements;
- building counts (farms, barns, clinics, academies, workshops, markets, labs, launchpad);
- a derived district summary (Civic, Residential, Market, Industry, Farm) with the real building
  count and mean quality of each district;
- agriculture: fields, mean soil quality, harvests and livestock head count;
- media stack, trust, censorship, dominant medium and public mood;
- libraries, volumes, shelves, books, readability and knowledge-loss counters;
- current public events, covert networks and the last election result;
- diplomacy: trust, war/truce status and war count per neighbour;
- aggregate speech, war, truce, gift, teaching, will, raid and negotiation statistics;
- a dialect sample (food, water, war, peace, will);
- recent social log lines.

This tab is the primary place to diagnose why a village is stagnating: the missing research
requirement is printed directly, for example "needs 1 lab/university" or "needs 40% literacy".

### SPACE

Shows total launches, colony count, off-world population, ships in transit with destination,
progress and crew, all colonies with body/status/population/supplies, and the space chronicle. The
same screen is available from the top-bar `COLONIES` tab and includes the shipyard, body browser,
travel plans, launch actions, supply actions and terraforming readouts. If nothing has launched, it
explains the gate: complete the Rocketry/Aerospace chain and build an operational launchpad.

### EVENTS

The world event log, including civilisation, hazard, weather, political and space events. Use it to
reconstruct why a war started, when a library burned, or which tribe first reached an era.

### TECH, CHRONICLE and SYSTEMS

`TECH` exposes the 22-node institutional DAG and research targeting. `CHRONICLE` is the narrative
history view. `SYSTEMS` holds the economy, institutions/law, conflict/diplomacy, health, media and
espionage system screens.

## Time and speed

The WARP buttons map to these targets:

| Button | Simulated days per real second |
| --- | --- |
| `1x` | 0.2 |
| `10x` | 2 |
| `50x` | 10 |
| `250x` | 50 |
| `1000x` | 200 |
| `5000x` | 1,000 |
| `25000x` | 5,000 |

A simulated year is 365.25 days. At `25000x` the nominal rate is 5,000 simulated days per real
second, so a year is a fraction of a second if the machine can keep up; in practice the CPU-pressure
valve reduces throughput substantially. The engine may simulate less than the selected target when a
frame is expensive. Three things bound the work:

1. Real frame time is clamped to 0.05 s before multiplying by the speed.
2. A frame is split into at most 14 agent substeps (6 under CPU pressure), each at most about
   0.45 simulated days.
3. Climate advances at most one simulated day per rendered advance, so at extreme warp the climate
   lags the calendar. This is intentional and most visible in weather and wildfire timing.

For detailed observation, run at `1x`-`50x`; for long-run civilisation and space history, use
`1000x`-`25000x` and return to normal speed when a village becomes interesting.

## Progression

### Settlement formation

Humanoids gather into groups. Once a group reaches **eight or more members**, it can settle as a
village with a name, colour and culture style derived from the local biome. Villages build homes,
farms, clinics, workshops and the rest of their infrastructure autonomously, subject to material
delivery, terrain, technology and prerequisite gates.

Each settlement derives a district plan from its hearth, avenue axis, terrain and era. Civic
institutions gather around the plaza, markets line the central avenue, homes take the quiet
residential streets, workshops and labs sit in an outer downwind industrial wedge, and farms prefer
fertile, flat outskirts away from industry. New buildings score sites against that plan, while
existing buildings are never moved. The plan is recalculated from the world and is not stored in a
save.

Culture styles are **Timberland**, **Sunstone**, **Verdant** and **Highland**. They influence
appearance and some preferences; they are not fixed factions.

### Eras

Eras are not a linear "research bar". A tribe's era is derived from completed institutional
technology plus the institutions that actually exist:

| Era | Name | Typical gate |
| --- | --- | --- |
| 0 | Stone & Fire | Fire, tools, shelter. |
| 1 | Agriculture | Deliberate cultivation and stored harvests. |
| 2 | Medicine | Herbal medicine and clinics. |
| 3 | Metallurgy | Masonry, smelting and real workshops. |
| 4 | Academies | Formal schooling, writing, mathematics and durable records. |
| 5 | Engineering | Physics, chemistry, engineering and industrial workshops. |
| 6 | Computing | Electricity, computing and advanced laboratories. |
| 7 | Aerospace | Rocketry and an operational aerospace programme. |

An era can regress if the supporting institutions and physical knowledge disappear. A tribe that
loses its libraries, schools and last living memory of a technology can fall back.

### Technology DAG

There are 22 nodes. A node needs its prerequisites, a minimum era, research points, materials,
literacy, institutions and sometimes a minimum industrial score. Costs are research points; the
materials column in `src/sim/tech.rs` is a separate treasury cost.

| # | Technology | Prerequisites | Era gate | Cost |
| --- | --- | --- | --- | --- |
| 1 | Fire | — | Stone & Fire | 15 |
| 2 | Flint Tools | — | Stone & Fire | 15 |
| 3 | Shelter Craft | Flint Tools | Stone & Fire | 20 |
| 4 | Agriculture | Fire, Flint Tools | Stone & Fire | 40 |
| 5 | Herbal Medicine | Fire | Stone & Fire | 30 |
| 6 | Masonry | Agriculture | Agriculture | 55 |
| 7 | Formal Schooling | Agriculture | Agriculture | 60 |
| 8 | Writing | Formal Schooling, Masonry | Agriculture | 90 |
| 9 | Mathematics | Writing | Agriculture | 110 |
| 10 | Metallurgy | Masonry, Fire | Agriculture | 140 |
| 11 | Universities & Laboratories | Writing, Mathematics, Masonry | Academies | 180 |
| 12 | Physics | Mathematics, Universities & Laboratories | Academies | 220 |
| 13 | Chemistry | Physics, Metallurgy | Metallurgy | 240 |
| 14 | Engineering | Physics, Mathematics, Metallurgy | Metallurgy | 260 |
| 15 | Electricity | Engineering, Physics | Engineering | 320 |
| 16 | Computing | Electricity, Mathematics, Universities & Laboratories | Engineering | 420 |
| 17 | Fuel Industry | Chemistry, Engineering | Engineering | 360 |
| 18 | Engine Industry | Engineering, Metallurgy | Engineering | 340 |
| 19 | Airframe Industry | Engineering, Metallurgy | Engineering | 340 |
| 20 | Launch Infrastructure | Engineering, Electricity, Airframe Industry | Engineering | 480 |
| 21 | Rocketry | Writing, Mathematics, Physics, Chemistry, Metallurgy, Engineering, Electricity, Computing, Universities & Laboratories, Fuel Industry, Engine Industry, Airframe Industry, Launch Infrastructure | Computing | 900 |
| 22 | Aerospace | Rocketry, Computing, Launch Infrastructure | Computing | 1,200 |

The institutional requirements matter as much as the DAG. For example, Writing needs a school;
Metallurgy needs a workshop and industry; Physics needs a lab/university; Computing needs schools,
two labs/universities and a strong industrial base; Rocketry needs a launchpad, schools, labs,
workshops and fuel/engine/airframe industries; Aerospace needs the same plus Rocketry and Launch
Infrastructure.

Caravans and teachers can spread knowledge and add capped research progress. Books and espionage can
transfer discoveries between peoples, but none of these paths can mark a node complete without the
real institutions and industrial base.

### Government and politics

Governments climb a ladder:

| Tier | Key requirements |
| --- | --- |
| Tribal Council | Default. |
| Chiefdom | 24 population, 1 month food surplus, Writing, laws 0.20, legitimacy 0.35, infrastructure 2, 2 buildings. |
| Kingdom | 60 population, 2 months surplus, Writing, laws 0.32, legitimacy 0.45, infrastructure 9, 4 buildings. |
| Empire | 140 population, 3 months surplus, Writing, laws 0.40, legitimacy 0.50, infrastructure 20, 8 buildings, roads. |
| Republic | 110 population, 2.5 months surplus, Writing + Engineering, laws 0.46, legitimacy 0.55, infrastructure 16, a school. |
| Technocracy | 170 population, 3.5 months surplus, Writing + Electricity + Computing, laws 0.46, legitimacy 0.50, infrastructure 28, two schools, a lab and science capacity. |

Requirements are checked from a profile rebuilt from the real village every tick. A government
that fails its requirements for long enough can lose a tier. Elections occur periodically (about
every 140 days while the timer is running); approval depends on hunger, sickness, policy and
events. Institutions can also install emergency rule, dictatorship or a revolutionary regime, and
coups are possible.

### Economy, agriculture and infrastructure

Villages trade through caravans and markets, hold food/wood/ore/goods stocks, and consume materials
for construction. Fields have crops, growth stages, soil nutrients, moisture and pests; herds
produce milk, meat, wool, eggs and hides; barns store grain that can spoil. Roads, water, sewer,
power and telecom networks are physical graphs: a broken or unmaintained link reduces service
immediately rather than acting as a global unlock. Streets, frontage, era paving and the derived
power grid are described in detail in [CITIES.md](CITIES.md).

### Knowledge, media and espionage

Books are physical objects written in a tribe's current sound language. Language drift makes old
books harder to read, so scholars must copy, decipher or translate them. Fire, raids and decay
destroy copies. Media stacks (print, radio, telephone, television, internet) spread stories locally;
there is no global opinion switch. Espionage agents emerge from real citizens with the right skills
and opportunities; they can steal books or copy techniques, and a caught agent can cause a
diplomatic incident or war.

### War

Wars are not scheduled. A tribe declares war when its `WarPressure` score crosses the threshold;
pressure is built from resource scarcity, fear, political ambition, retaliation, alliances, relative
power, trust, treaties and deterrence. Wars bring battles, raids, occupied strategic sites,
reparations, refugees, economic damage and famine pressure. Ceasefires, non-aggression pacts and
alliances are possible.

Nuclear weapons require a late industrial and scientific base (Chemistry, Rocketry, Computing, labs
and an arms industry). Their use causes mass casualties, persistent fallout and a global nuclear
winter penalty. They are not a normal mid-game tool.

## Spaceflight prerequisites

A launch succeeds only when every one of these is true:

1. **Technology**: Rocketry, Aerospace and Launch Infrastructure are all complete.
2. **Institutions**: at least one operational launchpad, at least one university/lab and at least
   two workshops exist in the launching tribe.
3. **Launchpad**: `Tribe::launch_ready` requires an operational launchpad in addition to the
   technology check.
4. **Destination**: the target is not Earth or the Sun, is landable, and has at least one surveyed
   landing site.
5. **Crew**: the tribe has enough members for the planned crew.
6. **Fuel**: enough `goods` stock to pay the travel plan's fuel units.
7. **Life support**: enough `food` stock to pay the supply units.
8. **Equipment**: enough uncommitted materials to pay the equipment units for the colony.

The inspector's orbital body dossier prints the travel plan (duration, launch mass, fuel, supplies,
equipment, risk) and a launch assessment with explicit blockers. The space programme is still
simulation-driven, but the `COLONIES` / `SPACE` screen also exposes the player-facing actions:
**Plan mission**, **Found colony**, **Launch built hull** or **Reinforce colony** when a ready hull
and a valid plan exist. Automatic launches still occur when a tribe passes every check.

Mission kinds are **Lunar Outpost**, **Mars Colony**, **Belt Mining Rig**, **Orbital Habitat**,
**Surface Expedition** and **Supply Run**. Colonies begin as outposts and progress through growing,
stable, starving or abandoned states. Supplies, equipment, industry and biodomes determine whether
a colony survives; terraforming raises habitability over time.

## Saving, loading and resets

- `world.bin` — full dynamic world. Saved on **MENU** and on normal exit. **Continue** loads it.
- `learning.bin` — learned brains, policies and vocabularies. Saved every 60 seconds, on **MENU**
  and on exit. It is applied to matching living citizens on a new simulation.
- `settings.ini` — menu settings.

On Windows the directory is `%APPDATA%\Genesis2D\`. On Linux/macOS it falls back to
`$HOME/.local/share/genesis2d/`, then to the working directory. See the README for the full
versioning and compatibility notes.

**New Earth Seed** in the left rail replaces the entire simulation with a new seeded world and
reloads `learning.bin` if it exists. Any learning accumulated since the last 60-second save is
lost. To start completely fresh without the saved learning checkpoint, use **New World** from the
menu instead.

## Practical tips

- Start at `1x`-`50x` and watch a village form. Use **Zoom Village** and **Smartest Citizen** to
  find a subject, then switch to `CITIZEN` for context.
- If the population collapses, check food, disease, predators and the nursery before blaming the
  technology tree. The SOCIETY tab's stocks and agriculture lines identify most bottlenecks.
- If research stalls, read the "Next:" line in SOCIETY. It names the missing school, lab, workshop,
  literacy, materials or industrial base.
- Use `1000x`-`25000x` for centuries of history, then drop back to `50x` when a war, election or
  first launch appears in EVENTS.
- Build a library and schools early. Without physical books and living teachers, a bad fire or a
  lost generation can erase an era.
- Do not expect space in the first hour at normal speed. The full chain is deliberately long;
  `25000x` exists so you can reach it without leaving the application running overnight.
