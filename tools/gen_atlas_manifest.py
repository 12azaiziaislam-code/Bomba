#!/usr/bin/env python3
"""Generate design/atlas_manifest.json, the inventory behind the 5000+ asset plan.

The manifest is mechanical: it enumerates every art slot implied by the real
atlas layout constants and enums in `src/ui/pixel_sprites.rs`,
`src/ui/outfit_variants.rs`, `src/sim/civilization.rs`, `src/sim/planet.rs`,
`src/sim/fauna.rs` and friends.  It never touches game code.

Run from anywhere:

    python tools/gen_atlas_manifest.py

Outputs (relative to the repository root):

    design/atlas_manifest.json
    design/atlas_manifest.schema.json

Validation performed here:
  * every required field is present and typed
  * ids are unique
  * indices fit their sheet and never overlap (except explicit aliases)
  * the known packed-sheet usage matches the Rust budget constants
  * the expected axis products match the documented counts
  * the JSON round-trips through json.loads
  * total slots >= 5000

Exit code is non-zero on any validation failure.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DESIGN = ROOT / "design"
JSON_OUT = DESIGN / "atlas_manifest.json"
SCHEMA_OUT = DESIGN / "atlas_manifest.schema.json"

CATEGORIES = [
    "character",
    "tool",
    "hat",
    "animal",
    "building",
    "construction",
    "ruin",
    "fire",
    "terrain",
    "road",
    "bridge",
    "ui",
    "space",
    "effect",
]
STATUSES = ["exists", "procedural", "missing"]

# ---------------------------------------------------------------------------
# Real enum values mirrored from the Rust source.  Keep these in sync with the
# `*_ALL` lists.  The expected_used assertions below make drift loud.
# ---------------------------------------------------------------------------

# Outfit art has four visual era tiers; the eight TechEra variants fold into
# them through `era_visual_tier`.
ERA_TIERS = [
    ("stone_and_fire", "TechEra::StoneAndFire"),
    ("agriculture", "TechEra::Agriculture | TechEra::Medicine"),
    ("metallurgy", "TechEra::Metallurgy | TechEra::WritingAndSchools"),
    ("engineering", "TechEra::Engineering | TechEra::Computing | TechEra::Aerospace"),
]
CULTURES = ["timberland", "sunstone", "verdant", "highland"]  # CultureStyle
ROLES = ["forager", "builder", "scholar", "healer"]  # CitizenRole
WEALTH = ["humble", "comfortable", "wealthy"]  # WealthTier

MATERIALS = [
    "hide",
    "wattle",
    "thatch",
    "timber",
    "stone",
    "brick",
    "concrete",
    "steel_glass",
]  # BuildingMaterial

# The eleven distinct finished-building art kinds.  BuildingKind::Barn shares
# FarmPlot's frame (`building_kind_index(Barn) == 4`).
BUILDING_KINDS = [
    ("hearth", 0, "BuildingKind::Hearth"),
    ("hut", 1, "BuildingKind::Hut"),
    ("house", 2, "BuildingKind::House"),
    ("estate", 3, "BuildingKind::Estate"),
    ("farm_plot", 4, "BuildingKind::FarmPlot (also BuildingKind::Barn)"),
    ("clinic", 5, "BuildingKind::Clinic"),
    ("academy", 6, "BuildingKind::Academy"),
    ("workshop", 7, "BuildingKind::Workshop"),
    ("lab", 8, "BuildingKind::Lab"),
    ("launchpad", 9, "BuildingKind::Launchpad"),
    ("market", 10, "BuildingKind::Market"),
]

# Construction art keeps all twelve kinds distinct, including Barn.
CONSTRUCTION_KINDS = [
    ("hearth", 0),
    ("hut", 1),
    ("house", 2),
    ("estate", 3),
    ("farm_plot", 4),
    ("barn", 5),
    ("clinic", 6),
    ("academy", 7),
    ("workshop", 8),
    ("lab", 9),
    ("market", 10),
    ("launchpad", 11),
]

CONSTRUCTION_FAMILIES = ["wood", "masonry", "steel"]  # ConstructionFamily
STAGES = ["plot", "foundation", "frame", "walls", "roof"]  # BuildingStage (ART_STAGES=5)

RUIN_TONES = ["warm", "cool"]  # Timberland/Sunstone vs Verdant/Highland
RUIN_CAUSES = ["abandoned", "fire", "war", "plague"]  # RuinCause
RUIN_DECAYS = [0, 1, 2]

BUILDING_OVERLAYS = [
    "scaffold_low",
    "scaffold_mid",
    "scaffold_high",
    "crane",
    "damage_cracks",
    "damage_roof",
    "damage_soot",
    "rubble",
    "snow_cap",
    "dust_film",
    "moss",
    "flowers",
]  # BuildingOverlay

REMNANTS = [
    "grave_single",
    "grave_row",
    "mass_grave",
    "grave_marker_wood",
    "grave_marker_stone",
    "corpse_shrouded",
    "bones",
    "bundle_pack",
    "sack_pile",
    "tipped_cart",
    "dropped_tools",
    "plague_totem",
    "plague_banner",
]  # RemnantSprite

SPECIES = [
    "deer",
    "bison",
    "boar",
    "wolf",
    "bear",
    "eagle",
    "fish",
    "hare",
    "elk",
    "fox",
    "cougar",
    "vulture",
    "seal",
    "crab",
]  # Species::ALL

LIVESTOCK = ["cattle", "sheep", "goat", "pig", "chicken"]  # LivestockKind

GROUND_DETAILS = [
    "tree_snow_oak",
    "tree_snow_pine",
    "tree_snow_palm",
    "flowers_red",
    "flowers_blue",
    "flowers_yellow",
    "flowers_white",
    "grass_tuft_a",
    "grass_tuft_b",
    "grass_dry",
    "grass_lush",
    "rock_small",
    "rock_mossy",
    "reeds",
    "lily_pad",
    "cactus",
    "desert_shrub",
    "mushroom_red",
    "mushroom_brown",
    "wheat",
    "corn",
    "pumpkin",
    "berry_bush",
]  # GroundDetail::ALL (23)

BIOMES = [
    "deep_ocean",
    "shallow_water",
    "beach",
    "desert",
    "savanna",
    "grassland",
    "forest",
    "taiga",
    "tundra",
    "mountain",
    "snow_peak",
]  # Biome
HEIGHT_CLASSES = [
    "deep_water",
    "shallow_water",
    "beach",
    "lowland",
    "hill",
    "plateau",
    "peak",
]  # HeightClass
RELIEF_CLASSES = ["valley", "plain", "slope", "plateau", "cliff"]  # ReliefClass
SIDE_KINDS = ["slope", "cliff", "shoreline"]  # SideKind::is_visible
WALL_DIRS = ["south", "east"]  # WallDir

ROAD_SURFACES = ["trail", "dirt", "cart", "paved", "asphalt", "railway"]  # RoadSurface
BRIDGE_KINDS = ["ford", "log_bridge", "stone_bridge", "steel_bridge"]  # CrossingKind
BRIDGE_SPANS = ["short", "medium", "long"]
BRIDGE_AXES = ["ns", "ew"]

SEASONS = ["spring", "summer", "autumn", "winter"]  # outfit_variants::Season
CLIMATES = ["desert", "temperate", "cold", "tropical"]  # ClimateBand
AGE_STAGES = ["child", "adult", "elder"]  # AgeStage
DISASTER_OVERLAYS = ["soot_ash", "flood_mud", "fire_scorch", "snowstorm_gear"]

VIEW_MODES = ["solar_system", "earth_surface", "body_surface", "tech_tree"]
INSPECTOR_TABS = ["entity", "language", "civilization", "tech", "space", "events", "chronicle"]
MENU_ICONS = ["new_world", "continue", "save_slots", "settings", "exit"]
EMOTES = ["alert", "discovery", "love", "build", "sick", "harvest", "trade", "study"]
ITEM_CLASSES = ["food", "raw_material", "manufactured", "capital"]
GOODS = ["food", "wood", "ore", "goods", "tools"]
UI_BUILDINGS = [
    "hearth",
    "hut",
    "house",
    "estate",
    "farm_plot",
    "barn",
    "clinic",
    "academy",
    "workshop",
    "lab",
    "market",
    "launchpad",
]
RESOURCES = [
    "iron",
    "silicates",
    "water_ice",
    "carbon",
    "rare_metals",
    "helium3",
    "hydrogen",
    "sulfur",
    "organics",
    "uranium",
]  # planetary_map::ResourceKind
HUD_ICONS = [
    "play",
    "pause",
    "speed_1",
    "speed_2",
    "speed_3",
    "zoom_in",
    "zoom_out",
    "map",
    "save",
    "load",
]  # no pixel sprites yet

OFFWORLD_KINDS = ["moon", "mars", "mercury", "venus", "europa", "titan", "io"]
TERRAFORM_STAGES = ["barren", "outpost", "hydrosphere", "biosphere"]
OFFWORLD_BUILDINGS = ["landing_pad", "biodome", "terra_tower", "research_lab"]
COLONY_KINDS = ["surface", "aerostat", "mining_outpost"]
MISSION_KINDS = [
    "moon_outpost",
    "mars_colony",
    "asteroid_mine",
    "gas_giant_station",
    "body_outpost",
    "supply_run",
]
SURFACE_OVERLAYS = ["terrain", "resources", "hazards", "habitability"]
BODY_KINDS = ["star", "terrestrial", "gas_giant", "moon", "asteroid_belt"]

# The eighteen authored `src/ui/space_icons.rs::SpaceIcon` cells, in atlas order.
SPACE_ICON_CELLS = {
    "space/building/landing_pad": ("LandingPad", 0),
    "space/building/biodome": ("Biodome", 1),
    "space/building/terra_tower": ("TerraTower", 2),
    "space/building/research_lab": ("ResearchLab", 3),
    "space/colony/surface": ("ColonySurface", 4),
    "space/colony/aerostat": ("ColonyAerostat", 5),
    "space/colony/mining_outpost": ("ColonyMining", 6),
    "space/mission/moon_outpost": ("MissionMoonOutpost", 7),
    "space/mission/mars_colony": ("MissionMarsColony", 8),
    "space/mission/asteroid_mine": ("MissionAsteroidMine", 9),
    "space/mission/gas_giant_station": ("MissionGasGiantStation", 10),
    "space/mission/body_outpost": ("MissionBodyOutpost", 11),
    "space/mission/supply_run": ("MissionSupplyRun", 12),
    "space/body/star": ("BodyStar", 13),
    "space/body/terrestrial": ("BodyTerrestrial", 14),
    "space/body/gas_giant": ("BodyGasGiant", 15),
    "space/body/moon": ("BodyMoon", 16),
    "space/body/asteroid_belt": ("BodyAsteroidBelt", 17),
}


WEATHER_EPISODES = ["drought", "storm"]
DISASTER_KINDS = ["volcano", "drought", "blizzard", "meteor"]
SELECTION_TARGETS = ["citizen", "animal", "building", "ruin"]

# Hat style slots currently baked into the humanoid sheet.  `humanoid_hat`
# maps (era, role, wealth) onto these style indices.
HAT_STYLES = [
    ("hard_hat", 0),
    ("builder_cap", 1),
    ("forager_hood", 2),
    ("scholar_cap", 3),
    ("healer_coif", 4),
    ("physician_cap", 5),
    ("herb_wreath", 6),
    ("wealthy_wide_brim", 7),
    ("hide_hood", 8),
    ("fur_trapper_hood", 9),
    ("scholar_mortarboard", 10),
    ("laurel_circlet", 11),
    ("stone_brow_band", 12),
    ("reed_leaf_band", 13),
    ("feather_tally_band", 14),
]

# ---------------------------------------------------------------------------
# Sheet registry.  cell = [w, h]; capacity = cols * rows.  `expected_used` is
# the slot count the Rust layout should occupy after generation.
# ---------------------------------------------------------------------------

SHEETS = {
    "humanoid_parts": {
        "cell": [20, 24],
        "cols": 64,
        "rows": 16,
        "status": "exists",
        "texture": "packed_humanoid_parts",
        "expected_used": 966,
        "note": (
            "Body/outfit 0..768 (192 outfits x 4 walk frames), heads 768..788, "
            "hair 788..800, tools 800..928, hats 928..943, age/garment/disaster 943..966."
        ),
    },
    "humanoid_views": {
        "cell": [20, 24],
        "cols": 64,
        "rows": 51,
        "status": "exists",
        "texture": "packed_humanoid_views",
        "expected_used": 3250,
        "note": (
            "Back bodies 0..768 (192 outfits x 4 walk frames), side bodies 768..1536, "
            "8 authored front poses x 192 outfits 1536..3072, back heads 3072..3077, "
            "side heads 3077..3097, back hair 3097..3109, side hair 3109..3121, "
            "side tools 3121..3249, shared carry crate 3249."
        ),
    },
    "building_variants": {
        "cell": [32, 32],
        "cols": 32,
        "rows": 36,
        "status": "exists",
        "texture": "packed_building_variants",
        "expected_used": 1068,
        "note": "11 art kinds x 8 materials x 4 cultures x 3 wealth = 1056, plus 12 overlays.",
    },
    "construction_stages": {
        "cell": [32, 32],
        "cols": 48,
        "rows": 46,
        "status": "exists",
        "texture": "packed_construction_stages",
        "expected_used": 2160,
        "note": "5 art stages x 12 kinds x 3 structural families x 4 cultures x 3 wealth.",
    },
    "ground_details": {
        "cell": [16, 20],
        "cols": 16,
        "rows": 4,
        "status": "exists",
        "texture": "packed_ground_details",
        "expected_used": 23,
        "note": "23 ground/vegetation decals, including three snow-capped tree frames.",
    },
    "fire": {
        "cell": [24, 32],
        "cols": 8,
        "rows": 6,
        "status": "exists",
        "texture": "packed_fire",
        "expected_used": 48,
        "note": "8 small flame + 8 large flame + 6 crown + 6 ground + 6 embers + 6 smoke + 4 ember bed + 4 char.",
    },
    "remnants": {
        "cell": [32, 32],
        "cols": 32,
        "rows": 67,
        "status": "exists",
        "texture": "packed_remnants",
        "expected_used": 2125,
        "note": "2112 ruin frames followed by 13 standalone aftermath props.",
    },
    "wildlife": {
        "cell": [18, 16],
        "cols": 14,
        "rows": 4,
        "status": "exists",
        "texture": "packed_wildlife_gait",
        "expected_used": 56,
        "note": "Packed 14 x 4 gait sheet: 14 species x 4 frames; cell = species_index * 4 + frame.",
    },
    "livestock": {
        "cell": [20, 16],
        "cols": 8,
        "rows": 5,
        "status": "exists",
        "texture": "packed_livestock",
        "expected_used": 40,
        "note": "Packed 5 livestock kinds x 2 ages x 4 walk frames; cell = kind_index * 8 + age * 4 + frame.",
    },
    "vehicles": {
        "cell": [20, 16],
        "cols": 8,
        "rows": 2,
        "status": "unpacked",
        "texture": "caravan_* / hauler_*",
        "expected_used": 10,
        "note": "Caravan 2 frames plus porter/travois/pack-animal/truck haulers (4 x 2).",
    },
    "emotes": {
        "cell": [10, 10],
        "cols": 8,
        "rows": 1,
        "status": "unpacked",
        "texture": "em_*",
        "expected_used": 8,
        "note": "Eight ReactionEmote textures; individual 10x10 textures today.",
    },
    "celestial": {
        "cell": [48, 48],
        "cols": 4,
        "rows": 3,
        "status": "unpacked",
        "texture": "planet_px_* / mars_terra_px",
        "expected_used": 9,
        "note": "Eight 48x48 planet sprites plus the Mars terraforming overlay.",
    },
    "rockets": {
        "cell": [16, 24],
        "cols": 2,
        "rows": 1,
        "status": "unpacked",
        "texture": "rocket_liftoff / rocket_space",
        "expected_used": 2,
        "note": "Earth liftoff rocket and interplanetary space ship.",
    },
    "character_expansion": {
        "cell": [20, 24],
        "cols": 32,
        "rows": 16,
        "status": "planned",
        "texture": "character_expansion",
        "expected_used": 0,
        "note": "Reserved capacity; the Stone & Fire role bands now pack into humanoid_parts.",
    },
    "terrain_tiles": {
        "cell": [32, 32],
        "cols": 16,
        "rows": 16,
        "status": "planned",
        "texture": "terrain_tiles",
        "expected_used": 29,
        "note": "11 biome tops + 7 height classes + 5 relief classes + 6 visible side walls.",
    },
    "roads_planned": {
        "cell": [32, 32],
        "cols": 8,
        "rows": 16,
        "status": "planned",
        "texture": "roads_planned",
        "expected_used": 96,
        "note": "Six RoadSurface classes x sixteen 4-bit autotile masks.",
    },
    "bridges_planned": {
        "cell": [32, 48],
        "cols": 8,
        "rows": 8,
        "status": "planned",
        "texture": "bridges_planned",
        "expected_used": 24,
        "note": "Ford/log/stone/steel x short/medium/long spans x NS/EW orientation.",
    },
    "ui_icons_planned": {
        "cell": [16, 16],
        "cols": 16,
        "rows": 8,
        "status": "planned",
        "texture": "ui_icons_planned",
        "expected_used": 65,
        "note": "View, inspector, menu, emote, item, goods, building, resource and HUD glyph slots.",
    },
    "offworld_surfaces": {
        "cell": [64, 64],
        "cols": 8,
        "rows": 8,
        "status": "planned",
        "texture": "offworld_surfaces",
        "expected_used": 32,
        "note": "Seven OffworldKind surfaces x four TerraformStage looks, plus four SurfaceOverlay maps.",
    },
    "offworld_buildings": {
        "cell": [32, 32],
        "cols": 8,
        "rows": 4,
        "status": "planned",
        "texture": "offworld_buildings",
        "expected_used": 18,
        "note": "4 OffworldBldKind + 3 ColonyKind + 6 MissionKind + 5 BodyKind icons.",
    },
    "weather_effects": {
        "cell": [64, 64],
        "cols": 8,
        "rows": 8,
        "status": "planned",
        "texture": "weather_effects",
        "expected_used": 22,
        "note": "2 weather episodes x 3 intensities + 4 disasters x 3 phases + 4 selection rings.",
    },
}


def snake(name: str) -> str:
    return name.lower().replace(" ", "_").replace("&", "and").replace("-", "_")


class Manifest:
    def __init__(self) -> None:
        self.entries: list[dict] = []
        self.ids: set[str] = set()
        self.next_index: dict[str, int] = {}

    # -- allocation ---------------------------------------------------------
    def alloc(self, sheet: str, frames: int = 1) -> int:
        index = self.next_index.get(sheet, 0)
        self.next_index[sheet] = index + frames
        return index

    # -- entry construction -------------------------------------------------
    def add(
        self,
        *,
        entry_id: str,
        category: str,
        size: tuple[int, int],
        frames: int,
        sheet: str,
        atlas_index: int,
        status: str,
        source: str,
        notes: str,
        alias_of: str | None = None,
    ) -> None:
        item = {
            "id": entry_id,
            "category": category,
            "size": [int(size[0]), int(size[1])],
            "frames": int(frames),
            "sheet": sheet,
            "atlas_index": int(atlas_index),
            "status": status,
            "source": source,
            "notes": notes,
        }
        if alias_of is not None:
            item["alias_of"] = alias_of
        self.entries.append(item)

    def planned(
        self,
        *,
        entry_id: str,
        category: str,
        size: tuple[int, int],
        frames: int,
        sheet: str,
        status: str,
        source: str,
        notes: str,
    ) -> None:
        self.add(
            entry_id=entry_id,
            category=category,
            size=size,
            frames=frames,
            sheet=sheet,
            atlas_index=self.alloc(sheet, frames),
            status=status,
            source=source,
            notes=notes,
        )


# ---------------------------------------------------------------------------
# Character / tool / hat inventory
# ---------------------------------------------------------------------------

HUMAN_WALK_FRAMES = 4
HUMAN_BODY_FRAMES = 4 * 4 * 4 * 3 * HUMAN_WALK_FRAMES  # 768
HUMAN_HEAD_BASE = HUMAN_BODY_FRAMES  # 768
HUMAN_HEAD_FRAMES = 5 * 4  # 20 runtime cells
HUMAN_HAIR_BASE = HUMAN_HEAD_BASE + HUMAN_HEAD_FRAMES  # 788
HUMAN_HAIR_FRAMES = 12
HUMAN_TOOL_BASE = HUMAN_HAIR_BASE + HUMAN_HAIR_FRAMES  # 800
HUMAN_TOOL_FRAMES = 4 * 4 * 2 * HUMAN_WALK_FRAMES  # 128
HUMAN_HAT_BASE = HUMAN_TOOL_BASE + HUMAN_TOOL_FRAMES  # 928
HUMAN_HAT_FRAMES = 15
HUMAN_AGE_BASE = HUMAN_HAT_BASE + HUMAN_HAT_FRAMES  # 940
HUMAN_GARMENT_BASE = HUMAN_AGE_BASE + 3  # 943
HUMAN_DISASTER_BASE = HUMAN_GARMENT_BASE + 16  # 959
HUMAN_SHEET_FRAMES = HUMAN_DISASTER_BASE + 4  # 966

# Authored view/pose sheet (separate from the legacy 64 x 16 front walk sheet).
HUMAN_VIEW_BACK_BASE = 0
HUMAN_VIEW_BACK_FRAMES = 4 * 4 * 4 * 3 * HUMAN_WALK_FRAMES  # 768
HUMAN_VIEW_SIDE_BASE = HUMAN_VIEW_BACK_BASE + HUMAN_VIEW_BACK_FRAMES  # 768
HUMAN_VIEW_SIDE_FRAMES = HUMAN_VIEW_BACK_FRAMES  # 768
HUMAN_VIEW_POSE_BASE = HUMAN_VIEW_SIDE_BASE + HUMAN_VIEW_SIDE_FRAMES  # 1536
HUMAN_FRONT_POSES = 8
HUMAN_VIEW_POSE_FRAMES = 4 * 4 * 4 * 3 * HUMAN_FRONT_POSES  # 1536
HUMAN_VIEW_BACK_HEAD_BASE = HUMAN_VIEW_POSE_BASE + HUMAN_VIEW_POSE_FRAMES  # 3072
HUMAN_VIEW_BACK_HEAD_FRAMES = 5
HUMAN_VIEW_SIDE_HEAD_BASE = HUMAN_VIEW_BACK_HEAD_BASE + HUMAN_VIEW_BACK_HEAD_FRAMES  # 3077
HUMAN_VIEW_SIDE_HEAD_FRAMES = 20
HUMAN_VIEW_BACK_HAIR_BASE = HUMAN_VIEW_SIDE_HEAD_BASE + HUMAN_VIEW_SIDE_HEAD_FRAMES  # 3097
HUMAN_VIEW_BACK_HAIR_FRAMES = 12
HUMAN_VIEW_SIDE_HAIR_BASE = HUMAN_VIEW_BACK_HAIR_BASE + HUMAN_VIEW_BACK_HAIR_FRAMES  # 3109
HUMAN_VIEW_SIDE_HAIR_FRAMES = 12
HUMAN_VIEW_SIDE_TOOL_BASE = HUMAN_VIEW_SIDE_HAIR_BASE + HUMAN_VIEW_SIDE_HAIR_FRAMES  # 3121
HUMAN_VIEW_SIDE_TOOL_FRAMES = 4 * 4 * 2 * HUMAN_WALK_FRAMES  # 128
HUMAN_VIEW_CARRY_PROP = HUMAN_VIEW_SIDE_TOOL_BASE + HUMAN_VIEW_SIDE_TOOL_FRAMES  # 3249
HUMAN_VIEW_USED_FRAMES = HUMAN_VIEW_CARRY_PROP + 1  # 3250


def body_frame_index(tier: int, culture: int, role: int, wealth: int) -> int:
    return (((tier * 4 + culture) * 4 + role) * 3 + wealth) * HUMAN_WALK_FRAMES


def tool_frame_index(tier: int, role: int) -> int:
    """Mirror `humanoid_tool_index` for the carried state and frame 0."""
    return ((tier * 4 + role) * 2 + 1) * HUMAN_WALK_FRAMES


def add_characters(m: Manifest) -> None:
    # 192 outfits, four walk frames each.
    for tier, (era_slug, era_note) in enumerate(ERA_TIERS):
        for culture in CULTURES:
            for role in ROLES:
                for wealth in WEALTH:
                    idx = body_frame_index(
                        tier, CULTURES.index(culture), ROLES.index(role), WEALTH.index(wealth)
                    )
                    m.add(
                        entry_id=f"character/outfit/{era_slug}/{culture}/{role}/{wealth}",
                        category="character",
                        size=(16, 22),
                        frames=HUMAN_WALK_FRAMES,
                        sheet="humanoid_parts",
                        atlas_index=idx,
                        status="exists",
                        source="src/ui/pixel_sprites.rs::humanoid_body",
                        notes=(
                            f"era_tier={tier} ({era_note}); walk frames 0..3; "
                            "outfit_index=" + str(idx // HUMAN_WALK_FRAMES)
                        ),
                    )

    # 12 heads = 4 face shapes x 3 facial-hair levels.  The runtime block has
    # five shapes x four beard levels (20 cells); these designs address the
    # first three beard levels of shapes 0..3.
    facial_hair = ["clean", "moustache", "full_beard"]
    for face in range(4):
        for fh_i, fh in enumerate(facial_hair):
            style = face * 4 + fh_i
            m.add(
                entry_id=f"character/head/face_{face}/{fh}",
                category="character",
                size=(16, 22),
                frames=1,
                sheet="humanoid_parts",
                atlas_index=HUMAN_HEAD_BASE + style,
                status="exists",
                source="src/ui/pixel_sprites.rs::humanoid_head",
                notes=f"style={style}; grayscale, multiply-tinted by genome skin tone",
            )

    # 8 hair styles.
    hair_styles = [
        "short",
        "long",
        "braids",
        "bun",
        "mohawk",
        "fringe",
        "curly",
        "ponytail",
    ]
    for i, name in enumerate(hair_styles):
        m.add(
            entry_id=f"character/hair/style_{i}_{name}",
            category="character",
            size=(16, 22),
            frames=1,
            sheet="humanoid_parts",
            atlas_index=HUMAN_HAIR_BASE + i,
            status="exists",
            source="src/ui/pixel_sprites.rs::humanoid_hair",
            notes=f"style={i}; grayscale, tinted by hair colour and greyed with age",
        )

    # 23 outfit overlays: 3 age + 16 climate x season garments + 4 disasters.
    for i, stage in enumerate(AGE_STAGES):
        m.add(
            entry_id=f"character/overlay/age/{stage}",
            category="character",
            size=(16, 22),
            frames=1,
            sheet="humanoid_parts",
            atlas_index=HUMAN_AGE_BASE + i,
            status="exists",
            source="src/ui/pixel_sprites.rs::humanoid_age",
            notes=(
                f"AgeStage::{stage.capitalize()}; height_scale="
                + {"child": "0.78", "adult": "1.0", "elder": "0.94"}[stage]
            ),
        )
    for season_i, season in enumerate(SEASONS):
        for climate_i, climate in enumerate(CLIMATES):
            idx = HUMAN_GARMENT_BASE + season_i * 4 + climate_i
            m.add(
                entry_id=f"character/overlay/garment/{season}_{climate}",
                category="character",
                size=(16, 22),
                frames=1,
                sheet="humanoid_parts",
                atlas_index=idx,
                status="exists",
                source="src/ui/pixel_sprites.rs::humanoid_garment",
                notes=f"Season::{season.capitalize()} x ClimateBand::{climate.capitalize()}; season-major slot",
            )
    for i, overlay in enumerate(DISASTER_OVERLAYS):
        m.add(
            entry_id=f"character/overlay/disaster/{overlay}",
            category="character",
            size=(16, 22),
            frames=1,
            sheet="humanoid_parts",
            atlas_index=HUMAN_DISASTER_BASE + i,
            status="exists",
            source="src/ui/pixel_sprites.rs::humanoid_disaster",
            notes=f"DisasterOverlay::{overlay}; Clean deliberately draws no layer",
        )


def add_views(m: Manifest) -> None:
    """Authored north/side bodies, the front pose set and the view head/hair.

    All nine blocks are disjoint ranges inside `humanoid_views`, so the
    manifest's overlap validator and the runtime sheet audit agree.
    """
    blocks = [
        (
            "character/view/back_body",
            HUMAN_VIEW_BACK_FRAMES,
            HUMAN_VIEW_BACK_BASE,
            "192 outfits x 4 back walk frames; authored back panel, not a front tint",
        ),
        (
            "character/view/side_body",
            HUMAN_VIEW_SIDE_FRAMES,
            HUMAN_VIEW_SIDE_BASE,
            "192 outfits x 4 east profile walk frames; west flips inside the cell",
        ),
        (
            "character/view/front_pose",
            HUMAN_VIEW_POSE_FRAMES,
            HUMAN_VIEW_POSE_BASE,
            "8 authored poses x 192 outfits: idle x2, carry x2, work up/down, cradle, slump",
        ),
        (
            "character/view/back_head",
            HUMAN_VIEW_BACK_HEAD_FRAMES,
            HUMAN_VIEW_BACK_HEAD_BASE,
            "5 back skulls; no eyes, nose or mouth",
        ),
        (
            "character/view/side_head",
            HUMAN_VIEW_SIDE_HEAD_FRAMES,
            HUMAN_VIEW_SIDE_HEAD_BASE,
            "5 profile skulls x 4 beard levels; one eye, nose and ear",
        ),
        (
            "character/view/back_hair",
            HUMAN_VIEW_BACK_HAIR_FRAMES,
            HUMAN_VIEW_BACK_HAIR_BASE,
            "12 back hair styles",
        ),
        (
            "character/view/side_hair",
            HUMAN_VIEW_SIDE_HAIR_FRAMES,
            HUMAN_VIEW_SIDE_HAIR_BASE,
            "12 profile hair styles",
        ),
        (
            "character/view/side_tool",
            HUMAN_VIEW_SIDE_TOOL_FRAMES,
            HUMAN_VIEW_SIDE_TOOL_BASE,
            "4 tiers x 4 roles x 2 tool states x 4 frames, drawn in the near profile hand",
        ),
        (
            "character/view/carry_prop",
            1,
            HUMAN_VIEW_CARRY_PROP,
            "shared wooden crate for profile carry poses",
        ),
    ]
    for entry_id, frames, atlas_index, notes in blocks:
        m.add(
            entry_id=entry_id,
            category="character",
            size=(16, 22),
            frames=frames,
            sheet="humanoid_views",
            atlas_index=atlas_index,
            status="exists",
            source="src/ui/pixel_sprites.rs::humanoid_views",
            notes=notes,
        )


def add_tools(m: Manifest) -> None:
    # 4 era tiers x 4 roles = 16 tool sets, each with 2 carried states x 4 walk
    # frames.  Design entries address the carried state, matching
    # `humanoid_tool_slot(era, role, true)`; the unused-weapon half of each
    # 8-cell pair is runtime-only.
    for tier, (era_slug, _) in enumerate(ERA_TIERS):
        for role_i, role in enumerate(ROLES):
            idx = HUMAN_TOOL_BASE + tool_frame_index(tier, role_i)
            m.add(
                entry_id=f"tool/{era_slug}/{role}",
                category="tool",
                size=(16, 22),
                frames=HUMAN_WALK_FRAMES,
                sheet="humanoid_parts",
                atlas_index=idx,
                status="exists",
                source="src/ui/pixel_sprites.rs::humanoid_tool",
                notes="carried state x 4 walk frames; tier=" + str(tier),
            )

    # Trade vehicles that are not carts.
    for i, name in enumerate(["caravan"]):
        m.add(
            entry_id=f"tool/vehicle/{name}",
            category="tool",
            size=(20, 16),
            frames=2,
            sheet="vehicles",
            atlas_index=i * 2,
            status="procedural",
            source="src/ui/pixel_sprites.rs::make_caravan_sprite",
            notes="Trade caravan wagon; two walk frames; individual texture today",
        )
    for i, name in enumerate(["porter", "travois", "pack_animal", "truck"]):
        m.add(
            entry_id=f"tool/vehicle/{name}",
            category="tool",
            size=(20, 16),
            frames=2,
            sheet="vehicles",
            atlas_index=2 + i * 2,
            status="procedural",
            source="src/ui/pixel_sprites.rs::make_hauler_sprite",
            notes=f"HaulStage::{name}; two walk frames; individual texture today",
        )


def hat_style_for(tier: int, role: str) -> int | None:
    """Mirror `humanoid_hat_index` for a comfortable-wealth citizen."""
    if role == "builder":
        if tier >= 3:
            return 0
        if tier >= 1:
            return 1
        return 12
    if role == "forager":
        if tier >= 3:
            return 7
        if tier >= 2:
            return 2
        if tier >= 1:
            return 2
        return 13
    if role == "scholar":
        if tier >= 3:
            return 10
        if tier >= 2:
            return 3
        if tier >= 1:
            return 11
        return 14
    if role == "healer":
        if tier >= 3:
            return 5
        if tier >= 2:
            return 4
        return 6
    raise ValueError(role)


def add_hats(m: Manifest) -> None:
    # Eight real style slots in the humanoid sheet.
    for name, style in HAT_STYLES:
        note = f"Humanoid hat style={style}; shared by several era/role mappings"
        if style in (8, 9):
            note += "; authored alternate not selected by the current population map"
        m.add(
            entry_id=f"hat/style_{style}_{name}",
            category="hat",
            size=(16, 22),
            frames=1,
            sheet="humanoid_parts",
            atlas_index=HUMAN_HAT_BASE + style,
            status="exists",
            source="src/ui/pixel_sprites.rs::humanoid_hat",
            notes=note,
        )

    # Per-era/per-role entries.  Existing combinations alias a shared style
    # slot; stone-age combinations without headwear become planned slots.
    for tier, (era_slug, _) in enumerate(ERA_TIERS):
        for role in ROLES:
            style = hat_style_for(tier, role)
            if style is None:
                m.planned(
                    entry_id=f"hat/{era_slug}/{role}",
                    category="hat",
                    size=(16, 22),
                    frames=1,
                    sheet="character_expansion",
                    status="missing",
                    source="src/ui/pixel_sprites.rs::humanoid_hat",
                    notes="No current style (stone-age bare head); planned dedicated silhouette",
                )
            else:
                m.add(
                    entry_id=f"hat/{era_slug}/{role}",
                    category="hat",
                    size=(16, 22),
                    frames=1,
                    sheet="humanoid_parts",
                    atlas_index=HUMAN_HAT_BASE + style,
                    status="exists",
                    source="src/ui/pixel_sprites.rs::humanoid_hat",
                    alias_of=f"hat/style_{style}_{HAT_STYLES[style][0]}",
                    notes=(
                        f"tier={tier}, role={role}; maps to shared style {style}."
                        + (
                            " Wealthy foragers use style 7."
                            if role == "forager" and tier == 2
                            else ""
                        )
                    ),
                )


# ---------------------------------------------------------------------------
# Animals
# ---------------------------------------------------------------------------


def add_animals(m: Manifest) -> None:
    for i, species in enumerate(SPECIES):
        m.add(
            entry_id=f"animal/{species}",
            category="animal",
            size=(18, 16),
            frames=4,
            sheet="wildlife",
            atlas_index=i * 4,
            status="procedural",
            source="src/ui/pixel_sprites.rs::wildlife_tex",
            notes=f"Species::{species}; 4-frame walk/flap gait; cell = species_index * 4",
        )
    for i, kind in enumerate(LIVESTOCK):
        m.add(
            entry_id=f"animal/livestock/{kind}",
            category="animal",
            size=(20, 16),
            frames=8,
            sheet="livestock",
            atlas_index=i * 8,
            status="procedural",
            source="src/ui/livestock_sprites.rs::make_livestock_sprite",
            notes=(
                f"LivestockKind::{kind.capitalize()}; adult + young x four walk frames; "
                "packed_livestock"
            ),
        )


# ---------------------------------------------------------------------------
# Buildings, construction, ruins
# ---------------------------------------------------------------------------


def building_frame_index(kind_idx: int, material: int, culture: int, wealth: int) -> int:
    return ((kind_idx * 8 + material) * 4 + culture) * 3 + wealth


def construction_frame_index(stage: int, kind_idx: int, family: int, culture: int, wealth: int) -> int:
    return (((stage * 12 + kind_idx) * 3 + family) * 4 + culture) * 3 + wealth


def ruin_frame_index(kind_idx: int, material: int, tone: int, cause: int, decay: int) -> int:
    return (((kind_idx * 8 + material) * 2 + tone) * 4 + cause) * 3 + decay


def add_buildings(m: Manifest) -> None:
    for kind, kind_idx, kind_note in BUILDING_KINDS:
        for mat_i, material in enumerate(MATERIALS):
            for cult_i, culture in enumerate(CULTURES):
                for wealth_i, wealth in enumerate(WEALTH):
                    idx = building_frame_index(kind_idx, mat_i, cult_i, wealth_i)
                    m.add(
                        entry_id=f"building/{kind}/{material}/{culture}/{wealth}",
                        category="building",
                        size=(32, 32),
                        frames=1,
                        sheet="building_variants",
                        atlas_index=idx,
                        status="exists",
                        source="src/ui/pixel_sprites.rs::building_variant_explicit",
                        notes=f"{kind_note}; material={material}; frame index {idx}",
                    )
    for i, overlay in enumerate(BUILDING_OVERLAYS):
        m.add(
            entry_id=f"building/overlay/{overlay}",
            category="building",
            size=(32, 32),
            frames=1,
            sheet="building_variants",
            atlas_index=1056 + i,
            status="exists",
            source="src/ui/pixel_sprites.rs::building_overlay",
            notes=f"BuildingOverlay::{overlay}; composited transparently over finished buildings",
        )


def add_construction(m: Manifest) -> None:
    for stage_i, stage in enumerate(STAGES):
        for kind, kind_idx in CONSTRUCTION_KINDS:
            for family_i, family in enumerate(CONSTRUCTION_FAMILIES):
                for cult_i, culture in enumerate(CULTURES):
                    for wealth_i, wealth in enumerate(WEALTH):
                        idx = construction_frame_index(
                            stage_i, kind_idx, family_i, cult_i, wealth_i
                        )
                        m.add(
                            entry_id=(
                                f"construction/{kind}/{family}/{culture}/{wealth}/{stage}"
                            ),
                            category="construction",
                            size=(32, 32),
                            frames=1,
                            sheet="construction_stages",
                            atlas_index=idx,
                            status="exists",
                            source="src/ui/pixel_sprites.rs::construction_frame",
                            notes=(
                                f"BuildingStage::{stage.capitalize()}; family={family}; "
                                "Complete borrows the finished building frame"
                            ),
                        )


def add_ruins(m: Manifest) -> None:
    for kind, kind_idx, kind_note in BUILDING_KINDS:
        for mat_i, material in enumerate(MATERIALS):
            for tone_i, tone in enumerate(RUIN_TONES):
                for cause_i, cause in enumerate(RUIN_CAUSES):
                    for decay in RUIN_DECAYS:
                        idx = ruin_frame_index(kind_idx, mat_i, tone_i, cause_i, decay)
                        m.add(
                            entry_id=(
                                f"ruin/{kind}/{material}/tone_{tone}/{cause}/decay_{decay}"
                            ),
                            category="ruin",
                            size=(32, 32),
                            frames=1,
                            sheet="remnants",
                            atlas_index=idx,
                            status="exists",
                            source="src/ui/pixel_sprites.rs::ruin_frame",
                            notes=(
                                f"{kind_note}; tone={tone}; RuinCause::{cause}; "
                                f"decay={decay} (0 standing, 2 foundation/rubble)"
                            ),
                        )
    for i, remnant in enumerate(REMNANTS):
        m.add(
            entry_id=f"ruin/remnant/{remnant}",
            category="ruin",
            size=(32, 32),
            frames=1,
            sheet="remnants",
            atlas_index=2112 + i,
            status="exists",
            source="src/ui/pixel_sprites.rs::remnant_frame",
            notes=f"RemnantSprite::{remnant}; standalone aftermath prop",
        )


# ---------------------------------------------------------------------------
# Fire
# ---------------------------------------------------------------------------

FIRE_LAYERS = [
    ("small_flame", 8, (16, 24), "flame_frame", "FlameSize::Small looping flame"),
    ("large_flame", 8, (24, 32), "flame_frame", "FlameSize::Large looping flame"),
    ("crown_fire", 6, (24, 32), "crown_fire_frame", "forest canopy alight"),
    ("ground_fire", 6, (24, 32), "ground_fire_frame", "low grass/scrub fire"),
    ("embers", 6, (8, 8), "ember_frame", "airborne spark particle"),
    ("smoke", 6, (16, 16), "smoke_frame", "grey-to-soot smoke puff"),
    ("ember_bed", 4, (16, 8), "ember_bed_frame", "glowing coals after burnout"),
    ("char_overlay", 4, (24, 24), "char_overlay", "burn-scar overlay from Planet::char"),
]


def add_fire(m: Manifest) -> None:
    base = 0
    for layer, count, size, source_fn, note in FIRE_LAYERS:
        for i in range(count):
            m.add(
                entry_id=f"fire/{layer}/{i:02d}",
                category="fire",
                size=size,
                frames=1,
                sheet="fire",
                atlas_index=base + i,
                status="exists",
                source=f"src/ui/pixel_sprites.rs::{source_fn}",
                notes=f"{note}; frame {i} of {count}",
            )
        base += count


# ---------------------------------------------------------------------------
# Terrain, roads, bridges
# ---------------------------------------------------------------------------


def add_terrain(m: Manifest) -> None:
    for i, detail in enumerate(GROUND_DETAILS):
        m.add(
            entry_id=f"terrain/detail/{detail}",
            category="terrain",
            size=(16, 20),
            frames=1,
            sheet="ground_details",
            atlas_index=i,
            status="exists",
            source="src/ui/pixel_sprites.rs::ground_detail",
            notes=f"GroundDetail::{detail}; ground-hugging decal",
        )
    planned_specs = [
        ("biome", BIOMES, "src/sim/planet.rs::classify_biome", "Biome"),
        ("height", HEIGHT_CLASSES, "src/sim/terrain_25d.rs::HeightClass", "HeightClass"),
        ("relief", RELIEF_CLASSES, "src/sim/terrain_25d.rs::ReliefClass", "ReliefClass"),
    ]
    for group, values, source, enum_name in planned_specs:
        for value in values:
            m.planned(
                entry_id=f"terrain/{group}/{value}",
                category="terrain",
                size=(32, 32),
                frames=1,
                sheet="terrain_tiles",
                status="procedural",
                source=source,
                notes=(
                    f"{enum_name}::{value}; currently painted as a procedural colour quad, "
                    "slot reserved for a hand-authored tile"
                ),
            )
    for side in SIDE_KINDS:
        for direction in WALL_DIRS:
            m.planned(
                entry_id=f"terrain/wall/{side}/{direction}",
                category="terrain",
                size=(32, 32),
                frames=1,
                sheet="terrain_tiles",
                status="procedural",
                source="src/ui/render_world.rs::draw_terrain_25d",
                notes=f"SideKind::{side} x WallDir::{direction}; 2.5D visible side wall",
            )


def add_roads_and_bridges(m: Manifest) -> None:
    for surface in ROAD_SURFACES:
        m.planned(
            entry_id=f"road/{surface}",
            category="road",
            size=(32, 32),
            frames=16,
            sheet="roads_planned",
            status="procedural",
            source="src/sim/planet.rs::RoadSurface",
            notes=(
                "16 four-bit autotile masks (N=1, E=2, S=4, W=8); "
                "current roads are painted into the terrain texture"
            ),
        )
    for kind in BRIDGE_KINDS:
        for span in BRIDGE_SPANS:
            for axis in BRIDGE_AXES:
                m.planned(
                    entry_id=f"bridge/{kind}/{span}/{axis}",
                    category="bridge",
                    size=(32, 48),
                    frames=1,
                    sheet="bridges_planned",
                    status="procedural",
                    source="src/ui/render_world.rs::draw_bridge_geometry",
                    notes=f"CrossingKind::{kind}; span={span}; axis={axis}; current art is vector geometry",
                )


# ---------------------------------------------------------------------------
# UI, space, effects
# ---------------------------------------------------------------------------


def add_ui(m: Manifest) -> None:
    groups = [
        ("view", VIEW_MODES),
        ("inspector", INSPECTOR_TABS),
        ("menu", MENU_ICONS),
        ("emote", EMOTES),
        ("item_class", ITEM_CLASSES),
        ("goods", GOODS),
        ("building", UI_BUILDINGS),
        ("resource", RESOURCES),
        ("hud", HUD_ICONS),
    ]
    for group, values in groups:
        for value in values:
            icon_id = f"ui/{group}/{value}"
            atlas_index = m.next_index.get("ui_icons_planned", 0)
            texture = icon_id.replace("/", "_")
            m.planned(
                entry_id=icon_id,
                category="ui",
                size=(16, 16),
                frames=1,
                sheet="ui_icons_planned",
                status="procedural",
                source="src/ui/icon_atlas.rs::render_icon",
                notes=(
                    f"icon_atlas {icon_id} (texture ui_icon_{texture}); family={group}; "
                    f"ui_icons_planned[{atlas_index}]; 16x16 procedural glyph"
                ),
            )


def add_space(m: Manifest) -> None:
    for i in range(8):
        m.add(
            entry_id=f"space/planet/planet_{i}",
            category="space",
            size=(48, 48),
            frames=1,
            sheet="celestial",
            atlas_index=i,
            status="procedural",
            source="src/ui/pixel_sprites.rs::make_planet_sprite",
            notes=f"48x48 celestial body sprite index {i}",
        )
    m.add(
        entry_id="space/overlay/mars_terra",
        category="space",
        size=(48, 48),
        frames=1,
        sheet="celestial",
        atlas_index=8,
        status="procedural",
        source="src/ui/pixel_sprites.rs::make_mars_terra_sprite",
        notes="Mars terraforming overlay; 48x48",
    )
    for i, name in enumerate(["earth_rocket", "space_ship"]):
        m.add(
            entry_id=f"space/rocket/{name}",
            category="space",
            size=(16, 24),
            frames=1,
            sheet="rockets",
            atlas_index=i,
            status="procedural",
            source="src/ui/pixel_sprites.rs::make_rocket_sprite",
            notes=f"16x24 rocket sprite ({name})",
        )
    for kind in OFFWORLD_KINDS:
        for stage in TERRAFORM_STAGES:
            m.planned(
                entry_id=f"space/offworld/{kind}/{stage}",
                category="space",
                size=(64, 64),
                frames=1,
                sheet="offworld_surfaces",
                status="procedural",
                source="src/sim/planet.rs::TerraformStage",
                notes=(
                    f"OffworldKind::{kind} x TerraformStage::{stage}; "
                    "currently shader-painted, slot reserved for a pixel surface"
                ),
            )
    def add_space_icon(entry_id: str, group: str) -> None:
        enum_name, cell = SPACE_ICON_CELLS[entry_id]
        m.planned(
            entry_id=entry_id,
            category="space",
            size=(20, 20),
            frames=1,
            sheet="offworld_buildings",
            status="procedural",
            source="src/ui/space_icons.rs::draw_icon",
            notes=(
                f"space_icons {enum_name} id {entry_id}; family={group}; "
                f"offworld_buildings[{cell}]; 20x20 cell"
            ),
        )

    for kind in OFFWORLD_BUILDINGS:
        add_space_icon(f"space/building/{kind}", "building")
    for kind in COLONY_KINDS:
        add_space_icon(f"space/colony/{kind}", "colony")
    for kind in MISSION_KINDS:
        add_space_icon(f"space/mission/{kind}", "mission")
    for overlay in SURFACE_OVERLAYS:
        m.planned(
            entry_id=f"space/surface_overlay/{overlay}",
            category="space",
            size=(64, 64),
            frames=1,
            sheet="offworld_surfaces",
            status="procedural",
            source="src/sim/planetary_map.rs::SurfaceOverlay",
            notes=f"SurfaceOverlay::{overlay}; procedural map overlay",
        )
    for kind in BODY_KINDS:
        add_space_icon(f"space/body/{kind}", "body")


def add_effects(m: Manifest) -> None:
    for i, emote in enumerate(EMOTES):
        m.add(
            entry_id=f"effect/emote/{emote}",
            category="effect",
            size=(10, 10),
            frames=1,
            sheet="emotes",
            atlas_index=i,
            status="procedural",
            source="src/ui/pixel_sprites.rs::emote_tex",
            notes=f"ReactionEmote::{emote}; 10x10 individual texture today",
        )
    for episode in WEATHER_EPISODES:
        for intensity in range(3):
            m.planned(
                entry_id=f"effect/weather/{episode}/intensity_{intensity}",
                category="effect",
                size=(64, 64),
                frames=1,
                sheet="weather_effects",
                status="procedural",
                source="src/sim/weather.rs::EpisodeKind",
                notes=f"EpisodeKind::{episode}; intensity tier {intensity}; currently a translucent overlay",
            )
    for disaster in DISASTER_KINDS:
        for phase in range(3):
            m.planned(
                entry_id=f"effect/disaster/{disaster}/phase_{phase}",
                category="effect",
                size=(64, 64),
                frames=1,
                sheet="weather_effects",
                status="procedural",
                source="src/sim/hazards.rs::DisasterKind",
                notes=f"DisasterKind::{disaster}; phase {phase}; currently a coloured radius",
            )
    for target in SELECTION_TARGETS:
        m.planned(
            entry_id=f"effect/selection/{target}",
            category="effect",
            size=(24, 24),
            frames=1,
            sheet="weather_effects",
            status="procedural",
            source="src/ui/render_world.rs::draw_ground_ring",
            notes=f"Selection/hover ring for {target}; drawn as a procedural ring today",
        )


# ---------------------------------------------------------------------------
# Validation and output
# ---------------------------------------------------------------------------


def build_manifest() -> Manifest:
    m = Manifest()
    add_characters(m)
    add_views(m)
    add_tools(m)
    add_hats(m)
    add_animals(m)
    add_buildings(m)
    add_construction(m)
    add_ruins(m)
    add_fire(m)
    add_terrain(m)
    add_roads_and_bridges(m)
    add_ui(m)
    add_space(m)
    add_effects(m)
    return m


def validate(m: Manifest) -> dict:
    errors: list[str] = []

    # Axis products, stated exactly as the design brief.
    checks = {
        "outfits": (sum(1 for e in m.entries if e["id"].startswith("character/outfit/")), 192),
        "heads": (sum(1 for e in m.entries if e["id"].startswith("character/head/")), 12),
        "hairs": (sum(1 for e in m.entries if e["id"].startswith("character/hair/")), 8),
        "character_overlays": (
            sum(1 for e in m.entries if e["id"].startswith("character/overlay/")),
            23,
        ),
        "buildings": (sum(1 for e in m.entries if e["id"].startswith("building/")), 1068),
        "construction": (
            sum(1 for e in m.entries if e["id"].startswith("construction/")),
            2160,
        ),
        "ruins": (sum(1 for e in m.entries if e["id"].startswith("ruin/")), 2125),
        "fire": (sum(1 for e in m.entries if e["id"].startswith("fire/")), 48),
        "animals": (sum(1 for e in m.entries if e["id"].startswith("animal/")), 19),
    }
    for label, (actual, expected) in checks.items():
        if actual != expected:
            errors.append(f"{label}: expected {expected}, generated {actual}")

    # Field validation + duplicate ids.
    by_id: dict[str, dict] = {}
    for e in m.entries:
        for key in (
            "id",
            "category",
            "size",
            "frames",
            "sheet",
            "atlas_index",
            "status",
            "source",
            "notes",
        ):
            if key not in e:
                errors.append(f"entry {e.get('id', '<no id>')} missing field {key}")
        if e.get("id") in by_id:
            errors.append(f"duplicate id: {e['id']}")
        by_id[e["id"]] = e
        if e.get("category") not in CATEGORIES:
            errors.append(f"{e['id']}: bad category {e.get('category')}")
        if e.get("status") not in STATUSES:
            errors.append(f"{e['id']}: bad status {e.get('status')}")
        size = e.get("size")
        if (
            not isinstance(size, list)
            or len(size) != 2
            or not all(isinstance(v, int) and v > 0 for v in size)
        ):
            errors.append(f"{e['id']}: bad size {size}")
        if not isinstance(e.get("frames"), int) or e.get("frames", 0) < 1:
            errors.append(f"{e['id']}: bad frames {e.get('frames')}")
        if not isinstance(e.get("atlas_index"), int) or e.get("atlas_index", -1) < 0:
            errors.append(f"{e['id']}: bad atlas_index {e.get('atlas_index')}")
        if e.get("sheet") not in SHEETS:
            errors.append(f"{e['id']}: unknown sheet {e.get('sheet')}")

    # Alias + slot validation.
    aligned: dict[tuple[str, int], str] = {}
    for e in m.entries:
        sheet = e["sheet"]
        if sheet not in SHEETS:
            continue
        capacity = SHEETS[sheet]["cols"] * SHEETS[sheet]["rows"]
        if e["atlas_index"] + e["frames"] > capacity:
            errors.append(
                f"{e['id']}: {e['atlas_index']}+{e['frames']} exceeds {sheet} capacity {capacity}"
            )
        alias = e.get("alias_of")
        if alias:
            target = by_id.get(alias)
            if target is None:
                errors.append(f"{e['id']}: alias_of unknown id {alias}")
            elif (
                target["sheet"] != e["sheet"]
                or target["atlas_index"] != e["atlas_index"]
                or target["frames"] != e["frames"]
            ):
                errors.append(f"{e['id']}: alias_of {alias} points at a different slot")
            continue
        for frame in range(e["frames"]):
            key = (sheet, e["atlas_index"] + frame)
            if key in aligned:
                errors.append(
                    f"{e['id']}: slot {sheet}[{key[1]}] already owned by {aligned[key]}"
                )
            aligned[key] = e["id"]

    # Sheet usage must match the Rust constants exactly.
    used: dict[str, int] = {}
    for e in m.entries:
        if e.get("alias_of"):
            continue
        end = e["atlas_index"] + e["frames"]
        used[e["sheet"]] = max(used.get(e["sheet"], 0), end)
    for name, spec in SHEETS.items():
        expected = spec["expected_used"]
        actual = used.get(name, 0)
        if actual != expected:
            errors.append(f"sheet {name}: expected used {expected}, generated {actual}")

    # Totals.
    slots = sum(e["frames"] for e in m.entries if not e.get("alias_of"))
    if slots < 5000:
        errors.append(f"total slots {slots} is below the 5000 floor")

    by_category: dict[str, dict[str, int]] = {
        cat: {"entries": 0, "slots": 0} for cat in CATEGORIES
    }
    by_status: dict[str, dict[str, int]] = {
        status: {"entries": 0, "slots": 0} for status in STATUSES
    }
    for e in m.entries:
        cat = e["category"]
        st = e["status"]
        by_category[cat]["entries"] += 1
        by_status[st]["entries"] += 1
        if not e.get("alias_of"):
            by_category[cat]["slots"] += e["frames"]
            by_status[st]["slots"] += e["frames"]

    sheets_out = []
    for name in sorted(SHEETS):
        spec = SHEETS[name]
        cap = spec["cols"] * spec["rows"]
        sheets_out.append(
            {
                "name": name,
                "cell": spec["cell"],
                "cols": spec["cols"],
                "rows": spec["rows"],
                "capacity": cap,
                "used": used.get(name, 0),
                "free": cap - used.get(name, 0),
                "status": spec["status"],
                "texture": spec["texture"],
                "note": spec["note"],
            }
        )

    summary = {
        "entry_count": len(m.entries),
        "slot_count": slots,
        "alias_entry_count": sum(1 for e in m.entries if e.get("alias_of")),
        "category_count": len(CATEGORIES),
        "sheet_count": len(SHEETS),
        "categories": by_category,
        "statuses": by_status,
        "sheets": {s["name"]: {"used": s["used"], "capacity": s["capacity"]} for s in sheets_out},
    }

    manifest = {
        "schema_version": 1,
        "generated_by": "tools/gen_atlas_manifest.py",
        "description": (
            "Mechanical design inventory for the 5000+ asset upgrade. "
            "One entry per art slot; alias_of entries reuse a shared slot."
        ),
        "summary": summary,
        "sheets": sheets_out,
        "entries": m.entries,
    }

    return {"manifest": manifest, "errors": errors, "summary": summary}


def schema() -> dict:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://example.invalid/design/atlas_manifest.schema.json",
        "title": "Design Atlas Manifest",
        "type": "object",
        "additionalProperties": False,
        "required": ["schema_version", "generated_by", "summary", "sheets", "entries"],
        "properties": {
            "schema_version": {"type": "integer", "const": 1},
            "generated_by": {"type": "string"},
            "description": {"type": "string"},
            "summary": {
                "type": "object",
                "required": ["entry_count", "slot_count", "categories", "statuses", "sheets"],
                "properties": {
                    "entry_count": {"type": "integer", "minimum": 5000},
                    "slot_count": {"type": "integer", "minimum": 5000},
                    "alias_entry_count": {"type": "integer", "minimum": 0},
                    "category_count": {"type": "integer", "minimum": 1},
                    "sheet_count": {"type": "integer", "minimum": 1},
                    "categories": {"type": "object"},
                    "statuses": {"type": "object"},
                    "sheets": {"type": "object"},
                },
                "additionalProperties": True,
            },
            "sheets": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": [
                        "name",
                        "cell",
                        "cols",
                        "rows",
                        "capacity",
                        "used",
                        "free",
                        "status",
                        "texture",
                        "note",
                    ],
                    "properties": {
                        "name": {"type": "string", "minLength": 1},
                        "cell": {
                            "type": "array",
                            "prefixItems": [
                                {"type": "integer", "minimum": 1},
                                {"type": "integer", "minimum": 1},
                            ],
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "cols": {"type": "integer", "minimum": 1},
                        "rows": {"type": "integer", "minimum": 1},
                        "capacity": {"type": "integer", "minimum": 1},
                        "used": {"type": "integer", "minimum": 0},
                        "free": {"type": "integer", "minimum": 0},
                        "status": {"enum": ["exists", "unpacked", "planned"]},
                        "texture": {"type": "string"},
                        "note": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
            },
            "entries": {
                "type": "array",
                "minItems": 5000,
                "items": {"$ref": "#/$defs/entry"},
            },
        },
        "$defs": {
            "entry": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "id",
                    "category",
                    "size",
                    "frames",
                    "sheet",
                    "atlas_index",
                    "status",
                    "source",
                    "notes",
                ],
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "category": {"enum": CATEGORIES},
                    "size": {
                        "type": "array",
                        "prefixItems": [
                            {"type": "integer", "minimum": 1},
                            {"type": "integer", "minimum": 1},
                        ],
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "frames": {"type": "integer", "minimum": 1},
                    "sheet": {"type": "string", "minLength": 1},
                    "atlas_index": {"type": "integer", "minimum": 0},
                    "status": {"enum": STATUSES},
                    "source": {"type": "string", "minLength": 1},
                    "notes": {"type": "string"},
                    "alias_of": {"type": "string", "minLength": 1},
                },
            }
        },
    }


def main() -> int:
    m = build_manifest()
    result = validate(m)
    errors = result["errors"]

    print("Design atlas manifest")
    print(f"  entries: {result['summary']['entry_count']}")
    print(f"  slots:   {result['summary']['slot_count']}")
    print(f"  aliases: {result['summary']['alias_entry_count']}")
    print()

    print(f"  {'category':<14} {'entries':>8} {'slots':>8}")
    for cat in CATEGORIES:
        row = result["summary"]["categories"][cat]
        print(f"  {cat:<14} {row['entries']:>8} {row['slots']:>8}")
    print()

    print(f"  {'status':<14} {'entries':>8} {'slots':>8}")
    for status in STATUSES:
        row = result["summary"]["statuses"][status]
        print(f"  {status:<14} {row['entries']:>8} {row['slots']:>8}")
    print()

    print(f"  {'sheet':<24} {'used':>6} / {'capacity':<8}")
    for sheet in result["manifest"]["sheets"]:
        print(
            f"  {sheet['name']:<24} {sheet['used']:>6} / {sheet['capacity']:<8} "
            f"({sheet['status']})"
        )
    print()

    if errors:
        print(f"FAILED: {len(errors)} validation error(s)", file=sys.stderr)
        for err in errors[:50]:
            print(f"  - {err}", file=sys.stderr)
        if len(errors) > 50:
            print(f"  ... and {len(errors) - 50} more", file=sys.stderr)
        return 1

    DESIGN.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result["manifest"], indent=2, ensure_ascii=False) + "\n"
    # Prove the text we are about to write is valid JSON.
    json.loads(text)
    JSON_OUT.write_text(text, encoding="utf-8")
    SCHEMA_OUT.write_text(
        json.dumps(schema(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"Wrote {JSON_OUT.relative_to(ROOT)}")
    print(f"Wrote {SCHEMA_OUT.relative_to(ROOT)}")
    print(
        "OK: "
        f"{result['summary']['entry_count']} entries, "
        f"{result['summary']['slot_count']} slots, no duplicate ids."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
