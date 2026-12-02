use crate::sim::aftermath::{TribeFall, MAX_TRIBE_FALLS};
use crate::sim::autonomy::{Aspiration, Goal, Outcome};
use crate::sim::beings::{BeingsWorld, Personality};
use crate::sim::beliefs::{CLINIC_EFFICACY, CROP_EFFICACY, TOOL_EFFICACY};
use crate::sim::brain::Discovery;
use crate::sim::agriculture::{
    AgriOutput, Agriculture, FarmSite, TribeAgriInput,
};
use crate::sim::defs;
use crate::sim::economy::{
    money_from_units, money_to_units, Economy, TribeEconomyInput, ITEM_FOOD, ITEM_GOODS, ITEM_ORE,
};
use crate::sim::culture::{CultureEventKind, CultureSystem};
use crate::sim::espionage::EspionageSystem;
use crate::sim::faith::{FaithEventKind, FaithSystem};
use crate::sim::fauna::SpatialGrid;
use crate::sim::infrastructure::{InfraEffects, InfrastructureSystem};
use crate::sim::institutions::{
    ElectionSnapshot, InstitutionEvent, Institutions, PartyContext, PartyId, PartyModel, Polity,
    Regime, SocietyInputs, WealthSnapshot,
};
use crate::sim::knowledge::{KnowledgeWorld, LIBRARY_WORK_RADIUS, ORAL_TRADITION_MASK};
use crate::sim::law::{CourtOutcome, CrimeKind, LegalReadout, Punishment};
use crate::sim::media::MediaSystem;
use crate::sim::planet::{
    Biome, Planet, RoadSurface, ACCESS_ROAD_MAX_TILES, GRID_H, GRID_W, ROAD_TILE_MIN,
};
use crate::sim::power_grid::PowerGrid;
use crate::sim::prerequisites::{
    CivProfile, CivRequirements, CivRequirementsState, GovernmentChange, GovernmentTier, Structure,
};
use crate::sim::street_lamps::{self, StreetLamp};
use crate::sim::remnants::{RemnantCause, RemnantsSystem};
use crate::sim::schools::{classroom_capacity, teacher_quality, Curriculum, SchoolRecord};
use crate::sim::social::{
    act_term, concept_term, social_standing_weight, Concept, SocialStats, SpeechAct, TribeLanguage,
    TribeRelation, Utterance, NUM_POLICY_FEATURES,
};
use crate::sim::society::{
    CrimeEvent, CrimeKind as SocietyCrimeKind, MigrationEvent, SocietyMemberInput, SocietyReport, SocietySystem,
    TribeSocietyInput,
};
use crate::sim::tech::{ResearchTargetError, TechContext, TechId, TechState};
use crate::sim::transport_tech::{HaulStage, TransportSystem, TribeSurroundings};
use crate::sim::underground::{self, OreKind, UndergroundWorld, SUPPORT_WOOD_COST};
use crate::sim::zoning::{self, DistrictPlan, ZONE_PULL_TILES};
use crate::ui::pixel_sprites::ReactionEmote;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::{BTreeMap, HashMap, VecDeque};

pub use crate::sim::tech::TechEra;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CultureStyle {
    Timberland,
    Sunstone,
    Verdant,
    Highland,
}

impl CultureStyle {
    pub fn name(self) -> &'static str {
        match self {
            CultureStyle::Timberland => "Timberland",
            CultureStyle::Sunstone => "Sunstone",
            CultureStyle::Verdant => "Verdant",
            CultureStyle::Highland => "Highland",
        }
    }

    pub fn from_biome(b: Biome) -> Self {
        match b {
            Biome::Desert | Biome::Savanna => CultureStyle::Sunstone,
            Biome::Mountain | Biome::Taiga | Biome::Tundra | Biome::SnowPeak => {
                CultureStyle::Highland
            }
            Biome::Forest => CultureStyle::Timberland,
            _ => CultureStyle::Verdant,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GovType {
    TribalCouncil,
    Chiefdom,
    Kingdom,
    Empire,
    Republic,
    Technocracy,
    EmergencyRule,
}

impl GovType {
    pub fn name(self) -> &'static str {
        match self {
            GovType::TribalCouncil => "Tribal Council",
            GovType::Chiefdom => "Chiefdom",
            GovType::Kingdom => "Kingdom",
            GovType::Empire => "Empire",
            GovType::Republic => "Elected Republic",
            GovType::Technocracy => "Scientific Technocracy",
            GovType::EmergencyRule => "Emergency Crisis Rule",
        }
    }

    pub fn from_tier(tier: GovernmentTier) -> Self {
        match tier {
            GovernmentTier::TribalCouncil => GovType::TribalCouncil,
            GovernmentTier::Chiefdom => GovType::Chiefdom,
            GovernmentTier::Kingdom => GovType::Kingdom,
            GovernmentTier::Empire => GovType::Empire,
            GovernmentTier::Republic => GovType::Republic,
            GovernmentTier::Technocracy => GovType::Technocracy,
        }
    }

    /// Ladder position represented by this government. Emergency rule is a
    /// crisis overlay, not a rung on the ladder.
    pub fn tier(self) -> Option<GovernmentTier> {
        match self {
            GovType::TribalCouncil => Some(GovernmentTier::TribalCouncil),
            GovType::Chiefdom => Some(GovernmentTier::Chiefdom),
            GovType::Kingdom => Some(GovernmentTier::Kingdom),
            GovType::Empire => Some(GovernmentTier::Empire),
            GovType::Republic => Some(GovernmentTier::Republic),
            GovType::Technocracy => Some(GovernmentTier::Technocracy),
            GovType::EmergencyRule => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TribePolicy {
    FocusFoodAndFarms,
    FocusResearchAndSchools,
    FocusDefenseAndMedicine,
    FocusIndustryAndSpace,
}

impl TribePolicy {
    pub fn name(self) -> &'static str {
        match self {
            TribePolicy::FocusFoodAndFarms => "Food & Agriculture",
            TribePolicy::FocusResearchAndSchools => "Science & Education",
            TribePolicy::FocusDefenseAndMedicine => "Medicine & Defense",
            TribePolicy::FocusIndustryAndSpace => "Industry & Space Prep",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CitizenRole {
    Forager,
    Builder,
    Scholar,
    Healer,
}

impl CitizenRole {
    pub fn name(self) -> &'static str {
        match self {
            CitizenRole::Forager => "Forager",
            CitizenRole::Builder => "Builder",
            CitizenRole::Scholar => "Scholar",
            CitizenRole::Healer => "Healer",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildingKind {
    Hearth,
    Hut,
    House,
    Estate,
    FarmPlot,
    Barn,
    Clinic,
    Academy,
    Workshop,
    Lab,
    Market,
    Launchpad,
}

impl BuildingKind {
    /// Stable key used by `assets/data/buildings.json`.
    pub fn key(self) -> &'static str {
        match self {
            BuildingKind::Hearth => "hearth",
            BuildingKind::Hut => "hut",
            BuildingKind::House => "house",
            BuildingKind::Estate => "estate",
            BuildingKind::FarmPlot => "farm_plot",
            BuildingKind::Barn => "barn",
            BuildingKind::Clinic => "clinic",
            BuildingKind::Academy => "academy",
            BuildingKind::Workshop => "workshop",
            BuildingKind::Lab => "lab",
            BuildingKind::Market => "market",
            BuildingKind::Launchpad => "launchpad",
        }
    }

    fn content_def(self) -> &'static defs::BuildingDef {
        defs::content()
            .buildings
            .get(self.key())
            .expect("BuildingKind key must exist in the validated content pack")
    }

    pub fn is_home(self) -> bool {
        matches!(
            self,
            BuildingKind::Hut | BuildingKind::House | BuildingKind::Estate
        )
    }

    pub fn home_capacity(self) -> usize {
        self.content_def().home_capacity as usize
    }

    /// Footprint in world tiles. Placement uses this for spacing and the
    /// renderer uses it for scale. The authoritative shape is stored on the
    /// building as a [`TileRect`].
    pub fn footprint_tiles(self) -> f32 {
        self.content_def().footprint
    }

    /// Materials that must be physically delivered to the construction site.
    pub fn material_cost(self) -> f32 {
        self.content_def().cost
    }

    /// Extra materials required to upgrade an existing structure.
    pub fn upgrade_cost(self, next: BuildingKind) -> Option<f32> {
        let def = self.content_def();
        if def.upgrade_to.as_deref() == Some(next.key()) {
            Some(def.upgrade_cost)
        } else {
            None
        }
    }

    pub fn build_days(self) -> f32 {
        self.content_def().build_days
    }

    /// How many citizens can work in this building when it is operational.
    pub fn workplace_capacity(self) -> usize {
        self.content_def().workplace_capacity as usize
    }

    pub fn is_workplace(self) -> bool {
        self.workplace_capacity() > 0
    }

    /// Prerequisite category for this structure. Huts and the original hearth
    /// are survival shelter and deliberately remain ungated.
    pub fn structure(self) -> Option<Structure> {
        match self {
            BuildingKind::Hearth | BuildingKind::Hut => None,
            BuildingKind::House | BuildingKind::Estate => Some(Structure::UrbanHousing),
            BuildingKind::FarmPlot | BuildingKind::Barn => Some(Structure::Farm),
            BuildingKind::Clinic => Some(Structure::Clinic),
            BuildingKind::Academy => Some(Structure::School),
            BuildingKind::Workshop => Some(Structure::Workshop),
            BuildingKind::Lab => Some(Structure::Laboratory),
            BuildingKind::Market => Some(Structure::Market),
            BuildingKind::Launchpad => Some(Structure::Launchpad),
        }
    }

    pub fn primary_room(self) -> BuildingRoomKind {
        match self {
            BuildingKind::Hearth => BuildingRoomKind::Commons,
            BuildingKind::Hut | BuildingKind::House | BuildingKind::Estate => BuildingRoomKind::Living,
            BuildingKind::FarmPlot => BuildingRoomKind::Work,
            BuildingKind::Barn => BuildingRoomKind::Storage,
            BuildingKind::Workshop => BuildingRoomKind::Work,
            BuildingKind::Clinic => BuildingRoomKind::Healing,
            BuildingKind::Academy => BuildingRoomKind::Study,
            BuildingKind::Lab => BuildingRoomKind::Research,
            BuildingKind::Market => BuildingRoomKind::Trade,
            BuildingKind::Launchpad => BuildingRoomKind::Launch,
        }
    }

    pub fn primary_capacity(self) -> usize {
        self.home_capacity()
            .max(self.workplace_capacity())
            .max(if self == BuildingKind::Hearth { 4 } else { 1 })
    }
}

/// Axis-aligned rectangle of world tiles. The x coordinate wraps around the
/// planet; y is clamped by `Planet`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRect {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

impl TileRect {
    pub fn new(x: i32, y: i32, w: u32, h: u32) -> Self {
        Self {
            x,
            y,
            w: w.max(1),
            h: h.max(1),
        }
    }

    /// Build a tile rectangle centred on a world position. The world-space
    /// footprint size is rounded up to whole tiles.
    pub fn from_center_size(cx: f32, cy: f32, size: f32) -> Self {
        let w = size.ceil().max(1.0) as i32;
        let h = w;
        Self {
            x: cx.floor() as i32 - w / 2,
            y: cy.floor() as i32 - h / 2,
            w: w as u32,
            h: h as u32,
        }
    }

    pub fn right(&self) -> i32 {
        self.x + self.w as i32
    }

    pub fn bottom(&self) -> i32 {
        self.y + self.h as i32
    }

    pub fn center(&self) -> (f32, f32) {
        (
            self.x as f32 + self.w as f32 * 0.5,
            self.y as f32 + self.h as f32 * 0.5,
        )
    }

    pub fn contains(&self, tx: i32, ty: i32) -> bool {
        let wrapped = (tx - self.x).rem_euclid(GRID_W as i32);
        wrapped < self.w as i32 && ty >= self.y && ty < self.bottom()
    }

    pub fn tile_count(&self) -> usize {
        self.w as usize * self.h as usize
    }

    /// The tile at the centre of the requested edge.
    pub fn edge_tile(&self, orientation: Orientation) -> (i32, i32) {
        let cx = self.x + self.w as i32 / 2;
        let cy = self.y + self.h as i32 / 2;
        match orientation {
            Orientation::North => (cx, self.y),
            Orientation::South => (cx, self.bottom() - 1),
            Orientation::East => (self.right() - 1, cy),
            Orientation::West => (self.x, cy),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Orientation {
    North,
    South,
    East,
    West,
}

impl Orientation {
    pub fn outward(self) -> (i32, i32) {
        match self {
            Orientation::North => (0, -1),
            Orientation::South => (0, 1),
            Orientation::East => (1, 0),
            Orientation::West => (-1, 0),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Orientation::North => "North",
            Orientation::South => "South",
            Orientation::East => "East",
            Orientation::West => "West",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstructionStage {
    Planned,
    Foundation,
    Framing,
    Roofing,
    Finished,
}

impl ConstructionStage {
    /// Coarse persisted stage. Thresholds: foundation starts above 0 %,
    /// framing at 30 %, roofing at 65 % and the building is finished at 100 %.
    /// The finer [`BuildPhase`] view splits frame/walls/roof separately; this
    /// enum keeps the stable version-8 save codes.
    pub fn from_progress(progress: f32) -> Self {
        if progress >= 1.0 {
            ConstructionStage::Finished
        } else if progress >= 0.65 {
            ConstructionStage::Roofing
        } else if progress >= 0.30 {
            ConstructionStage::Framing
        } else if progress > 0.0 {
            ConstructionStage::Foundation
        } else {
            ConstructionStage::Planned
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ConstructionStage::Planned => "Planned",
            ConstructionStage::Foundation => "Foundation",
            ConstructionStage::Framing => "Framing",
            ConstructionStage::Roofing => "Roofing",
            ConstructionStage::Finished => "Finished",
        }
    }
}

/// Human-facing construction phase for a partially built structure.
///
/// This is a finer-grained, purely derived view of `Building::progress01()`
/// and is not persisted: the save format keeps the stable
/// [`ConstructionStage`] codes so version-8 worlds stay readable. Progress is
/// monotonic while a single build task runs, so the phase can only advance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BuildPhase {
    /// Site staked out, nothing built yet.
    Plot,
    /// Footings and ground slab.
    Foundation,
    /// Posts, beams and the primary frame.
    Frame,
    /// Wall panels and enclosure.
    Walls,
    /// Roof and finishing works.
    Roof,
    /// Operational structure.
    Complete,
}

/// Progress at which the foundation phase ends and the frame begins.
pub const BUILD_PHASE_FRAME_AT: f32 = 0.25;
/// Progress at which walls start going up.
pub const BUILD_PHASE_WALLS_AT: f32 = 0.50;
/// Progress at which the roof phase starts.
pub const BUILD_PHASE_ROOF_AT: f32 = 0.75;

impl BuildPhase {
    pub fn from_progress(progress: f32) -> Self {
        let p = if progress.is_finite() {
            progress.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if p >= 1.0 {
            BuildPhase::Complete
        } else if p >= BUILD_PHASE_ROOF_AT {
            BuildPhase::Roof
        } else if p >= BUILD_PHASE_WALLS_AT {
            BuildPhase::Walls
        } else if p >= BUILD_PHASE_FRAME_AT {
            BuildPhase::Frame
        } else if p > 0.0 {
            BuildPhase::Foundation
        } else {
            BuildPhase::Plot
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            BuildPhase::Plot => "Plot",
            BuildPhase::Foundation => "Foundation",
            BuildPhase::Frame => "Frame",
            BuildPhase::Walls => "Walls",
            BuildPhase::Roof => "Roof",
            BuildPhase::Complete => "Complete",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildingRoomKind {
    Living,
    Work,
    Study,
    Healing,
    Trade,
    Research,
    Launch,
    Commons,
    Storage,
}

impl BuildingRoomKind {
    pub fn name(self) -> &'static str {
        match self {
            BuildingRoomKind::Living => "Living",
            BuildingRoomKind::Work => "Workshop",
            BuildingRoomKind::Study => "Classroom",
            BuildingRoomKind::Healing => "Ward",
            BuildingRoomKind::Trade => "Market floor",
            BuildingRoomKind::Research => "Laboratory",
            BuildingRoomKind::Launch => "Launch control",
            BuildingRoomKind::Commons => "Commons",
            BuildingRoomKind::Storage => "Storage",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BuildingRoom {
    pub kind: BuildingRoomKind,
    pub rect: TileRect,
    pub capacity: u8,
    pub occupants: u16,
}

/// Material deliveries move through this queue over time. Materials are only
/// removed from the tribe treasury when a load actually arrives on site.
#[derive(Clone, Debug)]
pub struct MaterialStockpile {
    pub required: f32,
    pub queue: VecDeque<f32>,
    pub delivered_total: f32,
    pub used: f32,
}

impl MaterialStockpile {
    pub const LOAD_SIZE: f32 = 8.0;

    pub fn new(required: f32) -> Self {
        let mut s = Self {
            required: required.max(0.0),
            queue: VecDeque::new(),
            delivered_total: 0.0,
            used: 0.0,
        };
        s.enqueue_loads(s.required);
        s
    }

    pub fn add_required(&mut self, extra: f32) {
        let extra = extra.max(0.0);
        self.required += extra;
        self.enqueue_loads(extra);
    }

    fn enqueue_loads(&mut self, mut amount: f32) {
        while amount > 1e-4 {
            let load = amount.min(Self::LOAD_SIZE);
            self.queue.push_back(load);
            amount -= load;
        }
    }

    pub fn pending(&self) -> f32 {
        self.queue.iter().sum()
    }

    pub fn on_site(&self) -> f32 {
        (self.delivered_total - self.used).max(0.0)
    }

    pub fn delivered_materials(&self) -> f32 {
        self.delivered_total
    }

    /// Move material from the delivery queue into the on-site stockpile.
    pub fn receive(&mut self, amount: f32) -> f32 {
        let mut remaining = amount.max(0.0);
        let mut received = 0.0;
        while remaining > 1e-5 {
            let Some(front) = self.queue.front_mut() else {
                break;
            };
            let take = remaining.min(*front);
            *front -= take;
            remaining -= take;
            received += take;
            if *front <= 1e-5 {
                self.queue.pop_front();
            }
        }
        self.delivered_total += received;
        received
    }

    /// Consume on-site materials into the structure. Returns the amount used.
    pub fn consume(&mut self, amount: f32) -> f32 {
        let take = amount.max(0.0).min(self.on_site());
        self.used += take;
        take
    }
}

#[derive(Clone, Debug)]
pub struct Building {
    pub id: u32,
    pub kind: BuildingKind,
    /// Centre of the footprint in world tiles. Kept for old call-sites.
    pub x: f32,
    pub y: f32,
    pub residents: usize,
    pub workers: usize,
    /// Remaining construction days. Zero means the current construction task
    /// is complete.
    pub construction_left: f32,
    pub construction_total: f32,
    /// Largest side of the footprint. Retained for renderer / inspector
    /// compatibility; the authoritative shape is `footprint`.
    pub footprint_tiles: f32,

    /// Reserved rectangle on the planet occupancy grid.
    pub footprint: TileRect,
    pub orientation: Orientation,
    /// Entrance tile on the footprint edge.
    pub door: (i32, i32),
    pub rooms: Vec<BuildingRoom>,
    pub stage: ConstructionStage,
    pub stockpile: MaterialStockpile,
    /// Structural health, 1.0 when freshly completed.
    pub condition: f32,
    /// Target kind for an in-progress upgrade.
    pub upgrade_to: Option<BuildingKind>,
}

impl Building {
    pub fn new(id: u32, kind: BuildingKind, footprint: TileRect, orientation: Orientation) -> Self {
        let (x, y) = footprint.center();
        let door = footprint.edge_tile(orientation);
        let rooms = layout_rooms(kind, footprint);
        let build_days = kind.build_days();
        Self {
            id,
            kind,
            x,
            y,
            residents: 0,
            workers: 0,
            construction_left: build_days,
            construction_total: build_days,
            footprint_tiles: footprint.w.max(footprint.h) as f32,
            footprint,
            orientation,
            door,
            rooms,
            stage: ConstructionStage::Planned,
            stockpile: MaterialStockpile::new(kind.material_cost()),
            condition: 0.35,
            upgrade_to: None,
        }
    }

    /// Create a finished building. Useful for tests, restored legacy saves
    /// and scripted/sandbox structures.
    pub fn completed(
        id: u32,
        kind: BuildingKind,
        footprint: TileRect,
        orientation: Orientation,
    ) -> Self {
        let mut b = Self::new(id, kind, footprint, orientation);
        b.stockpile.delivered_total = b.stockpile.required;
        b.stockpile.used = b.stockpile.required;
        b.stockpile.queue.clear();
        b.construction_left = 0.0;
        b.stage = ConstructionStage::Finished;
        b.condition = 1.0;
        b
    }

    /// Reconstruct a building from the version-1 save layout, which only kept
    /// a point and a float footprint size.
    pub fn from_legacy(
        id: u32,
        kind: BuildingKind,
        x: f32,
        y: f32,
        residents: usize,
        construction_left: f32,
        construction_total: f32,
        footprint_tiles: f32,
    ) -> Self {
        let footprint = TileRect::from_center_size(x, y, footprint_tiles.max(1.0));
        let mut b = Self::new(id, kind, footprint, Orientation::South);
        b.x = x;
        b.y = y;
        b.residents = residents;
        b.construction_total = construction_total.max(0.1);
        b.construction_left = construction_left.clamp(0.0, b.construction_total);
        let progress = 1.0 - b.construction_left / b.construction_total;
        b.stage = ConstructionStage::from_progress(progress);
        // Legacy sites already paid for their materials up front, so mark
        // those materials as delivered/consumed instead of charging twice.
        b.stockpile.delivered_total = b.stockpile.required;
        b.stockpile.used = b.stockpile.required * progress.clamp(0.0, 1.0);
        b.stockpile.queue.clear();
        b.condition = if b.construction_left <= 0.0 { 1.0 } else { 0.5 };
        b
    }

    pub fn is_complete(&self) -> bool {
        self.construction_left <= 0.0 && self.upgrade_to.is_none()
    }

    /// Complete enough to house or employ citizens. A building remains usable
    /// while an upgrade is being built.
    pub fn is_operational(&self) -> bool {
        self.condition > 0.05 && (self.construction_left <= 0.0 || self.upgrade_to.is_some())
    }

    pub fn progress(&self) -> f32 {
        if !self.construction_total.is_finite() || self.construction_total <= 0.0 {
            return 1.0;
        }
        (1.0 - self.construction_left / self.construction_total).clamp(0.0, 1.0)
    }

    /// Renderer/inspector-facing construction progress in `0..=1`.
    ///
    /// This is the authoritative `build_progress`: it comes from elapsed build
    /// days (`construction_total - construction_left`), never from screen
    /// space, and it is monotonic while one build task runs. The value is
    /// persisted through `construction_left`/`construction_total`, so a
    /// half-built site resumes at the same fraction after a save/load.
    pub fn progress01(&self) -> f32 {
        self.progress()
    }

    /// Derived six-phase view of [`Self::progress01`].
    pub fn phase(&self) -> BuildPhase {
        BuildPhase::from_progress(self.progress01())
    }

    /// Re-derive the persisted coarse stage from the authoritative progress.
    fn refresh_stage(&mut self) {
        self.stage = ConstructionStage::from_progress(self.progress());
    }

    pub fn delivered_materials(&self) -> f32 {
        self.stockpile.delivered_total
    }

    pub fn materials_required(&self) -> f32 {
        self.stockpile.required
    }

    /// A point just outside the door. Citizens path to this point and then
    /// transition into the interior state.
    pub fn entry_point(&self) -> (f32, f32) {
        let (ox, oy) = self.orientation.outward();
        (
            (self.door.0 as f32 + 0.5 + ox as f32 * 0.9).rem_euclid(GRID_W as f32),
            (self.door.1 as f32 + 0.5 + oy as f32 * 0.9).clamp(0.0, (GRID_H - 1) as f32),
        )
    }

    pub fn room_center(&self, room_idx: usize) -> Option<(f32, f32)> {
        self.rooms.get(room_idx).map(|r| r.rect.center())
    }

    /// Pull one delivery load from the tribe treasury into this site.
    pub fn deliver_materials(&mut self, tribe_materials: &mut f32, dt_days: f32) -> f32 {
        if self.construction_left <= 0.0 || self.stockpile.pending() <= 1e-4 {
            return 0.0;
        }
        let want = (MATERIAL_DELIVERY_PER_DAY * dt_days.max(0.0))
            .min(self.stockpile.pending())
            .min(tribe_materials.max(0.0));
        if want <= 0.0 {
            return 0.0;
        }
        let received = self.stockpile.receive(want);
        *tribe_materials -= received;
        received
    }

    /// Spend builder labour and on-site material. No progress is possible
    /// before the corresponding material has been delivered.
    pub fn advance_construction(&mut self, labour_days: f32) -> f32 {
        if self.construction_left <= 0.0 || labour_days <= 0.0 {
            return 0.0;
        }
        let left = self.construction_left;
        let work = labour_days.min(left);
        let remaining_material = (self.stockpile.required - self.stockpile.used).max(0.0);
        let needed = remaining_material * (work / left.max(1e-4));
        let available = self.stockpile.on_site();
        let ratio = if needed <= 1e-5 {
            1.0
        } else {
            (available / needed).clamp(0.0, 1.0)
        };
        if ratio <= 0.0 {
            self.refresh_stage();
            return 0.0;
        }
        let work_done = work * ratio;
        self.stockpile.consume(needed * ratio);
        self.construction_left = (left - work_done).max(0.0);
        if self.construction_left <= 1e-4 {
            self.finish_construction();
        } else {
            self.refresh_stage();
        }
        work_done
    }

    pub fn begin_upgrade(&mut self, next: BuildingKind, cost: f32, days: f32) -> bool {
        if self.upgrade_to.is_some() || self.construction_left > 0.0 || self.condition <= 0.05 {
            return false;
        }
        self.upgrade_to = Some(next);
        self.stockpile.add_required(cost);
        self.construction_total = days.max(0.5);
        self.construction_left = self.construction_total;
        self.refresh_stage();
        true
    }

    fn finish_construction(&mut self) {
        self.construction_left = 0.0;
        if let Some(next) = self.upgrade_to.take() {
            self.kind = next;
            self.rooms = layout_rooms(self.kind, self.footprint);
            self.footprint_tiles = self.footprint.w.max(self.footprint.h) as f32;
        }
        // A tiny rounding residue should not leave an unusable stockpile.
        let residue = self.stockpile.on_site();
        if residue > 0.0 && residue < 0.01 {
            self.stockpile.consume(residue);
        }
        self.stage = ConstructionStage::Finished;
        self.condition = 1.0;
    }

    /// Slow structural wear. Weather/hazards can call this; it is deliberately
    /// gentle so that a normal game does not constantly destroy buildings.
    pub fn decay(&mut self, dt_days: f32) {
        self.condition = (self.condition - dt_days * 0.00002).max(0.0);
    }
}

pub const MATERIAL_DELIVERY_PER_DAY: f32 = 14.0;

fn layout_rooms(kind: BuildingKind, footprint: TileRect) -> Vec<BuildingRoom> {
    let primary_kind = kind.primary_room();
    let capacity = kind.primary_capacity().min(u8::MAX as usize) as u8;
    let split = footprint.w >= 2 && footprint.h >= 2;
    if !split {
        return vec![BuildingRoom {
            kind: primary_kind,
            rect: footprint,
            capacity,
            occupants: 0,
        }];
    }
    let main_w = (footprint.w / 2).max(1);
    let main = TileRect::new(footprint.x, footprint.y, main_w, footprint.h);
    let storage = TileRect::new(
        footprint.x + main_w as i32,
        footprint.y,
        footprint.w - main_w,
        footprint.h,
    );
    vec![
        BuildingRoom {
            kind: primary_kind,
            rect: main,
            capacity,
            occupants: 0,
        },
        BuildingRoom {
            kind: BuildingRoomKind::Storage,
            rect: storage,
            capacity: 0,
            occupants: 0,
        },
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoomKind {
    Common,
    Sleeping,
    Kitchen,
    Study,
    Classroom,
    Scriptorium,
    WorkshopFloor,
    Storage,
    Ward,
    Apothecary,
    Stall,
    Meeting,
    HearthRoom,
    LaunchPad,
    ControlRoom,
    Field,
}

impl RoomKind {
    pub fn name(self) -> &'static str {
        match self {
            RoomKind::Common => "Common room",
            RoomKind::Sleeping => "Sleeping room",
            RoomKind::Kitchen => "Kitchen",
            RoomKind::Study => "Study",
            RoomKind::Classroom => "Classroom",
            RoomKind::Scriptorium => "Scriptorium",
            RoomKind::WorkshopFloor => "Workshop floor",
            RoomKind::Storage => "Storage",
            RoomKind::Ward => "Ward",
            RoomKind::Apothecary => "Apothecary",
            RoomKind::Stall => "Stall row",
            RoomKind::Meeting => "Meeting hall",
            RoomKind::HearthRoom => "Hearth room",
            RoomKind::LaunchPad => "Launch pad",
            RoomKind::ControlRoom => "Control room",
            RoomKind::Field => "Field",
        }
    }

    pub fn capacity(self) -> usize {
        match self {
            RoomKind::Field => 10,
            RoomKind::Meeting => 10,
            RoomKind::Common | RoomKind::HearthRoom => 7,
            RoomKind::Classroom | RoomKind::WorkshopFloor | RoomKind::Ward => 6,
            RoomKind::Stall | RoomKind::Scriptorium => 5,
            _ => 3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FurnitureKind {
    Bed,
    Bench,
    Table,
    Shelf,
    Hearth,
    CookingPot,
    Desk,
    Blackboard,
    Anvil,
    Workbench,
    Loom,
    Crate,
    Cot,
    HerbRack,
    Counter,
    Stage,
    RocketCradle,
    Plow,
    Firepit,
}

impl FurnitureKind {
    pub fn name(self) -> &'static str {
        match self {
            FurnitureKind::Bed => "bed",
            FurnitureKind::Bench => "bench",
            FurnitureKind::Table => "table",
            FurnitureKind::Shelf => "shelf",
            FurnitureKind::Hearth => "hearth",
            FurnitureKind::CookingPot => "cooking pot",
            FurnitureKind::Desk => "desk",
            FurnitureKind::Blackboard => "blackboard",
            FurnitureKind::Anvil => "anvil",
            FurnitureKind::Workbench => "workbench",
            FurnitureKind::Loom => "loom",
            FurnitureKind::Crate => "crate",
            FurnitureKind::Cot => "cot",
            FurnitureKind::HerbRack => "herb rack",
            FurnitureKind::Counter => "counter",
            FurnitureKind::Stage => "stage",
            FurnitureKind::RocketCradle => "rocket cradle",
            FurnitureKind::Plow => "plow",
            FurnitureKind::Firepit => "firepit",
        }
    }
}

/// A normalized room inside a building. Coordinates are 0..1 in the
/// building's local cutaway so the renderer and inspector share one layout.
#[derive(Clone, Debug)]
pub struct Room {
    pub id: u16,
    pub kind: RoomKind,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Room {
    pub fn center(&self) -> (f32, f32) {
        (self.x + self.w * 0.5, self.y + self.h * 0.5)
    }
}

#[derive(Clone, Debug)]
pub struct Furniture {
    pub room_id: u16,
    pub kind: FurnitureKind,
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Debug)]
pub struct BuildingInterior {
    pub building_id: u32,
    pub tribe_id: u32,
    pub kind: BuildingKind,
    pub rooms: Vec<Room>,
    pub furniture: Vec<Furniture>,
}

impl BuildingInterior {
    /// Deterministic minimal interior layout. No ECS room graph existed, so
    /// this is the smallest shared API the sim and renderer both consume.
    pub fn generate(building_id: u32, tribe_id: u32, kind: BuildingKind) -> Self {
        let mut rooms = Vec::new();
        let mut furniture = Vec::new();
        let mut add_room = |kind: RoomKind, x: f32, y: f32, w: f32, h: f32| {
            let id = rooms.len() as u16;
            rooms.push(Room {
                id,
                kind,
                x,
                y,
                w,
                h,
            });
            id
        };

        match kind {
            BuildingKind::Hearth => {
                let r = add_room(RoomKind::HearthRoom, 0.07, 0.09, 0.86, 0.82);
                place_furniture(
                    &mut furniture,
                    r,
                    &[
                        FurnitureKind::Firepit,
                        FurnitureKind::Bench,
                        FurnitureKind::Bench,
                        FurnitureKind::Table,
                    ],
                    0.07,
                    0.09,
                    0.86,
                    0.82,
                );
            }
            BuildingKind::Hut => {
                let a = add_room(RoomKind::Common, 0.05, 0.07, 0.54, 0.86);
                let b = add_room(RoomKind::Sleeping, 0.63, 0.07, 0.32, 0.86);
                place_furniture(
                    &mut furniture,
                    a,
                    &[FurnitureKind::Table, FurnitureKind::Bench],
                    0.05,
                    0.07,
                    0.54,
                    0.86,
                );
                place_furniture(
                    &mut furniture,
                    b,
                    &[FurnitureKind::Bed, FurnitureKind::Bed],
                    0.63,
                    0.07,
                    0.32,
                    0.86,
                );
            }
            BuildingKind::House => {
                let a = add_room(RoomKind::Common, 0.05, 0.06, 0.54, 0.43);
                let b = add_room(RoomKind::Kitchen, 0.05, 0.54, 0.54, 0.39);
                let c = add_room(RoomKind::Sleeping, 0.63, 0.06, 0.32, 0.87);
                place_furniture(
                    &mut furniture,
                    a,
                    &[
                        FurnitureKind::Table,
                        FurnitureKind::Bench,
                        FurnitureKind::Bench,
                    ],
                    0.05,
                    0.06,
                    0.54,
                    0.43,
                );
                place_furniture(
                    &mut furniture,
                    b,
                    &[FurnitureKind::Hearth, FurnitureKind::CookingPot],
                    0.05,
                    0.54,
                    0.54,
                    0.39,
                );
                place_furniture(
                    &mut furniture,
                    c,
                    &[FurnitureKind::Bed, FurnitureKind::Bed, FurnitureKind::Bed],
                    0.63,
                    0.06,
                    0.32,
                    0.87,
                );
            }
            BuildingKind::Estate => {
                let a = add_room(RoomKind::Common, 0.05, 0.06, 0.42, 0.40);
                let b = add_room(RoomKind::Kitchen, 0.05, 0.52, 0.42, 0.42);
                let c = add_room(RoomKind::Sleeping, 0.51, 0.06, 0.44, 0.40);
                let d = add_room(RoomKind::Study, 0.51, 0.52, 0.44, 0.42);
                place_furniture(
                    &mut furniture,
                    a,
                    &[
                        FurnitureKind::Table,
                        FurnitureKind::Bench,
                        FurnitureKind::Shelf,
                    ],
                    0.05,
                    0.06,
                    0.42,
                    0.40,
                );
                place_furniture(
                    &mut furniture,
                    b,
                    &[
                        FurnitureKind::Hearth,
                        FurnitureKind::CookingPot,
                        FurnitureKind::Table,
                    ],
                    0.05,
                    0.52,
                    0.42,
                    0.42,
                );
                place_furniture(
                    &mut furniture,
                    c,
                    &[FurnitureKind::Bed, FurnitureKind::Bed, FurnitureKind::Bench],
                    0.51,
                    0.06,
                    0.44,
                    0.40,
                );
                place_furniture(
                    &mut furniture,
                    d,
                    &[
                        FurnitureKind::Desk,
                        FurnitureKind::Shelf,
                        FurnitureKind::Shelf,
                    ],
                    0.51,
                    0.52,
                    0.44,
                    0.42,
                );
            }
            BuildingKind::FarmPlot => {
                let a = add_room(RoomKind::Field, 0.05, 0.07, 0.62, 0.86);
                let b = add_room(RoomKind::Storage, 0.71, 0.07, 0.24, 0.86);
                place_furniture(
                    &mut furniture,
                    a,
                    &[
                        FurnitureKind::Plow,
                        FurnitureKind::Plow,
                        FurnitureKind::Crate,
                    ],
                    0.05,
                    0.07,
                    0.62,
                    0.86,
                );
                place_furniture(
                    &mut furniture,
                    b,
                    &[FurnitureKind::Crate, FurnitureKind::Crate],
                    0.71,
                    0.07,
                    0.24,
                    0.86,
                );
            }
            BuildingKind::Barn => {
                let a = add_room(RoomKind::Storage, 0.05, 0.07, 0.56, 0.50);
                let b = add_room(RoomKind::Storage, 0.05, 0.61, 0.56, 0.32);
                let c = add_room(RoomKind::Common, 0.65, 0.07, 0.30, 0.86);
                place_furniture(&mut furniture, a, &[FurnitureKind::Crate, FurnitureKind::Crate, FurnitureKind::Shelf], 0.05, 0.07, 0.56, 0.50);
                place_furniture(&mut furniture, b, &[FurnitureKind::Crate, FurnitureKind::Crate], 0.05, 0.61, 0.56, 0.32);
                place_furniture(&mut furniture, c, &[FurnitureKind::Table, FurnitureKind::Bench], 0.65, 0.07, 0.30, 0.86);
            }
            BuildingKind::Clinic => {
                let a = add_room(RoomKind::Ward, 0.05, 0.07, 0.50, 0.86);
                let b = add_room(RoomKind::Apothecary, 0.59, 0.07, 0.36, 0.47);
                let c = add_room(RoomKind::Common, 0.59, 0.60, 0.36, 0.33);
                place_furniture(
                    &mut furniture,
                    a,
                    &[FurnitureKind::Cot, FurnitureKind::Cot, FurnitureKind::Cot],
                    0.05,
                    0.07,
                    0.50,
                    0.86,
                );
                place_furniture(
                    &mut furniture,
                    b,
                    &[
                        FurnitureKind::HerbRack,
                        FurnitureKind::Table,
                        FurnitureKind::HerbRack,
                    ],
                    0.59,
                    0.07,
                    0.36,
                    0.47,
                );
                place_furniture(
                    &mut furniture,
                    c,
                    &[FurnitureKind::Bench, FurnitureKind::Table],
                    0.59,
                    0.60,
                    0.36,
                    0.33,
                );
            }
            BuildingKind::Academy => {
                let a = add_room(RoomKind::Classroom, 0.05, 0.07, 0.42, 0.48);
                let b = add_room(RoomKind::Scriptorium, 0.05, 0.59, 0.42, 0.34);
                let c = add_room(RoomKind::Common, 0.51, 0.07, 0.44, 0.86);
                place_furniture(
                    &mut furniture,
                    a,
                    &[
                        FurnitureKind::Desk,
                        FurnitureKind::Desk,
                        FurnitureKind::Desk,
                        FurnitureKind::Blackboard,
                    ],
                    0.05,
                    0.07,
                    0.42,
                    0.48,
                );
                place_furniture(
                    &mut furniture,
                    b,
                    &[
                        FurnitureKind::Shelf,
                        FurnitureKind::Shelf,
                        FurnitureKind::Desk,
                        FurnitureKind::Desk,
                    ],
                    0.05,
                    0.59,
                    0.42,
                    0.34,
                );
                place_furniture(
                    &mut furniture,
                    c,
                    &[
                        FurnitureKind::Table,
                        FurnitureKind::Bench,
                        FurnitureKind::Shelf,
                    ],
                    0.51,
                    0.07,
                    0.44,
                    0.86,
                );
            }
            BuildingKind::Workshop => {
                let a = add_room(RoomKind::WorkshopFloor, 0.05, 0.07, 0.54, 0.86);
                let b = add_room(RoomKind::Storage, 0.63, 0.07, 0.32, 0.44);
                let c = add_room(RoomKind::Common, 0.63, 0.57, 0.32, 0.36);
                place_furniture(
                    &mut furniture,
                    a,
                    &[
                        FurnitureKind::Anvil,
                        FurnitureKind::Workbench,
                        FurnitureKind::Workbench,
                        FurnitureKind::Loom,
                    ],
                    0.05,
                    0.07,
                    0.54,
                    0.86,
                );
                place_furniture(
                    &mut furniture,
                    b,
                    &[
                        FurnitureKind::Crate,
                        FurnitureKind::Crate,
                        FurnitureKind::Shelf,
                    ],
                    0.63,
                    0.07,
                    0.32,
                    0.44,
                );
                place_furniture(
                    &mut furniture,
                    c,
                    &[FurnitureKind::Bench, FurnitureKind::Table],
                    0.63,
                    0.57,
                    0.32,
                    0.36,
                );
            }
            BuildingKind::Lab => {
                let a = add_room(RoomKind::WorkshopFloor, 0.05, 0.07, 0.54, 0.86);
                let b = add_room(RoomKind::Study, 0.63, 0.07, 0.32, 0.44);
                let c = add_room(RoomKind::Storage, 0.63, 0.57, 0.32, 0.36);
                place_furniture(
                    &mut furniture,
                    a,
                    &[
                        FurnitureKind::Workbench,
                        FurnitureKind::Workbench,
                        FurnitureKind::Shelf,
                    ],
                    0.05,
                    0.07,
                    0.54,
                    0.86,
                );
                place_furniture(
                    &mut furniture,
                    b,
                    &[
                        FurnitureKind::Desk,
                        FurnitureKind::Shelf,
                        FurnitureKind::Table,
                    ],
                    0.63,
                    0.07,
                    0.32,
                    0.44,
                );
                place_furniture(
                    &mut furniture,
                    c,
                    &[FurnitureKind::Crate, FurnitureKind::Crate],
                    0.63,
                    0.57,
                    0.32,
                    0.36,
                );
            }
            BuildingKind::Market => {
                let a = add_room(RoomKind::Stall, 0.05, 0.07, 0.56, 0.86);
                let b = add_room(RoomKind::Meeting, 0.65, 0.07, 0.30, 0.47);
                let c = add_room(RoomKind::Storage, 0.65, 0.60, 0.30, 0.33);
                place_furniture(
                    &mut furniture,
                    a,
                    &[
                        FurnitureKind::Counter,
                        FurnitureKind::Counter,
                        FurnitureKind::Crate,
                    ],
                    0.05,
                    0.07,
                    0.56,
                    0.86,
                );
                place_furniture(
                    &mut furniture,
                    b,
                    &[
                        FurnitureKind::Stage,
                        FurnitureKind::Bench,
                        FurnitureKind::Bench,
                    ],
                    0.65,
                    0.07,
                    0.30,
                    0.47,
                );
                place_furniture(
                    &mut furniture,
                    c,
                    &[FurnitureKind::Crate],
                    0.65,
                    0.60,
                    0.30,
                    0.33,
                );
            }
            BuildingKind::Launchpad => {
                let a = add_room(RoomKind::LaunchPad, 0.05, 0.07, 0.62, 0.86);
                let b = add_room(RoomKind::ControlRoom, 0.71, 0.07, 0.24, 0.47);
                let c = add_room(RoomKind::Common, 0.71, 0.60, 0.24, 0.33);
                place_furniture(
                    &mut furniture,
                    a,
                    &[
                        FurnitureKind::RocketCradle,
                        FurnitureKind::Crate,
                        FurnitureKind::Crate,
                    ],
                    0.05,
                    0.07,
                    0.62,
                    0.86,
                );
                place_furniture(
                    &mut furniture,
                    b,
                    &[FurnitureKind::Desk, FurnitureKind::Table],
                    0.71,
                    0.07,
                    0.24,
                    0.47,
                );
                place_furniture(
                    &mut furniture,
                    c,
                    &[FurnitureKind::Bench, FurnitureKind::Table],
                    0.71,
                    0.60,
                    0.24,
                    0.33,
                );
            }
        }

        Self {
            building_id,
            tribe_id,
            kind,
            rooms,
            furniture,
        }
    }

    pub fn room(&self, id: u16) -> Option<&Room> {
        self.rooms.iter().find(|r| r.id == id)
    }

    pub fn furniture_in(&self, room_id: u16) -> impl Iterator<Item = &Furniture> {
        self.furniture.iter().filter(move |f| f.room_id == room_id)
    }

    fn room_for_activity(&self, activity: IndoorActivity) -> Option<&Room> {
        let preferred: &[RoomKind] = match activity {
            IndoorActivity::Sleeping | IndoorActivity::Resting => {
                &[RoomKind::Sleeping, RoomKind::Common, RoomKind::HearthRoom]
            }
            IndoorActivity::Cooking => &[RoomKind::Kitchen, RoomKind::Common],
            IndoorActivity::Studying | IndoorActivity::Reading => &[
                RoomKind::Scriptorium,
                RoomKind::Classroom,
                RoomKind::Study,
                RoomKind::Common,
            ],
            IndoorActivity::Working | IndoorActivity::Crafting | IndoorActivity::Researching => {
                &[RoomKind::WorkshopFloor, RoomKind::Study, RoomKind::Storage]
            }
            IndoorActivity::Healing => &[RoomKind::Ward, RoomKind::Apothecary, RoomKind::Common],
            IndoorActivity::Shopping => &[RoomKind::Stall, RoomKind::Meeting, RoomKind::Common],
            IndoorActivity::Socializing => {
                &[RoomKind::Meeting, RoomKind::Common, RoomKind::HearthRoom]
            }
            IndoorActivity::Farming => &[RoomKind::Field, RoomKind::Storage],
            IndoorActivity::LaunchPrep => &[RoomKind::LaunchPad, RoomKind::ControlRoom],
            IndoorActivity::Observing | IndoorActivity::Stealing => {
                &[RoomKind::Study, RoomKind::Common, RoomKind::Storage]
            }
        };
        for kind in preferred {
            if let Some(room) = self.rooms.iter().find(|r| r.kind == *kind) {
                return Some(room);
            }
        }
        self.rooms.first()
    }
}

fn place_furniture(
    out: &mut Vec<Furniture>,
    room_id: u16,
    kinds: &[FurnitureKind],
    x: f32,
    y: f32,
    w: f32,
    h: f32,
) {
    for (i, kind) in kinds.iter().enumerate() {
        let col = (i % 2) as f32;
        let row = (i / 2) as f32;
        out.push(Furniture {
            room_id,
            kind: *kind,
            x: x + w * (0.24 + col * 0.48),
            y: y + h * (0.22 + (row * 0.28).min(0.56)),
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndoorActivity {
    Resting,
    Sleeping,
    Cooking,
    Studying,
    Reading,
    Working,
    Crafting,
    Researching,
    Healing,
    Shopping,
    Socializing,
    Farming,
    LaunchPrep,
    Observing,
    Stealing,
}

impl IndoorActivity {
    pub fn name(self) -> &'static str {
        match self {
            IndoorActivity::Resting => "resting",
            IndoorActivity::Sleeping => "sleeping",
            IndoorActivity::Cooking => "cooking",
            IndoorActivity::Studying => "studying",
            IndoorActivity::Reading => "reading",
            IndoorActivity::Working => "working",
            IndoorActivity::Crafting => "crafting",
            IndoorActivity::Researching => "researching",
            IndoorActivity::Healing => "healing",
            IndoorActivity::Shopping => "trading",
            IndoorActivity::Socializing => "socialising",
            IndoorActivity::Farming => "farming",
            IndoorActivity::LaunchPrep => "preparing launch",
            IndoorActivity::Observing => "observing covertly",
            IndoorActivity::Stealing => "stealing knowledge",
        }
    }
}

#[derive(Clone, Debug)]
pub struct InteriorOccupant {
    pub being_id: u64,
    pub name: String,
    pub role: CitizenRole,
    pub activity: IndoorActivity,
    pub room_id: u16,
    pub room_kind: RoomKind,
    pub local_x: f32,
    pub local_y: f32,
    pub covert: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicEventKind {
    Birth,
    Celebration,
    Gathering,
    Speech,
    Festival,
}

impl PublicEventKind {
    pub fn name(self) -> &'static str {
        match self {
            PublicEventKind::Birth => "Birth",
            PublicEventKind::Celebration => "Celebration",
            PublicEventKind::Gathering => "Gathering",
            PublicEventKind::Speech => "Speech",
            PublicEventKind::Festival => "Festival",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            PublicEventKind::Birth => "👶",
            PublicEventKind::Celebration => "🎉",
            PublicEventKind::Gathering => "👥",
            PublicEventKind::Speech => "🗣",
            PublicEventKind::Festival => "🎊",
        }
    }
}

#[derive(Clone, Debug)]
pub struct PublicEvent {
    pub id: u32,
    pub tribe_id: u32,
    pub kind: PublicEventKind,
    pub x: f32,
    pub y: f32,
    pub year: f64,
    pub remaining_days: f32,
    pub total_days: f32,
    pub attendees: usize,
    pub speaker_id: Option<u64>,
    pub speaker_name: Option<String>,
    pub topic: Concept,
    pub joy: f32,
    pub description: String,
}

impl PublicEvent {
    pub fn active(&self) -> bool {
        self.remaining_days > 0.0
    }
}

#[derive(Clone, Debug)]
pub struct ElectionResult {
    pub year: f64,
    pub winner_id: u64,
    pub winner_archetype: &'static str,
    pub votes_provider: u32,
    pub votes_scholar: u32,
    pub votes_protector: u32,
    pub turnout: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TradeCargo {
    Food,
    Ore,
    Goods,
}

impl TradeCargo {
    pub fn name(self) -> &'static str {
        match self {
            TradeCargo::Food => "Food",
            TradeCargo::Ore => "Ore",
            TradeCargo::Goods => "Goods",
        }
    }
}

#[derive(Clone, Debug)]
pub struct PendingOffer {
    pub from_tribe: u32,
    pub to_tribe: u32,
    pub value: i16,
    pub topic: Concept,
    pub created_day: f64,
}

#[derive(Clone, Debug)]
pub struct TradeCaravan {
    pub id: u32,
    pub from_tribe: u32,
    pub to_tribe: u32,
    pub from_name: String,
    pub to_name: String,
    pub cargo: TradeCargo,
    pub amount: f32,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub walk_phase: f32,
    pub knowledge_bit: u16,
    /// How this caravan really moves its load. Decided by what the origin
    /// tribe has worked out, never by the era label.
    pub mode: HaulStage,
}

#[derive(Clone, Debug)]
pub struct Tribe {
    pub id: u32,
    pub name: String,
    pub culture: CultureStyle,
    pub color: [u8; 3],
    pub center_x: f32,
    pub center_y: f32,
    pub territory_radius: f32,
    pub founded_year: f64,

    pub member_count: usize,
    pub gov_type: GovType,
    pub policy: TribePolicy,
    pub leader_id: Option<u64>,
    pub approval: f32,
    pub tax_rate: f32,
    pub election_timer_days: f32,
    pub last_election: Option<ElectionResult>,

    pub food_stock: f32,
    pub wood_stock: f32,
    pub ore_stock: f32,
    pub goods_stock: f32,
    pub materials: f32,
    /// Legacy individual-knowledge cache. Books, teaching and the UI still use
    /// these bits, but they never authorise an era, a building tier or a
    /// launch. The authoritative institutional DAG is `tech`.
    pub known_discoveries: u16,
    pub archived_discoveries: u16,
    pub tech: TechState,
    /// Cached derived era. Recomputed every tick from `tech` plus the
    /// operational institutions in this village.
    pub era: TechEra,
    pub tools_crafted: u32,
    pub buildings: Vec<Building>,
    pub farms: u16,
    pub clinics: u16,
    pub schools: u16,
    pub workshops: u16,
    pub labs: u16,
    pub markets: u16,
    pub has_launchpad: bool,
    pub language: TribeLanguage,
}

impl Tribe {
    /// Count only completed, operational buildings of a kind. Planned sites do
    /// not satisfy technology gates.
    pub fn operational_buildings(&self, kind: BuildingKind) -> u16 {
        self.buildings
            .iter()
            .filter(|b| b.kind == kind && b.is_operational())
            .count() as u16
    }

    /// Real institutional snapshot used by the technology DAG. Literacy is
    /// supplied by the caller from living citizens.
    pub fn tech_context(&self, literacy: f32) -> TechContext {
        let schools = self.operational_buildings(BuildingKind::Academy);
        let universities = self.operational_buildings(BuildingKind::Lab);
        let workshops = self.operational_buildings(BuildingKind::Workshop);
        let clinics = self.operational_buildings(BuildingKind::Clinic);
        let farms = self.operational_buildings(BuildingKind::FarmPlot);
        let launchpads = self.operational_buildings(BuildingKind::Launchpad);
        TechContext {
            population: self.member_count,
            schools,
            universities,
            workshops,
            clinics,
            farms,
            launchpads,
            literacy: literacy.clamp(0.0, 1.0),
            materials: self.materials,
            goods: self.goods_stock,
            industry_score: TechContext::industry_score(
                workshops,
                universities,
                self.goods_stock,
                self.ore_stock,
            ),
        }
    }

    /// Spaceflight requires the complete DAG and operational launch
    /// infrastructure, not an era label or a legacy discovery bit.
    pub fn launch_ready(&self) -> bool {
        let ctx = self.tech_context(1.0);
        self.tech.permits_launch(&ctx)
            && self.operational_buildings(BuildingKind::Launchpad) > 0
    }

    /// Materials already promised to construction queues but not yet
    /// physically delivered. These are still in the treasury.
    pub fn materials_committed(&self) -> f32 {
        self.buildings
            .iter()
            .filter(|b| b.construction_left > 0.0 || b.upgrade_to.is_some())
            .map(|b| b.stockpile.pending())
            .sum()
    }

    /// Treasury materials that are not already earmarked for a site queue.
    pub fn materials_available(&self) -> f32 {
        (self.materials - self.materials_committed()).max(0.0)
    }
}

const TRIBE_PREFIXES: [&str; 16] = [
    "Aur", "Kael", "Sol", "Vey", "Zor", "Nuv", "Tal", "Ori", "Bel", "Myr", "Cal", "Eld", "Syr",
    "Thal", "Kor", "Lum",
];
const TRIBE_SUFFIXES: [&str; 12] = [
    "ia", "or", "is", "ra", "ath", "ai", "on", "en", "os", "um", "ar", "ea",
];

pub struct CivilizationSystem {
    pub tribes: Vec<Tribe>,
    pub caravans: Vec<TradeCaravan>,
    pub civ_log: VecDeque<String>,
    pub trade_log: VecDeque<String>,
    next_tribe_id: u32,
    next_building_id: u32,
    next_caravan_id: u32,
    check_cooldown_days: f32,
    caravan_spawn_cooldown: f32,
    rng: StdRng,
    pub highest_era: TechEra,
    pub total_elections_held: u64,
    pub total_tools_crafted: u64,
    pub total_homes_built: u64,
    pub total_caravan_trades: u64,
    pub total_goods_manufactured: u64,
    pub relations: Vec<TribeRelation>,
    pub social_stats: SocialStats,
    pub social_log: VecDeque<String>,
    pub pending_offers: Vec<PendingOffer>,
    social_cooldown: f32,
    last_utterance: Option<Utterance>,
    /// Physical books, shelves and scribes. Knowledge survives only if it is
    /// written into a library and that library survives.
    pub knowledge: KnowledgeWorld,
    pub economy: Economy,
    /// Roads, utilities, vehicles and physical transport networks.
    pub infrastructure: InfrastructureSystem,
    /// Derived settlement electricity: generation from real workshops, demand
    /// per building and coverage through streets/adjacency. Rebuilt every tick
    /// from authoritative state and deliberately not part of the save stream.
    pub power: PowerGrid,
    /// Derived powered street lamps. Rebuilt from the road field and `power`
    /// after every electricity refresh; never saved and never authoritative.
    pub street_lamps: Vec<StreetLamp>,
    /// Emergent, need-driven transport inventions (travois, wheel, cart...).
    pub transport: TransportSystem,
    /// Persistent crop fields, soils, herds, breeds and barn storage.
    pub agri: Agriculture,
    pub institutions: Institutions,
    /// Minimal shared cutaway layouts for every completed building.
    pub interiors: Vec<BuildingInterior>,
    pub espionage: EspionageSystem,
    pub public_events: Vec<PublicEvent>,
    pub event_log: VecDeque<String>,
    pub media: MediaSystem,
    /// Beliefs, rites, festivals, art and sacred sites. Real environment and
    /// event pressures drive every belief; nothing is scripted.
    pub culture: CultureSystem,
    /// Emergent religious and philosophical movements layered over culture:
    /// doctrines, real adherents, conversion, schism and identity.
    pub faith: FaithSystem,
    /// Classes, land and rent, migration, crime and social mobility.
    pub society: SocietySystem,
    /// Derived government ladder and last profile snapshot per tribe. Profiles
    /// are rebuilt from real buildings/citizens every step; this is not a
    /// second source of truth.
    pub civ_requirements: CivRequirementsState,
    next_event_id: u32,
    event_cooldown_days: f32,
    public_rng: StdRng,
    /// Year of the last completed step, used by out-of-band actions such as
    /// demolition so their remnants get a sensible timestamp.
    last_year: f64,
    /// Rotating cursor for the amortised door-connector pass. In-memory only:
    /// it merely decides which few buildings are examined next.
    road_access_cursor: usize,
    /// Settlements removed because their last member died or left. Consumed by
    /// `Simulation` for the afterlife chronicle. In-memory only, bounded, and
    /// deliberately outside the save stream.
    pub recent_extinctions: VecDeque<TribeFall>,
}

impl CivilizationSystem {
    pub fn new(seed: u64) -> Self {
        Self {
            tribes: Vec::new(),
            caravans: Vec::new(),
            civ_log: VecDeque::with_capacity(30),
            trade_log: VecDeque::with_capacity(30),
            next_tribe_id: 1,
            next_building_id: 1,
            next_caravan_id: 1,
            check_cooldown_days: 8.0,
            caravan_spawn_cooldown: 16.0,
            rng: StdRng::seed_from_u64(seed ^ 0xC1B1_1124),
            highest_era: TechEra::StoneAndFire,
            total_elections_held: 0,
            total_tools_crafted: 0,
            total_homes_built: 0,
            total_caravan_trades: 0,
            total_goods_manufactured: 0,
            relations: Vec::new(),
            social_stats: SocialStats::default(),
            social_log: VecDeque::with_capacity(40),
            pending_offers: Vec::new(),
            social_cooldown: 2.0,
            last_utterance: None,
            knowledge: KnowledgeWorld::new(),
            economy: Economy::new(seed),
            infrastructure: InfrastructureSystem::new(seed ^ 0x1F7A_5EED),
            power: PowerGrid::default(),
            street_lamps: Vec::new(),
            transport: TransportSystem::new(seed),
            agri: Agriculture::new(seed ^ 0xA6C1_2026),
            institutions: Institutions::new(seed),
            interiors: Vec::new(),
            espionage: EspionageSystem::new(seed ^ 0xE5B1_0A6E),
            public_events: Vec::new(),
            event_log: VecDeque::with_capacity(48),
            media: MediaSystem::new(seed),
            culture: CultureSystem::new(seed ^ 0xC0DE_C01E),
            faith: FaithSystem::new(seed ^ 0xFA17_2026),
            society: SocietySystem::new(seed ^ 0x5C1E_7A9B),
            civ_requirements: CivRequirementsState::default(),
            next_event_id: 1,
            event_cooldown_days: 3.0,
            public_rng: StdRng::seed_from_u64(seed ^ 0xF3E5_71A2),
            last_year: 0.0,
            road_access_cursor: 0,
            recent_extinctions: VecDeque::with_capacity(2),
        }
    }

    /// Index of the village whose research the player is steering: the
    /// explicitly selected village when it still exists, otherwise the
    /// largest (leading) tribe. This is the only tribe the UI may re-target.
    pub fn research_focus_index(&self, selected_tribe: Option<u32>) -> Option<usize> {
        if let Some(id) = selected_tribe {
            if let Some(idx) = self.tribes.iter().position(|t| t.id == id) {
                return Some(idx);
            }
        }
        self.tribes
            .iter()
            .enumerate()
            .max_by_key(|(_, t)| t.member_count)
            .map(|(idx, _)| idx)
    }

    /// The selected/leading tribe and the technology snapshot the player is
    /// looking at. `literacy` comes from living citizens; the UI passes its own
    /// estimate so the panel matches what the settlement can actually do.
    pub fn research_focus(
        &self,
        selected_tribe: Option<u32>,
        literacy: f32,
    ) -> Option<(&Tribe, TechContext)> {
        let idx = self.research_focus_index(selected_tribe)?;
        let tribe = self.tribes.get(idx)?;
        Some((tribe, tribe.tech_context(literacy)))
    }

    /// Give the selected/leading tribe a player research order. The DAG gate
    /// lives in [`TechState::set_research_target`]; every other tribe keeps
    /// automatic research selection because it never receives a target.
    pub fn set_player_research_target(
        &mut self,
        selected_tribe: Option<u32>,
        id: TechId,
        literacy: f32,
    ) -> Result<u32, ResearchTargetError> {
        let idx = self
            .research_focus_index(selected_tribe)
            .ok_or(ResearchTargetError::Blocked {
                id,
                missing: Vec::new(),
            })?;
        let tribe = self.tribes.get_mut(idx).ok_or(ResearchTargetError::Blocked {
            id,
            missing: Vec::new(),
        })?;
        let ctx = tribe.tech_context(literacy);
        tribe.tech.set_research_target(id, &ctx)?;
        Ok(tribe.id)
    }

    /// Drop the player order for the selected/leading tribe, returning it to
    /// automatic research selection. Other tribes are untouched.
    pub fn clear_player_research_target(&mut self, selected_tribe: Option<u32>) {
        if let Some(idx) = self.research_focus_index(selected_tribe) {
            if let Some(tribe) = self.tribes.get_mut(idx) {
                tribe.tech.clear_research_target();
            }
        }
    }

    fn push_log(&mut self, year: f64, msg: String) {
        if self.civ_log.len() >= 28 {
            self.civ_log.pop_front();
        }
        self.civ_log.push_back(format!("[Yr {:.1}] {}", year, msg));
    }

    /// Append a message produced by a sibling system (espionage, media) to
    /// the settlement chronicle without making `push_log` public.
    pub fn push_external_log(&mut self, year: f64, msg: String) {
        self.push_log(year, msg);
    }

    fn push_trade_log(&mut self, year: f64, msg: String) {
        if self.trade_log.len() >= 28 {
            self.trade_log.pop_front();
        }
        self.trade_log
            .push_back(format!("[Yr {:.1}] {}", year, msg));
    }

    /// Numbers-only legal snapshot for UI/telemetry. Returns `None` for a tribe
    /// that no longer exists.
    pub fn legal_readout(&self, tribe_id: u32) -> Option<LegalReadout> {
        self.tribes
            .iter()
            .any(|t| t.id == tribe_id)
            .then(|| self.institutions.law.readout(tribe_id))
    }

    pub fn legal_readouts(&self) -> Vec<LegalReadout> {
        self.tribes
            .iter()
            .map(|t| self.institutions.law.readout(t.id))
            .collect()
    }

    /// Build the per-village agriculture view. Only finished farm plots are
    /// fields; a plot under construction cannot produce.
    fn build_agri_inputs(&self) -> Vec<TribeAgriInput> {
        self.tribes
            .iter()
            .map(|t| {
                let farms = t
                    .buildings
                    .iter()
                    .filter(|b| b.kind == BuildingKind::FarmPlot && b.construction_left <= 0.0)
                    .map(|b| FarmSite {
                        id: b.id,
                        x: b.x,
                        y: b.y,
                    })
                    .collect();
                let barns = t
                    .buildings
                    .iter()
                    .filter(|b| b.kind == BuildingKind::Barn && b.construction_left <= 0.0)
                    .count() as u16;
                TribeAgriInput {
                    tribe_id: t.id,
                    center_x: t.center_x,
                    center_y: t.center_y,
                    population: t.member_count as u32,
                    era: t.era as usize as u8,
                    has_agriculture: (t.known_discoveries
                        & (Discovery::Agriculture as u16))
                        != 0,
                    farms,
                    barns,
                    food_stock: t.food_stock,
                }
            })
            .collect()
    }

    pub fn step(
        &mut self,
        planet: &mut Planet,
        beings: &mut BeingsWorld,
        underground: &mut UndergroundWorld,
        dt_days: f32,
        year: f64,
        remnants: &mut RemnantsSystem,
    ) {
        if dt_days <= 0.0 || beings.len() == 0 {
            return;
        }
        self.last_year = year;
        // Physical schools and books are the live culture layer's archive.
        // The union of the tribes' archived discoveries is the only source of
        // preserved skills, so a carrier's death really can be a loss when no
        // institution holds a copy.
        let archive_mask = self
            .tribes
            .iter()
            .fold(0u16, |mask, tribe| mask | tribe.archived_discoveries);
        beings.sync_cultural_archive(archive_mask);

        // 1. Scan for clusters to found organic Villages
        self.check_cooldown_days -= dt_days;
        if self.check_cooldown_days <= 0.0 && self.tribes.len() < 22 {
            self.check_cooldown_days = 14.0;
            self.try_found_tribe(planet, beings, year);
        }

        // Every completed Academy/Lab gets a physical shelf. Libraries vanish
        // with their building; books do not float in an abstract tech counter.
        for t in &self.tribes {
            self.knowledge.sync_libraries(t.id, &t.buildings);
        }
        self.sync_interiors();

        // 2. Sync membership & assign Homes inside villages
        for t in &mut self.tribes {
            t.member_count = 0;
            for b in &mut t.buildings {
                b.residents = 0;
                b.workers = 0;
                for room in &mut b.rooms {
                    room.occupants = 0;
                }
            }
        }

        let n = beings.len();
        // Stable lookups for the membership pass. Both maps are built once
        // from the current tribe/building lists instead of rescanning them for
        // every citizen; the matched rows and iteration order are unchanged.
        let tribe_index: std::collections::HashMap<u32, usize> = self
            .tribes
            .iter()
            .enumerate()
            .map(|(index, t)| (t.id, index))
            .collect();
        let building_index: std::collections::HashMap<(u32, u32), (usize, usize)> = self
            .tribes
            .iter()
            .enumerate()
            .flat_map(|(ti, t)| {
                t.buildings
                    .iter()
                    .enumerate()
                    .map(move |(bi, b)| ((t.id, b.id), (ti, bi)))
            })
            .collect();
        for i in 0..n {
            // Remember where this person came from so joining a new tribe can
            // leave a visible migration trail instead of a silent teleport.
            let previous_tribe = beings.tribe_id[i];
            let previous_center = previous_tribe.and_then(|id| {
                self.tribes
                    .iter()
                    .find(|t| t.id == id)
                    .map(|t| (t.center_x, t.center_y))
            });
            if let Some(tid) = beings.tribe_id[i] {
                if let Some(&t_idx) = tribe_index.get(&tid) {
                    let dx = SpatialGrid::wrapped_dx(beings.x[i], self.tribes[t_idx].center_x);
                    let dy = beings.y[i] - self.tribes[t_idx].center_y;
                    if dx * dx + dy * dy <= (self.tribes[t_idx].territory_radius * 2.2).powi(2) {
                        self.tribes[t_idx].member_count += 1;
                    } else {
                        beings.tribe_id[i] = None;
                        beings.home_id[i] = None;
                        beings.work_id[i] = None;
                        beings.mine_entrance[i] = None;
                        beings.leave_building(i);
                    }
                } else {
                    beings.tribe_id[i] = None;
                    beings.home_id[i] = None;
                    beings.work_id[i] = None;
                    beings.mine_entrance[i] = None;
                    beings.leave_building(i);
                }
            }

            if beings.tribe_id[i].is_none() {
                for t in &mut self.tribes {
                    let dx = SpatialGrid::wrapped_dx(beings.x[i], t.center_x);
                    let dy = beings.y[i] - t.center_y;
                    if dx * dx + dy * dy <= t.territory_radius * t.territory_radius {
                        beings.tribe_id[i] = Some(t.id);
                        beings.culture[i] = t.culture;
                        beings.adopt_tribe_language(i, &t.language);
                        t.member_count += 1;
                        if let Some(from) = previous_center {
                            if previous_tribe != Some(t.id) {
                                remnants.record_migration(
                                    from,
                                    (t.center_x, t.center_y),
                                    1,
                                    year,
                                );
                            }
                        }
                        beings.add_bio(i, year, format!("Settled in {}", t.name));
                        break;
                    }
                }
            }

            if let Some(tid) = beings.tribe_id[i] {
                if let Some(t) =
                    tribe_index.get(&tid).and_then(|&ti| self.tribes.get_mut(ti))
                {
                    let mut valid_home = false;
                    if let Some(hid) = beings.home_id[i] {
                        if let Some(&(_, bi)) = building_index.get(&(tid, hid)) {
                            if let Some(b) = t.buildings.get_mut(bi) {
                                if b.kind.is_home() && b.is_operational() {
                                    b.residents += 1;
                                    valid_home = true;
                                    let (hx, hy) = b.entry_point();
                                    beings.home_x[i] = hx;
                                    beings.home_y[i] = hy;
                                }
                            }
                        }
                    }
                    if !valid_home {
                        beings.home_id[i] = None;
                        // Family co-residence: a partner's or parent's occupied
                        // home is preferred before any empty house, so real
                        // families actually live together.
                        let preferred = beings.preferred_family_home(i);
                        let candidate = preferred
                            .and_then(|hid| {
                                t.buildings.iter().position(|bld| {
                                    bld.id == hid
                                        && bld.kind.is_home()
                                        && bld.is_operational()
                                        && bld.residents < bld.kind.home_capacity()
                                })
                            })
                            .or_else(|| {
                                t.buildings.iter().position(|bld| {
                                    bld.kind.is_home()
                                        && bld.is_operational()
                                        && bld.residents < bld.kind.home_capacity()
                                })
                            });
                        if let Some(pos) = candidate {
                            let b = &mut t.buildings[pos];
                            b.residents += 1;
                            beings.home_id[i] = Some(b.id);
                            // Citizens path to the door, then transition inside.
                            let (hx, hy) = b.entry_point();
                            beings.home_x[i] = hx;
                            beings.home_y[i] = hy;
                        }
                    }
                }
            }
        }

        // Recount members from the authoritative being rows. Births, deaths and
        // migrations mutate `tribe_id` outside the join/leave increments, so a
        // stale `member_count` could retire a settlement that is still alive
        // (this happened once realistic births stopped adding bodies directly).
        {
            let mut counts: std::collections::BTreeMap<u32, usize> =
                std::collections::BTreeMap::new();
            for i in 0..beings.len() {
                if let Some(tid) = beings.tribe_id[i] {
                    *counts.entry(tid).or_insert(0) += 1;
                }
            }
            for t in &mut self.tribes {
                t.member_count = *counts.get(&t.id).unwrap_or(&0);
            }
        }

        // A vanished tribe must not leave phantom building reservations, but
        // it must leave evidence: every structure becomes a ruin and the
        // settlement is reported to the aftermath chronicle.
        self.retire_extinct_tribes(planet, year, remnants);
        let live_tribe_ids: Vec<u32> = self.tribes.iter().map(|t| t.id).collect();
        self.knowledge.retain_tribes(&live_tribe_ids);
        self.civ_requirements.retain(&live_tribe_ids);

        let mut logs: Vec<String> = Vec::new();
        let mut new_highest = self.highest_era;
        let mut econ_inputs: Vec<TribeEconomyInput> = Vec::with_capacity(self.tribes.len());
        let mut society_inputs: Vec<SocietyInputs> = Vec::with_capacity(self.tribes.len());
        let mut class_inputs: Vec<TribeSocietyInput> = Vec::with_capacity(self.tribes.len());
        // Elections must not silently overwrite a dictatorship installed by
        // the institutions layer.
        let authoritarian: Vec<u32> = self
            .institutions
            .polities
            .iter()
            .filter(|(_, p)| p.regime.is_authoritarian())
            .map(|(id, _)| *id)
            .collect();

        // Real agriculture: fields, soils, herds and barns advance before the
        // village food balance is evaluated. Yields are physical products,
        // not a function of an abstract `farms` counter.
        let agri_inputs = self.build_agri_inputs();
        let agri_report = self.agri.step(planet, dt_days, year, &agri_inputs);
        let agri_outputs: Vec<AgriOutput> = agri_report.outputs;
        for event in agri_report.events {
            logs.push(format!("🌾 {}", event.message));
        }

        // Political consequences are fixed for this tick and applied to real
        // flows below: food entering the larder, tax collected, construction
        // labour, approval and war mobilisation.
        let policy_effects: HashMap<u32, crate::sim::institutions::PolicyEffects> = self
            .tribes
            .iter()
            .map(|t| (t.id, self.institutions.policy_effects(t.id, t.policy)))
            .collect();

        for t in &mut self.tribes {
            let pop = t.member_count as f32;
            t.territory_radius = (34.0 + pop.sqrt() * 3.6).clamp(34.0, 82.0);

            let mut members: Vec<usize> = Vec::new();
            let mut sick_in_tribe = 0usize;
            let mut hungry_in_tribe = 0usize;
            let mut homeless_count = 0usize;
            let mut sum_complexity = 0.0_f32;
            let mut sum_education = 0.0_f32;
            let mut living_disc_union = 0_u16;
            let mut society_members: Vec<SocietyMemberInput> = Vec::new();
            let mut employed_in_tribe = 0_u32;

            for i in 0..n {
                if beings.tribe_id[i] == Some(t.id) {
                    members.push(i);
                    living_disc_union |= beings.discoveries[i];
                    if beings.infection_strain[i].is_some() {
                        sick_in_tribe += 1;
                    }
                    if beings.energy[i] < beings.max_energy[i] * 0.45 {
                        hungry_in_tribe += 1;
                    }
                    if beings.home_id[i].is_none() {
                        homeless_count += 1;
                    }
                    sum_complexity += beings.brains[i].complexity_score();
                    sum_education += beings.education_level[i];
                    society_members.push(SocietyMemberInput {
                        id: beings.ids[i],
                        wealth: beings.wealth[i],
                        education: beings.education_level[i],
                        role: beings.role[i],
                        energy_ratio: if beings.max_energy[i] > 0.0 {
                            beings.energy[i] / beings.max_energy[i]
                        } else {
                            0.0
                        },
                        homeless: beings.home_id[i].is_none(),
                    });
                    if beings.work_id[i].is_some() {
                        employed_in_tribe += 1;
                    }
                }
            }
            if members.is_empty() {
                continue;
            }
            let avg_comp = sum_complexity / members.len() as f32;
            let avg_education = sum_education / members.len() as f32;
            let literacy = (0.15 + avg_education * 0.85).clamp(0.0, 1.0);
            let effects = policy_effects.get(&t.id).copied().unwrap_or_default();

            // Real Cultural Knowledge: books are the long-term archive. An
            // Academy preserves only oral basics without physical copies.
            let book_archive = self.knowledge.archive_mask(t.id, &t.language);
            let oral_archive = if t.schools > 0 {
                living_disc_union & ORAL_TRADITION_MASK
            } else {
                0
            };
            t.archived_discoveries = book_archive | oral_archive;
            let prev_era = t.era;
            t.known_discoveries = living_disc_union | t.archived_discoveries;
            // Era is a function of completed institutional technology plus the
            // schools, laboratories, workshops and launch site that really
            // exist. It is not a lookup of the highest discovery bit.
            let tech_ctx = t.tech_context(literacy);
            t.era = t.tech.era(&tech_ctx);
            if t.era > new_highest {
                new_highest = t.era;
            }
            if t.era > prev_era {
                logs.push(format!("{} reached Era {}!", t.name, t.era.name()));
                // Repave the settlement: the plan keeps its geometry (the seed
                // comes from the centre), but the avenue and its cross streets
                // widen and take the new era's surface material.
                crate::sim::streets::paint_settlement_streets(planet, t.center_x, t.center_y, t.era);
            } else if t.era < prev_era {
                logs.push(format!(
                    "⚠ Dark Age in {} (lost institutions or technology!)",
                    t.name
                ));
            }

            // Emergent Citizen Roles & Real Physical Academy Schooling Assignments.
            // Every completed workplace is a real destination: citizens walk
            // there, and the interior view can show them working.
            let school_buildings: Vec<(u32, f32, f32)> = t
                .buildings
                .iter()
                .filter(|b| {
                    b.construction_left <= 0.0
                        && matches!(b.kind, BuildingKind::Academy | BuildingKind::Lab)
                })
                .map(|b| (b.id, b.x, b.y))
                .collect();
            let workshop_buildings: Vec<(u32, f32, f32)> = t
                .buildings
                .iter()
                .filter(|b| b.construction_left <= 0.0 && b.kind == BuildingKind::Workshop)
                .map(|b| (b.id, b.x, b.y))
                .collect();
            let clinic_buildings: Vec<(u32, f32, f32)> = t
                .buildings
                .iter()
                .filter(|b| b.construction_left <= 0.0 && b.kind == BuildingKind::Clinic)
                .map(|b| (b.id, b.x, b.y))
                .collect();
            let farm_buildings: Vec<(u32, f32, f32)> = t
                .buildings
                .iter()
                .filter(|b| b.construction_left <= 0.0 && b.kind == BuildingKind::FarmPlot)
                .map(|b| (b.id, b.x, b.y))
                .collect();
            let market_buildings: Vec<(u32, f32, f32)> = t
                .buildings
                .iter()
                .filter(|b| b.construction_left <= 0.0 && b.kind == BuildingKind::Market)
                .map(|b| (b.id, b.x, b.y))
                .collect();
            let launch_buildings: Vec<(u32, f32, f32)> = t
                .buildings
                .iter()
                .filter(|b| b.construction_left <= 0.0 && b.kind == BuildingKind::Launchpad)
                .map(|b| (b.id, b.x, b.y))
                .collect();
            let pick_near = |list: &[(u32, f32, f32)], x: f32, y: f32| -> Option<(u32, f32, f32)> {
                list.iter().copied().min_by(|a, b| {
                    let da = {
                        let dx = SpatialGrid::wrapped_dx(x, a.1);
                        let dy = y - a.2;
                        dx * dx + dy * dy
                    };
                    let db = {
                        let dx = SpatialGrid::wrapped_dx(x, b.1);
                        let dy = y - b.2;
                        dx * dx + dy * dy
                    };
                    da.total_cmp(&db).then_with(|| a.0.cmp(&b.0))
                })
            };
            let pick_work =
                |role: CitizenRole, hx: f32, hy: f32| -> Option<(u32, f32, f32)> {
                    match role {
                        CitizenRole::Scholar => pick_near(&school_buildings, hx, hy),
                        CitizenRole::Healer => pick_near(&clinic_buildings, hx, hy)
                            .or_else(|| pick_near(&farm_buildings, hx, hy)),
                        CitizenRole::Builder => pick_near(&workshop_buildings, hx, hy)
                            .or_else(|| pick_near(&launch_buildings, hx, hy))
                            .or_else(|| pick_near(&farm_buildings, hx, hy))
                            .or_else(|| pick_near(&market_buildings, hx, hy)),
                        CitizenRole::Forager => pick_near(&farm_buildings, hx, hy)
                            .or_else(|| pick_near(&market_buildings, hx, hy))
                            .or_else(|| pick_near(&workshop_buildings, hx, hy)),
                    }
                };
            // Homes are shared by families: the nearest school and the role's
            // workplace depend only on the home entrance, so resolving them
            // once per (home, role) serves every resident. Keys are real
            // building ids, so the cached rows are exactly the rows the old
            // per-citizen scan would have chosen.
            let mut school_pick_cache: std::collections::HashMap<u32, Option<(u32, f32, f32)>> =
                std::collections::HashMap::new();
            let mut work_pick_cache: std::collections::HashMap<
                (u32, u8),
                Option<(u32, f32, f32)>,
            > = std::collections::HashMap::new();
            let role_key = |role: CitizenRole| -> u8 {
                match role {
                    CitizenRole::Forager => 0,
                    CitizenRole::Builder => 1,
                    CitizenRole::Scholar => 2,
                    CitizenRole::Healer => 3,
                }
            };

            let hunger_ratio = hungry_in_tribe as f32 / members.len() as f32;
            let sick_ratio = sick_in_tribe as f32 / members.len() as f32;
            let construction_sites = t
                .buildings
                .iter()
                .filter(|b| b.construction_left > 0.0)
                .count() as f32;
            let mut sum_learn_goal = 0.0_f32;
            let mut sum_family_goal = 0.0_f32;
            let mut sum_wealth_goal = 0.0_f32;
            let mut sum_status_goal = 0.0_f32;
            let mut sum_survive_goal = 0.0_f32;
            let mut sum_explore_goal = 0.0_f32;
            for &m in &members {
                sum_learn_goal += beings.goal_weight_of(m, Goal::Learn);
                sum_family_goal += beings.goal_weight_of(m, Goal::Family);
                sum_wealth_goal += beings.goal_weight_of(m, Goal::Wealth);
                sum_status_goal += beings.goal_weight_of(m, Goal::Status);
                sum_survive_goal += beings.goal_weight_of(m, Goal::Survive);
                sum_explore_goal += beings.goal_weight_of(m, Goal::Explore);
            }
            let inv_members = 1.0 / members.len().max(1) as f32;
            let learned_learn_need = (sum_learn_goal * inv_members - 1.0).max(0.0);
            let learned_family_need = (sum_family_goal * inv_members - 1.0).max(0.0);
            let learned_wealth_need = (sum_wealth_goal * inv_members - 1.0).max(0.0);
            let learned_status_need = (sum_status_goal * inv_members - 1.0).max(0.0);
            let learned_survive_need = (sum_survive_goal * inv_members - 1.0).max(0.0);
            let learned_explore_need = (sum_explore_goal * inv_members - 1.0).max(0.0);

            for &m_idx in &members {
                beings.era[m_idx] = t.era;
                // School is an opportunity, chosen by proximity, not a
                // round-robin index. Attendance still comes from the being's
                // own autonomy plan.
                let school_pick = match beings.home_id[m_idx] {
                    Some(hid) => *school_pick_cache.entry(hid).or_insert_with(|| {
                        pick_near(
                            &school_buildings,
                            beings.home_x[m_idx],
                            beings.home_y[m_idx],
                        )
                    }),
                    None => pick_near(
                        &school_buildings,
                        beings.home_x[m_idx],
                        beings.home_y[m_idx],
                    ),
                };
                if let Some((_sid, ax, ay)) = school_pick {
                    beings.school_x[m_idx] = ax;
                    beings.school_y[m_idx] = ay;
                    beings.school_archive_mask[m_idx] = t.archived_discoveries;
                } else {
                    beings.school_archive_mask[m_idx] = 0;
                }

                // Occupation is a decision: learned practice and goals score
                // each role; real facilities and current community needs are
                // opportunity/urgency terms, never a fixed ladder.
                let learn_gap = (beings.school_archive_mask[m_idx] & !beings.discoveries[m_idx]) != 0;
                let has_clinic = !clinic_buildings.is_empty();
                let has_school = !school_buildings.is_empty();
                let has_workshop = !workshop_buildings.is_empty();
                let has_farm_or_market =
                    !farm_buildings.is_empty() || !market_buildings.is_empty();
                let mut best_role = CitizenRole::Forager;
                let mut best_role_score = f32::NEG_INFINITY;
                for role in crate::sim::autonomy::ALL_ROLES {
                    let mut score = beings.role_score_of(m_idx, role);
                    score += match role {
                        CitizenRole::Scholar => {
                            let mut s = 0.10 * beings.education_level[m_idx];
                            if has_school {
                                s += 0.28;
                            }
                            if learn_gap {
                                s += 0.20;
                            }
                            s + learned_learn_need * 0.45
                        }
                        CitizenRole::Healer => {
                            let mut s = sick_ratio * 0.70;
                            if has_clinic {
                                s += 0.22;
                            }
                            if (beings.discoveries[m_idx] & (Discovery::Herbalism as u16)) != 0 {
                                s += 0.15;
                            }
                            s
                        }
                        CitizenRole::Builder => {
                            let mut s = 0.10;
                            if construction_sites > 0.0 {
                                s += 0.30;
                            }
                            if beings.carried_mats[m_idx] > 2.5 || beings.build_intent[m_idx] {
                                s += 0.55;
                            }
                            if has_workshop {
                                s += 0.12;
                            }
                            s + learned_wealth_need * 0.25
                        }
                        CitizenRole::Forager => {
                            let mut s = hunger_ratio * 0.55;
                            if has_farm_or_market {
                                s += 0.18;
                            }
                            s + learned_family_need * 0.15
                        }
                    };
                    if score > best_role_score + 1e-5 {
                        best_role = role;
                        best_role_score = score;
                    }
                }
                beings.role[m_idx] = best_role;

                let work = if beings.age_days[m_idx] < 12.0 {
                    None
                } else {
                    let hx = beings.home_x[m_idx];
                    let hy = beings.home_y[m_idx];
                    match beings.home_id[m_idx] {
                        Some(hid) => *work_pick_cache
                            .entry((hid, role_key(best_role)))
                            .or_insert_with(|| pick_work(best_role, hx, hy)),
                        None => pick_work(best_role, hx, hy),
                    }
                };
                if let Some((wid, wx, wy)) = work {
                    beings.work_id[m_idx] = Some(wid);
                    beings.work_x[m_idx] = wx;
                    beings.work_y[m_idx] = wy;
                    beings.has_work_target[m_idx] = true;
                } else {
                    beings.work_id[m_idx] = None;
                    beings.has_work_target[m_idx] = false;
                }
            }

            // Assign real workplaces in non-home buildings. Assignments are
            // stable while the building exists and has a free slot.
            let work_slots: Vec<(u32, f32, f32, usize, BuildingKind)> = t
                .buildings
                .iter()
                .filter(|b| b.kind.is_workplace() && b.is_operational())
                .map(|b| {
                    let (wx, wy) = b.entry_point();
                    (b.id, wx, wy, b.kind.workplace_capacity(), b.kind)
                })
                .collect();
            let mut used_slots = vec![0usize; work_slots.len()];
            for &m_idx in &members {
                if let Some(wid) = beings.work_id[m_idx] {
                    if let Some(pos) = work_slots.iter().position(|s| s.0 == wid) {
                        if used_slots[pos] < work_slots[pos].3 {
                            used_slots[pos] += 1;
                            beings.work_x[m_idx] = work_slots[pos].1;
                            beings.work_y[m_idx] = work_slots[pos].2;
                            continue;
                        }
                    }
                    beings.work_id[m_idx] = None;
                }
            }
            for &m_idx in &members {
                if beings.work_id[m_idx].is_some() {
                    continue;
                }
                let role = beings.role[m_idx];
                let bx = beings.x[m_idx];
                let by = beings.y[m_idx];
                let mut chosen: Option<(usize, f32)> = None;
                for (pos, slot) in work_slots.iter().enumerate() {
                    if used_slots[pos] >= slot.3 {
                        continue;
                    }
                    // Compatibility is institutional (a clinic job needs a
                    // healer), not a human preference. Among compatible jobs
                    // the citizen takes the least costly commute; if none are
                    // compatible, the nearest vacancy is still better than
                    // idleness.
                    let fit = if role_fits_workplace(role, slot.4) {
                        4.0
                    } else {
                        1.0
                    };
                    let dx = SpatialGrid::wrapped_dx(bx, slot.1);
                    let dy = by - slot.2;
                    let commute = 1.0 / (1.0 + (dx * dx + dy * dy).sqrt() * 0.02);
                    let score = fit + commute;
                    if chosen.map(|c| score > c.1 + 1e-5).unwrap_or(true) {
                        chosen = Some((pos, score));
                    }
                }
                if let Some((pos, _)) = chosen {
                    used_slots[pos] += 1;
                    beings.work_id[m_idx] = Some(work_slots[pos].0);
                    beings.work_x[m_idx] = work_slots[pos].1;
                    beings.work_y[m_idx] = work_slots[pos].2;
                }
            }
            for (pos, slot) in work_slots.iter().enumerate() {
                if let Some(b) = t.buildings.iter_mut().find(|b| b.id == slot.0) {
                    b.workers = used_slots[pos];
                }
            }

            // Real school admission. Capacity comes from the physical Academy,
            // teachers from educated living Scholars, and students are chosen
            // deterministically. A citizen who cannot get a seat is not
            // enrolled, and a student who stops attending eventually drops out.
            let books = self.knowledge.volumes(t.id) as u32;
            let has_workshop = !workshop_buildings.is_empty();
            let has_clinic = !clinic_buildings.is_empty();
            let mut school_capacity: HashMap<u32, usize> = HashMap::new();
            let mut school_teachers: HashMap<u32, Vec<usize>> = HashMap::new();
            let mut school_students: HashMap<u32, Vec<usize>> = HashMap::new();
            let mut school_waiting: HashMap<u32, usize> = HashMap::new();
            for (sid, _, _) in &school_buildings {
                let cap = t
                    .buildings
                    .iter()
                    .find(|b| b.id == *sid)
                    .map(|b| classroom_capacity(&b.rooms, b.condition))
                    .unwrap_or(1);
                school_capacity.insert(*sid, cap);
                school_teachers.insert(*sid, Vec::new());
                school_students.insert(*sid, Vec::new());
                school_waiting.insert(*sid, 0);
            }

            let teacher_quality_for = |m: usize, ratio: f32| -> f32 {
                teacher_quality(
                    beings.education_level[m],
                    (beings.live_culture.best_for(m) / 100.0).clamp(0.0, 1.0),
                    beings.school_teaching_days[m],
                    ratio,
                )
            };

            let mut teacher_candidates: Vec<usize> = members
                .iter()
                .copied()
                .filter(|&m| {
                    beings.role[m] == CitizenRole::Scholar
                        && beings.age_days[m] >= 16.0 * 365.25
                        && beings.education_level[m] >= 0.20
                        && !beings.school_dropped_out[m]
                })
                .collect();
            teacher_candidates.sort_by(|&a, &b| {
                teacher_quality_for(b, 1.0)
                    .total_cmp(&teacher_quality_for(a, 1.0))
                    .then_with(|| beings.ids[a].cmp(&beings.ids[b]))
            });
            for m in teacher_candidates {
                let mut best: Option<(u32, f32)> = None;
                for (sid, sx, sy) in &school_buildings {
                    let cap = *school_capacity.get(sid).unwrap_or(&1);
                    let slots = (cap / 6).max(1);
                    let list = school_teachers.get(sid).map(|v| v.len()).unwrap_or(0);
                    if list >= slots {
                        continue;
                    }
                    let dx = SpatialGrid::wrapped_dx(beings.x[m], *sx);
                    let dy = beings.y[m] - *sy;
                    let d2 = dx * dx + dy * dy;
                    if best.map(|(_, bd)| d2 < bd).unwrap_or(true) {
                        best = Some((*sid, d2));
                    }
                }
                if let Some((sid, _)) = best {
                    school_teachers.entry(sid).or_default().push(m);
                }
            }

            // Clear last tick's admission before re-selecting. Remember who
            // already had a seat so returning students keep their priority.
            let previous_seats: HashMap<usize, u32> = members
                .iter()
                .filter_map(|&m| {
                    if beings.has_school_target[m] {
                        beings.school_building_id[m].map(|sid| (m, sid))
                    } else {
                        None
                    }
                })
                .collect();
            for &m in &members {
                beings.has_school_target[m] = false;
                beings.school_building_id[m] = None;
                beings.school_teacher_id[m] = None;
                beings.school_teacher_quality[m] = 0.0;
            }

            #[derive(Clone, Copy)]
            struct StudentCandidate {
                priority: u8,
                school_id: u32,
                member: usize,
                distance2: f32,
                quality: f32,
            }
            let mut candidates: Vec<StudentCandidate> = Vec::new();
            for &m in &members {
                if beings.school_dropped_out[m] {
                    continue;
                }
                let pick = match beings.home_id[m] {
                    Some(hid) => *school_pick_cache.entry(hid).or_insert_with(|| {
                        pick_near(&school_buildings, beings.home_x[m], beings.home_y[m])
                    }),
                    None => pick_near(&school_buildings, beings.x[m], beings.y[m]),
                };
                let Some((sid, sx, sy)) = pick else {
                    continue;
                };
                if school_teachers.get(&sid).map_or(false, |t| t.contains(&m)) {
                    continue;
                }
                let age_years = beings.age_days[m] / 365.25;
                if age_years < 6.0 {
                    continue;
                }
                let had_seat = previous_seats.get(&m) == Some(&sid);
                let archive_gap =
                    (beings.school_archive_mask[m] & !beings.discoveries[m]) != 0;
                let priority = if age_years < 18.0 {
                    5
                } else if had_seat {
                    4
                } else if beings.role[m] == CitizenRole::Scholar {
                    3
                } else if archive_gap {
                    2
                } else {
                    0
                };
                if priority == 0 {
                    continue;
                }
                let teacher_count = school_teachers.get(&sid).map(|v| v.len()).unwrap_or(0);
                let cap = *school_capacity.get(&sid).unwrap_or(&1);
                let ratio = if teacher_count == 0 {
                    cap as f32
                } else {
                    cap as f32 / teacher_count as f32
                };
                let quality = school_teachers
                    .get(&sid)
                    .and_then(|list| {
                        list.iter()
                            .map(|&t| teacher_quality_for(t, ratio))
                            .fold(None, |acc: Option<f32>, q| {
                                Some(acc.map_or(q, |a| a.max(q)))
                            })
                    })
                    .unwrap_or(0.0);
                let dx = SpatialGrid::wrapped_dx(beings.home_x[m], sx);
                let dy = beings.home_y[m] - sy;
                candidates.push(StudentCandidate {
                    priority,
                    school_id: sid,
                    member: m,
                    distance2: dx * dx + dy * dy,
                    quality,
                });
            }
            candidates.sort_by(|a, b| {
                b.priority
                    .cmp(&a.priority)
                    .then_with(|| a.distance2.total_cmp(&b.distance2))
                    .then_with(|| beings.ids[a.member].cmp(&beings.ids[b.member]))
            });
            for candidate in candidates {
                let sid = candidate.school_id;
                let cap = *school_capacity.get(&sid).unwrap_or(&1);
                let enrolled = school_students.get(&sid).map(|v| v.len()).unwrap_or(0);
                if enrolled >= cap {
                    *school_waiting.entry(sid).or_insert(0) += 1;
                    continue;
                }
                let m = candidate.member;
                let (sx, sy) = t
                    .buildings
                    .iter()
                    .find(|b| b.id == sid)
                    .map(|b| b.entry_point())
                    .unwrap_or((beings.school_x[m], beings.school_y[m]));
                beings.has_school_target[m] = true;
                beings.school_building_id[m] = Some(sid);
                beings.school_x[m] = sx;
                beings.school_y[m] = sy;
                beings.school_archive_mask[m] = t.archived_discoveries;
                beings.school_teacher_quality[m] = candidate.quality;
                beings.school_teacher_id[m] = school_teachers
                    .get(&sid)
                    .and_then(|list| list.first())
                    .map(|&teacher| beings.ids[teacher]);
                school_students.entry(sid).or_default().push(m);
            }

            let mut records: Vec<SchoolRecord> = Vec::new();
            for (sid, sx, sy) in &school_buildings {
                let cap = *school_capacity.get(sid).unwrap_or(&1) as u32;
                let teachers = school_teachers.get(sid).cloned().unwrap_or_default();
                let students = school_students.get(sid).cloned().unwrap_or_default();
                let enrolled = students.len() as u32;
                let attending = students
                    .iter()
                    .filter(|&&m| beings.studying_at_school[m])
                    .count() as u32;
                let mut avg = [0.0f32; crate::sim::schools::SUBJECT_COUNT];
                if !students.is_empty() {
                    for &m in &students {
                        for (slot, value) in avg.iter_mut().enumerate() {
                            *value += beings.school_curriculum[m][slot];
                        }
                    }
                    let inv = 1.0 / students.len() as f32;
                    for value in &mut avg {
                        *value *= inv;
                    }
                }
                let teacher_count = teachers.len();
                let ratio = if teacher_count == 0 {
                    cap as f32
                } else {
                    cap as f32 / teacher_count as f32
                };
                let quality = teachers
                    .iter()
                    .map(|&m| teacher_quality_for(m, ratio))
                    .fold(0.0f32, f32::max);
                let mut record = SchoolRecord::new(*sid, t.id, *sx, *sy);
                record.capacity = cap;
                record.enrolled = enrolled;
                record.attending = attending;
                record.waiting = *school_waiting.get(sid).unwrap_or(&0) as u32;
                record.teachers = teachers.iter().map(|&m| beings.ids[m]).collect();
                record.students = students.iter().map(|&m| beings.ids[m]).collect();
                record.teacher_quality = quality;
                record.books = books;
                record.avg_mastery = avg;
                record.curriculum =
                    Curriculum::for_school(books, has_workshop, has_clinic, quality, literacy);
                records.push(record);
            }
            beings.schools.replace_tribe(t.id, records, literacy);
            let school_effects = beings.schools.effects(t.id);

            // Medicine taught in the classroom is practised in the village:
            // graduates reduce recovery time and infection duration.
            if school_effects.health > 0.0 {
                let heal = 0.006 * school_effects.health * dt_days;
                for &m in &members {
                    if beings.health[m] < 1.0 {
                        beings.health[m] = (beings.health[m] + heal).min(1.0);
                    }
                    if beings.infection_days[m] > 0.0 {
                        beings.infection_days[m] =
                            (beings.infection_days[m] - 0.35 * school_effects.health * dt_days)
                                .max(0.0);
                    }
                }
            }

            // Drop stale interior references, then refresh room occupancy.
            for &m_idx in &members {
                if let Some(bid) = beings.inside_building[m_idx] {
                    let still_valid = t.buildings.iter().any(|b| b.id == bid);
                    let belongs =
                        beings.home_id[m_idx] == Some(bid) || beings.work_id[m_idx] == Some(bid);
                    if !still_valid || !belongs {
                        beings.leave_building(m_idx);
                    }
                }
            }
            for &m_idx in &members {
                if let Some(bid) = beings.inside_building[m_idx] {
                    if let Some(b) = t.buildings.iter_mut().find(|b| b.id == bid) {
                        if !b.rooms.is_empty() {
                            let ri = (beings.interior_room[m_idx] as usize).min(b.rooms.len() - 1);
                            b.rooms[ri].occupants = b.rooms[ri].occupants.saturating_add(1);
                        }
                    }
                }
            }

            // Construction: builders first haul material from the treasury to
            // the site queue, then spend labour. Nothing is deducted up front.
            let builders = members
                .iter()
                .filter(|&&m| beings.role[m] == CitizenRole::Builder)
                .count();
            let build_power = ((0.12
                + builders as f32 * 0.22
                + (members.len() as f32 * 0.01).min(0.2))
                * effects.construction
                * (1.0 + 0.30 * school_effects.construction))
                .min(2.8);
            let mut treasury = t.materials;
            for b in &mut t.buildings {
                if b.construction_left > 0.0 {
                    b.deliver_materials(&mut treasury, dt_days);
                }
            }
            if build_power > 0.01 {
                for b in &mut t.buildings {
                    if b.construction_left > 0.0 {
                        b.advance_construction(dt_days * build_power);
                    }
                }
            }
            for b in &mut t.buildings {
                if b.construction_left <= 0.0 && b.upgrade_to.is_none() {
                    let upkeep = 1.0 - 0.45 * school_effects.administration;
                    b.decay(dt_days * upkeep);
                    // Literate administrators keep records, schedules and
                    // maintenance gangs working; trained craftsmen repair
                    // ordinary wear instead of replacing whole structures.
                    if b.condition < 1.0 {
                        b.condition = (b.condition
                            + 0.0010 * school_effects.administration * dt_days
                            + 0.0015 * school_effects.construction * dt_days)
                            .min(1.0);
                    }
                }
            }
            t.materials = treasury.clamp(0.0, 4000.0);
            t.has_launchpad = t.operational_buildings(BuildingKind::Launchpad) > 0;

            // Citizens deposit part of their harvested Food / Wood / Ore / Materials into Village Treasury
            let era_mult = 1.0 + (t.era as usize as f32) * 0.25;
            let mut food_income = 0.0_f32;
            for &m_idx in &members {
                if beings.carried_mats[m_idx] > 4.0 {
                    let deposit = beings.carried_mats[m_idx] * 0.55;
                    beings.carried_mats[m_idx] -= deposit;
                    t.materials = (t.materials + deposit).min(4000.0);
                }
                if beings.wood_inv[m_idx] > 3.0 {
                    let w_dep = beings.wood_inv[m_idx] * 0.65;
                    beings.wood_inv[m_idx] -= w_dep;
                    t.wood_stock = (t.wood_stock + w_dep).min(4000.0);
                    t.materials = (t.materials + w_dep * 0.45).min(4000.0);
                    beings.wealth[m_idx] += w_dep * 0.30;
                }
                if beings.ore_inv[m_idx] > 3.0 {
                    let o_dep = beings.ore_inv[m_idx] * 0.65;
                    beings.ore_inv[m_idx] -= o_dep;
                    t.ore_stock = (t.ore_stock + o_dep).min(4000.0);
                    t.materials = (t.materials + o_dep * 0.55).min(4000.0);
                    beings.wealth[m_idx] += o_dep * 0.45;
                }
                if beings.food_inv[m_idx] > 3.0 {
                    let f_dep = beings.food_inv[m_idx] * 0.50;
                    beings.food_inv[m_idx] -= f_dep;
                    food_income += f_dep;
                    beings.wealth[m_idx] += f_dep * 0.20;
                }
                if beings.role[m_idx] == CitizenRole::Forager {
                    // Foragers eat from the actual biomass under their feet.
                    // No food is created from an abstract role label.
                    let eaten = planet.graze_at(beings.x[m_idx], beings.y[m_idx], 0.055 * dt_days);
                    food_income += eaten * 6.0;
                }
            }

            let mut larder_feed = 0.0_f32;
            if t.farms > 0 {
                // Farm buildings exist, but output comes from the fields and
                // herds owned by `self.agri`, not from this counter.
                let agri_out = agri_outputs
                    .iter()
                    .find(|o| o.tribe_id == t.id)
                    .copied()
                    .unwrap_or_default();
                food_income += agri_out.food;
                larder_feed = agri_out.feed_from_larder;
                let fibre = agri_out.fibre + agri_out.wool * 0.5 + agri_out.hides * 0.8;
                if fibre > 0.0 {
                    t.goods_stock = (t.goods_stock + fibre).min(4000.0);
                }
                self.economy.record_agricultural_supply(
                    t.id,
                    agri_out.food,
                    agri_out.fibre,
                    agri_out.wool,
                    agri_out.hides,
                );
            }
            // A capable, clean polity loses less of the harvest to spoilage,
            // diversion and failed distribution; a captured one loses more.
            t.food_stock =
                (t.food_stock + food_income * t.tax_rate * effects.food - larder_feed)
                    .max(0.0)
                    .min(4000.0);

            // Underground mines: real excavation by individual foragers,
            // finite ore veins, timber supports and a haul back to the
            // treasury. Nothing here spawns resources from a role label.
            if t.member_count >= 8 {
                let mut eid = underground.entrance_for_tribe(t.id).map(|e| e.id);
                if eid.is_none() {
                    if let Some((sx, sy)) = underground.pick_mine_site(
                        planet,
                        t.center_x,
                        t.center_y,
                        t.territory_radius * 0.75,
                        t.id as u64,
                    ) {
                        eid = underground.create_entrance(planet, sx, sy, t.id, year * 365.25);
                        if let Some(id) = eid {
                            if let Some(e) = underground.entrance(id) {
                                logs.push(format!(
                                    "{} opened a mine at ({}, {})",
                                    t.name, e.world_x, e.world_y
                                ));
                            }
                        }
                    }
                }
                if let Some(id) = eid {
                    let (ex, ey, rid) = underground
                        .entrance(id)
                        .map(|e| (e.world_x as f32, e.world_y as f32, e.region_id))
                        .unwrap_or((t.center_x, t.center_y, 0));
                    let mut assigned = 0usize;
                    let mut active_miners = 0usize;
                    for &m_idx in &members {
                        let keep = beings.mine_entrance[m_idx] == Some(id);
                        if keep {
                            assigned += 1;
                            let dx = SpatialGrid::wrapped_dx(beings.x[m_idx], ex);
                            let dy = beings.y[m_idx] - ey;
                            let at_mine = dx * dx + dy * dy <= 14.0 * 14.0
                                && beings.inside_building[m_idx].is_none();
                            if at_mine
                                && beings.energy[m_idx] > beings.max_energy[m_idx] * 0.16
                            {
                                active_miners += 1;
                                // A broken tool cannot dig. Working condition
                                // and learned tool skill decide the real rate.
                                let tool = 1.0 + 0.65 * beings.tool_power_at(m_idx);
                                let shift = dt_days.clamp(0.05, 1.5);
                                if let Some(out) =
                                    underground.dig_from_entrance(id, 1.35 * tool * shift)
                                {
                                    beings.energy[m_idx] =
                                        (beings.energy[m_idx] - 0.55 * shift).max(0.0);
                                    if out.completed {
                                        if beings.emote[m_idx] == ReactionEmote::None {
                                            beings.trigger_emote(
                                                m_idx,
                                                ReactionEmote::Harvest,
                                                1.8,
                                            );
                                        }
                                        if out.water_released > 0 {
                                            beings.energy[m_idx] = (beings.energy[m_idx]
                                                - out.water_released as f32 * 0.05)
                                                .max(0.0);
                                            beings.add_bio(
                                                m_idx,
                                                year,
                                                "Breached a flooded pocket in the mine"
                                                    .to_string(),
                                            );
                                        }
                                        if out.gas_released > 0 {
                                            beings.energy[m_idx] = (beings.energy[m_idx]
                                                - out.gas_released as f32 * 0.10)
                                                .max(0.0);
                                            beings.add_bio(
                                                m_idx,
                                                year,
                                                "Was caught in a gas pocket".to_string(),
                                            );
                                        }
                                    }
                                }
                            }
                        } else if assigned < 3
                            && beings.role[m_idx] == CitizenRole::Forager
                            && beings.inside_building[m_idx].is_none()
                            && beings.energy[m_idx] > beings.max_energy[m_idx] * 0.30
                        {
                            let dx = SpatialGrid::wrapped_dx(beings.x[m_idx], ex);
                            let dy = beings.y[m_idx] - ey;
                            let reach = t.territory_radius * 1.4;
                            if dx * dx + dy * dy <= reach * reach {
                                beings.mine_entrance[m_idx] = Some(id);
                                beings.mine_x[m_idx] = ex;
                                beings.mine_y[m_idx] = ey;
                                assigned += 1;
                            }
                        }
                        if beings.mine_entrance[m_idx] != Some(id) {
                            beings.mine_entrance[m_idx] = None;
                        }
                    }
                    if active_miners > 0 {
                        let cap = (36.0 * dt_days.max(0.05)).ceil() as u32;
                        let haul = underground.haul_from_entrance(id, cap);
                        if haul.total() > 0 {
                            bank_mine_haul(t, haul);
                        }
                    }
                    // Timbering is a real wood cost. Two beams per tick is a
                    // hard bound; no wood means unsupported tunnels can fall.
                    let mut built = 0;
                    while built < 2 && t.wood_stock >= SUPPORT_WOOD_COST {
                        let Some(pos) = underground.next_support_site(rid) else {
                            break;
                        };
                        if underground.install_support(rid, pos) {
                            t.wood_stock -= SUPPORT_WOOD_COST;
                            built += 1;
                        } else {
                            break;
                        }
                    }
                } else {
                    for &m_idx in &members {
                        beings.mine_entrance[m_idx] = None;
                    }
                }
            } else {
                for &m_idx in &members {
                    beings.mine_entrance[m_idx] = None;
                }
            }

            // Real Manufacturing: Workshops & Labs convert Wood + Ore -> Finished Goods!
            if t.workshops > 0 || t.labs > 0 {
                let cap = (t.workshops as f32 * 1.45 + t.labs as f32 * 2.5)
                    * (1.0 + t.era as usize as f32 * 0.22)
                    * dt_days;
                let outcome = self.economy.craft_goods(
                    t.id,
                    &mut t.wood_stock,
                    &mut t.ore_stock,
                    t.workshops,
                    t.labs,
                    era_mult,
                    dt_days,
                );
                let mut crafted = outcome.goods;
                if crafted < cap * 0.5 && t.materials > 8.0 {
                    let fallback_m = (cap * 0.45).min(t.materials * 0.35);
                    t.materials -= fallback_m;
                    crafted += fallback_m * 0.85;
                }
                if crafted > 0.01 {
                    let prev_whole = t.goods_stock as u64;
                    t.goods_stock = (t.goods_stock + crafted).min(4000.0);
                    let new_whole = t.goods_stock as u64;
                    if new_whole > prev_whole {
                        self.total_goods_manufactured += new_whole - prev_whole;
                    }
                    if let Some(&b_idx) = members.iter().find(|&&m| {
                        beings.goods_inv[m] < 4.0 && beings.role[m] == CitizenRole::Builder
                    }) {
                        beings.goods_inv[b_idx] =
                            (beings.goods_inv[b_idx] + crafted.min(1.5)).min(12.0);
                    }
                }
            }
            if t.markets > 0 {
                // Markets buy food at the local price. High prices reduce the
                // quantity the treasury can procure instead of spawning free
                // food from a building count.
                let food_price = self.economy.price(t.id, ITEM_FOOD).max(0.2);
                let procurement = (t.markets as f32) * 0.28 * dt_days / food_price.max(0.6);
                t.food_stock = (t.food_stock + procurement).min(4000.0);
                t.approval = (t.approval + 0.002 * t.markets as f32 * dt_days).min(0.99);
            }

            // Real prerequisites are derived from what this village actually
            // has: completed buildings, educated teachers, stored food, laws,
            // legitimacy and physical roads. Government promotion is then
            // sequential and requires every gate of the next tier.
            let profile =
                Self::make_civ_profile(planet, t, &members, beings, self.institutions.polity(t.id));
            let requirements = CivRequirements::new(profile.clone());
            let structure_allowed = |kind: BuildingKind| {
                // A school, workshop, laboratory and launch pad are the
                // physical institutions that *produce* the usage discovery the
                // prerequisite registry asks for (writing, smelting,
                // computing, proven rocketry). Requiring that discovery to
                // raise the building is circular and would stall every village
                // forever at the first institutional technology. Their
                // unlocking technology is the gate here; the technology DAG
                // still refuses the next node until the operational building
                // exists, so this cannot skip a step.
                //
                // The launch pad is the one exception that needs *two*
                // completed technologies: Launch Infrastructure alone proves
                // the range and assembly capability, but only a completed
                // Rocketry programme may actually build rockets. Researching
                // Rocketry does not require a pad (see `TechId::Rocketry`), so
                // the building<->tech graph stays acyclic:
                //   LaunchInfrastructure -> Rocketry -> Launchpad -> Aerospace.
                match kind {
                    BuildingKind::Academy => t.tech.is_complete(TechId::Schooling),
                    BuildingKind::Workshop => t.tech.is_complete(TechId::Masonry),
                    BuildingKind::Lab => t.tech.is_complete(TechId::Universities),
                    BuildingKind::Launchpad => {
                        t.tech.is_complete(TechId::LaunchInfrastructure)
                            && t.tech.is_complete(TechId::Rocketry)
                            && requirements
                                .structure_allowed_with_proven_tech(Structure::Launchpad)
                    }
                    _ => kind
                        .structure()
                        .map(|structure| requirements.structure_allowed(structure))
                        .unwrap_or(true),
                }
            };
            let government_change =
                self.civ_requirements
                    .update_government(t.id, profile.clone(), dt_days, year);
            if !authoritarian.contains(&t.id) {
                match government_change {
                    GovernmentChange::Promoted(tier) => {
                        t.gov_type = GovType::from_tier(tier);
                        logs.push(format!(
                            "🏛 {} formed a {} (surplus, writing, laws and infrastructure met)",
                            t.name,
                            tier.name()
                        ));
                    }
                    GovernmentChange::Demoted(tier) => {
                        t.gov_type = GovType::from_tier(tier);
                        logs.push(format!(
                            "⚠ {}'s government fell back to {} (prerequisites lost)",
                            t.name,
                            tier.name()
                        ));
                    }
                    GovernmentChange::Stable => {}
                }
            }

            // Welfare & Tool Crafting (only if citizen/tribe knows FlintTools or Smelting!)
            let healer_power = members
                .iter()
                .filter(|&&m| beings.role[m] == CitizenRole::Healer)
                .count() as f32
                + (t.clinics as f32) * 2.5;
            let can_craft_tools = (t.known_discoveries
                & ((Discovery::FlintTools as u16) | (Discovery::Smelting as u16)))
                != 0;

            for &m_idx in &members {
                if beings.energy[m_idx] < beings.max_energy[m_idx] * 0.48 && t.food_stock > 2.0 {
                    // A ration is bounded by the energy this body can actually
                    // absorb. At fast-forward the frame covers many days; the
                    // old `18 * dt` draw could take hundreds of food units to
                    // refill a 125-unit stomach, silently emptying the larder
                    // at high speed while the being only metabolised a few days.
                    let missing =
                        ((beings.max_energy[m_idx] - beings.energy[m_idx]) / 1.15).max(0.0);
                    let ration = (18.0 * dt_days).min(missing).min(t.food_stock);
                    t.food_stock -= ration;
                    beings.energy[m_idx] =
                        (beings.energy[m_idx] + ration * 1.15).min(beings.max_energy[m_idx]);
                }
                if beings.infection_strain[m_idx].is_some() && healer_power > 0.5 && t.clinics > 0 {
                    // Care is offered, not applied. A citizen who believes
                    // the ward made them worse refuses it, and their illness
                    // then runs its natural course.
                    if beings.accepts_treatment(m_idx) {
                        beings.infection_days[m_idx] -= healer_power * 0.45 * dt_days;
                        let day = year * 365.25;
                        if beings.infection_days[m_idx] <= 0.0 {
                            beings.beliefs.observe_efficacy(
                                m_idx,
                                CLINIC_EFFICACY,
                                true,
                                0.85,
                                day,
                                &mut self.rng,
                            );
                        } else if self.rng.gen_bool(0.004) {
                            // A slow recovery is sometimes blamed on the ward
                            // rather than on the illness.
                            beings.beliefs.observe_efficacy(
                                m_idx,
                                CLINIC_EFFICACY,
                                false,
                                0.35,
                                day,
                                &mut self.rng,
                            );
                        }
                    }
                }
                if can_craft_tools && !beings.has_tool[m_idx] && t.materials >= 4.0 {
                    // A citizen convinced that tools fail leaves the materials
                    // in the common store instead of taking a tool.
                    if beings.adopts_tools(m_idx) {
                        t.materials -= 4.0;
                        beings.craft_tool(m_idx);
                        t.tools_crafted += 1;
                        self.total_tools_crafted += 1;
                    }
                }
            }

            // AUTONOMOUS NEURAL BUILDING: Citizens with `build_intent == true` construct what THEY know!
            for &m_idx in &members {
                if !beings.build_intent[m_idx] {
                    continue;
                }
                let disc = beings.discoveries[m_idx];
                let mut built_kind: Option<BuildingKind> = None;

                // Building tiers are unlocked by completed institutional
                // technology, not by one citizen's raw discovery bit.
                let has_shelter = t.tech.is_complete(TechId::Shelter)
                    || (disc & (Discovery::ShelterCraft as u16)) != 0;
                let has_masonry = t.tech.is_complete(TechId::Masonry);
                let has_arch = t.tech.is_complete(TechId::Mathematics)
                    || t.tech.is_complete(TechId::Engineering);
                let has_agri = t.tech.is_complete(TechId::Agriculture);
                let has_herb = t.tech.is_complete(TechId::Herbalism);
                let has_school = t.tech.is_complete(TechId::Schooling);
                let has_workshop = t.tech.is_complete(TechId::Masonry);
                let has_university = t.tech.is_complete(TechId::Universities);
                let has_launch_infra = t.tech.is_complete(TechId::LaunchInfrastructure);
                let has_rocketry = t.tech.is_complete(TechId::Rocketry);

                let home_count = t.buildings.iter().filter(|b| b.kind.is_home()).count();
                let barn_count = t
                    .buildings
                    .iter()
                    .filter(|b| b.kind == BuildingKind::Barn && b.construction_left <= 0.0)
                    .count();

                // Building choice is a scored decision, not a fixed ladder.
                // Each candidate is valued by the needs it satisfies and the
                // community's learned goals, then discounted by its real
                // material cost. Technology, space and capacity remain hard
                // constraints.
                let home_capacity_total: usize = t
                    .buildings
                    .iter()
                    .filter(|b| b.kind.is_home() && b.construction_left <= 0.0)
                    .map(|b| b.kind.home_capacity())
                    .sum();
                let housing_shortage = (members.len().saturating_sub(home_capacity_total)
                    as f32
                    / members.len().max(1) as f32)
                    .clamp(0.0, 1.0);
                let food_per_member = t.food_stock / members.len().max(1) as f32;
                let food_shortage = (1.0 - food_per_member / 18.0).clamp(0.0, 1.0);
                let avg_member_education = sum_education / members.len() as f32;
                let education_shortage = (0.62 - avg_member_education).clamp(0.0, 1.0);
                let sick_need = sick_ratio.clamp(0.0, 1.0);

                struct BuildCandidate {
                    kind: BuildingKind,
                    need: f32,
                    value: f32,
                    cost: f32,
                    upgrade: Option<(usize, BuildingKind, f32, f32)>,
                }
                let mut candidates: Vec<BuildCandidate> = Vec::with_capacity(18);
                let mut push = |kind: BuildingKind,
                                need: f32,
                                value: f32,
                                cost: f32,
                                upgrade: Option<(usize, BuildingKind, f32, f32)>| {
                    candidates.push(BuildCandidate {
                        kind,
                        need: need.clamp(0.0, 2.0),
                        value: value.clamp(0.0, 2.0),
                        cost,
                        upgrade,
                    });
                };

                // Housing: the need is a real shortage, the value combines
                // Family goals with status and survival. Higher tiers are
                // worth more to a status-seeking people but cost more.
                if has_shelter && home_count < 64 {
                    let house_need = housing_shortage + 0.10;
                    let house_value =
                        0.35 + learned_family_need * 0.45 + learned_survive_need * 0.20;
                    push(BuildingKind::Hut, house_need, house_value, 12.0, None);
                    if has_masonry && structure_allowed(BuildingKind::House) {
                        push(
                            BuildingKind::House,
                            house_need,
                            house_value + 0.08 + learned_status_need * 0.10,
                            22.0,
                            None,
                        );
                    }
                    if has_arch && structure_allowed(BuildingKind::Estate) {
                        push(
                            BuildingKind::Estate,
                            house_need,
                            house_value + 0.16 + learned_status_need * 0.18,
                            40.0,
                            None,
                        );
                    }
                }
                // Upgrade an existing home in place when it is cheaper than a
                // new house and the people value better shelter/status.
                if (has_masonry || has_arch) && structure_allowed(BuildingKind::House) {
                    for (idx, bld) in t.buildings.iter().enumerate() {
                        if bld.upgrade_to.is_some() || bld.construction_left > 0.0 {
                            continue;
                        }
                        let next = if bld.kind == BuildingKind::Hut && has_masonry {
                            Some(BuildingKind::House)
                        } else if bld.kind == BuildingKind::House && has_arch {
                            Some(BuildingKind::Estate)
                        } else {
                            None
                        };
                        if let Some(next) = next {
                            if let Some(cost) = bld.kind.upgrade_cost(next) {
                                let days = if next == BuildingKind::Estate { 4.0 } else { 3.0 };
                                push(
                                    next,
                                    housing_shortage + 0.18 + learned_status_need * 0.25,
                                    bld.kind.home_capacity() as f32 * 0.10
                                        + 0.45
                                        + learned_family_need * 0.30,
                                    cost,
                                    Some((idx, next, cost, days)),
                                );
                            }
                        }
                    }
                }

                if has_agri && structure_allowed(BuildingKind::FarmPlot) && t.farms < 8 {
                    push(
                        BuildingKind::FarmPlot,
                        hunger_ratio + food_shortage * 0.8 + learned_survive_need * 0.20,
                        0.55 + learned_family_need * 0.25 + learned_wealth_need * 0.20,
                        16.0,
                        None,
                    );
                }
                if has_agri && barn_count < 6 && t.farms >= 2 {
                    push(
                        BuildingKind::Barn,
                        food_shortage * 0.8 + learned_wealth_need * 0.20,
                        0.45 + learned_wealth_need * 0.35,
                        12.0,
                        None,
                    );
                }
                if has_herb && structure_allowed(BuildingKind::Clinic) && t.clinics < 4 {
                    push(
                        BuildingKind::Clinic,
                        sick_need * 1.1 + learned_survive_need * 0.20,
                        0.55 + learned_family_need * 0.30 + learned_survive_need * 0.25,
                        20.0,
                        None,
                    );
                }
                if has_school && structure_allowed(BuildingKind::Academy) && t.schools < 4 {
                    push(
                        BuildingKind::Academy,
                        education_shortage * 1.1 + learned_learn_need * 0.35,
                        0.55 + learned_learn_need * 0.50,
                        24.0,
                        None,
                    );
                }
                if has_workshop && structure_allowed(BuildingKind::Workshop) && t.workshops < 4 {
                    push(
                        BuildingKind::Workshop,
                        (1.0 - (t.materials / 400.0)).clamp(0.0, 1.0) * 0.4
                            + learned_wealth_need * 0.45,
                        0.50 + learned_wealth_need * 0.45 + learned_status_need * 0.15,
                        26.0,
                        None,
                    );
                }
                if (has_agri || has_school)
                    && structure_allowed(BuildingKind::Market)
                    && t.markets < 3
                    && (t.farms > 0 || t.schools > 0)
                {
                    push(
                        BuildingKind::Market,
                        0.25 + learned_wealth_need * 0.40,
                        0.50 + learned_wealth_need * 0.50,
                        18.0,
                        None,
                    );
                }
                if has_university && structure_allowed(BuildingKind::Lab) && t.labs < 3 {
                    push(
                        BuildingKind::Lab,
                        education_shortage * 1.2 + learned_learn_need * 0.45,
                        0.60 + learned_learn_need * 0.60,
                        35.0,
                        None,
                    );
                }
                if has_launch_infra
                    && has_rocketry
                    && !t.has_launchpad
                    && !t
                        .buildings
                        .iter()
                        .any(|b| b.kind == BuildingKind::Launchpad)
                    && structure_allowed(BuildingKind::Launchpad)
                {
                    push(
                        BuildingKind::Launchpad,
                        0.25 + learned_explore_need * 0.45 + learned_status_need * 0.35,
                        0.55 + learned_status_need * 0.55 + learned_explore_need * 0.35,
                        80.0,
                        None,
                    );
                }

                let spendable = t.materials_available() + beings.carried_mats[m_idx].max(0.0);
                let mut best_candidate: Option<usize> = None;
                let mut best_utility = f32::NEG_INFINITY;
                for (ci, cand) in candidates.iter().enumerate() {
                    if cand.cost > spendable + 1e-3 {
                        continue;
                    }
                    let utility = build_utility(cand.need, cand.value, cand.cost);
                    if utility > best_utility + 1e-5 {
                        best_utility = utility;
                        best_candidate = Some(ci);
                    }
                }
                if let Some(ci) = best_candidate {
                    let cand = &candidates[ci];
                    if let Some((idx, next, cost, days)) = cand.upgrade {
                        let b = &mut t.buildings[idx];
                        if b.begin_upgrade(next, cost, days) {
                            beings.carried_mats[m_idx] =
                                (beings.carried_mats[m_idx] - 4.0).max(0.0);
                            beings.trigger_emote(m_idx, ReactionEmote::Build, 3.0);
                            beings.brains[m_idx].apply_reward(0.45);
                            continue;
                        }
                    } else {
                        built_kind = Some(cand.kind);
                        match cand.kind {
                            // `has_launchpad` means an *operational* pad, not a
                            // construction site. It is recomputed from
                            // completed buildings at the start of each step, so
                            // starting a pad never satisfies a launch gate.
                            BuildingKind::Launchpad => {}
                            kind if kind.is_home() => {
                                self.total_homes_built += 1;
                                homeless_count = homeless_count.saturating_sub(3);
                            }
                            BuildingKind::FarmPlot => t.farms += 1,
                            BuildingKind::Clinic => t.clinics += 1,
                            BuildingKind::Academy => t.schools += 1,
                            BuildingKind::Workshop => t.workshops += 1,
                            BuildingKind::Market => t.markets += 1,
                            BuildingKind::Lab => t.labs += 1,
                            _ => {}
                        }
                    }
                }

                if let Some(bk) = built_kind {
                    if let Some((rect, orientation)) = find_build_spot(planet, t, bk, &mut self.rng)
                    {
                        let bid = self.next_building_id;
                        self.next_building_id += 1;
                        t.buildings.push(Building::new(bid, bk, rect, orientation));
                        planet.reserve_building_site(rect, bid);
                        beings.trigger_emote(m_idx, ReactionEmote::Build, 3.2);
                        beings.brains[m_idx].apply_reward(0.65);
                        if bk == BuildingKind::Launchpad {
                            logs.push(format!(
                                "🚀 {}'s engineers started an Orbital Launchpad!",
                                t.name
                            ));
                        } else if matches!(
                            bk,
                            BuildingKind::Academy
                                | BuildingKind::Lab
                                | BuildingKind::Clinic
                                | BuildingKind::Market
                                | BuildingKind::Workshop
                        ) {
                            logs.push(format!(
                                "{} citizen #{} started building {:?}",
                                t.name, beings.ids[m_idx], bk
                            ));
                        }
                    }
                }
            }

            // Institutional research. Scholars, schools, laboratories and
            // workshops generate bounded research points; a node only
            // completes when its full prerequisite/institution/industry chain
            // is present. Caravans and teachers can add capped progress but
            // never take this path.
            //
            // Pace is deliberately a function of real capacity, not a fixed
            // era ladder:
            //   * the number of scholars and teaching/research buildings,
            //   * the average education (literacy) of the living members,
            //   * the population that can support non-food work,
            //   * the stored materials relative to the programme's material
            //     cost, and the intrinsic cost of the node itself.
            // A village with a single school therefore needs decades for the
            // institutional chain, while a mature research economy still needs
            // roughly a century to reach a launch vehicle. No click, caravan or
            // diffusion can shortcut the DAG.
            let research_ctx = t.tech_context(literacy);
            let scholars = members
                .iter()
                .filter(|&&m| beings.role[m] == CitizenRole::Scholar)
                .count() as f32;
            let education = members
                .iter()
                .map(|&m| beings.education_level[m])
                .sum::<f32>()
                / members.len() as f32;
            let base_research_rate = (0.026
                + scholars * 0.004
                + research_ctx.schools as f32 * 0.010
                + research_ctx.universities as f32 * 0.015
                + research_ctx.workshops as f32 * 0.002)
                * (0.45 + education.clamp(0.0, 1.0) * 0.55)
                * (1.0 + (members.len() as f32 / 120.0).min(0.5))
                // Literate, numerate graduates make the same scholars and
                // instruments go further. A school with no attending students
                // contributes nothing here.
                * (1.0
                    + 0.60 * school_effects.research
                    + 0.20 * school_effects.administration);
            if base_research_rate > 0.0 && dt_days > 0.0 {
                if let Some(target) = t.tech.next_research(&research_ctx) {
                    let node = target.node();
                    // Expensive programmes are harder per point: a launch
                    // vehicle is not learned as quickly as fire-making.
                    let cost_factor = 1.0 / (1.0 + node.cost.max(0.0) / 300.0);
                    // Stored materials fund prototypes, instruments and test
                    // articles. A treasury that cannot cover the programme's
                    // material cost researches it slowly, not for free.
                    let funding_factor = if node.materials > 0.0 {
                        (t.materials / (node.materials * 4.0 + 1.0)).clamp(0.15, 1.0)
                    } else {
                        1.0
                    };
                    let points =
                        (base_research_rate * cost_factor * funding_factor * dt_days).min(500.0);
                    if let Some(done) = t.tech.add_research(target, points, &research_ctx) {
                        t.materials =
                            (t.materials - done.node().materials).clamp(0.0, 4000.0);
                        let legacy_bit = done.legacy_bit();
                        if legacy_bit != 0 {
                            t.known_discoveries |= legacy_bit;
                            t.archived_discoveries |= legacy_bit;
                            for &m_idx in &members {
                                beings.discoveries[m_idx] |= legacy_bit;
                            }
                        }
                        logs.push(format!(
                            "🔬 {} completed {} (materials {:.0})",
                            t.name,
                            done.name(),
                            done.node().materials
                        ));
                    }
                }
            }
            // Bottom-up organic knowledge. A skill that living citizens
            // actually discovered and demonstrated can push the matching
            // *organic* node forward without a school. This list deliberately
            // contains no institutional node: writing, metallurgy, physics,
            // computing and rocketry can only be reached through the DAG, and
            // `add_research` still enforces prerequisites, era gates,
            // institutions, literacy and materials for everything it touches.
            const ORGANIC_LINKS: [(Discovery, TechId); 6] = [
                (Discovery::Fire, TechId::Fire),
                (Discovery::FlintTools, TechId::Tools),
                (Discovery::ShelterCraft, TechId::Shelter),
                (Discovery::Agriculture, TechId::Agriculture),
                (Discovery::Herbalism, TechId::Herbalism),
                (Discovery::Masonry, TechId::Masonry),
            ];
            for (disc, tech_id) in ORGANIC_LINKS {
                if t.tech.is_complete(tech_id) {
                    continue;
                }
                let knowers = members
                    .iter()
                    .filter(|&&m| (beings.discoveries[m] & disc as u16) != 0)
                    .count();
                if knowers == 0 {
                    continue;
                }
                let pressure = (knowers as f32 * 0.025 * dt_days).min(2.0);
                if pressure <= 0.0 {
                    continue;
                }
                if let Some(done) = t.tech.add_research(tech_id, pressure, &research_ctx) {
                    let legacy_bit = done.legacy_bit();
                    if legacy_bit != 0 {
                        t.known_discoveries |= legacy_bit;
                        t.archived_discoveries |= legacy_bit;
                    }
                    logs.push(format!(
                        "💡 {} made {} from lived experience",
                        t.name,
                        done.name()
                    ));
                }
            }

            let tech_ctx = t.tech_context(literacy);
            let era_after_research = t.tech.era(&tech_ctx);
            if era_after_research > t.era {
                logs.push(format!(
                    "{} advanced to Era {} via {}",
                    t.name,
                    era_after_research.name(),
                    t.tech
                        .active_research(&tech_ctx)
                        .map(|id| id.name())
                        .unwrap_or("institutions")
                ));
            } else if era_after_research < t.era {
                logs.push(format!(
                    "⚠ {} lost the institutions for Era {}",
                    t.name,
                    t.era.name()
                ));
            }
            t.era = era_after_research;
            if t.era > new_highest {
                new_highest = t.era;
            }

            // Elections (driven by citizen Personality + crisis + neural traits!)
            let hunger_ratio = hungry_in_tribe as f32 / members.len() as f32;
            let sick_ratio = sick_in_tribe as f32 / members.len() as f32;
            // Shared culture is a real input to political legitimacy: ritual
            // participation and sacred places raise approval, while a
            // fragmented community lowers it. The value comes from the culture
            // layer, not from a fixed government bonus.
            let culture_cohesion = self.culture.cohesion(t.id);
            let target_approval = (0.92 - hunger_ratio * 0.6 - sick_ratio * 0.5
                + (culture_cohesion - 0.45) * 0.18
                - effects.unrest * 0.22)
                .clamp(0.12, 0.98);
            t.approval = t.approval * 0.96 + target_approval * 0.04;
            for &m_idx in &members {
                beings.autonomy.observe_society(
                    m_idx,
                    t.approval,
                    hunger_ratio,
                    sick_ratio,
                    dt_days,
                );
            }

            t.election_timer_days -= dt_days;
            if t.election_timer_days <= 0.0 {
                t.election_timer_days = 140.0;
                self.total_elections_held += 1;

                let mut best_scholar = (members[0], -1.0_f32);
                let mut best_provider = (members[0], -1.0_f32);
                let mut best_protector = (members[0], -1.0_f32);

                for &m_idx in &members {
                    let lead = beings.leadership_score_of(m_idx);
                    let asp = beings.aspiration_of(m_idx);
                    let g_learn = beings.goal_weight_of(m_idx, Goal::Learn);
                    let g_family = beings.goal_weight_of(m_idx, Goal::Family);
                    let g_wealth = beings.goal_weight_of(m_idx, Goal::Wealth);
                    let g_survive = beings.goal_weight_of(m_idx, Goal::Survive);
                    let s_score = beings.brains[m_idx].complexity_score() * 0.55
                        + beings.discoveries[m_idx].count_ones() as f32 * 1.8
                        + lead * 5.0
                        + g_learn * 1.6
                        + if asp == Aspiration::Scientist { 1.2 } else { 0.0 };
                    if s_score > best_scholar.1 {
                        best_scholar = (m_idx, s_score);
                    }
                    let f_score = beings.food_eaten[m_idx] * 0.45
                        + beings.offspring_count[m_idx] as f32 * 1.5
                        + lead * 4.0
                        + g_family * 1.5
                        + g_wealth * 0.8
                        + if asp == Aspiration::Steward { 1.0 } else { 0.0 };
                    if f_score > best_provider.1 {
                        best_provider = (m_idx, f_score);
                    }
                    let p_score = beings.prey_hunted[m_idx] as f32 * 2.2
                        + beings.genome[m_idx].immunity_gene * 9.0
                        + lead * 3.5
                        + g_survive * 1.5
                        + if asp == Aspiration::Revolutionary {
                            1.6
                        } else {
                            0.0
                        };
                    if p_score > best_protector.1 {
                        best_protector = (m_idx, p_score);
                    }
                }

                let mut v_prov = 0u32;
                let mut v_schol = 0u32;
                let mut v_prot = 0u32;

                for &m_idx in &members {
                    // A vote is weighted by what this person has learned to
                    // value and by real grievances, not by a fixed party
                    // coefficient.
                    let inputs = ElectionInputs {
                        learn: beings.goal_weight_of(m_idx, Goal::Learn),
                        family: beings.goal_weight_of(m_idx, Goal::Family),
                        wealth: beings.goal_weight_of(m_idx, Goal::Wealth),
                        survive: beings.goal_weight_of(m_idx, Goal::Survive),
                        status: beings.goal_weight_of(m_idx, Goal::Status),
                        grievance: beings.grievance_of(m_idx),
                        education: beings.education_level[m_idx].clamp(0.0, 1.0),
                        hunger_ratio,
                        sick_ratio,
                        infected: beings.infection_strain[m_idx].is_some(),
                        low_energy: beings.energy[m_idx] < 60.0,
                        hidden: beings.brains[m_idx].hidden_count() as f32,
                    };
                    let w = election_vote_weights(&inputs);
                    // Social class changes the weight of a vote; office and
                    // learning are not the only sources of political power.
                    let vote_power = self
                        .society
                        .class_of(beings.ids[m_idx])
                        .map(|c| c.vote_power())
                        .unwrap_or(1);
                    if w[0] >= w[1] && w[0] >= w[2] {
                        v_prov += vote_power;
                    } else if w[1] >= w[0] && w[1] >= w[2] {
                        v_prot += vote_power;
                    } else {
                        v_schol += vote_power;
                    }
                }

                // Media and covert campaigns apply real electoral pressure.
                // Negative bias moves votes to the opposition; positive bias
                // protects the governing coalition. The pressure is consumed
                // and softened by the act of holding the election.
                let election_bias = self.media.consume_election_bias(t.id);
                if election_bias.abs() > 0.04 {
                    let cast = (v_prov + v_schol + v_prot).max(1) as f32;
                    let extra = (cast * election_bias.abs() * 0.18).round() as u32;
                    if election_bias < 0.0 {
                        if t.approval < 0.50 {
                            v_prot = v_prot.saturating_add(extra);
                        } else {
                            v_schol = v_schol.saturating_add(extra);
                        }
                    } else {
                        v_prov = v_prov.saturating_add(extra);
                    }
                }

                // Project the blocs from real population, wealth and trust,
                // then blend the citizens' own tally with that projection.
                // The election is deterministic: the largest share takes
                // office, with no coin flip and no authored winner.
                let polity = self.institutions.polity(t.id).cloned();
                let avg_wealth = members
                    .iter()
                    .map(|&m| beings.wealth[m].max(0.0))
                    .sum::<f32>()
                    / members.len().max(1) as f32;
                let food_security =
                    (t.food_stock / (members.len().max(1) as f32 * 3.0)).clamp(0.0, 1.0);
                let election_at_war = self
                    .relations
                    .iter()
                    .any(|r| r.at_war && (r.a == t.id || r.b == t.id));
                let election = t.last_election.as_ref().map(|e| ElectionSnapshot {
                    votes: [e.votes_provider, e.votes_protector, e.votes_scholar],
                    turnout: e.turnout,
                });
                let ctx = PartyContext {
                    population: members.len() as u32,
                    hungry: hungry_in_tribe as u32,
                    sick: sick_in_tribe as u32,
                    homeless: homeless_count as u32,
                    at_war: election_at_war,
                    avg_wealth,
                    inequality: polity.as_ref().map(|p| p.inequality).unwrap_or(0.0),
                    trust: polity.as_ref().map(|p| p.legitimacy).unwrap_or(0.5),
                    corruption: polity.as_ref().map(|p| p.corruption).unwrap_or(0.1),
                    crime: polity.as_ref().map(|p| p.crime).unwrap_or(0.1),
                    era: t.era as usize as f32,
                    tax_rate: t.tax_rate,
                    food_price: self.economy.price(t.id, ITEM_FOOD),
                    food_security,
                    election,
                };
                let projection = PartyModel::project(&ctx);
                let tally_total = (v_prov + v_schol + v_prot).max(1) as f32;
                let tally = [
                    v_prov as f32 / tally_total,
                    v_prot as f32 / tally_total,
                    v_schol as f32 / tally_total,
                ];
                let mut blended = [0.0_f32; 3];
                let mut blended_total = 0.0_f32;
                for i in 0..3 {
                    blended[i] = projection.standings[i].support * 0.58 + tally[i] * 0.42;
                    blended_total += blended[i];
                }
                if blended_total > 0.0 {
                    for share in &mut blended {
                        *share /= blended_total;
                    }
                }
                let winner_party = blended
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| PartyId::ALL[i])
                    .unwrap_or(PartyId::Provider);
                let (winner_idx, winner_arch) = match winner_party {
                    PartyId::Provider => (best_provider.0, PartyId::Provider.archetype()),
                    PartyId::Protector => (best_protector.0, PartyId::Protector.archetype()),
                    PartyId::Scholar => (best_scholar.0, PartyId::Scholar.archetype()),
                };
                let new_policy = match winner_party {
                    PartyId::Provider => TribePolicy::FocusFoodAndFarms,
                    PartyId::Protector => TribePolicy::FocusDefenseAndMedicine,
                    PartyId::Scholar => TribePolicy::FocusResearchAndSchools,
                };
                v_prov = (blended[0] * 1000.0).round().max(0.0) as u32;
                v_prot = (blended[1] * 1000.0).round().max(0.0) as u32;
                v_schol = (blended[2] * 1000.0).round().max(0.0) as u32;

                t.leader_id = Some(beings.ids[winner_idx]);
                t.policy = new_policy;
                let policy_cost = match new_policy {
                    TribePolicy::FocusFoodAndFarms => 0.02,
                    TribePolicy::FocusResearchAndSchools => 0.04,
                    TribePolicy::FocusDefenseAndMedicine => 0.10,
                    TribePolicy::FocusIndustryAndSpace => 0.08,
                };
                t.tax_rate =
                    (0.30 + (1.0 - t.approval) * 0.25 + policy_cost).clamp(0.18, 0.65);
                // Winning office is a real status outcome: it raises learned
                // ambition and is remembered by the winner.
                beings
                    .autonomy
                    .record(winner_idx, Outcome::Promoted, year * 365.25, 1.5);
                let asp_name = beings.aspiration_of(winner_idx).name();
                beings.add_bio(
                    winner_idx,
                    year,
                    format!("Elected leader of {} ({})", t.name, asp_name),
                );
                if !authoritarian.contains(&t.id) {
                    if sick_ratio > 0.45 || hunger_ratio > 0.55 {
                        t.gov_type = GovType::EmergencyRule;
                    } else {
                        let tier = self.civ_requirements.government_tier(t.id);
                        t.gov_type = GovType::from_tier(tier);
                    }
                }
                // Cognitive complexity still shapes who wins, but it can no
                // longer upgrade the constitution by itself.
                let _ = avg_comp;

                t.last_election = Some(ElectionResult {
                    year,
                    winner_id: beings.ids[winner_idx],
                    winner_archetype: winner_arch,
                    votes_provider: v_prov,
                    votes_scholar: v_schol,
                    votes_protector: v_prot,
                    turnout: members.len() as u32,
                });
            }

            // Household income tax: wealth leaves the household sector and is
            // minted into the tribe's auditable treasury. The rate is tiny per
            // tick but compounds over simulated years.
            let mut member_wealth: Vec<WealthSnapshot> = Vec::with_capacity(members.len());
            let mut taxable = 0.0_f32;
            // Corruption and court failures reduce real output; a clean,
            // well-codified polity loses less of each citizen's production.
            let productivity = self.institutions.law.productivity_multiplier(t.id);
            for &m_idx in &members {
                let wealth = beings.wealth[m_idx].max(0.0);
                let due = (wealth
                    * t.tax_rate
                    * 0.00035
                    * dt_days
                    * productivity
                    * effects.tax)
                    .min(wealth * 0.25);
                if due > 0.0 {
                    beings.wealth[m_idx] -= due;
                    taxable += due;
                }
                member_wealth.push(WealthSnapshot {
                    id: beings.ids[m_idx],
                    wealth: beings.wealth[m_idx].max(0.0),
                });
            }
            if taxable > 0.0 {
                let cents = money_from_units(taxable);
                if cents > 0 {
                    self.economy.credit_treasury(t.id, cents);
                }
            }

            let leader_ambition = t
                .leader_id
                .and_then(|id| beings.index_of_id(id))
                .map(|i| beings.ambition_score(i))
                .unwrap_or(0.0);
            let at_war = self
                .relations
                .iter()
                .any(|r| r.at_war && (r.a == t.id || r.b == t.id));

            let agri_food = agri_outputs
                .iter()
                .find(|o| o.tribe_id == t.id)
                .map(|o| o.food)
                .unwrap_or(0.0);
            let food_security = ((t.food_stock + agri_food * 6.0)
                / (members.len().max(1) as f32 * 3.0))
                .clamp(0.0, 1.0);
            let workplace_jobs: u32 = t
                .buildings
                .iter()
                .filter(|b| b.is_operational())
                .map(|b| b.kind.workplace_capacity() as u32)
                .sum();
            let (courts, police, prisons, legitimacy, corruption) = self
                .institutions
                .polity(t.id)
                .map(|p| (p.courts, p.police, p.prisons, p.legitimacy, p.corruption))
                .unwrap_or((0, 0, 0, 0.5, 0.1));

            class_inputs.push(TribeSocietyInput {
                tribe_id: t.id,
                center_x: t.center_x,
                center_y: t.center_y,
                era: t.era as usize as u8,
                population: members.len() as u32,
                food_security,
                hunger_ratio: hungry_in_tribe as f32 / members.len().max(1) as f32,
                safety: if at_war { 0.35 } else { 0.85 },
                farms: t.farms,
                markets: t.markets,
                jobs: workplace_jobs,
                employed: employed_in_tribe.min(members.len() as u32),
                courts,
                police,
                prisons,
                legitimacy,
                corruption,
                tax_rate: t.tax_rate,
                at_war,
                leader_id: t.leader_id,
                members: society_members,
            });

            society_inputs.push(SocietyInputs {
                tribe_id: t.id,
                population: members.len() as u32,
                hungry: hungry_in_tribe as u32,
                sick: sick_in_tribe as u32,
                homeless: homeless_count as u32,
                at_war,
                era: t.era as usize as u8,
                approval: t.approval,
                tax_rate: t.tax_rate,
                food_price: self.economy.price(t.id, ITEM_FOOD),
                food_stock: t.food_stock,
                treasury: self.economy.treasury(t.id),
                members: member_wealth,
                leader_id: t.leader_id,
                leader_ambition,
                government_tier: self.civ_requirements.government_tier(t.id),
                profile: profile.clone(),
                policy: t.policy,
                election: t.last_election.as_ref().map(|e| ElectionSnapshot {
                    votes: [e.votes_provider, e.votes_protector, e.votes_scholar],
                    turnout: e.turnout,
                }),
            });

            econ_inputs.push(TribeEconomyInput {
                tribe_id: t.id,
                population: members.len() as u32,
                tax_rate: t.tax_rate,
                era: t.era as usize as u8,
                farms: t.farms,
                workshops: t.workshops,
                labs: t.labs,
                markets: t.markets,
                food_stock: t.food_stock,
                agri_food_supply: agri_outputs
                    .iter()
                    .find(|o| o.tribe_id == t.id)
                    .map(|o| o.food)
                    .unwrap_or(0.0),
                wood_stock: t.wood_stock,
                ore_stock: t.ore_stock,
                goods_stock: t.goods_stock,
                materials: t.materials,
                at_war,
                road_quality: 0.0,
                water_coverage: 0.0,
                power_coverage: 0.0,
                telecom_coverage: 0.0,
                trade_multiplier: 1.0,
                transport_cost: 1.0,
                center_x: t.center_x,
                center_y: t.center_y,
            });
        }

        // Underground collapse pass. Runs once per civilization tick, returns
        // a capped event list, injures miners at that entrance and lowers the
        // surface slightly for shallow failures.
        let collapse_events = underground.step(dt_days);
        for ev in collapse_events {
            planet.surface_subsidence(ev.world_x as f32, ev.world_y as f32, ev.severity);
            let Some(eid) = ev.entrance else {
                continue;
            };
            let tribe_id = underground.entrance(eid).map(|e| e.tribe_id);
            let mut victims = 0usize;
            for i in 0..beings.len() {
                if beings.mine_entrance[i] != Some(eid) {
                    continue;
                }
                let dx = SpatialGrid::wrapped_dx(beings.x[i], ev.world_x as f32);
                let dy = beings.y[i] - ev.world_y as f32;
                if dx * dx + dy * dy <= 40.0 * 40.0 {
                    beings.energy[i] = (beings.energy[i] - 6.0 - ev.severity * 8.0).max(0.0);
                    victims += 1;
                    if victims <= 3 {
                        beings.add_bio(i, year, "Survived a tunnel collapse".to_string());
                    }
                }
            }
            if let Some(tid) = tribe_id {
                if let Some(t) = self.tribes.iter_mut().find(|t| t.id == tid) {
                    t.approval = (t.approval - 0.01 * ev.severity).max(0.0);
                }
                logs.push(format!(
                    "Tunnel collapse at a mine of tribe {} (severity {:.2}, {} miners hurt)",
                    tid, ev.severity, victims
                ));
            } else if victims > 0 {
                logs.push(format!("Tunnel collapse injured {} miners", victims));
            }
        }

        self.highest_era = new_highest;

        // 2a2. Physical infrastructure: connect buildings, build/maintain
        // roads and utilities, compute flow and coverage. This runs after the
        // building loop so newly started structures are visible, and before
        // the economy so coverage affects this tick's prices and trade.
        // Vehicles exist only if the tribe has actually worked them out.
        self.sync_transport_masks();
        let infra_events =
            self.infrastructure
                .step(planet, &mut self.tribes, dt_days, year);
        for msg in infra_events {
            logs.push(msg);
        }
        // 2a3. Guarantee that every operational building has a short access
        // road from its door to the street network. The pass examines only a
        // few buildings per tick and leaves connected doors untouched.
        self.connect_building_roads(planet);
        // 2a4. Derived settlement electricity. Generation comes from real
        // operational workshops, load from every completed building and
        // distribution from the planet's road tiles plus building adjacency.
        // Nothing is stored: the snapshot is rebuilt from authoritative state
        // every tick and recomputed after a load.
        self.power = PowerGrid::derive_all(planet, &self.tribes);
        // Street lamps depend on both the pavement and the derived coverage,
        // so they are refreshed in the same pass. This is cheap, bounded per
        // settlement and stays out of the save stream.
        self.street_lamps = self
            .tribes
            .iter()
            .flat_map(|t| street_lamps::settlement_lamps(planet, t, &self.power))
            .collect();
        let power_coverages: Vec<(u32, f32)> = self
            .tribes
            .iter()
            .map(|t| (t.id, self.power.coverage(t.id)))
            .collect();
        for (tribe_id, coverage) in &power_coverages {
            self.infrastructure
                .set_power_coverage(*tribe_id, *coverage);
        }
        let infra_effects: Vec<(u32, InfraEffects)> = self
            .tribes
            .iter()
            .map(|t| (t.id, self.infrastructure.effects_for(t.id)))
            .collect();
        for input in &mut econ_inputs {
            if let Some((_, fx)) = infra_effects.iter().find(|(id, _)| *id == input.tribe_id) {
                input.road_quality = fx.road_quality;
                input.water_coverage = fx.water_coverage;
                // Electricity is a derived settlement property, not a free
                // infrastructure bonus.
                input.power_coverage = self.power.coverage(input.tribe_id);
                input.telecom_coverage = fx.telecom_coverage;
                input.trade_multiplier = fx.trade_multiplier;
                input.transport_cost = fx.transport_cost;
            }
        }
        // Real trade pacts lower transaction costs for both partners.
        for input in &mut econ_inputs {
            let pact = self.relations.iter().any(|r| {
                r.trade_pact
                    && !r.at_war
                    && (r.a == input.tribe_id || r.b == input.tribe_id)
            });
            if pact {
                input.trade_multiplier *= 1.06;
            }
        }
        for (tid, fx) in &infra_effects {
            if let Some(t) = self.tribes.iter_mut().find(|t| t.id == *tid) {
                // Sanitation and communication make public life a little
                // more stable; failed links are felt politically.
                let gain = (fx.water_coverage * 0.003
                    + fx.sewer_coverage * 0.002
                    + fx.telecom_coverage * 0.001)
                    * dt_days;
                let loss = fx.maintenance_failures as f32 * 0.001 * dt_days;
                t.approval = (t.approval + gain - loss).clamp(0.05, 0.99);
            }
        }
        // Health: clean water/sewage accelerates recovery; dirty or missing
        // service slows it. Applied directly to infected citizens.
        let fx_by_id: HashMap<u32, InfraEffects> = infra_effects.iter().copied().collect();
        for i in 0..n {
            let Some(tid) = beings.tribe_id[i] else {
                continue;
            };
            let Some(fx) = fx_by_id.get(&tid) else {
                continue;
            };
            if beings.infection_strain[i].is_some() {
                let health = (fx.health_multiplier - 1.0).max(-0.15);
                beings.infection_days[i] -= health * 0.35 * dt_days;
            }
            let hydration = fx.water_coverage * 0.02 * dt_days;
            if hydration > 0.0 {
                beings.energy[i] = (beings.energy[i] + hydration).min(beings.max_energy[i]);
            }
        }

        // 2b. Markets, firms, prices, trade routes, courts and power.
        let econ_events = self.economy.step(&econ_inputs, dt_days, year);
        for msg in econ_events {
            self.push_trade_log(year, msg);
        }
        let institution_events = self.institutions.step(&society_inputs, dt_days, year);
        for event in institution_events {
            self.apply_institution_event(event, year, beings);
        }
        // Law and corruption feed back into public consent. The effect is a
        // level; convert it to a very small daily drift so a scandal does not
        // instantly rewrite approval.
        let law_consent: Vec<(u32, f32)> = self
            .tribes
            .iter()
            .map(|t| (t.id, self.institutions.law.approval_effect(t.id)))
            .collect();
        for (tribe_id, effect) in law_consent {
            if let Some(t) = self.tribes.iter_mut().find(|t| t.id == tribe_id) {
                t.approval = (t.approval + effect * dt_days * 0.02).clamp(0.03, 0.99);
            }
        }

        // 2b2. Society: classes, land rent, migration, crime and mobility.
        // Runs after institutions so real court/police capacity is visible.
        let society_report = self.society.step(&class_inputs, dt_days, year);
        self.apply_society_report(&society_report, planet, beings, year);

        // 2c. Physical knowledge: the books written this tick consume the
        // materials the economy has just produced or procured.
        self.step_knowledge(planet, beings, dt_days, year, &mut logs);
        for msg in logs {
            self.push_log(year, msg);
        }

        // 3. Language, diplomacy, war, gifts, teaching and wills.
        self.process_social(beings, dt_days, year);

        // 4. Inter-Village Trade Caravans traveling across Earth roads!
        self.step_caravans(planet, dt_days, year);

        // 5. Media, public opinion, protests and scandals. Runs after social
        // relations so war/peace stories reflect this tick's diplomacy.
        let mut media_events = Vec::new();
        self.media.step(
            &mut self.tribes,
            &self.relations,
            dt_days,
            year,
            &mut media_events,
        );
        for msg in media_events {
            self.push_log(year, msg);
        }

        // 6. Culture: beliefs emerge from the real environment and from this
        // tick's harvests/losses/war state; priests, rites, festivals and art
        // then feed approval, cohesion and citizen morale. Sacred sites are
        // real reserved footprints funded from the tribe's materials.
        let harvests: Vec<(u32, f32)> = agri_outputs
            .iter()
            .map(|o| (o.tribe_id, o.harvest))
            .collect();
        let culture_events = self.culture.step(
            planet,
            &mut self.tribes,
            beings,
            &self.relations,
            &harvests,
            dt_days,
            year,
        );
        for event in culture_events {
            if event.kind == CultureEventKind::Festival
                || event.kind == CultureEventKind::SiteCompleted
                || event.kind == CultureEventKind::PriestOrdained
            {
                self.push_event_log(year, event.message.clone());
            }
            self.push_log(year, event.message);
        }

        // 7. Faith movements: doctrines, adherents, conversion and schism.
        // Runs after culture so it can read today's beliefs, priests and
        // sacred sites, and can add festival art and construction work to the
        // same culture state.
        let faith_events = self.faith.step(
            &mut self.tribes,
            &mut self.culture,
            &self.relations,
            beings,
            dt_days,
            year,
        );
        for event in faith_events {
            if matches!(
                event.kind,
                FaithEventKind::MovementFounded
                    | FaithEventKind::Schism
                    | FaithEventKind::Transmission
                    | FaithEventKind::Festival
                    | FaithEventKind::Tension
            ) {
                self.push_event_log(year, event.message.clone());
            }
            self.push_log(year, event.message);
        }
    }

    /// Physical knowledge layer: decay, fire, reading, writing, copying and
    /// decipherment. Runs after the settlement economy so scholars and
    /// materials used here are the ones produced this tick.
    fn step_knowledge(
        &mut self,
        planet: &Planet,
        beings: &mut BeingsWorld,
        dt_days: f32,
        year: f64,
        logs: &mut Vec<String>,
    ) {
        if dt_days <= 0.0 {
            return;
        }

        let decayed = self.knowledge.tick(dt_days);
        if decayed > 0 {
            logs.push(format!("📚 {} volumes crumbled from damp and age", decayed));
        }

        // Fire on the library tile consumes paper, not an abstract flag.
        let mut fire_losses: Vec<(u32, u32)> = Vec::new();
        for lib in &mut self.knowledge.libraries {
            let fire = planet.fire[planet.idx_at(lib.x, lib.y)];
            if fire > 0.03 {
                let severity = (fire * (dt_days * 0.9).clamp(0.08, 1.0)).clamp(0.03, 1.0);
                let lost = lib.burn(severity, &mut self.rng);
                if lost > 0 {
                    fire_losses.push((lib.tribe_id, lost));
                }
            }
        }
        for (tid, lost) in fire_losses {
            self.knowledge.total_books_lost =
                self.knowledge.total_books_lost.saturating_add(lost as u64);
            if let Some(t) = self.tribes.iter().find(|t| t.id == tid) {
                logs.push(format!(
                    "🔥 Fire destroyed {} volumes in {}'s library",
                    lost, t.name
                ));
            }
        }

        // Reading: a scholar standing at a shelf can pull archived knowledge
        // back into living memory. Literacy and script familiarity determine
        // whether the page means anything.
        let n = beings.len();
        let mut read_events: Vec<String> = Vec::new();
        for li in 0..self.knowledge.libraries.len() {
            let (tid, lx, ly) = {
                let lib = &self.knowledge.libraries[li];
                (lib.tribe_id, lib.x, lib.y)
            };
            let Some(tidx) = self.tribes.iter().position(|t| t.id == tid) else {
                continue;
            };
            let language = self.tribes[tidx].language.clone();
            let mut candidates: Vec<(usize, f32)> = (0..n)
                .filter_map(|i| {
                    if beings.tribe_id[i] != Some(tid) {
                        return None;
                    }
                    if beings.role[i] != CitizenRole::Scholar && beings.education_level[i] < 0.35 {
                        return None;
                    }
                    let dx = SpatialGrid::wrapped_dx(beings.x[i], lx);
                    let dy = beings.y[i] - ly;
                    let d2 = dx * dx + dy * dy;
                    if d2 <= LIBRARY_WORK_RADIUS * LIBRARY_WORK_RADIUS {
                        Some((i, d2))
                    } else {
                        None
                    }
                })
                .collect();
            candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
            self.knowledge.libraries[li].readers = candidates.len();
            let Some((si, _)) = candidates.first().copied() else {
                continue;
            };
            let literacy = (0.40 + beings.education_level[si] * 0.60).clamp(0.0, 1.0);
            let missing = {
                let lib = &self.knowledge.libraries[li];
                lib.archive_mask(&language) & !beings.discoveries[si]
            };
            if missing == 0 {
                continue;
            }
            let mut choice: Option<(usize, u16)> = None;
            for d in Discovery::ALL {
                let bit = d as u16;
                if (missing & bit) == 0
                    || (beings.discoveries[si] & d.prereq_mask()) != d.prereq_mask()
                {
                    continue;
                }
                if let Some(bi) =
                    self.knowledge.libraries[li].best_book_for(bit, &language, literacy)
                {
                    choice = Some((bi, bit));
                    break;
                }
            }
            let Some((bi, bit)) = choice else { continue };
            let readability =
                self.knowledge.libraries[li].books[bi].readability(&language, literacy);
            let chance = (readability * 0.75 * dt_days).clamp(0.0, 1.0);
            if !self.rng.gen_bool(chance as f64) {
                continue;
            }
            let title = self.knowledge.libraries[li].books[bi].spoken_title();
            // Can the scholar check the written claim against lived
            // experience? A weak reader may be misled by a corrupt edition;
            // the failed attempt is itself evidence that corrects the book.
            let observation = (0.20 + beings.education_level[si] * 0.60).clamp(0.0, 0.90);
            let read = self.knowledge.libraries[li].books[bi].read_checked(
                &language,
                literacy,
                observation,
                &mut self.rng,
            );
            if read.is_none() {
                self.knowledge.libraries[li].total_reads += 1;
                self.knowledge.total_reads += 1;
                read_events.push(format!(
                    "📕 {} scholar #{} rejected a corrupt claim in '{}'",
                    self.tribes[tidx].name, beings.ids[si], title
                ));
                continue;
            }
            beings.discoveries[si] |= bit;
            // A volume carries more than its discovery bit: a corrupt edition
            // also leaves the reader with a subtly wrong claim about the
            // technique it describes. That claim can later steer a refusal to
            // take a tool or accept care.
            let efficacy_subject = if bit == Discovery::Herbalism as u16 {
                Some(CLINIC_EFFICACY)
            } else if bit == Discovery::Agriculture as u16 {
                Some(CROP_EFFICACY)
            } else if bit == Discovery::FlintTools as u16 || bit == Discovery::Smelting as u16 {
                Some(TOOL_EFFICACY)
            } else {
                None
            };
            if let Some(subject) = efficacy_subject {
                let corrupt = self.knowledge.libraries[li].books[bi]
                    .propagates_error(&mut self.rng);
                beings.beliefs.observe_efficacy(
                    si,
                    subject,
                    !corrupt,
                    0.75,
                    year * 365.25,
                    &mut self.rng,
                );
            }
            beings.education_level[si] = (beings.education_level[si] + 0.10).min(1.0);
            let dname = Discovery::ALL
                .iter()
                .find(|&&d| (d as u16) == bit)
                .map(|d| d.name())
                .unwrap_or("knowledge");
            beings.add_bio(si, year, format!("Read {} from a library volume", dname));
            beings.trigger_emote(si, ReactionEmote::Study, 3.2);
            self.knowledge.libraries[li].total_reads += 1;
            self.knowledge.total_reads += 1;
            read_events.push(format!(
                "📖 {} scholar #{} read '{}' ({})",
                self.tribes[tidx].name, beings.ids[si], title, dname
            ));
        }
        for msg in read_events {
            logs.push(msg);
        }

        // Writing, copying and translation. One scholarly action per village
        // per tick keeps the physical economy legible and cheap.
        let mut book_events: Vec<String> = Vec::new();
        for ti in 0..self.tribes.len() {
            let tid = self.tribes[ti].id;
            let lib_indices: Vec<usize> = (0..self.knowledge.libraries.len())
                .filter(|&li| self.knowledge.libraries[li].tribe_id == tid)
                .collect();
            if lib_indices.is_empty() {
                continue;
            }
            let language = self.tribes[ti].language.clone();
            let mut members: Vec<usize> = Vec::new();
            for i in 0..n {
                if beings.tribe_id[i] == Some(tid) {
                    members.push(i);
                }
            }
            if members.is_empty() {
                continue;
            }
            let Some(scholar) = members
                .iter()
                .copied()
                .filter(|&i| {
                    beings.role[i] == CitizenRole::Scholar || beings.education_level[i] > 0.45
                })
                .max_by(|&a, &b| beings.education_level[a].total_cmp(&beings.education_level[b]))
            else {
                continue;
            };
            let living = members.iter().fold(0u16, |m, &i| m | beings.discoveries[i]);
            let skill = (0.25
                + beings.education_level[scholar] * 0.55
                + (beings.brains[scholar].complexity_score() / 40.0).min(0.20))
            .clamp(0.15, 1.0);
            let physical = self.knowledge.documented_mask(tid);
            let usable = self.knowledge.archive_mask(tid, &language);
            let undeciphered = physical & !usable;

            // First restore an illegible edition. This is real translation
            // work, not a free tech unlock.
            if undeciphered != 0 {
                let mut target: Option<(usize, usize)> = None;
                for &li in &lib_indices {
                    if let Some(bi) = self.knowledge.libraries[li]
                        .books
                        .iter()
                        .position(|b| (b.discovery & undeciphered) != 0)
                    {
                        target = Some((li, bi));
                        break;
                    }
                }
                if let Some((li, bi)) = target {
                    let done = self.knowledge.libraries[li].decipher(bi, &language, skill, dt_days);
                    if done {
                        self.knowledge.total_deciphered += 1;
                        let title = self.knowledge.libraries[li].books[bi].spoken_title();
                        book_events.push(format!(
                            "🔤 {} scholar translated an old volume: '{}'",
                            self.tribes[ti].name, title
                        ));
                    }
                    continue;
                }
            }

            let missing = living & !usable;
            if missing != 0 {
                let bit = 1u16 << missing.trailing_zeros();
                let li = lib_indices
                    .iter()
                    .copied()
                    .find(|&li| self.knowledge.libraries[li].has_room());
                let Some(li) = li else { continue };
                if self.knowledge.libraries[li].write_cooldown > 0.0
                    || self.tribes[ti].materials < 5.0
                {
                    continue;
                }
                let quality =
                    (0.30 + beings.education_level[scholar] * 0.45 + skill * 0.25).clamp(0.15, 1.0);
                let author_name = beings.names[scholar].clone();
                let author_id = beings.ids[scholar];
                if let Some(id) = self.knowledge.write_book(
                    tid,
                    author_id,
                    author_name,
                    Concept::Knowledge,
                    bit,
                    &language,
                    quality,
                    year * 365.25,
                ) {
                    self.tribes[ti].materials = (self.tribes[ti].materials - 5.0).max(0.0);
                    self.knowledge.libraries[li].write_cooldown = 18.0;
                    let title = self
                        .knowledge
                        .book(tid, id)
                        .map(|b| b.spoken_title())
                        .unwrap_or_else(|| "…".to_string());
                    book_events.push(format!(
                        "📖 {} scholar #{} wrote '{}'",
                        self.tribes[ti].name, author_id, title
                    ));
                }
                continue;
            }

            // Copy a rare edition so one fire cannot erase the whole archive.
            if self.tribes[ti].materials >= 3.0 {
                let candidate = lib_indices.iter().copied().find_map(|li| {
                    let lib = &self.knowledge.libraries[li];
                    if lib.write_cooldown > 0.0 || !lib.has_room() {
                        return None;
                    }
                    lib.books
                        .iter()
                        .find(|b| b.copies < 2 && b.condition > 0.35)
                        .map(|b| (li, b.id))
                });
                if let Some((li, book_id)) = candidate {
                    if self.knowledge.copy_book(tid, book_id, skill).is_some() {
                        self.tribes[ti].materials = (self.tribes[ti].materials - 3.0).max(0.0);
                        self.knowledge.libraries[li].write_cooldown = 12.0;
                        book_events.push(format!(
                            "✍ {} copied a library volume (#{})",
                            self.tribes[ti].name, book_id
                        ));
                        continue;
                    }
                }
            }

            // With no technical gap to fill, a philosopher may still write a
            // general treatise. It preserves no tech bit, but it is a real
            // volume that can be read, copied, burned or translated.
            if self.tribes[ti].materials >= 2.0
                && self.rng.gen_bool((0.06 * dt_days).min(0.4) as f64)
            {
                let candidate = lib_indices.iter().copied().find(|&li| {
                    let lib = &self.knowledge.libraries[li];
                    lib.write_cooldown <= 0.0
                        && lib.has_room()
                        && lib.books.iter().filter(|b| b.discovery == 0).count() < 2
                });
                if let Some(li) = candidate {
                    let topic = Concept::from_index(
                        ((year as usize)
                            .wrapping_add(tid as usize * 5)
                            .wrapping_add(self.knowledge.libraries[li].used_shelves()))
                            % Concept::ALL.len(),
                    );
                    let quality = (0.25 + beings.education_level[scholar] * 0.40 + skill * 0.20)
                        .clamp(0.15, 1.0);
                    let author_name = beings.names[scholar].clone();
                    let author_id = beings.ids[scholar];
                    if let Some(id) = self.knowledge.write_book(
                        tid,
                        author_id,
                        author_name,
                        topic,
                        0,
                        &language,
                        quality,
                        year * 365.25,
                    ) {
                        self.tribes[ti].materials = (self.tribes[ti].materials - 2.0).max(0.0);
                        self.knowledge.libraries[li].write_cooldown = 26.0;
                        let title = self
                            .knowledge
                            .book(tid, id)
                            .map(|b| b.spoken_title())
                            .unwrap_or_else(|| "…".to_string());
                        book_events.push(format!(
                            "🕯 {} philosopher #{} wrote '{}'",
                            self.tribes[ti].name, author_id, title
                        ));
                    }
                }
            }
        }
        for msg in book_events {
            logs.push(msg);
        }
    }

    /// Snapshot the real village into prerequisite facts. Completed buildings,
    /// living teachers, food reserves, road tiles and the institutions layer
    /// all contribute; no value is read from a cosmetic counter.
    fn make_civ_profile(
        planet: &Planet,
        tribe: &Tribe,
        members: &[usize],
        beings: &BeingsWorld,
        polity: Option<&Polity>,
    ) -> CivProfile {
        let mut homes = 0u32;
        let mut farms = 0u32;
        let mut clinics = 0u32;
        let mut schools = 0u32;
        let mut workshops = 0u32;
        let mut labs = 0u32;
        let mut markets = 0u32;
        let mut buildings = 0u32;
        for b in &tribe.buildings {
            if !b.is_operational() {
                continue;
            }
            buildings += 1;
            match b.kind {
                BuildingKind::Hut | BuildingKind::House | BuildingKind::Estate => homes += 1,
                BuildingKind::FarmPlot => farms += 1,
                BuildingKind::Clinic => clinics += 1,
                BuildingKind::Academy => schools += 1,
                BuildingKind::Workshop => workshops += 1,
                BuildingKind::Lab => labs += 1,
                BuildingKind::Market => markets += 1,
                _ => {}
            }
        }

        let mut teachers = 0u32;
        let mut scholars = 0u32;
        for &m in members {
            if beings.role[m] == CitizenRole::Scholar || beings.education_level[m] >= 0.28 {
                teachers += 1;
            }
            if beings.role[m] == CitizenRole::Scholar {
                scholars += 1;
            }
        }

        let population = members.len() as u32;
        let daily_need = population as f32 * 0.055;
        let reserve_days = if daily_need > 0.0 {
            (tribe.food_stock + farms as f32 * 12.0) / daily_need
        } else {
            0.0
        };
        let food_surplus = (reserve_days / 30.0).clamp(0.0, 12.0);
        let roads = Self::road_quality(planet, tribe);
        let courts = polity.map(|p| p.courts as u32).unwrap_or(0);
        let infrastructure = 0.5
            + homes as f32 * 0.5
            + farms as f32 * 0.8
            + clinics as f32
            + schools as f32 * 2.0
            + workshops as f32 * 2.0
            + labs as f32 * 3.0
            + markets as f32
            + courts as f32
            + roads * 4.0;
        let laws = polity
            .map(|p| {
                p.laws.property_rights * 0.35
                    + p.laws.court_independence * 0.25
                    + p.laws.speech_freedom * 0.20
                    + p.laws.tax_progressivity * 0.20
            })
            .unwrap_or(0.18)
            .clamp(0.0, 1.0);
        let legitimacy = polity
            .map(|p| p.legitimacy)
            .unwrap_or(tribe.approval * 0.8)
            .clamp(0.0, 1.0);
        // Completed technology is institutional knowledge, not just living
        // memory. Fold the authoritative TechState into the discovery snapshot
        // so a workshop, laboratory or launch site keeps working after the
        // original knowers die. The legacy mask alone is only a cache.
        let mut proven_discoveries = tribe.known_discoveries;
        for id in TechId::ALL {
            if tribe.tech.is_complete(id) {
                proven_discoveries |= id.legacy_bit();
            }
        }
        let has = |d: Discovery| (proven_discoveries & d as u16) != 0;
        let industry = workshops >= 1 && has(Discovery::Smelting);
        let science =
            has(Discovery::Writing) && (has(Discovery::Engineering) || labs >= 1) && teachers >= 1;
        let animal_domestication =
            has(Discovery::Agriculture) && has(Discovery::FlintTools) && farms >= 1 && homes >= 1;

        CivProfile {
            population,
            food_surplus,
            discoveries: proven_discoveries,
            buildings,
            homes,
            farms,
            clinics,
            schools,
            workshops,
            labs,
            markets,
            courts,
            teachers,
            scholars,
            materials: tribe.materials,
            goods: tribe.goods_stock,
            laws,
            legitimacy,
            infrastructure,
            roads,
            industry,
            science,
            animal_domestication,
        }
    }

    /// Fraction of nearby land covered by physical road tiles (0..1). This
    /// uses the planet's real road layer, so prerequisites cannot be met by a
    /// fake "has_roads" flag.
    fn road_quality(planet: &Planet, tribe: &Tribe) -> f32 {
        let radius = (tribe.territory_radius * 0.55).clamp(8.0, 28.0) as i32;
        let cx = tribe.center_x as i32;
        let cy = tribe.center_y as i32;
        let mut land = 0u32;
        let mut paved = 0u32;
        for oy in (-radius..=radius).step_by(3) {
            let ty = Planet::clamp_y(cy + oy);
            for ox in (-radius..=radius).step_by(3) {
                let tx = Planet::wrap_x(cx + ox);
                let idx = ty * GRID_W + tx;
                if planet.biome[idx].is_water() {
                    continue;
                }
                land += 1;
                if planet.road[idx] >= 20 {
                    paved += 1;
                }
            }
        }
        if land == 0 {
            0.0
        } else {
            (paved as f32 / land as f32 * 4.0).clamp(0.0, 1.0)
        }
    }

    fn gov_from_regime(regime: Regime) -> GovType {
        match regime {
            Regime::TribalCouncil => GovType::TribalCouncil,
            Regime::Chiefdom => GovType::Chiefdom,
            Regime::Kingdom => GovType::Kingdom,
            Regime::Empire => GovType::Empire,
            Regime::Republic | Regime::Revolutionary => GovType::Republic,
            Regime::Technocracy => GovType::Technocracy,
            Regime::EmergencyRule | Regime::Dictatorship => GovType::EmergencyRule,
        }
    }

    fn tribe_name(&self, tribe_id: u32) -> String {
        self.tribes
            .iter()
            .find(|t| t.id == tribe_id)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| format!("Tribe #{}", tribe_id))
    }

    /// Apply political events to the real world. Theft and corruption move
    /// existing citizen wealth; regime changes rewrite the tribe's government
    /// and leader. The institutions module never mutates beings directly.
    fn apply_institution_event(
        &mut self,
        event: InstitutionEvent,
        year: f64,
        beings: &mut BeingsWorld,
    ) {
        match event {
            InstitutionEvent::Theft {
                tribe_id,
                thief_id,
                victim_id,
                amount,
            } => {
                let (Some(thief), Some(victim)) =
                    (beings.index_of_id(thief_id), beings.index_of_id(victim_id))
                else {
                    return;
                };
                let moved = amount.min(beings.wealth[victim].max(0.0));
                if moved <= 0.0 {
                    return;
                }
                beings.wealth[victim] -= moved;
                beings.wealth[thief] += moved;
                if self.rng.gen_bool(0.22) {
                    let name = self.tribe_name(tribe_id);
                    beings.add_bio(
                        thief,
                        year,
                        format!("Stole {:.1} wealth in {}", moved, name),
                    );
                }
                if moved > 0.8 {
                    self.push_log(
                        year,
                        format!(
                            "🔪 A theft in {} moved {:.1} wealth",
                            self.tribe_name(tribe_id),
                            moved
                        ),
                    );
                }
            }
            InstitutionEvent::CourtBuilt { tribe_id, cost } => {
                let _ = self.economy.spend_treasury(tribe_id, cost);
                self.push_log(
                    year,
                    format!("⚖ {} funded a courthouse", self.tribe_name(tribe_id)),
                );
            }
            InstitutionEvent::PoliceHired { tribe_id, cost } => {
                let _ = self.economy.spend_treasury(tribe_id, cost);
                self.push_log(
                    year,
                    format!("🛡 {} hired a police company", self.tribe_name(tribe_id)),
                );
            }
            InstitutionEvent::PrisonBuilt { tribe_id, cost } => {
                let _ = self.economy.spend_treasury(tribe_id, cost);
                self.push_log(
                    year,
                    format!(
                        "⛓ {} opened a lawful prison (courts + written law required)",
                        self.tribe_name(tribe_id)
                    ),
                );
            }
            InstitutionEvent::CorruptionScandal { tribe_id, stolen } => {
                let _ = self.economy.spend_treasury(tribe_id, stolen);
                let leader = self
                    .tribes
                    .iter()
                    .find(|t| t.id == tribe_id)
                    .and_then(|t| t.leader_id);
                if let Some(leader) = leader {
                    if let Some(idx) = beings.index_of_id(leader) {
                        beings.wealth[idx] += money_to_units(stolen);
                    }
                }
            }
            InstitutionEvent::Scandal {
                tribe_id,
                amount,
                ..
            } => {
                if let Some(t) = self.tribes.iter_mut().find(|t| t.id == tribe_id) {
                    t.approval = (t.approval - (0.025 + (amount as f32 * 0.00001).min(0.04)))
                        .max(0.02);
                }
                self.push_log(
                    year,
                    format!(
                        "📰 A graft scandal shook {} ({:.2} wealth exposed)",
                        self.tribe_name(tribe_id),
                        money_to_units(amount)
                    ),
                );
            }
            InstitutionEvent::Audit {
                tribe_id,
                cost,
                recovered,
                caught,
                ..
            } => {
                let _ = self.economy.spend_treasury(tribe_id, cost);
                if recovered > 0 {
                    self.economy.credit_treasury(tribe_id, recovered);
                }
                self.push_log(
                    year,
                    format!(
                        "🧾 {} audited its offices: {} recovered{}",
                        self.tribe_name(tribe_id),
                        money_to_units(recovered),
                        if caught { ", officials cautioned" } else { "" }
                    ),
                );
            }
            InstitutionEvent::Recall {
                tribe_id,
                old_leader,
                new_leader,
                reason,
            } => {
                if let Some(t) = self.tribes.iter_mut().find(|t| t.id == tribe_id) {
                    t.leader_id = new_leader;
                    t.approval = (t.approval + 0.05).min(0.99);
                }
                if let Some(id) = new_leader {
                    if let Some(idx) = beings.index_of_id(id) {
                        beings.autonomy.record(
                            idx,
                            Outcome::Promoted,
                            year * 365.25,
                            1.2,
                        );
                        beings.add_bio(idx, year, "Recalled the old leader".to_string());
                    }
                }
                self.push_log(
                    year,
                    format!(
                        "🗳 {} recalled leader {} ({})",
                        self.tribe_name(tribe_id),
                        old_leader
                            .map(|id| format!("#{id}"))
                            .unwrap_or_else(|| "vacant".to_string()),
                        reason
                    ),
                );
            }
            InstitutionEvent::RegimeChanged {
                tribe_id,
                regime,
                leader_id,
            } => {
                let name = self.tribe_name(tribe_id);
                if let Some(t) = self.tribes.iter_mut().find(|t| t.id == tribe_id) {
                    t.gov_type = Self::gov_from_regime(regime);
                    if let Some(id) = leader_id {
                        t.leader_id = Some(id);
                        if let Some(idx) = beings.index_of_id(id) {
                            beings.autonomy.record(
                                idx,
                                Outcome::Promoted,
                                year * 365.25,
                                1.0,
                            );
                        }
                    }
                    if regime.is_authoritarian() {
                        t.tax_rate = (t.tax_rate + 0.12).min(0.88);
                        t.approval = (t.approval - 0.10).max(0.05);
                    } else {
                        t.approval = (t.approval + 0.08).min(0.99);
                    }
                }
                self.push_log(year, format!("🏛 {} is now a {}", name, regime.name()));
            }
            InstitutionEvent::Coup {
                tribe_id,
                success,
                new_leader,
                ..
            } => {
                if success {
                    if let Some(id) = new_leader {
                        if let Some(idx) = beings.index_of_id(id) {
                            beings.autonomy.record(
                                idx,
                                Outcome::Promoted,
                                year * 365.25,
                                2.0,
                            );
                            beings.add_bio(idx, year, "Seized power in a coup".to_string());
                        }
                    }
                    self.push_log(
                        year,
                        format!("👑 A coup seized power in {}", self.tribe_name(tribe_id)),
                    );
                }
            }
            InstitutionEvent::Revolution {
                tribe_id,
                success,
                new_leader,
                ..
            } => {
                for i in 0..beings.len() {
                    if beings.tribe_id[i] == Some(tribe_id) {
                        beings.autonomy.record(
                            i,
                            Outcome::Revolution,
                            year * 365.25,
                            if success { 1.0 } else { -0.6 },
                        );
                    }
                }
                if success {
                    if let Some(id) = new_leader {
                        if let Some(idx) = beings.index_of_id(id) {
                            beings.autonomy.record(
                                idx,
                                Outcome::Promoted,
                                year * 365.25,
                                2.0,
                            );
                            beings.add_bio(
                                idx,
                                year,
                                "Rose from the revolution to lead".to_string(),
                            );
                        }
                    }
                }
                self.push_log(
                    year,
                    format!(
                        "{} in {}",
                        if success {
                            "✊ A revolution succeeded"
                        } else {
                            "A revolution was crushed"
                        },
                        self.tribe_name(tribe_id)
                    ),
                );
            }
            InstitutionEvent::LawAdopted {
                tribe_id,
                law,
                value,
            } => {
                self.push_log(
                    year,
                    format!(
                        "📜 {} adopted {} ({:.2})",
                        self.tribe_name(tribe_id),
                        law,
                        value
                    ),
                );
            }
            InstitutionEvent::LawEnacted {
                tribe_id,
                tier,
                development,
            } => {
                self.push_log(
                    year,
                    format!(
                        "📜 {} revised its law code under a {} (development {:.2})",
                        self.tribe_name(tribe_id),
                        tier,
                        development
                    ),
                );
            }
            InstitutionEvent::CourtRuling(outcome) => {
                self.apply_court_outcome(outcome, year, beings);
            }
            InstitutionEvent::OfficialCorruption {
                tribe_id,
                official,
                kind,
                amount,
            } => {
                let _ = self.economy.spend_treasury(tribe_id, amount);
                if let Some(official) = official {
                    if let Some(idx) = beings.index_of_id(official) {
                        beings.wealth[idx] += money_to_units(amount);
                    }
                }
                if let Some(t) = self.tribes.iter_mut().find(|t| t.id == tribe_id) {
                    t.approval = (t.approval - (amount as f32 * 0.00004)).max(0.02);
                }
                if amount >= 200 {
                    self.push_log(
                        year,
                        format!(
                            "💰 An official {} in {} took {:.2} wealth",
                            kind,
                            self.tribe_name(tribe_id),
                            money_to_units(amount)
                        ),
                    );
                }
            }
        }
    }

    /// Apply the material sentence of a court case. Fines move existing wealth
    /// to the treasury and victim; labour and prison cost real working time;
    /// exile removes a real citizen from the settlement.
    fn apply_court_outcome(
        &mut self,
        outcome: CourtOutcome,
        year: f64,
        beings: &mut BeingsWorld,
    ) {
        let serious = matches!(
            outcome.kind,
            CrimeKind::Sabotage | CrimeKind::Treason | CrimeKind::Assault
        );
        let Some(idx) = outcome.accused.and_then(|id| beings.index_of_id(id)) else {
            if serious {
                self.push_log(
                    year,
                    format!(
                        "⚖ {} case in {} ended without a defendant",
                        outcome.kind.name(),
                        self.tribe_name(outcome.tribe_id)
                    ),
                );
            }
            return;
        };
        match outcome.punishment {
            Punishment::Fine { amount } => {
                let due = money_to_units(amount);
                let paid = due.min(beings.wealth[idx].max(0.0));
                if paid > 0.0 {
                    beings.wealth[idx] -= paid;
                    let mut to_victim = 0.0;
                    if let Some(victim_id) = outcome.victim {
                        if let Some(v) = beings.index_of_id(victim_id) {
                            to_victim = paid * 0.5;
                            beings.wealth[v] += to_victim;
                        }
                    }
                    let to_treasury = money_from_units(paid - to_victim);
                    if to_treasury > 0 {
                        self.economy.credit_treasury(outcome.tribe_id, to_treasury);
                    }
                    if serious || amount >= 200 {
                        self.push_log(
                            year,
                            format!(
                                "⚖ {} fined {:.2} in {}",
                                outcome
                                    .accused
                                    .map(|id| format!("#{id}"))
                                    .unwrap_or_default(),
                                paid,
                                self.tribe_name(outcome.tribe_id)
                            ),
                        );
                    }
                }
            }
            Punishment::Labor { days } => {
                beings.energy[idx] = (beings.energy[idx] - days * 0.12).max(0.0);
                beings.add_bio(
                    idx,
                    year,
                    format!("Sentenced to {:.0} days of labour", days),
                );
            }
            Punishment::Prison { days } => {
                // Incarceration consumes the prisoner's working time and a
                // small upkeep from the treasury.
                beings.energy[idx] = (beings.energy[idx] - days * 0.10).max(0.0);
                let upkeep = money_from_units(days * 0.02);
                if upkeep > 0 {
                    let _ = self.economy.spend_treasury(outcome.tribe_id, upkeep);
                }
                beings.add_bio(idx, year, format!("Imprisoned for {:.0} days", days));
                if serious {
                    self.push_log(
                        year,
                        format!(
                            "⛓ {} imprisoned for {} in {}",
                            outcome
                                .accused
                                .map(|id| format!("#{id}"))
                                .unwrap_or_default(),
                            outcome.kind.name(),
                            self.tribe_name(outcome.tribe_id)
                        ),
                    );
                }
            }
            Punishment::Exile => {
                let name = self.tribe_name(outcome.tribe_id);
                beings.tribe_id[idx] = None;
                beings.home_id[idx] = None;
                beings.add_bio(idx, year, format!("Exiled from {}", name));
                self.push_log(
                    year,
                    format!(
                        "🚪 {} was exiled from {}",
                        outcome
                            .accused
                            .map(|id| format!("#{id}"))
                            .unwrap_or_default(),
                        name
                    ),
                );
            }
            Punishment::None => {
                if matches!(outcome.verdict, crate::sim::law::Verdict::Bribed) && serious {
                    self.push_log(
                        year,
                        format!(
                            "💸 A {} case in {} ended in a bribe",
                            outcome.kind.name(),
                            self.tribe_name(outcome.tribe_id)
                        ),
                    );
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Society consequences
    // ------------------------------------------------------------------

    /// Apply the bounded society report to real beings and treasuries. Rent
    /// moves wealth, crimes move loot/damage, courts collect fines, and
    /// migration physically relocates citizens into the destination village.
    fn apply_society_report(
        &mut self,
        report: &SocietyReport,
        planet: &Planet,
        beings: &mut BeingsWorld,
        year: f64,
    ) {
        // 1. Rent: a real transfer between households.
        let mut rent_received = 0.0_f32;
        for transfer in &report.rent {
            let Some(i) = beings.index_of_id(transfer.member_id) else {
                continue;
            };
            if transfer.delta > 0.0 {
                beings.wealth[i] = (beings.wealth[i] + transfer.delta).max(0.0);
                rent_received += transfer.delta;
            } else {
                let due = (-transfer.delta).min(beings.wealth[i].max(0.0));
                beings.wealth[i] -= due;
            }
        }
        self.social_stats.rent_moved += rent_received;

        // 2. Crimes: theft, assault and smuggling have physical consequences.
        let mut convictions = 0u64;
        for crime in &report.crimes {
            self.apply_crime(crime, beings, year);
            if crime.convicted {
                convictions += 1;
            }
        }

        // 3. Migration: move the citizen, not an abstract population counter.
        for migration in &report.migrations {
            self.apply_migration(migration, planet, beings, year);
        }

        let migrations = report.migrations.len() as u64;
        let crimes = report.crimes.len() as u64;
        self.social_stats.migrations = self.social_stats.migrations.saturating_add(migrations);
        self.social_stats.crimes = self.social_stats.crimes.saturating_add(crimes);
        self.social_stats.convictions = self.social_stats.convictions.saturating_add(convictions);
        self.social_stats.promotions = self
            .social_stats
            .promotions
            .saturating_add(report.mobility.iter().filter(|m| m.to > m.from).count() as u64);
        self.social_stats.demotions = self
            .social_stats
            .demotions
            .saturating_add(report.mobility.iter().filter(|m| m.to < m.from).count() as u64);

        for msg in &report.log {
            self.push_log(year, msg.clone());
        }
        if convictions > 0 {
            self.push_log(
                year,
                format!("⚖ Courts resolved {} crime case(s)", convictions),
            );
        }
    }

    fn apply_crime(&mut self, crime: &CrimeEvent, beings: &mut BeingsWorld, year: f64) {
        match crime.kind {
            SocietyCrimeKind::Theft => {
                let Some(vi) = crime.victim_id.and_then(|id| beings.index_of_id(id)) else {
                    return;
                };
                let stolen = crime.amount.min(beings.wealth[vi].max(0.0));
                if stolen <= 0.0 {
                    return;
                }
                beings.wealth[vi] -= stolen;
                if let Some(oi) = beings.index_of_id(crime.offender_id) {
                    beings.wealth[oi] += stolen;
                }
            }
            SocietyCrimeKind::Assault => {
                if let Some(vi) = crime.victim_id.and_then(|id| beings.index_of_id(id)) {
                    beings.energy[vi] = (beings.energy[vi] - crime.amount).max(0.0);
                    beings.add_bio(vi, year, "Was assaulted".to_string());
                }
            }
            SocietyCrimeKind::Smuggling => {
                if let Some(t) = self.tribes.iter_mut().find(|t| t.id == crime.tribe_id) {
                    t.goods_stock = (t.goods_stock - crime.amount).max(0.0);
                }
                if let Some(oi) = beings.index_of_id(crime.offender_id) {
                    beings.wealth[oi] += crime.amount * 0.6;
                }
            }
        }
        if crime.convicted {
            if let Some(oi) = beings.index_of_id(crime.offender_id) {
                let due = crime.fine.min(beings.wealth[oi].max(0.0));
                beings.wealth[oi] -= due;
                if due > 0.0 {
                    let cents = money_from_units(due);
                    if cents > 0 {
                        self.economy.credit_treasury(crime.tribe_id, cents);
                    }
                }
                beings.add_bio(
                    oi,
                    year,
                    format!("Convicted of {} in court", crime.kind.name()),
                );
            }
            if let Some(p) = self.institutions.polities.get_mut(&crime.tribe_id) {
                p.thefts = p.thefts.saturating_add(1);
            }
        }
    }

    fn apply_migration(
        &mut self,
        migration: &MigrationEvent,
        planet: &Planet,
        beings: &mut BeingsWorld,
        year: f64,
    ) {
        let Some(i) = beings.index_of_id(migration.being_id) else {
            return;
        };
        // The person may already have died or been moved by another system.
        if beings.tribe_id[i] != Some(migration.from_tribe) {
            return;
        }
        let Some(dest) = self
            .tribes
            .iter()
            .find(|t| t.id == migration.to_tribe)
            .map(|t| {
                (
                    t.id,
                    t.center_x,
                    t.center_y,
                    t.culture,
                    t.language.clone(),
                    t.name.clone(),
                )
            })
        else {
            return;
        };
        let (dest_id, cx, cy, culture, language, name) = dest;
        beings.tribe_id[i] = Some(dest_id);
        beings.culture[i] = culture;
        beings.adopt_tribe_language(i, &language);
        beings.home_id[i] = None;
        beings.work_id[i] = None;
        beings.mine_entrance[i] = None;
        beings.leave_building(i);
        // Deterministic placement in the destination territory.
        let mut h = migration
            .being_id
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        h ^= h >> 33;
        let angle = (h & 0xffff) as f32 / 65_535.0 * std::f32::consts::TAU;
        // Find the nearest dry tile around the destination centre. A migrant
        // must never be placed in a river or the sea just because the random
        // ring happened to land on water.
        let mut placed = None;
        'rings: for ring in 0..14 {
            let dist = 4.0 + ring as f32 * 4.0;
            for step in 0..16 {
                let a = angle + step as f32 * std::f32::consts::TAU / 16.0 + ring as f32 * 0.37;
                let tx = (cx + a.cos() * dist).rem_euclid(GRID_W as f32);
                let ty = (cy + a.sin() * dist).clamp(12.0, (GRID_H - 13) as f32);
                if !planet.is_water_at(tx, ty) {
                    placed = Some((tx, ty));
                    break 'rings;
                }
            }
        }
        let (px, py) = placed.unwrap_or_else(|| {
            (
                cx.rem_euclid(GRID_W as f32),
                cy.clamp(12.0, (GRID_H - 13) as f32),
            )
        });
        beings.x[i] = px;
        beings.y[i] = py;
        beings.energy[i] = (beings.energy[i] * 0.85).max(0.0);
        beings.add_bio(
            i,
            year,
            format!("Migrated from tribe #{} to {}", migration.from_tribe, name),
        );
    }

    // ------------------------------------------------------------------
    // Interiors
    // ------------------------------------------------------------------

    /// Keep one cutaway layout per completed building. Layouts are generated
    /// from the building kind and id, so no extra authored room data is
    /// required and an upgrade (Hut -> House) regenerates automatically.
    pub fn sync_interiors(&mut self) {
        let live: HashMap<u32, (u32, BuildingKind)> = self
            .tribes
            .iter()
            .flat_map(|t| {
                t.buildings
                    .iter()
                    .filter(|b| b.construction_left <= 0.0)
                    .map(move |b| (b.id, (t.id, b.kind)))
            })
            .collect();
        self.interiors.retain(|i| {
            live.get(&i.building_id)
                .map(|(tid, kind)| *tid == i.tribe_id && *kind == i.kind)
                .unwrap_or(false)
        });
        let known: std::collections::HashSet<u32> =
            self.interiors.iter().map(|i| i.building_id).collect();
        for (bid, (tid, kind)) in live {
            if known.contains(&bid) {
                continue;
            }
            self.interiors
                .push(BuildingInterior::generate(bid, tid, kind));
        }
    }

    pub fn interior(&self, building_id: u32) -> Option<&BuildingInterior> {
        self.interiors.iter().find(|i| i.building_id == building_id)
    }

    pub fn interior_mut(&mut self, building_id: u32) -> Option<&mut BuildingInterior> {
        self.interiors
            .iter_mut()
            .find(|i| i.building_id == building_id)
    }

    /// Derive who is actually inside from movement states: residents resting
    /// at home, students at their assigned Academy, workers at their workshop,
    /// and covert agents currently observing the same building.
    pub fn interior_occupants(
        &self,
        building_id: u32,
        beings: &BeingsWorld,
    ) -> Vec<InteriorOccupant> {
        let Some(interior) = self.interior(building_id) else {
            return Vec::new();
        };
        let Some(tribe) = self.tribes.iter().find(|t| t.id == interior.tribe_id) else {
            return Vec::new();
        };
        let Some(building) = tribe.buildings.iter().find(|b| b.id == building_id) else {
            return Vec::new();
        };
        let footprint = building.footprint_tiles.max(1.0);
        let near_r2 = (footprint * 0.75 + 8.0).powi(2);
        let mut candidates: Vec<(usize, IndoorActivity)> = Vec::new();

        for i in 0..beings.len() {
            if beings.tribe_id[i] != Some(tribe.id) {
                continue;
            }
            let dx = SpatialGrid::wrapped_dx(beings.x[i], building.x);
            let dy = beings.y[i] - building.y;
            let d2 = dx * dx + dy * dy;
            let activity = match interior.kind {
                BuildingKind::Hut | BuildingKind::House | BuildingKind::Estate => {
                    if beings.home_id[i] == Some(building_id) && beings.inside_home[i] {
                        if beings.energy[i] < beings.max_energy[i] * 0.35 {
                            Some(IndoorActivity::Sleeping)
                        } else {
                            Some(IndoorActivity::Resting)
                        }
                    } else {
                        None
                    }
                }
                BuildingKind::Academy | BuildingKind::Lab => {
                    if beings.school_building_id[i] == Some(building_id)
                        && beings.studying_at_school[i]
                    {
                        Some(IndoorActivity::Studying)
                    } else if beings.work_id[i] == Some(building_id) && beings.working[i] {
                        Some(if interior.kind == BuildingKind::Lab {
                            IndoorActivity::Researching
                        } else {
                            IndoorActivity::Reading
                        })
                    } else {
                        None
                    }
                }
                BuildingKind::Workshop => {
                    if beings.work_id[i] == Some(building_id) && beings.working[i] {
                        Some(IndoorActivity::Crafting)
                    } else {
                        None
                    }
                }
                BuildingKind::Clinic => {
                    if beings.work_id[i] == Some(building_id) && beings.working[i] {
                        Some(IndoorActivity::Healing)
                    } else if beings.infection_strain[i].is_some() && d2 <= near_r2 {
                        Some(IndoorActivity::Healing)
                    } else {
                        None
                    }
                }
                BuildingKind::FarmPlot => {
                    if beings.work_id[i] == Some(building_id) && beings.working[i] {
                        Some(IndoorActivity::Farming)
                    } else {
                        None
                    }
                }
                BuildingKind::Barn => {
                    if beings.work_id[i] == Some(building_id) && beings.working[i] {
                        Some(IndoorActivity::Working)
                    } else {
                        None
                    }
                }
                BuildingKind::Market => {
                    if beings.work_id[i] == Some(building_id) && beings.working[i] {
                        Some(IndoorActivity::Shopping)
                    } else if d2 <= near_r2 && beings.age_days[i] > 8.0 {
                        Some(IndoorActivity::Shopping)
                    } else {
                        None
                    }
                }
                BuildingKind::Hearth => {
                    if d2 <= near_r2 && !beings.inside_home[i] {
                        Some(IndoorActivity::Socializing)
                    } else {
                        None
                    }
                }
                BuildingKind::Launchpad => {
                    if beings.work_id[i] == Some(building_id) && beings.working[i] {
                        Some(IndoorActivity::LaunchPrep)
                    } else {
                        None
                    }
                }
            };
            if let Some(activity) = activity {
                candidates.push((i, activity));
            }
        }

        let capacity: usize = interior.rooms.iter().map(|r| r.kind.capacity()).sum();
        let mut occupants = Vec::new();
        for (order, (i, activity)) in candidates.into_iter().take(capacity).enumerate() {
            let room = interior
                .room_for_activity(activity)
                .or_else(|| interior.rooms.first());
            let Some(room) = room else { break };
            let seat = order % room.kind.capacity().max(1);
            let local_x = room.x + room.w * (0.18 + 0.26 * (seat % 3) as f32);
            let local_y = room.y + room.h * (0.24 + 0.28 * ((seat / 3) % 2) as f32);
            occupants.push(InteriorOccupant {
                being_id: beings.ids[i],
                name: beings.names[i].clone(),
                role: beings.role[i],
                activity,
                room_id: room.id,
                room_kind: room.kind,
                local_x: local_x.min(0.94),
                local_y: local_y.min(0.94),
                covert: false,
            });
        }

        // The player is an observer: covert occupants are visible as such even
        // though their target settlement has not detected them yet. Only an
        // agent who has actually reached the target and is observing or
        // stealing is inside; travelling and exfiltrating agents stay outside.
        for (order, agent) in self
            .espionage
            .agents_at_building(building_id)
            .filter(|agent| {
                matches!(
                    agent.state,
                    crate::sim::espionage::SpyState::Observing
                        | crate::sim::espionage::SpyState::Stealing
                ) && {
                    let dx = SpatialGrid::wrapped_dx(agent.x, building.x);
                    let dy = agent.y - building.y;
                    dx * dx + dy * dy <= near_r2
                }
            })
            .take(capacity.saturating_sub(occupants.len()))
            .enumerate()
        {
            let activity = if agent.state == crate::sim::espionage::SpyState::Stealing {
                IndoorActivity::Stealing
            } else {
                IndoorActivity::Observing
            };
            let room = interior
                .room_for_activity(activity)
                .or_else(|| interior.rooms.first());
            let Some(room) = room else { break };
            let seat = order;
            let local_x = room.x + room.w * (0.20 + 0.24 * (seat % 3) as f32);
            let local_y = room.y + room.h * (0.28 + 0.24 * ((seat / 3) % 2) as f32);
            let role = beings
                .index_of_id(agent.being_id)
                .map(|i| beings.role[i])
                .unwrap_or(CitizenRole::Forager);
            occupants.push(InteriorOccupant {
                being_id: agent.being_id,
                name: agent.name.clone(),
                role,
                activity,
                room_id: room.id,
                room_kind: room.kind,
                local_x: local_x.min(0.94),
                local_y: local_y.min(0.94),
                covert: true,
            });
        }

        occupants
    }

    // ------------------------------------------------------------------
    // Daily public life
    // ------------------------------------------------------------------

    pub fn active_public_events(&self) -> impl Iterator<Item = &PublicEvent> {
        self.public_events.iter().filter(|e| e.active())
    }

    pub fn public_events_for(&self, tribe_id: u32) -> impl Iterator<Item = &PublicEvent> {
        self.public_events
            .iter()
            .filter(move |e| e.tribe_id == tribe_id && e.active())
    }

    fn push_event_log(&mut self, year: f64, msg: String) {
        if self.event_log.len() >= 64 {
            self.event_log.pop_front();
        }
        self.event_log
            .push_back(format!("[Yr {:.1}] {}", year, msg));
    }

    fn choose_event_kind(&mut self, tribe_index: usize) -> PublicEventKind {
        let (advanced, at_war, approval) = {
            let t = &self.tribes[tribe_index];
            (
                t.era >= TechEra::WritingAndSchools,
                self.relations
                    .iter()
                    .any(|r| r.at_war && (r.a == t.id || r.b == t.id)),
                t.approval,
            )
        };
        let roll = self.public_rng.gen::<f32>();
        if advanced && at_war && roll < 0.38 {
            PublicEventKind::Speech
        } else if advanced && approval < 0.52 && roll < 0.34 {
            PublicEventKind::Speech
        } else if roll < 0.28 {
            PublicEventKind::Celebration
        } else if roll < 0.53 {
            PublicEventKind::Gathering
        } else if advanced && roll < 0.79 {
            PublicEventKind::Speech
        } else {
            PublicEventKind::Festival
        }
    }

    fn start_public_event(
        &mut self,
        tribe_index: usize,
        kind: PublicEventKind,
        beings: &mut BeingsWorld,
        year: f64,
        logs: &mut Vec<String>,
    ) {
        let (tribe_id, name, center, language, food, schools, markets, era, leader_id) = {
            let t = &self.tribes[tribe_index];
            (
                t.id,
                t.name.clone(),
                (t.center_x, t.center_y),
                t.language.clone(),
                t.food_stock,
                t.schools,
                t.markets,
                t.era,
                t.leader_id,
            )
        };
        let site = {
            let t = &self.tribes[tribe_index];
            t.buildings
                .iter()
                .filter(|b| b.construction_left <= 0.0)
                .find(|b| b.kind == BuildingKind::Market)
                .or_else(|| {
                    t.buildings
                        .iter()
                        .filter(|b| b.construction_left <= 0.0)
                        .find(|b| b.kind == BuildingKind::Hearth)
                })
                .or_else(|| {
                    t.buildings
                        .iter()
                        .filter(|b| b.construction_left <= 0.0)
                        .find(|b| matches!(b.kind, BuildingKind::Academy | BuildingKind::Lab))
                })
                .map(|b| (b.x, b.y))
                .unwrap_or(center)
        };

        let members: Vec<usize> = (0..beings.len())
            .filter(|&i| beings.tribe_id[i] == Some(tribe_id))
            .collect();
        if members.is_empty() {
            return;
        }
        let speaker = members
            .iter()
            .copied()
            .find(|&i| leader_id == Some(beings.ids[i]))
            .or_else(|| {
                members.iter().copied().max_by(|&a, &b| {
                    (beings.education_level[a] + beings.affection[a] * 0.2)
                        .total_cmp(&(beings.education_level[b] + beings.affection[b] * 0.2))
                })
            });
        let speaker_name = speaker.map(|i| beings.names[i].clone());
        let speaker_education = speaker.map(|i| beings.education_level[i]).unwrap_or(0.25);
        let at_war = self
            .relations
            .iter()
            .any(|r| r.at_war && (r.a == tribe_id || r.b == tribe_id));
        let topic = if at_war {
            Concept::Peace
        } else if food < 30.0 {
            Concept::Food
        } else if schools > 0 {
            Concept::Knowledge
        } else {
            Concept::Kin
        };

        let culture_factor = (1.0
            + era as usize as f32 * 0.09
            + if schools > 0 { 0.16 } else { 0.0 }
            + if markets > 0 { 0.07 } else { 0.0 })
        .clamp(1.0, 2.2);
        let (affection_gain, trust_gain) = match kind {
            PublicEventKind::Celebration => (0.085, 0.030),
            PublicEventKind::Gathering => (0.050, 0.018),
            PublicEventKind::Speech => (0.035, 0.045),
            PublicEventKind::Festival => (0.105, 0.055),
            PublicEventKind::Birth => (0.060, 0.020),
        };
        for &i in &members {
            beings.affection[i] = (beings.affection[i] + affection_gain * culture_factor).min(1.0);
            beings.civic_trust[i] = (beings.civic_trust[i] + trust_gain * culture_factor).min(1.0);
            beings.social_need[i] = (beings.social_need[i] - 0.16).max(0.0);
        }
        if kind == PublicEventKind::Speech {
            let delta = 0.008 + speaker_education * 0.020;
            let t = &mut self.tribes[tribe_index];
            t.approval = (t.approval + delta).min(0.99);
        } else if kind == PublicEventKind::Festival && food > 10.0 {
            let t = &mut self.tribes[tribe_index];
            t.food_stock = (t.food_stock - (members.len() as f32 * 0.08).min(8.0)).max(0.0);
        }

        let description = match kind {
            PublicEventKind::Speech => format!(
                "{} speaks of {}",
                speaker_name.as_deref().unwrap_or("a citizen"),
                language.surface(concept_term(topic))
            ),
            PublicEventKind::Celebration => format!("{} celebrates together", name),
            PublicEventKind::Gathering => format!("{} gathers in the square", name),
            PublicEventKind::Festival => format!("{} holds a festival", name),
            PublicEventKind::Birth => format!("a child is welcomed in {}", name),
        };
        let id = self.next_event_id;
        self.next_event_id += 1;
        let duration = match kind {
            PublicEventKind::Birth => 1.0,
            PublicEventKind::Speech => 1.2,
            PublicEventKind::Gathering => 1.6,
            PublicEventKind::Celebration => 2.2,
            PublicEventKind::Festival => 3.0,
        };
        let joy = members.iter().map(|&i| beings.affection[i]).sum::<f32>() / members.len() as f32;
        self.public_events.push(PublicEvent {
            id,
            tribe_id,
            kind,
            x: site.0,
            y: site.1,
            year,
            remaining_days: duration,
            total_days: duration,
            attendees: members.len(),
            speaker_id: speaker.map(|i| beings.ids[i]),
            speaker_name,
            topic,
            joy,
            description: description.clone(),
        });
        let msg = format!(
            "{} {} — {} attendees ({})",
            kind.icon(),
            description,
            members.len(),
            name
        );
        logs.push(msg.clone());
        self.push_event_log(year, msg);
    }

    /// Births, gatherings, speeches and festivals. This is a real daily-life
    /// layer: it consumes recorded births, changes affection/civic trust and
    /// seats public events at actual buildings.
    pub fn step_public_life(
        &mut self,
        beings: &mut BeingsWorld,
        dt_days: f32,
        year: f64,
        logs: &mut Vec<String>,
    ) {
        if dt_days <= 0.0 {
            return;
        }
        let births = beings.take_births();
        for birth in births {
            let Some(tid) = birth.tribe_id else {
                continue;
            };
            let Some(t_index) = self.tribes.iter().position(|t| t.id == tid) else {
                continue;
            };
            let name = self.tribes[t_index].name.clone();
            let parent_label = match &birth.second_parent_name {
                Some(other) => format!("{} and {}", birth.parent_name, other),
                None => birth.parent_name.clone(),
            };
            let mut event = PublicEvent {
                id: self.next_event_id,
                tribe_id: tid,
                kind: PublicEventKind::Birth,
                x: birth.x,
                y: birth.y,
                year,
                remaining_days: 1.0,
                total_days: 1.0,
                attendees: if birth.second_parent_id.is_some() { 2 } else { 1 },
                speaker_id: Some(birth.parent_id),
                speaker_name: Some(birth.parent_name.clone()),
                topic: Concept::Kin,
                joy: 0.8,
                description: format!("{} born to {}", birth.child_name, parent_label),
            };
            self.next_event_id += 1;
            if let Some(pi) = beings.index_of_id(birth.parent_id) {
                beings.affection[pi] = (beings.affection[pi] + 0.18).min(1.0);
                beings.civic_trust[pi] = (beings.civic_trust[pi] + 0.05).min(1.0);
            }
            if let Some(sp) = birth
                .second_parent_id
                .and_then(|pid| beings.index_of_id(pid))
            {
                beings.affection[sp] = (beings.affection[sp] + 0.18).min(1.0);
                beings.civic_trust[sp] = (beings.civic_trust[sp] + 0.05).min(1.0);
            }
            event.joy = beings
                .index_of_id(birth.parent_id)
                .map(|i| beings.affection[i])
                .unwrap_or(0.8);
            self.public_events.push(event);
            let msg = format!(
                "👶 {} was born {} in {} — welcome celebration",
                birth.child_name,
                if birth.at_home {
                    "at home"
                } else {
                    "in the settlement"
                },
                name
            );
            logs.push(msg.clone());
            self.push_event_log(year, msg);
        }

        for event in &mut self.public_events {
            event.remaining_days -= dt_days;
        }
        self.public_events.retain(|e| e.remaining_days > 0.0);

        self.event_cooldown_days -= dt_days;
        if self.event_cooldown_days > 0.0 || self.tribes.is_empty() {
            return;
        }

        let mut best: Option<(usize, PublicEventKind, f32)> = None;
        for ti in 0..self.tribes.len() {
            let (eligible, approval, member_count, has_market) = {
                let t = &self.tribes[ti];
                (
                    t.member_count >= 4,
                    t.approval,
                    t.member_count,
                    t.markets > 0,
                )
            };
            if !eligible {
                continue;
            }
            let kind = self.choose_event_kind(ti);
            let score = self.public_rng.gen_range(0.75..1.25)
                * (0.35
                    + approval
                    + if has_market { 0.12 } else { 0.0 }
                    + (member_count as f32 / 80.0).min(0.25));
            if best.map(|(_, _, s)| score > s).unwrap_or(true) {
                best = Some((ti, kind, score));
            }
        }

        if let Some((ti, kind, _)) = best {
            self.event_cooldown_days = 5.0 + self.public_rng.gen_range(0.0..8.0);
            self.start_public_event(ti, kind, beings, year, logs);
        }
    }

    fn relation_index(&self, a: u32, b: u32) -> Option<usize> {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        self.relations.iter().position(|r| (r.a, r.b) == (lo, hi))
    }

    pub fn get_relation(&self, a: u32, b: u32) -> TribeRelation {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        self.relation_index(lo, hi)
            .map(|i| self.relations[i])
            .unwrap_or_else(|| TribeRelation::new(lo, hi))
    }

    pub(crate) fn relation_mut(&mut self, a: u32, b: u32) -> &mut TribeRelation {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        if let Some(i) = self.relation_index(lo, hi) {
            return &mut self.relations[i];
        }
        self.relations.push(TribeRelation::new(lo, hi));
        let i = self.relations.len() - 1;
        &mut self.relations[i]
    }

    /// A war is only legal when the tribe has a real weapons industry, a
    /// scientific base and enough food surplus to spare soldiers from farming.
    fn tribe_can_declare_war(&self, tribe_id: u32) -> bool {
        self.civ_requirements
            .profile(tribe_id)
            .map(|profile| CivRequirements::new(profile.clone()).can_declare_war())
            .unwrap_or(false)
    }

    fn push_social(&mut self, year: f64, message: String) {
        if self.social_log.len() >= 36 {
            self.social_log.pop_front();
        }
        let line = format!("[Yr {:.1}] {}", year, message);
        self.social_log.push_back(line.clone());
        self.push_log(year, line);
    }

    fn process_social(&mut self, beings: &mut BeingsWorld, dt_days: f32, year: f64) {
        if self.tribes.len() < 2 || dt_days <= 0.0 {
            return;
        }
        self.social_cooldown -= dt_days;
        let ready = self.social_cooldown <= 0.0;
        if ready {
            self.social_cooldown = 3.0;
        }

        // A counteroffer waits at least one social tick, then the receiving
        // tribe evaluates it against its actual food and trust.
        if ready && !self.pending_offers.is_empty() {
            let now_day = year * 365.25;
            let pending = std::mem::take(&mut self.pending_offers);
            let mut keep = Vec::new();
            for p in pending {
                if now_day - p.created_day < 1.0 {
                    keep.push(p);
                    continue;
                }
                let fi = self.tribes.iter().position(|t| t.id == p.from_tribe);
                let ti = self.tribes.iter().position(|t| t.id == p.to_tribe);
                if let (Some(fi), Some(ti)) = (fi, ti) {
                    let trust = self.get_relation(p.from_tribe, p.to_tribe).trust;
                    let accept = self.tribes[ti].food_stock < 45.0
                        || trust > 0.52
                        || self.rng.gen_bool(0.30);
                    if accept {
                        let give = self.tribes[fi].food_stock.min(p.value as f32);
                        if give > 0.5 {
                            self.tribes[fi].food_stock -= give;
                            self.tribes[ti].food_stock =
                                (self.tribes[ti].food_stock + give).min(4000.0);
                            let t =
                                (self.get_relation(p.from_tribe, p.to_tribe).trust + 0.10).min(1.0);
                            self.relation_mut(p.from_tribe, p.to_tribe).trust = t;
                            self.social_stats.negotiations += 1;
                            let a = self.tribes[fi].name.clone();
                            let b = self.tribes[ti].name.clone();
                            self.push_social(
                                year,
                                format!("🤝 {} accepted {}'s counteroffer: {:.0} food", b, a, give),
                            );
                        }
                    } else {
                        let a = self.tribes[fi].name.clone();
                        let b = self.tribes[ti].name.clone();
                        self.push_social(year, format!("{} rejected {}'s counteroffer", b, a));
                    }
                }
            }
            self.pending_offers = keep;
        }

        // Wills are processed before death so a citizen can dispose of an
        // estate deliberately. This is not a UI event: wealth and goods move.
        let mut will_msgs: Vec<String> = Vec::new();
        let mut wills: Vec<(usize, u32, f32)> = Vec::new();
        for t in &self.tribes {
            for i in 0..beings.len() {
                if beings.tribe_id[i] != Some(t.id) || beings.has_will[i] {
                    continue;
                }
                if beings.age_days[i] > 245.0 || beings.energy[i] < beings.max_energy[i] * 0.06 {
                    wills.push((i, t.id, beings.wealth[i]));
                }
            }
        }
        for (i, tid, _wealth) in wills {
            if let Some(t) = self.tribes.iter_mut().find(|t| t.id == tid) {
                let estate = beings.wealth[i]
                    + beings.food_inv[i] * 0.4
                    + beings.goods_inv[i] * 0.8
                    + beings.wood_inv[i] * 0.5
                    + beings.ore_inv[i] * 0.6;
                // Prefer an actual younger heir in the same settlement.
                let heir = {
                    let mut best: Option<(usize, f32)> = None;
                    for j in 0..beings.len() {
                        if j == i
                            || beings.tribe_id[j] != Some(tid)
                            || beings.age_days[j] < 10.0
                            || beings.age_days[j] >= beings.age_days[i]
                        {
                            continue;
                        }
                        let dx = SpatialGrid::wrapped_dx(beings.x[i], beings.x[j]);
                        let dy = beings.y[i] - beings.y[j];
                        let d2 = dx * dx + dy * dy;
                        if best.map(|(_, bd)| d2 < bd).unwrap_or(true) {
                            best = Some((j, d2));
                        }
                    }
                    best.map(|(j, _)| j)
                };
                let heir_name = heir.map(|j| beings.names[j].clone());
                if let Some(j) = heir {
                    let share = 0.35;
                    beings.wealth[j] += beings.wealth[i] * share;
                    beings.food_inv[j] =
                        (beings.food_inv[j] + beings.food_inv[i] * share).min(14.0);
                    beings.goods_inv[j] =
                        (beings.goods_inv[j] + beings.goods_inv[i] * share).min(14.0);
                }
                t.materials = (t.materials + estate * 0.4).min(4000.0);
                t.food_stock = (t.food_stock + beings.food_inv[i] * 0.65).min(4000.0);
                t.goods_stock = (t.goods_stock + beings.goods_inv[i] * 0.65).min(4000.0);
                t.wood_stock = (t.wood_stock + beings.wood_inv[i]).min(4000.0);
                t.ore_stock = (t.ore_stock + beings.ore_inv[i]).min(4000.0);
                beings.wealth[i] = 0.0;
                beings.food_inv[i] = 0.0;
                beings.goods_inv[i] = 0.0;
                beings.wood_inv[i] = 0.0;
                beings.ore_inv[i] = 0.0;
                beings.has_will[i] = true;
                self.social_stats.wills += 1;
                let word = t.language.surface(act_term(SpeechAct::Will));
                let message = format!(
                    "{} #{} left a will ({}) to {} / heir {}: {:.1} estate",
                    beings.names[i],
                    beings.ids[i],
                    word,
                    t.name,
                    heir_name.as_deref().unwrap_or("the tribe"),
                    estate
                );
                // Defer the log write until the mutable tribe borrow ends.
                will_msgs.push(message);
            }
        }
        for message in will_msgs {
            self.push_social(year, message);
        }

        // A war without a weapons industry and a food surplus is not a war;
        // it is a starvation rumour. Dissolve such conflicts instead of letting
        // them produce free raids.
        let illegal_wars: Vec<(u32, u32)> = self
            .relations
            .iter()
            .filter(|r| {
                r.at_war && (!self.tribe_can_declare_war(r.a) || !self.tribe_can_declare_war(r.b))
            })
            .map(|r| (r.a, r.b))
            .collect();
        for (a, b) in illegal_wars {
            self.relation_mut(a, b).at_war = false;
            self.push_social(
                year,
                format!(
                    "⚖ A war between #{} and #{} dissolved: no weapons industry or surplus",
                    a, b
                ),
            );
        }

        // War raids are a real material cost, not a cosmetic flag.
        let mut raids: Vec<(u32, u32)> = Vec::new();
        for r in &self.relations {
            if r.at_war
                && self.tribe_can_declare_war(r.a)
                && self.tribe_can_declare_war(r.b)
                && (year * 365.25 - r.last_raid_day).abs() > 28.0
            {
                raids.push((r.a, r.b));
            }
        }
        for (a, b) in raids {
            let (src, dst) = if self.rng.gen_bool(0.5) {
                (a, b)
            } else {
                (b, a)
            };
            let src_idx = self.tribes.iter().position(|t| t.id == src);
            let dst_idx = self.tribes.iter().position(|t| t.id == dst);
            if let (Some(si), Some(di)) = (src_idx, dst_idx) {
                // Logistics infrastructure changes what a raiding party can
                // carry home; the defender's roads also speed the response.
                let attacker_mob = self.infrastructure.effects_for(src).conflict_mobility;
                let defender_mob = self.infrastructure.effects_for(dst).conflict_mobility;
                let loot_mult = (attacker_mob / defender_mob.max(0.5)).clamp(0.45, 2.0);
                let stolen_food = self.tribes[di].food_stock.min(9.0 * loot_mult);
                let stolen_goods = self.tribes[di].goods_stock.min(4.0 * loot_mult);
                self.tribes[di].food_stock -= stolen_food;
                self.tribes[di].goods_stock -= stolen_goods;
                self.tribes[si].food_stock =
                    (self.tribes[si].food_stock + stolen_food * 0.7).min(4000.0);
                self.tribes[si].goods_stock =
                    (self.tribes[si].goods_stock + stolen_goods * 0.7).min(4000.0);
                self.tribes[di].approval = (self.tribes[di].approval - 0.035).max(0.05);
                self.social_stats.raids += 1;
                let name_a = self.tribes[si].name.clone();
                let name_b = self.tribes[di].name.clone();
                self.push_social(
                    year,
                    format!("⚔ {} raided {} and seized supplies", name_a, name_b),
                );
                // Raids also loot or burn the target's physical library.
                let severity = 0.25 + self.rng.gen_range(0.0..0.35);
                let burned = self.knowledge.raid(dst, severity, &mut self.rng);
                if burned > 0 {
                    self.push_social(
                        year,
                        format!(
                            "📚 {} volumes were lost from {}'s library in the raid",
                            burned, name_b
                        ),
                    );
                }
            }
            if let Some(pos) = self
                .relations
                .iter()
                .position(|r| (r.a == a && r.b == b) || (r.a == b && r.b == a))
            {
                self.relations[pos].last_raid_day = year * 365.25;
            }
        }

        if !ready {
            return;
        }

        // One diplomatic exchange per tribe per social tick. The speaker is
        // chosen by the brain's dialogue drive, personality, and role.
        let mut events: Vec<(
            u32,
            u32,
            usize,
            SpeechAct,
            Concept,
            i16,
            [f32; NUM_POLICY_FEATURES],
            usize,
        )> = Vec::new();
        for t in &self.tribes {
            let target = self.tribes.iter().filter(|o| o.id != t.id).min_by(|a, b| {
                let da = SpatialGrid::wrapped_dx(t.center_x, a.center_x).powi(2)
                    + (t.center_y - a.center_y).powi(2);
                let db = SpatialGrid::wrapped_dx(t.center_x, b.center_x).powi(2)
                    + (t.center_y - b.center_y).powi(2);
                da.total_cmp(&db)
            });
            let Some(target) = target else { continue };
            let rel = self.get_relation(t.id, target.id);
            let mut best: Option<(usize, f32)> = None;
            for i in 0..beings.len() {
                if beings.tribe_id[i] != Some(t.id) {
                    continue;
                }
                let drive = beings.last_outputs[i][10] * 0.7
                    + if beings.personality[i] == Personality::Social {
                        0.3
                    } else {
                        0.0
                    }
                    + if t.leader_id == Some(beings.ids[i]) {
                        0.2
                    } else {
                        0.0
                    }
                    // Higher strata are listened to first. This is the social
                    // layer's class standing, not a personality shortcut.
                    + self
                        .society
                        .class_of(beings.ids[i])
                        .map(social_standing_weight)
                        .unwrap_or(0.1)
                        * 0.4;
                if best.map(|(_, d)| drive > d).unwrap_or(true) {
                    best = Some((i, drive));
                }
            }
            let Some((speaker_idx, _)) = best else {
                continue;
            };
            let ready_for_peace = rel.at_war
                && (t.food_stock < 18.0
                    || t.member_count < 8
                    || target.member_count < 8
                    || rel.wars > 1);
            let out = beings.last_outputs[speaker_idx];
            let features: [f32; NUM_POLICY_FEATURES] = [
                1.0,
                (1.0 - (t.food_stock / 60.0)).clamp(0.0, 1.0),
                rel.trust,
                if rel.at_war { 1.0 } else { 0.0 },
                beings.social_need[speaker_idx],
                out[13].max(0.0),
                out[12].max(0.0),
                out[11].abs(),
                if ready_for_peace { 1.0 } else { 0.0 },
            ];
            let act_idx = beings.social_policies[speaker_idx].choose(&features, &mut self.rng);
            let act = SpeechAct::ALL[act_idx];
            let topic = if out[11].abs() > 0.18 {
                let idx = (((out[11] + 1.0) * 0.5) * Concept::ALL.len() as f32)
                    .clamp(0.0, (Concept::ALL.len() - 1) as f32) as usize;
                Concept::from_index(idx)
            } else if rel.at_war {
                Concept::Peace
            } else if t.food_stock < 25.0 {
                Concept::Food
            } else if t.known_discoveries != target.known_discoveries {
                Concept::Knowledge
            } else {
                Concept::Wealth
            };
            let value = if act == SpeechAct::Offer {
                (t.food_stock * 0.08).clamp(1.0, 12.0).round() as i16
            } else {
                0
            };
            events.push((
                t.id,
                target.id,
                speaker_idx,
                act,
                topic,
                value,
                features,
                act_idx,
            ));
        }

        for (from_id, to_id, speaker_idx, act, topic, value, features, act_idx) in events {
            let Some(from_idx) = self.tribes.iter().position(|t| t.id == from_id) else {
                continue;
            };
            let Some(to_idx) = self.tribes.iter().position(|t| t.id == to_id) else {
                continue;
            };
            if from_idx == to_idx || speaker_idx >= beings.len() {
                continue;
            }
            let listener_idx = {
                let mut best: Option<(usize, f32)> = None;
                for j in 0..beings.len() {
                    if j == speaker_idx || beings.tribe_id[j] != Some(to_id) {
                        continue;
                    }
                    let dx = SpatialGrid::wrapped_dx(beings.x[speaker_idx], beings.x[j]);
                    let dy = beings.y[speaker_idx] - beings.y[j];
                    let d2 = dx * dx + dy * dy;
                    if best.map(|(_, bd)| d2 < bd).unwrap_or(true) {
                        best = Some((j, d2));
                    }
                }
                best.map(|(j, _)| j)
            };
            let Some(listener_idx) = listener_idx else {
                continue;
            };
            let speaker_name = self.tribes[from_idx].name.clone();
            let target_name = self.tribes[to_idx].name.clone();
            let fallback_act = self.tribes[from_idx].language.term_word(act_term(act));
            let fallback_topic = self.tribes[from_idx]
                .language
                .term_word(concept_term(topic));
            let object = match act {
                SpeechAct::Gift | SpeechAct::Offer => Concept::Kin,
                SpeechAct::Teach | SpeechAct::Discuss | SpeechAct::Ask => Concept::Knowledge,
                SpeechAct::DeclareWar | SpeechAct::Threaten => Concept::War,
                SpeechAct::ProposePeace => Concept::Peace,
                SpeechAct::Will => Concept::Death,
                _ => Concept::Kin,
            };
            let fallback_object = self.tribes[from_idx]
                .language
                .term_word(concept_term(object));
            let act_word = beings.speaker_word(speaker_idx, act_term(act), fallback_act);
            let topic_word = beings.speaker_word(speaker_idx, concept_term(topic), fallback_topic);
            let object_word =
                beings.speaker_word(speaker_idx, concept_term(object), fallback_object);
            let mut utterance = Utterance {
                speaker_tribe: from_id,
                target_tribe: to_id,
                act,
                topic,
                object,
                value,
                comprehension: 0.0,
                words: [act_word, topic_word, object_word],
            };
            let comprehension = beings.comprehension_for(listener_idx, &utterance);
            utterance.comprehension = comprehension;
            beings.last_spoken[speaker_idx] = Some(utterance);
            beings.heard_utterance[listener_idx] = Some(utterance);
            beings.learn_utterance(listener_idx, &utterance, 80);
            if self.rng.gen_bool(0.45) {
                let l_act = beings.social_words[listener_idx][act_term(act)];
                if beings.social_conf[listener_idx][act_term(act)] > 0 {
                    beings.social_words[speaker_idx][act_term(act)] = l_act;
                    beings.social_conf[speaker_idx][act_term(act)] =
                        beings.social_conf[speaker_idx][act_term(act)].max(50);
                }
            }
            self.last_utterance = Some(utterance);
            self.tribes[from_idx].language.speakers += 1;
            let trust_delta = if comprehension > 0.35 { 0.02 } else { -0.01 };
            beings.heard_trust[listener_idx] =
                (beings.heard_trust[listener_idx] + trust_delta).clamp(0.0, 1.0);
            if comprehension < 0.22 {
                // They are speaking different dialects; they learn a little
                // from the attempt but the act does not yet land.
                let to_lang = self.tribes[to_idx].language.clone();
                let learned = self.tribes[from_idx]
                    .language
                    .learn_from(&to_lang, 1, &mut self.rng);
                let from_lang = self.tribes[from_idx].language.clone();
                let learned_back =
                    self.tribes[to_idx]
                        .language
                        .learn_from(&from_lang, 1, &mut self.rng);
                self.social_stats.utterances += 1;
                self.push_social(
                    year,
                    format!(
                        "{} → {}: \"{}\" ({}) — not understood; learned {} + {} terms",
                        speaker_name,
                        target_name,
                        utterance.surface_text(),
                        utterance.meaning_text(),
                        learned,
                        learned_back
                    ),
                );
                continue;
            }
            self.tribes[to_idx].language.understand(comprehension);
            let from_lang = self.tribes[from_idx].language.clone();
            let learned = self.tribes[to_idx]
                .language
                .learn_from(&from_lang, 3, &mut self.rng);
            if learned == 0 && self.rng.gen_bool(0.35) {
                self.tribes[to_idx].language.drift(&mut self.rng);
            }
            self.social_stats.utterances += 1;
            if comprehension > 0.35 {
                self.social_stats.understood += 1;
            }
            let accepted =
                comprehension > 0.35 && self.rng.gen_bool((0.35 + comprehension * 0.5) as f64);

            // An understood utterance also carries one belief across the gap.
            // Fidelity is the comprehension of the invented language; the
            // listener's trust in this speaker is applied inside the beings
            // layer.
            if comprehension > 0.35 {
                beings.transmit_belief(speaker_idx, listener_idx, comprehension, year * 365.25);
            }

            // Trial-and-error social learning: the act is reinforced by the
            // actual outcome, not by the being's personality label.
            let reward = if accepted { 0.25 } else { -0.06 };
            beings.social_policies[speaker_idx].reinforce(&features, act_idx, reward);

            let can_declare_war = self.tribe_can_declare_war(from_id);
            match act {
                SpeechAct::DeclareWar if accepted && can_declare_war => {
                    let rel = self.relation_mut(from_id, to_id);
                    rel.at_war = true;
                    rel.wars += 1;
                    rel.trust = (rel.trust - 0.45).max(0.0);
                    self.social_stats.wars += 1;
                    self.push_social(
                        year,
                        format!(
                            "⚔ {} declared war on {} ({})",
                            speaker_name,
                            target_name,
                            utterance.meaning_text()
                        ),
                    );
                }
                SpeechAct::DeclareWar if accepted => {
                    self.push_social(
                        year,
                        format!(
                            "🕊 {} called for war on {}, but has no weapons industry or food surplus",
                            speaker_name, target_name
                        ),
                    );
                }
                SpeechAct::ProposePeace if accepted => {
                    let rel = self.relation_mut(from_id, to_id);
                    rel.at_war = false;
                    rel.truce_days = 160.0;
                    rel.trust = (rel.trust + 0.25).min(1.0);
                    self.social_stats.peaces += 1;
                    self.push_social(
                        year,
                        format!("🕊 {} and {} agreed to a truce", speaker_name, target_name),
                    );
                }
                SpeechAct::Gift | SpeechAct::Offer if accepted => {
                    let amount = value.max(2) as f32;
                    let food = self.tribes[from_idx].food_stock.min(amount);
                    if food > 0.5 {
                        self.tribes[from_idx].food_stock -= food;
                        self.tribes[to_idx].food_stock =
                            (self.tribes[to_idx].food_stock + food).min(4000.0);
                        let personal = beings.food_inv[speaker_idx].min(1.2);
                        if personal > 0.05 {
                            beings.food_inv[speaker_idx] -= personal;
                            beings.food_inv[listener_idx] =
                                (beings.food_inv[listener_idx] + personal).min(14.0);
                        }
                        self.social_stats.gifts += 1;
                        let trust = (self.get_relation(from_id, to_id).trust + 0.08).min(1.0);
                        self.relation_mut(from_id, to_id).trust = trust;
                        self.push_social(
                            year,
                            format!(
                                "🎁 {} sent {:.0} food to {} (+ personal gift)",
                                speaker_name, food, target_name
                            ),
                        );
                    }
                }
                SpeechAct::Teach | SpeechAct::Discuss if accepted => {
                    // Diffusion is knowledge transfer, not a completed
                    // technology. It can only add capped research progress to
                    // a node whose real prerequisites and era gate already
                    // exist in the receiving village; the receiver must still
                    // build schools, laboratories and industry to finish it.
                    let source_tech = self.tribes[from_idx].tech.completed_mask();
                    let target_ctx = self.tribes[to_idx].tech_context(0.5);
                    let candidate = TechId::ALL
                        .into_iter()
                        .find(|id| {
                            (source_tech & id.bit()) != 0
                                && !self.tribes[to_idx].tech.is_complete(*id)
                        });
                    if let Some(id) = candidate {
                        let amount = id.node().cost * 0.25;
                        if self.tribes[to_idx]
                            .tech
                            .diffuse(id, amount, &target_ctx)
                        {
                            self.social_stats.teachings += 1;
                            self.push_social(
                                year,
                                format!(
                                    "📖 {} shared knowledge of {} with {} (research progress only)",
                                    speaker_name,
                                    id.name(),
                                    target_name
                                ),
                            );
                        }
                    }
                }
                SpeechAct::Threaten if accepted => {
                    let trust = (self.get_relation(from_id, to_id).trust - 0.10).max(0.0);
                    self.relation_mut(from_id, to_id).trust = trust;
                }
                _ => {}
            }

            // A reply is a second speech act, not a UI toast. It creates a
            // two-turn exchange and transfers the reply words back.
            if comprehension > 0.22 {
                let mut reply_value = 0i16;
                let reply_act = match act {
                    SpeechAct::Offer => {
                        if accepted {
                            SpeechAct::Accept
                        } else {
                            // Counteroffer: cheaper, and evaluated on a later
                            // social tick instead of being rejected forever.
                            let counter = ((value as f32) * 0.7).max(1.0) as i16;
                            self.pending_offers.push(PendingOffer {
                                from_tribe: to_id,
                                to_tribe: from_id,
                                value: counter,
                                topic,
                                created_day: year * 365.25,
                            });
                            reply_value = counter;
                            SpeechAct::Offer
                        }
                    }
                    SpeechAct::Gift => {
                        if accepted {
                            SpeechAct::Accept
                        } else {
                            SpeechAct::Reject
                        }
                    }
                    SpeechAct::DeclareWar => {
                        if accepted {
                            SpeechAct::Threaten
                        } else {
                            SpeechAct::ProposePeace
                        }
                    }
                    SpeechAct::ProposePeace => {
                        if accepted {
                            SpeechAct::Accept
                        } else {
                            SpeechAct::Reject
                        }
                    }
                    SpeechAct::Discuss | SpeechAct::Teach | SpeechAct::Inform | SpeechAct::Ask => {
                        SpeechAct::Accept
                    }
                    _ => SpeechAct::Accept,
                };
                let reply_obj = Concept::Kin;
                let f_act = self.tribes[to_idx].language.term_word(act_term(reply_act));
                let f_topic = self.tribes[to_idx].language.term_word(concept_term(topic));
                let f_obj = self.tribes[to_idx]
                    .language
                    .term_word(concept_term(reply_obj));
                let rw0 = beings.speaker_word(listener_idx, act_term(reply_act), f_act);
                let rw1 = beings.speaker_word(listener_idx, concept_term(topic), f_topic);
                let rw2 = beings.speaker_word(listener_idx, concept_term(reply_obj), f_obj);
                let mut reply = Utterance {
                    speaker_tribe: to_id,
                    target_tribe: from_id,
                    act: reply_act,
                    topic,
                    object: reply_obj,
                    value: reply_value,
                    comprehension: 0.0,
                    words: [rw0, rw1, rw2],
                };
                let rc = beings.comprehension_for(speaker_idx, &reply);
                reply.comprehension = rc;
                beings.last_spoken[listener_idx] = Some(reply);
                beings.heard_utterance[speaker_idx] = Some(reply);
                beings.learn_utterance(speaker_idx, &reply, 60);
                self.push_social(
                    year,
                    format!(
                        "↳ {} replies \"{}\" ({}) [{}%]",
                        target_name,
                        reply.surface_text(),
                        reply.meaning_text(),
                        (rc * 100.0).round() as u32
                    ),
                );
            }

            self.push_social(
                year,
                format!(
                    "{} → {}: \"{}\" ({}) [{}%]",
                    speaker_name,
                    target_name,
                    utterance.surface_text(),
                    utterance.meaning_text(),
                    (comprehension * 100.0).round() as u32
                ),
            );
        }

        // Report shared vocabulary, not just utterance counts.
        let mut shared = 0.0;
        let mut pairs = 0.0;
        for a in &self.tribes {
            for b in &self.tribes {
                if a.id < b.id {
                    shared += a.language.comprehension(&b.language) as f64;
                    pairs += 1.0;
                }
            }
        }
        self.social_stats.shared_terms = if pairs > 0.0 {
            (shared / pairs) as f32
        } else {
            0.0
        };
    }

    /// Make sure every tribe has transport knowledge and publish the masks the
    /// infrastructure layer uses to decide which vehicles can exist.
    fn sync_transport_masks(&mut self) {
        let live: Vec<u32> = self.tribes.iter().map(|t| t.id).collect();
        self.transport.forget_missing(&live);
        for t in &self.tribes {
            self.transport.ensure(t.id, &t.tech, t.era);
        }
        self.infrastructure.transport_unlocked = self.transport.masks();
    }

    /// What a tribe can see around it: used by the transport model.
    fn surroundings_of(planet: &Planet, t: &Tribe) -> TribeSurroundings {
        let reach = (t.territory_radius * 0.8).clamp(6.0, 24.0);
        let mut water = false;
        for k in 0..8 {
            let a = k as f32 * std::f32::consts::TAU / 8.0;
            let x = (t.center_x + a.cos() * reach).rem_euclid(GRID_W as f32);
            let y = (t.center_y + a.sin() * reach).clamp(0.0, (GRID_H - 1) as f32);
            if planet.is_water_at(x, y) {
                water = true;
                break;
            }
        }
        TribeSurroundings {
            population: t.member_count,
            has_livestock_or_farms: t.farms > 0
                || t.operational_buildings(BuildingKind::FarmPlot) > 0,
            has_water_access: water,
            materials: t.materials,
            era: Some(t.era),
        }
    }

    /// Experimentation with new ways of hauling goods. Driven by the strain
    /// that caravans put on each tribe, by real materials and by real
    /// prerequisites. See `transport_tech` for the model.
    fn step_transport_research(&mut self, planet: &Planet, dt_days: f32, year: f64) {
        let mut around: BTreeMap<u32, TribeSurroundings> = BTreeMap::new();
        let mut names: BTreeMap<u32, String> = BTreeMap::new();
        let mut techs: BTreeMap<u32, TechState> = BTreeMap::new();
        for t in &self.tribes {
            around.insert(t.id, Self::surroundings_of(planet, t));
            names.insert(t.id, t.name.clone());
            techs.insert(t.id, t.tech.clone());
        }
        let spent = self
            .transport
            .step(dt_days, year, &around, &names, &techs);
        for (id, used) in spent {
            if let Some(t) = self.tribes.iter_mut().find(|t| t.id == id) {
                t.materials = (t.materials - used).max(0.0);
            }
        }
        let new_logs: Vec<String> = self.transport.log.drain(..).collect();
        for msg in new_logs {
            self.push_log(year, msg);
        }
    }

    fn step_caravans(&mut self, planet: &mut Planet, dt_days: f32, year: f64) {
        self.step_transport_research(planet, dt_days, year);
        let mut arrived: Vec<TradeCaravan> = Vec::new();
        let mut kept: Vec<TradeCaravan> = Vec::with_capacity(self.caravans.len());
        let mut strain_events: Vec<(u32, f32, HaulStage)> = Vec::new();

        for mut c in self.caravans.drain(..) {
            if let Some(dest) = self.tribes.iter().find(|t| t.id == c.to_tribe) {
                let dx = SpatialGrid::wrapped_dx(c.x, dest.center_x);
                let dy = dest.center_y - c.y;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist < 9.0 {
                    arrived.push(c);
                } else {
                    let road_speed = if c.mode.uses_roads() {
                        self.infrastructure
                            .effects_for(c.from_tribe)
                            .transport_speed
                            .clamp(0.8, 2.0)
                    } else {
                        1.0
                    };
                    let speed = 13.5 * c.mode.speed_mult() * road_speed * dt_days.min(0.6);
                    c.vx = (dx / dist) * speed;
                    c.vy = (dy / dist) * speed;
                    c.x = (c.x + c.vx).rem_euclid(GRID_W as f32);
                    c.y = (c.y + c.vy).clamp(10.0, (GRID_H - 11) as f32);
                    c.walk_phase = (c.walk_phase + dt_days * 7.5).rem_euclid(std::f32::consts::TAU);
                    strain_events.push((c.from_tribe, speed, c.mode));
                    if c.mode.uses_roads() {
                        planet.wear_road_at(c.x, c.y);
                    }
                    kept.push(c);
                }
            }
        }
        for (tribe, moved, mode) in strain_events {
            self.transport.add_strain(tribe, moved, mode);
        }
        self.caravans = kept;

        for c in arrived {
            if self.get_relation(c.from_tribe, c.to_tribe).at_war {
                self.push_trade_log(
                    year,
                    format!("Caravan {} -> {} turned back: war", c.from_name, c.to_name),
                );
                continue;
            }
            let mut payment_ore = 0.0_f32;
            let mut payment_goods = 0.0_f32;
            let mut knowledge_note: Option<String> = None;
            let dest_sur = self
                .tribes
                .iter()
                .find(|t| t.id == c.to_tribe)
                .map(|t| Self::surroundings_of(planet, t));
            let mut transport_note: Option<String> = None;
            if let (Some(sur), Some(dest)) = (
                dest_sur,
                self.tribes.iter().find(|t| t.id == c.to_tribe),
            ) {
                transport_note = self
                    .transport
                    .diffuse(c.from_tribe, c.to_tribe, &dest.tech, &sur)
                    .map(|n| format!("Caravan: {} - {}", dest.name, n));
            }
            if let Some(dest) = self.tribes.iter_mut().find(|t| t.id == c.to_tribe) {
                match c.cargo {
                    TradeCargo::Food => dest.food_stock = (dest.food_stock + c.amount).min(4000.0),
                    TradeCargo::Ore => {
                        dest.ore_stock = (dest.ore_stock + c.amount).min(4000.0);
                        dest.materials = (dest.materials + c.amount * 0.5).min(4000.0);
                    }
                    TradeCargo::Goods => {
                        dest.goods_stock = (dest.goods_stock + c.amount).min(4000.0)
                    }
                }
                // Pay with what the destination can actually spare. No value
                // is created out of thin air at the end of the route.
                payment_ore = dest.ore_stock.min(c.amount * 0.35);
                dest.ore_stock -= payment_ore;
                payment_goods = dest.goods_stock.min(c.amount * 0.25);
                dest.goods_stock -= payment_goods;
                if c.knowledge_bit != 0 {
                    if let Some(id) = TechId::from_legacy_bit(c.knowledge_bit) {
                        // A caravan carries know-how, not an instant finished
                        // technology. The destination receives capped research
                        // progress only if its own DAG/era prerequisites exist.
                        let dest_ctx = dest.tech_context(0.5);
                        if dest.tech.diffuse(id, id.node().cost * 0.30, &dest_ctx) {
                            knowledge_note = Some(format!(
                                "Caravan knowledge: {} gained research notes on {}",
                                dest.name,
                                id.name()
                            ));
                        }
                    }
                }
            }
            if let Some(note) = knowledge_note {
                self.push_trade_log(year, note);
            }
            if let Some(note) = transport_note {
                self.push_trade_log(year, note);
            }
            if let Some(src) = self.tribes.iter_mut().find(|t| t.id == c.from_tribe) {
                src.ore_stock = (src.ore_stock + payment_ore).min(4000.0);
                src.goods_stock = (src.goods_stock + payment_goods).min(4000.0);
            }
            self.total_caravan_trades += 1;
            let item = match c.cargo {
                TradeCargo::Food => ITEM_FOOD,
                TradeCargo::Ore => ITEM_ORE,
                TradeCargo::Goods => ITEM_GOODS,
            };
            self.economy
                .record_caravan_flow(c.from_tribe, c.to_tribe, item, c.amount);
            self.push_trade_log(
                year,
                format!(
                    "Caravan: {} -> {} delivered {:.0} {} for {:.0} ore/{:.0} goods",
                    c.from_name,
                    c.to_name,
                    c.amount,
                    c.cargo.name(),
                    payment_ore,
                    payment_goods
                ),
            );
        }

        self.caravan_spawn_cooldown -= dt_days;
        if self.caravan_spawn_cooldown <= 0.0 && self.tribes.len() >= 2 && self.caravans.len() < 12
        {
            self.caravan_spawn_cooldown = 16.0;
            let tc = self.tribes.len();
            let a_idx = self.rng.gen_range(0..tc);
            let b_idx = (a_idx + self.rng.gen_range(1..tc)) % tc;
            let (from_id, to_id, from_name, to_name, fx, fy, fdisc, tdisc) = (
                self.tribes[a_idx].id,
                self.tribes[b_idx].id,
                self.tribes[a_idx].name.clone(),
                self.tribes[b_idx].name.clone(),
                self.tribes[a_idx].center_x,
                self.tribes[a_idx].center_y,
                self.tribes[a_idx].known_discoveries,
                self.tribes[b_idx].known_discoveries,
            );
            if self.get_relation(from_id, to_id).at_war {
                self.caravan_spawn_cooldown = 4.0;
                return;
            }
            // What the load travels on is decided by what this tribe has
            // actually invented. Porters carry far less than a cart.
            let mode = self.transport.best_overland(from_id);
            let cap = mode.capacity_mult();
            let mut chosen: Option<(TradeCargo, f32)> = None;
            {
                let src = &mut self.tribes[a_idx];
                if src.goods_stock >= 16.0 * cap {
                    src.goods_stock -= 10.0 * cap;
                    chosen = Some((TradeCargo::Goods, 12.0 * cap));
                } else if src.ore_stock >= 14.0 * cap {
                    src.ore_stock -= 9.0 * cap;
                    chosen = Some((TradeCargo::Ore, 11.0 * cap));
                } else if src.food_stock >= 20.0 * cap {
                    src.food_stock -= 10.0 * cap;
                    chosen = Some((TradeCargo::Food, 12.0 * cap));
                }
            }
            if let Some((cargo, amount)) = chosen {
                let diff = fdisc & !tdisc;
                let kbit = if diff != 0 {
                    1u16 << diff.trailing_zeros()
                } else {
                    0
                };
                let cid = self.next_caravan_id;
                self.next_caravan_id += 1;
                self.caravans.push(TradeCaravan {
                    id: cid,
                    from_tribe: from_id,
                    to_tribe: to_id,
                    from_name,
                    to_name,
                    cargo,
                    amount,
                    x: fx,
                    y: fy,
                    vx: 0.0,
                    vy: 0.0,
                    walk_phase: 0.0,
                    knowledge_bit: kbit,
                    mode,
                });
            }
        }
    }

    /// Re-derive cached era labels after loading a world or changing the
    /// technology schema. Legacy saved era bytes are not trusted.
    pub fn recompute_derived_state(&mut self) {
        let mut highest = TechEra::StoneAndFire;
        for t in &mut self.tribes {
            t.has_launchpad = t.operational_buildings(BuildingKind::Launchpad) > 0;
            t.era = t.tech.era(&t.tech_context(0.5));
            highest = highest.max(t.era);
        }
        self.highest_era = highest;
        self.sync_transport_masks();
        for c in &mut self.caravans {
            c.mode = self.transport.best_overland(c.from_tribe);
        }
    }

    fn try_found_tribe(&mut self, planet: &mut Planet, beings: &mut BeingsWorld, year: f64) {
        let n = beings.len();
        if n < 12 {
            return;
        }
        // The very first camp can be founded by one extended family; later
        // villages still need a real cluster of eight. Realistic births mean
        // the first generation arrives over days rather than instantly, so a
        // strict eight-adult rule could leave a viable map village-less.
        let min_cluster = if self.tribes.is_empty() { 4 } else { 8 };
        for _ in 0..32 {
            let i = self.rng.gen_range(0..n);
            if beings.tribe_id[i].is_some() {
                continue;
            }
            let cx = beings.x[i];
            let cy = beings.y[i];
            let p_idx = planet.idx_at(cx, cy);
            if planet.biome[p_idx].is_water() {
                continue;
            }
            let too_close = self.tribes.iter().any(|t| {
                let dx = SpatialGrid::wrapped_dx(cx, t.center_x);
                let dy = cy - t.center_y;
                dx * dx + dy * dy < (t.territory_radius + 45.0).powi(2)
            });
            if too_close {
                continue;
            }

            let mut cluster = Vec::new();
            for j in 0..n {
                if beings.tribe_id[j].is_none() {
                    let dx = SpatialGrid::wrapped_dx(cx, beings.x[j]);
                    let dy = cy - beings.y[j];
                    if dx * dx + dy * dy <= 34.0 * 34.0 {
                        cluster.push(j);
                    }
                }
            }

            if cluster.len() >= min_cluster {
                // Found on a natural clearing or crossroads near the founders,
                // not on the centroid's geometric ring.
                let (scx, scy) =
                    choose_settlement_center(planet, cx, cy, BuildingKind::Hearth, &mut self.rng);
                let Some(hearth_rect) =
                    find_settlement_rect(planet, scx, scy, BuildingKind::Hearth)
                else {
                    // No dry, unoccupied ground here; try another founder.
                    continue;
                };
                let (hx, hy) = hearth_rect.center();
                let tid = self.next_tribe_id;
                self.next_tribe_id += 1;
                let p = TRIBE_PREFIXES[self.rng.gen_range(0..TRIBE_PREFIXES.len())];
                let s = TRIBE_SUFFIXES[self.rng.gen_range(0..TRIBE_SUFFIXES.len())];
                let name = format!("{}{}", p, s);
                let culture = CultureStyle::from_biome(planet.biome[p_idx]);
                let hue_col = hue_rgb(beings.genome[i].hue);
                let member_count = cluster.len();

                let mut buildings = Vec::new();
                let hearth_id = self.next_building_id;
                self.next_building_id += 1;
                let hearth = Building::new(
                    hearth_id,
                    BuildingKind::Hearth,
                    hearth_rect,
                    Orientation::South,
                );
                planet.reserve_building_site(hearth_rect, hearth_id);
                // The village path starts at the hearth door; later doors
                // connect to this stub or to the roads that grow from it.
                seed_settlement_access(planet, &hearth);
                // Lay the settlement's street skeleton immediately, so the
                // first houses front a real avenue instead of open ground.
                // The hearth footprint is already reserved and is skipped.
                crate::sim::streets::paint_settlement_streets(
                    planet,
                    hx,
                    hy,
                    TechEra::StoneAndFire,
                );
                buildings.push(hearth);

                let mut init_disc = 0_u16;
                for idx in cluster {
                    init_disc |= beings.discoveries[idx];
                    beings.tribe_id[idx] = Some(tid);
                    beings.culture[idx] = culture;
                    beings.add_bio(idx, year, format!("Co-founded {}", name));
                }

                self.tribes.push(Tribe {
                    id: tid,
                    name: name.clone(),
                    culture,
                    color: hue_col,
                    center_x: hx,
                    center_y: hy,
                    territory_radius: 36.0,
                    founded_year: year,
                    member_count,
                    gov_type: GovType::TribalCouncil,
                    policy: TribePolicy::FocusFoodAndFarms,
                    leader_id: Some(beings.ids[i]),
                    approval: 0.80,
                    tax_rate: 0.55,
                    election_timer_days: 60.0,
                    last_election: None,
                    food_stock: 40.0,
                    wood_stock: 15.0,
                    ore_stock: 10.0,
                    goods_stock: 5.0,
                    materials: 20.0,
                    known_discoveries: init_disc,
                    archived_discoveries: 0,
                    tech: TechState::new(),
                    era: TechEra::StoneAndFire,
                    tools_crafted: 0,
                    buildings,
                    farms: 0,
                    clinics: 0,
                    schools: 0,
                    workshops: 0,
                    labs: 0,
                    markets: 0,
                    has_launchpad: false,
                    language: TribeLanguage::new(&mut self.rng),
                });
                self.push_log(
                    year,
                    format!("Village '{}' ({}) founded", name, culture.name()),
                );
                break;
            }
        }
    }

    /// Buildings whose door access is examined per tick. A few per tick keeps
    /// the cost flat even when a mature settlement owns hundreds of structures.
    const ROAD_ACCESS_PER_TICK: usize = 4;

    /// Amortised door-connector pass.
    ///
    /// A rotating window of at most [`Self::ROAD_ACCESS_PER_TICK`] operational
    /// buildings is examined each tick. A building whose entry already touches
    /// a road is left untouched; otherwise a short connector is carved to the
    /// nearest road tile or to the settlement centre, bounded by
    /// [`ACCESS_ROAD_MAX_TILES`]. `paint_access_road` refuses water, rivers and
    /// building footprints, so a connector can never cut through a neighbour.
    fn connect_building_roads(&mut self, planet: &mut Planet) {
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        for (ti, t) in self.tribes.iter().enumerate() {
            for (bi, b) in t.buildings.iter().enumerate() {
                if b.is_operational() {
                    candidates.push((ti, bi));
                }
            }
        }
        if candidates.is_empty() {
            self.road_access_cursor = 0;
            return;
        }

        let total = candidates.len();
        let start = self.road_access_cursor % total;
        let examine = Self::ROAD_ACCESS_PER_TICK.min(total);
        for k in 0..examine {
            let (ti, bi) = candidates[(start + k) % total];
            let t = &self.tribes[ti];
            let b = &t.buildings[bi];
            let (ex, ey) = b.entry_point();
            let entry = (ex.floor() as i32, ey.floor() as i32);

            // Already on the network: never repaint an existing street.
            if planet.road_near(entry.0, entry.1, 1) {
                continue;
            }

            let target = nearest_road_tile(planet, entry, ACCESS_ROAD_MAX_TILES)
                .or_else(|| settlement_access_anchor(planet, t))
                .filter(|&target| access_distance(entry, target) <= ACCESS_ROAD_MAX_TILES);
            let Some(target) = target else {
                continue;
            };
            let busy = access_target_is_busy(t, target, b.id);
            planet.paint_access_road(entry, target, RoadSurface::from_era(t.era), busy);
        }
        self.road_access_cursor = (start + examine) % total;
    }

    /// Drop tribes whose last member is gone while leaving physical evidence
    /// (ruins, belongings, a grave) at the settlement site.
    fn retire_extinct_tribes(
        &mut self,
        planet: &mut Planet,
        year: f64,
        remnants: &mut RemnantsSystem,
    ) {
        let mut fallen: Vec<TribeFall> = Vec::new();
        self.tribes.retain(|t| {
            if t.member_count > 0 {
                return true;
            }
            let remembered = t
                .buildings
                .iter()
                .filter(|b| b.kind.is_home())
                .count()
                .max(1) as u32;
            for b in &t.buildings {
                planet.clear_footprint_for(b.footprint, b.id);
                remnants.record_building_loss(
                    b.kind,
                    b.footprint,
                    b.x,
                    b.y,
                    RemnantCause::Extinct,
                    year,
                );
            }
            remnants.record_deaths(
                t.center_x,
                t.center_y,
                remembered,
                RemnantCause::Extinct,
                year,
            );
            fallen.push(TribeFall {
                year,
                id: t.id,
                name: t.name.clone(),
                x: t.center_x,
                y: t.center_y,
                members: t.member_count as u32,
                buildings: t.buildings.len() as u32,
                food: t.food_stock,
            });
            false
        });
        // Hand the vanished settlements to the aftermath layer. This is the
        // only place where "the last member is gone" is authoritative.
        for fall in fallen {
            if self.recent_extinctions.len() >= MAX_TRIBE_FALLS {
                self.recent_extinctions.pop_front();
            }
            self.recent_extinctions.push_back(fall);
        }
    }

    pub fn find_tribe_at(&self, wx: f32, wy: f32) -> Option<u32> {
        for t in &self.tribes {
            let dx = SpatialGrid::wrapped_dx(wx, t.center_x);
            let dy = wy - t.center_y;
            if dx * dx + dy * dy <= t.territory_radius * t.territory_radius {
                return Some(t.id);
            }
        }
        None
    }

    /// Remove a building from a tribe and release its reserved footprint.
    /// Returns `true` when a matching building was found. Citizens referencing
    /// the building are cleaned up by the next civilization sync.
    pub fn demolish_building(
        &mut self,
        planet: &mut Planet,
        tribe_id: u32,
        building_id: u32,
        remnants: &mut RemnantsSystem,
    ) -> bool {
        let Some(t) = self.tribes.iter_mut().find(|t| t.id == tribe_id) else {
            return false;
        };
        let Some(pos) = t.buildings.iter().position(|b| b.id == building_id) else {
            return false;
        };
        let b = t.buildings.remove(pos);
        planet.clear_footprint_for(b.footprint, b.id);
        remnants.record_building_loss(
            b.kind,
            b.footprint,
            b.x,
            b.y,
            RemnantCause::Abandoned,
            self.last_year,
        );
        match b.kind {
            BuildingKind::FarmPlot => t.farms = t.farms.saturating_sub(1),
            BuildingKind::Clinic => t.clinics = t.clinics.saturating_sub(1),
            BuildingKind::Academy => t.schools = t.schools.saturating_sub(1),
            BuildingKind::Workshop => t.workshops = t.workshops.saturating_sub(1),
            BuildingKind::Lab => t.labs = t.labs.saturating_sub(1),
            BuildingKind::Market => t.markets = t.markets.saturating_sub(1),
            BuildingKind::Launchpad => {
                t.has_launchpad = t
                    .buildings
                    .iter()
                    .any(|other| other.kind == BuildingKind::Launchpad);
            }
            _ => {}
        }
        true
    }
}

fn role_fits_workplace(role: CitizenRole, kind: BuildingKind) -> bool {
    match role {
        CitizenRole::Scholar => matches!(kind, BuildingKind::Academy | BuildingKind::Lab),
        CitizenRole::Healer => matches!(kind, BuildingKind::Clinic),
        CitizenRole::Builder => matches!(
            kind,
            BuildingKind::Workshop | BuildingKind::Market | BuildingKind::FarmPlot
        ),
        CitizenRole::Forager => matches!(kind, BuildingKind::FarmPlot | BuildingKind::Market),
    }
}

/// Utility of a construction project: the need it satisfies times the
/// community's learned value for that outcome, minus a small real material
/// cost. Used by every building decision so no fixed priority ladder decides.
fn build_utility(need: f32, value: f32, cost: f32) -> f32 {
    need.max(0.0) * value.max(0.0) - cost.max(0.0) * 0.004
}

#[derive(Clone, Copy)]
struct ElectionInputs {
    learn: f32,
    family: f32,
    wealth: f32,
    survive: f32,
    status: f32,
    grievance: f32,
    education: f32,
    hunger_ratio: f32,
    sick_ratio: f32,
    infected: bool,
    low_energy: bool,
    hidden: f32,
}

/// Vote weights from learned goals, real grievances and current hardship.
/// Returns `[provider, protector, scholar]`. No fixed party coefficient.
fn election_vote_weights(i: &ElectionInputs) -> [f32; 3] {
    let w_prov = 0.40
        + i.family * 0.55
        + i.survive * 0.35
        + i.wealth * 0.30
        + i.grievance.clamp(0.0, 1.0) * 0.20
        + i.hunger_ratio * 1.60
        + if i.low_energy { 0.90 } else { 0.0 };
    let w_prot = 0.40
        + i.survive * 0.60
        + i.family * 0.30
        + i.status * 0.20
        + i.grievance.clamp(0.0, 1.0) * 0.45
        + i.sick_ratio * 1.80
        + if i.infected { 1.20 } else { 0.0 };
    let w_schol = 0.40
        + i.learn * 0.80
        + i.education * 0.55
        + i.hidden * 0.10
        + if i.hunger_ratio < 0.18 && i.sick_ratio < 0.15 {
            0.35
        } else {
            0.0
        };
    [w_prov, w_prot, w_schol]
}

/// Convert a physically hauled mine load into treasury/industry stocks. The
/// totals are the exact units taken from the entrance stockpile; this function
/// only applies conversion factors, it does not create units.
fn bank_mine_haul(t: &mut Tribe, haul: underground::EntranceHaul) {
    for (i, units) in haul.ore.iter().copied().enumerate() {
        if units == 0 {
            continue;
        }
        let Some(kind) = OreKind::from_index(i) else {
            continue;
        };
        let units = units as f32;
        match kind {
            OreKind::Iron => {
                t.ore_stock = (t.ore_stock + units * 0.16).min(4000.0);
            }
            OreKind::Copper => {
                t.ore_stock = (t.ore_stock + units * 0.14).min(4000.0);
            }
            OreKind::Coal => {
                t.materials = (t.materials + units * 0.12).min(4000.0);
            }
            OreKind::Gold => {
                t.goods_stock = (t.goods_stock + units * 0.10).min(4000.0);
                t.materials = (t.materials + units * 0.04).min(4000.0);
            }
            OreKind::Stone => {
                t.materials = (t.materials + units * 0.10).min(4000.0);
            }
        }
    }
    if haul.stone > 0 {
        t.materials = (t.materials + haul.stone as f32 * 0.10).min(4000.0);
    }
}

fn facing_orientation(rect: TileRect, target_x: f32, target_y: f32) -> Orientation {
    let (cx, cy) = rect.center();
    let dx = SpatialGrid::wrapped_dx(cx, target_x);
    let dy = target_y - cy;
    if dx.abs() > dy.abs() {
        if dx > 0.0 {
            Orientation::East
        } else {
            Orientation::West
        }
    } else if dy > 0.0 {
        Orientation::South
    } else {
        Orientation::North
    }
}

// ---------------------------------------------------------------------------
// Organic settlement layout
// ---------------------------------------------------------------------------
//
// A village is not a bullseye. Buildings grow along the paths people wear
// between the hearth, fields and workshops: front doors face a road, a new
// granary lands beside the fields it serves, and homes fill gaps between
// existing houses. The layout is driven by two cheap deterministic fields
// instead of a global plan:
//
// * a hash-based multi-frequency value noise, sampled in world space, gives
//   every direction its own radius (clusters and gaps, never a constant ring);
// * a weighted anchor (a road tile, a related building, or the hearth)
//   supplies the local seed point for each attempt.
//
// Everything is a pure function of the planet, tribe, kind and RNG, so a saved
// game replays identically.

/// Integer hash used by the placement noise. Stable across platforms because
/// it only uses wrapping integer arithmetic.
fn placement_hash(seed: u64, x: i32, y: i32) -> f32 {
    let mut h = seed
        ^ (x as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u32 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^= h >> 33;
    (h >> 40) as f32 / (1u64 << 24) as f32
}

/// Smooth value noise in `[0, 1]` at a world-space sample point.
fn placement_noise(seed: u64, x: f32, y: f32) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let fx = x - xi as f32;
    let fy = y - yi as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let a = placement_hash(seed, xi, yi);
    let b = placement_hash(seed, xi + 1, yi);
    let c = placement_hash(seed, xi, yi + 1);
    let d = placement_hash(seed, xi + 1, yi + 1);
    let top = a + (b - a) * sx;
    let bottom = c + (d - c) * sx;
    top + (bottom - top) * sy
}

/// Three octaves of value noise: broad neighbourhoods, street-sized wobble and
/// a little fine grain. The mix is what turns a uniform disc into a village
/// with clusters and gaps.
fn settlement_noise(seed: u64, x: f32, y: f32) -> f32 {
    placement_noise(seed, x * 0.17, y * 0.17) * 0.55
        + placement_noise(seed ^ 0xA5A5_5A5A_1234_5678, x * 0.41, y * 0.41) * 0.30
        + placement_noise(seed ^ 0x0F0F_F0F0_9E37_79B9, x * 0.93, y * 0.93) * 0.15
}

/// Road tiles inside a settlement's reach. Scanning once per placement keeps
/// road-aware placement cheap while `road_within_rect` stays authoritative for
/// the final overlap check.
fn road_tiles_near(planet: &Planet, cx: f32, cy: f32, radius: f32) -> Vec<(i32, i32)> {
    let r = radius.ceil().clamp(0.0, 72.0) as i32;
    let cxi = cx.floor() as i32;
    let cyi = cy.floor() as i32;
    let mut out = Vec::new();
    for dy in -r..=r {
        let ty = cyi + dy;
        if ty < 1 || ty >= GRID_H as i32 - 1 {
            continue;
        }
        let row = ty as usize * GRID_W;
        for dx in -r..=r {
            if dx * dx + dy * dy > r * r {
                continue;
            }
            let tx = Planet::wrap_x(cxi + dx);
            if planet.road[row + tx] >= ROAD_TILE_MIN {
                out.push((tx as i32, ty));
            }
        }
    }
    out
}

/// Manhattan tile distance between two world positions, respecting the
/// wrapped east-west seam.
fn access_distance(a: (i32, i32), b: (i32, i32)) -> i32 {
    let mut dx = (b.0 - a.0).rem_euclid(GRID_W as i32);
    if dx > GRID_W as i32 / 2 {
        dx -= GRID_W as i32;
    }
    dx.abs() + (b.1 - a.1).abs()
}

/// Nearest real road tile to `from`, scanning no farther than `radius` tiles.
/// Ring order plus an explicit distance comparison makes ties deterministic.
fn nearest_road_tile(planet: &Planet, from: (i32, i32), radius: i32) -> Option<(i32, i32)> {
    let r = radius.clamp(0, ACCESS_ROAD_MAX_TILES);
    let mut best: Option<((i32, i32), i32)> = None;
    for dy in -r..=r {
        let ty = from.1 + dy;
        if ty < 1 || ty >= GRID_H as i32 - 1 {
            continue;
        }
        let row = ty as usize * GRID_W;
        let span = r - dy.abs();
        for dx in -span..=span {
            if dx == 0 && dy == 0 {
                continue;
            }
            let tx = Planet::wrap_x(from.0 + dx);
            if planet.road[row + tx] >= ROAD_TILE_MIN {
                let d = dx.abs() + dy.abs();
                if best.map(|(_, bd)| d < bd).unwrap_or(true) {
                    best = Some(((tx as i32, ty), d));
                }
            }
        }
    }
    best.map(|(tile, _)| tile)
}

/// The point a village's paths should eventually reach: the hearth door when
/// it is open, otherwise the closest free tile to the settlement centre.
fn settlement_access_anchor(planet: &Planet, t: &Tribe) -> Option<(i32, i32)> {
    if let Some(hearth) = t.buildings.iter().find(|b| b.kind == BuildingKind::Hearth) {
        let (ex, ey) = hearth.entry_point();
        let tile = (ex.floor() as i32, ey.floor() as i32);
        if planet.access_tile_open(tile.0, tile.1) {
            return Some(tile);
        }
    }
    let cx = t.center_x.floor() as i32;
    let cy = t.center_y.floor() as i32;
    if planet.access_tile_open(cx, cy) {
        return Some((cx, cy));
    }
    for radius in 1..=6 {
        for (dx, dy) in [(radius, 0), (-radius, 0), (0, radius), (0, -radius)] {
            let tile = (cx + dx, cy + dy);
            if planet.access_tile_open(tile.0, tile.1) {
                return Some(tile);
            }
        }
    }
    None
}

/// A landing point shared by several operational doors is busy, so its
/// connector is widened by one lane.
fn access_target_is_busy(t: &Tribe, target: (i32, i32), ignore: u32) -> bool {
    let mut nearby = 0usize;
    for b in t
        .buildings
        .iter()
        .filter(|b| b.id != ignore && b.is_operational())
    {
        let (ex, ey) = b.entry_point();
        if access_distance((ex.floor() as i32, ey.floor() as i32), target) <= 3 {
            nearby += 1;
        }
    }
    nearby >= 2
}

/// Paint the first few tiles of the village path outside a newly founded
/// hearth. This stub is the root the later door connectors aim for.
fn seed_settlement_access(planet: &mut Planet, hearth: &Building) {
    let (ex, ey) = hearth.entry_point();
    let (ox, oy) = hearth.orientation.outward();
    let start = (ex.floor() as i32, ey.floor() as i32);
    let end = (start.0 + ox * 3, start.1 + oy * 3);
    planet.paint_access_road(
        start,
        end,
        RoadSurface::from_era(TechEra::StoneAndFire),
        false,
    );
}

/// Local attraction between building kinds. Homes gather round the hearth,
/// granaries sit beside fields, industry clusters near markets and labs.
fn placement_affinity(kind: BuildingKind, other: BuildingKind) -> f32 {
    use BuildingKind::*;
    match (kind, other) {
        (FarmPlot | Barn, FarmPlot | Barn) => 1.0,
        (FarmPlot | Barn, Hearth) => 0.35,
        (Workshop, Market | Lab | Workshop) => 0.9,
        (Market, Workshop | Hearth | Market) => 0.8,
        (Market, h) if h.is_home() => 0.35,
        (Clinic, House | Hut | Estate | Hearth) => 0.65,
        (Academy, Lab | Hearth) => 0.7,
        (Lab, Academy | Workshop | Hearth) => 0.7,
        (h, Hearth) if h.is_home() => 0.7,
        (h, o) if h.is_home() && o.is_home() => 0.5,
        (h, Market) if h.is_home() => 0.35,
        (Hearth, _) => 0.2,
        _ if kind == other => 0.4,
        _ => 0.08,
    }
}

/// Axis-aligned separation test with a world-tile gap. Rectangles may touch
/// when `gap == 0` but may never share a tile.
fn rect_clears_existing(a: &TileRect, b: &TileRect, gap: f32) -> bool {
    let (ax, ay) = a.center();
    let (bx, by) = b.center();
    let dx = SpatialGrid::wrapped_dx(ax, bx).abs();
    let dy = (ay - by).abs();
    let min_dx = (a.w + b.w) as f32 * 0.5 + gap;
    let min_dy = (a.h + b.h) as f32 * 0.5 + gap;
    dx >= min_dx || dy >= min_dy
}

/// Frontage order used when probing a street plot. Keeping a fixed order makes
/// the search reproducible; the per-road hash only rotates where it starts.
const STREET_FRONTAGES: [Orientation; 4] = [
    Orientation::North,
    Orientation::South,
    Orientation::East,
    Orientation::West,
];

/// How many road tiles one placement attempt may inspect. Road lists can hold
/// thousands of tiles; a bounded nearest-first prefix keeps the search cheap
/// while still reaching plots deeper into a large town.
const STREET_ROAD_BUDGET: usize = 256;

/// Small front yards. Homes and workshops sit one or two tiles off the kerb;
/// farms and barns keep a wider margin for carts, stock and drying crops.
fn street_setbacks(kind: BuildingKind) -> &'static [i32] {
    match kind {
        BuildingKind::FarmPlot | BuildingKind::Barn => &[2, 3],
        k if k.is_home() => &[1, 2],
        _ => &[1, 2, 3],
    }
}

/// One whole-tile gap between plots: houses never share a wall with a
/// neighbour, and the gap doubles as the yard the front door opens onto.
const STREET_PLOT_GAP: f32 = 1.0;

/// Build a square footprint whose door edge sits `setback` tiles from a road
/// tile on the requested side. Returns `None` when the plot leaves the map.
fn street_plot_rect(
    road_x: i32,
    road_y: i32,
    size: f32,
    orientation: Orientation,
    setback: i32,
) -> Option<TileRect> {
    let w = size.ceil().max(1.0) as i32;
    let h = w;
    let (x, y) = match orientation {
        // The building is below the road; door on its north edge.
        Orientation::North => (road_x - w / 2, road_y + setback),
        // The building is above the road; door on its south edge.
        Orientation::South => (road_x - w / 2, road_y - setback - h + 1),
        // The building is east of the road; door on its west edge.
        Orientation::West => (road_x + setback, road_y - h / 2),
        // The building is west of the road; door on its east edge.
        Orientation::East => (road_x - setback - w + 1, road_y - h / 2),
    };
    let rect = TileRect::new(x, y, w as u32, h as u32);
    if rect.x < 1
        || rect.y < 1
        || rect.right() >= GRID_W as i32 - 1
        || rect.bottom() >= GRID_H as i32 - 1
    {
        return None;
    }
    Some(rect)
}

/// Chebyshev distance in tiles from a street tile to the nearest footprint
/// tile. Zero means the street tile is inside (or touching) the footprint.
fn tile_rect_gap(x: i32, y: i32, rect: &TileRect) -> i32 {
    let dx = if x < rect.x {
        rect.x - x
    } else if x >= rect.right() {
        x - (rect.right() - 1)
    } else {
        0
    };
    let dy = if y < rect.y {
        rect.y - y
    } else if y >= rect.bottom() {
        y - (rect.bottom() - 1)
    } else {
        0
    };
    dx.max(dy)
}

/// Nearest street tile to a footprint, measured from the footprint edge so a
/// long building still faces the kerb it actually fronts.
fn nearest_street_tile(planet: &Planet, rect: &TileRect) -> Option<(i32, i32)> {
    let reach = rect.w.max(rect.h) as i32 / 2 + 8;
    let (cx, cy) = rect.center();
    let cx = cx.floor() as i32;
    let cy = cy.floor() as i32;
    let mut best: Option<(i32, i32, i32, i32)> = None; // gap, dist2, dy, dx
    for dy in -reach..=reach {
        let ty = cy + dy;
        if ty < 0 || ty >= GRID_H as i32 {
            continue;
        }
        for dx in -reach..=reach {
            let tx = Planet::wrap_x(cx + dx);
            if planet.road[ty as usize * GRID_W + tx] < ROAD_TILE_MIN {
                continue;
            }
            let gap = tile_rect_gap(tx as i32, ty, rect);
            let dist2 = dx * dx + dy * dy;
            let better = match best {
                None => true,
                Some((bg, bd, bdy, bdx)) => {
                    gap < bg
                        || (gap == bg
                            && (dist2 < bd
                                || (dist2 == bd && (dy < bdy || (dy == bdy && dx < bdx)))))
                }
            };
            if better {
                best = Some((gap, dist2, dy, dx));
            }
        }
    }
    best.map(|(_, _, dy, dx)| (Planet::wrap_x(cx + dx) as i32, cy + dy))
}

/// Turn a road tile into an ordered set of street-facing plots. For every road
/// tile (nearest the settlement first) we probe its four frontages at the
/// kind's small setbacks, rotating the first frontage with a stable hash so a
/// street alternates sides instead of becoming a single wall.
fn try_street_plot(
    planet: &Planet,
    tribe: &Tribe,
    kind: BuildingKind,
    roads: &[(i32, i32)],
    zone: Option<&DistrictPlan>,
) -> Option<(TileRect, Orientation)> {
    let seed = (tribe.id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (kind as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    let mut ranked: Vec<(f32, i32, i32)> = roads
        .iter()
        .map(|&(rx, ry)| {
            let dx = SpatialGrid::wrapped_dx(tribe.center_x, rx as f32 + 0.5);
            let dy = tribe.center_y - (ry as f32 + 0.5);
            let jitter = placement_hash(seed ^ 0x51EE_7A11_0000_0001, rx, ry) * 5.0;
            // The district pull is worth up to ZONE_PULL_TILES of detour. A
            // missing plan contributes a constant, which leaves the old
            // nearest-road ordering untouched.
            let preference = zone
                .map(|plan| {
                    zoning::site_preference(planet, plan, kind, rx as f32 + 0.5, ry as f32 + 0.5)
                })
                .unwrap_or(0.0);
            let pull = (1.0 - preference) * ZONE_PULL_TILES;
            ((dx * dx + dy * dy).sqrt() + jitter + pull, rx, ry)
        })
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    ranked.truncate(STREET_ROAD_BUDGET);

    let setbacks = street_setbacks(kind);
    let size = kind.footprint_tiles();
    // With a district plan, score the *plot centre* (not only the road tile):
    // a house set back toward the plaza can otherwise land in the civic core,
    // and a workshop can front an industrial lane while its body sits in the
    // civic ring. Keep the best-zoned valid plot, returning immediately on a
    // strong match so the search stays cheap.
    let mut best: Option<(f32, (TileRect, Orientation))> = None;
    for &(_, rx, ry) in &ranked {
        let rotation = (placement_hash(seed ^ 0x51EE_7A11_0000_0002, rx, ry) * 4.0) as usize;
        // Start at a hash-chosen setback so the kerb is slightly ragged
        // instead of every front door standing on the same line.
        let setback_shift =
            (placement_hash(seed ^ 0x51EE_7A11_0000_0003, rx, ry) * setbacks.len() as f32) as usize;
        for step in 0..STREET_FRONTAGES.len() {
            let frontage = STREET_FRONTAGES[(step + rotation) % STREET_FRONTAGES.len()];
            for si in 0..setbacks.len() {
                let setback = setbacks[(si + setback_shift) % setbacks.len()];
                let Some(rect) = street_plot_rect(rx, ry, size, frontage, setback) else {
                    continue;
                };
                if !planet.rect_is_buildable(rect) {
                    continue;
                }
                // A plot fronts the street; it never paves over it.
                if planet.road_within_rect(rect, 0) {
                    continue;
                }
                if !tribe
                    .buildings
                    .iter()
                    .all(|b| rect_clears_existing(&rect, &b.footprint, STREET_PLOT_GAP))
                {
                    continue;
                }
                // The seeding tile chose the plot; the door still faces the
                // nearest actual street tile, which may be a neighbour along
                // the same road.
                let orientation = nearest_street_tile(planet, &rect)
                    .map(|(sx, sy)| facing_orientation(rect, sx as f32 + 0.5, sy as f32 + 0.5))
                    .unwrap_or(frontage);
                let Some(plan) = zone else {
                    return Some((rect, orientation));
                };
                let (px, py) = rect.center();
                let preference =
                    zoning::site_preference(planet, plan, kind, px, py);
                if preference >= 0.95 {
                    return Some((rect, orientation));
                }
                if best
                    .as_ref()
                    .map(|(score, _)| preference > *score + 1e-3)
                    .unwrap_or(true)
                {
                    best = Some((preference, (rect, orientation)));
                }
            }
        }
    }
    best.map(|(_, site)| site)
}

/// One organic placement attempt. Returns a reserved-looking rectangle and
/// the orientation whose door faces the chosen anchor.
fn try_organic_site(
    planet: &Planet,
    tribe: &Tribe,
    kind: BuildingKind,
    rng: &mut StdRng,
    roads: &[(i32, i32)],
    clearance: f32,
) -> Option<(TileRect, Orientation)> {
    let new_footprint = kind.footprint_tiles();
    let seed = (tribe.id as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (kind as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    let roll = rng.gen_range(0.0..1.0f32);

    // (centre x, centre y, point the door should face)
    let (bx, by, face_x, face_y) = if !roads.is_empty() && roll < 0.78 {
        // Frontage: line a road, on either side, with jittered setback so the
        // street edge is ragged rather than laser-straight.
        let &(rx, ry) = &roads[rng.gen_range(0..roads.len())];
        let road_at = |x: i32, y: i32| -> u8 {
            let tx = Planet::wrap_x(x);
            let ty = Planet::clamp_y(y);
            planet.road[ty * GRID_W + tx]
        };
        let horizontal = match (
            road_at(rx - 1, ry) >= ROAD_TILE_MIN || road_at(rx + 1, ry) >= ROAD_TILE_MIN,
            road_at(rx, ry - 1) >= ROAD_TILE_MIN || road_at(rx, ry + 1) >= ROAD_TILE_MIN,
        ) {
            (true, false) => true,
            (false, true) => false,
            _ => rng.gen_bool(0.5),
        };
        // Usually build on the settlement-facing side, sometimes across the
        // road, so both frontages develop.
        let side = if horizontal {
            let dy = tribe.center_y - (ry as f32 + 0.5);
            let prefer = if dy.abs() > 1.5 {
                dy.signum()
            } else if rng.gen_bool(0.5) {
                1.0
            } else {
                -1.0
            };
            if rng.gen_bool(0.35) { -prefer } else { prefer }
        } else {
            let dx = SpatialGrid::wrapped_dx(rx as f32 + 0.5, tribe.center_x);
            let prefer = if dx.abs() > 1.5 {
                dx.signum()
            } else if rng.gen_bool(0.5) {
                1.0
            } else {
                -1.0
            };
            if rng.gen_bool(0.35) { -prefer } else { prefer }
        };
        let jitter = settlement_noise(seed, rx as f32 * 0.7, ry as f32 * 0.7);
        let offset = new_footprint * 0.5 + 1.7 + rng.gen_range(0.0..2.2) + jitter * 1.8;
        let along = rng.gen_range(-1.1..1.1);
        let (x, y) = if horizontal {
            (rx as f32 + 0.5 + along, ry as f32 + 0.5 + side * offset)
        } else {
            (rx as f32 + 0.5 + side * offset, ry as f32 + 0.5 + along)
        };
        (x, y, rx as f32 + 0.5, ry as f32 + 0.5)
    } else if !tribe.buildings.is_empty() && roll < 0.86 {
        // Related-building growth: pick a weighted anchor (fields, market,
        // hearth, ...) and place in its orbit with noisy angle and distance.
        let total: f32 = tribe
            .buildings
            .iter()
            .map(|b| placement_affinity(kind, b.kind) + 0.01)
            .sum();
        let mut pick = rng.gen_range(0.0..total);
        let mut anchor = &tribe.buildings[0];
        for b in &tribe.buildings {
            let w = placement_affinity(kind, b.kind) + 0.01;
            if pick <= w {
                anchor = b;
                break;
            }
            pick -= w;
        }
        let (ax, ay) = anchor.footprint.center();
        let angle = rng.gen_range(0.0..std::f32::consts::TAU)
            + (settlement_noise(seed ^ 0x5EED_1234_ABCD_0001, ax * 0.45, ay * 0.45) - 0.5) * 2.2;
        let base = (anchor.footprint_tiles + new_footprint) * 0.5 + 1.0;
        let spread = 1.0
            + settlement_noise(seed ^ 0x5EED_1234_ABCD_0002, ax * 0.31, ay * 0.31) * 6.0;
        // Occasional satellite group: a lane opens, then a small cluster forms
        // beyond it. This is the gap that keeps the layout from closing up.
        let satellite = if rng.gen_bool(0.14) {
            4.0 + rng.gen_range(0.0..6.0)
        } else {
            0.0
        };
        let dist = base + spread + satellite;
        (
            (ax + angle.cos() * dist).rem_euclid(GRID_W as f32),
            (ay + angle.sin() * dist).clamp(12.0, (GRID_H - 13) as f32),
            ax,
            ay,
        )
    } else {
        // Clearing growth around the hearth. Multi-frequency noise drives the
        // radius, so the settlement has lobes, spurs and empty wedges instead
        // of a constant-radius disc.
        let angle = rng.gen_range(0.0..std::f32::consts::TAU);
        let broad = settlement_noise(
            seed ^ 0x5EED_1234_ABCD_0003,
            angle.cos() * 2.1,
            angle.sin() * 2.1,
        );
        let fine = settlement_noise(
            seed ^ 0x5EED_1234_ABCD_0004,
            angle.cos() * 5.3 + 0.5,
            angle.sin() * 5.3 + 0.5,
        );
        let mut dist = tribe.territory_radius * (0.12 + 0.62 * broad + 0.16 * fine);
        if rng.gen_bool(0.15) {
            dist += tribe.territory_radius * 0.18;
        }
        (
            (tribe.center_x + angle.cos() * dist).rem_euclid(GRID_W as f32),
            (tribe.center_y + angle.sin() * dist).clamp(12.0, (GRID_H - 13) as f32),
            tribe.center_x,
            tribe.center_y,
        )
    };

    // Sub-tile jitter so front doors do not align on a perfect grid.
    let bx = bx
        + (settlement_noise(seed ^ 0x5EED_1234_ABCD_0005, bx * 0.5, by * 0.5) - 0.5) * 1.3;
    let by = by
        + (settlement_noise(seed ^ 0x5EED_1234_ABCD_0006, bx * 0.5, by * 0.5) - 0.5) * 1.3;
    let rect = TileRect::from_center_size(bx, by, new_footprint);
    if rect.x < 1 || rect.right() >= GRID_W as i32 - 1 || rect.y < 1 {
        return None;
    }
    if rect.bottom() >= GRID_H as i32 - 1 {
        return None;
    }
    if !planet.rect_is_buildable(rect) {
        return None;
    }
    // Never build on the road itself: sites front the road, they do not erase
    // it. Reservation would silently clear the tiles otherwise.
    if planet.road_within_rect(rect, 0) {
        return None;
    }
    if !tribe
        .buildings
        .iter()
        .all(|b| rect_clears_existing(&rect, &b.footprint, clearance))
    {
        return None;
    }
    Some((rect, facing_orientation(rect, face_x, face_y)))
}

/// Choose a build site. When the settlement has streets, every new building
/// takes a street-facing plot with a small yard; if no plot is free the
/// settlement waits instead of growing an isolated house in a field. Only a
/// settlement with no nearby street falls back to the organic radius field.
///
/// When the tribe has a hearth the site search also follows the derived
/// district plan. Street plots in a preferred district are worth a bounded
/// detour; the organic fallback samples several candidate sites and keeps the
/// best-zoned one instead of taking the first valid patch of ground.
pub(crate) fn find_build_spot(
    planet: &Planet,
    tribe: &Tribe,
    kind: BuildingKind,
    rng: &mut StdRng,
) -> Option<(TileRect, Orientation)> {
    let scan = (tribe.territory_radius * 0.92).clamp(16.0, 72.0);
    let roads = road_tiles_near(planet, tribe.center_x, tribe.center_y, scan);
    let zone = zoning::plan_districts(planet, tribe);
    if !roads.is_empty() {
        return try_street_plot(planet, tribe, kind, &roads, zone.as_ref());
    }

    if let Some(plan) = zone.as_ref() {
        let mut best: Option<(f32, (TileRect, Orientation))> = None;
        let consider = |site: (TileRect, Orientation), best: &mut Option<(f32, (TileRect, Orientation))>| {
            let (x, y) = site.0.center();
            let preference = zoning::site_preference(planet, plan, kind, x, y);
            if best
                .as_ref()
                .map(|(score, _)| preference > *score + 1e-4)
                .unwrap_or(true)
            {
                *best = Some((preference, site));
            }
            preference
        };
        for clearance in [1.0_f32, 0.25] {
            for _ in 0..80 {
                if let Some(site) = try_organic_site(planet, tribe, kind, rng, &roads, clearance) {
                    if consider(site, &mut best) >= 0.8 {
                        return Some(site);
                    }
                }
            }
        }
        // Last resort for a very packed village: keep the organic radius field
        // but allow footprints to touch (they still may not overlap).
        for _ in 0..96 {
            if let Some(site) = try_organic_site(planet, tribe, kind, rng, &[], 0.0) {
                if consider(site, &mut best) >= 0.8 {
                    return Some(site);
                }
            }
        }
        return best.map(|(_, site)| site);
    }

    for clearance in [1.0_f32, 0.25] {
        for _ in 0..80 {
            if let Some(site) = try_organic_site(planet, tribe, kind, rng, &roads, clearance) {
                return Some(site);
            }
        }
    }
    // Last resort for a very packed village: keep the organic radius field but
    // allow footprints to touch (they still may not overlap).
    for _ in 0..96 {
        if let Some(site) = try_organic_site(planet, tribe, kind, rng, &[], 0.0) {
            return Some(site);
        }
    }
    None
}

/// Find a buildable rectangle for a new settlement hearth. The chosen point
/// can sit on a shoreline or a narrow spit, so probe a small deterministic
/// searched area around it before giving up; a tribe must never reserve water
/// tiles.
fn find_settlement_rect(planet: &Planet, cx: f32, cy: f32, kind: BuildingKind) -> Option<TileRect> {
    let base = TileRect::from_center_size(cx, cy, kind.footprint_tiles());
    if planet.rect_is_buildable(base) {
        return Some(base);
    }
    for radius in 1i32..=6 {
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx.abs() != radius && dy.abs() != radius {
                    continue;
                }
                let rect = TileRect::new(base.x + dx, base.y + dy, base.w, base.h);
                if rect.y < 1 || rect.bottom() >= GRID_H as i32 - 1 {
                    continue;
                }
                if planet.rect_is_buildable(rect) {
                    return Some(rect);
                }
            }
        }
    }
    None
}

/// Score a candidate hearth position as a natural clearing: open dry ground,
/// flat terrain, existing paths nearby, and not too far from the founders.
fn settlement_clearing_score(planet: &Planet, x: f32, y: f32, cx: f32, cy: f32) -> f32 {
    let center_elev = planet.elevation[planet.idx_at(x, y)];
    let mut open = 0.0_f32;
    let mut total = 0.0_f32;
    let mut relief = 0.0_f32;
    let mut path_hits = 0.0_f32;
    for dy in -7..=7 {
        for dx in -7..=7 {
            if dx * dx + dy * dy > 49 {
                continue;
            }
            let px = x + dx as f32;
            let py = y + dy as f32;
            let idx = planet.idx_at(px, py);
            total += 1.0;
            if !planet.biome[idx].is_water() && planet.building_id[idx] == 0 {
                open += 1.0;
            }
            relief += (planet.elevation[idx] - center_elev).abs();
            if planet.road[idx] >= ROAD_TILE_MIN {
                path_hits += 1.0;
            }
        }
    }
    let open01 = if total > 0.0 { open / total } else { 0.0 };
    let flatness = (1.0 - (relief / total.max(1.0)) * 14.0).clamp(0.0, 1.0);
    let paths = (path_hits / 10.0).min(1.0);
    let dist = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
    let centered = (1.0 - dist / 18.0).clamp(0.0, 1.0);
    open01 * 0.58 + flatness * 0.22 + paths * 0.30 + centered * 0.16
}

/// Pick a natural crossroads or clearing near the founders instead of snapping
/// the hearth onto the cluster centroid. Scored deterministically; the small
/// angular rotation comes from the caller's RNG so two villages in identical
/// terrain need not choose the same wedge.
fn choose_settlement_center(
    planet: &Planet,
    cx: f32,
    cy: f32,
    kind: BuildingKind,
    rng: &mut StdRng,
) -> (f32, f32) {
    let base_angle = rng.gen_range(0.0..std::f32::consts::TAU);
    let seed = rng.gen::<u64>();
    let mut best = (cx, cy);
    let mut best_score = f32::NEG_INFINITY;
    // The centroid itself plus three rings of candidates, each direction
    // jittered by noise so the search is not a perfect compass rose.
    for ring in 0..4 {
        let radius = ring as f32 * 4.0;
        let steps = if ring == 0 { 1 } else { 24 };
        for step in 0..steps {
            let angle = base_angle
                + step as f32 * std::f32::consts::TAU / steps as f32
                + (settlement_noise(seed ^ 0x5EED_C0DE_0000_0001, step as f32 * 0.7, ring as f32 * 3.1) - 0.5)
                    * 0.35;
            let x = (cx + angle.cos() * radius).rem_euclid(GRID_W as f32);
            let y = (cy + angle.sin() * radius).clamp(10.0, (GRID_H - 11) as f32);
            let Some(rect) = find_settlement_rect(planet, x, y, kind) else {
                continue;
            };
            let (rx, ry) = rect.center();
            let mut score = settlement_clearing_score(planet, rx, ry, cx, cy);
            score += (settlement_noise(seed ^ 0x5EED_C0DE_0000_0002, rx * 0.27, ry * 0.27) - 0.5) * 0.08;
            if score > best_score {
                best_score = score;
                best = (rx, ry);
            }
        }
    }
    best
}

fn hue_rgb(hue: f32) -> [u8; 3] {
    let h = hue.rem_euclid(1.0) * 6.0;
    let i = h.floor() as i32;
    let f = h - i as f32;
    let q = 1.0 - f;
    let (r, g, b) = match i % 6 {
        0 => (1.0, f, 0.2),
        1 => (q, 1.0, 0.2),
        2 => (0.2, 1.0, f),
        3 => (0.2, q, 1.0),
        4 => (f, 0.2, 1.0),
        _ => (1.0, 0.2, q),
    };
    [(r * 240.0) as u8, (g * 240.0) as u8, (b * 240.0) as u8]
}

/// Test-only access to the real placement pipeline.
///
/// The integration-style city tests live in [`crate::sim::city_plan`] and must
/// exercise the same `find_build_spot` path gameplay uses (street plots,
/// setbacks, spacing and road protection). Keeping the wrapper here avoids
/// widening the production API just for tests.
#[cfg(test)]
pub(crate) mod city_harness {
    use super::*;

    pub(crate) fn find_build_spot(
        planet: &Planet,
        tribe: &Tribe,
        kind: BuildingKind,
        rng: &mut StdRng,
    ) -> Option<(TileRect, Orientation)> {
        super::find_build_spot(planet, tribe, kind, rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::beings::{BeingsWorld, InteriorActivity};

    fn land_rect(planet: &Planet, w: u32, h: u32) -> TileRect {
        for y in 20..(GRID_H as i32 - 20 - h as i32) {
            for x in 20..(GRID_W as i32 - 20 - w as i32) {
                let rect = TileRect::new(x, y, w, h);
                if planet.rect_is_buildable(rect) {
                    return rect;
                }
            }
        }
        panic!("no buildable land rectangle found");
    }

    #[test]
    fn footprint_reserves_and_clears_tiles() {
        let mut planet = Planet::flat_test();
        let rect = land_rect(&planet, 3, 2);
        assert!(!planet.footprint_blocked_rect(rect));
        assert!(planet.rect_is_buildable(rect));

        planet.occupy_rect(rect, 77);
        for oy in 0..rect.h as i32 {
            for ox in 0..rect.w as i32 {
                let idx = (rect.y + oy) as usize * GRID_W + Planet::wrap_x(rect.x + ox);
                assert_eq!(planet.building_id[idx], 77);
            }
        }
        assert!(planet.footprint_blocked_rect(rect));
        assert!(!planet.rect_is_buildable(rect));

        // Clearing a different id must not erase this footprint.
        planet.clear_footprint_for(rect, 76);
        assert!(planet.footprint_blocked_rect(rect));
        planet.clear_footprint_for(rect, 77);
        assert!(!planet.footprint_blocked_rect(rect));
        assert!(planet.rect_is_buildable(rect));
    }

    #[test]
    fn placed_site_reserves_whole_footprint_and_rejects_overlap() {
        let mut planet = Planet::flat_test();
        let rect = TileRect::new(320, 320, 3, 2);
        let site = Building::new(41, BuildingKind::Workshop, rect, Orientation::South);
        assert_eq!(site.progress01(), 0.0);
        assert_eq!(site.phase(), BuildPhase::Plot);
        assert!(!site.is_complete());

        planet.reserve_building_site(rect, site.id);
        for oy in 0..rect.h as i32 {
            for ox in 0..rect.w as i32 {
                let idx = (rect.y + oy) as usize * GRID_W + Planet::wrap_x(rect.x + ox);
                assert_eq!(
                    planet.building_id[idx], site.id,
                    "unfinished site must reserve every tile"
                );
            }
        }

        // Sharing even a single tile must be impossible.
        let overlap = TileRect::new(rect.right() - 1, rect.y, 3, 2);
        assert!(planet.footprint_blocked_rect(overlap));
        assert!(!planet.rect_is_buildable(overlap));

        // A second building can still be placed flush against the first.
        let adjacent = TileRect::new(rect.right(), rect.y, 3, 2);
        assert!(planet.rect_is_buildable(adjacent));
        planet.reserve_building_site(adjacent, 42);
        for oy in 0..rect.h as i32 {
            for ox in 0..rect.w as i32 {
                let first = (rect.y + oy) as usize * GRID_W + Planet::wrap_x(rect.x + ox);
                let second =
                    (adjacent.y + oy) as usize * GRID_W + Planet::wrap_x(adjacent.x + ox);
                assert_eq!(planet.building_id[first], 41);
                assert_eq!(planet.building_id[second], 42);
            }
        }
    }

    #[test]
    fn reserved_site_clears_roads_water_and_vegetation() {
        let mut planet = Planet::flat_test();
        let rect = TileRect::new(500, 300, 2, 3);
        let mut touched = Vec::new();
        for oy in 0..rect.h as i32 {
            for ox in 0..rect.w as i32 {
                let idx = (rect.y + oy) as usize * GRID_W + Planet::wrap_x(rect.x + ox);
                planet.road[idx] = 200;
                planet.road_surface[idx] = 3;
                planet.biomass[idx] = 0.9;
                planet.fire[idx] = 0.4;
                planet.standing_water[idx] = 0.3;
                touched.push(idx);
            }
        }
        let biomass_before = planet.total_biomass;
        planet.reserve_building_site(rect, 9);

        for idx in touched {
            assert_eq!(planet.building_id[idx], 9);
            assert_eq!(planet.road[idx], 0, "road inside the site must be cleared");
            assert_eq!(planet.road_surface[idx], 0);
            assert_eq!(planet.biomass[idx], 0.0);
            assert_eq!(planet.fire[idx], 0.0);
            assert_eq!(planet.standing_water[idx], 0.0);
        }
        assert!(planet.total_biomass < biomass_before);
        assert!(!planet.road_within_rect(rect, 0));

        // A road just outside the footprint is still detected by the clearance
        // query used during placement.
        let outside = (rect.bottom() as usize) * GRID_W + Planet::wrap_x(rect.x);
        planet.road[outside] = 200;
        assert!(planet.road_within_rect(rect, 1));
        assert!(!planet.road_within_rect(TileRect::new(rect.x + 10, rect.y, 1, 1), 1));
    }

    #[test]
    fn construction_progress_is_monotonic_and_reaches_one() {
        let rect = TileRect::new(60, 60, 2, 2);
        let mut b = Building::new(7, BuildingKind::Barn, rect, Orientation::North);
        assert_eq!(b.progress01(), 0.0);
        assert_eq!(b.stage, ConstructionStage::Planned);

        let mut treasury = 500.0_f32;
        let mut last = b.progress01();
        for _ in 0..2_000 {
            b.deliver_materials(&mut treasury, 0.5);
            b.advance_construction(0.5);
            let p = b.progress01();
            assert!((0.0..=1.0).contains(&p), "progress escaped 0..=1: {p}");
            assert!(p + 1e-6 >= last, "progress regressed from {last} to {p}");
            last = p;
            if b.is_complete() {
                break;
            }
        }
        assert!(b.is_complete(), "construction never completed");
        assert_eq!(b.progress01(), 1.0);
        assert_eq!(b.phase(), BuildPhase::Complete);
        assert_eq!(b.stage, ConstructionStage::Finished);
        assert!(b.is_operational());
    }

    #[test]
    fn build_phase_thresholds_are_ordered() {
        assert_eq!(BuildPhase::from_progress(0.0), BuildPhase::Plot);
        assert_eq!(
            BuildPhase::from_progress(BUILD_PHASE_FRAME_AT * 0.5),
            BuildPhase::Foundation
        );
        assert_eq!(
            BuildPhase::from_progress(BUILD_PHASE_FRAME_AT),
            BuildPhase::Frame
        );
        assert_eq!(
            BuildPhase::from_progress(BUILD_PHASE_WALLS_AT),
            BuildPhase::Walls
        );
        assert_eq!(
            BuildPhase::from_progress(BUILD_PHASE_ROOF_AT),
            BuildPhase::Roof
        );
        assert_eq!(BuildPhase::from_progress(1.0), BuildPhase::Complete);
        assert_eq!(BuildPhase::from_progress(f32::NAN), BuildPhase::Plot);
    }

    #[test]
    fn building_has_real_footprint_door_and_rooms() {
        let rect = TileRect::new(200, 200, 2, 2);
        let b = Building::new(1, BuildingKind::House, rect, Orientation::South);
        assert_eq!(b.footprint.tile_count(), 4);
        assert_eq!(b.door, (201, 201));
        assert!(rect.contains(b.door.0, b.door.1));
        assert_eq!(b.rooms.len(), 2);
        assert_eq!(b.rooms[0].kind, BuildingRoomKind::Living);
        assert_eq!(b.rooms[0].capacity, 5);
        let (ex, ey) = b.entry_point();
        assert!(ey > b.door.1 as f32, "south door entry is outside");
        assert!(ex.is_finite());
        assert_eq!(b.stage, ConstructionStage::Planned);
        assert_eq!(b.stockpile.delivered_materials(), 0.0);
        assert_eq!(b.materials_required(), BuildingKind::House.material_cost());
    }

    #[test]
    fn citizen_entry_transitions_into_a_room() {
        let planet = Planet::flat_test();
        let mut beings = BeingsWorld::new(0x2222_3333, &planet, 2);
        let home = Building::completed(
            10,
            BuildingKind::House,
            TileRect::new(100, 100, 2, 2),
            Orientation::South,
        );
        beings.home_id[0] = Some(home.id);
        beings.enter_building(0, home.id, 0, InteriorActivity::Resting);
        assert_eq!(beings.inside_building_id(0), Some(home.id));
        assert!(beings.inside_home[0]);
        assert_eq!(beings.interior_room[0], 0);
        assert_eq!(beings.interior_activity[0], InteriorActivity::Resting);

        let workshop = Building::completed(
            11,
            BuildingKind::Workshop,
            TileRect::new(110, 100, 2, 2),
            Orientation::West,
        );
        beings.work_id[1] = Some(workshop.id);
        beings.enter_building(1, workshop.id, 0, InteriorActivity::Working);
        assert_eq!(beings.inside_building_id(1), Some(workshop.id));
        assert!(!beings.inside_home[1]);
        assert_eq!(beings.interior_activity[1], InteriorActivity::Working);
        beings.leave_building(1);
        assert_eq!(beings.inside_building_id(1), None);
        assert_eq!(beings.interior_activity[1], InteriorActivity::Idle);
    }

    #[test]
    fn construction_conserves_materials() {
        let rect = TileRect::new(50, 50, 3, 2);
        let mut b = Building::new(5, BuildingKind::Academy, rect, Orientation::South);
        let cost = b.materials_required();
        assert!(cost > 0.0);
        assert_eq!(b.stockpile.pending(), cost);
        let mut treasury = 100.0_f32;
        let before = treasury;
        assert_eq!(b.delivered_materials(), 0.0, "no instant deduction");

        let mut ticks = 0;
        while !b.is_complete() && ticks < 500 {
            b.deliver_materials(&mut treasury, 0.5);
            b.advance_construction(0.5);
            ticks += 1;
        }
        assert!(b.is_complete(), "construction stalled");
        assert_eq!(b.stage, ConstructionStage::Finished);
        assert!((b.stockpile.used - cost).abs() < 1e-2);
        let accounted = treasury + b.stockpile.on_site() + b.stockpile.used;
        assert!(
            (accounted - before).abs() < 1e-3,
            "materials not conserved: before={}, after={}",
            before,
            accounted
        );

        // Labour without delivered material must not advance the site.
        let mut stalled = Building::new(6, BuildingKind::Workshop, rect, Orientation::East);
        let left = stalled.construction_left;
        stalled.advance_construction(5.0);
        assert_eq!(stalled.construction_left, left);
        assert_eq!(stalled.stockpile.used, 0.0);
    }

    use crate::sim::beings::BirthRecord;
    use crate::sim::planet::{Planet, RoadSurface};

    fn test_building(id: u32, kind: BuildingKind, x: f32, y: f32) -> Building {
        Building::completed(
            id,
            kind,
            TileRect::new(x as i32 - 1, y as i32 - 1, 2, 2),
            Orientation::South,
        )
    }

    fn test_tribe() -> Tribe {
        Tribe {
            id: 1,
            name: "Auria".to_string(),
            culture: CultureStyle::Timberland,
            color: [70, 120, 90],
            center_x: 120.0,
            center_y: 120.0,
            territory_radius: 40.0,
            founded_year: 1.0,
            member_count: 6,
            gov_type: GovType::Republic,
            policy: TribePolicy::FocusResearchAndSchools,
            leader_id: None,
            approval: 0.82,
            tax_rate: 0.5,
            election_timer_days: 100.0,
            last_election: None,
            food_stock: 120.0,
            wood_stock: 40.0,
            ore_stock: 30.0,
            goods_stock: 20.0,
            materials: 80.0,
            known_discoveries: (Discovery::Agriculture as u16)
                | (Discovery::Writing as u16)
                | (Discovery::Masonry as u16),
            archived_discoveries: 0,
            tech: TechState::new(),
            era: TechEra::WritingAndSchools,
            tools_crafted: 0,
            buildings: vec![
                test_building(10, BuildingKind::House, 112.0, 118.0),
                test_building(11, BuildingKind::Workshop, 126.0, 118.0),
                test_building(12, BuildingKind::Academy, 120.0, 126.0),
                test_building(13, BuildingKind::Market, 128.0, 124.0),
            ],
            farms: 1,
            clinics: 1,
            schools: 1,
            workshops: 1,
            labs: 0,
            markets: 1,
            has_launchpad: false,
            language: {
                let mut rng = StdRng::seed_from_u64(55);
                TribeLanguage::new(&mut rng)
            },
        }
    }

    fn test_beings(tribe: &Tribe) -> BeingsWorld {
        let planet = Planet::generate(0xB0BA);
        let mut beings = BeingsWorld::new(0xBEEF, &planet, 12);
        assert!(beings.len() >= 4, "test needs a few spawned citizens");
        for i in 0..beings.len() {
            beings.tribe_id[i] = Some(tribe.id);
            beings.age_days[i] = 30.0;
            beings.x[i] = tribe.center_x;
            beings.y[i] = tribe.center_y;
        }
        beings
    }

    fn empty_tribe_at(cx: f32, cy: f32, radius: f32) -> Tribe {
        let mut tribe = test_tribe();
        tribe.center_x = cx;
        tribe.center_y = cy;
        tribe.territory_radius = radius;
        tribe.buildings.clear();
        tribe
    }

    fn test_rects_overlap(a: &TileRect, b: &TileRect) -> bool {
        let (ax, ay) = a.center();
        let (bx, by) = b.center();
        let dx = SpatialGrid::wrapped_dx(ax, bx).abs();
        let dy = (ay - by).abs();
        dx < (a.w + b.w) as f32 * 0.5 && dy < (a.h + b.h) as f32 * 0.5
    }

    /// Free tiles between two axis-aligned footprints (0 when they touch or
    /// overlap).
    fn footprint_tile_gap(a: &TileRect, b: &TileRect) -> i32 {
        let gap_x = if a.right() <= b.x {
            b.x - a.right()
        } else if b.right() <= a.x {
            a.x - b.right()
        } else {
            0
        };
        let gap_y = if a.bottom() <= b.y {
            b.y - a.bottom()
        } else if b.bottom() <= a.y {
            a.y - b.bottom()
        } else {
            0
        };
        gap_x.max(gap_y)
    }

    /// Place `count` buildings through the real placement path, reserving each
    /// footprint exactly as the simulation does.
    fn place_many(planet: &mut Planet, tribe: &mut Tribe, seed: u64, count: usize) {
        let mut rng = StdRng::seed_from_u64(seed);
        let kinds = [
            BuildingKind::House,
            BuildingKind::Hut,
            BuildingKind::FarmPlot,
            BuildingKind::Barn,
            BuildingKind::Workshop,
            BuildingKind::Market,
            BuildingKind::Clinic,
            BuildingKind::Academy,
            BuildingKind::FarmPlot,
            BuildingKind::House,
        ];
        for i in 0..count {
            let kind = kinds[i % kinds.len()];
            let (rect, orientation) = find_build_spot(planet, tribe, kind, &mut rng)
                .unwrap_or_else(|| panic!("no buildable site for building {i}"));
            assert!(
                !planet.road_within_rect(rect, 0),
                "building {i} would erase a road tile"
            );
            for b in &tribe.buildings {
                assert!(
                    !test_rects_overlap(&rect, &b.footprint),
                    "building {i} overlaps building {}",
                    b.id
                );
            }
            let id = 5_000 + i as u32;
            planet.reserve_building_site(rect, id);
            tribe.buildings.push(Building::new(id, kind, rect, orientation));
        }
    }

    #[test]
    fn organic_growth_avoids_ring_layout_and_overlap() {
        let mut planet = Planet::flat_test();
        let mut tribe = empty_tribe_at(420.0, 320.0, 74.0);
        place_many(&mut planet, &mut tribe, 0x0C17_1A7E, 50);
        assert_eq!(tribe.buildings.len(), 50);

        let mut radii = Vec::with_capacity(50);
        let mut angles = Vec::with_capacity(50);
        let mut nearest = Vec::with_capacity(50);
        for (i, b) in tribe.buildings.iter().enumerate() {
            let dx = SpatialGrid::wrapped_dx(tribe.center_x, b.x);
            let dy = b.y - tribe.center_y;
            radii.push((dx * dx + dy * dy).sqrt());
            angles.push(dy.atan2(dx).rem_euclid(std::f32::consts::TAU));
            let mut best = f32::INFINITY;
            for (j, other) in tribe.buildings.iter().enumerate() {
                if i == j {
                    continue;
                }
                let ox = SpatialGrid::wrapped_dx(b.x, other.x);
                let oy = b.y - other.y;
                best = best.min((ox * ox + oy * oy).sqrt());
            }
            nearest.push(best);
        }
        let mean = radii.iter().sum::<f32>() / radii.len() as f32;
        let variance =
            radii.iter().map(|r| (r - mean).powi(2)).sum::<f32>() / radii.len() as f32;
        let min_r = radii.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_r = radii.iter().cloned().fold(0.0_f32, f32::max);
        assert!(
            variance > 9.0,
            "radii are too uniform (var {variance:.2}); settlement looks like a ring"
        );
        assert!(
            max_r - min_r > 12.0,
            "radius range {:.2} is too narrow for organic growth",
            max_r - min_r
        );

        angles.sort_by(|a, b| a.total_cmp(b));
        let mut gaps: Vec<f32> = angles.windows(2).map(|w| w[1] - w[0]).collect();
        gaps.push(std::f32::consts::TAU - (angles[49] - angles[0]));
        let gap_mean = gaps.iter().sum::<f32>() / gaps.len() as f32;
        let gap_var = gaps.iter().map(|g| (g - gap_mean).powi(2)).sum::<f32>() / gaps.len() as f32;
        assert!(
            gap_var > 0.001,
            "buildings are evenly spaced around the centre (gap var {gap_var:.5})"
        );

        let nn_mean = nearest.iter().sum::<f32>() / nearest.len() as f32;
        let nn_var =
            nearest.iter().map(|d| (d - nn_mean).powi(2)).sum::<f32>() / nearest.len() as f32;
        assert!(
            nn_var > 0.2,
            "building spacing is too regular (nearest-neighbour var {nn_var:.3})"
        );

        // Every footprint owns its tiles and no two footprints share one.
        for b in &tribe.buildings {
            for oy in 0..b.footprint.h as i32 {
                for ox in 0..b.footprint.w as i32 {
                    let x = Planet::wrap_x(b.footprint.x + ox);
                    let y = Planet::clamp_y(b.footprint.y + oy);
                    assert_eq!(planet.building_id[y * GRID_W + x], b.id);
                }
            }
        }
    }

    #[test]
    fn new_buildings_prefer_road_frontage() {
        let mut planet = Planet::flat_test();
        planet.paint_road(300.0, 320.0, 540.0, 320.0, RoadSurface::Dirt);
        let mut tribe = empty_tribe_at(420.0, 320.0, 74.0);
        place_many(&mut planet, &mut tribe, 0x0AD0_0057, 30);

        let mut near = 0_usize;
        let mut total = 0.0_f32;
        for b in &tribe.buildings {
            let mut best = f32::INFINITY;
            for dy in -12..=12 {
                for dx in -12..=12 {
                    let x = Planet::wrap_x(b.x as i32 + dx);
                    let y = Planet::clamp_y(b.y as i32 + dy);
                    if planet.road[y * GRID_W + x] >= ROAD_TILE_MIN {
                        best = best.min(((dx * dx + dy * dy) as f32).sqrt());
                    }
                }
            }
            if best <= 6.0 {
                near += 1;
            }
            total += best.min(20.0);
        }
        let n = tribe.buildings.len() as f32;
        assert!(
            near as f32 / n >= 0.6,
            "only {near}/{} buildings have road frontage",
            tribe.buildings.len()
        );
        assert!(
            total / n <= 8.0,
            "average distance to the nearest road is {:.2} tiles, too far",
            total / n
        );
    }

    /// Flat test world with one long dirt street through the settlement.
    fn street_scenario() -> (Planet, Tribe) {
        let mut planet = Planet::flat_test();
        planet.paint_road(300.0, 320.0, 540.0, 320.0, RoadSurface::Dirt);
        let tribe = empty_tribe_at(420.0, 320.0, 74.0);
        (planet, tribe)
    }

    #[test]
    fn street_building_placement_faces_nearest_road() {
        let (mut planet, mut tribe) = street_scenario();
        place_many(&mut planet, &mut tribe, 0x5712_EE70, 24);
        assert_eq!(tribe.buildings.len(), 24);

        for b in &tribe.buildings {
            let (sx, sy) =
                nearest_street_tile(&planet, &b.footprint).expect("a street plot has a street");
            let expected = facing_orientation(b.footprint, sx as f32 + 0.5, sy as f32 + 0.5);
            assert_eq!(
                b.orientation, expected,
                "building {} door does not face the nearest street tile ({sx}, {sy})",
                b.id
            );
            assert_eq!(b.door, b.footprint.edge_tile(b.orientation));
            let gap = tile_rect_gap(sx, sy, &b.footprint);
            assert!(
                (1..=3).contains(&gap),
                "building {} sits {gap} tiles from the street, expected a 1-3 tile frontage",
                b.id
            );
        }
    }

    #[test]
    fn street_building_placement_keeps_roads_clear() {
        let (mut planet, mut tribe) = street_scenario();
        place_many(&mut planet, &mut tribe, 0x5712_EE71, 24);

        for b in &tribe.buildings {
            assert!(
                !planet.road_within_rect(b.footprint, 0),
                "building {} covers a street tile",
                b.id
            );
            for oy in 0..b.footprint.h as i32 {
                for ox in 0..b.footprint.w as i32 {
                    let x = Planet::wrap_x(b.footprint.x + ox);
                    let y = Planet::clamp_y(b.footprint.y + oy);
                    assert!(
                        planet.road[y * GRID_W + x] < ROAD_TILE_MIN,
                        "building {} footprint includes road tile ({x}, {y})",
                        b.id
                    );
                }
            }
        }
    }

    #[test]
    fn street_building_placement_keeps_yard_gaps() {
        let (mut planet, mut tribe) = street_scenario();
        place_many(&mut planet, &mut tribe, 0x5712_EE72, 24);

        for (i, a) in tribe.buildings.iter().enumerate() {
            for b in tribe.buildings.iter().skip(i + 1) {
                let gap = footprint_tile_gap(&a.footprint, &b.footprint);
                assert!(
                    gap >= 1,
                    "buildings {} and {} touch: only {gap} free tile(s) between footprints",
                    a.id,
                    b.id
                );
            }
        }
    }

    #[test]
    fn street_building_placement_is_deterministic() {
        let (mut p1, mut t1) = street_scenario();
        place_many(&mut p1, &mut t1, 0x5712_EE73, 18);
        let (mut p2, mut t2) = street_scenario();
        place_many(&mut p2, &mut t2, 0x5712_EE73, 18);

        let signature = |t: &Tribe| {
            t.buildings
                .iter()
                .map(|b| (b.kind, b.footprint.x, b.footprint.y, b.orientation))
                .collect::<Vec<_>>()
        };
        assert_eq!(signature(&t1), signature(&t2));
        assert_eq!(p1.building_id, p2.building_id);
    }

    #[test]
    fn building_placement_without_roads_still_grows() {
        let mut planet = Planet::flat_test();
        let mut tribe = empty_tribe_at(420.0, 320.0, 74.0);
        place_many(&mut planet, &mut tribe, 0x5712_EE74, 16);
        assert_eq!(
            tribe.buildings.len(),
            16,
            "a settlement without streets must keep using the organic fallback"
        );
        for b in &tribe.buildings {
            assert_eq!(b.door, b.footprint.edge_tile(b.orientation));
            assert!(b.footprint.contains(b.door.0, b.door.1));
        }
    }

    #[test]
    fn organic_layout_is_deterministic() {
        let mut p1 = Planet::flat_test();
        let mut t1 = empty_tribe_at(420.0, 320.0, 74.0);
        place_many(&mut p1, &mut t1, 0xD37E_2222, 20);
        let mut p2 = Planet::flat_test();
        let mut t2 = empty_tribe_at(420.0, 320.0, 74.0);
        place_many(&mut p2, &mut t2, 0xD37E_2222, 20);

        let signature = |t: &Tribe| {
            t.buildings
                .iter()
                .map(|b| (b.kind, b.footprint.x, b.footprint.y, b.orientation))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            signature(&t1),
            signature(&t2),
            "same seed must reproduce the same village layout"
        );
        assert_eq!(p1.building_id, p2.building_id);
    }

    #[test]
    fn settlement_founding_picks_a_dry_clearing() {
        let mut planet = Planet::flat_test();
        // Flood the founders' centroid; the hearth must move to dry ground.
        for dy in -10..=10 {
            for dx in -10..=10 {
                if dx * dx + dy * dy <= 100 {
                    let idx = planet.idx_at(400.0 + dx as f32, 300.0 + dy as f32);
                    planet.biome[idx] = Biome::ShallowWater;
                }
            }
        }
        let mut rng = StdRng::seed_from_u64(9);
        let (x, y) = choose_settlement_center(&planet, 400.0, 300.0, BuildingKind::Hearth, &mut rng);
        let rect = find_settlement_rect(&planet, x, y, BuildingKind::Hearth)
            .expect("a dry hearth rectangle must exist beside the flooded centroid");
        assert!(planet.rect_is_buildable(rect));
        assert!(!planet.is_water_at(x, y));
        let dist = ((x - 400.0).powi(2) + (y - 300.0).powi(2)).sqrt();
        assert!(
            dist > 8.0,
            "hearth stayed on the flooded centroid (distance {dist:.2})"
        );
    }

    #[test]
    fn extinct_tribe_leaves_ruins_and_graves() {
        let mut civ = CivilizationSystem::new(7);
        let mut tribe = test_tribe();
        tribe.member_count = 0; // last citizen just died
        civ.tribes.push(tribe);
        let mut planet = Planet::flat_test();
        let mut remnants = RemnantsSystem::new();

        civ.retire_extinct_tribes(&mut planet, 3.5, &mut remnants);

        assert!(civ.tribes.is_empty(), "extinct tribe is retired");
        assert_eq!(
            remnants.ruins().len(),
            4,
            "every building leaves a ruin, not a silent deletion"
        );
        assert!(remnants
            .ruins()
            .iter()
            .all(|r| r.cause == RemnantCause::Extinct));
        assert_eq!(remnants.graves().len(), 1);
        assert!(remnants.graves()[0].count >= 1);
        assert_eq!(remnants.graves()[0].cause, RemnantCause::Extinct);
        assert!(
            !remnants.bundles().is_empty(),
            "lost homes leave belongings"
        );
    }

    #[test]
    fn interiors_have_rooms_furniture_and_real_occupants() {
        let tribe = test_tribe();
        let mut civ = CivilizationSystem::new(3);
        civ.tribes.push(tribe.clone());
        civ.sync_interiors();
        let house = civ.interior(10).expect("house interior");
        let workshop = civ.interior(11).expect("workshop interior");
        let academy = civ.interior(12).expect("academy interior");
        assert!(!house.rooms.is_empty() && !house.furniture.is_empty());
        assert!(house.rooms.iter().any(|r| r.kind == RoomKind::Sleeping));
        assert!(workshop.rooms.iter().any(|r| r.kind == RoomKind::WorkshopFloor));
        assert!(workshop
            .furniture
            .iter()
            .any(|f| f.kind == FurnitureKind::Anvil));
        assert!(academy.rooms.iter().any(|r| r.kind == RoomKind::Scriptorium));
        assert!(academy
            .furniture
            .iter()
            .any(|f| f.kind == FurnitureKind::Shelf));

        let mut beings = test_beings(&tribe);
        beings.x[0] = 112.0;
        beings.y[0] = 118.0;
        beings.home_id[0] = Some(10);
        beings.inside_home[0] = true;
        beings.energy[0] = beings.max_energy[0] * 0.8;
        beings.role[0] = CitizenRole::Forager;

        beings.x[1] = 126.0;
        beings.y[1] = 118.0;
        beings.work_id[1] = Some(11);
        beings.work_x[1] = 126.0;
        beings.work_y[1] = 118.0;
        beings.has_work_target[1] = true;
        beings.working[1] = true;
        beings.role[1] = CitizenRole::Builder;

        beings.x[2] = 120.0;
        beings.y[2] = 126.0;
        beings.school_building_id[2] = Some(12);
        beings.studying_at_school[2] = true;
        beings.role[2] = CitizenRole::Scholar;

        let home_people = civ.interior_occupants(10, &beings);
        assert!(home_people.iter().any(|o| o.being_id == beings.ids[0]));
        assert!(home_people
            .iter()
            .all(|o| matches!(o.activity, IndoorActivity::Resting | IndoorActivity::Sleeping)));

        let workers = civ.interior_occupants(11, &beings);
        let worker = workers
            .iter()
            .find(|o| o.being_id == beings.ids[1])
            .expect("workshop worker should be inside");
        assert_eq!(worker.activity, IndoorActivity::Crafting);
        assert_eq!(worker.room_kind, RoomKind::WorkshopFloor);
        assert!(!worker.covert);

        let students = civ.interior_occupants(12, &beings);
        let student = students
            .iter()
            .find(|o| o.being_id == beings.ids[2])
            .expect("academy student should be inside");
        assert_eq!(student.activity, IndoorActivity::Studying);
        assert!(matches!(
            student.room_kind,
            RoomKind::Classroom | RoomKind::Scriptorium | RoomKind::Study
        ));

        // A travelling agent is not inside the house yet. Once it reaches the
        // target and observes, the same agent appears as a covert occupant.
        use crate::sim::espionage::{MissionKind, SpyAgent, SpyState};
        civ.espionage.agents.push(SpyAgent {
            id: 1,
            being_id: 999,
            name: "Vale".to_string(),
            origin_tribe: 2,
            target_tribe: 1,
            target_building_id: 10,
            state: SpyState::Traveling,
            mission: MissionKind::Observe,
            skill: 0.80,
            cover: 0.70,
            suspicion: 0.0,
            exposure: 0.0,
            days_active: 1.0,
            action_cooldown: 0.0,
            x: 112.0,
            y: 118.0,
            stolen_discoveries: 0,
            books_stolen: 0,
            intel_reports: 0,
            extraction_attempts: 0,
            last_note: String::new(),
        });
        let travelling = civ.interior_occupants(10, &beings);
        assert!(
            !travelling.iter().any(|o| o.being_id == 999),
            "a travelling spy must stay outside the interior"
        );

        civ.espionage.agents[0].state = SpyState::Observing;
        let observing = civ.interior_occupants(10, &beings);
        let spy = observing
            .iter()
            .find(|o| o.being_id == 999)
            .expect("an observing spy must be inside the target");
        assert!(spy.covert);
        assert_eq!(spy.activity, IndoorActivity::Observing);
    }

    #[test]
    fn public_life_events_occur_and_raise_affection() {
        let tribe = test_tribe();
        let mut civ = CivilizationSystem::new(17);
        civ.tribes.push(tribe.clone());
        let mut beings = test_beings(&tribe);
        for i in 0..beings.len() {
            beings.affection[i] = 0.20;
            beings.civic_trust[i] = 0.30;
        }
        let before_affection: f32 = beings.affection.iter().sum();
        let before_trust: f32 = beings.civic_trust.iter().sum();
        civ.event_cooldown_days = 0.0;
        let mut logs = Vec::new();
        civ.step_public_life(&mut beings, 1.0, 2.0, &mut logs);
        assert!(
            !civ.public_events.is_empty(),
            "a settled tribe with a market should hold a public event"
        );
        let event = &civ.public_events[0];
        assert!(event.attendees >= 4);
        assert!(event.joy > 0.0);
        assert!(!civ.event_log.is_empty());
        assert!(!logs.is_empty());
        let after_affection: f32 = beings.affection.iter().sum();
        let after_trust: f32 = beings.civic_trust.iter().sum();
        assert!(
            after_affection > before_affection + 0.01,
            "public life must raise real affection"
        );
        assert!(
            after_trust > before_trust + 0.01,
            "public life must raise civic trust"
        );

        // A recorded birth becomes a visible welcoming event and boosts the
        // parent's affection even though no new event cooldown has elapsed.
        let parent_id = beings.ids[0];
        let parent_affection = beings.affection[0];
        beings.recent_births.push_back(BirthRecord {
            child_name: "Nora".to_string(),
            parent_id,
            parent_name: beings.names[0].clone(),
            second_parent_id: None,
            second_parent_name: None,
            tribe_id: Some(tribe.id),
            home_id: Some(10),
            x: 112.0,
            y: 118.0,
            year: 2.1,
            at_home: true,
        });
        let prev_events = civ.public_events.len();
        civ.step_public_life(&mut beings, 0.2, 2.1, &mut logs);
        assert!(
            civ.public_events
                .iter()
                .any(|e| e.kind == PublicEventKind::Birth)
        );
        assert!(civ.public_events.len() >= prev_events);
        assert!(beings.affection[0] > parent_affection);
    }

    #[test]
    fn interiors_are_rebuilt_when_a_building_kind_changes() {
        let mut tribe = test_tribe();
        let mut civ = CivilizationSystem::new(4);
        civ.tribes.push(tribe.clone());
        civ.sync_interiors();
        assert!(civ
            .interior(10)
            .expect("house")
            .rooms
            .iter()
            .any(|r| r.kind == RoomKind::Kitchen));
        // Simulate a Hut -> House upgrade in place.
        tribe.buildings[0].kind = BuildingKind::Estate;
        civ.tribes[0] = tribe;
        civ.sync_interiors();
        let rebuilt = civ.interior(10).expect("estate");
        assert_eq!(rebuilt.kind, BuildingKind::Estate);
        assert!(rebuilt.rooms.iter().any(|r| r.kind == RoomKind::Study));
    }

    #[test]
    fn era_transition_requires_complete_discovery_chain() {
        // A stray high-tech bit (from a book, a teacher or a sandbox cheat)
        // cannot jump the era while the supporting chain is missing.
        let fragment = (Discovery::Rocketry as u16)
            | (Discovery::Engineering as u16)
            | (Discovery::Computing as u16)
            | (Discovery::Chemistry as u16);
        assert_eq!(
            TechEra::from_discoveries(fragment),
            TechEra::StoneAndFire,
            "high-tier bits without their lower prerequisites must not form an era"
        );
        assert_eq!(
            TechEra::from_discoveries(Discovery::Writing as u16),
            TechEra::StoneAndFire,
            "Writing without Agriculture is not a writing era"
        );

        let full = Discovery::ALL
            .iter()
            .fold(0u16, |mask, d| mask | (*d as u16));
        assert_eq!(TechEra::from_discoveries(full), TechEra::Aerospace);
        let no_rocketry = full & !(Discovery::Rocketry as u16);
        assert_eq!(TechEra::from_discoveries(no_rocketry), TechEra::Computing);
    }

    #[test]
    fn building_stats_come_from_the_content_pack() {
        let content = defs::content();
        for kind in [
            BuildingKind::Hearth,
            BuildingKind::Hut,
            BuildingKind::House,
            BuildingKind::Estate,
            BuildingKind::FarmPlot,
            BuildingKind::Clinic,
            BuildingKind::Academy,
            BuildingKind::Workshop,
            BuildingKind::Lab,
            BuildingKind::Market,
            BuildingKind::Launchpad,
        ] {
            let def = content.buildings.get(kind.key()).expect("building entry");
            assert_eq!(kind.material_cost(), def.cost);
            assert_eq!(kind.build_days(), def.build_days);
            assert_eq!(kind.footprint_tiles(), def.footprint);
            assert_eq!(kind.home_capacity(), def.home_capacity as usize);
            assert_eq!(kind.workplace_capacity(), def.workplace_capacity as usize);
        }
        assert_eq!(BuildingKind::Hut.upgrade_cost(BuildingKind::House), Some(10.0));
        assert_eq!(BuildingKind::Hut.upgrade_cost(BuildingKind::Estate), None);
    }

    #[test]
    fn construction_choice_scores_need_value_and_cost() {
        // A hospital that many people need beats a prestigious project that
        // costs four times as much and satisfies almost no current need.
        let clinic = build_utility(0.85, 1.10, 20.0);
        let launchpad = build_utility(0.10, 0.90, 80.0);
        assert!(clinic > launchpad);

        // The same need and cost, but a people that has learned to value
        // learning more, chooses the school.
        let school_low = build_utility(0.50, 0.55, 24.0);
        let school_high = build_utility(0.50, 1.15, 24.0);
        assert!(school_high > school_low);

        // Cost is a real brake, never a free build.
        assert!(build_utility(0.50, 1.15, 24.0) > build_utility(0.50, 1.15, 40.0));
    }

    #[test]
    fn election_votes_follow_learned_priorities_and_grievances() {
        let base = ElectionInputs {
            learn: 1.0,
            family: 1.0,
            wealth: 1.0,
            survive: 1.0,
            status: 1.0,
            grievance: 0.0,
            education: 0.20,
            hunger_ratio: 0.02,
            sick_ratio: 0.02,
            infected: false,
            low_energy: false,
            hidden: 4.0,
        };
        let scholar = ElectionInputs {
            learn: 2.20,
            ..base
        };
        let w = election_vote_weights(&scholar);
        assert!(w[2] > w[0] && w[2] > w[1], "learned scholar votes {w:?}");

        let sick_and_angry = ElectionInputs {
            survive: 1.60,
            grievance: 0.70,
            sick_ratio: 0.80,
            infected: true,
            ..base
        };
        let w = election_vote_weights(&sick_and_angry);
        assert!(w[1] > w[0] && w[1] > w[2], "grievance votes {w:?}");

        let hungry_family = ElectionInputs {
            family: 1.80,
            survive: 1.40,
            hunger_ratio: 0.80,
            low_energy: true,
            ..base
        };
        let w = election_vote_weights(&hungry_family);
        assert!(w[0] > w[1] && w[0] > w[2], "hungry family votes {w:?}");
    }

    fn access_entry_tile(b: &Building) -> (i32, i32) {
        let (x, y) = b.entry_point();
        (x.floor() as i32, y.floor() as i32)
    }

    /// A street with twelve houses fronting it, none of them connected yet.
    fn street_houses_world() -> (Planet, Tribe, Vec<(i32, i32)>) {
        let mut planet = Planet::flat_test();
        for x in 280..=340 {
            let idx = 200usize * GRID_W + Planet::wrap_x(x);
            planet.road[idx] = RoadSurface::Trail.strength();
            planet.road_surface[idx] = RoadSurface::Trail as u8;
        }
        let mut buildings = Vec::new();
        for i in 0..12u32 {
            let rect = TileRect::new(290 + i as i32 * 4, 196, 2, 2);
            let b = Building::completed(100 + i, BuildingKind::House, rect, Orientation::South);
            planet.reserve_building_site(rect, b.id);
            buildings.push(b);
        }
        let entries: Vec<(i32, i32)> = buildings.iter().map(access_entry_tile).collect();
        let mut tribe = empty_tribe_at(310.0, 199.0, 60.0);
        tribe.buildings = buildings;
        (planet, tribe, entries)
    }

    #[test]
    fn isolated_house_gets_a_connected_road() {
        let mut planet = Planet::flat_test();
        let hearth_rect = TileRect::new(300, 300, 2, 2);
        let hearth =
            Building::completed(1, BuildingKind::Hearth, hearth_rect, Orientation::South);
        planet.reserve_building_site(hearth_rect, hearth.id);
        let root = access_entry_tile(&hearth);
        planet.paint_access_road(root, (root.0, root.1 + 3), RoadSurface::Trail, false);

        let house_rect = TileRect::new(312, 300, 2, 2);
        let house = Building::completed(2, BuildingKind::House, house_rect, Orientation::South);
        planet.reserve_building_site(house_rect, house.id);
        let door = access_entry_tile(&house);
        assert!(!planet.road_near(door.0, door.1, 1), "house starts isolated");

        let mut tribe = empty_tribe_at(hearth_rect.center().0, hearth_rect.center().1, 40.0);
        tribe.buildings = vec![hearth, house];
        let mut civ = CivilizationSystem::new(11);
        civ.tribes.push(tribe);

        civ.connect_building_roads(&mut planet);

        assert!(
            planet.road_near(door.0, door.1, 1),
            "an isolated door must gain a road"
        );
        let root_idx = root.1 as usize * GRID_W + Planet::wrap_x(root.0);
        assert!(
            planet.road[root_idx] >= ROAD_TILE_MIN,
            "the connector must join the village root"
        );
    }

    #[test]
    fn access_road_path_avoids_water_and_occupied_footprints() {
        let mut planet = Planet::flat_test();
        // A lake wall between the door and a diagonal target: the straight
        // (x-first) route is blocked, so only the one-bend detour works.
        for y in 95..=105 {
            planet.biome[y as usize * GRID_W + 205] = Biome::ShallowWater;
        }
        let before = planet.road.clone();
        let report =
            planet.paint_access_road((200, 100), (210, 106), RoadSurface::Trail, false);
        assert!(report.reached, "the one-bend detour must be found");
        let mut changed = 0usize;
        for idx in 0..planet.road.len() {
            if planet.road[idx] != before[idx] {
                changed += 1;
                assert!(!planet.biome[idx].is_water(), "connector entered water");
                assert!(!planet.river[idx], "connector entered a river");
                assert_eq!(planet.building_id[idx], 0, "connector entered a footprint");
            }
        }
        assert!(changed > 0, "a valid connector must paint something");

        // Now block the only dry detour with a real building footprint.
        planet.occupy_rect(TileRect::new(205, 106, 1, 1), 77);
        let before = planet.road.clone();
        let blocked =
            planet.paint_access_road((200, 100), (210, 106), RoadSurface::Trail, false);
        assert!(!blocked.reached, "both one-bend routes are blocked");
        assert_eq!(
            planet.road, before,
            "a blocked connector must not leave a partial stub"
        );
    }

    #[test]
    fn already_connected_road_building_is_untouched() {
        let mut planet = Planet::flat_test();
        let rect = TileRect::new(400, 300, 2, 2);
        let house = Building::completed(3, BuildingKind::House, rect, Orientation::South);
        planet.reserve_building_site(rect, house.id);
        let door = access_entry_tile(&house);
        let idx = door.1 as usize * GRID_W + Planet::wrap_x(door.0);
        planet.road[idx] = RoadSurface::Trail.strength();
        planet.road_surface[idx] = RoadSurface::Trail as u8;

        let before_road = planet.road.clone();
        let before_surface = planet.road_surface.clone();
        let mut tribe = empty_tribe_at(rect.center().0, rect.center().1, 30.0);
        tribe.buildings = vec![house];
        let mut civ = CivilizationSystem::new(12);
        civ.tribes.push(tribe);

        civ.connect_building_roads(&mut planet);

        assert_eq!(
            planet.road, before_road,
            "an already-connected door must not be repainted"
        );
        assert_eq!(planet.road_surface, before_surface);
    }

    #[test]
    fn road_connectors_are_bounded_per_tick() {
        let (mut planet, tribe, entries) = street_houses_world();
        let mut civ = CivilizationSystem::new(13);
        civ.tribes.push(tribe);

        let connected = |planet: &Planet| {
            entries
                .iter()
                .filter(|&&(x, y)| planet.road_near(x, y, 1))
                .count()
        };
        assert_eq!(connected(&planet), 0, "houses start off the street");

        civ.connect_building_roads(&mut planet);
        let after_one = connected(&planet);
        assert!(after_one > 0, "at least one door must be connected");
        assert!(
            after_one <= CivilizationSystem::ROAD_ACCESS_PER_TICK,
            "only a few connectors may be carved per tick"
        );

        for _ in 0..4 {
            civ.connect_building_roads(&mut planet);
        }
        assert_eq!(
            connected(&planet),
            entries.len(),
            "every door must eventually reach the street"
        );
    }

    #[test]
    fn road_connector_output_is_deterministic() {
        let run = || {
            let (mut planet, tribe, _) = street_houses_world();
            let mut civ = CivilizationSystem::new(21);
            civ.tribes.push(tribe);
            for _ in 0..5 {
                civ.connect_building_roads(&mut planet);
            }
            (planet.road, planet.road_surface)
        };
        let a = run();
        let b = run();
        assert_eq!(a, b, "door connector output must be deterministic");
    }
}
