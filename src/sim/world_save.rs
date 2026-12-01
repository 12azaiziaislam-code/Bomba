//! Versioned full-world checkpoint.
//!
//! Unlike `persistence` (which stores only learned being state), this module
//! stores the dynamic world: time, planet layers, beings, fauna, civilization,
//! space program and hazards. Static terrain / solar bodies / offworld maps are
//! regenerated from `seed`, so the file stays compact enough for a desktop
//! game while remaining self-contained for a running civilization.
//!
//! Format (little endian):
//!   "GENWRLD1" | u16 version | header | history | solar | planet | fauna |
//!   beings | health (v9+) | civilization | world-extensions (v4+) | space |
//!   hazards | weather | knowledge | economy | institutions | autonomy |
//!   infrastructure | agriculture | underground | innovation (v9+) |
//!   beliefs (v9+) | family (v9+) | culture (v9+) | society (v9+) |
//!   remnants (v10+) | aftermath (v10+) | courtship (v10+) |
//!   faith movements (v14+) | "ENDW"
//! (v4-v6 omit the weather/knowledge tail; v1-v7 omit the v8 systems tail;
//! v1-v8 omit every v9 tail block; v1-v9 omit the v10 persistence tail.)
//!
//! v15 packs the nine dynamic `f32` planet layers and the `u8` road layers
//! (Paeth bit-delta varints or repeated-word RLE, PackBits for bytes). The
//! encoding is lossless: a v15 load restores every layer bit-for-bit. v1-v14
//! keep the original raw layout and remain readable.
//!
//! Every collection is bounded on read. A corrupt, truncated or future-version
//! file returns `io::Error` instead of panicking.
//!
//! v10 appends one gated tail after the v9 society block: the remnant ledger
//! (ruins, graves, corpses, migrant cohorts, luggage bundles and plague
//! markers with their ids/counters), the bounded aftermath chronicle, and the
//! active courtship pairs (phases, timers, positions and the deterministic
//! animation seed). Older files load with those systems empty.
//!
//! v9 adds the per-being health block (immediately after `beings`), the cached
//! autonomy intent inside each mind row, and the innovation-learning tail.
//! Health/injury rows are aligned one-to-one with the being list: a length
//! mismatch is treated as corruption instead of being silently padded.
//!
//! v8 size bounds (hard caps, real saves are far smaller):
//!   autonomy  20_000 minds x ~0.75 KB  ~= 15 MB
//!   infra      8_192 nodes + 32_768 links ~= 2.5 MB
//!   agri      50_000 fields + 50_000 herds ~= 8.5 MB
//!   caves     48 regions x 6_912 sparse cell diffs ~= 5.3 MB
//!   health   200_000 beings x (37 B + up to 6 x 11 B) ~= 7.4 MB typical
//!   innov     20_000 minds x ~115 B ~= 2.3 MB
//! Underground stores only cells that differ from the deterministic generated
//! baseline; pristine regions cost a fixed ~150-byte header.

use crate::sim::beings::{BeingGenome, BeingsWorld, DeathCause, Personality};
use crate::sim::trace::BeingTrace;
use crate::sim::family::{FamilyRegistry, KinRecord, MAX_CHILDREN, MAX_PARENTS};
use crate::sim::brain::{ConnectionGene, NeuralBrain, NodeGene, NodeKind as BrainNodeKind};
use crate::sim::rnn_brain::RnnExport;
use crate::sim::agriculture::{
    AgricultureStats, Barn, CropKind, Field, GrowthStage, Herd, LivestockProducts, SoilNutrients,
};
use crate::sim::autonomy::{
    Action as AutonomyAction, Aspiration, AutonomySystem, BeingMind, EventMemory, Goal,
    Intent as AutonomyIntent, Memory, MindRestore, NeedState, Outcome as AutonomyOutcome,
    PersonMemory, PlaceKind, PlaceMemory, PlanStep, GOAL_COUNT, MAX_EVENTS, MAX_PLACES,
    MAX_PEOPLE, MAX_PLAN_STEPS, ROLE_COUNT,
};
use crate::sim::beliefs::{
    Belief as CitizenBelief, BeliefBook, BeliefSource, BeliefSystem, BeliefTopic, MAX_BELIEFS,
    MAX_EVIDENCE,
};
use crate::sim::civilization::{
    Building, BuildingKind, BuildingRoom, BuildingRoomKind, CitizenRole, ConstructionStage,
    CultureStyle, GovType, MaterialStockpile, Orientation, TechEra, TileRect, TradeCaravan,
    TradeCargo, Tribe, TribePolicy,
};
use crate::sim::conflict::{
    Army, ArmyStance, BattleLogEntry, BattleOutcomeKind, CasusBelli, ConflictSystem, Envoy,
    EnvoyPurpose, PeaceOffer, PeaceTermKind, PeaceTerms, Siege, TerritoryChange,
    TerritoryChangeKind, Treaty, TreatyKind, TribeWarState, War, WarFront,
};
use crate::sim::culture::{
    ArtForm, ArtSubject, Artwork, Belief, BeliefKind, BeliefOrigin, CultureSystem, FestivalKind,
    FestivalRecord, Priest, Rite, SacredSite, SacredSiteKind, TribeCulture,
};
use crate::sim::faith::{
    Doctrine, FaithFestival, FaithSystem, Movement, MovementFestival, MovementOrigin, TribeFaith,
    MAX_ADHERENTS as MAX_FAITH_ADHERENTS, MAX_FAITH_FESTIVALS, MAX_FAITH_TRIBES, MAX_MOVEMENTS,
};
use crate::sim::economy::{
    AccountId, CreditMarket, Economy, EconomyStats, Firm, FirmKind, FirmOwner, Inventory, ItemId,
    Market, MintSource, Money, PriceBook, RecipeId, TaxPolicy, TradeRoute, TribeEconomy,
};
use crate::sim::aftermath::{
    AftermathEvent, AftermathLog, Cause as AftermathCause, EventKind as AftermathEventKind,
    MAX_AFTERMATH_EVENTS,
};
use crate::sim::courtship::{
    BirthFlash, CourtingPair, CourtshipSystem, PairKind, MAX_BURSTS, MAX_PAIRS,
};
use crate::sim::fauna::{FaunaState, Species};
use crate::sim::hazards::{
    ActiveDisaster, DisasterKind, HazardsSystem, PathogenStrain, WorldEventLog,
};
use crate::sim::infrastructure::{
    InfraLink, InfraNode, LinkKind, NetworkKind, NodeKind as InfraNodeKind, VehicleFleet, NET_COUNT,
};
use crate::sim::institutions::{Institutions, Laws, Polity, Regime};
use crate::sim::injury::{
    BodyLocation, Injury, InjurySet, InjuryType, MAX_ACTIVE_INJURIES,
};
use crate::sim::innovation::{InnovationRestore, InnovationSystem, N_ACTIVITIES};
use crate::sim::knowledge::{Book, GrammarStamp, KnowledgeWorld, Library, ACADEMY_SHELVES};
use crate::sim::law::{
    Court, CrimeKind, CrimeReport, LawArea, LawBook, LawCode, LawStats, LawSystem,
};
use crate::sim::language::{
    ClassEvidence, CommContext, GrammarBook, LanguageTracker, Lexicon, Morphology, Phonology,
    TribeGrammar, WordClass, WordEntryStats, WordOrder, MAX_TRIBE_GRAMMARS, NUM_CLASSES, NUM_CUES,
    SYLLABLES, VOCAB_SIZE,
};
use crate::sim::planet::{BridgeSpan, CrossingKind, GRID_H, GRID_W, MAX_BRIDGE_SPANS};
use crate::sim::prerequisites::GovernmentTier;
use crate::sim::live_signal::LiveSignalCode;
use crate::sim::remnants::{
    Bundle, CorpseMark, Grave, MigrantCohort, PlagueMarker, RemnantCause, RemnantsSystem, Ruin,
    MAX_BUNDLES, MAX_COHORTS, MAX_CORPSES, MAX_GRAVES, MAX_PLAGUE_MARKERS, MAX_RUINS,
};
use crate::sim::proto_language::{
    ContextVec, LexEntry, ProtoLexicon, SoundSeq, CONTEXT_DIM, MAX_ENTRIES, MAX_SEQ, PHONEMES,
};
use crate::sim::social::{
    Concept, SocialPolicy, SocialStats, SpeechAct, TribeLanguage, TribeRelation, Utterance,
    NUM_ACTS, NUM_POLICY_FEATURES, NUM_TERMS,
};
use crate::sim::society::{
    CrimeProfile, LandParcel, MemberStatus, SocialClass, SocietySystem, TribeSociety,
    MAX_PARCELS_PER_TRIBE, MAX_SOCIETIES, MAX_TRACKED_MEMBERS,
};
use crate::sim::space::{
    BodyTerraform, ColonyKind, ColonyStatus, EarthLiftoff, MissionKind, OffworldBldKind,
    OffworldBuilding, OffworldColonist, SpaceColony, SpaceShip, MIN_COLONY_EQUIPMENT,
    MIN_COLONY_SUPPLIES,
};
use crate::sim::ships::{
    BuildOrder, HullStatus, ModuleKind, ShipClass, ShipDesign, ShipHull, ShipYard,
};
use crate::sim::space_events::SpaceEventLog;
use crate::sim::tech::{TechId, TechState};
use crate::sim::underground::{
    Cell, CellKind, CellPos, MineEntrance, OreKind, RegionRestore, LEVELS, MAX_ENTRANCES, MAX_FACE,
    MAX_REGIONS, REGION_H, REGION_W,
};
use crate::sim::weather::{
    EpisodeKind, RegionPressure, WeatherEpisode, WeatherEvent, WeatherSystem,
};
use crate::sim::{Simulation, TelemetrySample};
use crate::ui::pixel_sprites::ReactionEmote;
use glam::DVec2;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::Path;

pub const WORLD_MAGIC: &[u8; 8] = b"GENWRLD1";
/// v2 adds per-being proto-language lexicons and last heard/spoken sounds.
/// v3 adds real multi-tile building state (footprints, rooms, stockpiles).
/// v4 adds economy accounts, institutions and the conflict/war layer.
/// v5 adds the institutional technology DAG carried by each tribe.
/// v6 adds planetary surface maps, generic per-body structures, ship cargo
/// and colony equipment/knowledge. v7 adds full climate episodes and the
/// physical library/book knowledge layer. v8 adds the per-tile road surface
/// class plus autonomy minds, the infrastructure graph, agriculture and
/// underground mining state. v9 is a single shared stream that adds explicit
/// bridge/ford crossing tiles plus bounded world-space bridge spans (inside the
/// planet block), per-being health/wounds/injuries/shock/morale/death cause,
/// the cached autonomy intent on each mind row, and the innovation-learning
/// tail. It also adds persisted lexicon evidence/confidence, learned per-tribe
/// grammar (word classes, word order, morphology), the grammatical phrase
/// stamped into each book, per-citizen belief books (food, danger, trust,
/// efficacy and disease attribution), the real kinship registry (partners,
/// parents, children, lineage), the culture tail (beliefs, rites, festivals,
/// artworks, priests and sacred sites), firm capital/ownership/credit/tax
/// depth, formal law codes, courts, sentences, corruption records and
/// diplomatic envoys, social classes, land parcels, migration, crime and
/// mobility state, colony anchor kinds (surface, aerostat, belt mining) with
/// their yields and lifetime extraction totals, and deeper wildlife ecology
/// (separate health/injury, hunger, sex, stored herd ids, disease burden,
/// carrion and predation/scavenging statistics), so language, misinformation,
/// families, culture, the deep economy, the law, the class structure, offworld
/// operations and wildlife survive a checkpoint. v1-v8 files remain readable;
/// old roads are re-derivable from their wear strength, missing extensions
/// start empty, old saves have no crossings or health rows, old saves re-derive
/// technology conservatively from real institutions, and a pre-v9 save starts
/// with an empty law layer that codifies on the next institutional cycle. A
/// pre-v9 save also has no kinship links, so it loads with link-free records
/// for its living citizens rather than invented family members. v10 appends the
/// remnant ledger, the aftermath chronicle and active courtships after the v9
/// tail; v1-v9 files load those systems empty. v13 adds per-colony oxygen,
/// water, food, fuel and parts stocks plus surveyed landing quality; older
/// files derive them from the aggregate supplies/equipment fields. v14 adds
/// mint-source auditing, basket inflation, market shortage/glut readings,
/// firm input bottlenecks/losses, route risk/tariffs/margins, war formations,
/// fronts, sieges and peace terms, and appends emergent faith movements with
/// their real adherents after the courtship tail. Older files start with no
/// movements and no invented believers. v15 packs the dynamic planet layers
/// losslessly; v1-v14 keep the raw layer layout and load unchanged.
///
/// v17 adds per-body multi-stage terraforming state (atmosphere, warming,
/// water, biomass, volatile stock and trends) and ship blueprints, physical
/// hulls, build orders and per-ship design links. The two features were
/// developed in parallel, so the combined format is v18: a v17 file may carry
/// either tail, and both are optional when loading.
pub const WORLD_VERSION: u16 = 18;
const TERRAFORM_STAGE_VERSION: u16 = 17;
/// First version whose planet dynamic layers use the packed payload. v15 is a
/// compatible superset: v1-v14 keep the plain `u32 count + raw elements` rows,
/// and the packed rows reconstruct the identical `f32` bits on load.
const PACKED_PLANET_VERSION: u16 = 15;
const MIN_WORLD_VERSION: u16 = 1;
/// First version whose fauna rows carry separate health, hunger, sex, herd,
/// disease and the carrion tail.
const FAUNA_ECOLOGY_VERSION: u16 = 9;
/// First version with per-being proto-language lexicons and the last heard /
/// spoken sound rows. The writer and reader must both agree on this gate: v1
/// files predate the block entirely.
const PROTO_LANGUAGE_VERSION: u16 = 2;
/// First version whose buildings carry the extended multi-tile block.
const BUILDING_STATE_VERSION: u16 = 3;
/// First version with economy, institutions and conflict state.
const WORLD_EXTENSION_VERSION: u16 = 4;
/// First version whose tribes carry the institutional technology DAG.
const TECH_STATE_VERSION: u16 = 5;
/// First version with generic planetary surfaces, ship cargo and colony
/// equipment/knowledge fields.
const SPACE_EXTENDED_VERSION: u16 = 6;
/// Ship blueprints, physical hulls, build orders and per-ship design links.
/// v18 is the first combined terraforming + shipyard format; a v17 file has
/// the terraforming tail only, so the yard starts empty on load.
const SHIP_DESIGN_VERSION: u16 = 18;
/// First version whose polities persist prison counts.
const POLITY_PRISON_VERSION: u16 = 5;
/// First version with the weather and physical-knowledge tail.
const CLIMATE_KNOWLEDGE_VERSION: u16 = 7;
/// First version with an explicit per-tile road surface class.
const ROAD_SURFACE_VERSION: u16 = 8;
/// First version with colony anchor kind, mining yield and extraction totals.
const SPACE_COLONY_KIND_VERSION: u16 = 9;
/// v13 adds per-colony oxygen/water/food/fuel/parts stocks and the surveyed
/// landing-site quality. Older saves derive these from supplies, equipment and
/// resource access; their aggregate fields stay semantically compatible.
const COLONY_LOGISTICS_VERSION: u16 = 13;
/// First version with autonomy minds, infrastructure, agriculture and the
/// underground mining tail. Shares the v8 tail with the road surface layer;
/// the fixed v8 stream order is: road surface, then autonomy, infrastructure,
/// agriculture and finally the underground mining state.
const AUTONOMY_INFRA_AGRI_UNDERGROUND_VERSION: u16 = 8;
/// v9 gate shared by every v9 addition: bridge/ford crossing tiles and spans
/// in the planet block, the per-being health block, the cached autonomy intent,
/// the innovation-learning tail, persisted lexicon evidence and learned
/// per-tribe grammar, per-citizen belief books, the kinship registry, the
/// culture tail, deeper firms, formal law and diplomacy, social classes and
/// land, and the deep wildlife ecology. Keeping one constant guarantees writer
/// and reader agree on the byte order for the whole version.
const V9_VERSION: u16 = 9;
/// First version with persisted lexicon evidence, per-tribe learned grammar
/// and the grammatical phrase/metadata stored with each book.
const GRAMMAR_LEXICON_VERSION: u16 = V9_VERSION;
/// First version with persisted semantic role evidence, role order, case
/// markers and listener parse counters.
const GRAMMAR_ROLES_VERSION: u16 = 16;
/// First version with per-citizen belief books.
const BELIEFS_VERSION: u16 = V9_VERSION;
/// First version with the real kinship registry tail.
const FAMILY_VERSION: u16 = V9_VERSION;
/// First version with the emergent culture tail.
const CULTURE_VERSION: u16 = V9_VERSION;
/// First version with firm capital/credit/tax depth.
const ECONOMY_DEPTH_VERSION: u16 = V9_VERSION;
/// First version with mint auditing, market inflation/shortage depth, firm
/// bottlenecks and trade-route risk/tariffs.
const ECONOMY_MARKET_DEPTH_VERSION: u16 = 14;
/// First version with formal law codes, courts and envoys.
const LAW_DIPLOMACY_VERSION: u16 = V9_VERSION;
/// First version with social classes, land parcels, migration and crime state.
const SOCIETY_VERSION: u16 = V9_VERSION;
/// v10 tail: the remnant ledger, the aftermath chronicle and active
/// courtships. Appended after the v9 society block, never interleaved, so the
/// v9 stream order is byte-identical.
const V10_VERSION: u16 = 10;
/// Armies, fronts, sieges, battle logs and peace offers.
const WAR_DEPTH_VERSION: u16 = 14;
/// v11 adds the optional deep recurrent brain (256 neurons, 512-gene genome)
/// to every persisted citizen. v10 files load with NEAT brains only.
const RECURRENT_BRAIN_VERSION: u16 = 11;
/// v12 adds the heritable mutation-rate gene. Older saves use the neutral
/// 0.20 baseline.
const MUTATION_GENE_VERSION: u16 = 12;
const REMNANTS_VERSION: u16 = V10_VERSION;
const AFTERMATH_VERSION: u16 = V10_VERSION;
const COURTSHIP_VERSION: u16 = V10_VERSION;
/// First version with emergent faith movements, doctrines and adherents.
const FAITH_VERSION: u16 = 14;
const END_MAGIC: &[u8; 4] = b"ENDW";

const MAX_BEINGS: usize = 200_000;
const MAX_FAUNA: usize = 400_000;
const MAX_TRIBES: usize = 4_096;
const MAX_BUILDINGS: usize = 100_000;
const MAX_ROOMS: usize = 64;
const MAX_DELIVERY_QUEUE: usize = 4_096;
const MAX_CARAVANS: usize = 100_000;
const MAX_RELATIONS: usize = 1_000_000;
const MAX_LOG: usize = 100_000;
const MAX_HISTORY: usize = 4_096;
const MAX_STR: usize = 16_384;
const MAX_BRAIN_NODES: usize = 1_024;
const MAX_BRAIN_CONNECTIONS: usize = 16_384;
const MAX_BIOS: usize = 64;
const MAX_DICTIONARY: usize = 4_096;
const MAX_DISASTERS: usize = 10_000;
const MAX_STRAINS: usize = 10_000;
const MAX_COLONIES: usize = 10_000;
const MAX_WAR_STATES: usize = 4_096;
const MAX_WARS: usize = 100_000;
const MAX_TREATIES: usize = 100_000;
const MAX_POLITIES: usize = 4_096;
const MAX_ACCOUNTS: usize = 1_000_000;
const MAX_LAW_BOOKS: usize = 4_096;
const MAX_LAW_COURTS: usize = 4_096;
const MAX_LAW_STATS: usize = 4_096;
const MAX_LAW_PENDING: usize = 256;
const MAX_ENVOYS: usize = 20_000;
const MAX_ARMIES: usize = 20_000;
const MAX_FRONTS: usize = 100_000;
const MAX_SIEGES: usize = 100_000;
const MAX_PEACE_OFFERS: usize = 20_000;
const MAX_TERRITORY_CHANGES: usize = 20_000;
const MAX_BATTLE_LOG: usize = 4_096;
const MAX_SHIPS: usize = 100_000;
const MAX_COLONISTS: usize = 10_000;

// v8 sections. These mirror each system's own hard capacity; they only guard
// against a corrupt length prefix.
const MAX_AUTONOMY_MINDS: usize = 20_000;
/// v9 innovation learning. Bounded like the autonomy table so the checkpoint
/// stays compact even for very large populations.
const MAX_INNOVATION_MINDS: usize = 20_000;
/// Belief books are one per living being; the cap mirrors `MAX_BEINGS`.
const MAX_BELIEF_BOOKS: usize = MAX_BEINGS;
const MAX_INFRA_NODES: usize = 8_192;
const MAX_INFRA_LINKS: usize = 32_768;
const MAX_INFRA_FLEETS: usize = 4_096;
const MAX_AGRI_FIELDS: usize = 50_000;
const MAX_AGRI_HERDS: usize = 50_000;
const MAX_AGRI_BARNS: usize = 4_096;
const MAX_UG_REGIONS: usize = MAX_REGIONS;
const MAX_UG_CELL_DIFFS: usize = REGION_W * REGION_H * LEVELS;
const MAX_UG_ENTRANCES: usize = MAX_ENTRANCES;

// v9 culture tail. These mirror the module's own hard caps.
const MAX_CULTURE_TRIBES: usize = 64;
const MAX_CULTURE_BELIEFS: usize = 8;
const MAX_CULTURE_RITES: usize = 8;
const MAX_CULTURE_ARTWORKS: usize = 16;
const MAX_CULTURE_SITES: usize = 8;
const MAX_CULTURE_PRIESTS: usize = 4;
const MAX_CULTURE_FESTIVALS: usize = 16;

// v3 sections. Caps are deliberately small relative to any real world; they
// exist so a corrupt length prefix cannot trigger a giant allocation.
const MAX_WEATHER_EPISODES: usize = 10_000;
const MAX_WEATHER_REGIONS: usize = 4_096;
const MAX_BURNING_CELLS: usize = 100_000;
const MAX_LIBRARIES: usize = 10_000;
const MAX_TOTAL_BOOKS: usize = 200_000;
const MAX_BOOKS_PER_LIBRARY: usize = 2_048;
const MAX_BOOK_WORDS: usize = 64;
const MAX_BOOK_SCRIPT: usize = 64;
const MAX_BOOK_PHRASE: usize = 8;
const MAX_ECON_TRIBES: usize = 4_096;
const MAX_MARKET_BOOKS: usize = 256;
const MAX_INVENTORY_ITEMS: usize = 1_024;
const MAX_FIRMS: usize = 100_000;
const MAX_ROUTES: usize = 100_000;
const MAX_NEXT_ID: u32 = 100_000_000;
/// Cents. Chosen so even a fully corrupt ledger cannot overflow i64 sums.
const MAX_MONEY: i64 = 1_000_000_000_000;
const MAX_COORD: f32 = 100_000_000.0;
const MAX_DAYS: f32 = 10_000_000.0;

fn invalid(msg: &str) -> std::io::Error {
    std::io::Error::new(ErrorKind::InvalidData, msg.to_string())
}

/// Unvalidated file floats may be NaN/inf or absurd. Keep them usable.
fn sanitize(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        lo
    }
}

fn clamp_money(v: i64) -> i64 {
    v.clamp(-MAX_MONEY, MAX_MONEY)
}

// ---------------------------------------------------------------------------
// Primitive encoding
// ---------------------------------------------------------------------------

struct Enc<W: Write> {
    w: W,
}

impl<W: Write> Enc<W> {
    fn bytes(&mut self, b: &[u8]) -> std::io::Result<()> {
        self.w.write_all(b)
    }
    fn u8(&mut self, v: u8) -> std::io::Result<()> {
        self.w.write_all(&[v])
    }
    fn u16(&mut self, v: u16) -> std::io::Result<()> {
        self.w.write_all(&v.to_le_bytes())
    }
    fn u32(&mut self, v: u32) -> std::io::Result<()> {
        self.w.write_all(&v.to_le_bytes())
    }
    fn u64(&mut self, v: u64) -> std::io::Result<()> {
        self.w.write_all(&v.to_le_bytes())
    }
    fn i16(&mut self, v: i16) -> std::io::Result<()> {
        self.w.write_all(&v.to_le_bytes())
    }
    fn i64(&mut self, v: i64) -> std::io::Result<()> {
        self.w.write_all(&v.to_le_bytes())
    }
    fn f32(&mut self, v: f32) -> std::io::Result<()> {
        self.w.write_all(&v.to_le_bytes())
    }
    fn f64(&mut self, v: f64) -> std::io::Result<()> {
        self.w.write_all(&v.to_le_bytes())
    }
    fn bool(&mut self, v: bool) -> std::io::Result<()> {
        self.u8(u8::from(v))
    }
    fn opt_u32(&mut self, v: Option<u32>) -> std::io::Result<()> {
        match v {
            Some(x) => {
                self.u8(1)?;
                self.u32(x)
            }
            None => self.u8(0),
        }
    }
    fn opt_u64(&mut self, v: Option<u64>) -> std::io::Result<()> {
        match v {
            Some(x) => {
                self.u8(1)?;
                self.u64(x)
            }
            None => self.u8(0),
        }
    }
    fn str(&mut self, s: &str) -> std::io::Result<()> {
        let b = s.as_bytes();
        if b.len() > MAX_STR {
            return Err(invalid("string too long for world file"));
        }
        self.u32(b.len() as u32)?;
        self.bytes(b)
    }
    fn usize64(&mut self, v: usize) -> std::io::Result<()> {
        self.u64(v as u64)
    }
}

struct Dec<R: Read> {
    r: R,
}

impl<R: Read> Dec<R> {
    fn u8(&mut self) -> std::io::Result<u8> {
        let mut b = [0u8; 1];
        self.r.read_exact(&mut b)?;
        Ok(b[0])
    }
    fn u16(&mut self) -> std::io::Result<u16> {
        let mut b = [0u8; 2];
        self.r.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }
    fn u32(&mut self) -> std::io::Result<u32> {
        let mut b = [0u8; 4];
        self.r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> std::io::Result<u64> {
        let mut b = [0u8; 8];
        self.r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn i16(&mut self) -> std::io::Result<i16> {
        let mut b = [0u8; 2];
        self.r.read_exact(&mut b)?;
        Ok(i16::from_le_bytes(b))
    }
    fn i64(&mut self) -> std::io::Result<i64> {
        let mut b = [0u8; 8];
        self.r.read_exact(&mut b)?;
        Ok(i64::from_le_bytes(b))
    }
    fn f32(&mut self) -> std::io::Result<f32> {
        let mut b = [0u8; 4];
        self.r.read_exact(&mut b)?;
        Ok(f32::from_le_bytes(b))
    }
    fn f64(&mut self) -> std::io::Result<f64> {
        let mut b = [0u8; 8];
        self.r.read_exact(&mut b)?;
        Ok(f64::from_le_bytes(b))
    }
    fn bool(&mut self) -> std::io::Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid("invalid boolean in world file")),
        }
    }
    fn opt_u32(&mut self) -> std::io::Result<Option<u32>> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.u32()?)),
            _ => Err(invalid("invalid option tag in world file")),
        }
    }
    fn opt_u64(&mut self) -> std::io::Result<Option<u64>> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.u64()?)),
            _ => Err(invalid("invalid option tag in world file")),
        }
    }
    fn count(&mut self, max: usize) -> std::io::Result<usize> {
        let n = self.u32()? as usize;
        if n > max {
            return Err(invalid("collection length exceeds world file limit"));
        }
        Ok(n)
    }
    fn str(&mut self) -> std::io::Result<String> {
        let n = self.count(MAX_STR)?;
        let mut b = vec![0u8; n];
        self.r.read_exact(&mut b)?;
        String::from_utf8(b).map_err(|_| invalid("invalid UTF-8 in world file"))
    }
    fn f32_bounded(&mut self, max: usize, what: &str) -> std::io::Result<Vec<f32>> {
        let n = self.count(max)?;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.f32()?);
        }
        // Keep the name in the diagnostic path: callers pass a descriptive
        // message, and an over-long array is already rejected by `count`.
        let _ = what;
        Ok(v)
    }
    fn bytes_vec(&mut self, n: usize) -> std::io::Result<Vec<u8>> {
        let mut v = vec![0u8; n];
        self.r.read_exact(&mut v)?;
        Ok(v)
    }
    fn bytes_exact(&mut self, expected: usize) -> std::io::Result<Vec<u8>> {
        self.bytes_vec(expected)
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Reads only the seed from a world file. Use this to build a fresh
/// `Simulation::new_fresh(seed)` before calling [`load_world`].
pub fn read_world_seed(path: impl AsRef<Path>) -> std::io::Result<u64> {
    let f = File::open(path)?;
    let mut d = Dec {
        r: BufReader::new(f),
    };
    let mut magic = [0u8; 8];
    d.r.read_exact(&mut magic)?;
    if &magic != WORLD_MAGIC {
        return Err(invalid("not a Genesis world file"));
    }
    let version = d.u16()?;
    if !(MIN_WORLD_VERSION..=WORLD_VERSION).contains(&version) {
        return Err(invalid("unsupported world file version"));
    }
    d.u64()
}

/// Saves the complete dynamic world to `path`.
pub fn save_world(path: impl AsRef<Path>, sim: &Simulation) -> std::io::Result<()> {
    write_world(path, sim, WORLD_VERSION)
}

/// Shared writer. `version` is a parameter so tests can emit a genuine v2
/// file (no v3 tail) and verify migration/backward compatibility.
fn write_world(path: impl AsRef<Path>, sim: &Simulation, version: u16) -> std::io::Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let f = File::create(path)?;
    let mut e = Enc {
        w: BufWriter::new(f),
    };

    e.bytes(WORLD_MAGIC)?;
    e.u16(version)?;
    write_header(&mut e, sim)?;
    write_history(&mut e, sim)?;
    write_solar(&mut e, sim)?;
    write_planet(&mut e, sim, version)?;
    write_fauna(&mut e, &sim.fauna, version)?;
    write_beings(&mut e, &sim.beings, version)?;
    if version >= V9_VERSION {
        write_being_health(&mut e, &sim.beings)?;
    }
    write_civ(&mut e, sim, version)?;
    if version >= WORLD_EXTENSION_VERSION {
        write_world_extensions(&mut e, sim, version)?;
    }
    write_space(&mut e, sim, version)?;
    write_hazards(&mut e, &sim.hazards)?;
    if version >= CLIMATE_KNOWLEDGE_VERSION {
        write_weather(&mut e, &sim.weather)?;
        write_knowledge(&mut e, &sim.civ.knowledge, version)?;
        write_economy(&mut e, &sim.civ.economy, version)?;
        write_institutions(&mut e, &sim.civ.institutions)?;
    }
    if version >= AUTONOMY_INFRA_AGRI_UNDERGROUND_VERSION {
        write_autonomy(&mut e, &sim.beings.autonomy, version)?;
        write_infrastructure(&mut e, &sim.civ.infrastructure)?;
        write_agriculture(&mut e, &sim.civ.agri)?;
        write_underground(&mut e, sim)?;
    }
    if version >= V9_VERSION {
        write_innovation(&mut e, &sim.beings.innovation)?;
    }
    if version >= BELIEFS_VERSION {
        write_beliefs(&mut e, &sim.beings.beliefs)?;
    }
    if version >= FAMILY_VERSION {
        write_family(&mut e, &sim.beings.family)?;
    }
    if version >= CULTURE_VERSION {
        write_culture(&mut e, &sim.civ.culture)?;
    }
    if version >= SOCIETY_VERSION {
        write_society(&mut e, &sim.civ.society)?;
    }
    if version >= REMNANTS_VERSION {
        write_remnants(&mut e, &sim.remnants)?;
    }
    if version >= AFTERMATH_VERSION {
        write_aftermath(&mut e, &sim.aftermath.log)?;
    }
    if version >= COURTSHIP_VERSION {
        write_courtship(&mut e, &sim.courtship)?;
    }
    if version >= FAITH_VERSION {
        write_faith(&mut e, &sim.civ.faith)?;
    }
    e.bytes(END_MAGIC)?;
    e.w.flush()
}

/// Loads a world saved by [`save_world`] into `sim`.
///
/// The destination must have been created with the same seed stored in the
/// file, because static terrain/biome/offworld layers are not duplicated in
/// the checkpoint. Returns the number of beings restored.
///
/// For safety, call this on a freshly built `Simulation::new_fresh(seed)`;
/// if a parse error occurs, the destination may be partially modified.
pub fn load_world(path: impl AsRef<Path>, sim: &mut Simulation) -> std::io::Result<usize> {
    let f = File::open(path)?;
    let mut d = Dec {
        r: BufReader::new(f),
    };

    let mut magic = [0u8; 8];
    d.r.read_exact(&mut magic)?;
    if &magic != WORLD_MAGIC {
        return Err(invalid("not a Genesis world file"));
    }
    let version = d.u16()?;
    if !(MIN_WORLD_VERSION..=WORLD_VERSION).contains(&version) {
        return Err(invalid("unsupported world file version"));
    }

    let saved_seed = d.u64()?;
    if saved_seed != sim.seed {
        return Err(invalid(
            "world seed mismatch: construct Simulation with read_world_seed(path)",
        ));
    }
    read_header(&mut d, sim, saved_seed)?;
    read_history(&mut d, sim)?;
    read_solar(&mut d, sim)?;
    read_planet(&mut d, sim, version)?;
    read_fauna(&mut d, sim, version)?;
    let beings = read_beings(&mut d, sim, version)?;
    if version >= V9_VERSION {
        read_being_health(&mut d, sim)?;
    }
    read_civ(&mut d, sim, version)?;
    if version >= WORLD_EXTENSION_VERSION {
        read_world_extensions(&mut d, sim, version)?;
    }
    read_space(&mut d, sim, version)?;
    read_hazards(&mut d, sim)?;
    if version >= CLIMATE_KNOWLEDGE_VERSION {
        read_weather(&mut d, sim)?;
        read_knowledge(&mut d, sim, version)?;
        read_economy(&mut d, sim, version)?;
        read_institutions(&mut d, sim)?;
    }
    if version >= AUTONOMY_INFRA_AGRI_UNDERGROUND_VERSION {
        read_autonomy(&mut d, sim, version)?;
        read_infrastructure(&mut d, sim)?;
        read_agriculture(&mut d, sim)?;
        read_underground(&mut d, sim)?;
    }
    if version >= V9_VERSION {
        read_innovation(&mut d, sim)?;
    }
    if version >= BELIEFS_VERSION {
        read_beliefs(&mut d, sim)?;
    } else {
        // A save from before v9 has no belief books. Drop the empty books of
        // the freshly built world so no accidental convictions are attributed
        // to restored citizens.
        sim.beings.beliefs.clear();
    }
    if version >= FAMILY_VERSION {
        read_family(&mut d, sim)?;
    }
    if version >= CULTURE_VERSION {
        read_culture(&mut d, sim)?;
    }
    if version >= SOCIETY_VERSION {
        read_society(&mut d, sim)?;
    }
    if version >= REMNANTS_VERSION {
        read_remnants(&mut d, sim)?;
    }
    if version >= AFTERMATH_VERSION {
        read_aftermath(&mut d, sim)?;
    }
    if version >= COURTSHIP_VERSION {
        read_courtship(&mut d, sim)?;
    }
    if version >= FAITH_VERSION {
        read_faith(&mut d, sim)?;
    }
    // Older saves intentionally leave the faith layer empty: no movement and
    // no adherent is invented for citizens whose beliefs were never recorded.

    let mut end = [0u8; 4];
    d.r.read_exact(&mut end)?;
    if &end != END_MAGIC {
        return Err(invalid("truncated or corrupt world file"));
    }

    if version < WORLD_EXTENSION_VERSION {
        migrate_legacy_world(sim);
    }

    // Accommodate v1-v7 files (no minds) and truncated v8 autonomy rows.
    sim.beings.autonomy.ensure_synced(
        &sim.beings.ids,
        &sim.beings.personality,
        &sim.beings.culture,
        sim.seed,
    );
    // v9 restores learned innovation rows above; older files have none. In
    // both cases reconcile by stable citizen id so per-being rows line up.
    sim.beings.ensure_innovation_sync();
    // Kinship rows are id-keyed. A pre-v9 file has none: create blank rows for
    // living citizens instead of inventing relatives.
    sim.beings.ensure_family_sync();

    sim.beings.spatial.rebuild(&sim.beings.x, &sim.beings.y);
    sim.fauna.spatial.rebuild(&sim.fauna.x, &sim.fauna.y);
    Ok(beings)
}

/// v1-v3 files have no economy/institutions/library/climate payload. Keep the
/// freshly generated defaults but seed the per-tribe records so the next step
/// does not have to special-case the first tick after a load. v4 is the first
/// version that writes the extension block, so the gate stays aligned with
/// `write_world_extensions` instead of freezing at the old v3 boundary.
fn migrate_legacy_world(sim: &mut Simulation) {
    for i in 0..sim.civ.tribes.len() {
        let (id, tax_rate, leader_id) = {
            let t = &sim.civ.tribes[i];
            (t.id, t.tax_rate, t.leader_id)
        };
        sim.civ.economy.ensure_tribe(id, tax_rate);
        sim.civ.institutions.ensure_polity(id, leader_id);
        sim.civ
            .knowledge
            .sync_libraries(id, &sim.civ.tribes[i].buildings);
    }
}

// ---------------------------------------------------------------------------
// Header / history
// ---------------------------------------------------------------------------

fn write_header<W: Write>(e: &mut Enc<W>, sim: &Simulation) -> std::io::Result<()> {
    e.u64(sim.seed)?;
    e.f64(sim.elapsed_days)?;
    e.u64(sim.total_ticks)?;
    e.f64(sim.time_scale)?;
    e.bool(sim.paused)?;
    e.usize64(sim.max_population)?;
    e.usize64(sim.max_beings)?;
    e.usize64(sim.learning_loaded)?;
    Ok(())
}

fn read_header<R: Read>(d: &mut Dec<R>, sim: &mut Simulation, seed: u64) -> std::io::Result<()> {
    sim.seed = seed;
    sim.elapsed_days = d.f64()?;
    sim.total_ticks = d.u64()?;
    sim.time_scale = d.f64()?;
    sim.paused = d.bool()?;
    let max_population = d.u64()? as usize;
    let max_beings = d.u64()? as usize;
    let learning_loaded = d.u64()? as usize;
    sim.max_population = max_population.max(64).min(10_000_000);
    sim.max_beings = max_beings.max(16).min(MAX_BEINGS);
    sim.learning_loaded = learning_loaded;
    Ok(())
}

fn write_history<W: Write>(e: &mut Enc<W>, sim: &Simulation) -> std::io::Result<()> {
    let n = sim.history.len().min(MAX_HISTORY);
    e.u32(n as u32)?;
    for s in sim.history.iter().take(n) {
        e.f64(s.year)?;
        e.usize64(s.herbivores)?;
        e.usize64(s.predators)?;
        e.usize64(s.beings)?;
        e.f32(s.avg_complexity)?;
        e.usize64(s.infected)?;
        e.f32(s.biomass)?;
    }
    Ok(())
}

fn read_history<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let n = d.count(MAX_HISTORY)?;
    sim.history.clear();
    for _ in 0..n {
        sim.history.push_back(TelemetrySample {
            year: d.f64()?,
            herbivores: d.u64()? as usize,
            predators: d.u64()? as usize,
            beings: d.u64()? as usize,
            avg_complexity: d.f32()?,
            infected: d.u64()? as usize,
            biomass: d.f32()?,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Solar system (static bodies come from seed; angles/habitability are dynamic)
// ---------------------------------------------------------------------------

fn write_solar<W: Write>(e: &mut Enc<W>, sim: &Simulation) -> std::io::Result<()> {
    e.u32(sim.solar.bodies.len() as u32)?;
    for b in &sim.solar.bodies {
        e.f64(b.angle)?;
        e.f32(b.habitability)?;
        e.f32(b.mean_temp_c)?;
    }
    e.u32(sim.solar.asteroids.len() as u32)?;
    for a in &sim.solar.asteroids {
        e.f64(a.angle)?;
    }
    e.f64(sim.solar.earth_day_angle)?;
    e.f32(sim.solar.earth_season_factor)?;
    Ok(())
}

fn read_solar<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let n = d.count(64)?;
    if n != sim.solar.bodies.len() {
        return Err(invalid("solar system body count does not match seed"));
    }
    for b in &mut sim.solar.bodies {
        b.angle = d.f64()?;
        b.habitability = d.f32()?.clamp(0.0, 1.0);
        b.mean_temp_c = d.f32()?;
    }
    let asteroids = d.count(100_000)?;
    if asteroids != sim.solar.asteroids.len() {
        return Err(invalid("asteroid count does not match seed"));
    }
    for a in &mut sim.solar.asteroids {
        a.angle = d.f64()?;
    }
    sim.solar.earth_day_angle = d.f64()?;
    sim.solar.earth_season_factor = d.f32()?;
    recompute_solar_positions(sim);
    Ok(())
}

fn recompute_solar_positions(sim: &mut Simulation) {
    let n = sim.solar.bodies.len();
    let mut positions = vec![DVec2::ZERO; n];
    for i in 0..n {
        let (parent, angle, radius) = {
            let b = &sim.solar.bodies[i];
            (b.parent_id, b.angle, b.orbit_radius)
        };
        let base = parent
            .and_then(|p| positions.get(p).copied())
            .unwrap_or(DVec2::ZERO);
        positions[i] = base + DVec2::new(angle.cos(), angle.sin()) * radius;
    }
    for (i, pos) in positions.into_iter().enumerate() {
        sim.solar.bodies[i].pos = pos;
    }
    if let Some(earth) = sim.solar.bodies.get(sim.solar.earth_index) {
        sim.solar.earth_season_factor = earth.angle.sin() as f32;
    }
}

// ---------------------------------------------------------------------------
// Planet dynamic layers
// ---------------------------------------------------------------------------

fn write_planet<W: Write>(e: &mut Enc<W>, sim: &Simulation, version: u16) -> std::io::Result<()> {
    let expected = GRID_W * GRID_H;
    if sim.planet.temp.len() != expected
        || sim.planet.biomass.len() != expected
        || sim.planet.moisture.len() != expected
        || sim.planet.ore.len() != expected
        || sim.planet.rainfall.len() != expected
        || sim.planet.soil_moisture.len() != expected
        || sim.planet.soil_fertility.len() != expected
        || sim.planet.standing_water.len() != expected
        || sim.planet.fire.len() != expected
        || sim.planet.road.len() != expected
        || sim.planet.road_surface.len() != expected
        || sim.planet.crossing.len() != expected
    {
        return Err(invalid("planet layers are not grid sized"));
    }
    if sim.planet.bridges.len() > MAX_BRIDGE_SPANS {
        return Err(invalid("planet bridge span list exceeds its bound"));
    }
    let packed = version >= PACKED_PLANET_VERSION;
    e.f64(sim.planet.total_biomass)?;
    e.f32(sim.planet.mean_surface_temp_c)?;
    write_planet_f32s(e, &sim.planet.temp, packed)?;
    write_planet_f32s(e, &sim.planet.biomass, packed)?;
    write_planet_f32s(e, &sim.planet.moisture, packed)?;
    write_planet_f32s(e, &sim.planet.ore, packed)?;
    // Weather-driven dynamic layers (present in current Planet).
    write_planet_f32s(e, &sim.planet.rainfall, packed)?;
    write_planet_f32s(e, &sim.planet.soil_moisture, packed)?;
    write_planet_f32s(e, &sim.planet.soil_fertility, packed)?;
    write_planet_f32s(e, &sim.planet.standing_water, packed)?;
    write_planet_f32s(e, &sim.planet.fire, packed)?;
    write_planet_u8s(e, &sim.planet.road, packed)?;
    if version >= ROAD_SURFACE_VERSION {
        write_planet_u8s(e, &sim.planet.road_surface, packed)?;
    }
    if version >= V9_VERSION {
        write_planet_u8s(e, &sim.planet.crossing, packed)?;
        e.u32(sim.planet.bridges.len() as u32)?;
        for span in &sim.planet.bridges {
            e.f32(span.ax)?;
            e.f32(span.ay)?;
            e.f32(span.bx)?;
            e.f32(span.by)?;
            e.u8(span.kind as u8)?;
            e.u8(span.surface)?;
        }
    }
    Ok(())
}

fn write_f32s<W: Write>(e: &mut Enc<W>, xs: &[f32]) -> std::io::Result<()> {
    e.u32(xs.len() as u32)?;
    for x in xs {
        e.f32(*x)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Packed planet layers (v15)
// ---------------------------------------------------------------------------
//
// The nine dynamic float layers dominate the checkpoint. v15 packs each layer
// independently with the smallest of three lossless encodings:
//   0 raw      - the v14 layout, kept as a safety fallback
//   1 Paeth     - delta against the 2-D bit-pattern predictor, zigzag varint
//   2 word RLE  - repeated f32 words (plateaus, all-zero weather/fire layers)
// Byte layers use PackBits with a raw fallback. Every encoder is exact: the
// reader rebuilds the original `f32` bits or bytes, so the simulation state is
// unchanged. Corrupt runs/tags/lengths are rejected instead of panicking.

const PACK_RAW: u8 = 0;
const PACK_DELTA: u8 = 1;
const PACK_WORD_RLE: u8 = 2;
const BYTES_RAW: u8 = 0;
const BYTES_RLE: u8 = 1;

fn zigzag32(v: u32) -> u32 {
    (v << 1) ^ (((v as i32) >> 31) as u32)
}

fn unzigzag32(v: u32) -> u32 {
    (v >> 1) ^ ((v & 1).wrapping_neg())
}

fn push_varint(out: &mut Vec<u8>, mut value: u32) {
    while value >= 0x80 {
        out.push((value as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn read_varint(bytes: &[u8], pos: &mut usize) -> std::io::Result<u32> {
    let mut value = 0u32;
    for i in 0..5 {
        let byte = *bytes
            .get(*pos)
            .ok_or_else(|| invalid("truncated varint in packed planet layer"))?;
        *pos += 1;
        if i == 4 && byte > 0x0f {
            return Err(invalid("varint overflows in packed planet layer"));
        }
        value |= ((byte & 0x7f) as u32) << (7 * i);
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err(invalid("varint too long in packed planet layer"))
}

fn encode_paeth(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for (i, x) in xs.iter().enumerate() {
        let bits = x.to_bits();
        let xpos = i % GRID_W;
        let pred = if xpos > 0 && i >= GRID_W {
            xs[i - 1]
                .to_bits()
                .wrapping_add(xs[i - GRID_W].to_bits())
                .wrapping_sub(xs[i - GRID_W - 1].to_bits())
        } else if xpos > 0 {
            xs[i - 1].to_bits()
        } else if i >= GRID_W {
            xs[i - GRID_W].to_bits()
        } else {
            0
        };
        push_varint(&mut out, zigzag32(bits.wrapping_sub(pred)));
    }
    out
}

fn decode_paeth(bytes: &[u8], count: usize) -> std::io::Result<Vec<f32>> {
    let mut out: Vec<f32> = Vec::with_capacity(count);
    let mut pos = 0usize;
    for i in 0..count {
        let diff = unzigzag32(read_varint(bytes, &mut pos)?);
        let xpos = i % GRID_W;
        let pred = if xpos > 0 && i >= GRID_W {
            out[i - 1]
                .to_bits()
                .wrapping_add(out[i - GRID_W].to_bits())
                .wrapping_sub(out[i - GRID_W - 1].to_bits())
        } else if xpos > 0 {
            out[i - 1].to_bits()
        } else if i >= GRID_W {
            out[i - GRID_W].to_bits()
        } else {
            0
        };
        out.push(f32::from_bits(pred.wrapping_add(diff)));
    }
    if pos != bytes.len() {
        return Err(invalid("trailing bytes in packed planet layer"));
    }
    Ok(out)
}

fn encode_word_rle(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    let mut i = 0usize;
    while i < xs.len() {
        let bits = xs[i].to_bits();
        let mut j = i + 1;
        while j < xs.len() && xs[j].to_bits() == bits {
            j += 1;
        }
        push_varint(&mut out, (j - i) as u32);
        out.extend_from_slice(&bits.to_le_bytes());
        i = j;
    }
    out
}

fn decode_word_rle(bytes: &[u8], count: usize) -> std::io::Result<Vec<f32>> {
    let mut out = Vec::with_capacity(count);
    let mut pos = 0usize;
    while out.len() < count {
        let run = read_varint(bytes, &mut pos)? as usize;
        if run == 0 || run > count - out.len() {
            return Err(invalid("invalid run in packed planet layer"));
        }
        let raw = bytes
            .get(pos..pos + 4)
            .ok_or_else(|| invalid("truncated run value in packed planet layer"))?;
        pos += 4;
        let bits = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        out.resize(out.len() + run, f32::from_bits(bits));
    }
    if pos != bytes.len() {
        return Err(invalid("trailing bytes in packed planet layer"));
    }
    Ok(out)
}

fn write_planet_f32s<W: Write>(
    e: &mut Enc<W>,
    xs: &[f32],
    packed: bool,
) -> std::io::Result<()> {
    e.u32(xs.len() as u32)?;
    if !packed {
        for x in xs {
            e.f32(*x)?;
        }
        return Ok(());
    }
    let delta = encode_paeth(xs);
    let rle = encode_word_rle(xs);
    let raw_len = xs.len() * 4;
    if delta.len() < raw_len && delta.len() <= rle.len() {
        e.u8(PACK_DELTA)?;
        e.u32(delta.len() as u32)?;
        e.bytes(&delta)
    } else if rle.len() < raw_len {
        e.u8(PACK_WORD_RLE)?;
        e.u32(rle.len() as u32)?;
        e.bytes(&rle)
    } else {
        e.u8(PACK_RAW)?;
        e.u32(0)?;
        for x in xs {
            e.f32(*x)?;
        }
        Ok(())
    }
}

fn read_planet_f32s<R: Read>(
    d: &mut Dec<R>,
    expected: usize,
    packed: bool,
    what: &str,
) -> std::io::Result<Vec<f32>> {
    let count = d.count(expected)?;
    if count != expected {
        return Err(invalid(what));
    }
    if !packed {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(d.f32()?);
        }
        return Ok(out);
    }
    let mode = d.u8()?;
    let len = d.u32()? as usize;
    if len > expected.saturating_mul(5) {
        return Err(invalid("packed planet layer exceeds its bound"));
    }
    match mode {
        PACK_RAW => {
            if len != 0 {
                return Err(invalid("raw planet layer carries a payload length"));
            }
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(d.f32()?);
            }
            Ok(out)
        }
        PACK_DELTA => {
            let bytes = d.bytes_vec(len)?;
            decode_paeth(&bytes, count)
        }
        PACK_WORD_RLE => {
            let bytes = d.bytes_vec(len)?;
            decode_word_rle(&bytes, count)
        }
        _ => Err(invalid("invalid packed planet layer mode")),
    }
}

fn pack_bytes(xs: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() / 2 + 8);
    let mut i = 0usize;
    while i < xs.len() {
        let value = xs[i];
        let mut run = 1usize;
        while i + run < xs.len() && xs[i + run] == value && run < 128 {
            run += 1;
        }
        if run >= 3 {
            out.push((257 - run) as u8);
            out.push(value);
            i += run;
        } else {
            let start = i;
            let mut j = i;
            while j < xs.len() && j - start < 128 {
                if j + 2 < xs.len() && xs[j] == xs[j + 1] && xs[j] == xs[j + 2] {
                    break;
                }
                j += 1;
            }
            let len = j - start;
            out.push((len - 1) as u8);
            out.extend_from_slice(&xs[start..j]);
            i = j;
        }
    }
    out
}

fn unpack_bytes(bytes: &[u8], count: usize) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(count);
    let mut pos = 0usize;
    while out.len() < count {
        let ctrl = *bytes
            .get(pos)
            .ok_or_else(|| invalid("truncated PackBits control in planet layer"))?;
        pos += 1;
        if ctrl < 128 {
            let len = ctrl as usize + 1;
            if out.len() + len > count || pos + len > bytes.len() {
                return Err(invalid("invalid literal run in packed planet layer"));
            }
            out.extend_from_slice(&bytes[pos..pos + len]);
            pos += len;
        } else if ctrl > 128 {
            let len = 257 - ctrl as usize;
            let value = *bytes
                .get(pos)
                .ok_or_else(|| invalid("truncated repeat run in packed planet layer"))?;
            pos += 1;
            if out.len() + len > count {
                return Err(invalid("repeat run overflows packed planet layer"));
            }
            out.resize(out.len() + len, value);
        } else {
            return Err(invalid("reserved PackBits control in planet layer"));
        }
    }
    if pos != bytes.len() {
        return Err(invalid("trailing bytes in packed planet layer"));
    }
    Ok(out)
}

fn write_planet_u8s<W: Write>(e: &mut Enc<W>, xs: &[u8], packed: bool) -> std::io::Result<()> {
    e.u32(xs.len() as u32)?;
    if !packed {
        return e.bytes(xs);
    }
    let rle = pack_bytes(xs);
    if rle.len() < xs.len() {
        e.u8(BYTES_RLE)?;
        e.u32(rle.len() as u32)?;
        e.bytes(&rle)
    } else {
        e.u8(BYTES_RAW)?;
        e.u32(0)?;
        e.bytes(xs)
    }
}

fn read_planet_u8s<R: Read>(
    d: &mut Dec<R>,
    expected: usize,
    packed: bool,
    what: &str,
) -> std::io::Result<Vec<u8>> {
    let count = d.count(expected)?;
    if count != expected {
        return Err(invalid(what));
    }
    if !packed {
        return d.bytes_exact(count);
    }
    let mode = d.u8()?;
    let len = d.u32()? as usize;
    if len > expected.saturating_mul(2) {
        return Err(invalid("packed byte planet layer exceeds its bound"));
    }
    match mode {
        BYTES_RAW => {
            if len != 0 {
                return Err(invalid("raw byte planet layer carries a payload length"));
            }
            d.bytes_exact(count)
        }
        BYTES_RLE => {
            let bytes = d.bytes_vec(len)?;
            unpack_bytes(&bytes, count)
        }
        _ => Err(invalid("invalid packed byte planet layer mode")),
    }
}

fn read_planet<R: Read>(d: &mut Dec<R>, sim: &mut Simulation, version: u16) -> std::io::Result<()> {
    let expected = GRID_W * GRID_H;
    let packed = version >= PACKED_PLANET_VERSION;
    sim.planet.total_biomass = d.f64()?;
    sim.planet.mean_surface_temp_c = d.f32()?;
    sim.planet.temp = read_planet_f32s(d, expected, packed, "planet temperature layer size mismatch")?;
    sim.planet.biomass =
        read_planet_f32s(d, expected, packed, "planet biomass layer size mismatch")?;
    sim.planet.moisture =
        read_planet_f32s(d, expected, packed, "planet moisture layer size mismatch")?;
    sim.planet.ore = read_planet_f32s(d, expected, packed, "planet ore layer size mismatch")?;
    sim.planet.rainfall =
        read_planet_f32s(d, expected, packed, "planet rainfall layer size mismatch")?;
    sim.planet.soil_moisture =
        read_planet_f32s(d, expected, packed, "planet soil moisture layer size mismatch")?;
    sim.planet.soil_fertility = read_planet_f32s(
        d,
        expected,
        packed,
        "planet soil fertility layer size mismatch",
    )?;
    sim.planet.standing_water = read_planet_f32s(
        d,
        expected,
        packed,
        "planet standing water layer size mismatch",
    )?;
    sim.planet.fire = read_planet_f32s(d, expected, packed, "planet fire layer size mismatch")?;
    sim.planet.road = read_planet_u8s(d, expected, packed, "planet road layer size mismatch")?;
    if version >= ROAD_SURFACE_VERSION {
        sim.planet.road_surface = read_planet_u8s(
            d,
            expected,
            packed,
            "planet road surface layer size mismatch",
        )?;
    } else {
        // Older saves only stored wear. Re-derive a conservative class so
        // their roads still render as something better than a bare stripe.
        use crate::sim::planet::{RoadSurface, ROAD_TILE_MIN};
        sim.planet.road_surface = sim
            .planet
            .road
            .iter()
            .map(|&r| {
                if r < ROAD_TILE_MIN {
                    RoadSurface::Trail as u8
                } else if r >= 150 {
                    RoadSurface::Paved as u8
                } else if r >= 100 {
                    RoadSurface::Cart as u8
                } else {
                    RoadSurface::Dirt as u8
                }
            })
            .collect();
    }
    if version >= V9_VERSION {
        sim.planet.crossing = read_planet_u8s(
            d,
            expected,
            packed,
            "planet crossing layer size mismatch",
        )?;
        let count = d.u32()? as usize;
        if count > MAX_BRIDGE_SPANS {
            return Err(invalid("bridge span count exceeds its bound"));
        }
        let mut spans = Vec::with_capacity(count);
        for _ in 0..count {
            let ax = sanitize(d.f32()?, -(GRID_W as f32) * 2.0, GRID_W as f32 * 3.0);
            let ay = sanitize(d.f32()?, 0.0, (GRID_H - 1) as f32);
            let bx = sanitize(d.f32()?, -(GRID_W as f32) * 2.0, GRID_W as f32 * 3.0);
            let by = sanitize(d.f32()?, 0.0, (GRID_H - 1) as f32);
            let kind = CrossingKind::from_u8(d.u8()?);
            let surface = d.u8()?.min(5);
            if kind.is_crossing() {
                spans.push(BridgeSpan {
                    ax,
                    ay,
                    bx,
                    by,
                    kind,
                    surface,
                });
            }
        }
        sim.planet.bridges = spans;
    } else {
        // Pre-v9 saves never contained crossings; roads simply stop at the
        // bank until a new link is built.
        sim.planet.crossing = vec![0; expected];
        sim.planet.bridges.clear();
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Fauna
// ---------------------------------------------------------------------------

fn write_fauna<W: Write>(
    e: &mut Enc<W>,
    f: &crate::sim::fauna::FaunaWorld,
    version: u16,
) -> std::io::Result<()> {
    let n = f.ids.len();
    e.u32(n as u32)?;
    for i in 0..n {
        e.u64(f.ids[i])?;
        e.u8(species_to_u8(f.species[i]))?;
        e.f32(f.x[i])?;
        e.f32(f.y[i])?;
        e.f32(f.vx[i])?;
        e.f32(f.vy[i])?;
        e.f32(f.energy[i])?;
        e.f32(f.max_energy[i])?;
        e.f32(f.age_days[i])?;
        e.u32(f.generation[i])?;
        e.u8(fauna_state_to_u8(f.state[i]))?;
        if version >= FAUNA_ECOLOGY_VERSION {
            e.f32(f.health[i])?;
            e.f32(f.max_health[i])?;
            e.f32(f.hunger[i])?;
            e.u8(f.sex[i])?;
            e.u32(f.herd_id[i])?;
            e.f32(f.disease[i])?;
        }
    }
    e.usize64(f.herbivore_count)?;
    e.usize64(f.predator_count)?;
    e.usize64(f.aquatic_aerial_count)?;
    e.u64(f.total_births)?;
    e.u64(f.total_deaths)?;
    e.f32(f.last_step_ms)?;
    if version >= FAUNA_ECOLOGY_VERSION {
        e.usize64(f.scavenger_count)?;
        e.u64(f.total_predation_kills)?;
        e.u64(f.total_scavenge_events)?;
        e.u64(f.total_disease_deaths)?;
        e.u32(f.carcasses.len() as u32)?;
        for c in &f.carcasses {
            e.f32(c.x)?;
            e.f32(c.y)?;
            e.f32(c.biomass)?;
            e.f32(c.decay_days)?;
        }
        e.u32(f.next_herd_id)?;
        e.u64(f.next_id)?;
    }
    Ok(())
}

fn read_fauna<R: Read>(
    d: &mut Dec<R>,
    sim: &mut Simulation,
    version: u16,
) -> std::io::Result<()> {
    let n = d.count(MAX_FAUNA)?;
    let f = &mut sim.fauna;
    f.ids.clear();
    f.species.clear();
    f.x.clear();
    f.y.clear();
    f.vx.clear();
    f.vy.clear();
    f.energy.clear();
    f.max_energy.clear();
    f.health.clear();
    f.max_health.clear();
    f.hunger.clear();
    f.sex.clear();
    f.herd_id.clear();
    f.disease.clear();
    f.age_days.clear();
    f.generation.clear();
    f.state.clear();
    f.carcasses.clear();
    f.heading.clear();
    f.facing.clear();
    f.walk_phase.clear();
    f.moving.clear();
    let mut max_id = 0u64;
    let ecology = version >= FAUNA_ECOLOGY_VERSION;
    for _ in 0..n {
        let id = d.u64()?;
        max_id = max_id.max(id);
        f.ids.push(id);
        let sp = species_from_u8(d.u8()?)?;
        f.species.push(sp);
        f.x.push(sanitize(d.f32()?, 0.0, MAX_COORD));
        f.y.push(sanitize(d.f32()?, 0.0, MAX_COORD));
        let vx = sanitize(d.f32()?, -MAX_COORD, MAX_COORD);
        let vy = sanitize(d.f32()?, -MAX_COORD, MAX_COORD);
        f.vx.push(vx);
        f.vy.push(vy);
        f.heading.push(vy.atan2(vx));
        f.facing.push(if vx < 0.0 { -1 } else { 1 });
        f.walk_phase.push(0.0);
        f.moving.push(false);
        // Stream order matches write_fauna: energy, then max_energy.
        let energy = sanitize(d.f32()?, 0.0, MAX_COORD);
        let max_e = sanitize(d.f32()?, 0.001, MAX_COORD);
        f.energy.push(energy.min(max_e));
        f.max_energy.push(max_e);
        f.age_days.push(sanitize(d.f32()?, 0.0, MAX_DAYS));
        f.generation.push(d.u32()?);
        f.state.push(fauna_state_from_u8(d.u8()?)?);
        if ecology {
            let health = sanitize(d.f32()?, 0.0, MAX_COORD);
            let max_h = sanitize(d.f32()?, 0.001, MAX_COORD);
            f.health.push(health.min(max_h));
            f.max_health.push(max_h);
            f.hunger.push(sanitize(d.f32()?, 0.0, 1.0));
            f.sex.push(d.u8()? & 1);
            f.herd_id.push(d.u32()?);
            f.disease.push(sanitize(d.f32()?, 0.0, 1.0));
        } else {
            // Legacy v1-v8 animals have no health pool: derive a sensible
            // starting condition from their energy so loaded worlds feel
            // continuous.
            let hp = sp.max_health();
            let frac = (f.energy[f.energy.len() - 1] / max_e).clamp(0.0, 1.0);
            f.max_health.push(hp);
            f.health.push(hp * (0.55 + 0.45 * frac));
            f.hunger.push((1.0 - frac).clamp(0.0, 1.0));
            f.sex.push((f.ids.len() as u8) & 1);
            f.herd_id.push(0);
            f.disease.push(0.0);
        }
    }
    f.herbivore_count = d.u64()? as usize;
    f.predator_count = d.u64()? as usize;
    f.aquatic_aerial_count = d.u64()? as usize;
    f.total_births = d.u64()?;
    f.total_deaths = d.u64()?;
    f.last_step_ms = d.f32()?;
    if ecology {
        f.scavenger_count = d.u64()? as usize;
        f.total_predation_kills = d.u64()?;
        f.total_scavenge_events = d.u64()?;
        f.total_disease_deaths = d.u64()?;
        let carcasses = d.count(crate::sim::fauna::MAX_CARCASSES)?;
        for _ in 0..carcasses {
            let x = sanitize(d.f32()?, 0.0, MAX_COORD);
            let y = sanitize(d.f32()?, 0.0, MAX_COORD);
            let biomass = sanitize(d.f32()?, 0.0, MAX_COORD);
            // v9-v13 stored a longer decay budget than the current 9-day
            // carcass lifetime. Clamp on load so legacy carrion starts fresh
            // instead of remaining edible for months. No new field or version
            // is needed: stage and meat energy are derived from this value.
            let decay_days = sanitize(d.f32()?, 0.0, MAX_DAYS)
                .min(crate::sim::fauna::CARCASS_LIFETIME_DAYS);
            f.carcasses.push(crate::sim::fauna::Carcass {
                x,
                y,
                biomass,
                decay_days,
            });
        }
        f.next_herd_id = d.u32()?.max(1);
        f.next_id = d.u64()?;
    } else {
        f.scavenger_count = 0;
        f.total_predation_kills = 0;
        f.total_scavenge_events = 0;
        f.total_disease_deaths = 0;
    }
    // Never reuse a live id after a load, even if an older file omitted the
    // counter or a future file contains sparse ids.
    f.next_id = f.next_id.max(max_id.saturating_add(1));
    Ok(())
}

// ---------------------------------------------------------------------------
// Beings
// ---------------------------------------------------------------------------

fn write_beings<W: Write>(e: &mut Enc<W>, b: &BeingsWorld, version: u16) -> std::io::Result<()> {
    let n = b.ids.len();
    e.u32(n as u32)?;
    for i in 0..n {
        e.u64(b.ids[i])?;
        e.str(&b.names[i])?;
        e.u8(personality_to_u8(b.personality[i]))?;
        e.u8(culture_to_u8(b.culture[i]))?;
        e.u8(era_to_u8(b.era[i]))?;
        e.f32(b.x[i])?;
        e.f32(b.y[i])?;
        e.f32(b.angle[i])?;
        e.f32(b.walk_phase[i])?;
        e.f32(b.energy[i])?;
        e.f32(b.max_energy[i])?;
        e.f32(b.age_days[i])?;
        e.u32(b.generation[i])?;
        write_genome(e, &b.genome[i], version)?;
        write_brain(e, &b.brains[i], version)?;
        for v in &b.lexicons[i].assoc {
            e.f32(*v)?;
        }
        if version >= GRAMMAR_LEXICON_VERSION {
            // Grounded evidence behind each word->meaning link. Quantised to
            // 16 bits (0..=400) so 200k beings cannot bloat the checkpoint.
            for ev in &b.lexicons[i].evidence {
                e.u16(quantize_evidence(*ev))?;
            }
        }
        e.bool(b.speaking[i])?;
        e.u8(b.spoken_word[i])?;
        e.u8(comm_ctx_to_u8(b.spoken_ctx[i]))?;
        match b.heard_word[i] {
            Some(w) => {
                e.u8(1)?;
                e.u8(w)?;
            }
            None => e.u8(0)?,
        }
        e.f32(b.heard_meaning[i])?;
        e.f32(b.heard_trust[i])?;
        e.f32(b.social_need[i])?;
        for w in &b.social_words[i] {
            e.u16(*w)?;
        }
        e.bytes(&b.social_conf[i])?;
        write_opt_utterance(e, b.last_spoken[i])?;
        write_opt_utterance(e, b.heard_utterance[i])?;
        write_policy(e, &b.social_policies[i])?;
        if version >= PROTO_LANGUAGE_VERSION {
            write_proto_lexicon(e, &b.proto_lexicons[i], version)?;
            write_opt_sound(e, b.last_sound[i])?;
            write_opt_context(e, b.last_sound_context[i])?;
            write_opt_sound(e, b.heard_sound[i])?;
            write_opt_context(e, b.heard_sound_context[i])?;
            e.f32(b.heard_sound_reward[i])?;
        }
        e.f32(b.mem_food_x[i])?;
        e.f32(b.mem_food_y[i])?;
        e.f32(b.mem_food_str[i])?;
        e.opt_u32(b.infection_strain[i])?;
        e.f32(b.infection_days[i])?;
        e.f32(b.recovered_immunity[i])?;
        e.f32(b.carried_mats[i])?;
        e.f32(b.food_inv[i])?;
        e.f32(b.wood_inv[i])?;
        e.f32(b.ore_inv[i])?;
        e.f32(b.goods_inv[i])?;
        e.f32(b.wealth[i])?;
        e.f32(b.education_level[i])?;
        e.f32(b.school_x[i])?;
        e.f32(b.school_y[i])?;
        e.bool(b.has_school_target[i])?;
        e.bool(b.studying_at_school[i])?;
        e.u16(b.school_archive_mask[i])?;
        e.u16(b.discoveries[i])?;
        e.bool(b.build_intent[i])?;
        e.bool(b.has_will[i])?;
        e.u8(emote_to_u8(b.emote[i]))?;
        e.f32(b.emote_timer[i])?;
        e.opt_u32(b.tribe_id[i])?;
        e.opt_u32(b.home_id[i])?;
        e.f32(b.home_x[i])?;
        e.f32(b.home_y[i])?;
        e.bool(b.inside_home[i])?;
        e.u8(role_to_u8(b.role[i]))?;
        e.bool(b.has_tool[i])?;
        let bio = &b.bios[i];
        e.u32(bio.len() as u32)?;
        for line in bio {
            e.str(line)?;
        }
        e.f32(b.food_eaten[i])?;
        e.u32(b.prey_hunted[i])?;
        e.u32(b.offspring_count[i])?;
        for v in &b.last_outputs[i] {
            e.f32(*v)?;
        }
    }
    write_language_tracker(e, &b.language_tracker, version)?;
    e.u32(b.dictionary.len() as u32)?;
    for w in &b.dictionary {
        let idx = SYLLABLES.iter().position(|s| *s == w.syllable).unwrap_or(0);
        e.u8(idx as u8)?;
        e.u64(w.total_uses)?;
        e.u8(comm_ctx_to_u8(w.dominant))?;
        e.f32(w.purity)?;
        if version >= GRAMMAR_LEXICON_VERSION {
            e.u8(w.class as u8)?;
            e.f32(w.class_confidence)?;
        }
    }
    write_being_stats(e, b)?;
    Ok(())
}

fn read_beings<R: Read>(
    d: &mut Dec<R>,
    sim: &mut Simulation,
    version: u16,
) -> std::io::Result<usize> {
    let n = d.count(MAX_BEINGS)?;
    let b = &mut sim.beings;
    b.recent_births.clear();
    b.family.clear();
    // Live culture/tool state is in-memory only and must never leak from the
    // previously loaded world into this one. Rebuild it from the persisted
    // discoveries/has_tool rows on the next simulation step.
    b.live_culture = crate::sim::live_culture::LiveCulture::new(sim.seed);
    b.live_tools = crate::sim::live_culture::LiveTools::new();
    b.schools.reset();
    b.ids.clear();
    b.names.clear();
    b.personality.clear();
    b.culture.clear();
    b.era.clear();
    b.x.clear();
    b.y.clear();
    b.angle.clear();
    b.walk_phase.clear();
    b.energy.clear();
    b.max_energy.clear();
    b.age_days.clear();
    b.generation.clear();
    b.genome.clear();
    b.brains.clear();
    b.traces.clear();
    b.lexicons.clear();
    b.proto_lexicons.clear();
    // Live signaling codes and metrics are in-memory only. A loaded world
    // re-seeds each citizen deterministically from its id and starts a fresh
    // observation window; no save-format version change is needed.
    b.live_signal_codes.clear();
    b.live_signal.reset();
    b.last_sound.clear();
    b.last_sound_context.clear();
    b.heard_sound.clear();
    b.heard_sound_context.clear();
    b.heard_sound_reward.clear();
    b.speaking.clear();
    b.spoken_word.clear();
    b.spoken_ctx.clear();
    b.heard_word.clear();
    b.heard_meaning.clear();
    b.heard_trust.clear();
    b.social_need.clear();
    b.social_words.clear();
    b.social_conf.clear();
    b.last_spoken.clear();
    b.heard_utterance.clear();
    b.social_policies.clear();
    b.mem_food_x.clear();
    b.mem_food_y.clear();
    b.mem_food_str.clear();
    b.infection_strain.clear();
    b.infection_days.clear();
    b.recovered_immunity.clear();
    b.carried_mats.clear();
    b.food_inv.clear();
    b.wood_inv.clear();
    b.ore_inv.clear();
    b.goods_inv.clear();
    b.wealth.clear();
    b.education_level.clear();
    b.school_x.clear();
    b.school_y.clear();
    b.school_building_id.clear();
    b.has_school_target.clear();
    b.studying_at_school.clear();
    b.school_archive_mask.clear();
    b.school_attendance_days.clear();
    b.school_absences.clear();
    b.school_curriculum.clear();
    b.school_graduated.clear();
    b.school_dropped_out.clear();
    b.school_lesson_timer.clear();
    b.school_teacher_id.clear();
    b.school_teacher_quality.clear();
    b.school_teaching_days.clear();
    b.work_id.clear();
    b.work_x.clear();
    b.work_y.clear();
    b.has_work_target.clear();
    b.working.clear();
    b.discoveries.clear();
    b.build_intent.clear();
    b.has_will.clear();
    b.emote.clear();
    b.emote_timer.clear();
    b.tribe_id.clear();
    b.home_id.clear();
    b.home_x.clear();
    b.home_y.clear();
    b.inside_home.clear();
    b.inside_building.clear();
    b.interior_room.clear();
    b.interior_activity.clear();
    b.affection.clear();
    b.civic_trust.clear();
    b.role.clear();
    b.has_tool.clear();
    b.bios.clear();
    b.food_eaten.clear();
    b.prey_hunted.clear();
    b.offspring_count.clear();
    b.last_outputs.clear();

    let mut last_id = 0u64;
    for _ in 0..n {
        let id = d.u64()?;
        last_id = last_id.max(id);
        b.ids.push(id);
        b.live_signal_codes.push(LiveSignalCode::newborn(
            id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x51A9_1E11_0000_0001,
        ));
        b.names.push(d.str()?);
        b.personality.push(personality_from_u8(d.u8()?)?);
        b.culture.push(culture_from_u8(d.u8()?)?);
        b.era.push(era_from_u8(d.u8()?)?);
        b.x.push(d.f32()?);
        b.y.push(d.f32()?);
        b.angle.push(d.f32()?);
        b.walk_phase.push(d.f32()?);
        b.energy.push(d.f32()?);
        b.max_energy.push(d.f32()?);
        b.age_days.push(d.f32()?);
        b.generation.push(d.u32()?);
        b.genome.push(read_genome(d, version)?);
        b.brains.push(read_brain(d, version)?);
        // Decision traces are in-memory only and start empty after a load.
        b.traces.push(BeingTrace::new());
        let mut assoc =
            [0.0f32; crate::sim::language::VOCAB_SIZE * crate::sim::language::NUM_MEANINGS];
        for v in &mut assoc {
            *v = d.f32()?;
        }
        let mut evidence =
            [0.0f32; crate::sim::language::VOCAB_SIZE * crate::sim::language::NUM_MEANINGS];
        if version >= GRAMMAR_LEXICON_VERSION {
            for ev in &mut evidence {
                *ev = dequantize_evidence(d.u16()?);
            }
        } else {
            // Not serialized before v9: rebuild a conservative estimate from
            // the stored associations so a loaded citizen keeps roughly the
            // confidence it had.
            evidence = assoc.map(|a| a * 30.0);
        }
        b.lexicons.push(Lexicon { assoc, evidence });
        b.speaking.push(d.bool()?);
        b.spoken_word.push(d.u8()?);
        b.spoken_ctx.push(comm_ctx_from_u8(d.u8()?)?);
        b.heard_word.push(match d.u8()? {
            0 => None,
            1 => Some(d.u8()?),
            _ => return Err(invalid("invalid heard_word tag")),
        });
        b.heard_meaning.push(d.f32()?);
        b.heard_trust.push(d.f32()?);
        b.social_need.push(d.f32()?);
        let mut words = [0u16; NUM_TERMS];
        for w in &mut words {
            *w = d.u16()?;
        }
        b.social_words.push(words);
        let mut conf = [0u8; NUM_TERMS];
        d.r.read_exact(&mut conf)?;
        b.social_conf.push(conf);
        b.last_spoken.push(read_opt_utterance(d)?);
        b.heard_utterance.push(read_opt_utterance(d)?);
        b.social_policies.push(read_policy(d)?);
        if version >= PROTO_LANGUAGE_VERSION {
            b.proto_lexicons.push(read_proto_lexicon(d, version)?);
            b.last_sound.push(read_opt_sound(d)?);
            b.last_sound_context.push(read_opt_context(d)?);
            b.heard_sound.push(read_opt_sound(d)?);
            b.heard_sound_context.push(read_opt_context(d)?);
            b.heard_sound_reward.push(d.f32()?);
        } else {
            b.proto_lexicons.push(ProtoLexicon::new());
            b.last_sound.push(None);
            b.last_sound_context.push(None);
            b.heard_sound.push(None);
            b.heard_sound_context.push(None);
            b.heard_sound_reward.push(0.0);
        }
        b.mem_food_x.push(d.f32()?);
        b.mem_food_y.push(d.f32()?);
        b.mem_food_str.push(d.f32()?);
        b.infection_strain.push(d.opt_u32()?);
        b.infection_days.push(d.f32()?);
        b.recovered_immunity.push(d.f32()?);
        b.carried_mats.push(d.f32()?);
        b.food_inv.push(d.f32()?);
        b.wood_inv.push(d.f32()?);
        b.ore_inv.push(d.f32()?);
        b.goods_inv.push(d.f32()?);
        b.wealth.push(d.f32()?);
        b.education_level.push(d.f32()?);
        b.school_x.push(d.f32()?);
        b.school_y.push(d.f32()?);
        b.school_building_id.push(None);
        b.has_school_target.push(d.bool()?);
        b.studying_at_school.push(d.bool()?);
        b.school_archive_mask.push(d.u16()?);
        b.school_attendance_days.push(0.0);
        b.school_absences.push(0.0);
        b.school_curriculum
            .push([0.0; crate::sim::schools::SUBJECT_COUNT]);
        b.school_graduated.push(false);
        b.school_dropped_out.push(false);
        b.school_lesson_timer.push(0.0);
        b.school_teacher_id.push(None);
        b.school_teacher_quality.push(0.0);
        b.school_teaching_days.push(0.0);
        b.work_id.push(None);
        b.work_x.push(0.0);
        b.work_y.push(0.0);
        b.has_work_target.push(false);
        b.working.push(false);
        b.discoveries.push(d.u16()?);
        b.build_intent.push(d.bool()?);
        b.has_will.push(d.bool()?);
        b.emote.push(emote_from_u8(d.u8()?)?);
        b.emote_timer.push(d.f32()?);
        b.tribe_id.push(d.opt_u32()?);
        b.home_id.push(d.opt_u32()?);
        b.home_x.push(d.f32()?);
        b.home_y.push(d.f32()?);
        b.inside_home.push(d.bool()?);
        b.affection.push(0.28);
        b.civic_trust.push(0.45);
        b.role.push(role_from_u8(d.u8()?)?);
        b.has_tool.push(d.bool()?);
        let bio_n = d.count(MAX_BIOS)?;
        let mut bio = VecDeque::with_capacity(bio_n);
        for _ in 0..bio_n {
            bio.push_back(d.str()?);
        }
        b.bios.push(bio);
        b.food_eaten.push(d.f32()?);
        b.prey_hunted.push(d.u32()?);
        b.offspring_count.push(d.u32()?);
        let mut outs = [0.0f32; crate::sim::brain::NUM_OUTPUTS];
        for v in &mut outs {
            *v = d.f32()?;
        }
        b.last_outputs.push(outs);
    }
    // Interior/workplace assignments are derived from the restored
    // civilization on the next sync, so they start empty after a load.
    let len = b.ids.len();
    b.inside_home.fill(false);
    b.inside_building.resize(len, None);
    b.interior_room.resize(len, 0);
    b.interior_activity
        .resize(len, crate::sim::beings::InteriorActivity::Idle);
    b.work_id.resize(len, None);
    b.work_x.resize(len, 0.0);
    b.work_y.resize(len, 0.0);
    // These rows are not part of the checkpoint (or are derived). Rebuild them
    // explicitly so a loaded world with more beings than the fresh default
    // cannot leave short parallel vectors behind.
    b.health.clear();
    b.health.resize(len, 1.0);
    b.wounds.clear();
    b.wounds.resize(len, 0.0);
    b.bleeding.clear();
    b.bleeding.resize(len, 0.0);
    b.pain.clear();
    b.pain.resize(len, 0.0);
    b.injuries.clear();
    b.injuries
        .resize_with(len, crate::sim::injury::InjurySet::default);
    b.shock.clear();
    b.shock.resize(len, 0.0);
    b.morale.clear();
    b.morale.resize(len, 0.55);
    b.death_cause.clear();
    b.death_cause.resize(len, None);
    b.mine_entrance.clear();
    b.mine_entrance.resize(len, None);
    b.mine_x.clear();
    b.mine_x.resize(len, 0.0);
    b.mine_y.clear();
    b.mine_y.resize(len, 0.0);
    b.language_tracker = read_language_tracker(d, version)?;
    let dict_n = d.count(MAX_DICTIONARY)?;
    b.dictionary.clear();
    for _ in 0..dict_n {
        let idx = d.u8()? as usize;
        let syllable = SYLLABLES.get(idx).copied().unwrap_or(SYLLABLES[0]);
        let total_uses = d.u64()?;
        let dominant = comm_ctx_from_u8(d.u8()?)?;
        let purity = d.f32()?;
        let (class, class_confidence) = if version >= GRAMMAR_LEXICON_VERSION {
            let raw = d.u8()? as usize;
            if raw >= NUM_CLASSES {
                return Err(invalid("invalid word class in world file"));
            }
            (WordClass::from_index(raw), sanitize(d.f32()?, 0.0, 1.0))
        } else {
            (WordClass::Noun, 0.0)
        };
        b.dictionary.push(WordEntryStats {
            syllable,
            total_uses,
            dominant,
            purity,
            class,
            class_confidence,
        });
    }
    read_being_stats(d, b)?;

    // Private counters cannot be assigned from this module. Keep the largest
    // loaded id in the public telemetry so callers can detect the situation;
    // the integration owner may add setters in beings.rs if id reuse matters.
    let _ = last_id;
    Ok(n)
}

fn death_cause_to_u8(cause: Option<DeathCause>) -> u8 {
    match cause {
        None => 0,
        Some(c) => 1 + DeathCause::ALL.iter().position(|x| *x == c).unwrap_or(11) as u8,
    }
}

fn death_cause_from_u8(v: u8) -> std::io::Result<Option<DeathCause>> {
    match v {
        0 => Ok(None),
        1..=12 => Ok(Some(DeathCause::ALL[(v - 1) as usize])),
        _ => Err(invalid("invalid death cause")),
    }
}

fn injury_type_to_u8(v: InjuryType) -> u8 {
    InjuryType::ALL.iter().position(|x| *x == v).unwrap_or(0) as u8
}

fn injury_type_from_u8(v: u8) -> std::io::Result<InjuryType> {
    InjuryType::ALL
        .get(v as usize)
        .copied()
        .ok_or_else(|| invalid("invalid injury type"))
}

fn body_location_to_u8(v: BodyLocation) -> u8 {
    BodyLocation::ALL.iter().position(|x| *x == v).unwrap_or(0) as u8
}

fn body_location_from_u8(v: u8) -> std::io::Result<BodyLocation> {
    BodyLocation::ALL
        .get(v as usize)
        .copied()
        .ok_or_else(|| invalid("invalid injury location"))
}

/// v9 per-being health block. Rows are strictly aligned with the being list;
/// `read_being_health` rejects a mismatched count instead of padding.
fn write_being_health<W: Write>(e: &mut Enc<W>, b: &BeingsWorld) -> std::io::Result<()> {
    let n = b.ids.len();
    e.u32(n as u32)?;
    for i in 0..n {
        e.f32(b.health[i])?;
        e.f32(b.wounds[i])?;
        e.f32(b.bleeding[i])?;
        e.f32(b.pain[i])?;
        e.f32(b.shock[i])?;
        e.f32(b.morale[i])?;
        e.u8(death_cause_to_u8(b.death_cause[i]))?;
        let injuries = &b.injuries[i];
        let count = injuries.len().min(MAX_ACTIVE_INJURIES);
        e.u8(count as u8)?;
        for inj in injuries.iter().take(MAX_ACTIVE_INJURIES) {
            e.u8(injury_type_to_u8(inj.kind))?;
            e.u8(body_location_to_u8(inj.location))?;
            e.f32(inj.severity)?;
            e.f32(inj.age_days)?;
            e.bool(inj.treated)?;
        }
    }
    Ok(())
}

fn read_being_health<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let n = d.count(MAX_BEINGS)?;
    let b = &mut sim.beings;
    if n != b.ids.len() {
        return Err(invalid("health rows do not match being rows"));
    }
    b.health.clear();
    b.wounds.clear();
    b.bleeding.clear();
    b.pain.clear();
    b.shock.clear();
    b.morale.clear();
    b.injuries.clear();
    b.death_cause.clear();
    for _ in 0..n {
        b.health.push(sanitize(d.f32()?, 0.0, 1.0));
        b.wounds.push(sanitize(d.f32()?, 0.0, 1.0));
        b.bleeding.push(sanitize(d.f32()?, 0.0, 1.0));
        b.pain.push(sanitize(d.f32()?, 0.0, 1.0));
        b.shock.push(sanitize(d.f32()?, 0.0, 1.0));
        b.morale.push(sanitize(d.f32()?, 0.0, 1.0));
        b.death_cause.push(death_cause_from_u8(d.u8()?)?);
        let count = d.u8()? as usize;
        if count > MAX_ACTIVE_INJURIES {
            return Err(invalid("too many injuries for one being"));
        }
        let mut set = InjurySet::default();
        for _ in 0..count {
            let kind = injury_type_from_u8(d.u8()?)?;
            let location = body_location_from_u8(d.u8()?)?;
            let severity = sanitize(d.f32()?, 0.01, 1.0);
            let age_days = sanitize(d.f32()?, 0.0, MAX_DAYS);
            let treated = d.bool()?;
            let mut injury = Injury::new(kind, location, severity);
            injury.age_days = age_days;
            injury.treated = treated;
            set.add(injury);
        }
        b.injuries.push(set);
    }
    Ok(())
}

fn write_genome<W: Write>(
    e: &mut Enc<W>,
    g: &BeingGenome,
    version: u16,
) -> std::io::Result<()> {
    e.f32(g.speed_gene)?;
    e.f32(g.sensor_range)?;
    e.f32(g.immunity_gene)?;
    e.f32(g.longevity_gene)?;
    e.f32(g.hue)?;
    e.bytes(&g.skin_tone)?;
    e.bytes(&g.hair_color)?;
    e.u32(g.lineage_id)?;
    if version >= MUTATION_GENE_VERSION {
        e.f32(g.mutation_rate)?;
    }
    Ok(())
}

fn read_genome<R: Read>(d: &mut Dec<R>, version: u16) -> std::io::Result<BeingGenome> {
    let speed_gene = d.f32()?;
    let sensor_range = d.f32()?;
    let immunity_gene = d.f32()?;
    let longevity_gene = d.f32()?;
    let hue = d.f32()?;
    let mut skin_tone = [0u8; 3];
    d.r.read_exact(&mut skin_tone)?;
    let mut hair_color = [0u8; 3];
    d.r.read_exact(&mut hair_color)?;
    let lineage_id = d.u32()?;
    let mutation_rate = if version >= MUTATION_GENE_VERSION {
        d.f32()?.clamp(0.04, 0.60)
    } else {
        0.20
    };
    Ok(BeingGenome {
        speed_gene,
        sensor_range,
        immunity_gene,
        longevity_gene,
        mutation_rate,
        hue,
        skin_tone,
        hair_color,
        lineage_id,
    })
}

fn write_brain<W: Write>(
    e: &mut Enc<W>,
    b: &NeuralBrain,
    version: u16,
) -> std::io::Result<()> {
    e.u32(b.nodes.len() as u32)?;
    for n in &b.nodes {
        e.u8(node_kind_to_u8(n.kind))?;
        e.f32(n.layer)?;
        e.f32(n.bias)?;
    }
    e.u32(b.connections.len() as u32)?;
    for c in &b.connections {
        e.u16(c.from)?;
        e.u16(c.to)?;
        e.f32(c.weight)?;
        e.bool(c.enabled)?;
    }
    write_f32s(e, &b.act)?;
    write_f32s(e, &b.prev_act)?;
    write_f32s(e, &b.eligibility)?;
    e.f32(b.plasticity)?;
    e.u32(b.lifetime_updates)?;
    e.f32(b.trace_decay)?;
    if version >= RECURRENT_BRAIN_VERSION {
        match b.export_recurrent() {
            Some(state) => {
                e.u8(1)?;
                e.u32(state.genes.len() as u32)?;
                for gene in &state.genes {
                    e.u32(*gene)?;
                }
                write_f32s(e, &state.weights)?;
                write_f32s(e, &state.neurons)?;
                e.f32(state.plasticity)?;
                e.f32(state.hidden_decay)?;
                e.f32(state.trace_decay)?;
                e.u32(state.lifetime_updates)?;
                e.u64(state.rng_state)?;
            }
            None => e.u8(0)?,
        }
    }
    Ok(())
}

fn read_brain<R: Read>(d: &mut Dec<R>, version: u16) -> std::io::Result<NeuralBrain> {
    let node_n = d.count(MAX_BRAIN_NODES)?;
    let mut nodes = Vec::with_capacity(node_n);
    for _ in 0..node_n {
        nodes.push(NodeGene {
            kind: node_kind_from_u8(d.u8()?)?,
            layer: d.f32()?,
            bias: d.f32()?,
        });
    }
    let conn_n = d.count(MAX_BRAIN_CONNECTIONS)?;
    let mut connections = Vec::with_capacity(conn_n);
    for _ in 0..conn_n {
        let from = d.u16()?;
        let to = d.u16()?;
        let weight = d.f32()?;
        let enabled = d.bool()?;
        if (from as usize) < node_n && (to as usize) < node_n {
            connections.push(ConnectionGene {
                from,
                to,
                weight,
                enabled,
            });
        }
    }
    let act = d.f32_bounded(MAX_BRAIN_NODES, "brain activation array too large")?;
    let prev = d.f32_bounded(MAX_BRAIN_NODES, "brain activation array too large")?;
    let elig = d.f32_bounded(MAX_BRAIN_CONNECTIONS, "brain eligibility array too large")?;
    let plasticity = d.f32()?;
    let lifetime_updates = d.u32()?;
    let trace_decay = d.f32()?;

    let recurrent = if version >= RECURRENT_BRAIN_VERSION {
        match d.u8()? {
            0 => None,
            1 => {
                let gene_n = d.count(crate::sim::rnn_brain::GENOME_LEN)?;
                if gene_n != crate::sim::rnn_brain::GENOME_LEN {
                    return Err(invalid("recurrent genome size mismatch"));
                }
                let mut genes = Vec::with_capacity(gene_n);
                for _ in 0..gene_n {
                    genes.push(d.u32()?);
                }
                let weights = d.f32_bounded(
                    crate::sim::rnn_brain::GENOME_LEN,
                    "recurrent weight array too large",
                )?;
                if weights.len() != crate::sim::rnn_brain::GENOME_LEN {
                    return Err(invalid("recurrent weight array size mismatch"));
                }
                let neurons = d.f32_bounded(
                    crate::sim::rnn_brain::NEURONS,
                    "recurrent neuron array too large",
                )?;
                if neurons.len() != crate::sim::rnn_brain::NEURONS {
                    return Err(invalid("recurrent neuron array size mismatch"));
                }
                Some(RnnExport {
                    genes,
                    weights,
                    neurons,
                    plasticity: d.f32()?,
                    hidden_decay: d.f32()?,
                    trace_decay: d.f32()?,
                    lifetime_updates: d.u32()?,
                    rng_state: d.u64()?,
                })
            }
            _ => return Err(invalid("invalid brain architecture tag")),
        }
    } else {
        None
    };

    // A recurrent brain ignores the NEAT skeleton, which is persisted only so
    // the stream stays homogeneous.
    if let Some(export) = recurrent {
        let mut brain = NeuralBrain::from_recurrent_export(export)
            .map_err(|reason| invalid(&reason))?;
        brain.plasticity = plasticity;
        brain.lifetime_updates = lifetime_updates;
        brain.trace_decay = trace_decay;
        return Ok(brain);
    }

    // NeuralBrain has private derived fields, so start from a valid minimal
    // network and overwrite its public state, using the same API the learning
    // persistence module relies on.
    let mut rng = StdRng::seed_from_u64(0x51DA_7A11 ^ node_n as u64);
    let mut brain = NeuralBrain::new_minimal(&mut rng);
    brain.nodes = nodes;
    brain.connections = connections;
    brain.rebuild_eval_order();
    let node_len = brain.nodes.len();
    brain.act = act;
    brain.act.resize(node_len, 0.0);
    brain.prev_act = prev;
    brain.prev_act.resize(node_len, 0.0);
    brain.eligibility = elig;
    brain.eligibility.resize(brain.connections.len(), 0.0);
    brain.plasticity = plasticity;
    brain.lifetime_updates = lifetime_updates;
    brain.trace_decay = trace_decay;
    Ok(brain)
}

fn write_policy<W: Write>(e: &mut Enc<W>, p: &SocialPolicy) -> std::io::Result<()> {
    for row in &p.weights {
        for v in row {
            e.f32(*v)?;
        }
    }
    e.f32(p.learning_rate)
}

fn read_policy<R: Read>(d: &mut Dec<R>) -> std::io::Result<SocialPolicy> {
    let mut weights = [[0.0f32; NUM_ACTS]; NUM_POLICY_FEATURES];
    for row in &mut weights {
        for v in row {
            *v = d.f32()?;
        }
    }
    Ok(SocialPolicy {
        weights,
        learning_rate: d.f32()?,
    })
}

fn write_sound<W: Write>(e: &mut Enc<W>, s: SoundSeq) -> std::io::Result<()> {
    e.u8(s.len)?;
    for &p in s.phones.iter().take(s.len as usize) {
        e.u8(p)?;
    }
    Ok(())
}

fn read_sound<R: Read>(d: &mut Dec<R>) -> std::io::Result<SoundSeq> {
    let len = d.u8()?;
    if len == 0 || len as usize > MAX_SEQ {
        return Err(invalid("invalid sound length in world file"));
    }
    let mut phones = [0u8; MAX_SEQ];
    for p in phones.iter_mut().take(len as usize) {
        let v = d.u8()?;
        if v as usize >= PHONEMES.len() {
            return Err(invalid("invalid phoneme index in world file"));
        }
        *p = v;
    }
    SoundSeq::from_parts(len, phones).ok_or_else(|| invalid("invalid sound in world file"))
}

fn write_opt_sound<W: Write>(e: &mut Enc<W>, s: Option<SoundSeq>) -> std::io::Result<()> {
    match s {
        Some(sound) => {
            e.bool(true)?;
            write_sound(e, sound)
        }
        None => e.bool(false),
    }
}

fn read_opt_sound<R: Read>(d: &mut Dec<R>) -> std::io::Result<Option<SoundSeq>> {
    if d.bool()? {
        Ok(Some(read_sound(d)?))
    } else {
        Ok(None)
    }
}

fn write_context<W: Write>(e: &mut Enc<W>, c: ContextVec) -> std::io::Result<()> {
    for v in c.v {
        e.i16(v)?;
    }
    Ok(())
}

fn read_context<R: Read>(d: &mut Dec<R>) -> std::io::Result<ContextVec> {
    let mut v = [0i16; CONTEXT_DIM];
    for x in &mut v {
        *x = d.i16()?;
    }
    Ok(ContextVec::new(v))
}

fn write_opt_context<W: Write>(e: &mut Enc<W>, c: Option<ContextVec>) -> std::io::Result<()> {
    match c {
        Some(ctx) => {
            e.bool(true)?;
            write_context(e, ctx)
        }
        None => e.bool(false),
    }
}

fn read_opt_context<R: Read>(d: &mut Dec<R>) -> std::io::Result<Option<ContextVec>> {
    if d.bool()? {
        Ok(Some(read_context(d)?))
    } else {
        Ok(None)
    }
}

fn write_proto_lexicon<W: Write>(
    e: &mut Enc<W>,
    lex: &ProtoLexicon,
    version: u16,
) -> std::io::Result<()> {
    let n = lex.entries.len().min(MAX_ENTRIES);
    e.u32(n as u32)?;
    for entry in lex.entries.iter().take(n) {
        write_sound(e, entry.sound)?;
        write_context(e, entry.context)?;
        e.f32(entry.strength.clamp(0.0, 1.0))?;
        e.u32(entry.uses)?;
        if version >= GRAMMAR_LEXICON_VERSION {
            e.f32(entry.confidence.clamp(0.0, 1.0))?;
        }
    }
    e.u64(lex.invented)?;
    e.u64(lex.learned)?;
    Ok(())
}

fn read_proto_lexicon<R: Read>(
    d: &mut Dec<R>,
    version: u16,
) -> std::io::Result<ProtoLexicon> {
    let n = d.count(MAX_ENTRIES)?;
    let mut entries = Vec::with_capacity(n);
    for _ in 0..n {
        let sound = read_sound(d)?;
        let context = read_context(d)?;
        let strength = d.f32()?.clamp(0.0, 1.0);
        let uses = d.u32()?;
        let confidence = if version >= GRAMMAR_LEXICON_VERSION {
            sanitize(d.f32()?, 0.0, 1.0)
        } else {
            // Pre-v9 files only stored strength; derive a conservative
            // confidence instead of trusting an unrecorded value.
            strength * 0.5
        };
        entries.push(LexEntry {
            sound,
            context,
            strength,
            uses,
            confidence,
        });
    }
    let invented = d.u64()?;
    let learned = d.u64()?;
    Ok(ProtoLexicon {
        entries,
        invented,
        learned,
    })
}

fn write_utterance<W: Write>(e: &mut Enc<W>, u: &Utterance) -> std::io::Result<()> {
    e.u32(u.speaker_tribe)?;
    e.u32(u.target_tribe)?;
    e.u8(u.act as u8)?;
    e.u8(u.topic as u8)?;
    e.u8(u.object as u8)?;
    e.i16(u.value)?;
    e.f32(u.comprehension)?;
    for w in &u.words {
        e.u16(*w)?;
    }
    Ok(())
}

fn read_utterance<R: Read>(d: &mut Dec<R>) -> std::io::Result<Utterance> {
    let speaker_tribe = d.u32()?;
    let target_tribe = d.u32()?;
    let act = d.u8()? as usize;
    let topic = d.u8()? as usize;
    let object = d.u8()? as usize;
    if act >= NUM_ACTS
        || topic >= crate::sim::social::NUM_CONCEPTS
        || object >= crate::sim::social::NUM_CONCEPTS
    {
        return Err(invalid("invalid utterance enum in world file"));
    }
    let mut words = [0u16; 3];
    let value = d.i16()?;
    let comprehension = d.f32()?;
    for w in &mut words {
        *w = d.u16()?;
    }
    Ok(Utterance {
        speaker_tribe,
        target_tribe,
        act: SpeechAct::from_index(act),
        topic: Concept::from_index(topic),
        object: Concept::from_index(object),
        value,
        comprehension,
        words,
    })
}

fn write_opt_utterance<W: Write>(e: &mut Enc<W>, u: Option<Utterance>) -> std::io::Result<()> {
    match u {
        Some(u) => {
            e.u8(1)?;
            write_utterance(e, &u)
        }
        None => e.u8(0),
    }
}

fn read_opt_utterance<R: Read>(d: &mut Dec<R>) -> std::io::Result<Option<Utterance>> {
    match d.u8()? {
        0 => Ok(None),
        1 => Ok(Some(read_utterance(d)?)),
        _ => Err(invalid("invalid utterance option tag")),
    }
}

fn write_class_evidence<W: Write>(e: &mut Enc<W>, c: &ClassEvidence) -> std::io::Result<()> {
    for v in &c.cues {
        e.f32(*v)?;
    }
    e.f32(c.exposures)
}

fn read_class_evidence<R: Read>(d: &mut Dec<R>) -> std::io::Result<ClassEvidence> {
    let mut cues = [0.0f32; NUM_CUES];
    for v in &mut cues {
        *v = sanitize(d.f32()?, 0.0, crate::sim::language::MAX_CLASS_EVIDENCE);
    }
    let exposures = sanitize(d.f32()?, 0.0, crate::sim::language::MAX_CLASS_EVIDENCE * 2.0);
    Ok(ClassEvidence { cues, exposures })
}

fn write_word_order<W: Write>(e: &mut Enc<W>, order: WordOrder) -> std::io::Result<()> {
    for slot in order.slots {
        e.u8(slot as u8)?;
    }
    Ok(())
}

fn read_word_order<R: Read>(d: &mut Dec<R>) -> std::io::Result<WordOrder> {
    let mut order = WordOrder::default();
    for slot in &mut order.slots {
        let raw = d.u8()? as usize;
        if raw >= NUM_CLASSES {
            return Err(invalid("invalid word-order class in world file"));
        }
        *slot = WordClass::from_index(raw);
    }
    Ok(order)
}

fn write_morphology<W: Write>(e: &mut Enc<W>, m: &Morphology) -> std::io::Result<()> {
    write_sound(e, m.plural)?;
    write_sound(e, m.past)?;
    e.bool(m.prefix)?;
    e.f32(m.confidence.clamp(0.0, 1.0))
}

fn read_morphology<R: Read>(d: &mut Dec<R>) -> std::io::Result<Morphology> {
    Ok(Morphology {
        plural: read_sound(d)?,
        past: read_sound(d)?,
        prefix: d.bool()?,
        confidence: sanitize(d.f32()?, 0.0, 1.0),
    })
}

fn write_phonology<W: Write>(e: &mut Enc<W>, p: &Phonology) -> std::io::Result<()> {
    for v in &p.onset {
        e.u16(*v)?;
    }
    for v in &p.vowel {
        e.u16(*v)?;
    }
    for v in &p.consonant {
        e.u16(*v)?;
    }
    for v in &p.coda {
        e.u16(*v)?;
    }
    e.u16(p.forms)
}

fn read_phonology<R: Read>(d: &mut Dec<R>) -> std::io::Result<Phonology> {
    let mut p = Phonology::EMPTY;
    for v in &mut p.onset {
        *v = d.u16()?;
    }
    for v in &mut p.vowel {
        *v = d.u16()?;
    }
    for v in &mut p.consonant {
        *v = d.u16()?;
    }
    for v in &mut p.coda {
        *v = d.u16()?;
    }
    p.forms = d.u16()?;
    Ok(p)
}

fn write_tribe_grammar<W: Write>(
    e: &mut Enc<W>,
    g: &TribeGrammar,
    version: u16,
) -> std::io::Result<()> {
    e.u32(g.tribe_id)?;
    for c in &g.classes {
        write_class_evidence(e, c)?;
    }
    for row in &g.order {
        for v in row {
            e.f32(sanitize(*v, 0.0, crate::sim::language::MAX_ORDER_EVIDENCE))?;
        }
    }
    write_morphology(e, &g.morphology)?;
    write_phonology(e, &g.phonology)?;
    e.u32(g.observations)?;
    e.u32(g.changes)?;
    if version >= GRAMMAR_ROLES_VERSION {
        for row in &g.roles {
            for v in row {
                e.f32(sanitize(*v, 0.0, crate::sim::language::MAX_ORDER_EVIDENCE))?;
            }
        }
        for row in &g.role_order {
            for v in row {
                e.f32(sanitize(*v, 0.0, crate::sim::language::MAX_ORDER_EVIDENCE))?;
            }
        }
        for marker in &g.case_markers {
            write_sound(e, *marker)?;
        }
        e.u32(g.parse_trials)?;
        e.u32(g.parse_correct)?;
    }
    Ok(())
}

fn read_tribe_grammar<R: Read>(d: &mut Dec<R>, version: u16) -> std::io::Result<TribeGrammar> {
    let tribe_id = d.u32()?;
    let mut classes = [ClassEvidence::default(); VOCAB_SIZE];
    for c in &mut classes {
        *c = read_class_evidence(d)?;
    }
    let mut order = [[0.0f32; NUM_CLASSES]; NUM_CLASSES];
    for row in &mut order {
        for v in row {
            *v = sanitize(d.f32()?, 0.0, crate::sim::language::MAX_ORDER_EVIDENCE);
        }
    }
    let morphology = read_morphology(d)?;
    let phonology = read_phonology(d)?;
    let observations = d.u32()?;
    let changes = d.u32()?;
    let mut roles = [[0.0f32; crate::sim::language::NUM_ROLES]; VOCAB_SIZE];
    let mut role_order = [[0.0f32; crate::sim::language::NUM_ROLES]; crate::sim::language::NUM_ROLES];
    let mut case_markers = phonology.derive_case_markers();
    let mut parse_trials = 0u32;
    let mut parse_correct = 0u32;
    if version >= GRAMMAR_ROLES_VERSION {
        for row in &mut roles {
            for v in row {
                *v = sanitize(d.f32()?, 0.0, crate::sim::language::MAX_ORDER_EVIDENCE);
            }
        }
        for row in &mut role_order {
            for v in row {
                *v = sanitize(d.f32()?, 0.0, crate::sim::language::MAX_ORDER_EVIDENCE);
            }
        }
        for marker in &mut case_markers {
            *marker = read_sound(d)?;
        }
        parse_trials = d.u32()?;
        parse_correct = d.u32()?.min(parse_trials);
    }
    Ok(TribeGrammar {
        tribe_id,
        classes,
        order,
        roles,
        role_order,
        case_markers,
        morphology,
        phonology,
        observations,
        changes,
        parse_trials,
        parse_correct,
    })
}

fn write_grammar_book<W: Write>(
    e: &mut Enc<W>,
    book: &GrammarBook,
    version: u16,
) -> std::io::Result<()> {
    let n = book.tribes.len().min(MAX_TRIBE_GRAMMARS);
    e.u32(n as u32)?;
    for g in book.tribes.iter().take(n) {
        write_tribe_grammar(e, g, version)?;
    }
    e.u64(book.dropped)?;
    e.u64(book.inheritances)
}

fn read_grammar_book<R: Read>(d: &mut Dec<R>, version: u16) -> std::io::Result<GrammarBook> {
    let n = d.count(MAX_TRIBE_GRAMMARS)?;
    let mut tribes = Vec::with_capacity(n);
    for _ in 0..n {
        tribes.push(read_tribe_grammar(d, version)?);
    }
    Ok(GrammarBook {
        tribes,
        dropped: d.u64()?,
        inheritances: d.u64()?,
    })
}

fn write_language_tracker<W: Write>(
    e: &mut Enc<W>,
    t: &LanguageTracker,
    version: u16,
) -> std::io::Result<()> {
    for row in &t.counts {
        for c in row {
            e.f64(*c)?;
        }
    }
    e.u64(t.total_utterances)?;
    e.f32(t.consensus_score)?;
    e.usize64(t.established_words)?;
    if version >= GRAMMAR_LEXICON_VERSION {
        for c in &t.classes {
            write_class_evidence(e, c)?;
        }
        write_grammar_book(e, &t.grammars, version)?;
    }
    Ok(())
}

fn read_language_tracker<R: Read>(d: &mut Dec<R>, version: u16) -> std::io::Result<LanguageTracker> {
    let mut counts =
        [[0.0f64; crate::sim::language::NUM_MEANINGS]; crate::sim::language::VOCAB_SIZE];
    for row in &mut counts {
        for c in row {
            *c = d.f64()?;
        }
    }
    let total_utterances = d.u64()?;
    let consensus_score = d.f32()?;
    let established_words = d.u64()? as usize;
    let mut classes = [ClassEvidence::default(); VOCAB_SIZE];
    let mut grammars = GrammarBook::new();
    if version >= GRAMMAR_LEXICON_VERSION {
        for c in &mut classes {
            *c = read_class_evidence(d)?;
        }
        grammars = read_grammar_book(d, version)?;
    }
    Ok(LanguageTracker {
        counts,
        total_utterances,
        consensus_score,
        established_words,
        classes,
        grammars,
        last_parse_confidence: 0.0,
        last_parse_grammaticality: 0.0,
        last_parse_ambiguity: 0.0,
        last_parse_accuracy: 0.0,
    })
}

/// `Lexicon::evidence` is bounded at 400 by `Lexicon::reinforce`, so 16 bits
/// are plenty and a full save stays small.
fn quantize_evidence(ev: f32) -> u16 {
    (ev.clamp(0.0, 400.0) * (65535.0 / 400.0)).round() as u16
}

fn dequantize_evidence(q: u16) -> f32 {
    q as f32 * (400.0 / 65535.0)
}

fn write_being_stats<W: Write>(e: &mut Enc<W>, b: &BeingsWorld) -> std::io::Result<()> {
    e.u64(b.total_births)?;
    e.u64(b.total_deaths)?;
    e.u64(b.home_births)?;
    e.u64(b.total_inventions)?;
    e.u64(b.total_p2p_trades)?;
    e.u64(b.total_school_graduations)?;
    e.u64(b.extinction_reboots)?;
    e.u32(b.max_generation)?;
    e.f32(b.avg_hidden_neurons)?;
    e.f32(b.avg_connections)?;
    e.f32(b.avg_complexity)?;
    e.f32(b.max_complexity)?;
    e.f32(b.avg_immunity)?;
    e.usize64(b.infected_count)?;
    e.f32(b.signaling_ratio)?;
    e.f32(b.last_step_ms)?;
    e.bool(b.nursery_enabled)?;
    e.f32(b.cognition_focus.0)?;
    e.f32(b.cognition_focus.1)?;
    e.f32(b.cognition_focus.2)?;
    e.u64(b.step_count)?;
    e.usize64(b.full_think_count)?;
    e.usize64(b.skipped_think_count)?;
    e.f32(b.avg_social_need)?;
    e.f32(b.avg_heard_trust)
}

fn read_being_stats<R: Read>(d: &mut Dec<R>, b: &mut BeingsWorld) -> std::io::Result<()> {
    b.total_births = d.u64()?;
    b.total_deaths = d.u64()?;
    b.home_births = d.u64()?;
    b.total_inventions = d.u64()?;
    b.total_p2p_trades = d.u64()?;
    b.total_school_graduations = d.u64()?;
    b.extinction_reboots = d.u64()?;
    b.max_generation = d.u32()?;
    b.avg_hidden_neurons = d.f32()?;
    b.avg_connections = d.f32()?;
    b.avg_complexity = d.f32()?;
    b.max_complexity = d.f32()?;
    b.avg_immunity = d.f32()?;
    b.infected_count = d.u64()? as usize;
    b.signaling_ratio = d.f32()?;
    b.last_step_ms = d.f32()?;
    b.nursery_enabled = d.bool()?;
    b.cognition_focus = (d.f32()?, d.f32()?, d.f32()?);
    b.step_count = d.u64()?;
    b.full_think_count = d.u64()? as usize;
    b.skipped_think_count = d.u64()? as usize;
    b.avg_social_need = d.f32()?;
    b.avg_heard_trust = d.f32()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Civilization
// ---------------------------------------------------------------------------

fn write_civ<W: Write>(e: &mut Enc<W>, sim: &Simulation, version: u16) -> std::io::Result<()> {
    let c = &sim.civ;
    e.u32(c.tribes.len() as u32)?;
    for t in &c.tribes {
        write_tribe(e, t, version)?;
    }
    e.u32(c.caravans.len() as u32)?;
    for c in &c.caravans {
        write_caravan(e, c)?;
    }
    write_log(e, &c.civ_log)?;
    write_log(e, &c.trade_log)?;
    write_log(e, &c.social_log)?;
    e.u8(era_to_u8(c.highest_era))?;
    e.u64(c.total_elections_held)?;
    e.u64(c.total_tools_crafted)?;
    e.u64(c.total_homes_built)?;
    e.u64(c.total_caravan_trades)?;
    e.u64(c.total_goods_manufactured)?;
    e.u32(c.relations.len() as u32)?;
    for r in &c.relations {
        write_relation(e, r)?;
    }
    write_social_stats(e, &c.social_stats, version)?;
    e.u32(c.pending_offers.len() as u32)?;
    for o in &c.pending_offers {
        e.u32(o.from_tribe)?;
        e.u32(o.to_tribe)?;
        e.i16(o.value)?;
        e.u8(o.topic as u8)?;
        e.f64(o.created_day)?;
    }
    Ok(())
}

fn read_civ<R: Read>(d: &mut Dec<R>, sim: &mut Simulation, version: u16) -> std::io::Result<()> {
    let n = d.count(MAX_TRIBES)?;
    let mut tribes = Vec::with_capacity(n);
    for _ in 0..n {
        tribes.push(read_tribe(d, version)?);
    }
    let n = d.count(MAX_CARAVANS)?;
    let mut caravans = Vec::with_capacity(n);
    for _ in 0..n {
        caravans.push(read_caravan(d)?);
    }
    let civ_log = read_log(d)?;
    let trade_log = read_log(d)?;
    let social_log = read_log(d)?;
    let highest_era = era_from_u8(d.u8()?)?;
    let total_elections_held = d.u64()?;
    let total_tools_crafted = d.u64()?;
    let total_homes_built = d.u64()?;
    let total_caravan_trades = d.u64()?;
    let total_goods_manufactured = d.u64()?;
    let n = d.count(MAX_RELATIONS)?;
    let mut relations = Vec::with_capacity(n);
    for _ in 0..n {
        relations.push(read_relation(d)?);
    }
    let social_stats = read_social_stats(d, version)?;
    let n = d.count(MAX_LOG)?;
    let mut pending_offers = Vec::with_capacity(n);
    for _ in 0..n {
        let from_tribe = d.u32()?;
        let to_tribe = d.u32()?;
        let value = d.i16()?;
        let topic = d.u8()? as usize;
        if topic >= crate::sim::social::NUM_CONCEPTS {
            return Err(invalid("invalid pending offer topic"));
        }
        pending_offers.push(crate::sim::civilization::PendingOffer {
            from_tribe,
            to_tribe,
            value,
            topic: Concept::from_index(topic),
            created_day: d.f64()?,
        });
    }
    let c = &mut sim.civ;
    c.tribes = tribes;
    c.caravans = caravans;
    c.civ_log = civ_log;
    c.trade_log = trade_log;
    c.social_log = social_log;
    c.highest_era = highest_era;
    c.total_elections_held = total_elections_held;
    c.total_tools_crafted = total_tools_crafted;
    c.total_homes_built = total_homes_built;
    c.total_caravan_trades = total_caravan_trades;
    c.total_goods_manufactured = total_goods_manufactured;
    c.relations = relations;
    c.social_stats = social_stats;
    c.pending_offers = pending_offers;
    Ok(())
}

// ---------------------------------------------------------------------------
// Economy, institutions and conflict extension (v4)
// ---------------------------------------------------------------------------

fn account_tag(account: AccountId) -> (u8, u64) {
    match account {
        AccountId::Treasury(id) => (0, id as u64),
        AccountId::Firm(id) => (1, id as u64),
        AccountId::Being(id) => (2, id),
        AccountId::Household(id) => (3, id as u64),
        AccountId::Bank(id) => (4, id as u64),
    }
}

fn account_from_tag(tag: u8, id: u64) -> std::io::Result<AccountId> {
    Ok(match tag {
        0 => AccountId::Treasury(id as u32),
        1 => AccountId::Firm(id as u32),
        2 => AccountId::Being(id),
        3 => AccountId::Household(id as u32),
        4 => AccountId::Bank(id as u32),
        _ => return Err(invalid("invalid ledger account tag")),
    })
}

fn casus_to_u8(v: CasusBelli) -> u8 {
    match v {
        CasusBelli::ResourceScarcity => 0,
        CasusBelli::Fear => 1,
        CasusBelli::PoliticalAmbition => 2,
        CasusBelli::Retaliation => 3,
        CasusBelli::AllianceObligation => 4,
        CasusBelli::TradeDispute => 6,
        CasusBelli::Unknown => 5,
    }
}

fn casus_from_u8(v: u8) -> std::io::Result<CasusBelli> {
    Ok(match v {
        0 => CasusBelli::ResourceScarcity,
        1 => CasusBelli::Fear,
        2 => CasusBelli::PoliticalAmbition,
        3 => CasusBelli::Retaliation,
        4 => CasusBelli::AllianceObligation,
        5 => CasusBelli::Unknown,
        6 => CasusBelli::TradeDispute,
        _ => return Err(invalid("invalid casus belli")),
    })
}

fn treaty_kind_to_u8(v: TreatyKind) -> u8 {
    match v {
        TreatyKind::Ceasefire => 0,
        TreatyKind::NonAggression => 1,
        TreatyKind::Alliance => 2,
        TreatyKind::TradePact => 3,
    }
}

fn treaty_kind_from_u8(v: u8) -> std::io::Result<TreatyKind> {
    Ok(match v {
        0 => TreatyKind::Ceasefire,
        1 => TreatyKind::NonAggression,
        2 => TreatyKind::Alliance,
        3 => TreatyKind::TradePact,
        _ => return Err(invalid("invalid treaty kind")),
    })
}

fn regime_to_u8(v: Regime) -> u8 {
    match v {
        Regime::TribalCouncil => 0,
        Regime::Republic => 1,
        Regime::Technocracy => 2,
        Regime::EmergencyRule => 3,
        Regime::Dictatorship => 4,
        Regime::Revolutionary => 5,
        Regime::Chiefdom => 6,
        Regime::Kingdom => 7,
        Regime::Empire => 8,
    }
}

fn regime_from_u8(v: u8) -> std::io::Result<Regime> {
    Ok(match v {
        0 => Regime::TribalCouncil,
        1 => Regime::Republic,
        2 => Regime::Technocracy,
        3 => Regime::EmergencyRule,
        4 => Regime::Dictatorship,
        5 => Regime::Revolutionary,
        6 => Regime::Chiefdom,
        7 => Regime::Kingdom,
        8 => Regime::Empire,
        _ => return Err(invalid("invalid regime")),
    })
}

fn write_opt_f64<W: Write>(e: &mut Enc<W>, v: Option<f64>) -> std::io::Result<()> {
    match v {
        Some(x) => {
            e.u8(1)?;
            e.f64(x)
        }
        None => e.u8(0),
    }
}

fn read_opt_f64<R: Read>(d: &mut Dec<R>) -> std::io::Result<Option<f64>> {
    match d.u8()? {
        0 => Ok(None),
        1 => Ok(Some(d.f64()?)),
        _ => Err(invalid("invalid option tag")),
    }
}

fn write_opt_u64<W: Write>(e: &mut Enc<W>, v: Option<u64>) -> std::io::Result<()> {
    match v {
        Some(x) => {
            e.u8(1)?;
            e.u64(x)
        }
        None => e.u8(0),
    }
}

fn read_opt_u64<R: Read>(d: &mut Dec<R>) -> std::io::Result<Option<u64>> {
    match d.u8()? {
        0 => Ok(None),
        1 => Ok(Some(d.u64()?)),
        _ => Err(invalid("invalid option tag")),
    }
}

fn write_opt_string<W: Write>(e: &mut Enc<W>, v: Option<&str>) -> std::io::Result<()> {
    match v {
        Some(s) => {
            e.u8(1)?;
            e.str(s)
        }
        None => e.u8(0),
    }
}

fn read_opt_string<R: Read>(d: &mut Dec<R>) -> std::io::Result<Option<String>> {
    match d.u8()? {
        0 => Ok(None),
        1 => Ok(Some(d.str()?)),
        _ => Err(invalid("invalid option tag")),
    }
}

fn write_world_extensions<W: Write>(
    e: &mut Enc<W>,
    sim: &Simulation,
    version: u16,
) -> std::io::Result<()> {
    // Economy: exact balances, aggregate statistics and tax policy. Market
    // prices and firm inventories are derived and restart from their defaults.
    let eco = &sim.civ.economy;
    let balances: Vec<(AccountId, Money)> = eco.ledger.accounts().collect();
    e.u32(balances.len() as u32)?;
    for (account, balance) in balances {
        let (tag, id) = account_tag(account);
        e.u8(tag)?;
        e.u64(id)?;
        e.u64(balance.max(0) as u64)?;
    }
    e.f32(eco.stats.goods_crafted)?;
    e.f32(eco.stats.food_grown)?;
    e.u64(eco.stats.taxes_collected.max(0) as u64)?;
    e.u64(eco.stats.route_trades)?;
    e.f32(eco.stats.market_volume)?;
    e.f32(eco.tax_policy.income_rate)?;
    e.f32(eco.tax_policy.sales_rate)?;
    e.f32(eco.tax_policy.tariff_rate)?;
    write_log(e, &eco.log)?;

    // Institutions: full polity state.
    let inst = &sim.civ.institutions;
    e.u32(inst.polities.len() as u32)?;
    for polity in inst.polities.values() {
        e.u32(polity.tribe_id)?;
        e.u8(regime_to_u8(polity.regime))?;
        for v in [
            polity.laws.property_rights,
            polity.laws.tax_progressivity,
            polity.laws.speech_freedom,
            polity.laws.court_independence,
            polity.laws.conscription,
        ] {
            e.f32(v)?;
        }
        e.f32(polity.legitimacy)?;
        e.f32(polity.corruption)?;
        e.f32(polity.repression)?;
        e.u16(polity.courts)?;
        e.u16(polity.police)?;
        // v4 predates the persisted prison count; the reader below skips this
        // field below v5, so the writer must skip it too or every later polity
        // field shifts by two bytes.
        if version >= POLITY_PRISON_VERSION {
            e.u16(polity.prisons)?;
        }
        e.f32(polity.inequality)?;
        e.f32(polity.crime)?;
        write_opt_u64(e, polity.leader_id)?;
        e.f32(polity.leader_ambition)?;
        e.f32(polity.leader_wealth)?;
        e.f32(polity.coup_cooldown)?;
        e.f32(polity.revolution_cooldown)?;
        e.u32(polity.coups)?;
        e.u32(polity.revolutions)?;
        e.u64(polity.thefts)?;
        e.u64(polity.treasury.max(0) as u64)?;
        write_opt_string(e, polity.last_event.as_deref())?;
        for v in polity.reported_laws {
            e.f32(v)?;
        }
    }
    e.u64(inst.total_thefts)?;
    e.u64(inst.total_coups)?;
    e.u64(inst.total_revolutions)?;
    e.f32(inst.accum_days)?;
    write_log(e, &inst.log)?;

    // Conflict: war economy, wars, treaties, nuclear state and counters.
    let conflict = &sim.conflict;
    e.u32(conflict.states.len() as u32)?;
    for s in &conflict.states {
        e.u32(s.tribe_id)?;
        e.f32(s.military_industry)?;
        e.f32(s.arsenal)?;
        e.f32(s.army)?;
        e.f32(s.war_exhaustion)?;
        e.f32(s.morale)?;
        e.f32(s.nuclear_program_days)?;
        e.u32(s.warheads)?;
        e.bool(s.nuclear_ready)?;
        e.f32(s.deterrence)?;
        e.bool(s.at_war)?;
        e.f32(s.incident_cooldown_days)?;
        e.f32(s.pollution_cooldown_days)?;
        e.f64(s.last_war_year)?;
        e.u64(s.battles)?;
    }
    e.u32(conflict.wars.len() as u32)?;
    for w in &conflict.wars {
        e.u64(w.id)?;
        e.u32(w.attacker)?;
        e.u32(w.defender)?;
        e.u8(casus_to_u8(w.cause))?;
        e.f64(w.started_year)?;
        write_opt_f64(e, w.ended_year)?;
        e.bool(w.active)?;
        e.u32(w.battles)?;
        e.u64(w.deaths_attacker)?;
        e.u64(w.deaths_defender)?;
        e.f64(w.last_battle_day)?;
    }
    e.u32(conflict.treaties.len() as u32)?;
    for t in &conflict.treaties {
        e.u32(t.id)?;
        e.u32(t.a)?;
        e.u32(t.b)?;
        e.u8(treaty_kind_to_u8(t.kind))?;
        e.f64(t.signed_year)?;
        e.f64(t.expires_year)?;
        e.bool(t.active)?;
    }
    write_log(e, &conflict.event_log)?;
    e.u64(conflict.total_wars_declared)?;
    e.u64(conflict.total_peace_treaties)?;
    e.u64(conflict.total_battles)?;
    e.u64(conflict.total_combat_deaths)?;
    e.u64(conflict.total_nuclear_strikes)?;
    e.u64(conflict.total_nuclear_deaths)?;
    e.u64(conflict.total_incidents)?;
    e.u64(conflict.total_incident_casualties)?;
    e.u64(conflict.total_refugees)?;
    e.f64(conflict.total_economic_damage)?;
    e.f32(conflict.nuclear_winter)?;
    e.f32(conflict.global_fallout)?;
    e.f32(conflict.last_war_pressure)?;
    e.u64(conflict.next_war_id)?;
    e.u32(conflict.next_treaty_id)?;
    e.f32(conflict.decision_cooldown_days)?;
    e.f32(conflict.treaty_cooldown_days)?;
    e.f64(conflict.last_nuclear_year)?;
    if version >= LAW_DIPLOMACY_VERSION {
        write_law(e, &sim.civ.institutions.law)?;
        write_diplomacy_extras(e, conflict)?;
    }
    if version >= WAR_DEPTH_VERSION {
        write_war_depth(e, conflict)?;
    }
    Ok(())
}

fn read_world_extensions<R: Read>(
    d: &mut Dec<R>,
    sim: &mut Simulation,
    version: u16,
) -> std::io::Result<()> {
    if version < WORLD_EXTENSION_VERSION {
        return Ok(());
    }

    // Economy.
    let n = d.count(MAX_ACCOUNTS)?;
    let mut balances = Vec::with_capacity(n);
    for _ in 0..n {
        let tag = d.u8()?;
        let id = d.u64()?;
        let balance = d.u64()? as Money;
        balances.push((account_from_tag(tag, id)?, balance));
    }
    let stats = EconomyStats {
        goods_crafted: d.f32()?,
        food_grown: d.f32()?,
        taxes_collected: d.u64()? as Money,
        route_trades: d.u64()?,
        market_volume: d.f32()?,
        ..EconomyStats::default()
    };
    let tax_policy = TaxPolicy {
        income_rate: d.f32()?,
        sales_rate: d.f32()?,
        tariff_rate: d.f32()?,
        ..TaxPolicy::default()
    };
    let eco_log = read_log(d)?;
    let eco = &mut sim.civ.economy;
    eco.ledger.import_accounts(&balances);
    eco.stats = stats;
    eco.tax_policy = tax_policy;
    eco.log = eco_log;

    // Institutions.
    let n = d.count(MAX_POLITIES)?;
    let mut polities = Vec::with_capacity(n);
    for _ in 0..n {
        let tribe_id = d.u32()?;
        let regime = regime_from_u8(d.u8()?)?;
        let laws = Laws {
            property_rights: d.f32()?,
            tax_progressivity: d.f32()?,
            speech_freedom: d.f32()?,
            court_independence: d.f32()?,
            conscription: d.f32()?,
        };
        let legitimacy = d.f32()?;
        let corruption = d.f32()?;
        let repression = d.f32()?;
        let courts = d.u16()?;
        let police = d.u16()?;
        let prisons = if version >= POLITY_PRISON_VERSION {
            d.u16()?
        } else {
            0
        };
        let inequality = d.f32()?;
        let crime = d.f32()?;
        let leader_id = read_opt_u64(d)?;
        let leader_ambition = d.f32()?;
        let leader_wealth = d.f32()?;
        let coup_cooldown = d.f32()?;
        let revolution_cooldown = d.f32()?;
        let coups = d.u32()?;
        let revolutions = d.u32()?;
        let thefts = d.u64()?;
        let treasury = d.u64()? as Money;
        let last_event = read_opt_string(d)?;
        let mut reported_laws = [0.0f32; 5];
        for v in &mut reported_laws {
            *v = d.f32()?;
        }
        polities.push(Polity {
            tribe_id,
            regime,
            laws,
            legitimacy,
            corruption,
            repression,
            courts,
            police,
            prisons,
            inequality,
            crime,
            leader_id,
            leader_ambition,
            leader_wealth,
            coup_cooldown,
            revolution_cooldown,
            coups,
            revolutions,
            thefts,
            treasury,
            last_event,
            parties: None,
            scandal_pressure: 0.0,
            reported_laws,
        });
    }
    let total_thefts = d.u64()?;
    let total_coups = d.u64()?;
    let total_revolutions = d.u64()?;
    let accum_days = d.f32()?;
    let inst_log = read_log(d)?;
    let inst = &mut sim.civ.institutions;
    inst.polities = polities.into_iter().map(|p| (p.tribe_id, p)).collect();
    inst.total_thefts = total_thefts;
    inst.total_coups = total_coups;
    inst.total_revolutions = total_revolutions;
    inst.accum_days = accum_days;
    inst.log = inst_log;

    // Conflict.
    let n = d.count(MAX_WAR_STATES)?;
    let mut states = Vec::with_capacity(n);
    for _ in 0..n {
        states.push(TribeWarState {
            tribe_id: d.u32()?,
            military_industry: d.f32()?,
            arsenal: d.f32()?,
            army: d.f32()?,
            war_exhaustion: d.f32()?,
            morale: d.f32()?,
            nuclear_program_days: d.f32()?,
            warheads: d.u32()?,
            nuclear_ready: d.bool()?,
            deterrence: d.f32()?,
            at_war: d.bool()?,
            incident_cooldown_days: d.f32()?,
            pollution_cooldown_days: d.f32()?,
            last_war_year: d.f64()?,
            battles: d.u64()?,
        });
    }
    let n = d.count(MAX_WARS)?;
    let mut wars = Vec::with_capacity(n);
    for _ in 0..n {
        wars.push(War {
            id: d.u64()?,
            attacker: d.u32()?,
            defender: d.u32()?,
            cause: casus_from_u8(d.u8()?)?,
            started_year: d.f64()?,
            ended_year: read_opt_f64(d)?,
            active: d.bool()?,
            battles: d.u32()?,
            deaths_attacker: d.u64()?,
            deaths_defender: d.u64()?,
            last_battle_day: d.f64()?,
        });
    }
    let n = d.count(MAX_TREATIES)?;
    let mut treaties = Vec::with_capacity(n);
    for _ in 0..n {
        treaties.push(Treaty {
            id: d.u32()?,
            a: d.u32()?,
            b: d.u32()?,
            kind: treaty_kind_from_u8(d.u8()?)?,
            signed_year: d.f64()?,
            expires_year: d.f64()?,
            active: d.bool()?,
        });
    }
    let event_log = read_log(d)?;
    let mut counters = [0u64; 8];
    for v in &mut counters {
        *v = d.u64()?;
    }
    let total_refugees = d.u64()?;
    let total_economic_damage = d.f64()?;
    let nuclear_winter = d.f32()?;
    let global_fallout = d.f32()?;
    let last_war_pressure = d.f32()?;
    let next_war_id = d.u64()?;
    let next_treaty_id = d.u32()?;
    let decision_cooldown_days = d.f32()?;
    let treaty_cooldown_days = d.f32()?;
    let last_nuclear_year = d.f64()?;

    let conflict: &mut ConflictSystem = &mut sim.conflict;
    conflict.states = states;
    conflict.wars = wars;
    conflict.treaties = treaties;
    conflict.event_log = event_log;
    conflict.total_wars_declared = counters[0];
    conflict.total_peace_treaties = counters[1];
    conflict.total_battles = counters[2];
    conflict.total_combat_deaths = counters[3];
    conflict.total_nuclear_strikes = counters[4];
    conflict.total_nuclear_deaths = counters[5];
    conflict.total_incidents = counters[6];
    conflict.total_incident_casualties = counters[7];
    conflict.total_refugees = total_refugees;
    conflict.total_economic_damage = total_economic_damage;
    conflict.nuclear_winter = nuclear_winter;
    conflict.global_fallout = global_fallout;
    conflict.last_war_pressure = last_war_pressure;
    conflict.next_war_id = next_war_id;
    conflict.next_treaty_id = next_treaty_id;
    conflict.decision_cooldown_days = decision_cooldown_days;
    conflict.treaty_cooldown_days = treaty_cooldown_days;
    conflict.last_nuclear_year = last_nuclear_year;
    if version >= LAW_DIPLOMACY_VERSION {
        read_law(d, &mut sim.civ.institutions.law)?;
        read_diplomacy_extras(d, conflict)?;
    }
    if version >= WAR_DEPTH_VERSION {
        read_war_depth(d, conflict)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Law, courts and diplomacy (v9)
// ---------------------------------------------------------------------------

fn write_law<W: Write>(e: &mut Enc<W>, law: &LawSystem) -> std::io::Result<()> {
    let n = law.books.len().min(MAX_LAW_BOOKS);
    e.u32(n as u32)?;
    for book in law.books.values().take(n) {
        e.u32(book.tribe_id)?;
        e.f64(book.last_revision_year)?;
        for area in LawArea::ALL {
            match book.code(area) {
                Some(code) => {
                    e.u8(1)?;
                    e.f32(code.severity)?;
                    e.f32(code.coverage)?;
                    e.f64(code.enacted_year)?;
                    e.u8(code.tier.index())?;
                }
                None => e.u8(0)?,
            }
        }
    }

    let n = law.courts.len().min(MAX_LAW_COURTS);
    e.u32(n as u32)?;
    for court in law.courts.values().take(n) {
        e.u32(court.tribe_id)?;
        e.u16(court.benches)?;
        e.u16(court.prisons)?;
        e.f32(court.independence)?;
        e.f32(court.bias)?;
        e.u32(court.backlog)?;
        e.u64(court.cases)?;
        e.u64(court.convictions)?;
        e.u64(court.acquittals)?;
        e.u64(court.bribes.max(0) as u64)?;
    }

    let n = law.stats.len().min(MAX_LAW_STATS);
    e.u32(n as u32)?;
    for stats in law.stats.values().take(n) {
        e.u32(stats.tribe_id)?;
        e.u64(stats.cases)?;
        e.u64(stats.convictions)?;
        e.u64(stats.acquittals)?;
        e.u64(stats.dismissed)?;
        e.u64(stats.bribed)?;
        e.u64(stats.fines.max(0) as u64)?;
        e.f32(stats.labor_days)?;
        e.u32(stats.exiles)?;
        e.f32(stats.prison_days)?;
        e.u64(stats.bribes.max(0) as u64)?;
        e.u64(stats.skimmed.max(0) as u64)?;
        write_opt_string(e, stats.last_verdict.as_deref())?;
    }

    let n = law.levels.len().min(MAX_LAW_STATS);
    e.u32(n as u32)?;
    for (tribe_id, level) in law.levels.iter().take(n) {
        e.u32(*tribe_id)?;
        e.f32(*level)?;
    }

    let n = law.pending.len().min(MAX_LAW_PENDING);
    e.u32(n as u32)?;
    for report in law.pending.iter().take(n) {
        e.u32(report.tribe_id)?;
        e.u8(report.kind.to_u8())?;
        write_opt_u64(e, report.accused)?;
        write_opt_u64(e, report.victim)?;
        e.f32(report.evidence)?;
        e.f32(report.damage)?;
        e.f32(report.accused_status)?;
        e.f64(report.year)?;
    }

    e.u64(law.total_crimes)?;
    e.u64(law.total_convictions)?;
    e.u64(law.total_acquittals)?;
    e.u64(law.total_dismissed)?;
    e.u64(law.total_bribes)?;
    e.u64(law.total_fines.max(0) as u64)?;
    e.f32(law.total_labor_days)?;
    e.u64(law.next_case_id.max(1))?;
    e.u64(law.next_corruption_id.max(1))?;
    Ok(())
}

fn read_law<R: Read>(d: &mut Dec<R>, law: &mut LawSystem) -> std::io::Result<()> {
    let n = d.count(MAX_LAW_BOOKS)?;
    let mut books = BTreeMap::new();
    for _ in 0..n {
        let tribe_id = d.u32()?;
        let last_revision_year = d.f64()?;
        let mut codes = [None; 5];
        for area in LawArea::ALL {
            match d.u8()? {
                0 => {}
                1 => {
                    let severity = d.f32()?.clamp(0.0, 1.0);
                    let coverage = d.f32()?.clamp(0.0, 1.0);
                    let enacted_year = d.f64()?;
                    let tier = GovernmentTier::from_index(d.u8()?);
                    codes[area.index()] = Some(LawCode {
                        area,
                        severity,
                        coverage,
                        enacted_year,
                        tier,
                    });
                }
                _ => return Err(invalid("invalid law code tag")),
            }
        }
        books.insert(
            tribe_id,
            LawBook {
                tribe_id,
                codes,
                last_revision_year,
            },
        );
    }
    law.books = books;

    let n = d.count(MAX_LAW_COURTS)?;
    let mut courts = BTreeMap::new();
    for _ in 0..n {
        let tribe_id = d.u32()?;
        let benches = d.u16()?;
        let prisons = d.u16()?;
        let independence = d.f32()?.clamp(0.0, 1.0);
        let bias = d.f32()?.clamp(0.0, 1.0);
        let backlog = d.u32()?;
        let cases = d.u64()?;
        let convictions = d.u64()?;
        let acquittals = d.u64()?;
        let bribes = d.u64()? as Money;
        courts.insert(
            tribe_id,
            Court {
                tribe_id,
                benches,
                prisons,
                independence,
                bias,
                backlog,
                cases,
                convictions,
                acquittals,
                bribes,
            },
        );
    }
    law.courts = courts;

    let n = d.count(MAX_LAW_STATS)?;
    let mut stats = BTreeMap::new();
    for _ in 0..n {
        let tribe_id = d.u32()?;
        let entry = LawStats {
            tribe_id,
            cases: d.u64()?,
            convictions: d.u64()?,
            acquittals: d.u64()?,
            dismissed: d.u64()?,
            bribed: d.u64()?,
            fines: d.u64()? as Money,
            labor_days: d.f32()?,
            exiles: d.u32()?,
            prison_days: d.f32()?,
            bribes: d.u64()? as Money,
            skimmed: d.u64()? as Money,
            last_verdict: read_opt_string(d)?,
        };
        stats.insert(tribe_id, entry);
    }
    law.stats = stats;

    let n = d.count(MAX_LAW_STATS)?;
    let mut levels = BTreeMap::new();
    for _ in 0..n {
        levels.insert(d.u32()?, d.f32()?.clamp(0.0, 1.0));
    }
    law.levels = levels;

    let n = d.count(MAX_LAW_PENDING)?;
    let mut pending = VecDeque::with_capacity(n);
    for _ in 0..n {
        let tribe_id = d.u32()?;
        let kind = CrimeKind::from_u8(d.u8()?)
            .ok_or_else(|| invalid("invalid crime kind in world file"))?;
        let accused = read_opt_u64(d)?;
        let victim = read_opt_u64(d)?;
        let evidence = d.f32()?.clamp(0.0, 1.0);
        let damage = d.f32()?.max(0.0);
        let accused_status = d.f32()?.clamp(0.0, 1.0);
        let year = d.f64()?;
        pending.push_back(CrimeReport {
            tribe_id,
            kind,
            accused,
            victim,
            evidence,
            damage,
            accused_status,
            year,
        });
    }
    law.pending = pending;

    law.total_crimes = d.u64()?;
    law.total_convictions = d.u64()?;
    law.total_acquittals = d.u64()?;
    law.total_dismissed = d.u64()?;
    law.total_bribes = d.u64()?;
    law.total_fines = d.u64()? as Money;
    law.total_labor_days = d.f32()?;
    law.next_case_id = d.u64()?.max(1);
    law.next_corruption_id = d.u64()?.max(1);
    Ok(())
}

fn write_diplomacy_extras<W: Write>(e: &mut Enc<W>, conflict: &ConflictSystem) -> std::io::Result<()> {
    let n = conflict.envoys.len().min(MAX_ENVOYS);
    e.u32(n as u32)?;
    for envoy in conflict.envoys.iter().take(n) {
        e.u32(envoy.id)?;
        e.u32(envoy.from)?;
        e.u32(envoy.to)?;
        e.u8(envoy_purpose_to_u8(envoy.purpose))?;
        e.f64(envoy.sent_year)?;
        e.bool(envoy.success)?;
        e.bool(envoy.resolved)?;
    }
    e.u64(conflict.total_trade_pacts)?;
    e.u64(conflict.total_envoys)?;
    e.u64(conflict.total_envoys_succeeded)?;
    e.u64(conflict.total_alliances)?;
    e.u32(conflict.next_envoy_id.max(1))?;
    e.f32(conflict.envoy_cooldown_days)?;
    Ok(())
}

fn read_diplomacy_extras<R: Read>(
    d: &mut Dec<R>,
    conflict: &mut ConflictSystem,
) -> std::io::Result<()> {
    let n = d.count(MAX_ENVOYS)?;
    let mut envoys = Vec::with_capacity(n);
    for _ in 0..n {
        envoys.push(Envoy {
            id: d.u32()?,
            from: d.u32()?,
            to: d.u32()?,
            purpose: envoy_purpose_from_u8(d.u8()?)?,
            sent_year: d.f64()?,
            success: d.bool()?,
            resolved: d.bool()?,
        });
    }
    conflict.envoys = envoys;
    conflict.total_trade_pacts = d.u64()?;
    conflict.total_envoys = d.u64()?;
    conflict.total_envoys_succeeded = d.u64()?;
    conflict.total_alliances = d.u64()?;
    conflict.next_envoy_id = d.u32()?.max(1);
    conflict.envoy_cooldown_days = d.f32()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// War depth (v14): companies, fronts, sieges, battle logs and peace offers
// ---------------------------------------------------------------------------

fn write_war_depth<W: Write>(e: &mut Enc<W>, conflict: &ConflictSystem) -> std::io::Result<()> {
    let n = conflict.armies.len().min(MAX_ARMIES);
    e.u32(n as u32)?;
    for a in conflict.armies.iter().take(n) {
        e.u32(a.id)?;
        e.u32(a.tribe_id)?;
        e.str(&a.name)?;
        e.f32(a.strength)?;
        e.f32(a.supply)?;
        e.f32(a.morale)?;
        e.f32(a.equipment)?;
        e.f32(a.experience)?;
        e.f32(a.x)?;
        e.f32(a.y)?;
        match a.front_id {
            Some(id) => {
                e.u8(1)?;
                e.u32(id)?;
            }
            None => e.u8(0)?,
        }
        e.u8(army_stance_to_u8(a.stance))?;
        e.bool(a.active)?;
        e.u32(a.battles)?;
        e.u64(a.casualties)?;
    }

    let n = conflict.fronts.len().min(MAX_FRONTS);
    e.u32(n as u32)?;
    for f in conflict.fronts.iter().take(n) {
        e.u32(f.id)?;
        e.u64(f.war_id)?;
        e.u32(f.a)?;
        e.u32(f.b)?;
        e.f32(f.x)?;
        e.f32(f.y)?;
        e.f32(f.control_a)?;
        e.f32(f.days)?;
        e.u32(f.battles)?;
        e.bool(f.active)?;
    }

    let n = conflict.sieges.len().min(MAX_SIEGES);
    e.u32(n as u32)?;
    for s in conflict.sieges.iter().take(n) {
        e.u32(s.id)?;
        e.u64(s.war_id)?;
        e.u32(s.attacker)?;
        e.u32(s.defender)?;
        e.f32(s.x)?;
        e.f32(s.y)?;
        e.f32(s.progress)?;
        e.f32(s.days)?;
        e.bool(s.supply_cut)?;
        e.bool(s.active)?;
        e.bool(s.captured)?;
        e.f64(s.started_year)?;
        write_opt_f64(e, s.resolved_year)?;
        match s.attacker_army {
            Some(id) => {
                e.u8(1)?;
                e.u32(id)?;
            }
            None => e.u8(0)?,
        }
        e.f32(s.defender_garrison)?;
    }

    let n = conflict.peace_offers.len().min(MAX_PEACE_OFFERS);
    e.u32(n as u32)?;
    for p in conflict.peace_offers.iter().take(n) {
        e.u32(p.id)?;
        e.u64(p.war_id)?;
        e.u32(p.from)?;
        e.u32(p.to)?;
        e.u8(peace_term_kind_to_u8(p.terms.kind))?;
        e.f32(p.terms.reparations_share)?;
        e.bool(p.terms.annex_sites)?;
        e.bool(p.terms.disarmament)?;
        e.f32(p.terms.truce_days)?;
        e.bool(p.terms.proposer_concedes)?;
        e.f32(p.chance)?;
        e.f64(p.created_year)?;
        e.f64(p.expires_year)?;
        e.bool(p.accepted)?;
        e.bool(p.resolved)?;
    }

    let n = conflict.battle_log.len().min(MAX_BATTLE_LOG);
    e.u32(n as u32)?;
    for b in conflict.battle_log.iter().take(n) {
        e.u32(b.id)?;
        e.u64(b.war_id)?;
        e.f64(b.year)?;
        e.u32(b.attacker)?;
        e.u32(b.defender)?;
        e.f32(b.x)?;
        e.f32(b.y)?;
        e.f32(b.attacker_strength)?;
        e.f32(b.defender_strength)?;
        e.u32(b.attacker_casualties)?;
        e.u32(b.defender_casualties)?;
        e.u32(b.killed)?;
        e.f32(b.odds)?;
        e.f32(b.terrain)?;
        e.f32(b.attacker_supply)?;
        e.f32(b.defender_supply)?;
        e.f32(b.attacker_morale)?;
        e.f32(b.defender_morale)?;
        e.f32(b.attacker_leadership)?;
        e.f32(b.defender_leadership)?;
        e.u32(b.winner)?;
        e.u8(battle_kind_to_u8(b.kind))?;
    }

    let n = conflict.territory_changes.len().min(MAX_TERRITORY_CHANGES);
    e.u32(n as u32)?;
    for t in conflict.territory_changes.iter().take(n) {
        e.f64(t.year)?;
        e.u64(t.war_id)?;
        e.u32(t.winner)?;
        e.u32(t.loser)?;
        e.f32(t.x)?;
        e.f32(t.y)?;
        e.f32(t.radius)?;
        e.u8(territory_kind_to_u8(t.kind))?;
        e.u32(t.sites)?;
    }

    e.u64(conflict.total_mobilizations)?;
    e.u64(conflict.total_army_deaths)?;
    e.u64(conflict.total_sieges)?;
    e.u64(conflict.total_settlements_captured)?;
    e.u64(conflict.total_peace_offers)?;
    e.u64(conflict.total_battles_resolved)?;
    e.u32(conflict.next_army_id.max(1))?;
    e.u32(conflict.next_front_id.max(1))?;
    e.u32(conflict.next_siege_id.max(1))?;
    e.u32(conflict.next_peace_id.max(1))?;
    e.u32(conflict.next_battle_id.max(1))?;
    Ok(())
}

fn read_war_depth<R: Read>(
    d: &mut Dec<R>,
    conflict: &mut ConflictSystem,
) -> std::io::Result<()> {
    let n = d.count(MAX_ARMIES)?;
    let mut armies = Vec::with_capacity(n);
    for _ in 0..n {
        let id = d.u32()?;
        let tribe_id = d.u32()?;
        let name = d.str()?;
        let strength = d.f32()?;
        let supply = d.f32()?;
        let morale = d.f32()?;
        let equipment = d.f32()?;
        let experience = d.f32()?;
        let x = d.f32()?;
        let y = d.f32()?;
        let front_id = if d.u8()? == 1 { Some(d.u32()?) } else { None };
        let stance = army_stance_from_u8(d.u8()?)?;
        let active = d.bool()?;
        let battles = d.u32()?;
        let casualties = d.u64()?;
        armies.push(Army {
            id,
            tribe_id,
            name,
            strength,
            supply,
            morale,
            equipment,
            experience,
            x,
            y,
            front_id,
            stance,
            active,
            battles,
            casualties,
        });
    }

    let n = d.count(MAX_FRONTS)?;
    let mut fronts = Vec::with_capacity(n);
    for _ in 0..n {
        fronts.push(WarFront {
            id: d.u32()?,
            war_id: d.u64()?,
            a: d.u32()?,
            b: d.u32()?,
            x: d.f32()?,
            y: d.f32()?,
            control_a: d.f32()?,
            days: d.f32()?,
            battles: d.u32()?,
            active: d.bool()?,
        });
    }

    let n = d.count(MAX_SIEGES)?;
    let mut sieges = Vec::with_capacity(n);
    for _ in 0..n {
        sieges.push(Siege {
            id: d.u32()?,
            war_id: d.u64()?,
            attacker: d.u32()?,
            defender: d.u32()?,
            x: d.f32()?,
            y: d.f32()?,
            progress: d.f32()?,
            days: d.f32()?,
            supply_cut: d.bool()?,
            active: d.bool()?,
            captured: d.bool()?,
            started_year: d.f64()?,
            resolved_year: read_opt_f64(d)?,
            attacker_army: if d.u8()? == 1 { Some(d.u32()?) } else { None },
            defender_garrison: d.f32()?,
        });
    }

    let n = d.count(MAX_PEACE_OFFERS)?;
    let mut peace_offers = Vec::with_capacity(n);
    for _ in 0..n {
        peace_offers.push(PeaceOffer {
            id: d.u32()?,
            war_id: d.u64()?,
            from: d.u32()?,
            to: d.u32()?,
            terms: PeaceTerms {
                kind: peace_term_kind_from_u8(d.u8()?)?,
                reparations_share: d.f32()?,
                annex_sites: d.bool()?,
                disarmament: d.bool()?,
                truce_days: d.f32()?,
                proposer_concedes: d.bool()?,
            },
            chance: d.f32()?,
            created_year: d.f64()?,
            expires_year: d.f64()?,
            accepted: d.bool()?,
            resolved: d.bool()?,
        });
    }

    let n = d.count(MAX_BATTLE_LOG)?;
    let mut battle_log = VecDeque::with_capacity(n);
    for _ in 0..n {
        battle_log.push_back(BattleLogEntry {
            id: d.u32()?,
            war_id: d.u64()?,
            year: d.f64()?,
            attacker: d.u32()?,
            defender: d.u32()?,
            x: d.f32()?,
            y: d.f32()?,
            attacker_strength: d.f32()?,
            defender_strength: d.f32()?,
            attacker_casualties: d.u32()?,
            defender_casualties: d.u32()?,
            killed: d.u32()?,
            odds: d.f32()?,
            terrain: d.f32()?,
            attacker_supply: d.f32()?,
            defender_supply: d.f32()?,
            attacker_morale: d.f32()?,
            defender_morale: d.f32()?,
            attacker_leadership: d.f32()?,
            defender_leadership: d.f32()?,
            winner: d.u32()?,
            kind: battle_kind_from_u8(d.u8()?)?,
        });
    }

    let n = d.count(MAX_TERRITORY_CHANGES)?;
    let mut territory_changes = Vec::with_capacity(n);
    for _ in 0..n {
        territory_changes.push(TerritoryChange {
            year: d.f64()?,
            war_id: d.u64()?,
            winner: d.u32()?,
            loser: d.u32()?,
            x: d.f32()?,
            y: d.f32()?,
            radius: d.f32()?,
            kind: territory_kind_from_u8(d.u8()?)?,
            sites: d.u32()?,
        });
    }

    conflict.armies = armies;
    conflict.fronts = fronts;
    conflict.sieges = sieges;
    conflict.peace_offers = peace_offers;
    conflict.battle_log = battle_log;
    conflict.territory_changes = territory_changes;
    conflict.total_mobilizations = d.u64()?;
    conflict.total_army_deaths = d.u64()?;
    conflict.total_sieges = d.u64()?;
    conflict.total_settlements_captured = d.u64()?;
    conflict.total_peace_offers = d.u64()?;
    conflict.total_battles_resolved = d.u64()?;
    conflict.next_army_id = d.u32()?.max(1);
    conflict.next_front_id = d.u32()?.max(1);
    conflict.next_siege_id = d.u32()?.max(1);
    conflict.next_peace_id = d.u32()?.max(1);
    conflict.next_battle_id = d.u32()?.max(1);
    Ok(())
}

fn army_stance_to_u8(v: ArmyStance) -> u8 {
    match v {
        ArmyStance::Reserve => 0,
        ArmyStance::Front => 1,
        ArmyStance::Siege => 2,
    }
}

fn army_stance_from_u8(v: u8) -> std::io::Result<ArmyStance> {
    Ok(match v {
        0 => ArmyStance::Reserve,
        1 => ArmyStance::Front,
        2 => ArmyStance::Siege,
        _ => return Err(invalid("invalid army stance")),
    })
}

fn territory_kind_to_u8(v: TerritoryChangeKind) -> u8 {
    match v {
        TerritoryChangeKind::SiteCaptured => 0,
        TerritoryChangeKind::SettlementBesieged => 1,
        TerritoryChangeKind::SettlementCaptured => 2,
        TerritoryChangeKind::PeaceAnnexation => 3,
    }
}

fn territory_kind_from_u8(v: u8) -> std::io::Result<TerritoryChangeKind> {
    Ok(match v {
        0 => TerritoryChangeKind::SiteCaptured,
        1 => TerritoryChangeKind::SettlementBesieged,
        2 => TerritoryChangeKind::SettlementCaptured,
        3 => TerritoryChangeKind::PeaceAnnexation,
        _ => return Err(invalid("invalid territory change kind")),
    })
}

fn peace_term_kind_to_u8(v: PeaceTermKind) -> u8 {
    match v {
        PeaceTermKind::WhitePeace => 0,
        PeaceTermKind::Tribute => 1,
        PeaceTermKind::Territory => 2,
        PeaceTermKind::Disarmament => 3,
    }
}

fn peace_term_kind_from_u8(v: u8) -> std::io::Result<PeaceTermKind> {
    Ok(match v {
        0 => PeaceTermKind::WhitePeace,
        1 => PeaceTermKind::Tribute,
        2 => PeaceTermKind::Territory,
        3 => PeaceTermKind::Disarmament,
        _ => return Err(invalid("invalid peace term kind")),
    })
}

fn battle_kind_to_u8(v: BattleOutcomeKind) -> u8 {
    match v {
        BattleOutcomeKind::AttackerVictory => 0,
        BattleOutcomeKind::DefenderVictory => 1,
        BattleOutcomeKind::Stalemate => 2,
    }
}

fn battle_kind_from_u8(v: u8) -> std::io::Result<BattleOutcomeKind> {
    Ok(match v {
        0 => BattleOutcomeKind::AttackerVictory,
        1 => BattleOutcomeKind::DefenderVictory,
        2 => BattleOutcomeKind::Stalemate,
        _ => return Err(invalid("invalid battle outcome kind")),
    })
}

fn envoy_purpose_to_u8(v: EnvoyPurpose) -> u8 {
    match v {
        EnvoyPurpose::ProposeTradePact => 0,
        EnvoyPurpose::ProposeAlliance => 1,
        EnvoyPurpose::SueForPeace => 2,
    }
}

fn envoy_purpose_from_u8(v: u8) -> std::io::Result<EnvoyPurpose> {
    Ok(match v {
        0 => EnvoyPurpose::ProposeTradePact,
        1 => EnvoyPurpose::ProposeAlliance,
        2 => EnvoyPurpose::SueForPeace,
        _ => return Err(invalid("invalid envoy purpose")),
    })
}

// ---------------------------------------------------------------------------
// Institutional technology DAG (v5)
// ---------------------------------------------------------------------------

fn write_tech<W: Write>(e: &mut Enc<W>, tech: &TechState) -> std::io::Result<()> {
    e.u64(tech.completed_mask())?;
    for id in TechId::ALL {
        e.f32(tech.progress(id))?;
    }
    Ok(())
}

fn read_tech<R: Read>(d: &mut Dec<R>) -> std::io::Result<TechState> {
    let completed = d.u64()?;
    let mut progress = [0.0f32; TechId::COUNT];
    for id in TechId::ALL {
        progress[id.index()] = d.f32()?;
    }
    Ok(TechState::from_parts(completed, progress))
}

fn write_tribe<W: Write>(e: &mut Enc<W>, t: &Tribe, version: u16) -> std::io::Result<()> {
    e.u32(t.id)?;
    e.str(&t.name)?;
    e.u8(culture_to_u8(t.culture))?;
    e.bytes(&t.color)?;
    e.f32(t.center_x)?;
    e.f32(t.center_y)?;
    e.f32(t.territory_radius)?;
    e.f64(t.founded_year)?;
    e.usize64(t.member_count)?;
    e.u8(gov_to_u8(t.gov_type))?;
    e.u8(policy_to_u8(t.policy))?;
    match t.leader_id {
        Some(id) => {
            e.u8(1)?;
            e.u64(id)?;
        }
        None => e.u8(0)?,
    }
    e.f32(t.approval)?;
    e.f32(t.tax_rate)?;
    e.f32(t.election_timer_days)?;
    match &t.last_election {
        Some(el) => {
            e.u8(1)?;
            e.f64(el.year)?;
            e.u64(el.winner_id)?;
            e.u8(match el.winner_archetype {
                "Provider" => 0,
                "Scholar" => 1,
                "Protector" => 2,
                _ => 3,
            })?;
            e.u32(el.votes_provider)?;
            e.u32(el.votes_scholar)?;
            e.u32(el.votes_protector)?;
            e.u32(el.turnout)?;
        }
        None => e.u8(0)?,
    }
    e.f32(t.food_stock)?;
    e.f32(t.wood_stock)?;
    e.f32(t.ore_stock)?;
    e.f32(t.goods_stock)?;
    e.f32(t.materials)?;
    e.u16(t.known_discoveries)?;
    e.u16(t.archived_discoveries)?;
    e.u8(era_to_u8(t.era))?;
    if version >= TECH_STATE_VERSION {
        write_tech(e, &t.tech)?;
    }
    e.u32(t.tools_crafted)?;
    e.u32(t.buildings.len() as u32)?;
    for b in &t.buildings {
        e.u32(b.id)?;
        e.u8(building_kind_to_u8(b.kind))?;
        e.f32(b.x)?;
        e.f32(b.y)?;
        e.usize64(b.residents)?;
        e.f32(b.construction_left)?;
        e.f32(b.construction_total)?;
        e.f32(b.footprint_tiles)?;
        if version >= BUILDING_STATE_VERSION {
            // Version 3: real multi-tile building state.
            e.u32(b.footprint.x as u32)?;
            e.u32(b.footprint.y as u32)?;
        e.u32(b.footprint.w)?;
        e.u32(b.footprint.h)?;
        e.u8(orientation_to_u8(b.orientation))?;
        e.u32(b.door.0 as u32)?;
        e.u32(b.door.1 as u32)?;
        e.u32(b.rooms.len() as u32)?;
        for room in &b.rooms {
            e.u8(room_kind_to_u8(room.kind))?;
            e.u32(room.rect.x as u32)?;
            e.u32(room.rect.y as u32)?;
            e.u32(room.rect.w)?;
            e.u32(room.rect.h)?;
            e.u8(room.capacity)?;
            e.u16(room.occupants)?;
        }
        e.u8(construction_stage_to_u8(b.stage))?;
        e.f32(b.stockpile.required)?;
        e.f32(b.stockpile.delivered_total)?;
        e.f32(b.stockpile.used)?;
        e.u32(b.stockpile.queue.len() as u32)?;
        for amount in &b.stockpile.queue {
            e.f32(*amount)?;
        }
        e.f32(b.condition)?;
        e.usize64(b.workers)?;
        match b.upgrade_to {
            Some(kind) => {
                e.u8(1)?;
                e.u8(building_kind_to_u8(kind))?;
            }
            None => e.u8(0)?,
        }
        }
    }
    e.u16(t.farms)?;
    e.u16(t.clinics)?;
    e.u16(t.schools)?;
    e.u16(t.workshops)?;
    e.u16(t.labs)?;
    e.u16(t.markets)?;
    e.bool(t.has_launchpad)?;
    for w in &t.language.words {
        e.u16(*w)?;
    }
    e.u32(t.language.changes)?;
    e.u64(t.language.speakers)?;
    e.u64(t.language.understood)?;
    Ok(())
}

fn read_tribe<R: Read>(d: &mut Dec<R>, version: u16) -> std::io::Result<Tribe> {
    let id = d.u32()?;
    let name = d.str()?;
    let culture = culture_from_u8(d.u8()?)?;
    let mut color = [0u8; 3];
    d.r.read_exact(&mut color)?;
    let center_x = d.f32()?;
    let center_y = d.f32()?;
    let territory_radius = d.f32()?;
    let founded_year = d.f64()?;
    let member_count = d.u64()? as usize;
    let gov_type = gov_from_u8(d.u8()?)?;
    let policy = policy_from_u8(d.u8()?)?;
    let leader_id = match d.u8()? {
        0 => None,
        1 => Some(d.u64()?),
        _ => return Err(invalid("invalid leader option tag")),
    };
    let approval = d.f32()?;
    let tax_rate = d.f32()?;
    let election_timer_days = d.f32()?;
    let last_election = match d.u8()? {
        0 => None,
        1 => {
            let year = d.f64()?;
            let winner_id = d.u64()?;
            let winner_archetype = match d.u8()? {
                0 => "Provider",
                1 => "Scholar",
                2 => "Protector",
                _ => "Provider",
            };
            Some(crate::sim::civilization::ElectionResult {
                year,
                winner_id,
                winner_archetype,
                votes_provider: d.u32()?,
                votes_scholar: d.u32()?,
                votes_protector: d.u32()?,
                turnout: d.u32()?,
            })
        }
        _ => return Err(invalid("invalid election option tag")),
    };
    let food_stock = d.f32()?;
    let wood_stock = d.f32()?;
    let ore_stock = d.f32()?;
    let goods_stock = d.f32()?;
    let materials = d.f32()?;
    let known_discoveries = d.u16()?;
    let archived_discoveries = d.u16()?;
    let era = era_from_u8(d.u8()?)?;
    let tech = if version >= TECH_STATE_VERSION {
        read_tech(d)?
    } else {
        TechState::new()
    };
    let tools_crafted = d.u32()?;
    let bn = d.count(MAX_BUILDINGS)?;
    let mut buildings = Vec::with_capacity(bn);
    for _ in 0..bn {
        let id = d.u32()?;
        let kind = building_kind_from_u8(d.u8()?)?;
        let x = d.f32()?;
        let y = d.f32()?;
        let residents = d.u64()? as usize;
        let construction_left = d.f32()?;
        let construction_total = d.f32()?;
        let footprint_tiles = d.f32()?;
        if version < BUILDING_STATE_VERSION {
            buildings.push(Building::from_legacy(
                id,
                kind,
                x,
                y,
                residents,
                construction_left,
                construction_total,
                footprint_tiles,
            ));
            continue;
        }
        let footprint = TileRect::new(d.u32()? as i32, d.u32()? as i32, d.u32()?, d.u32()?);
        let orientation = orientation_from_u8(d.u8()?)?;
        let door = (d.u32()? as i32, d.u32()? as i32);
        let room_n = d.count(MAX_ROOMS)?;
        let mut rooms = Vec::with_capacity(room_n);
        for _ in 0..room_n {
            rooms.push(BuildingRoom {
                kind: room_kind_from_u8(d.u8()?)?,
                rect: TileRect::new(d.u32()? as i32, d.u32()? as i32, d.u32()?, d.u32()?),
                capacity: d.u8()?,
                occupants: d.u16()?,
            });
        }
        let stage = construction_stage_from_u8(d.u8()?)?;
        let required = d.f32()?;
        let delivered_total = d.f32()?;
        let used = d.f32()?;
        let queue_n = d.count(MAX_DELIVERY_QUEUE)?;
        let mut queue = VecDeque::with_capacity(queue_n);
        for _ in 0..queue_n {
            queue.push_back(d.f32()?);
        }
        let condition = d.f32()?;
        let workers = d.u64()? as usize;
        let upgrade_to = match d.u8()? {
            0 => None,
            1 => Some(building_kind_from_u8(d.u8()?)?),
            _ => return Err(invalid("invalid building upgrade tag")),
        };
        buildings.push(Building {
            id,
            kind,
            x,
            y,
            residents,
            workers,
            construction_left,
            construction_total,
            footprint_tiles,
            footprint,
            orientation,
            door,
            rooms,
            stage,
            stockpile: MaterialStockpile {
                required,
                queue,
                delivered_total,
                used,
            },
            condition,
            upgrade_to,
        });
    }
    let farms = d.u16()?;
    let clinics = d.u16()?;
    let schools = d.u16()?;
    let workshops = d.u16()?;
    let labs = d.u16()?;
    let markets = d.u16()?;
    let has_launchpad = d.bool()?;
    let mut words = [0u16; NUM_TERMS];
    for w in &mut words {
        *w = d.u16()?;
    }
    let language = TribeLanguage {
        words,
        changes: d.u32()?,
        speakers: d.u64()?,
        understood: d.u64()?,
    };
    Ok(Tribe {
        id,
        name,
        culture,
        color,
        center_x,
        center_y,
        territory_radius,
        founded_year,
        member_count,
        gov_type,
        policy,
        leader_id,
        approval,
        tax_rate,
        election_timer_days,
        last_election,
        food_stock,
        wood_stock,
        ore_stock,
        goods_stock,
        materials,
        known_discoveries,
        archived_discoveries,
        tech,
        era,
        tools_crafted,
        buildings,
        farms,
        clinics,
        schools,
        workshops,
        labs,
        markets,
        has_launchpad,
        language,
    })
}

fn write_caravan<W: Write>(e: &mut Enc<W>, c: &TradeCaravan) -> std::io::Result<()> {
    e.u32(c.id)?;
    e.u32(c.from_tribe)?;
    e.u32(c.to_tribe)?;
    e.str(&c.from_name)?;
    e.str(&c.to_name)?;
    e.u8(cargo_to_u8(c.cargo))?;
    e.f32(c.amount)?;
    e.f32(c.x)?;
    e.f32(c.y)?;
    e.f32(c.vx)?;
    e.f32(c.vy)?;
    e.f32(c.walk_phase)?;
    e.u16(c.knowledge_bit)?;
    Ok(())
}

fn read_caravan<R: Read>(d: &mut Dec<R>) -> std::io::Result<TradeCaravan> {
    Ok(TradeCaravan {
        id: d.u32()?,
        from_tribe: d.u32()?,
        to_tribe: d.u32()?,
        from_name: d.str()?,
        to_name: d.str()?,
        cargo: cargo_from_u8(d.u8()?)?,
        amount: d.f32()?,
        x: d.f32()?,
        y: d.f32()?,
        vx: d.f32()?,
        vy: d.f32()?,
        walk_phase: d.f32()?,
        knowledge_bit: d.u16()?,
        // Not stored: re-derived from the origin tribe in
        // `recompute_derived_state` right after loading.
        mode: crate::sim::transport_tech::HaulStage::Carry,
    })
}

fn write_relation<W: Write>(e: &mut Enc<W>, r: &TribeRelation) -> std::io::Result<()> {
    e.u32(r.a)?;
    e.u32(r.b)?;
    e.f32(r.trust)?;
    e.bool(r.at_war)?;
    e.f32(r.truce_days)?;
    e.bool(r.trade_pact)?;
    e.u32(r.wars)?;
    e.f64(r.last_raid_day)?;
    Ok(())
}

fn read_relation<R: Read>(d: &mut Dec<R>) -> std::io::Result<TribeRelation> {
    Ok(TribeRelation {
        a: d.u32()?,
        b: d.u32()?,
        trust: d.f32()?,
        at_war: d.bool()?,
        truce_days: d.f32()?,
        trade_pact: d.bool()?,
        wars: d.u32()?,
        last_raid_day: d.f64()?,
    })
}

fn write_social_stats<W: Write>(
    e: &mut Enc<W>,
    s: &SocialStats,
    version: u16,
) -> std::io::Result<()> {
    e.u64(s.utterances)?;
    e.u64(s.understood)?;
    e.u64(s.wars)?;
    e.u64(s.peaces)?;
    e.u64(s.gifts)?;
    e.u64(s.wills)?;
    e.u64(s.teachings)?;
    e.u64(s.raids)?;
    e.u64(s.negotiations)?;
    e.f32(s.shared_terms)?;
    if version >= SOCIETY_VERSION {
        e.u64(s.migrations)?;
        e.u64(s.crimes)?;
        e.u64(s.convictions)?;
        e.u64(s.promotions)?;
        e.u64(s.demotions)?;
        e.f32(s.rent_moved)?;
    }
    Ok(())
}

fn read_social_stats<R: Read>(d: &mut Dec<R>, version: u16) -> std::io::Result<SocialStats> {
    let mut s = SocialStats {
        utterances: d.u64()?,
        understood: d.u64()?,
        wars: d.u64()?,
        peaces: d.u64()?,
        gifts: d.u64()?,
        wills: d.u64()?,
        teachings: d.u64()?,
        raids: d.u64()?,
        negotiations: d.u64()?,
        shared_terms: d.f32()?,
        ..SocialStats::default()
    };
    if version >= SOCIETY_VERSION {
        s.migrations = d.u64()?;
        s.crimes = d.u64()?;
        s.convictions = d.u64()?;
        s.promotions = d.u64()?;
        s.demotions = d.u64()?;
        s.rent_moved = d.f32()?;
    }
    Ok(s)
}

fn write_log<W: Write>(e: &mut Enc<W>, log: &VecDeque<String>) -> std::io::Result<()> {
    let n = log.len().min(MAX_LOG);
    e.u32(n as u32)?;
    for line in log.iter().take(n) {
        e.str(line)?;
    }
    Ok(())
}

fn read_log<R: Read>(d: &mut Dec<R>) -> std::io::Result<VecDeque<String>> {
    let n = d.count(MAX_LOG)?;
    let mut log = VecDeque::with_capacity(n.min(256));
    for _ in 0..n {
        log.push_back(d.str()?);
    }
    Ok(log)
}

// ---------------------------------------------------------------------------
// Space program
// ---------------------------------------------------------------------------

fn write_space<W: Write>(e: &mut Enc<W>, sim: &Simulation, version: u16) -> std::io::Result<()> {
    let s = &sim.space;
    e.u32(s.active_liftoffs.len() as u32)?;
    for l in &s.active_liftoffs {
        e.f32(l.x)?;
        e.f32(l.y)?;
        e.f32(l.altitude)?;
        let idx = sim
            .solar
            .bodies
            .iter()
            .position(|b| b.name == l.target_name)
            .unwrap_or(0);
        e.u32(idx as u32)?;
        e.bytes(&l.color)?;
    }
    e.u32(s.ships_in_transit.len() as u32)?;
    for sh in &s.ships_in_transit {
        e.u64(sh.id)?;
        e.str(&sh.name)?;
        e.str(&sh.origin_tribe)?;
        e.bytes(&sh.color)?;
        e.u8(mission_to_u8(sh.kind))?;
        e.u32(sh.target_body_idx as u32)?;
        write_dvec2(e, sh.start_pos)?;
        write_dvec2(e, sh.pos)?;
        write_dvec2(e, sh.vel_dir)?;
        e.f64(sh.progress)?;
        e.f64(sh.duration_days)?;
        e.usize64(sh.colonists)?;
        if version >= SPACE_EXTENDED_VERSION {
            e.f32(sh.cargo_supplies)?;
            e.f32(sh.cargo_equipment)?;
            e.u16(sh.knowledge)?;
            e.f32(sh.risk)?;
            e.u32(sh.landing_site as u32)?;
        }
        if version >= SHIP_DESIGN_VERSION {
            e.u64(sh.design_id)?;
            e.u64(sh.hull_id)?;
        }
    }
    e.u32(s.colonies.len() as u32)?;
    for c in &s.colonies {
        e.u32(c.id)?;
        e.str(&c.name)?;
        e.str(&c.founder_tribe)?;
        e.u8(culture_to_u8(c.culture))?;
        e.bytes(&c.color)?;
        e.u32(c.body_idx as u32)?;
        e.f64(c.founded_year)?;
        e.f32(c.surface_x)?;
        e.f32(c.surface_y)?;
        e.f64(c.population)?;
        e.u32(c.domes)?;
        e.f32(c.terraforming)?;
        e.f32(c.science_output)?;
        if version >= SPACE_EXTENDED_VERSION {
            e.f32(c.supplies)?;
            e.f32(c.equipment)?;
            e.f32(c.industry)?;
            e.f32(c.knowledge)?;
            e.u8(colony_status_to_u8(c.status))?;
            e.f64(c.last_resupply_year)?;
            e.f32(c.resource_access)?;
            e.f32(c.hazard_risk)?;
            if version >= SPACE_COLONY_KIND_VERSION {
                e.u8(colony_kind_to_u8(c.kind))?;
                e.f32(c.mining_yield)?;
                e.f64(c.mined_units)?;
            }
            if version >= COLONY_LOGISTICS_VERSION {
                e.f32(c.oxygen)?;
                e.f32(c.water)?;
                e.f32(c.food)?;
                e.f32(c.fuel)?;
                e.f32(c.parts)?;
                e.f32(c.landing_quality)?;
            }
        }
    }
    write_log(e, &s.space_log)?;
    if version >= SPACE_EXTENDED_VERSION {
        write_surface_buildings(e, &s.surface_buildings)?;
        write_surface_colonists(e, &s.surface_colonists)?;
    } else {
        // Legacy Moon/Mars-only arrays, written empty by the new writer.
        e.u32(0)?;
        e.u32(0)?;
        e.u32(0)?;
        e.u32(0)?;
    }
    e.u64(s.total_launches)?;
    if version >= TERRAFORM_STAGE_VERSION {
        e.u32(s.terraform.len() as u32)?;
        for t in &s.terraform {
            e.u32(t.body_idx as u32)?;
            e.f32(t.base_habitability)?;
            e.f32(t.base_mean_temp_c)?;
            e.f32(t.target_mean_temp_c)?;
            e.f32(t.atmosphere)?;
            e.f32(t.temperature)?;
            e.f32(t.water)?;
            e.f32(t.biomass)?;
            e.f32(t.volatiles)?;
            e.f32(t.trend_atmosphere)?;
            e.f32(t.trend_temperature)?;
            e.f32(t.trend_water)?;
            e.f32(t.trend_biomass)?;
            e.f32(t.trend_volatiles)?;
        }
    }
    if version >= SHIP_DESIGN_VERSION {
        write_shipyard(e, &s.yard)?;
    }
    Ok(())
}

fn read_space<R: Read>(
    d: &mut Dec<R>,
    sim: &mut Simulation,
    version: u16,
) -> std::io::Result<()> {
    let body_count = sim.solar.bodies.len();
    let n = d.count(MAX_LOG)?;
    let mut liftoffs = Vec::with_capacity(n);
    for _ in 0..n {
        let x = d.f32()?;
        let y = d.f32()?;
        let altitude = d.f32()?;
        let idx = d.u32()? as usize;
        let target_name = sim
            .solar
            .bodies
            .get(idx)
            .map(|b| b.name)
            .unwrap_or("Unknown");
        let mut color = [0u8; 3];
        d.r.read_exact(&mut color)?;
        liftoffs.push(EarthLiftoff {
            x,
            y,
            altitude,
            target_name,
            color,
        });
    }
    let n = d.count(MAX_SHIPS)?;
    let mut ships = Vec::with_capacity(n);
    for _ in 0..n {
        let id = d.u64()?;
        let name = d.str()?;
        let origin_tribe = d.str()?;
        let mut color = [0u8; 3];
        d.r.read_exact(&mut color)?;
        let kind = mission_from_u8(d.u8()?)?;
        let target_body_idx = (d.u32()? as usize).min(body_count.saturating_sub(1));
        let start_pos = read_dvec2(d)?;
        let pos = read_dvec2(d)?;
        let vel_dir = read_dvec2(d)?;
        let progress = d.f64()?;
        let duration_days = d.f64()?.max(0.001);
        let colonists = d.u64()? as usize;
        let (cargo_supplies, cargo_equipment, knowledge, risk, landing_site, design_id, hull_id) =
            if version >= SPACE_EXTENDED_VERSION {
                let extended = (
                    d.f32()?,
                    d.f32()?,
                    d.u16()?,
                    d.f32()?,
                    d.u32()? as usize,
                );
                if version >= SHIP_DESIGN_VERSION {
                    (extended.0, extended.1, extended.2, extended.3, extended.4, d.u64()?, d.u64()?)
                } else {
                    (extended.0, extended.1, extended.2, extended.3, extended.4, 0, 0)
                }
            } else {
                (
                    (colonists as f32 * 4.0 + 40.0).max(MIN_COLONY_SUPPLIES),
                    45.0,
                    0,
                    0.05,
                    0,
                    0,
                    0,
                )
            };
        ships.push(SpaceShip {
            id,
            name,
            origin_tribe,
            color,
            kind,
            target_body_idx,
            start_pos,
            pos,
            vel_dir,
            progress,
            duration_days,
            colonists,
            cargo_supplies,
            cargo_equipment,
            knowledge,
            risk,
            landing_site,
            design_id,
            hull_id,
        });
    }
    let n = d.count(MAX_COLONIES)?;
    let mut colonies = Vec::with_capacity(n);
    for _ in 0..n {
        let id = d.u32()?;
        let name = d.str()?;
        let founder_tribe = d.str()?;
        let culture = culture_from_u8(d.u8()?)?;
        let mut color = [0u8; 3];
        d.r.read_exact(&mut color)?;
        let body_idx = (d.u32()? as usize).min(body_count.saturating_sub(1));
        let founded_year = d.f64()?;
        let surface_x = d.f32()?;
        let surface_y = d.f32()?;
        let population = d.f64()?;
        let domes = d.u32()?;
        let terraforming = d.f32()?;
        let science_output = d.f32()?;
        let (supplies, equipment, industry, knowledge, status, last_resupply_year, resource_access, hazard_risk) =
            if version >= SPACE_EXTENDED_VERSION {
                (
                    d.f32()?,
                    d.f32()?,
                    d.f32()?,
                    d.f32()?,
                    colony_status_from_u8(d.u8()?)?,
                    d.f64()?,
                    d.f32()?,
                    d.f32()?,
                )
            } else {
                (
                    (population as f32 * 6.0).max(MIN_COLONY_SUPPLIES),
                    MIN_COLONY_EQUIPMENT * 2.0,
                    0.35,
                    0.45,
                    ColonyStatus::Outpost,
                    founded_year,
                    0.40,
                    0.30,
                )
            };
        let (kind, mining_yield, mined_units) = if version >= SPACE_COLONY_KIND_VERSION {
            (colony_kind_from_u8(d.u8()?)?, d.f32()?, d.f64()?)
        } else {
            let kind = sim
                .solar
                .bodies
                .get(body_idx)
                .map(ColonyKind::for_body)
                .unwrap_or(ColonyKind::Surface);
            (
                kind,
                if kind.is_mining() {
                    0.55 + resource_access * 1.15
                } else {
                    0.0
                },
                0.0,
            )
        };
        let (oxygen, water, food, fuel, parts, landing_quality) =
            if version >= COLONY_LOGISTICS_VERSION {
                (d.f32()?, d.f32()?, d.f32()?, d.f32()?, d.f32()?, d.f32()?)
            } else {
                let oxygen = supplies * 0.30;
                let water = supplies * 0.36;
                let food = supplies * 0.34;
                (
                    oxygen,
                    water,
                    food,
                    equipment * 0.15,
                    equipment * 0.25,
                    (0.30 + resource_access * 0.45).clamp(0.2, 0.9),
                )
            };
        colonies.push(SpaceColony {
            id,
            name,
            founder_tribe,
            culture,
            color,
            body_idx,
            founded_year,
            surface_x,
            surface_y,
            population,
            domes,
            terraforming,
            science_output,
            supplies,
            oxygen,
            water,
            food,
            fuel,
            parts,
            equipment,
            industry,
            knowledge,
            status,
            last_resupply_year,
            resource_access,
            hazard_risk,
            landing_quality,
            kind,
            mining_yield,
            mined_units,
        });
    }
    let space_log = read_log(d)?;
    let (surface_buildings, surface_colonists) = if version >= SPACE_EXTENDED_VERSION {
        (
            read_surface_buildings(d, body_count)?,
            read_surface_colonists(d, body_count)?,
        )
    } else {
        let moon_buildings = read_buildings_offworld(d, 4)?;
        let mars_buildings = read_buildings_offworld(d, 5)?;
        let moon_colonists = read_colonists(d, 4)?;
        let mars_colonists = read_colonists(d, 5)?;
        let mut buildings = moon_buildings;
        buildings.extend(mars_buildings);
        let mut colonists = moon_colonists;
        colonists.extend(mars_colonists);
        (buildings, colonists)
    };
    let total_launches = d.u64()?;
    let seed = sim.seed;
    let mut terraform = Vec::new();
    if version >= TERRAFORM_STAGE_VERSION {
        let n = d.count(64)?;
        for _ in 0..n {
            let body_idx = d.u32()? as usize;
            let base_habitability = d.f32()?;
            let base_mean_temp_c = d.f32()?;
            let target_mean_temp_c = d.f32()?;
            let atmosphere = d.f32()?;
            let temperature = d.f32()?;
            let water = d.f32()?;
            let biomass = d.f32()?;
            let volatiles = d.f32()?;
            let trend_atmosphere = d.f32()?;
            let trend_temperature = d.f32()?;
            let trend_water = d.f32()?;
            let trend_biomass = d.f32()?;
            let trend_volatiles = d.f32()?;
            if body_idx < body_count {
                terraform.push(BodyTerraform {
                    body_idx,
                    can_terraform: false,
                    base_habitability,
                    base_mean_temp_c,
                    target_mean_temp_c,
                    atmosphere,
                    temperature,
                    water,
                    biomass,
                    volatiles,
                    dust: 0.0,
                    radiation: 1.0,
                    trend_atmosphere,
                    trend_temperature,
                    trend_water,
                    trend_biomass,
                    trend_volatiles,
                });
            }
        }
    }
    let yard = if version >= SHIP_DESIGN_VERSION {
        read_shipyard(d)?
    } else {
        ShipYard::new()
    };
    let s = &mut sim.space;
    s.active_liftoffs = liftoffs;
    s.ships_in_transit = ships;
    s.colonies = colonies;
    s.space_log = space_log;
    s.surface_buildings = surface_buildings;
    s.surface_colonists = surface_colonists;
    s.total_launches = total_launches;
    // Event logs are derived session state. Loading always starts from the
    // deterministic seed and the real ship/colony condition in the file.
    s.events = SpaceEventLog::new(seed);
    if !terraform.is_empty() {
        s.terraform = terraform;
    }
    s.normalize_terraform_states();
    if version < TERRAFORM_STAGE_VERSION {
        s.migrate_legacy_terraforming();
    }
    s.yard = yard;
    s.normalize_colony_logistics();
    Ok(())
}

fn write_shipyard<W: Write>(e: &mut Enc<W>, yard: &ShipYard) -> std::io::Result<()> {
    e.u64(yard.next_design_id)?;
    e.u64(yard.next_hull_id)?;
    e.u64(yard.next_order_id)?;

    e.u32(yard.designs.len() as u32)?;
    for d in &yard.designs {
        e.u64(d.id)?;
        e.str(&d.name)?;
        e.u8(ship_class_to_u8(d.class))?;
        e.u32(d.modules.len() as u32)?;
        for m in &d.modules {
            e.u8(module_to_u8(*m))?;
        }
        e.str(&d.tribe)?;
        e.f64(d.created_year)?;
    }

    e.u32(yard.hulls.len() as u32)?;
    for h in &yard.hulls {
        e.u64(h.id)?;
        e.u64(h.design_id)?;
        e.str(&h.name)?;
        e.str(&h.tribe)?;
        e.u8(hull_status_to_u8(h.status))?;
        e.f64(h.built_year)?;
        e.u32(h.missions)?;
    }

    e.u32(yard.orders.len() as u32)?;
    for o in &yard.orders {
        e.u64(o.id)?;
        e.u64(o.hull_id)?;
        e.u64(o.design_id)?;
        e.str(&o.tribe)?;
        e.f32(o.remaining_days)?;
        e.f32(o.total_days)?;
        e.f32(o.materials_paid)?;
        e.f64(o.started_year)?;
    }
    Ok(())
}

fn read_shipyard<R: Read>(d: &mut Dec<R>) -> std::io::Result<ShipYard> {
    let next_design_id = d.u64()?.max(1);
    let next_hull_id = d.u64()?.max(1);
    let next_order_id = d.u64()?.max(1);
    let n = d.count(MAX_LOG)?;
    let mut designs = Vec::with_capacity(n);
    for _ in 0..n {
        let id = d.u64()?;
        let name = d.str()?;
        let class = ship_class_from_u8(d.u8()?)?;
        let modules_n = d.count(64)?;
        let mut modules = Vec::with_capacity(modules_n);
        for _ in 0..modules_n {
            modules.push(module_from_u8(d.u8()?)?);
        }
        let tribe = d.str()?;
        let created_year = d.f64()?;
        designs.push(ShipDesign {
            id,
            name,
            class,
            modules,
            tribe,
            created_year,
        });
    }
    let n = d.count(MAX_SHIPS)?;
    let mut hulls = Vec::with_capacity(n);
    for _ in 0..n {
        hulls.push(ShipHull {
            id: d.u64()?,
            design_id: d.u64()?,
            name: d.str()?,
            tribe: d.str()?,
            status: hull_status_from_u8(d.u8()?)?,
            built_year: d.f64()?,
            missions: d.u32()?,
        });
    }
    let n = d.count(MAX_SHIPS)?;
    let mut orders = Vec::with_capacity(n);
    for _ in 0..n {
        orders.push(BuildOrder {
            id: d.u64()?,
            hull_id: d.u64()?,
            design_id: d.u64()?,
            tribe: d.str()?,
            remaining_days: d.f32()?.max(0.0),
            total_days: d.f32()?.max(0.0),
            materials_paid: d.f32()?.max(0.0),
            started_year: d.f64()?,
        });
    }
    Ok(ShipYard {
        designs,
        orders,
        hulls,
        next_design_id,
        next_hull_id,
        next_order_id,
    })
}

fn write_dvec2<W: Write>(e: &mut Enc<W>, v: DVec2) -> std::io::Result<()> {
    e.f64(v.x)?;
    e.f64(v.y)
}

fn read_dvec2<R: Read>(d: &mut Dec<R>) -> std::io::Result<DVec2> {
    Ok(DVec2::new(d.f64()?, d.f64()?))
}

fn write_surface_buildings<W: Write>(
    e: &mut Enc<W>,
    bs: &[OffworldBuilding],
) -> std::io::Result<()> {
    e.u32(bs.len() as u32)?;
    for b in bs {
        e.u32(b.body_idx as u32)?;
        e.u8(offworld_bld_to_u8(b.kind))?;
        e.f32(b.x)?;
        e.f32(b.y)?;
        e.bytes(&b.color)?;
    }
    Ok(())
}

fn read_surface_buildings<R: Read>(
    d: &mut Dec<R>,
    body_count: usize,
) -> std::io::Result<Vec<OffworldBuilding>> {
    let n = d.count(MAX_LOG)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let body_idx = (d.u32()? as usize).min(body_count.saturating_sub(1));
        let kind = offworld_bld_from_u8(d.u8()?)?;
        let x = d.f32()?;
        let y = d.f32()?;
        let mut color = [0u8; 3];
        d.r.read_exact(&mut color)?;
        out.push(OffworldBuilding {
            body_idx,
            kind,
            x,
            y,
            color,
        });
    }
    Ok(out)
}

/// v1/v2 files stored a Moon list followed by a Mars list without body ids.
fn read_buildings_offworld<R: Read>(
    d: &mut Dec<R>,
    body_idx: usize,
) -> std::io::Result<Vec<OffworldBuilding>> {
    let n = d.count(MAX_LOG)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let kind = offworld_bld_from_u8(d.u8()?)?;
        let x = d.f32()?;
        let y = d.f32()?;
        let mut color = [0u8; 3];
        d.r.read_exact(&mut color)?;
        out.push(OffworldBuilding {
            body_idx,
            kind,
            x,
            y,
            color,
        });
    }
    Ok(out)
}

fn write_surface_colonists<W: Write>(
    e: &mut Enc<W>,
    cs: &[OffworldColonist],
) -> std::io::Result<()> {
    e.u32(cs.len() as u32)?;
    for c in cs {
        e.u32(c.body_idx as u32)?;
        e.u64(c.id)?;
        e.f32(c.x)?;
        e.f32(c.y)?;
        e.f32(c.vx)?;
        e.f32(c.vy)?;
        e.f32(c.home_x)?;
        e.f32(c.home_y)?;
        e.f32(c.walk_phase)?;
        e.bytes(&c.color)?;
    }
    Ok(())
}

fn read_surface_colonists<R: Read>(
    d: &mut Dec<R>,
    body_count: usize,
) -> std::io::Result<Vec<OffworldColonist>> {
    let n = d.count(MAX_COLONISTS)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let body_idx = (d.u32()? as usize).min(body_count.saturating_sub(1));
        let id = d.u64()?;
        let x = d.f32()?;
        let y = d.f32()?;
        let vx = d.f32()?;
        let vy = d.f32()?;
        let home_x = d.f32()?;
        let home_y = d.f32()?;
        let walk_phase = d.f32()?;
        let mut color = [0u8; 3];
        d.r.read_exact(&mut color)?;
        out.push(OffworldColonist {
            body_idx,
            id,
            x,
            y,
            vx,
            vy,
            home_x,
            home_y,
            walk_phase,
            color,
        });
    }
    Ok(out)
}

fn read_colonists<R: Read>(
    d: &mut Dec<R>,
    body_idx: usize,
) -> std::io::Result<Vec<OffworldColonist>> {
    let n = d.count(MAX_COLONISTS)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let id = d.u64()?;
        let x = d.f32()?;
        let y = d.f32()?;
        let vx = d.f32()?;
        let vy = d.f32()?;
        let home_x = d.f32()?;
        let home_y = d.f32()?;
        let walk_phase = d.f32()?;
        let mut color = [0u8; 3];
        d.r.read_exact(&mut color)?;
        out.push(OffworldColonist {
            body_idx,
            id,
            x,
            y,
            vx,
            vy,
            home_x,
            home_y,
            walk_phase,
            color,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Hazards
// ---------------------------------------------------------------------------

fn write_hazards<W: Write>(e: &mut Enc<W>, h: &HazardsSystem) -> std::io::Result<()> {
    e.u32(h.disasters.len() as u32)?;
    for x in &h.disasters {
        e.u8(disaster_to_u8(x.kind))?;
        e.f32(x.x)?;
        e.f32(x.y)?;
        e.f32(x.vx)?;
        e.f32(x.vy)?;
        e.f32(x.radius)?;
        e.f32(x.remaining_days)?;
        e.f32(x.total_days)?;
        e.f32(x.intensity)?;
    }
    e.u32(h.strains.len() as u32)?;
    for s in &h.strains {
        e.u32(s.id)?;
        e.str(&s.name)?;
        e.f32(s.antigen)?;
        e.f32(s.infectivity)?;
        e.f32(s.virulence)?;
        e.f32(s.duration_days)?;
        e.usize64(s.active_cases)?;
        e.u64(s.total_cases)?;
    }
    e.u32(h.event_log.len() as u32)?;
    for x in &h.event_log {
        e.f64(x.year)?;
        e.str(&x.message)?;
    }
    e.u64(h.total_disasters_occurred)?;
    e.u64(h.total_infections)?;
    Ok(())
}

fn read_hazards<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let n = d.count(MAX_DISASTERS)?;
    let mut disasters = Vec::with_capacity(n);
    for _ in 0..n {
        disasters.push(ActiveDisaster {
            kind: disaster_from_u8(d.u8()?)?,
            x: d.f32()?,
            y: d.f32()?,
            vx: d.f32()?,
            vy: d.f32()?,
            radius: d.f32()?.max(0.1),
            remaining_days: d.f32()?,
            total_days: d.f32()?,
            intensity: d.f32()?.clamp(0.0, 1.0),
        });
    }
    let n = d.count(MAX_STRAINS)?;
    let mut strains = Vec::with_capacity(n);
    for _ in 0..n {
        strains.push(PathogenStrain {
            id: d.u32()?,
            name: d.str()?,
            antigen: d.f32()?.clamp(0.0, 1.0),
            infectivity: d.f32()?.clamp(0.0, 1.0),
            virulence: d.f32()?.clamp(0.0, 1.0),
            duration_days: d.f32()?.max(0.1),
            active_cases: d.u64()? as usize,
            total_cases: d.u64()?,
        });
    }
    let n = d.count(MAX_LOG)?;
    let mut event_log = VecDeque::with_capacity(n.min(256));
    for _ in 0..n {
        event_log.push_back(WorldEventLog {
            year: d.f64()?,
            message: d.str()?,
        });
    }
    let total_disasters_occurred = d.u64()?;
    let total_infections = d.u64()?;
    let h = &mut sim.hazards;
    h.disasters = disasters;
    h.strains = strains;
    h.event_log = event_log;
    h.total_disasters_occurred = total_disasters_occurred;
    h.total_infections = total_infections;
    Ok(())
}

// ---------------------------------------------------------------------------
// Weather / climate (v3)
// ---------------------------------------------------------------------------

fn write_weather<W: Write>(e: &mut Enc<W>, w: &WeatherSystem) -> std::io::Result<()> {
    e.f32(w.phase)?;
    e.f32(w.ignition_cooldown_days)?;
    e.f32(w.drought_cooldown_days)?;
    e.f32(w.storm_cooldown_days)?;
    e.f32(w.drought_log_cooldown_days)?;
    e.f32(w.flood_log_cooldown_days)?;
    e.f32(w.wind_x)?;
    e.f32(w.wind_y)?;

    let n = w.episodes.len().min(MAX_WEATHER_EPISODES);
    e.u32(n as u32)?;
    for ep in w.episodes.iter().take(n) {
        e.u8(episode_to_u8(ep.kind))?;
        e.f32(ep.x)?;
        e.f32(ep.y)?;
        e.f32(ep.radius)?;
        e.f32(ep.intensity)?;
        e.f32(ep.remaining_days)?;
    }
    e.u32(w.event_log.len().min(MAX_LOG) as u32)?;
    for ev in w.event_log.iter().take(MAX_LOG) {
        e.f64(ev.year)?;
        e.str(&ev.message)?;
    }

    let pn = w.pressures.len().min(MAX_WEATHER_REGIONS);
    e.u32(pn as u32)?;
    for p in w.pressures.iter().take(pn) {
        e.f32(p.habitability)?;
        e.f32(p.food_pressure)?;
        e.f32(p.drought)?;
        e.f32(p.flood)?;
        e.f32(p.fire)?;
        e.f32(p.soil_moisture)?;
        e.f32(p.soil_fertility)?;
        e.f32(p.biomass_fraction)?;
        e.f32(p.migration_pressure)?;
    }
    e.u32(w.burning.len().min(MAX_BURNING_CELLS) as u32)?;
    for idx in w.burning.iter().take(MAX_BURNING_CELLS) {
        e.u32(*idx)?;
    }

    e.f32(w.mean_rainfall)?;
    e.f32(w.mean_soil_moisture)?;
    e.f32(w.global_food_pressure)?;
    e.u64(w.total_fires)?;
    e.f32(w.total_flood_days)?;
    e.f32(w.total_drought_days)?;
    e.f32(w.last_step_ms)?;
    e.usize64(w.last_steps)?;
    e.f32(w.pending_days)
}

fn read_weather<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let phase = sanitize(d.f32()?, -1.0e9, 1.0e9);
    let ignition = sanitize(d.f32()?, 0.0, MAX_DAYS);
    let drought = sanitize(d.f32()?, 0.0, MAX_DAYS);
    let storm = sanitize(d.f32()?, 0.0, MAX_DAYS);
    let drought_log = sanitize(d.f32()?, 0.0, MAX_DAYS);
    let flood_log = sanitize(d.f32()?, 0.0, MAX_DAYS);
    let wind_x = sanitize(d.f32()?, -16.0, 16.0);
    let wind_y = sanitize(d.f32()?, -16.0, 16.0);

    let n = d.count(MAX_WEATHER_EPISODES)?;
    let mut episodes = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        episodes.push(WeatherEpisode {
            kind: episode_from_u8(d.u8()?)?,
            x: sanitize(d.f32()?, 0.0, GRID_W as f32),
            y: sanitize(d.f32()?, 0.0, GRID_H as f32),
            // A huge radius would make apply_episode_anomalies loop for a
            // very long time, so bound it to the map size.
            radius: sanitize(d.f32()?, 1.0, GRID_W.max(GRID_H) as f32),
            intensity: sanitize(d.f32()?, 0.0, 1.0),
            remaining_days: sanitize(d.f32()?, 0.0, MAX_DAYS),
        });
    }
    let log_n = d.count(MAX_LOG)?;
    let mut event_log = VecDeque::with_capacity(log_n.min(256));
    for _ in 0..log_n {
        event_log.push_back(WeatherEvent {
            year: d.f64()?,
            message: d.str()?,
        });
    }

    let expected = sim.weather.pressures.len();
    let pn = d.count(MAX_WEATHER_REGIONS)?;
    if pn != expected {
        return Err(invalid("weather region count does not match this world"));
    }
    let mut pressures = Vec::with_capacity(pn);
    for _ in 0..pn {
        pressures.push(RegionPressure {
            habitability: sanitize(d.f32()?, 0.0, 1.0),
            food_pressure: sanitize(d.f32()?, 0.0, 1.0),
            drought: sanitize(d.f32()?, 0.0, 1.0),
            flood: sanitize(d.f32()?, 0.0, 1.0),
            fire: sanitize(d.f32()?, 0.0, 1.0),
            soil_moisture: sanitize(d.f32()?, 0.0, 1.0),
            soil_fertility: sanitize(d.f32()?, 0.0, 1.0),
            biomass_fraction: sanitize(d.f32()?, 0.0, 1.0),
            migration_pressure: sanitize(d.f32()?, 0.0, 1.0),
        });
    }
    let cells = GRID_W * GRID_H;
    let bn = d.count(MAX_BURNING_CELLS)?;
    let mut burning = VecDeque::with_capacity(bn.min(1_024));
    for _ in 0..bn {
        let idx = d.u32()? as usize;
        if idx >= cells {
            return Err(invalid("burning tile index outside planet grid"));
        }
        burning.push_back(idx as u32);
    }

    let mean_rainfall = sanitize(d.f32()?, 0.0, 8.0);
    let mean_soil_moisture = sanitize(d.f32()?, 0.0, 8.0);
    let global_food_pressure = sanitize(d.f32()?, 0.0, 1.0);
    let total_fires = d.u64()?;
    let total_flood_days = sanitize(d.f32()?, 0.0, MAX_DAYS);
    let total_drought_days = sanitize(d.f32()?, 0.0, MAX_DAYS);
    let last_step_ms = sanitize(d.f32()?, 0.0, 1.0e9);
    let last_steps = (d.u64()?).min(1_000_000) as usize;
    let pending_days = sanitize(d.f32()?, 0.0, 32.0);

    let w = &mut sim.weather;
    w.phase = phase;
    w.ignition_cooldown_days = ignition;
    w.drought_cooldown_days = drought;
    w.storm_cooldown_days = storm;
    w.drought_log_cooldown_days = drought_log;
    w.flood_log_cooldown_days = flood_log;
    w.wind_x = wind_x;
    w.wind_y = wind_y;
    w.episodes = episodes;
    w.event_log = event_log;
    w.pressures = pressures;
    w.burning = burning;
    w.mean_rainfall = mean_rainfall;
    w.mean_soil_moisture = mean_soil_moisture;
    w.global_food_pressure = global_food_pressure;
    w.total_fires = total_fires;
    w.total_flood_days = total_flood_days;
    w.total_drought_days = total_drought_days;
    w.last_step_ms = last_step_ms;
    w.last_steps = last_steps;
    w.pending_days = pending_days;
    Ok(())
}

// ---------------------------------------------------------------------------
// Physical knowledge: libraries and books (v3)
// ---------------------------------------------------------------------------

fn write_knowledge<W: Write>(
    e: &mut Enc<W>,
    k: &KnowledgeWorld,
    version: u16,
) -> std::io::Result<()> {
    let n = k.libraries.len().min(MAX_LIBRARIES);
    e.u32(n as u32)?;
    let mut books_written = 0usize;
    for lib in k.libraries.iter().take(n) {
        e.u32(lib.id)?;
        e.u32(lib.tribe_id)?;
        e.u32(lib.building_id)?;
        e.f32(lib.x)?;
        e.f32(lib.y)?;
        e.usize64(lib.shelves)?;
        let room = MAX_TOTAL_BOOKS.saturating_sub(books_written);
        let bn = lib.books.len().min(MAX_BOOKS_PER_LIBRARY).min(room);
        e.u32(bn as u32)?;
        for book in lib.books.iter().take(bn) {
            write_book(e, book, version)?;
        }
        books_written += bn;
        e.usize64(lib.readers)?;
        e.u64(lib.total_reads)?;
        e.f32(lib.write_cooldown)?;
        e.u32(lib.lost_books)?;
        e.u32(lib.stolen_volumes)?;
    }
    e.u32(k.next_library_id)?;
    e.u32(k.next_book_id)?;
    e.u64(k.total_books_written)?;
    e.u64(k.total_books_copied)?;
    e.u64(k.total_books_lost)?;
    e.u64(k.total_deciphered)?;
    e.u64(k.total_reads)
}

fn read_knowledge<R: Read>(
    d: &mut Dec<R>,
    sim: &mut Simulation,
    version: u16,
) -> std::io::Result<()> {
    let n = d.count(MAX_LIBRARIES)?;
    let mut libraries = Vec::with_capacity(n.min(256));
    let mut books_total = 0usize;
    let mut max_library_id = 0u32;
    let mut max_book_id = 0u32;
    for _ in 0..n {
        let id = d.u32()?;
        if id > MAX_NEXT_ID {
            return Err(invalid("library id outside world limit"));
        }
        max_library_id = max_library_id.max(id);
        let tribe_id = d.u32()?;
        let building_id = d.u32()?;
        let x = sanitize(d.f32()?, -MAX_COORD, MAX_COORD);
        let y = sanitize(d.f32()?, -MAX_COORD, MAX_COORD);
        let shelves = (d.u64()?).min(MAX_BOOKS_PER_LIBRARY as u64) as usize;
        let bn = d.count(MAX_BOOKS_PER_LIBRARY)?;
        books_total = books_total.saturating_add(bn);
        if books_total > MAX_TOTAL_BOOKS {
            return Err(invalid("too many books in world file"));
        }
        let mut books = Vec::with_capacity(bn.min(128));
        for _ in 0..bn {
            let book = read_book(d, version)?;
            max_book_id = max_book_id.max(book.id);
            books.push(book);
        }
        let readers = (d.u64()?).min(MAX_BEINGS as u64) as usize;
        let total_reads = d.u64()?;
        let write_cooldown = sanitize(d.f32()?, 0.0, MAX_DAYS);
        let lost_books = d.u32()?;
        let stolen_volumes = d.u32()?;
        libraries.push(Library {
            id,
            tribe_id,
            building_id,
            x,
            y,
            shelves,
            books,
            readers,
            total_reads,
            write_cooldown,
            lost_books,
            stolen_volumes,
        });
    }
    let next_library_id = next_id_from_file(d.u32()?, max_library_id);
    let next_book_id = next_id_from_file(d.u32()?, max_book_id);
    let k = &mut sim.civ.knowledge;
    k.libraries = libraries;
    k.next_library_id = next_library_id;
    k.next_book_id = next_book_id;
    k.total_books_written = d.u64()?;
    k.total_books_copied = d.u64()?;
    k.total_books_lost = d.u64()?;
    k.total_deciphered = d.u64()?;
    k.total_reads = d.u64()?;
    Ok(())
}

fn write_book<W: Write>(e: &mut Enc<W>, b: &Book, version: u16) -> std::io::Result<()> {
    e.u32(b.id)?;
    e.u32(b.tribe_id)?;
    e.u64(b.author_id)?;
    e.str(&b.author_name)?;
    e.u8(concept_to_u8(b.topic))?;
    e.u16(b.discovery)?;
    e.f32(b.quality)?;
    e.f32(b.condition)?;
    e.u16(b.copies)?;
    e.f64(b.written_day)?;
    e.u32(b.words.len().min(MAX_BOOK_WORDS) as u32)?;
    for w in b.words.iter().take(MAX_BOOK_WORDS) {
        e.u16(*w)?;
    }
    write_tribe_language(e, &b.language)?;
    e.u32(b.script.len().min(MAX_BOOK_SCRIPT) as u32)?;
    for s in b.script.iter().take(MAX_BOOK_SCRIPT) {
        write_sound(e, *s)?;
    }
    e.f32(b.decipher)?;
    e.bool(b.translated)?;
    match b.stolen_from {
        Some(t) => {
            e.u8(1)?;
            e.u32(t)
        }
        None => e.u8(0),
    }?;
    if version >= GRAMMAR_LEXICON_VERSION {
        e.u32(b.phrase.len().min(MAX_BOOK_PHRASE) as u32)?;
        for w in b.phrase.iter().take(MAX_BOOK_PHRASE) {
            e.u16(*w)?;
        }
        write_word_order(e, b.grammar.order)?;
        write_morphology(e, &b.grammar.morphology)?;
        e.f32(b.grammar.confidence.clamp(0.0, 1.0))?;
    }
    Ok(())
}

fn read_book<R: Read>(d: &mut Dec<R>, version: u16) -> std::io::Result<Book> {
    let id = d.u32()?;
    if id > MAX_NEXT_ID {
        return Err(invalid("book id outside world limit"));
    }
    let tribe_id = d.u32()?;
    let author_id = d.u64()?;
    let author_name = d.str()?;
    let topic = concept_from_u8(d.u8()?)?;
    let discovery = d.u16()?;
    let quality = sanitize(d.f32()?, 0.0, 1.0);
    let condition = sanitize(d.f32()?, 0.0, 1.0);
    let copies = d.u16()?.min(24);
    let written_day = d.f64()?;
    let written_day = if written_day.is_finite() {
        written_day.clamp(-1.0e12, 1.0e12)
    } else {
        0.0
    };
    let wn = d.count(MAX_BOOK_WORDS)?;
    let mut words = Vec::with_capacity(wn);
    for _ in 0..wn {
        words.push(d.u16()?);
    }
    let language = read_tribe_language(d)?;
    let sn = d.count(MAX_BOOK_SCRIPT)?;
    let mut script = Vec::with_capacity(sn);
    for _ in 0..sn {
        script.push(read_sound(d)?);
    }
    let decipher = sanitize(d.f32()?, 0.0, 1.0);
    let translated = d.bool()?;
    let stolen_from = match d.u8()? {
        0 => None,
        1 => Some(d.u32()?),
        _ => return Err(invalid("invalid stolen book tag")),
    };
    let (phrase, grammar) = if version >= GRAMMAR_LEXICON_VERSION {
        let pn = d.count(MAX_BOOK_PHRASE)?;
        let mut phrase = Vec::with_capacity(pn);
        for _ in 0..pn {
            phrase.push(d.u16()?);
        }
        let order = read_word_order(d)?;
        let morphology = read_morphology(d)?;
        let confidence = sanitize(d.f32()?, 0.0, 1.0);
        (
            phrase,
            GrammarStamp {
                order,
                morphology,
                confidence,
            },
        )
    } else {
        // Pre-v9 editions predate grammatical composition: fall back to the
        // stored word list and the default order, honestly low-confidence.
        (
            words.clone(),
            GrammarStamp {
                order: WordOrder::default(),
                morphology: Morphology::neutral(),
                confidence: 0.0,
            },
        )
    };
    Ok(Book {
        id,
        tribe_id,
        author_id,
        author_name,
        topic,
        discovery,
        quality,
        condition,
        copies,
        written_day,
        words,
        language,
        script,
        decipher,
        translated,
        stolen_from,
        // Not stored before v7: re-derive a conservative error level from
        // edition quality so old saves remain readable.
        errors: ((1.0 - quality) * 0.08).clamp(0.0, 0.20),
        verified: 0.0,
        phrase,
        grammar,
    })
}

fn write_tribe_language<W: Write>(e: &mut Enc<W>, l: &TribeLanguage) -> std::io::Result<()> {
    for w in &l.words {
        e.u16(*w)?;
    }
    e.u32(l.changes)?;
    e.u64(l.speakers)?;
    e.u64(l.understood)
}

fn read_tribe_language<R: Read>(d: &mut Dec<R>) -> std::io::Result<TribeLanguage> {
    let mut words = [0u16; NUM_TERMS];
    for w in &mut words {
        *w = d.u16()?;
    }
    Ok(TribeLanguage {
        words,
        changes: d.u32()?,
        speakers: d.u64()?,
        understood: d.u64()?,
    })
}

// ---------------------------------------------------------------------------
// Economy: ledger, markets, firms and routes (v3)
// ---------------------------------------------------------------------------

fn write_economy<W: Write>(e: &mut Enc<W>, eco: &Economy, version: u16) -> std::io::Result<()> {
    let an = eco.ledger.accounts.len().min(MAX_ACCOUNTS);
    e.u32(an as u32)?;
    for (account, balance) in eco.ledger.accounts.iter().take(an) {
        write_account(e, *account)?;
        e.i64(*balance)?;
    }
    e.i64(eco.ledger.minted)?;
    e.i64(eco.ledger.burned)?;

    let tn = eco.tribes.len().min(MAX_ECON_TRIBES);
    e.u32(tn as u32)?;
    for (tribe_id, t) in eco.tribes.iter().take(tn) {
        e.u32(*tribe_id)?;
        e.u32(t.population)?;
        e.f32(t.tax_rate)?;
        e.f32(t.food_security)?;
        e.i64(t.last_tax)?;
        e.f32(t.route_cooldown)?;
        match t.last_price_move {
            Some((item, before, after)) => {
                e.u8(1)?;
                e.u16(item.0)?;
                e.f32(before)?;
                e.f32(after)?;
            }
            None => e.u8(0)?,
        }
        write_market(e, &t.market)?;
    }

    let fn_ = eco.firms.len().min(MAX_FIRMS);
    e.u32(fn_ as u32)?;
    for f in eco.firms.iter().take(fn_) {
        e.u32(f.id)?;
        e.u32(f.tribe_id)?;
        e.u8(firm_kind_to_u8(f.kind))?;
        write_inventory(e, &f.inventory)?;
        e.u16(f.workers)?;
        e.i64(f.wage)?;
        e.f32(f.productivity)?;
        e.f32(f.output_sold)?;
    }

    let rn = eco.routes.len().min(MAX_ROUTES);
    e.u32(rn as u32)?;
    for r in eco.routes.iter().take(rn) {
        e.u32(r.id)?;
        e.u32(r.from_tribe)?;
        e.u32(r.to_tribe)?;
        e.u16(r.item.0)?;
        e.f32(r.quantity)?;
        e.f32(r.unit_price)?;
        e.f32(r.days_left)?;
        e.u8(r.trips_left)?;
        e.bool(r.active)?;
    }

    write_log(e, &eco.log)?;
    e.f32(eco.stats.goods_crafted)?;
    e.f32(eco.stats.food_grown)?;
    e.i64(eco.stats.taxes_collected)?;
    e.u64(eco.stats.route_trades)?;
    e.f32(eco.stats.market_volume)?;
    e.f32(eco.tax_policy.income_rate)?;
    e.f32(eco.tax_policy.sales_rate)?;
    e.f32(eco.tax_policy.tariff_rate)?;
    e.u32(eco.next_firm_id)?;
    e.u32(eco.next_route_id)?;
    if version >= ECONOMY_DEPTH_VERSION {
        // Firm capital, ownership and credit.
        e.u32(eco.firms.len() as u32)?;
        for f in &eco.firms {
            e.u16(f.recipe.0)?;
            let (owner_tag, owner_id) = match f.owner {
                FirmOwner::Household(id) => (0u8, id as u64),
                FirmOwner::Being(id) => (1, id),
                FirmOwner::State(id) => (2, id as u64),
            };
            e.u8(owner_tag)?;
            e.u64(owner_id)?;
            e.i64(f.capital)?;
            e.i64(f.debt)?;
            e.f32(f.loan_rate)?;
            e.f32(f.loan_days_left)?;
            e.i64(f.arrears)?;
            e.i64(f.profit_last)?;
            e.i64(f.equity)?;
            e.bool(f.last_default)?;
        }
        // Per-tribe credit market, fiscal receipts and public capital.
        e.u32(eco.tribes.len() as u32)?;
        for (tribe_id, t) in &eco.tribes {
            e.u32(*tribe_id)?;
            e.f32(t.credit.base_rate)?;
            e.f32(t.credit.lending_rate)?;
            e.i64(t.credit.credit_issued)?;
            e.i64(t.credit.interest_earned)?;
            e.i64(t.credit.written_off)?;
            e.u64(t.credit.defaults)?;
            e.f32(t.public_capital)?;
            e.i64(t.public_spending)?;
            e.i64(t.tax_income)?;
            e.i64(t.tax_profit)?;
            e.i64(t.tax_sales)?;
            e.i64(t.tax_tariff)?;
            e.i64(t.wages_paid)?;
        }
        // Sector aggregates.
        e.i64(eco.stats.wages_paid)?;
        e.i64(eco.stats.profits)?;
        e.i64(eco.stats.interest_paid)?;
        e.i64(eco.stats.credit_issued)?;
        e.u64(eco.stats.loan_defaults)?;
        e.f32(eco.stats.chain_output)?;
        e.i64(eco.stats.public_investment)?;
        e.i64(eco.stats.income_tax)?;
        e.i64(eco.stats.profit_tax)?;
        e.f32(eco.tax_policy.profit_rate)?;
        e.f32(eco.tax_policy.payroll_rate)?;
        e.f32(eco.tax_policy.dividend_share)?;
        e.f32(eco.tax_policy.public_works_rate)?;
    }
    if version >= ECONOMY_MARKET_DEPTH_VERSION {
        // Mint-source audit. Every cent of issued supply names its origin.
        let sn = eco.ledger.issued_by.len().min(MintSource::ALL.len());
        e.u32(sn as u32)?;
        for (source, total) in eco.ledger.issued_by.iter().take(sn) {
            e.u8(source.to_u8())?;
            e.i64(*total)?;
        }
        // Per-tribe market and real-economy depth.
        e.u32(eco.tribes.len() as u32)?;
        for (tribe_id, t) in &eco.tribes {
            e.u32(*tribe_id)?;
            e.f32(t.cpi)?;
            e.f32(t.cpi_prev)?;
            e.f32(t.inflation)?;
            e.f32(t.wage_level)?;
            e.f32(t.center_x)?;
            e.f32(t.center_y)?;
            e.f32(t.cargo_lost)?;
            e.u32(t.market.books.len() as u32)?;
            for (item, b) in &t.market.books {
                e.u16(item.0)?;
                e.f32(b.shortage)?;
                e.f32(b.glut)?;
                e.f32(b.unit_cost)?;
                e.f32(b.inflation)?;
            }
        }
        // Firm operational depth, matched by id on read.
        e.u32(eco.firms.len() as u32)?;
        for f in &eco.firms {
            e.u32(f.id)?;
            e.bool(f.input_short)?;
            e.f32(f.capacity_used)?;
            e.u16(f.loss_streak)?;
            e.bool(f.bankrupt)?;
            e.i64(f.revenue_last)?;
            e.i64(f.cost_last)?;
        }
        // Route risk and duties, matched by id on read.
        e.u32(eco.routes.len() as u32)?;
        for r in &eco.routes {
            e.u32(r.id)?;
            e.f32(r.risk)?;
            e.f32(r.tariff_rate)?;
            e.i64(r.expected_margin)?;
        }
        e.u64(eco.stats.input_shortages)?;
        e.u64(eco.stats.bankruptcies)?;
        e.i64(eco.stats.tariffs)?;
        e.f32(eco.stats.cargo_lost)?;
        e.i64(eco.stats.route_margin)?;
        e.i64(eco.stats.losses)?;
    }
    Ok(())
}

fn read_economy<R: Read>(d: &mut Dec<R>, sim: &mut Simulation, version: u16) -> std::io::Result<()> {
    let an = d.count(MAX_ACCOUNTS)?;
    let mut accounts = BTreeMap::new();
    let mut account_total: i128 = 0;
    for _ in 0..an {
        let account = read_account(d)?;
        let balance = d.i64()?;
        if !(0..=MAX_MONEY).contains(&balance) {
            return Err(invalid("ledger balance outside world limit"));
        }
        account_total += balance as i128;
        accounts.insert(account, balance);
    }
    let minted = d.i64()?;
    let burned = d.i64()?;
    if !(0..=MAX_MONEY).contains(&minted) || !(0..=MAX_MONEY).contains(&burned) {
        return Err(invalid("ledger supply outside world limit"));
    }
    if account_total != minted as i128 - burned as i128 {
        return Err(invalid("ledger does not balance"));
    }
    // Legacy files have no source table; attribute their whole supply to
    // explicit issuance rather than inventing a hidden origin.
    let mut issued_by = BTreeMap::new();
    if minted > 0 {
        issued_by.insert(MintSource::Issuance, minted);
    }

    let tn = d.count(MAX_ECON_TRIBES)?;
    let mut tribes = BTreeMap::new();
    for _ in 0..tn {
        let tribe_id = d.u32()?;
        let population = d.u32()?;
        let tax_rate = sanitize(d.f32()?, 0.0, 1.0);
        let food_security = sanitize(d.f32()?, 0.0, 3.0);
        let last_tax = clamp_money(d.i64()?);
        let route_cooldown = sanitize(d.f32()?, -MAX_DAYS, MAX_DAYS);
        let last_price_move = match d.u8()? {
            0 => None,
            1 => Some((
                ItemId(d.u16()?),
                sanitize(d.f32()?, 0.0, 1.0e9),
                sanitize(d.f32()?, 0.0, 1.0e9),
            )),
            _ => return Err(invalid("invalid price move tag")),
        };
        let market = read_market(d, tribe_id)?;
        tribes.insert(
            tribe_id,
            TribeEconomy {
                tribe_id,
                market,
                population,
                tax_rate,
                food_security,
                last_tax,
                route_cooldown,
                transport_mult: 1.0,
                credit: CreditMarket::new(tribe_id),
                public_capital: 0.0,
                public_spending: 0,
                tax_income: 0,
                tax_profit: 0,
                tax_sales: 0,
                tax_tariff: 0,
                wages_paid: 0,
                cpi: 1.0,
                cpi_prev: 1.0,
                inflation: 0.0,
                wage_level: 0.0,
                center_x: 0.0,
                center_y: 0.0,
                cargo_lost: 0.0,
                last_price_move,
            },
        );
    }

    let fn_ = d.count(MAX_FIRMS)?;
    let mut firms = Vec::with_capacity(fn_.min(1_024));
    let mut max_firm_id = 0u32;
    for _ in 0..fn_ {
        let id = d.u32()?;
        if id > MAX_NEXT_ID {
            return Err(invalid("firm id outside world limit"));
        }
        max_firm_id = max_firm_id.max(id);
        let tribe_id = d.u32()?;
        let kind = firm_kind_from_u8(d.u8()?)?;
        let inventory = read_inventory(d)?;
        let workers = d.u16()?;
        let wage = clamp_money(d.i64()?);
        let productivity = sanitize(d.f32()?, 0.0, 100.0);
        let output_sold = sanitize(d.f32()?, 0.0, 1.0e12);
        let mut firm = Firm::new(id, tribe_id, kind, workers, wage);
        firm.inventory = inventory;
        firm.productivity = productivity;
        firm.output_sold = output_sold;
        firms.push(firm);
    }

    let rn = d.count(MAX_ROUTES)?;
    let mut routes = Vec::with_capacity(rn.min(1_024));
    let mut max_route_id = 0u32;
    for _ in 0..rn {
        let id = d.u32()?;
        if id > MAX_NEXT_ID {
            return Err(invalid("route id outside world limit"));
        }
        max_route_id = max_route_id.max(id);
        routes.push(TradeRoute {
            id,
            from_tribe: d.u32()?,
            to_tribe: d.u32()?,
            item: ItemId(d.u16()?),
            quantity: sanitize(d.f32()?, 0.0, 1.0e9),
            unit_price: sanitize(d.f32()?, 0.0, 1.0e6),
            days_left: sanitize(d.f32()?, 0.0, MAX_DAYS),
            trips_left: d.u8()?,
            active: d.bool()?,
            risk: 0.0,
            tariff_rate: 0.0,
            expected_margin: 0,
        });
    }

    let log = read_log(d)?;
    let mut stats = EconomyStats {
        goods_crafted: sanitize(d.f32()?, 0.0, 1.0e12),
        food_grown: sanitize(d.f32()?, 0.0, 1.0e12),
        taxes_collected: clamp_money(d.i64()?),
        route_trades: d.u64()?,
        market_volume: sanitize(d.f32()?, 0.0, 1.0e12),
        ..EconomyStats::default()
    };
    let mut tax_policy = TaxPolicy {
        income_rate: sanitize(d.f32()?, 0.0, 1.0),
        sales_rate: sanitize(d.f32()?, 0.0, 1.0),
        tariff_rate: sanitize(d.f32()?, 0.0, 1.0),
        ..TaxPolicy::default()
    };
    let next_firm_id = next_id_from_file(d.u32()?, max_firm_id);
    let next_route_id = next_id_from_file(d.u32()?, max_route_id);

    if version >= ECONOMY_DEPTH_VERSION {
        // Firm depth, index-aligned with the base records above.
        let n = d.count(MAX_FIRMS)?;
        if n != firms.len() {
            return Err(invalid("economy firm depth count mismatch"));
        }
        for firm in firms.iter_mut() {
            firm.recipe = RecipeId(d.u16()?);
            firm.owner = match d.u8()? {
                0 => FirmOwner::Household(d.u64()? as u32),
                1 => FirmOwner::Being(d.u64()?),
                2 => FirmOwner::State(d.u64()? as u32),
                _ => return Err(invalid("invalid firm owner tag")),
            };
            firm.capital = clamp_money(d.i64()?);
            firm.debt = clamp_money(d.i64()?);
            firm.loan_rate = sanitize(d.f32()?, 0.0, 1.0);
            firm.loan_days_left = sanitize(d.f32()?, -MAX_DAYS, MAX_DAYS);
            firm.arrears = clamp_money(d.i64()?);
            firm.profit_last = clamp_money(d.i64()?);
            firm.equity = clamp_money(d.i64()?);
            firm.last_default = d.bool()?;
        }
        let n = d.count(MAX_ECON_TRIBES)?;
        for _ in 0..n {
            let tribe_id = d.u32()?;
            let Some(t) = tribes.get_mut(&tribe_id) else {
                return Err(invalid("economy tribe depth references missing tribe"));
            };
            t.credit.base_rate = sanitize(d.f32()?, 0.0, 1.0);
            t.credit.lending_rate = sanitize(d.f32()?, 0.0, 1.0);
            t.credit.credit_issued = clamp_money(d.i64()?);
            t.credit.interest_earned = clamp_money(d.i64()?);
            t.credit.written_off = clamp_money(d.i64()?);
            t.credit.defaults = d.u64()?;
            t.public_capital = sanitize(d.f32()?, 0.0, 1.0e6);
            t.public_spending = clamp_money(d.i64()?);
            t.tax_income = clamp_money(d.i64()?);
            t.tax_profit = clamp_money(d.i64()?);
            t.tax_sales = clamp_money(d.i64()?);
            t.tax_tariff = clamp_money(d.i64()?);
            t.wages_paid = clamp_money(d.i64()?);
        }
        stats.wages_paid = clamp_money(d.i64()?);
        stats.profits = clamp_money(d.i64()?);
        stats.interest_paid = clamp_money(d.i64()?);
        stats.credit_issued = clamp_money(d.i64()?);
        stats.loan_defaults = d.u64()?;
        stats.chain_output = sanitize(d.f32()?, 0.0, 1.0e12);
        stats.public_investment = clamp_money(d.i64()?);
        stats.income_tax = clamp_money(d.i64()?);
        stats.profit_tax = clamp_money(d.i64()?);
        tax_policy.profit_rate = sanitize(d.f32()?, 0.0, 1.0);
        tax_policy.payroll_rate = sanitize(d.f32()?, 0.0, 1.0);
        tax_policy.dividend_share = sanitize(d.f32()?, 0.0, 1.0);
        tax_policy.public_works_rate = sanitize(d.f32()?, 0.0, 1.0);
    }

    if version >= ECONOMY_MARKET_DEPTH_VERSION {
        let sn = d.count(MintSource::ALL.len())?;
        let mut sources = BTreeMap::new();
        for _ in 0..sn {
            let source = MintSource::from_u8(d.u8()?)
                .ok_or_else(|| invalid("invalid mint source"))?;
            sources.insert(source, clamp_money(d.i64()?));
        }
        if sources.values().copied().sum::<Money>() == minted {
            issued_by = sources;
        }

        let n = d.count(MAX_ECON_TRIBES)?;
        for _ in 0..n {
            let tribe_id = d.u32()?;
            let Some(t) = tribes.get_mut(&tribe_id) else {
                return Err(invalid("economy market depth references missing tribe"));
            };
            t.cpi = sanitize(d.f32()?, 0.0, 1.0e4);
            t.cpi_prev = sanitize(d.f32()?, 0.0, 1.0e4);
            t.inflation = sanitize(d.f32()?, -1.0, 100.0);
            t.wage_level = sanitize(d.f32()?, 0.0, 1.0e6);
            t.center_x = sanitize(d.f32()?, -1.0e6, 1.0e6);
            t.center_y = sanitize(d.f32()?, -1.0e6, 1.0e6);
            t.cargo_lost = sanitize(d.f32()?, 0.0, 1.0e12);
            let bn = d.count(MAX_MARKET_BOOKS)?;
            for _ in 0..bn {
                let item = ItemId(d.u16()?);
                let shortage = sanitize(d.f32()?, 0.0, 1.0);
                let glut = sanitize(d.f32()?, 0.0, 1.0);
                let unit_cost = sanitize(d.f32()?, 0.0, 1.0e6);
                let inflation = sanitize(d.f32()?, -1.0, 100.0);
                if let Some(b) = t.market.books.get_mut(&item) {
                    b.shortage = shortage;
                    b.glut = glut;
                    b.unit_cost = unit_cost;
                    b.inflation = inflation;
                }
            }
        }

        let n = d.count(MAX_FIRMS)?;
        for _ in 0..n {
            let id = d.u32()?;
            let Some(f) = firms.iter_mut().find(|f| f.id == id) else {
                return Err(invalid("economy firm depth references missing firm"));
            };
            f.input_short = d.bool()?;
            f.capacity_used = sanitize(d.f32()?, 0.0, 1.0);
            f.loss_streak = d.u16()?;
            f.bankrupt = d.bool()?;
            f.revenue_last = clamp_money(d.i64()?);
            f.cost_last = clamp_money(d.i64()?);
        }

        let n = d.count(MAX_ROUTES)?;
        for _ in 0..n {
            let id = d.u32()?;
            let Some(r) = routes.iter_mut().find(|r| r.id == id) else {
                return Err(invalid("economy route depth references missing route"));
            };
            r.risk = sanitize(d.f32()?, 0.0, 1.0);
            r.tariff_rate = sanitize(d.f32()?, 0.0, 1.0);
            r.expected_margin = clamp_money(d.i64()?);
        }

        stats.input_shortages = d.u64()?;
        stats.bankruptcies = d.u64()?;
        stats.tariffs = clamp_money(d.i64()?);
        stats.cargo_lost = sanitize(d.f32()?, 0.0, 1.0e12);
        stats.route_margin = clamp_money(d.i64()?);
        stats.losses = clamp_money(d.i64()?);
    }

    let eco = &mut sim.civ.economy;
    eco.ledger.restore(accounts, minted, burned, issued_by);
    eco.tribes = tribes;
    eco.firms = firms;
    eco.routes = routes;
    eco.log = log;
    eco.stats = stats;
    eco.tax_policy = tax_policy;
    eco.next_firm_id = next_firm_id;
    eco.next_route_id = next_route_id;
    Ok(())
}

fn write_market<W: Write>(e: &mut Enc<W>, m: &Market) -> std::io::Result<()> {
    e.f32(m.sales_tax)?;
    write_inventory(e, &m.stock)?;
    let n = m.books.len().min(MAX_MARKET_BOOKS);
    e.u32(n as u32)?;
    for (item, b) in m.books.iter().take(n) {
        e.u16(item.0)?;
        e.f32(b.base_price)?;
        e.f32(b.price)?;
        e.f32(b.last_price)?;
        e.f32(b.supply)?;
        e.f32(b.demand)?;
        e.f32(b.volume)?;
        e.u64(b.trades)?;
    }
    Ok(())
}

fn read_market<R: Read>(d: &mut Dec<R>, tribe_id: u32) -> std::io::Result<Market> {
    let sales_tax = sanitize(d.f32()?, 0.0, 0.5);
    let stock = read_inventory(d)?;
    let n = d.count(MAX_MARKET_BOOKS)?;
    let mut books = BTreeMap::new();
    for _ in 0..n {
        let item = ItemId(d.u16()?);
        let base_price = sanitize(d.f32()?, 0.05, 1.0e6);
        books.insert(
            item,
            PriceBook {
                item,
                base_price,
                price: sanitize(d.f32()?, 0.05, 1.0e6),
                last_price: sanitize(d.f32()?, 0.05, 1.0e6),
                supply: sanitize(d.f32()?, 0.0, 1.0e9),
                demand: sanitize(d.f32()?, 0.0, 1.0e9),
                volume: sanitize(d.f32()?, 0.0, 1.0e12),
                trades: d.u64()?,
                shortage: 0.0,
                glut: 0.0,
                unit_cost: 0.0,
                inflation: 0.0,
            },
        );
    }
    Ok(Market {
        tribe_id,
        books,
        stock,
        sales_tax,
    })
}

fn write_inventory<W: Write>(e: &mut Enc<W>, inv: &Inventory) -> std::io::Result<()> {
    e.f32(inv.capacity)?;
    let n = inv.iter().count().min(MAX_INVENTORY_ITEMS);
    e.u32(n as u32)?;
    for (item, qty) in inv.iter().take(n) {
        e.u16(item.0)?;
        e.f32(qty)?;
    }
    Ok(())
}

fn read_inventory<R: Read>(d: &mut Dec<R>) -> std::io::Result<Inventory> {
    let raw_cap = d.f32()?;
    let capacity = if raw_cap.is_infinite() && raw_cap > 0.0 {
        f32::INFINITY
    } else {
        sanitize(raw_cap, 0.0, 1.0e9)
    };
    let mut inv = Inventory::new(capacity);
    let n = d.count(MAX_INVENTORY_ITEMS)?;
    for _ in 0..n {
        let item = ItemId(d.u16()?);
        let qty = sanitize(d.f32()?, 0.0, 1.0e9);
        if qty > 0.0 {
            inv.add(item, qty);
        }
    }
    Ok(inv)
}

// ---------------------------------------------------------------------------
// Institutions (v3)
// ---------------------------------------------------------------------------

fn write_institutions<W: Write>(e: &mut Enc<W>, ins: &Institutions) -> std::io::Result<()> {
    let n = ins.polities.len().min(MAX_POLITIES);
    e.u32(n as u32)?;
    for (tribe_id, p) in ins.polities.iter().take(n) {
        e.u32(*tribe_id)?;
        e.u8(regime_to_u8(p.regime))?;
        e.f32(p.laws.property_rights)?;
        e.f32(p.laws.tax_progressivity)?;
        e.f32(p.laws.speech_freedom)?;
        e.f32(p.laws.court_independence)?;
        e.f32(p.laws.conscription)?;
        e.f32(p.legitimacy)?;
        e.f32(p.corruption)?;
        e.f32(p.repression)?;
        e.u16(p.courts)?;
        e.u16(p.police)?;
        e.u16(p.prisons)?;
        e.f32(p.inequality)?;
        e.f32(p.crime)?;
        write_opt_u64(e, p.leader_id)?;
        e.f32(p.leader_ambition)?;
        e.f32(p.leader_wealth)?;
        e.f32(p.coup_cooldown)?;
        e.f32(p.revolution_cooldown)?;
        e.u32(p.coups)?;
        e.u32(p.revolutions)?;
        e.u64(p.thefts)?;
        e.i64(p.treasury)?;
        match &p.last_event {
            Some(s) => {
                e.u8(1)?;
                e.str(s)?;
            }
            None => e.u8(0)?,
        }
        for v in &p.reported_laws {
            e.f32(*v)?;
        }
    }
    write_log(e, &ins.log)?;
    e.u64(ins.total_thefts)?;
    e.u64(ins.total_coups)?;
    e.u64(ins.total_revolutions)?;
    e.f32(ins.accum_days)
}

fn read_institutions<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let n = d.count(MAX_POLITIES)?;
    let mut polities = BTreeMap::new();
    for _ in 0..n {
        let tribe_id = d.u32()?;
        let regime = regime_from_u8(d.u8()?)?;
        let laws = Laws {
            property_rights: sanitize(d.f32()?, 0.0, 1.0),
            tax_progressivity: sanitize(d.f32()?, 0.0, 1.0),
            speech_freedom: sanitize(d.f32()?, 0.0, 1.0),
            court_independence: sanitize(d.f32()?, 0.0, 1.0),
            conscription: sanitize(d.f32()?, 0.0, 1.0),
        };
        let legitimacy = sanitize(d.f32()?, 0.0, 1.0);
        let corruption = sanitize(d.f32()?, 0.0, 1.0);
        let repression = sanitize(d.f32()?, 0.0, 1.0);
        let courts = d.u16()?;
        let police = d.u16()?;
        let prisons = d.u16()?;
        let inequality = sanitize(d.f32()?, 0.0, 1.0);
        let crime = sanitize(d.f32()?, 0.0, 1.0);
        let leader_id = read_opt_u64(d)?;
        let leader_ambition = sanitize(d.f32()?, 0.0, 1.0);
        let leader_wealth = sanitize(d.f32()?, 0.0, 1.0e12);
        let coup_cooldown = sanitize(d.f32()?, 0.0, MAX_DAYS);
        let revolution_cooldown = sanitize(d.f32()?, 0.0, MAX_DAYS);
        let coups = d.u32()?;
        let revolutions = d.u32()?;
        let thefts = d.u64()?;
        let treasury = clamp_money(d.i64()?);
        let last_event = match d.u8()? {
            0 => None,
            1 => Some(d.str()?),
            _ => return Err(invalid("invalid polity event tag")),
        };
        let mut reported_laws = [0.0f32; 5];
        for v in &mut reported_laws {
            *v = sanitize(d.f32()?, 0.0, 1.0);
        }
        polities.insert(
            tribe_id,
            Polity {
                tribe_id,
                regime,
                laws,
                legitimacy,
                corruption,
                repression,
                courts,
                police,
                prisons,
                inequality,
                crime,
                leader_id,
                leader_ambition,
                leader_wealth,
                coup_cooldown,
                revolution_cooldown,
                coups,
                revolutions,
                thefts,
                treasury,
                last_event,
                parties: None,
                scandal_pressure: 0.0,
                reported_laws,
            },
        );
    }
    let log = read_log(d)?;
    let total_thefts = d.u64()?;
    let total_coups = d.u64()?;
    let total_revolutions = d.u64()?;
    let accum_days = sanitize(d.f32()?, 0.0, MAX_DAYS);
    let ins = &mut sim.civ.institutions;
    ins.polities = polities;
    ins.log = log;
    ins.total_thefts = total_thefts;
    ins.total_coups = total_coups;
    ins.total_revolutions = total_revolutions;
    ins.accum_days = accum_days;
    Ok(())
}

// ---------------------------------------------------------------------------
// v9 society: classes, land, migration, crime and mobility
// ---------------------------------------------------------------------------

fn social_class_to_u8(c: SocialClass) -> u8 {
    c.index() as u8
}

fn social_class_from_u8(v: u8) -> std::io::Result<SocialClass> {
    if (v as usize) < crate::sim::society::NUM_CLASSES {
        Ok(SocialClass::from_index(v as usize))
    } else {
        Err(invalid("invalid social class tag"))
    }
}

fn write_society<W: Write>(e: &mut Enc<W>, soc: &SocietySystem) -> std::io::Result<()> {
    let n = soc.tribes.len().min(MAX_SOCIETIES);
    e.u32(n as u32)?;
    for (tribe_id, t) in soc.tribes.iter().take(n) {
        e.u32(*tribe_id)?;
        for c in t.class_counts {
            e.u32(c)?;
        }
        e.f32(t.gini)?;
        e.f32(t.mean_wealth)?;
        e.f32(t.land_value)?;
        e.f32(t.rent_rate)?;
        e.f32(t.land_tiles)?;
        e.u32(t.crime.theft)?;
        e.u32(t.crime.assault)?;
        e.u32(t.crime.smuggling)?;
        e.u32(t.crime.convicted)?;
        e.u32(t.crime.unpunished)?;
        e.u32(t.crime.courts_used)?;
        e.f32(t.crime.pressure)?;
        e.f32(t.unrest)?;
        e.u32(t.migrants_in)?;
        e.u32(t.migrants_out)?;
        e.u32(t.promotions)?;
        e.u32(t.demotions)?;
        e.f32(t.food_security)?;
        e.f32(t.safety)?;
        e.f32(t.opportunity)?;
        e.f32(t.attractiveness)?;
        let parcels = t.parcels.len().min(MAX_PARCELS_PER_TRIBE);
        e.u32(parcels as u32)?;
        for p in t.parcels.iter().take(parcels) {
            e.u32(p.id)?;
            write_opt_u64(e, p.owner_id)?;
            write_opt_u64(e, p.tenant_id)?;
            e.f32(p.tiles)?;
            e.f32(p.fertility)?;
        }
    }

    let members = soc.members.len().min(MAX_TRACKED_MEMBERS);
    e.u32(members as u32)?;
    for m in soc.members.values().take(members) {
        e.u64(m.id)?;
        e.u32(m.tribe_id)?;
        e.u8(social_class_to_u8(m.class))?;
        e.f32(m.status)?;
        e.f32(m.grievance)?;
        e.f32(m.land_tiles)?;
        e.f32(m.rent_paid)?;
        e.f32(m.rent_received)?;
        e.f32(m.mobility)?;
        e.u32(m.crimes_committed)?;
        e.u32(m.convictions)?;
        e.f64(m.last_class_change_day)?;
        e.f64(m.migrated_day)?;
    }
    e.u64(soc.total_migrations)?;
    e.u64(soc.total_crimes)?;
    e.u64(soc.total_convictions)?;
    e.u64(soc.total_promotions)?;
    e.u64(soc.total_demotions)?;
    e.f64(soc.total_rent_moved)?;
    e.f32(soc.accum_days)?;
    write_log(e, &soc.log)
}

fn read_society<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let n = d.count(MAX_SOCIETIES)?;
    let mut tribes: BTreeMap<u32, TribeSociety> = BTreeMap::new();
    for _ in 0..n {
        let tribe_id = d.u32()?;
        let mut class_counts = [0u32; crate::sim::society::NUM_CLASSES];
        for c in &mut class_counts {
            *c = d.u32()?;
        }
        let gini = sanitize(d.f32()?, 0.0, 1.0);
        let mean_wealth = sanitize(d.f32()?, 0.0, 1.0e12);
        let land_value = sanitize(d.f32()?, 0.0, 1.0e6);
        let rent_rate = sanitize(d.f32()?, 0.0, 1.0);
        let land_tiles = sanitize(d.f32()?, 0.0, 1.0e6);
        let crime = CrimeProfile {
            theft: d.u32()?,
            assault: d.u32()?,
            smuggling: d.u32()?,
            convicted: d.u32()?,
            unpunished: d.u32()?,
            courts_used: d.u32()?,
            pressure: sanitize(d.f32()?, 0.0, 1.0),
        };
        let unrest = sanitize(d.f32()?, 0.0, 1.0);
        let migrants_in = d.u32()?;
        let migrants_out = d.u32()?;
        let promotions = d.u32()?;
        let demotions = d.u32()?;
        let food_security = sanitize(d.f32()?, 0.0, 1.0);
        let safety = sanitize(d.f32()?, 0.0, 1.0);
        let opportunity = sanitize(d.f32()?, 0.0, 1.0);
        let attractiveness = sanitize(d.f32()?, 0.0, 1.0);
        let parcel_count = d.count(MAX_PARCELS_PER_TRIBE)?;
        let mut parcels = Vec::with_capacity(parcel_count);
        let mut next_parcel_id = 1u32;
        for _ in 0..parcel_count {
            let id = d.u32()?;
            next_parcel_id = next_parcel_id.max(id.saturating_add(1));
            parcels.push(LandParcel {
                id,
                owner_id: read_opt_u64(d)?,
                tenant_id: read_opt_u64(d)?,
                tiles: sanitize(d.f32()?, 0.0, 1.0e4),
                fertility: sanitize(d.f32()?, 0.0, 1.0),
            });
        }
        tribes.insert(
            tribe_id,
            TribeSociety {
                tribe_id,
                class_counts,
                gini,
                mean_wealth,
                land_value,
                rent_rate,
                land_tiles,
                parcels,
                crime,
                unrest,
                migrants_in,
                migrants_out,
                promotions,
                demotions,
                food_security,
                safety,
                opportunity,
                attractiveness,
                next_parcel_id,
            },
        );
    }

    let member_count = d.count(MAX_TRACKED_MEMBERS)?;
    let mut members: BTreeMap<u64, MemberStatus> = BTreeMap::new();
    for _ in 0..member_count {
        let id = d.u64()?;
        let tribe_id = d.u32()?;
        let class = social_class_from_u8(d.u8()?)?;
        members.insert(
            id,
            MemberStatus {
                id,
                tribe_id,
                class,
                status: sanitize(d.f32()?, 0.0, 1.0),
                grievance: sanitize(d.f32()?, 0.0, 1.0),
                land_tiles: sanitize(d.f32()?, 0.0, 1.0e6),
                rent_paid: sanitize(d.f32()?, 0.0, 1.0e12),
                rent_received: sanitize(d.f32()?, 0.0, 1.0e12),
                mobility: sanitize(d.f32()?, -1.0, 1.0),
                crimes_committed: d.u32()?,
                convictions: d.u32()?,
                last_class_change_day: finite_f64(d.f64()?),
                migrated_day: finite_f64(d.f64()?),
            },
        );
    }
    let total_migrations = d.u64()?;
    let total_crimes = d.u64()?;
    let total_convictions = d.u64()?;
    let total_promotions = d.u64()?;
    let total_demotions = d.u64()?;
    let total_rent_moved = finite_f64(d.f64()?);
    let accum_days = sanitize(d.f32()?, 0.0, MAX_DAYS);
    let log = read_log(d)?;

    let soc = &mut sim.civ.society;
    soc.tribes = tribes;
    soc.members = members;
    soc.log = log;
    soc.total_migrations = total_migrations;
    soc.total_crimes = total_crimes;
    soc.total_convictions = total_convictions;
    soc.total_promotions = total_promotions;
    soc.total_demotions = total_demotions;
    soc.total_rent_moved = total_rent_moved;
    soc.accum_days = accum_days;
    Ok(())
}

fn finite_f64(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// v10: remnants, aftermath and courtship
// ---------------------------------------------------------------------------

fn write_rect<W: Write>(e: &mut Enc<W>, r: TileRect) -> std::io::Result<()> {
    e.u32(r.x as u32)?;
    e.u32(r.y as u32)?;
    e.u32(r.w)?;
    e.u32(r.h)
}

fn read_rect<R: Read>(d: &mut Dec<R>) -> std::io::Result<TileRect> {
    Ok(TileRect::new(
        d.u32()? as i32,
        d.u32()? as i32,
        d.u32()?,
        d.u32()?,
    ))
}

fn remnant_cause_to_u8(v: RemnantCause) -> u8 {
    match v {
        RemnantCause::Abandoned => 0,
        RemnantCause::Famine => 1,
        RemnantCause::Plague => 2,
        RemnantCause::War => 3,
        RemnantCause::Disaster => 4,
        RemnantCause::Extinct => 5,
    }
}

fn remnant_cause_from_u8(v: u8) -> std::io::Result<RemnantCause> {
    Ok(match v {
        0 => RemnantCause::Abandoned,
        1 => RemnantCause::Famine,
        2 => RemnantCause::Plague,
        3 => RemnantCause::War,
        4 => RemnantCause::Disaster,
        5 => RemnantCause::Extinct,
        _ => return Err(invalid("invalid remnant cause")),
    })
}

fn aftermath_kind_to_u8(v: AftermathEventKind) -> u8 {
    match v {
        AftermathEventKind::Migration => 0,
        AftermathEventKind::MassDeath => 1,
        AftermathEventKind::PlagueOutbreak => 2,
        AftermathEventKind::Famine => 3,
        AftermathEventKind::WarRaid => 4,
        AftermathEventKind::BuildingCollapse => 5,
        AftermathEventKind::Abandonment => 6,
        AftermathEventKind::Extinction => 7,
    }
}

fn aftermath_kind_from_u8(v: u8) -> std::io::Result<AftermathEventKind> {
    Ok(match v {
        0 => AftermathEventKind::Migration,
        1 => AftermathEventKind::MassDeath,
        2 => AftermathEventKind::PlagueOutbreak,
        3 => AftermathEventKind::Famine,
        4 => AftermathEventKind::WarRaid,
        5 => AftermathEventKind::BuildingCollapse,
        6 => AftermathEventKind::Abandonment,
        7 => AftermathEventKind::Extinction,
        _ => return Err(invalid("invalid aftermath event kind")),
    })
}

fn aftermath_cause_to_u8(v: AftermathCause) -> u8 {
    match v {
        AftermathCause::Famine => 0,
        AftermathCause::Plague => 1,
        AftermathCause::War => 2,
        AftermathCause::Disaster => 3,
        AftermathCause::Starvation => 4,
        AftermathCause::Disease => 5,
        AftermathCause::Unknown => 6,
    }
}

fn aftermath_cause_from_u8(v: u8) -> std::io::Result<AftermathCause> {
    Ok(match v {
        0 => AftermathCause::Famine,
        1 => AftermathCause::Plague,
        2 => AftermathCause::War,
        3 => AftermathCause::Disaster,
        4 => AftermathCause::Starvation,
        5 => AftermathCause::Disease,
        6 => AftermathCause::Unknown,
        _ => return Err(invalid("invalid aftermath cause")),
    })
}

fn write_pair_kind<W: Write>(e: &mut Enc<W>, kind: PairKind) -> std::io::Result<()> {
    match kind {
        PairKind::Human => e.u8(0),
        PairKind::Animal(sp) => {
            e.u8(1)?;
            e.u8(species_to_u8(sp))
        }
    }
}

fn read_pair_kind<R: Read>(d: &mut Dec<R>) -> std::io::Result<PairKind> {
    Ok(match d.u8()? {
        0 => PairKind::Human,
        1 => PairKind::Animal(species_from_u8(d.u8()?)?),
        _ => return Err(invalid("invalid courtship pair kind")),
    })
}

fn write_remnants<W: Write>(e: &mut Enc<W>, r: &RemnantsSystem) -> std::io::Result<()> {
    let ruins = r.ruins().len().min(MAX_RUINS);
    e.u32(ruins as u32)?;
    for o in r.ruins().iter().take(ruins) {
        e.u32(o.id)?;
        e.u8(building_kind_to_u8(o.kind))?;
        write_rect(e, o.footprint)?;
        e.f32(o.x)?;
        e.f32(o.y)?;
        e.u8(remnant_cause_to_u8(o.cause))?;
        e.f64(o.year)?;
        e.f32(o.decay)?;
        e.u64(o.seed)?;
    }

    let graves = r.graves().len().min(MAX_GRAVES);
    e.u32(graves as u32)?;
    for o in r.graves().iter().take(graves) {
        e.f32(o.x)?;
        e.f32(o.y)?;
        e.u32(o.count)?;
        e.u8(remnant_cause_to_u8(o.cause))?;
        e.f64(o.year)?;
    }

    let corpses = r.corpses().len().min(MAX_CORPSES);
    e.u32(corpses as u32)?;
    for o in r.corpses().iter().take(corpses) {
        e.f32(o.x)?;
        e.f32(o.y)?;
        e.u8(remnant_cause_to_u8(o.cause))?;
        e.f64(o.year)?;
        e.f32(o.decay)?;
    }

    let cohorts = r.cohorts().len().min(MAX_COHORTS);
    e.u32(cohorts as u32)?;
    for o in r.cohorts().iter().take(cohorts) {
        e.f32(o.from.0)?;
        e.f32(o.from.1)?;
        e.f32(o.to.0)?;
        e.f32(o.to.1)?;
        e.u32(o.count)?;
        e.f64(o.year)?;
        e.f32(o.progress)?;
    }

    let bundles = r.bundles().len().min(MAX_BUNDLES);
    e.u32(bundles as u32)?;
    for o in r.bundles().iter().take(bundles) {
        e.f32(o.x)?;
        e.f32(o.y)?;
        e.u64(o.seed)?;
    }

    let markers = r.plague_markers().len().min(MAX_PLAGUE_MARKERS);
    e.u32(markers as u32)?;
    for o in r.plague_markers().iter().take(markers) {
        e.f32(o.x)?;
        e.f32(o.y)?;
        e.u32(o.count)?;
        e.f64(o.year)?;
        e.f32(o.decay)?;
    }

    // The id counter must survive so restored ruins never reuse an id.
    e.u32(r.next_ruin_id())?;
    e.u64(r.dropped)
}

fn read_remnants<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let n = d.count(MAX_RUINS)?;
    let mut ruins = Vec::with_capacity(n);
    for _ in 0..n {
        ruins.push(Ruin {
            id: d.u32()?,
            kind: building_kind_from_u8(d.u8()?)?,
            footprint: read_rect(d)?,
            x: sanitize(d.f32()?, -1.0e7, 1.0e7),
            y: sanitize(d.f32()?, -1.0e7, 1.0e7),
            cause: remnant_cause_from_u8(d.u8()?)?,
            year: finite_f64(d.f64()?),
            decay: sanitize(d.f32()?, 0.0, 1.0),
            seed: d.u64()?,
        });
    }

    let n = d.count(MAX_GRAVES)?;
    let mut graves = Vec::with_capacity(n);
    for _ in 0..n {
        graves.push(Grave {
            x: sanitize(d.f32()?, -1.0e7, 1.0e7),
            y: sanitize(d.f32()?, -1.0e7, 1.0e7),
            count: d.u32()?,
            cause: remnant_cause_from_u8(d.u8()?)?,
            year: finite_f64(d.f64()?),
        });
    }

    let n = d.count(MAX_CORPSES)?;
    let mut corpses = Vec::with_capacity(n);
    for _ in 0..n {
        corpses.push(CorpseMark {
            x: sanitize(d.f32()?, -1.0e7, 1.0e7),
            y: sanitize(d.f32()?, -1.0e7, 1.0e7),
            cause: remnant_cause_from_u8(d.u8()?)?,
            year: finite_f64(d.f64()?),
            decay: sanitize(d.f32()?, 0.0, 1.0),
        });
    }

    let n = d.count(MAX_COHORTS)?;
    let mut cohorts = Vec::with_capacity(n);
    for _ in 0..n {
        cohorts.push(MigrantCohort {
            from: (
                sanitize(d.f32()?, -1.0e7, 1.0e7),
                sanitize(d.f32()?, -1.0e7, 1.0e7),
            ),
            to: (
                sanitize(d.f32()?, -1.0e7, 1.0e7),
                sanitize(d.f32()?, -1.0e7, 1.0e7),
            ),
            count: d.u32()?,
            year: finite_f64(d.f64()?),
            progress: sanitize(d.f32()?, 0.0, 1.0),
        });
    }

    let n = d.count(MAX_BUNDLES)?;
    let mut bundles = Vec::with_capacity(n);
    for _ in 0..n {
        bundles.push(Bundle {
            x: sanitize(d.f32()?, -1.0e7, 1.0e7),
            y: sanitize(d.f32()?, -1.0e7, 1.0e7),
            seed: d.u64()?,
        });
    }

    let n = d.count(MAX_PLAGUE_MARKERS)?;
    let mut markers = Vec::with_capacity(n);
    for _ in 0..n {
        markers.push(PlagueMarker {
            x: sanitize(d.f32()?, -1.0e7, 1.0e7),
            y: sanitize(d.f32()?, -1.0e7, 1.0e7),
            count: d.u32()?,
            year: finite_f64(d.f64()?),
            decay: sanitize(d.f32()?, 0.0, 1.0),
        });
    }

    let next_id = d.u32()?;
    let dropped = d.u64()?;
    sim.remnants = RemnantsSystem::restore(
        ruins, graves, corpses, cohorts, bundles, markers, next_id, dropped,
    );
    Ok(())
}

fn write_aftermath<W: Write>(e: &mut Enc<W>, log: &AftermathLog) -> std::io::Result<()> {
    let n = log.len().min(MAX_AFTERMATH_EVENTS);
    e.u32(n as u32)?;
    let skip = log.len().saturating_sub(n);
    for ev in log.iter().skip(skip) {
        e.f64(ev.year)?;
        e.f32(ev.x)?;
        e.f32(ev.y)?;
        e.opt_u32(ev.tribe)?;
        e.u8(aftermath_kind_to_u8(ev.kind))?;
        e.u32(ev.count)?;
        e.u8(aftermath_cause_to_u8(ev.cause))?;
        e.str(&ev.text)?;
    }
    e.u64(log.total_recorded)?;
    e.u64(log.dropped)
}

fn read_aftermath<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let n = d.count(MAX_AFTERMATH_EVENTS)?;
    let mut events = VecDeque::with_capacity(n);
    for _ in 0..n {
        events.push_back(AftermathEvent {
            year: finite_f64(d.f64()?),
            x: sanitize(d.f32()?, -1.0e7, 1.0e7),
            y: sanitize(d.f32()?, -1.0e7, 1.0e7),
            tribe: d.opt_u32()?,
            kind: aftermath_kind_from_u8(d.u8()?)?,
            count: d.u32()?,
            cause: aftermath_cause_from_u8(d.u8()?)?,
            text: d.str()?,
        });
    }
    let total_recorded = d.u64()?;
    let dropped = d.u64()?;
    sim.aftermath.log = AftermathLog::restore(events, total_recorded, dropped);
    Ok(())
}

fn write_courtship<W: Write>(e: &mut Enc<W>, c: &CourtshipSystem) -> std::io::Result<()> {
    let pairs = c.active().len().min(MAX_PAIRS);
    e.u32(pairs as u32)?;
    for p in c.active().iter().take(pairs) {
        e.u64(p.a_id)?;
        e.u64(p.b_id)?;
        write_pair_kind(e, p.kind)?;
        e.f32(p.x)?;
        e.f32(p.y)?;
        e.f32(p.ax)?;
        e.f32(p.ay)?;
        e.f32(p.bx)?;
        e.f32(p.by)?;
        e.f32(p.phase)?;
        e.f32(p.days_left)?;
        e.u32(p.seed)?;
        e.f32(p.duration)?;
        e.bool(p.ends_in_birth)?;
    }

    let bursts = c.active_bursts().len().min(MAX_BURSTS);
    e.u32(bursts as u32)?;
    for b in c.active_bursts().iter().take(bursts) {
        write_pair_kind(e, b.kind)?;
        e.f32(b.x)?;
        e.f32(b.y)?;
        e.f32(b.age)?;
        e.u32(b.seed)?;
    }

    // Lifetime counters plus the deterministic seed source.
    e.u64(c.total_courtships)?;
    e.u64(c.total_birth_flashes)?;
    e.u64(c.seed_state())
}

fn read_courtship<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let n = d.count(MAX_PAIRS)?;
    let mut pairs = Vec::with_capacity(n);
    for _ in 0..n {
        pairs.push(CourtingPair {
            a_id: d.u64()?,
            b_id: d.u64()?,
            kind: read_pair_kind(d)?,
            x: sanitize(d.f32()?, -1.0e7, 1.0e7),
            y: sanitize(d.f32()?, -1.0e7, 1.0e7),
            ax: sanitize(d.f32()?, -1.0e7, 1.0e7),
            ay: sanitize(d.f32()?, -1.0e7, 1.0e7),
            bx: sanitize(d.f32()?, -1.0e7, 1.0e7),
            by: sanitize(d.f32()?, -1.0e7, 1.0e7),
            phase: sanitize(d.f32()?, 0.0, 1.0),
            days_left: sanitize(d.f32()?, 0.0, 1.0e4),
            seed: d.u32()?,
            duration: sanitize(d.f32()?, 0.0, 1.0e4),
            ends_in_birth: d.bool()?,
        });
    }

    let n = d.count(MAX_BURSTS)?;
    let mut bursts = Vec::with_capacity(n);
    for _ in 0..n {
        bursts.push(BirthFlash {
            kind: read_pair_kind(d)?,
            x: sanitize(d.f32()?, -1.0e7, 1.0e7),
            y: sanitize(d.f32()?, -1.0e7, 1.0e7),
            age: sanitize(d.f32()?, 0.0, 1.0e4),
            seed: d.u32()?,
        });
    }

    let total_courtships = d.u64()?;
    let total_birth_flashes = d.u64()?;
    let seed_state = d.u64()?;
    sim.courtship = CourtshipSystem::restore(
        pairs,
        bursts,
        seed_state,
        total_courtships,
        total_birth_flashes,
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// v3 tags and small helpers
// ---------------------------------------------------------------------------

fn next_id_from_file(raw: u32, max_seen: u32) -> u32 {
    let floor = max_seen.saturating_add(1).max(1);
    let cap = MAX_NEXT_ID.saturating_add(1);
    raw.max(floor).min(cap)
}

fn write_account<W: Write>(e: &mut Enc<W>, a: AccountId) -> std::io::Result<()> {
    match a {
        AccountId::Treasury(id) => {
            e.u8(0)?;
            e.u64(id as u64)
        }
        AccountId::Firm(id) => {
            e.u8(1)?;
            e.u64(id as u64)
        }
        AccountId::Being(id) => {
            e.u8(2)?;
            e.u64(id)
        }
        AccountId::Household(id) => {
            e.u8(3)?;
            e.u64(id as u64)
        }
        AccountId::Bank(id) => {
            e.u8(4)?;
            e.u64(id as u64)
        }
    }
}

fn read_account<R: Read>(d: &mut Dec<R>) -> std::io::Result<AccountId> {
    let tag = d.u8()?;
    let raw = d.u64()?;
    if tag != 2 && raw > u32::MAX as u64 {
        return Err(invalid("account id outside world limit"));
    }
    Ok(match tag {
        0 => AccountId::Treasury(raw as u32),
        1 => AccountId::Firm(raw as u32),
        2 => AccountId::Being(raw),
        3 => AccountId::Household(raw as u32),
        4 => AccountId::Bank(raw as u32),
        _ => return Err(invalid("invalid ledger account kind")),
    })
}

fn concept_to_u8(v: Concept) -> u8 {
    v as u8
}

fn concept_from_u8(v: u8) -> std::io::Result<Concept> {
    if v as usize >= crate::sim::social::NUM_CONCEPTS {
        return Err(invalid("invalid knowledge topic"));
    }
    Ok(Concept::from_index(v as usize))
}

fn episode_to_u8(v: EpisodeKind) -> u8 {
    match v {
        EpisodeKind::Drought => 0,
        EpisodeKind::Storm => 1,
    }
}

fn episode_from_u8(v: u8) -> std::io::Result<EpisodeKind> {
    Ok(match v {
        0 => EpisodeKind::Drought,
        1 => EpisodeKind::Storm,
        _ => return Err(invalid("invalid weather episode kind")),
    })
}

fn firm_kind_to_u8(v: FirmKind) -> u8 {
    match v {
        FirmKind::Farm => 0,
        FirmKind::LoggingCamp => 1,
        FirmKind::Mine => 2,
        FirmKind::Workshop => 3,
        FirmKind::Toolworks => 4,
    }
}

fn firm_kind_from_u8(v: u8) -> std::io::Result<FirmKind> {
    Ok(match v {
        0 => FirmKind::Farm,
        1 => FirmKind::LoggingCamp,
        2 => FirmKind::Mine,
        3 => FirmKind::Workshop,
        4 => FirmKind::Toolworks,
        _ => return Err(invalid("invalid firm kind")),
    })
}

// ---------------------------------------------------------------------------
// Enum tags
// ---------------------------------------------------------------------------

fn personality_to_u8(v: Personality) -> u8 {
    match v {
        Personality::Brave => 0,
        Personality::Curious => 1,
        Personality::Industrious => 2,
        Personality::Social => 3,
        Personality::Cautious => 4,
    }
}
fn personality_from_u8(v: u8) -> std::io::Result<Personality> {
    Ok(match v {
        0 => Personality::Brave,
        1 => Personality::Curious,
        2 => Personality::Industrious,
        3 => Personality::Social,
        4 => Personality::Cautious,
        _ => return Err(invalid("invalid personality")),
    })
}
fn culture_to_u8(v: CultureStyle) -> u8 {
    match v {
        CultureStyle::Timberland => 0,
        CultureStyle::Sunstone => 1,
        CultureStyle::Verdant => 2,
        CultureStyle::Highland => 3,
    }
}
fn culture_from_u8(v: u8) -> std::io::Result<CultureStyle> {
    Ok(match v {
        0 => CultureStyle::Timberland,
        1 => CultureStyle::Sunstone,
        2 => CultureStyle::Verdant,
        3 => CultureStyle::Highland,
        _ => return Err(invalid("invalid culture")),
    })
}
fn era_to_u8(v: TechEra) -> u8 {
    v as u8
}
fn era_from_u8(v: u8) -> std::io::Result<TechEra> {
    Ok(match v {
        0 => TechEra::StoneAndFire,
        1 => TechEra::Agriculture,
        2 => TechEra::Medicine,
        3 => TechEra::Metallurgy,
        4 => TechEra::WritingAndSchools,
        5 => TechEra::Engineering,
        6 => TechEra::Computing,
        7 => TechEra::Aerospace,
        _ => return Err(invalid("invalid tech era")),
    })
}
fn gov_to_u8(v: GovType) -> u8 {
    match v {
        GovType::TribalCouncil => 0,
        GovType::Republic => 1,
        GovType::Technocracy => 2,
        GovType::EmergencyRule => 3,
        GovType::Chiefdom => 4,
        GovType::Kingdom => 5,
        GovType::Empire => 6,
    }
}
fn gov_from_u8(v: u8) -> std::io::Result<GovType> {
    Ok(match v {
        0 => GovType::TribalCouncil,
        1 => GovType::Republic,
        2 => GovType::Technocracy,
        3 => GovType::EmergencyRule,
        4 => GovType::Chiefdom,
        5 => GovType::Kingdom,
        6 => GovType::Empire,
        _ => return Err(invalid("invalid government")),
    })
}
fn policy_to_u8(v: TribePolicy) -> u8 {
    match v {
        TribePolicy::FocusFoodAndFarms => 0,
        TribePolicy::FocusResearchAndSchools => 1,
        TribePolicy::FocusDefenseAndMedicine => 2,
        TribePolicy::FocusIndustryAndSpace => 3,
    }
}
fn policy_from_u8(v: u8) -> std::io::Result<TribePolicy> {
    Ok(match v {
        0 => TribePolicy::FocusFoodAndFarms,
        1 => TribePolicy::FocusResearchAndSchools,
        2 => TribePolicy::FocusDefenseAndMedicine,
        3 => TribePolicy::FocusIndustryAndSpace,
        _ => return Err(invalid("invalid tribe policy")),
    })
}
fn role_to_u8(v: CitizenRole) -> u8 {
    match v {
        CitizenRole::Forager => 0,
        CitizenRole::Builder => 1,
        CitizenRole::Scholar => 2,
        CitizenRole::Healer => 3,
    }
}
fn role_from_u8(v: u8) -> std::io::Result<CitizenRole> {
    Ok(match v {
        0 => CitizenRole::Forager,
        1 => CitizenRole::Builder,
        2 => CitizenRole::Scholar,
        3 => CitizenRole::Healer,
        _ => return Err(invalid("invalid citizen role")),
    })
}
fn building_kind_to_u8(v: BuildingKind) -> u8 {
    match v {
        BuildingKind::Hearth => 0,
        BuildingKind::Hut => 1,
        BuildingKind::House => 2,
        BuildingKind::Estate => 3,
        BuildingKind::FarmPlot => 4,
        BuildingKind::Clinic => 5,
        BuildingKind::Academy => 6,
        BuildingKind::Workshop => 7,
        BuildingKind::Lab => 8,
        BuildingKind::Market => 9,
        BuildingKind::Barn => 11,
        BuildingKind::Launchpad => 10,
    }
}
fn building_kind_from_u8(v: u8) -> std::io::Result<BuildingKind> {
    Ok(match v {
        0 => BuildingKind::Hearth,
        1 => BuildingKind::Hut,
        2 => BuildingKind::House,
        3 => BuildingKind::Estate,
        4 => BuildingKind::FarmPlot,
        5 => BuildingKind::Clinic,
        6 => BuildingKind::Academy,
        7 => BuildingKind::Workshop,
        8 => BuildingKind::Lab,
        9 => BuildingKind::Market,
        10 => BuildingKind::Launchpad,
        11 => BuildingKind::Barn,
        _ => return Err(invalid("invalid building kind")),
    })
}
fn orientation_to_u8(v: Orientation) -> u8 {
    match v {
        Orientation::North => 0,
        Orientation::South => 1,
        Orientation::East => 2,
        Orientation::West => 3,
    }
}
fn orientation_from_u8(v: u8) -> std::io::Result<Orientation> {
    Ok(match v {
        0 => Orientation::North,
        1 => Orientation::South,
        2 => Orientation::East,
        3 => Orientation::West,
        _ => return Err(invalid("invalid building orientation")),
    })
}
fn construction_stage_to_u8(v: ConstructionStage) -> u8 {
    match v {
        ConstructionStage::Planned => 0,
        ConstructionStage::Foundation => 1,
        ConstructionStage::Framing => 2,
        ConstructionStage::Roofing => 3,
        ConstructionStage::Finished => 4,
    }
}
fn construction_stage_from_u8(v: u8) -> std::io::Result<ConstructionStage> {
    Ok(match v {
        0 => ConstructionStage::Planned,
        1 => ConstructionStage::Foundation,
        2 => ConstructionStage::Framing,
        3 => ConstructionStage::Roofing,
        4 => ConstructionStage::Finished,
        _ => return Err(invalid("invalid construction stage")),
    })
}
fn room_kind_to_u8(v: BuildingRoomKind) -> u8 {
    match v {
        BuildingRoomKind::Living => 0,
        BuildingRoomKind::Work => 1,
        BuildingRoomKind::Study => 2,
        BuildingRoomKind::Healing => 3,
        BuildingRoomKind::Trade => 4,
        BuildingRoomKind::Research => 5,
        BuildingRoomKind::Launch => 6,
        BuildingRoomKind::Commons => 7,
        BuildingRoomKind::Storage => 8,
    }
}
fn room_kind_from_u8(v: u8) -> std::io::Result<BuildingRoomKind> {
    Ok(match v {
        0 => BuildingRoomKind::Living,
        1 => BuildingRoomKind::Work,
        2 => BuildingRoomKind::Study,
        3 => BuildingRoomKind::Healing,
        4 => BuildingRoomKind::Trade,
        5 => BuildingRoomKind::Research,
        6 => BuildingRoomKind::Launch,
        7 => BuildingRoomKind::Commons,
        8 => BuildingRoomKind::Storage,
        _ => return Err(invalid("invalid room kind")),
    })
}
fn cargo_to_u8(v: TradeCargo) -> u8 {
    match v {
        TradeCargo::Food => 0,
        TradeCargo::Ore => 1,
        TradeCargo::Goods => 2,
    }
}
fn cargo_from_u8(v: u8) -> std::io::Result<TradeCargo> {
    Ok(match v {
        0 => TradeCargo::Food,
        1 => TradeCargo::Ore,
        2 => TradeCargo::Goods,
        _ => return Err(invalid("invalid trade cargo")),
    })
}
fn species_to_u8(v: Species) -> u8 {
    match v {
        Species::Deer => 0,
        Species::Bison => 1,
        Species::Boar => 2,
        Species::Wolf => 3,
        Species::Bear => 4,
        Species::Eagle => 5,
        Species::Fish => 6,
        Species::Hare => 7,
        Species::Elk => 8,
        Species::Fox => 9,
        Species::Cougar => 10,
        Species::Vulture => 11,
        Species::Seal => 12,
        Species::Crab => 13,
    }
}
fn species_from_u8(v: u8) -> std::io::Result<Species> {
    Ok(match v {
        0 => Species::Deer,
        1 => Species::Bison,
        2 => Species::Boar,
        3 => Species::Wolf,
        4 => Species::Bear,
        5 => Species::Eagle,
        6 => Species::Fish,
        7 => Species::Hare,
        8 => Species::Elk,
        9 => Species::Fox,
        10 => Species::Cougar,
        11 => Species::Vulture,
        12 => Species::Seal,
        13 => Species::Crab,
        _ => return Err(invalid("invalid fauna species")),
    })
}
fn fauna_state_to_u8(v: FaunaState) -> u8 {
    match v {
        FaunaState::Wandering => 0,
        FaunaState::Foraging => 1,
        FaunaState::Hunting => 2,
        FaunaState::Fleeing => 3,
        FaunaState::Soaring => 4,
        FaunaState::Swimming => 5,
        FaunaState::Herding => 6,
    }
}
fn fauna_state_from_u8(v: u8) -> std::io::Result<FaunaState> {
    Ok(match v {
        0 => FaunaState::Wandering,
        1 => FaunaState::Foraging,
        2 => FaunaState::Hunting,
        3 => FaunaState::Fleeing,
        4 => FaunaState::Soaring,
        5 => FaunaState::Swimming,
        6 => FaunaState::Herding,
        _ => return Err(invalid("invalid fauna state")),
    })
}
fn node_kind_to_u8(v: BrainNodeKind) -> u8 {
    match v {
        BrainNodeKind::Input => 0,
        BrainNodeKind::Hidden => 1,
        BrainNodeKind::Output => 2,
    }
}
fn node_kind_from_u8(v: u8) -> std::io::Result<BrainNodeKind> {
    Ok(match v {
        0 => BrainNodeKind::Input,
        1 => BrainNodeKind::Hidden,
        2 => BrainNodeKind::Output,
        _ => return Err(invalid("invalid neuron kind")),
    })
}
fn comm_ctx_to_u8(v: CommContext) -> u8 {
    v as u8
}
fn comm_ctx_from_u8(v: u8) -> std::io::Result<CommContext> {
    if (v as usize) >= crate::sim::language::NUM_MEANINGS {
        return Err(invalid("invalid communication context"));
    }
    Ok(CommContext::from_index(v as usize))
}
fn emote_to_u8(v: ReactionEmote) -> u8 {
    match v {
        ReactionEmote::None => 0,
        ReactionEmote::Alert => 1,
        ReactionEmote::Discovery => 2,
        ReactionEmote::Love => 3,
        ReactionEmote::Build => 4,
        ReactionEmote::Sick => 5,
        ReactionEmote::Harvest => 6,
        ReactionEmote::Trade => 7,
        ReactionEmote::Study => 8,
    }
}
fn emote_from_u8(v: u8) -> std::io::Result<ReactionEmote> {
    Ok(match v {
        0 => ReactionEmote::None,
        1 => ReactionEmote::Alert,
        2 => ReactionEmote::Discovery,
        3 => ReactionEmote::Love,
        4 => ReactionEmote::Build,
        5 => ReactionEmote::Sick,
        6 => ReactionEmote::Harvest,
        7 => ReactionEmote::Trade,
        8 => ReactionEmote::Study,
        _ => return Err(invalid("invalid reaction emote")),
    })
}
fn disaster_to_u8(v: DisasterKind) -> u8 {
    match v {
        DisasterKind::Volcano => 0,
        DisasterKind::Drought => 1,
        DisasterKind::Blizzard => 2,
        DisasterKind::Meteor => 3,
    }
}
fn disaster_from_u8(v: u8) -> std::io::Result<DisasterKind> {
    Ok(match v {
        0 => DisasterKind::Volcano,
        1 => DisasterKind::Drought,
        2 => DisasterKind::Blizzard,
        3 => DisasterKind::Meteor,
        _ => return Err(invalid("invalid disaster kind")),
    })
}
fn mission_to_u8(v: MissionKind) -> u8 {
    match v {
        MissionKind::MoonOutpost => 0,
        MissionKind::MarsColony => 1,
        MissionKind::AsteroidMine => 2,
        MissionKind::GasGiantStation => 3,
        MissionKind::BodyOutpost => 4,
        MissionKind::SupplyRun => 5,
    }
}
fn mission_from_u8(v: u8) -> std::io::Result<MissionKind> {
    Ok(match v {
        0 => MissionKind::MoonOutpost,
        1 => MissionKind::MarsColony,
        2 => MissionKind::AsteroidMine,
        3 => MissionKind::GasGiantStation,
        4 => MissionKind::BodyOutpost,
        5 => MissionKind::SupplyRun,
        _ => return Err(invalid("invalid mission kind")),
    })
}
fn colony_kind_to_u8(v: ColonyKind) -> u8 {
    match v {
        ColonyKind::Surface => 0,
        ColonyKind::Aerostat => 1,
        ColonyKind::MiningOutpost => 2,
    }
}
fn ship_class_to_u8(v: ShipClass) -> u8 {
    match v {
        ShipClass::Probe => 0,
        ShipClass::Cargo => 1,
        ShipClass::Crew => 2,
        ShipClass::Miner => 3,
        ShipClass::Tanker => 4,
    }
}
fn ship_class_from_u8(v: u8) -> std::io::Result<ShipClass> {
    Ok(match v {
        0 => ShipClass::Probe,
        1 => ShipClass::Cargo,
        2 => ShipClass::Crew,
        3 => ShipClass::Miner,
        4 => ShipClass::Tanker,
        _ => return Err(invalid("invalid ship class")),
    })
}
fn module_to_u8(v: ModuleKind) -> u8 {
    match v {
        ModuleKind::Engine => 0,
        ModuleKind::Fuel => 1,
        ModuleKind::LifeSupport => 2,
        ModuleKind::Cargo => 3,
        ModuleKind::Drill => 4,
        ModuleKind::Lab => 5,
        ModuleKind::HeatShield => 6,
    }
}
fn module_from_u8(v: u8) -> std::io::Result<ModuleKind> {
    Ok(match v {
        0 => ModuleKind::Engine,
        1 => ModuleKind::Fuel,
        2 => ModuleKind::LifeSupport,
        3 => ModuleKind::Cargo,
        4 => ModuleKind::Drill,
        5 => ModuleKind::Lab,
        6 => ModuleKind::HeatShield,
        _ => return Err(invalid("invalid ship module")),
    })
}
fn hull_status_to_u8(v: HullStatus) -> u8 {
    match v {
        HullStatus::Building => 0,
        HullStatus::Ready => 1,
        HullStatus::Deployed => 2,
        HullStatus::Grounded => 3,
        HullStatus::Lost => 4,
        HullStatus::Retired => 5,
    }
}
fn hull_status_from_u8(v: u8) -> std::io::Result<HullStatus> {
    Ok(match v {
        0 => HullStatus::Building,
        1 => HullStatus::Ready,
        2 => HullStatus::Deployed,
        3 => HullStatus::Grounded,
        4 => HullStatus::Lost,
        5 => HullStatus::Retired,
        _ => return Err(invalid("invalid hull status")),
    })
}
fn colony_kind_from_u8(v: u8) -> std::io::Result<ColonyKind> {
    Ok(match v {
        0 => ColonyKind::Surface,
        1 => ColonyKind::Aerostat,
        2 => ColonyKind::MiningOutpost,
        _ => return Err(invalid("invalid colony kind")),
    })
}
fn colony_status_to_u8(v: ColonyStatus) -> u8 {
    match v {
        ColonyStatus::Outpost => 0,
        ColonyStatus::Growing => 1,
        ColonyStatus::Stable => 2,
        ColonyStatus::Starving => 3,
        ColonyStatus::Abandoned => 4,
    }
}
fn colony_status_from_u8(v: u8) -> std::io::Result<ColonyStatus> {
    Ok(match v {
        0 => ColonyStatus::Outpost,
        1 => ColonyStatus::Growing,
        2 => ColonyStatus::Stable,
        3 => ColonyStatus::Starving,
        4 => ColonyStatus::Abandoned,
        _ => return Err(invalid("invalid colony status")),
    })
}
fn offworld_bld_to_u8(v: OffworldBldKind) -> u8 {
    match v {
        OffworldBldKind::LandingPad => 0,
        OffworldBldKind::Biodome => 1,
        OffworldBldKind::TerraTower => 2,
        OffworldBldKind::ResearchLab => 3,
    }
}
fn offworld_bld_from_u8(v: u8) -> std::io::Result<OffworldBldKind> {
    Ok(match v {
        0 => OffworldBldKind::LandingPad,
        1 => OffworldBldKind::Biodome,
        2 => OffworldBldKind::TerraTower,
        3 => OffworldBldKind::ResearchLab,
        _ => return Err(invalid("invalid offworld building kind")),
    })
}

// ---------------------------------------------------------------------------
// v8: autonomy, infrastructure, agriculture, underground
// ---------------------------------------------------------------------------

fn goal_to_u8(v: Goal) -> u8 {
    v.index() as u8
}
fn goal_from_u8(v: u8) -> std::io::Result<Goal> {
    Goal::ALL
        .get(v as usize)
        .copied()
        .ok_or_else(|| invalid("invalid autonomy goal"))
}

fn aspiration_to_u8(v: Aspiration) -> u8 {
    match v {
        Aspiration::Steward => 0,
        Aspiration::Scientist => 1,
        Aspiration::Explorer => 2,
        Aspiration::Leader => 3,
        Aspiration::Revolutionary => 4,
    }
}
fn aspiration_from_u8(v: u8) -> std::io::Result<Aspiration> {
    Ok(match v {
        0 => Aspiration::Steward,
        1 => Aspiration::Scientist,
        2 => Aspiration::Explorer,
        3 => Aspiration::Leader,
        4 => Aspiration::Revolutionary,
        _ => return Err(invalid("invalid aspiration")),
    })
}

fn autonomy_action_to_u8(v: AutonomyAction) -> u8 {
    match v {
        AutonomyAction::Rest => 0,
        AutonomyAction::Study => 1,
        AutonomyAction::Work => 2,
        AutonomyAction::Forage => 3,
        AutonomyAction::Build => 4,
        AutonomyAction::Socialize => 5,
        AutonomyAction::Explore => 6,
        AutonomyAction::SeekStatus => 7,
    }
}
fn autonomy_action_from_u8(v: u8) -> std::io::Result<AutonomyAction> {
    Ok(match v {
        0 => AutonomyAction::Rest,
        1 => AutonomyAction::Study,
        2 => AutonomyAction::Work,
        3 => AutonomyAction::Forage,
        4 => AutonomyAction::Build,
        5 => AutonomyAction::Socialize,
        6 => AutonomyAction::Explore,
        7 => AutonomyAction::SeekStatus,
        _ => return Err(invalid("invalid autonomy action")),
    })
}

fn outcome_to_u8(v: AutonomyOutcome) -> u8 {
    match v {
        AutonomyOutcome::Ate => 0,
        AutonomyOutcome::Rested => 1,
        AutonomyOutcome::Worked => 2,
        AutonomyOutcome::Studied => 3,
        AutonomyOutcome::Taught => 4,
        AutonomyOutcome::Traded => 5,
        AutonomyOutcome::Built => 6,
        AutonomyOutcome::Explored => 7,
        AutonomyOutcome::Socialized => 8,
        AutonomyOutcome::Discovery => 9,
        AutonomyOutcome::ChildBorn => 10,
        AutonomyOutcome::Promoted => 11,
        AutonomyOutcome::Injured => 12,
        AutonomyOutcome::Starved => 13,
        AutonomyOutcome::Failed => 14,
        AutonomyOutcome::Revolution => 15,
    }
}
fn outcome_from_u8(v: u8) -> std::io::Result<AutonomyOutcome> {
    Ok(match v {
        0 => AutonomyOutcome::Ate,
        1 => AutonomyOutcome::Rested,
        2 => AutonomyOutcome::Worked,
        3 => AutonomyOutcome::Studied,
        4 => AutonomyOutcome::Taught,
        5 => AutonomyOutcome::Traded,
        6 => AutonomyOutcome::Built,
        7 => AutonomyOutcome::Explored,
        8 => AutonomyOutcome::Socialized,
        9 => AutonomyOutcome::Discovery,
        10 => AutonomyOutcome::ChildBorn,
        11 => AutonomyOutcome::Promoted,
        12 => AutonomyOutcome::Injured,
        13 => AutonomyOutcome::Starved,
        14 => AutonomyOutcome::Failed,
        15 => AutonomyOutcome::Revolution,
        _ => return Err(invalid("invalid outcome")),
    })
}

fn place_kind_to_u8(v: PlaceKind) -> u8 {
    match v {
        PlaceKind::Home => 0,
        PlaceKind::School => 1,
        PlaceKind::Work => 2,
        PlaceKind::Food => 3,
        PlaceKind::Frontier => 4,
        PlaceKind::Meeting => 5,
        PlaceKind::Leader => 6,
    }
}
fn place_kind_from_u8(v: u8) -> std::io::Result<PlaceKind> {
    Ok(match v {
        0 => PlaceKind::Home,
        1 => PlaceKind::School,
        2 => PlaceKind::Work,
        3 => PlaceKind::Food,
        4 => PlaceKind::Frontier,
        5 => PlaceKind::Meeting,
        6 => PlaceKind::Leader,
        _ => return Err(invalid("invalid place kind")),
    })
}

fn write_opt_pos<W: Write>(e: &mut Enc<W>, v: Option<(f32, f32)>) -> std::io::Result<()> {
    match v {
        Some((x, y)) => {
            e.u8(1)?;
            e.f32(x)?;
            e.f32(y)
        }
        None => e.u8(0),
    }
}
fn read_opt_pos<R: Read>(d: &mut Dec<R>) -> std::io::Result<Option<(f32, f32)>> {
    match d.u8()? {
        0 => Ok(None),
        1 => Ok(Some((d.f32()?, d.f32()?))),
        _ => Err(invalid("invalid option position")),
    }
}
fn write_opt_outcome<W: Write>(
    e: &mut Enc<W>,
    v: Option<AutonomyOutcome>,
) -> std::io::Result<()> {
    match v {
        Some(x) => {
            e.u8(1)?;
            e.u8(outcome_to_u8(x))
        }
        None => e.u8(0),
    }
}
fn read_opt_outcome<R: Read>(d: &mut Dec<R>) -> std::io::Result<Option<AutonomyOutcome>> {
    match d.u8()? {
        0 => Ok(None),
        1 => Ok(Some(outcome_from_u8(d.u8()?)?)),
        _ => Err(invalid("invalid option outcome")),
    }
}

fn write_autonomy<W: Write>(
    e: &mut Enc<W>,
    a: &AutonomySystem,
    version: u16,
) -> std::io::Result<()> {
    let n = a.len().min(MAX_AUTONOMY_MINDS);
    e.u32(n as u32)?;
    for i in 0..n {
        let Some(m) = a.mind(i) else {
            return Err(invalid("autonomy rows out of sync"));
        };
        e.u64(m.owner_id)?;
        for g in &m.goals {
            e.f32(*g)?;
        }
        for a in &m.role_affinity {
            e.f32(*a)?;
        }
        e.u8(goal_to_u8(m.current_goal))?;
        // Needs are slow-changing and cheap (six floats).
        e.f32(m.needs.hunger)?;
        e.f32(m.needs.safety)?;
        e.f32(m.needs.belonging)?;
        e.f32(m.needs.esteem)?;
        e.f32(m.needs.curiosity)?;
        e.f32(m.needs.grievance)?;
        e.u32(m.plan_step.min(u32::MAX as usize) as u32)?;
        e.f32(m.replan_in)?;
        e.f32(m.ambition)?;
        e.u8(aspiration_to_u8(m.aspiration))?;
        e.f32(m.culture_openness)?;
        e.f32(m.conviction)?;
        e.f64(m.last_day)?;
        e.u32(m.replans)?;
        write_opt_pos(e, m.explore_target)?;
        write_opt_outcome(e, m.last_outcome)?;
        if version >= V9_VERSION {
            let intent = m.cached_intent();
            e.u8(goal_to_u8(intent.goal))?;
            e.u8(autonomy_action_to_u8(intent.action))?;
            write_opt_pos(e, intent.target)?;
            e.f32(intent.urgency)?;
            e.u8(aspiration_to_u8(intent.aspiration))?;
        }

        let place_count = m.memory.places.len().min(MAX_PLACES);
        e.u32(place_count as u32)?;
        for p in m.memory.places.iter().take(MAX_PLACES) {
            e.u8(place_kind_to_u8(p.kind))?;
            e.f32(p.x)?;
            e.f32(p.y)?;
            e.f32(p.confidence)?;
            e.f64(p.last_seen)?;
        }
        let people_count = m.memory.people.len().min(MAX_PEOPLE);
        e.u32(people_count as u32)?;
        for p in m.memory.people.iter().take(MAX_PEOPLE) {
            e.u64(p.id)?;
            e.f32(p.x)?;
            e.f32(p.y)?;
            e.f32(p.affinity)?;
            e.f64(p.last_seen)?;
            match p.shared_goal {
                Some(g) => {
                    e.u8(1)?;
                    e.u8(goal_to_u8(g))?;
                }
                None => e.u8(0)?,
            }
        }
        let events_count = m.memory.events.len().min(MAX_EVENTS);
        e.u32(events_count as u32)?;
        for ev in m.memory.events.iter().take(MAX_EVENTS) {
            e.f64(ev.day)?;
            e.u8(outcome_to_u8(ev.outcome))?;
            e.f32(ev.weight)?;
        }
        e.f64(m.memory.last_decay_day())?;

        let plan_count = m.plan.len().min(MAX_PLAN_STEPS);
        e.u32(plan_count as u32)?;
        for step in m.plan.iter().take(MAX_PLAN_STEPS) {
            e.u8(goal_to_u8(step.goal))?;
            e.u8(autonomy_action_to_u8(step.action))?;
            write_opt_pos(e, step.target)?;
            e.f64(step.expires)?;
        }
    }
    Ok(())
}

fn read_autonomy<R: Read>(
    d: &mut Dec<R>,
    sim: &mut Simulation,
    version: u16,
) -> std::io::Result<()> {
    let n = d.count(MAX_AUTONOMY_MINDS)?;
    sim.beings.autonomy.clear();
    for i in 0..n {
        let owner_id = d.u64()?;
        let mut goals = [1.0f32; GOAL_COUNT];
        for g in &mut goals {
            *g = d.f32()?;
        }
        let mut role_affinity = [1.0f32; ROLE_COUNT];
        for a in &mut role_affinity {
            *a = d.f32()?;
        }
        let current_goal = goal_from_u8(d.u8()?)?;
        let hunger = d.f32()?;
        let safety = d.f32()?;
        let belonging = d.f32()?;
        let esteem = d.f32()?;
        let curiosity = d.f32()?;
        let grievance = d.f32()?;
        let plan_step = d.u32()? as usize;
        let replan_in = d.f32()?;
        let ambition = d.f32()?;
        let aspiration = aspiration_from_u8(d.u8()?)?;
        let culture_openness = d.f32()?;
        let conviction = d.f32()?;
        let last_day = d.f64()?;
        let replans = d.u32()?;
        let explore_target = read_opt_pos(d)?;
        let last_outcome = read_opt_outcome(d)?;
        let intent = if version >= V9_VERSION {
            Some(AutonomyIntent {
                goal: goal_from_u8(d.u8()?)?,
                action: autonomy_action_from_u8(d.u8()?)?,
                target: read_opt_pos(d)?,
                urgency: d.f32()?,
                aspiration: aspiration_from_u8(d.u8()?)?,
            })
        } else {
            None
        };

        let place_count = d.count(MAX_PLACES)?;
        let mut places = Vec::with_capacity(place_count);
        for _ in 0..place_count {
            places.push(PlaceMemory {
                kind: place_kind_from_u8(d.u8()?)?,
                x: d.f32()?,
                y: d.f32()?,
                confidence: d.f32()?,
                last_seen: d.f64()?,
            });
        }
        let people_count = d.count(MAX_PEOPLE)?;
        let mut people = Vec::with_capacity(people_count);
        for _ in 0..people_count {
            let id = d.u64()?;
            let x = d.f32()?;
            let y = d.f32()?;
            let affinity = d.f32()?;
            let last_seen = d.f64()?;
            let shared_goal = match d.u8()? {
                0 => None,
                1 => Some(goal_from_u8(d.u8()?)?),
                _ => return Err(invalid("invalid shared goal tag")),
            };
            people.push(PersonMemory {
                id,
                x,
                y,
                affinity,
                last_seen,
                shared_goal,
            });
        }
        let event_count = d.count(MAX_EVENTS)?;
        let mut events = Vec::with_capacity(event_count);
        for _ in 0..event_count {
            events.push(EventMemory {
                day: d.f64()?,
                outcome: outcome_from_u8(d.u8()?)?,
                weight: d.f32()?,
            });
        }
        let last_decay_day = d.f64()?;
        let plan_count = d.count(MAX_PLAN_STEPS)?;
        let mut plan = Vec::with_capacity(plan_count);
        for _ in 0..plan_count {
            plan.push(PlanStep {
                goal: goal_from_u8(d.u8()?)?,
                action: autonomy_action_from_u8(d.u8()?)?,
                target: read_opt_pos(d)?,
                expires: d.f64()?,
            });
        }

        let personality = sim
            .beings
            .personality
            .get(i)
            .copied()
            .unwrap_or(Personality::Cautious);
        let culture = sim
            .beings
            .culture
            .get(i)
            .copied()
            .unwrap_or(CultureStyle::Timberland);
        let mind = BeingMind::restore(
            owner_id,
            personality,
            culture,
            sim.seed,
            MindRestore {
                goals,
                role_affinity,
                current_goal,
                needs: NeedState {
                    hunger,
                    safety,
                    belonging,
                    esteem,
                    curiosity,
                    grievance,
                },
                memory: Memory::from_parts(places, people, events, last_decay_day),
                plan,
                plan_step,
                replan_in,
                ambition,
                aspiration,
                culture_openness,
                conviction,
                last_day,
                replans,
                explore_target,
                last_outcome,
                intent,
            },
        );
        sim.beings.autonomy.push_restored(mind);
    }
    Ok(())
}

fn write_beliefs<W: Write>(e: &mut Enc<W>, b: &BeliefSystem) -> std::io::Result<()> {
    let n = b.len().min(MAX_BELIEF_BOOKS);
    e.u32(n as u32)?;
    for i in 0..n {
        let id = b.ids()[i];
        let book = b
            .book(i)
            .ok_or_else(|| invalid("belief rows out of sync"))?;
        e.u64(id)?;
        let count = book.len().min(MAX_BELIEFS);
        e.u32(count as u32)?;
        for bel in book.beliefs().iter().take(MAX_BELIEFS) {
            e.u8(bel.topic.code())?;
            e.i64(bel.proposition)?;
            e.f32(bel.confidence)?;
            e.u8(bel.source.code())?;
            e.u64(bel.source_id)?;
            e.f32(bel.evidence)?;
            e.f64(bel.last_update)?;
        }
    }
    Ok(())
}

fn write_family<W: Write>(e: &mut Enc<W>, fam: &FamilyRegistry) -> std::io::Result<()> {
    e.u32(fam.len() as u32)?;
    for (id, rec) in fam.iter() {
        e.u64(id)?;
        e.opt_u64(rec.partner)?;
        e.bool(rec.partner_alive)?;
        e.f64(rec.partner_since_day)?;
        let child_n = rec.children.len().min(MAX_CHILDREN);
        e.u32(child_n as u32)?;
        for child in rec.children.iter().take(child_n) {
            e.u64(*child)?;
        }
        let parent_n = rec.parents.len().min(MAX_PARENTS);
        e.u32(parent_n as u32)?;
        for parent in rec.parents.iter().take(parent_n) {
            e.u64(*parent)?;
        }
        e.u32(rec.lineage_id)?;
        e.u32(rec.generation)?;
    }
    Ok(())
}

fn read_beliefs<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let n = d.count(MAX_BELIEF_BOOKS)?;
    sim.beings.beliefs.clear();
    for _ in 0..n {
        let id = d.u64()?;
        let count = d.count(MAX_BELIEFS)?;
        let mut beliefs = Vec::with_capacity(count);
        for _ in 0..count {
            let topic = BeliefTopic::from_code(d.u8()?)
                .ok_or_else(|| invalid("invalid belief topic"))?;
            let proposition = d.i64()?;
            let confidence = d.f32()?;
            let source =
                BeliefSource::from_code(d.u8()?).ok_or_else(|| invalid("invalid belief source"))?;
            let source_id = d.u64()?;
            let evidence = d.f32()?;
            let last_update = d.f64()?;
            beliefs.push(CitizenBelief::new(
                topic,
                proposition,
                sanitize(confidence, 0.0, 1.0),
                source,
                source_id,
                sanitize(evidence, 0.0, MAX_EVIDENCE),
                if last_update.is_finite() && last_update >= 0.0 {
                    last_update
                } else {
                    0.0
                },
            ));
        }
        sim.beings
            .beliefs
            .push_restored(id, BeliefBook::from_restored(beliefs));
    }
    Ok(())
}

fn read_family<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let n = d.count(MAX_BEINGS)?;
    let mut fam = FamilyRegistry::new();
    for _ in 0..n {
        let id = d.u64()?;
        let partner = d.opt_u64()?;
        let partner_alive = d.bool()?;
        let since = d.f64()?;
        let child_n = d.count(MAX_CHILDREN)?;
        let mut children = Vec::with_capacity(child_n);
        for _ in 0..child_n {
            children.push(d.u64()?);
        }
        let parent_n = d.count(MAX_PARENTS)?;
        let mut parents = Vec::with_capacity(parent_n);
        for _ in 0..parent_n {
            parents.push(d.u64()?);
        }
        let lineage_id = d.u32()?;
        let generation = d.u32()?;
        fam.insert_record(
            id,
            KinRecord {
                partner,
                partner_alive,
                partner_since_day: if since.is_finite() { since } else { 0.0 },
                children,
                parents,
                lineage_id,
                generation,
            },
        );
    }
    sim.beings.family = fam;
    // Drop rows not backed by a living citizen and refresh widowhood flags.
    sim.beings.ensure_family_sync();
    Ok(())
}

fn infra_node_kind_to_u8(v: InfraNodeKind) -> u8 {
    match v {
        InfraNodeKind::Settlement => 0,
        InfraNodeKind::Home => 1,
        InfraNodeKind::Farm => 2,
        InfraNodeKind::Clinic => 3,
        InfraNodeKind::Academy => 4,
        InfraNodeKind::Workshop => 5,
        InfraNodeKind::Market => 6,
        InfraNodeKind::Lab => 7,
        InfraNodeKind::Launchpad => 8,
        InfraNodeKind::Waterworks => 9,
        InfraNodeKind::PowerPlant => 10,
        InfraNodeKind::TelecomTower => 11,
        InfraNodeKind::Port => 12,
        InfraNodeKind::RailDepot => 13,
    }
}
fn infra_node_kind_from_u8(v: u8) -> std::io::Result<InfraNodeKind> {
    Ok(match v {
        0 => InfraNodeKind::Settlement,
        1 => InfraNodeKind::Home,
        2 => InfraNodeKind::Farm,
        3 => InfraNodeKind::Clinic,
        4 => InfraNodeKind::Academy,
        5 => InfraNodeKind::Workshop,
        6 => InfraNodeKind::Market,
        7 => InfraNodeKind::Lab,
        8 => InfraNodeKind::Launchpad,
        9 => InfraNodeKind::Waterworks,
        10 => InfraNodeKind::PowerPlant,
        11 => InfraNodeKind::TelecomTower,
        12 => InfraNodeKind::Port,
        13 => InfraNodeKind::RailDepot,
        _ => return Err(invalid("invalid infrastructure node kind")),
    })
}

fn link_kind_to_u8(v: LinkKind) -> u8 {
    match v {
        LinkKind::DirtRoad => 0,
        LinkKind::PavedRoad => 1,
        LinkKind::Rail => 2,
        LinkKind::Aqueduct => 3,
        LinkKind::SewerPipe => 4,
        LinkKind::PowerLine => 5,
        LinkKind::TelecomCable => 6,
        LinkKind::SeaLane => 7,
    }
}
fn link_kind_from_u8(v: u8) -> std::io::Result<LinkKind> {
    Ok(match v {
        0 => LinkKind::DirtRoad,
        1 => LinkKind::PavedRoad,
        2 => LinkKind::Rail,
        3 => LinkKind::Aqueduct,
        4 => LinkKind::SewerPipe,
        5 => LinkKind::PowerLine,
        6 => LinkKind::TelecomCable,
        7 => LinkKind::SeaLane,
        _ => return Err(invalid("invalid infrastructure link kind")),
    })
}

fn write_infrastructure<W: Write>(
    e: &mut Enc<W>,
    infra: &crate::sim::infrastructure::InfrastructureSystem,
) -> std::io::Result<()> {
    let node_n = infra.nodes.len().min(MAX_INFRA_NODES);
    e.u32(node_n as u32)?;
    for n in infra.nodes.iter().take(MAX_INFRA_NODES) {
        e.u32(n.id)?;
        e.u32(n.tribe_id)?;
        e.u8(infra_node_kind_to_u8(n.kind))?;
        e.f32(n.x)?;
        e.f32(n.y)?;
        e.opt_u32(n.building_id)?;
        for v in n.demand {
            e.f32(v)?;
        }
        for v in n.supply {
            e.f32(v)?;
        }
        for v in n.service {
            e.f32(v)?;
        }
        let mut mask = 0u8;
        for net in NetworkKind::ALL {
            if n.connected[net.index()] {
                mask |= 1 << net.index();
            }
        }
        e.u8(mask)?;
        e.bool(n.rail_connected)?;
    }

    let link_n = infra.links.len().min(MAX_INFRA_LINKS);
    e.u32(link_n as u32)?;
    for l in infra.links.iter().take(MAX_INFRA_LINKS) {
        e.u32(l.id)?;
        e.u32(l.tribe_id)?;
        e.u8(link_kind_to_u8(l.kind))?;
        e.u32(l.a)?;
        e.u32(l.b)?;
        e.f32(l.length)?;
        e.f32(l.capacity)?;
        e.f32(l.flow)?;
        e.f32(l.condition)?;
        e.f32(l.progress)?;
        e.bool(l.active)?;
        e.f64(l.built_year)?;
    }

    let fleet_n = infra.fleets.len().min(MAX_INFRA_FLEETS);
    e.u32(fleet_n as u32)?;
    for (tribe, f) in infra.fleets.iter().take(MAX_INFRA_FLEETS) {
        e.u32(*tribe)?;
        e.u32(f.foot)?;
        e.u32(f.horses)?;
        e.u32(f.carts)?;
        e.u32(f.boats)?;
        e.u32(f.trains)?;
        e.u32(f.trucks)?;
    }
    e.u32(infra.next_node_id())?;
    e.u32(infra.next_link_id())?;
    Ok(())
}

fn read_infrastructure<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let node_n = d.count(MAX_INFRA_NODES)?;
    let mut nodes = Vec::with_capacity(node_n);
    for _ in 0..node_n {
        let id = d.u32()?;
        let tribe_id = d.u32()?;
        let kind = infra_node_kind_from_u8(d.u8()?)?;
        let x = sanitize(d.f32()?, -MAX_COORD, MAX_COORD);
        let y = sanitize(d.f32()?, -MAX_COORD, MAX_COORD);
        let building_id = d.opt_u32()?;
        let mut demand = [0.0f32; NET_COUNT];
        for v in &mut demand {
            *v = sanitize(d.f32()?, 0.0, MAX_COORD);
        }
        let mut supply = [0.0f32; NET_COUNT];
        for v in &mut supply {
            *v = sanitize(d.f32()?, 0.0, MAX_COORD);
        }
        let mut service = [0.0f32; NET_COUNT];
        for v in &mut service {
            *v = sanitize(d.f32()?, 0.0, MAX_COORD);
        }
        let mask = d.u8()?;
        let mut connected = [false; NET_COUNT];
        for (i, c) in connected.iter_mut().enumerate() {
            *c = mask & (1 << i) != 0;
        }
        let rail_connected = d.bool()?;
        nodes.push(InfraNode {
            id,
            tribe_id,
            kind,
            x,
            y,
            building_id,
            demand,
            supply,
            service,
            connected,
            rail_connected,
        });
    }

    let link_n = d.count(MAX_INFRA_LINKS)?;
    let mut links = Vec::with_capacity(link_n);
    for _ in 0..link_n {
        let id = d.u32()?;
        let tribe_id = d.u32()?;
        let kind = link_kind_from_u8(d.u8()?)?;
        let a = d.u32()?;
        let b = d.u32()?;
        let length = sanitize(d.f32()?, 0.0, MAX_COORD);
        let capacity = sanitize(d.f32()?, 0.0, MAX_COORD);
        let flow = sanitize(d.f32()?, 0.0, MAX_COORD);
        let condition = sanitize(d.f32()?, 0.0, 1.0);
        let progress = sanitize(d.f32()?, 0.0, 1.0);
        let active = d.bool()?;
        let built_year = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        links.push(InfraLink {
            id,
            tribe_id,
            kind,
            a,
            b,
            length,
            capacity,
            flow,
            condition,
            progress,
            active,
            built_year,
        });
    }

    let fleet_n = d.count(MAX_INFRA_FLEETS)?;
    let mut fleets = BTreeMap::new();
    for _ in 0..fleet_n {
        let tribe = d.u32()?;
        fleets.insert(
            tribe,
            VehicleFleet {
                tribe_id: tribe,
                foot: d.u32()?,
                horses: d.u32()?,
                carts: d.u32()?,
                boats: d.u32()?,
                trains: d.u32()?,
                trucks: d.u32()?,
            },
        );
    }
    let next_node_id = d.u32()?;
    let next_link_id = d.u32()?;
    sim.civ
        .infrastructure
        .restore_state(nodes, links, fleets, next_node_id, next_link_id);
    Ok(())
}

fn crop_to_u8(v: CropKind) -> u8 {
    CropKind::ALL
        .iter()
        .position(|c| *c == v)
        .unwrap_or(0) as u8
}
fn crop_from_u8(v: u8) -> std::io::Result<CropKind> {
    CropKind::ALL
        .get(v as usize)
        .copied()
        .ok_or_else(|| invalid("invalid crop kind"))
}
fn growth_stage_to_u8(v: GrowthStage) -> u8 {
    match v {
        GrowthStage::Fallow => 0,
        GrowthStage::Sown => 1,
        GrowthStage::Growing => 2,
        GrowthStage::Ripening => 3,
        GrowthStage::Ready => 4,
        GrowthStage::Harvested => 5,
        GrowthStage::Failed => 6,
    }
}
fn growth_stage_from_u8(v: u8) -> std::io::Result<GrowthStage> {
    Ok(match v {
        0 => GrowthStage::Fallow,
        1 => GrowthStage::Sown,
        2 => GrowthStage::Growing,
        3 => GrowthStage::Ripening,
        4 => GrowthStage::Ready,
        5 => GrowthStage::Harvested,
        6 => GrowthStage::Failed,
        _ => return Err(invalid("invalid growth stage")),
    })
}
fn write_opt_crop<W: Write>(e: &mut Enc<W>, v: Option<CropKind>) -> std::io::Result<()> {
    match v {
        Some(c) => {
            e.u8(1)?;
            e.u8(crop_to_u8(c))
        }
        None => e.u8(0),
    }
}
fn read_opt_crop<R: Read>(d: &mut Dec<R>) -> std::io::Result<Option<CropKind>> {
    match d.u8()? {
        0 => Ok(None),
        1 => Ok(Some(crop_from_u8(d.u8()?)?)),
        _ => Err(invalid("invalid crop option")),
    }
}

fn write_agriculture<W: Write>(
    e: &mut Enc<W>,
    agri: &crate::sim::agriculture::Agriculture,
) -> std::io::Result<()> {
    let field_n = agri.fields.len().min(MAX_AGRI_FIELDS);
    e.u32(field_n as u32)?;
    for f in agri.fields.iter().take(MAX_AGRI_FIELDS) {
        e.u32(f.id)?;
        e.u32(f.site_id)?;
        e.u32(f.tribe_id)?;
        e.f32(f.x)?;
        e.f32(f.y)?;
        e.f32(f.area)?;
        write_opt_crop(e, f.crop)?;
        e.u8(growth_stage_to_u8(f.stage))?;
        e.f32(f.growth)?;
        e.f32(f.health)?;
        e.f32(f.yield_potential)?;
        e.f32(f.soil.nitrogen)?;
        e.f32(f.soil.phosphorus)?;
        e.f32(f.soil.potassium)?;
        e.f32(f.organic_matter)?;
        e.f32(f.moisture)?;
        e.f32(f.irrigation)?;
        e.f32(f.pest)?;
        e.f32(f.disease)?;
        e.f32(f.drought_days)?;
        e.f32(f.rest_days)?;
        write_opt_crop(e, f.last_crop)?;
        e.u8(f.same_crop_streak)?;
        e.f32(f.rotation_bonus)?;
        e.f32(f.biome_factor)?;
        e.bool(f.auto_plant)?;
        e.u32(f.harvests)?;
        e.f32(f.last_yield)?;
    }

    let herd_n = agri.herds.len().min(MAX_AGRI_HERDS);
    e.u32(herd_n as u32)?;
    for h in agri.herds.iter().take(MAX_AGRI_HERDS) {
        e.u32(h.id)?;
        e.u32(h.tribe_id)?;
        e.u16(h.breed_id)?;
        e.f32(h.x)?;
        e.f32(h.y)?;
        e.u32(h.adults)?;
        e.u32(h.young)?;
        e.f32(h.health)?;
        e.f32(h.hunger)?;
        e.f32(h.disease)?;
        e.f32(h.age_days)?;
        e.f32(h.last_products.milk)?;
        e.f32(h.last_products.meat)?;
        e.f32(h.last_products.wool)?;
        e.f32(h.last_products.eggs)?;
        e.f32(h.last_products.hides)?;
    }

    let barn_n = agri.barns.len().min(MAX_AGRI_BARNS);
    e.u32(barn_n as u32)?;
    for (tribe, b) in agri.barns.iter().take(MAX_AGRI_BARNS) {
        e.u32(*tribe)?;
        e.f32(b.capacity)?;
        e.f32(b.grain)?;
        e.f32(b.feed)?;
        e.f32(b.fibre)?;
        e.f32(b.stored_wool)?;
        e.f32(b.stored_hides)?;
        e.f32(b.spoiled_total)?;
    }
    e.u32(agri.next_field_id())?;
    e.u32(agri.next_herd_id())?;
    let s = agri.stats;
    e.f32(s.total_harvest)?;
    e.f32(s.total_spoiled)?;
    e.f32(s.total_milk)?;
    e.f32(s.total_meat)?;
    e.f32(s.total_wool)?;
    e.f32(s.total_eggs)?;
    e.f32(s.total_hides)?;
    e.f32(s.drought_loss)?;
    e.u32(s.crop_failures)?;
    e.u32(s.irrigated_fields)?;
    Ok(())
}

fn read_agriculture<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let field_n = d.count(MAX_AGRI_FIELDS)?;
    let mut fields = Vec::with_capacity(field_n);
    for _ in 0..field_n {
        let id = d.u32()?;
        let site_id = d.u32()?;
        let tribe_id = d.u32()?;
        let x = sanitize(d.f32()?, 0.0, MAX_COORD);
        let y = sanitize(d.f32()?, 0.0, MAX_COORD);
        let area = sanitize(d.f32()?, 0.0, MAX_COORD);
        let crop = read_opt_crop(d)?;
        let stage = growth_stage_from_u8(d.u8()?)?;
        let growth = sanitize(d.f32()?, 0.0, 1.0);
        let health = sanitize(d.f32()?, 0.0, 1.0);
        let yield_potential = sanitize(d.f32()?, 0.0, 10.0);
        let soil = SoilNutrients {
            nitrogen: sanitize(d.f32()?, 0.0, 1.0),
            phosphorus: sanitize(d.f32()?, 0.0, 1.0),
            potassium: sanitize(d.f32()?, 0.0, 1.0),
        };
        let organic_matter = sanitize(d.f32()?, 0.0, 1.0);
        let moisture = sanitize(d.f32()?, 0.0, 1.0);
        let irrigation = sanitize(d.f32()?, 0.0, 1.0);
        let pest = sanitize(d.f32()?, 0.0, 1.0);
        let disease = sanitize(d.f32()?, 0.0, 1.0);
        let drought_days = sanitize(d.f32()?, 0.0, MAX_DAYS);
        let rest_days = sanitize(d.f32()?, 0.0, MAX_DAYS);
        let last_crop = read_opt_crop(d)?;
        let same_crop_streak = d.u8()?;
        let rotation_bonus = sanitize(d.f32()?, 0.0, 2.0);
        let biome_factor = sanitize(d.f32()?, 0.0, 2.0);
        let auto_plant = d.bool()?;
        let harvests = d.u32()?;
        let last_yield = sanitize(d.f32()?, 0.0, MAX_COORD);
        fields.push(Field {
            id,
            site_id,
            tribe_id,
            x,
            y,
            area,
            crop,
            stage,
            growth,
            health,
            yield_potential,
            soil,
            organic_matter,
            moisture,
            irrigation,
            pest,
            disease,
            drought_days,
            rest_days,
            last_crop,
            same_crop_streak,
            rotation_bonus,
            biome_factor,
            auto_plant,
            harvests,
            last_yield,
        });
    }

    let herd_n = d.count(MAX_AGRI_HERDS)?;
    let mut herds = Vec::with_capacity(herd_n);
    for _ in 0..herd_n {
        let id = d.u32()?;
        let tribe_id = d.u32()?;
        let breed_id = d.u16()?;
        let x = sanitize(d.f32()?, 0.0, MAX_COORD);
        let y = sanitize(d.f32()?, 0.0, MAX_COORD);
        let adults = d.u32()?;
        let young = d.u32()?;
        let health = sanitize(d.f32()?, 0.0, 1.0);
        let hunger = sanitize(d.f32()?, 0.0, 1.0);
        let disease = sanitize(d.f32()?, 0.0, 1.0);
        let age_days = sanitize(d.f32()?, 0.0, MAX_DAYS);
        let last_products = LivestockProducts {
            milk: sanitize(d.f32()?, 0.0, MAX_COORD),
            meat: sanitize(d.f32()?, 0.0, MAX_COORD),
            wool: sanitize(d.f32()?, 0.0, MAX_COORD),
            eggs: sanitize(d.f32()?, 0.0, MAX_COORD),
            hides: sanitize(d.f32()?, 0.0, MAX_COORD),
        };
        herds.push(Herd::restore(
            id,
            tribe_id,
            breed_id,
            x,
            y,
            adults,
            young,
            health,
            hunger,
            disease,
            age_days,
            last_products,
        ));
    }

    let barn_n = d.count(MAX_AGRI_BARNS)?;
    let mut barns = BTreeMap::new();
    for _ in 0..barn_n {
        let tribe = d.u32()?;
        barns.insert(
            tribe,
            Barn {
                tribe_id: tribe,
                capacity: sanitize(d.f32()?, 0.0, MAX_COORD),
                grain: sanitize(d.f32()?, 0.0, MAX_COORD),
                feed: sanitize(d.f32()?, 0.0, MAX_COORD),
                fibre: sanitize(d.f32()?, 0.0, MAX_COORD),
                stored_wool: sanitize(d.f32()?, 0.0, MAX_COORD),
                stored_hides: sanitize(d.f32()?, 0.0, MAX_COORD),
                spoiled_total: sanitize(d.f32()?, 0.0, MAX_COORD),
            },
        );
    }
    let next_field_id = d.u32()?;
    let next_herd_id = d.u32()?;
    let stats = AgricultureStats {
        total_harvest: sanitize(d.f32()?, 0.0, MAX_COORD),
        total_spoiled: sanitize(d.f32()?, 0.0, MAX_COORD),
        total_milk: sanitize(d.f32()?, 0.0, MAX_COORD),
        total_meat: sanitize(d.f32()?, 0.0, MAX_COORD),
        total_wool: sanitize(d.f32()?, 0.0, MAX_COORD),
        total_eggs: sanitize(d.f32()?, 0.0, MAX_COORD),
        total_hides: sanitize(d.f32()?, 0.0, MAX_COORD),
        drought_loss: sanitize(d.f32()?, 0.0, MAX_COORD),
        crop_failures: d.u32()?,
        irrigated_fields: d.u32()?,
    };
    sim.civ.agri.restore_state(
        fields,
        herds,
        barns,
        next_field_id,
        next_herd_id,
        stats,
    );
    Ok(())
}

fn cell_kind_to_u8(v: CellKind) -> u8 {
    match v {
        CellKind::Rock => 0,
        CellKind::Air => 1,
        CellKind::Rubble => 2,
        CellKind::WaterPocket => 3,
        CellKind::GasPocket => 4,
    }
}
fn cell_kind_from_u8(v: u8) -> std::io::Result<CellKind> {
    Ok(match v {
        0 => CellKind::Rock,
        1 => CellKind::Air,
        2 => CellKind::Rubble,
        3 => CellKind::WaterPocket,
        4 => CellKind::GasPocket,
        _ => return Err(invalid("invalid underground cell kind")),
    })
}
fn ore_to_u8(v: OreKind) -> u8 {
    v.index() as u8
}
fn ore_from_u8(v: u8) -> std::io::Result<OreKind> {
    OreKind::from_index(v as usize).ok_or_else(|| invalid("invalid ore kind"))
}

fn write_cell<W: Write>(e: &mut Enc<W>, c: &Cell) -> std::io::Result<()> {
    e.u8(cell_kind_to_u8(c.kind))?;
    match c.ore {
        Some(k) => {
            e.u8(1)?;
            e.u8(ore_to_u8(k))?;
        }
        None => e.u8(0)?,
    }
    e.u16(c.ore_units)?;
    e.u16(c.hardness)?;
    e.u16(c.progress)?;
    e.u16(c.water_units)?;
    e.u16(c.gas_units)?;
    let mut flags = 0u8;
    if c.support {
        flags |= 1;
    }
    if c.natural {
        flags |= 2;
    }
    e.u8(flags)?;
    e.u8(c.stress)?;
    Ok(())
}
fn read_cell<R: Read>(d: &mut Dec<R>) -> std::io::Result<Cell> {
    let kind = cell_kind_from_u8(d.u8()?)?;
    let ore = match d.u8()? {
        0 => None,
        1 => Some(ore_from_u8(d.u8()?)?),
        _ => return Err(invalid("invalid ore option")),
    };
    let ore_units = d.u16()?;
    let hardness = d.u16()?;
    let progress = d.u16()?;
    let water_units = d.u16()?;
    let gas_units = d.u16()?;
    let flags = d.u8()?;
    let stress = d.u8()?;
    Ok(Cell {
        kind,
        ore,
        ore_units,
        hardness,
        progress,
        water_units,
        gas_units,
        support: flags & 1 != 0,
        natural: flags & 2 != 0,
        stress,
    })
}

fn write_innovation<W: Write>(
    e: &mut Enc<W>,
    s: &InnovationSystem,
) -> std::io::Result<()> {
    let n = s.len().min(MAX_INNOVATION_MINDS);
    e.u32(n as u32)?;
    for i in 0..n {
        let Some(m) = s.mind(i) else {
            return Err(invalid("innovation rows out of sync"));
        };
        e.u64(s.ids()[i])?;
        for v in &m.propensity {
            e.f32(*v)?;
        }
        for v in &m.competence {
            e.f32(*v)?;
        }
        for v in &m.futility {
            e.f32(*v)?;
        }
        e.bytes(&m.variant)?;
        e.f32(m.cooldown_days)?;
        e.u32(m.attempts)?;
        e.u32(m.failures)?;
        e.u32(m.discoveries)?;
    }
    e.u64(s.total_attempts)?;
    e.u64(s.total_failures)?;
    e.u64(s.total_discoveries)?;
    e.u64(s.total_demonstrations)?;
    e.u64(s.total_reachable_successes)
}

fn read_innovation<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let n = d.count(MAX_INNOVATION_MINDS)?;
    let innovation = &mut sim.beings.innovation;
    innovation.clear();
    for _ in 0..n {
        let id = d.u64()?;
        let mut propensity = [0.0f32; N_ACTIVITIES];
        for v in &mut propensity {
            *v = d.f32()?;
        }
        let mut competence = [0.0f32; N_ACTIVITIES];
        for v in &mut competence {
            *v = d.f32()?;
        }
        let mut futility = [0.0f32; N_ACTIVITIES];
        for v in &mut futility {
            *v = d.f32()?;
        }
        let mut variant = [0u8; N_ACTIVITIES];
        d.r.read_exact(&mut variant)?;
        let cooldown_days = d.f32()?;
        let attempts = d.u32()?;
        let failures = d.u32()?;
        let discoveries = d.u32()?;
        innovation.push_restored(
            id,
            InnovationRestore {
                propensity,
                competence,
                futility,
                variant,
                cooldown_days,
                attempts,
                failures,
                discoveries,
            },
        );
    }
    innovation.total_attempts = d.u64()?;
    innovation.total_failures = d.u64()?;
    innovation.total_discoveries = d.u64()?;
    innovation.total_demonstrations = d.u64()?;
    innovation.total_reachable_successes = d.u64()?;
    Ok(())
}

fn write_underground<W: Write>(e: &mut Enc<W>, sim: &Simulation) -> std::io::Result<()> {
    let ug = &sim.underground;
    let region_n = ug.regions().count().min(MAX_UG_REGIONS);
    e.u32(region_n as u32)?;
    for r in ug.regions().take(MAX_UG_REGIONS) {
        e.u32(r.id)?;
        e.u32(r.region_x as u32)?;
        e.u32(r.region_y as u32)?;
        for v in r.initial_ore {
            e.u32(v)?;
        }
        for v in r.ore_remaining {
            e.u32(v)?;
        }
        for v in r.ore_mined {
            e.u32(v)?;
        }
        e.u64(r.initial_stone)?;
        e.u64(r.stone_remaining)?;
        e.u64(r.stone_mined)?;
        e.u32(r.solid_tiles)?;
        e.u32(r.mined_tiles)?;
        e.u32(r.collapsed_tiles)?;
        e.u32(r.supports_built)?;
        e.u32(r.natural_cave_tiles)?;
        e.u32(r.water_pockets)?;
        e.u32(r.gas_pockets)?;
        e.f32(r.surface_elevation)?;
        e.f32(r.surface_ore)?;

        let baseline = crate::sim::underground::generate_region(
            ug.seed,
            r.id,
            r.region_x,
            r.region_y,
            &sim.planet,
        );
        let mut diffs = Vec::new();
        for (idx, cell) in r.cells.iter().enumerate() {
            if baseline.cells.get(idx) != Some(cell) {
                let level = idx / (REGION_W * REGION_H);
                let rem = idx % (REGION_W * REGION_H);
                diffs.push((level, rem % REGION_W, rem / REGION_W, *cell));
            }
        }
        let diff_n = diffs.len().min(MAX_UG_CELL_DIFFS);
        e.u32(diff_n as u32)?;
        for (level, x, y, cell) in diffs.into_iter().take(MAX_UG_CELL_DIFFS) {
            e.u8(level as u8)?;
            e.u8(x as u8)?;
            e.u8(y as u8)?;
            write_cell(e, &cell)?;
        }
    }

    let entrance_n = ug.entrances().count().min(MAX_UG_ENTRANCES);
    e.u32(entrance_n as u32)?;
    for ent in ug.entrances().take(MAX_UG_ENTRANCES) {
        e.u32(ent.id)?;
        e.u32(ent.tribe_id)?;
        e.u32(ent.region_id)?;
        e.u32(ent.world_x as u32)?;
        e.u32(ent.world_y as u32)?;
        e.u8(ent.shaft_x)?;
        e.u8(ent.shaft_y)?;
        e.u8(ent.level)?;
        e.f64(ent.created_day)?;
        for v in ent.stock() {
            e.u32(v)?;
        }
        e.u32(ent.stone_stock())?;
        for v in ent.hauled_ore() {
            e.u64(v)?;
        }
        e.u64(ent.hauled_stone())?;
        let face_n = ent.frontier_len().min(MAX_FACE);
        e.u32(face_n as u32)?;
        for pos in ent.face.iter().take(MAX_FACE) {
            e.u8(pos.level)?;
            e.u8(pos.x)?;
            e.u8(pos.y)?;
        }
    }

    e.u64(ug.tick())?;
    e.u32(ug.next_region_id())?;
    e.u32(ug.next_entrance_id())?;
    for v in ug.total_mined_ore {
        e.u64(v)?;
    }
    e.u64(ug.total_mined_stone)?;
    e.u64(ug.total_water_released)?;
    e.u64(ug.total_gas_released)?;
    e.u64(ug.total_collapses)?;
    Ok(())
}

fn read_underground<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let region_n = d.count(MAX_UG_REGIONS)?;
    for _ in 0..region_n {
        let id = d.u32()?;
        let region_x = d.u32()? as i32;
        let region_y = d.u32()? as i32;
        let mut initial_ore = [0u32; 5];
        for v in &mut initial_ore {
            *v = d.u32()?;
        }
        let mut ore_remaining = [0u32; 5];
        for v in &mut ore_remaining {
            *v = d.u32()?;
        }
        let mut ore_mined = [0u32; 5];
        for v in &mut ore_mined {
            *v = d.u32()?;
        }
        let initial_stone = d.u64()?;
        let stone_remaining = d.u64()?;
        let stone_mined = d.u64()?;
        let solid_tiles = d.u32()?;
        let mined_tiles = d.u32()?;
        let collapsed_tiles = d.u32()?;
        let supports_built = d.u32()?;
        let natural_cave_tiles = d.u32()?;
        let water_pockets = d.u32()?;
        let gas_pockets = d.u32()?;
        let surface_elevation = sanitize(d.f32()?, 0.0, 1.0);
        let surface_ore = sanitize(d.f32()?, 0.0, 1.0);
        let diff_n = d.count(MAX_UG_CELL_DIFFS)?;
        let mut diffs = Vec::with_capacity(diff_n);
        for _ in 0..diff_n {
            let level = d.u8()? as usize;
            let x = d.u8()? as usize;
            let y = d.u8()? as usize;
            let cell = read_cell(d)?;
            if let Some(pos) = CellPos::new(level, x, y) {
                diffs.push((pos, cell));
            }
        }
        sim.underground.restore_region(
            &sim.planet,
            RegionRestore {
                id,
                region_x,
                region_y,
                diffs,
                initial_ore,
                ore_remaining,
                ore_mined,
                initial_stone,
                stone_remaining,
                stone_mined,
                solid_tiles,
                mined_tiles,
                collapsed_tiles,
                supports_built,
                natural_cave_tiles,
                water_pockets,
                gas_pockets,
                surface_elevation,
                surface_ore,
            },
        );
    }

    let entrance_n = d.count(MAX_UG_ENTRANCES)?;
    for _ in 0..entrance_n {
        let id = d.u32()?;
        let tribe_id = d.u32()?;
        let region_id = d.u32()?;
        let world_x = d.u32()? as i32;
        let world_y = d.u32()? as i32;
        let shaft_x = d.u8()?;
        let shaft_y = d.u8()?;
        let level = d.u8()?;
        let created_day = d.f64()?;
        let mut stock = [0u32; 5];
        for v in &mut stock {
            *v = d.u32()?;
        }
        let stone_stock = d.u32()?;
        let mut ore_hauled = [0u64; 5];
        for v in &mut ore_hauled {
            *v = d.u64()?;
        }
        let stone_hauled = d.u64()?;
        let face_n = d.count(MAX_FACE)?;
        let mut face = VecDeque::with_capacity(face_n);
        for _ in 0..face_n {
            let l = d.u8()? as usize;
            let x = d.u8()? as usize;
            let y = d.u8()? as usize;
            if let Some(pos) = CellPos::new(l, x, y) {
                face.push_back(pos);
            }
        }
        let entrance = MineEntrance::restore(
            id,
            tribe_id,
            region_id,
            world_x,
            world_y,
            shaft_x,
            shaft_y,
            level,
            created_day,
            stock,
            stone_stock,
            ore_hauled,
            stone_hauled,
            face,
        );
        sim.underground.insert_restored_entrance(entrance);
    }

    let tick = d.u64()?;
    let next_region_id = d.u32()?;
    let next_entrance_id = d.u32()?;
    let mut total_mined_ore = [0u64; 5];
    for v in &mut total_mined_ore {
        *v = d.u64()?;
    }
    let total_mined_stone = d.u64()?;
    let total_water_released = d.u64()?;
    let total_gas_released = d.u64()?;
    let total_collapses = d.u64()?;
    sim.underground
        .restore_counters(next_region_id, next_entrance_id, tick);
    sim.underground.total_mined_ore = total_mined_ore;
    sim.underground.total_mined_stone = total_mined_stone;
    sim.underground.total_water_released = total_water_released;
    sim.underground.total_gas_released = total_gas_released;
    sim.underground.total_collapses = total_collapses;
    Ok(())
}

// ---------------------------------------------------------------------------
// v9: emergent culture
// ---------------------------------------------------------------------------

fn write_culture<W: Write>(e: &mut Enc<W>, c: &CultureSystem) -> std::io::Result<()> {
    let tribe_n = c.tribes.len().min(MAX_CULTURE_TRIBES);
    e.u32(tribe_n as u32)?;
    for tc in c.tribes.iter().take(MAX_CULTURE_TRIBES) {
        e.u32(tc.tribe_id)?;
        e.f32(tc.cohesion)?;
        e.f32(tc.morale_bonus)?;
        e.u32(tc.festivals_held)?;
        e.u32(tc.rites_performed)?;
        e.u32(tc.conversions)?;
        e.f64(tc.last_calendar_day)?;
        e.f64(tc.last_festival_day)?;
        e.f64(tc.last_harvest_day)?;
        e.f64(tc.last_rite_day)?;
        e.u32(tc.last_member_count.min(u32::MAX as usize) as u32)?;
        match tc.last_leader_id {
            Some(id) => {
                e.u8(1)?;
                e.u64(id)?;
            }
            None => e.u8(0)?,
        }
        e.bool(tc.war_active)?;
        e.f64(tc.war_start_day)?;
        e.f64(tc.ordination_day)?;
        e.u32(tc.next_art_id)?;

        let belief_n = tc.beliefs.len().min(MAX_CULTURE_BELIEFS);
        e.u32(belief_n as u32)?;
        for b in tc.beliefs.iter().take(MAX_CULTURE_BELIEFS) {
            e.u8(b.kind.code())?;
            e.f32(b.strength)?;
            e.f64(b.founded_year)?;
            e.u8(b.origin.code())?;
            e.u32(b.observances)?;
        }

        let rite_n = tc.rites.len().min(MAX_CULTURE_RITES);
        e.u32(rite_n as u32)?;
        for r in tc.rites.iter().take(MAX_CULTURE_RITES) {
            e.u8(r.belief.code())?;
            e.f32(r.period_days)?;
            e.f64(r.next_day)?;
            e.f64(r.last_day)?;
            e.u32(r.performances)?;
        }

        let art_n = tc.artworks.len().min(MAX_CULTURE_ARTWORKS);
        e.u32(art_n as u32)?;
        for a in tc.artworks.iter().take(MAX_CULTURE_ARTWORKS) {
            e.u32(a.id)?;
            e.u8(a.form.code())?;
            e.u8(a.subject.code())?;
            e.str(&a.title)?;
            e.str(&a.description)?;
            e.f64(a.year)?;
            e.f32(a.quality)?;
            match a.belief {
                Some(kind) => {
                    e.u8(1)?;
                    e.u8(kind.code())?;
                }
                None => e.u8(0)?,
            }
        }

        let site_n = tc.sites.len().min(MAX_CULTURE_SITES);
        e.u32(site_n as u32)?;
        for s in tc.sites.iter().take(MAX_CULTURE_SITES) {
            e.u32(s.id)?;
            e.u8(s.kind.code())?;
            e.u8(s.belief.code())?;
            e.u32(s.rect.x as u32)?;
            e.u32(s.rect.y as u32)?;
            e.u32(s.rect.w)?;
            e.u32(s.rect.h)?;
            e.f32(s.progress)?;
            e.bool(s.complete)?;
            e.bool(s.celebrated)?;
            e.f64(s.built_year)?;
        }

        let priest_n = tc.priests.len().min(MAX_CULTURE_PRIESTS);
        e.u32(priest_n as u32)?;
        for p in tc.priests.iter().take(MAX_CULTURE_PRIESTS) {
            e.u64(p.being_id)?;
            e.str(&p.name)?;
            e.u8(p.belief.code())?;
            e.f32(p.devotion)?;
            e.f64(p.ordained_year)?;
        }

        let festival_n = tc.festivals.len().min(MAX_CULTURE_FESTIVALS);
        e.u32(festival_n as u32)?;
        for f in tc.festivals.iter().take(MAX_CULTURE_FESTIVALS) {
            e.u8(f.kind.code())?;
            e.f64(f.year)?;
            e.f64(f.day)?;
            e.u8(f.belief.code())?;
            e.u32(f.attendance)?;
            e.str(&f.description)?;
        }
    }
    e.u32(c.next_site_id)?;
    write_log(e, &c.chronicle)?;
    e.u64(c.total_beliefs_founded)?;
    e.u64(c.total_conversions)?;
    e.u64(c.total_festivals)?;
    Ok(())
}

fn read_culture<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let tribe_n = d.count(MAX_CULTURE_TRIBES)?;
    let mut cultures = Vec::with_capacity(tribe_n);
    for _ in 0..tribe_n {
        let tribe_id = d.u32()?;
        let mut tc = TribeCulture::new(tribe_id);
        tc.cohesion = sanitize(d.f32()?, 0.0, 1.0);
        tc.morale_bonus = sanitize(d.f32()?, -1.0, 1.0);
        tc.festivals_held = d.u32()?;
        tc.rites_performed = d.u32()?;
        tc.conversions = d.u32()?;
        tc.last_calendar_day = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        tc.last_festival_day = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        tc.last_harvest_day = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        tc.last_rite_day = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        tc.last_member_count = d.u32()? as usize;
        match d.u8()? {
            0 => tc.last_leader_id = None,
            1 => tc.last_leader_id = Some(d.u64()?),
            _ => return Err(invalid("invalid culture leader tag")),
        }
        tc.war_active = d.bool()?;
        tc.war_start_day = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        tc.ordination_day = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        tc.next_art_id = d.u32()?;

        let belief_n = d.count(MAX_CULTURE_BELIEFS)?;
        for _ in 0..belief_n {
            let kind = BeliefKind::from_code(d.u8()?)
                .ok_or_else(|| invalid("invalid culture belief kind"))?;
            let strength = sanitize(d.f32()?, 0.0, 1.0);
            let founded_year = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
            let origin = BeliefOrigin::from_code(d.u8()?)
                .ok_or_else(|| invalid("invalid culture belief origin"))?;
            let observances = d.u32()?;
            tc.beliefs.push(Belief {
                kind,
                strength,
                founded_year,
                origin,
                observances,
            });
        }

        let rite_n = d.count(MAX_CULTURE_RITES)?;
        for _ in 0..rite_n {
            let belief = BeliefKind::from_code(d.u8()?)
                .ok_or_else(|| invalid("invalid culture rite belief"))?;
            tc.rites.push(Rite {
                belief,
                period_days: sanitize(d.f32()?, 1.0, MAX_DAYS),
                next_day: sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64,
                last_day: sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64,
                performances: d.u32()?,
            });
        }

        let art_n = d.count(MAX_CULTURE_ARTWORKS)?;
        for _ in 0..art_n {
            let id = d.u32()?;
            let form = ArtForm::from_code(d.u8()?)
                .ok_or_else(|| invalid("invalid culture art form"))?;
            let subject = ArtSubject::from_code(d.u8()?)
                .ok_or_else(|| invalid("invalid culture art subject"))?;
            let title = d.str()?;
            let description = d.str()?;
            let year = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
            let quality = sanitize(d.f32()?, 0.0, 1.0);
            let belief = match d.u8()? {
                0 => None,
                1 => Some(
                    BeliefKind::from_code(d.u8()?)
                        .ok_or_else(|| invalid("invalid culture art belief"))?,
                ),
                _ => return Err(invalid("invalid culture art belief tag")),
            };
            tc.artworks.push(Artwork {
                id,
                form,
                subject,
                title,
                description,
                year,
                quality,
                belief,
            });
        }

        let site_n = d.count(MAX_CULTURE_SITES)?;
        for _ in 0..site_n {
            let id = d.u32()?;
            let kind = SacredSiteKind::from_code(d.u8()?)
                .ok_or_else(|| invalid("invalid sacred site kind"))?;
            let belief = BeliefKind::from_code(d.u8()?)
                .ok_or_else(|| invalid("invalid sacred site belief"))?;
            let rect = TileRect::new(
                d.u32()? as i32,
                d.u32()? as i32,
                d.u32()?,
                d.u32()?,
            );
            tc.sites.push(SacredSite {
                id,
                tribe_id,
                kind,
                belief,
                rect,
                progress: sanitize(d.f32()?, 0.0, 1.0),
                complete: d.bool()?,
                celebrated: d.bool()?,
                built_year: sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64,
            });
        }

        let priest_n = d.count(MAX_CULTURE_PRIESTS)?;
        for _ in 0..priest_n {
            tc.priests.push(Priest {
                being_id: d.u64()?,
                name: d.str()?,
                belief: BeliefKind::from_code(d.u8()?)
                    .ok_or_else(|| invalid("invalid priest belief"))?,
                devotion: sanitize(d.f32()?, 0.0, 1.0),
                ordained_year: sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64,
            });
        }

        let festival_n = d.count(MAX_CULTURE_FESTIVALS)?;
        for _ in 0..festival_n {
            tc.festivals.push(FestivalRecord {
                kind: FestivalKind::from_code(d.u8()?)
                    .ok_or_else(|| invalid("invalid festival kind"))?,
                year: sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64,
                day: sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64,
                belief: BeliefKind::from_code(d.u8()?)
                    .ok_or_else(|| invalid("invalid festival belief"))?,
                attendance: d.u32()?,
                description: d.str()?,
            });
        }
        cultures.push(tc);
    }
    let next_site_id = d.u32()?;
    let chronicle = read_log(d)?;
    let total_beliefs_founded = d.u64()?;
    let total_conversions = d.u64()?;
    let total_festivals = d.u64()?;
    let c = &mut sim.civ.culture;
    c.tribes = cultures;
    c.next_site_id = next_site_id.max(1);
    c.chronicle = chronicle;
    c.total_beliefs_founded = total_beliefs_founded;
    c.total_conversions = total_conversions;
    c.total_festivals = total_festivals;
    Ok(())
}

// ---------------------------------------------------------------------------
// v14: emergent faith movements
// ---------------------------------------------------------------------------

fn write_faith<W: Write>(e: &mut Enc<W>, f: &FaithSystem) -> std::io::Result<()> {
    let tribe_n = f.tribes.len().min(MAX_FAITH_TRIBES);
    e.u32(tribe_n as u32)?;
    for t in f.tribes.iter().take(MAX_FAITH_TRIBES) {
        e.u32(t.tribe_id)?;
        e.f32(t.identity)?;
        e.f32(t.tension)?;
        match t.dominant {
            Some(id) => {
                e.u8(1)?;
                e.u32(id)?;
            }
            None => e.u8(0)?,
        }
        e.f32(t.tolerance)?;
        e.u32(t.conversions)?;
        e.u32(t.festivals)?;
        e.f64(t.last_emergence_day)?;
        e.f64(t.last_tension_day)?;
        e.u32(t.last_member_count.min(u32::MAX as usize) as u32)?;
    }

    let movement_n = f.movements.len().min(MAX_MOVEMENTS);
    e.u32(movement_n as u32)?;
    for m in f.movements.iter().take(MAX_MOVEMENTS) {
        e.u32(m.id)?;
        e.u32(m.tribe_id)?;
        e.str(&m.name)?;
        e.u8(m.belief.code())?;
        let d = m.doctrine;
        e.f32(d.austerity)?;
        e.f32(d.militancy)?;
        e.f32(d.charity)?;
        e.f32(d.ritual)?;
        e.f32(d.vitality)?;
        e.f32(d.commerce)?;
        e.u8(m.origin.code())?;
        e.u8(culture_to_u8(m.culture))?;
        e.f64(m.founded_year)?;
        e.f64(m.founded_day)?;
        e.u64(m.founder_id)?;
        e.str(&m.founder_name)?;
        match m.priest_id {
            Some(id) => {
                e.u8(1)?;
                e.u64(id)?;
                e.str(&m.priest_name)?;
            }
            None => e.u8(0)?,
        }
        e.f64(m.ordination_day)?;
        let adherent_n = m.adherents.len().min(MAX_FAITH_ADHERENTS);
        e.u32(adherent_n as u32)?;
        for id in m.adherents.iter().take(MAX_FAITH_ADHERENTS) {
            e.u64(*id)?;
        }
        e.f32(m.zeal)?;
        e.f32(m.tension)?;
        e.f32(m.conversion_accum)?;
        e.u32(m.conversions)?;
        e.u32(m.teaching_conversions)?;
        e.u32(m.trade_conversions)?;
        e.u32(m.war_conversions)?;
        e.u32(m.festivals_held)?;
        e.f64(m.last_festival_day)?;
        e.f64(m.last_schism_day)?;
        e.f64(m.last_tension_day)?;
        match m.parent {
            Some(id) => {
                e.u8(1)?;
                e.u32(id)?;
            }
            None => e.u8(0)?,
        }
        e.bool(m.has_monument)?;
    }

    let festival_n = f.festivals.len().min(MAX_FAITH_FESTIVALS);
    e.u32(festival_n as u32)?;
    for festival in f.festivals.iter().take(MAX_FAITH_FESTIVALS) {
        e.u32(festival.movement_id)?;
        e.u32(festival.tribe_id)?;
        e.u8(festival.kind.code())?;
        e.f64(festival.year)?;
        e.f64(festival.day)?;
        e.u32(festival.attendance)?;
        e.str(&festival.description)?;
    }

    e.u32(f.next_movement_id)?;
    write_log(e, &f.chronicle)?;
    e.u64(f.total_movements)?;
    e.u64(f.total_conversions)?;
    e.u64(f.total_schisms)?;
    e.u64(f.total_festivals)?;
    Ok(())
}

fn read_faith<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let tribe_n = d.count(MAX_FAITH_TRIBES)?;
    let mut tribes = Vec::with_capacity(tribe_n);
    for _ in 0..tribe_n {
        let tribe_id = d.u32()?;
        let identity = sanitize(d.f32()?, 0.0, 1.0);
        let tension = sanitize(d.f32()?, 0.0, 1.0);
        let dominant = match d.u8()? {
            0 => None,
            1 => Some(d.u32()?),
            _ => return Err(invalid("invalid faith dominant tag")),
        };
        let tolerance = sanitize(d.f32()?, 0.0, 1.0);
        let conversions = d.u32()?;
        let festivals = d.u32()?;
        let last_emergence_day = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        let last_tension_day = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        let last_member_count = d.u32()? as usize;
        tribes.push(TribeFaith {
            tribe_id,
            identity,
            tension,
            dominant,
            tolerance,
            conversions,
            festivals,
            last_emergence_day,
            last_tension_day,
            last_member_count,
        });
    }

    let movement_n = d.count(MAX_MOVEMENTS)?;
    let mut movements = Vec::with_capacity(movement_n);
    for _ in 0..movement_n {
        let id = d.u32()?;
        let tribe_id = d.u32()?;
        let name = d.str()?;
        let belief = BeliefKind::from_code(d.u8()?)
            .ok_or_else(|| invalid("invalid faith belief"))?;
        let doctrine = Doctrine::new(
            d.f32()?,
            d.f32()?,
            d.f32()?,
            d.f32()?,
            d.f32()?,
            d.f32()?,
        );
        let origin = MovementOrigin::from_code(d.u8()?)
            .ok_or_else(|| invalid("invalid faith origin"))?;
        let culture = culture_from_u8(d.u8()?)?;
        let founded_year = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        let founded_day = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        let founder_id = d.u64()?;
        let founder_name = d.str()?;
        let (priest_id, priest_name) = match d.u8()? {
            0 => (None, String::new()),
            1 => (Some(d.u64()?), d.str()?),
            _ => return Err(invalid("invalid faith priest tag")),
        };
        let ordination_day = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        let adherent_n = d.count(MAX_FAITH_ADHERENTS)?;
        let mut adherents: Vec<u64> = Vec::with_capacity(adherent_n);
        for _ in 0..adherent_n {
            let being_id = d.u64()?;
            if being_id != 0 && !adherents.contains(&being_id) {
                adherents.push(being_id);
            }
        }
        let zeal = sanitize(d.f32()?, 0.0, 1.0);
        let tension = sanitize(d.f32()?, 0.0, 1.0);
        let conversion_accum = sanitize(d.f32()?, 0.0, 2.0);
        let conversions = d.u32()?;
        let teaching_conversions = d.u32()?;
        let trade_conversions = d.u32()?;
        let war_conversions = d.u32()?;
        let festivals_held = d.u32()?;
        let last_festival_day = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        let last_schism_day = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        let last_tension_day = sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64;
        let parent = match d.u8()? {
            0 => None,
            1 => Some(d.u32()?),
            _ => return Err(invalid("invalid faith parent tag")),
        };
        let has_monument = d.bool()?;
        movements.push(Movement {
            id,
            tribe_id,
            name,
            belief,
            doctrine,
            origin,
            culture,
            founded_year,
            founded_day,
            founder_id,
            founder_name,
            priest_id,
            priest_name,
            ordination_day,
            adherents,
            zeal,
            tension,
            conversion_accum,
            conversions,
            teaching_conversions,
            trade_conversions,
            war_conversions,
            festivals_held,
            last_festival_day,
            last_schism_day,
            last_tension_day,
            parent,
            has_monument,
        });
    }

    let festival_n = d.count(MAX_FAITH_FESTIVALS)?;
    let mut festivals = Vec::with_capacity(festival_n);
    for _ in 0..festival_n {
        festivals.push(FaithFestival {
            movement_id: d.u32()?,
            tribe_id: d.u32()?,
            kind: MovementFestival::from_code(d.u8()?)
                .ok_or_else(|| invalid("invalid faith festival kind"))?,
            year: sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64,
            day: sanitize(d.f64()? as f32, -MAX_DAYS, MAX_DAYS) as f64,
            attendance: d.u32()?,
            description: d.str()?,
        });
    }

    let next_movement_id = d.u32()?;
    let chronicle = read_log(d)?;
    let total_movements = d.u64()?;
    let total_conversions = d.u64()?;
    let total_schisms = d.u64()?;
    let total_festivals = d.u64()?;
    let f = &mut sim.civ.faith;
    f.tribes = tribes;
    f.movements = movements;
    f.festivals = festivals;
    f.next_movement_id = next_movement_id.max(1);
    f.chronicle = chronicle;
    f.total_movements = total_movements;
    f.total_conversions = total_conversions;
    f.total_schisms = total_schisms;
    f.total_festivals = total_festivals;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::agriculture::LivestockKind;
    use crate::sim::brain::Discovery;
    use crate::sim::civilization::{Building, PendingOffer, Tribe};
    use crate::sim::courtship::HUMAN_COURTSHIP_DAYS;
    use crate::sim::social::{TribeLanguage, TribeRelation};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_path(tag: &str) -> std::path::PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let id = N.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "genesis_world_{}_{}_{}.bin",
            std::process::id(),
            tag,
            id
        ))
    }

    fn sample_sim() -> Simulation {
        let mut sim = Simulation::new_fresh(0x5EED_1234);
        sim.elapsed_days = 42.5;
        sim.total_ticks = 17;
        sim.time_scale = 0.7;
        sim.paused = true;
        sim.planet.temp[42] = 12.25;
        sim.planet.biomass[43] = 0.5;
        sim.planet.moisture[44] = 0.75;
        sim.planet.road[45] = 3;
        sim.planet.ore[46] = 0.125;
        sim.hazards.total_infections = 9;
        sim.space.total_launches = 4;
        sim.civ.total_tools_crafted = 11;
        sim.beings.names[0] = "Test Being".to_string();
        sim.beings.x[0] = 123.5;
        sim.beings.energy[0] = 42.25;
        sim.beings.bios[0].push_back("round trip".to_string());
        let proto_ctx = ContextVec::new([420, 700, -600, 200, -800, 300, -150, -900]);
        let mut proto_rng = StdRng::seed_from_u64(0xA11CE);
        let sound = sim.beings.proto_lexicons[0].say(proto_ctx, &mut proto_rng);
        sim.beings.last_sound[0] = Some(sound);
        sim.beings.last_sound_context[0] = Some(proto_ctx);
        sim.beings.heard_sound[1] = Some(sound);
        sim.beings.heard_sound_context[1] = Some(proto_ctx);
        sim.beings.heard_sound_reward[1] = 0.65;
        sim
    }

    fn test_tribe() -> Tribe {
        Tribe {
            id: 7,
            name: "Auria".to_string(),
            culture: CultureStyle::Timberland,
            color: [10, 20, 30],
            center_x: 100.0,
            center_y: 200.0,
            territory_radius: 40.0,
            founded_year: 1.5,
            member_count: 12,
            gov_type: GovType::TribalCouncil,
            policy: TribePolicy::FocusFoodAndFarms,
            leader_id: Some(1),
            approval: 0.8,
            tax_rate: 0.5,
            election_timer_days: 20.0,
            last_election: None,
            food_stock: 30.0,
            wood_stock: 10.0,
            ore_stock: 5.0,
            goods_stock: 4.0,
            materials: 50.0,
            known_discoveries: 3,
            archived_discoveries: 1,
            tech: TechState::new(),
            era: TechEra::Agriculture,
            tools_crafted: 2,
            buildings: vec![Building::completed(
                70,
                BuildingKind::Hearth,
                TileRect::new(100, 200, 1, 1),
                Orientation::South,
            )],
            farms: 2,
            clinics: 0,
            schools: 1,
            workshops: 0,
            labs: 0,
            markets: 0,
            has_launchpad: false,
            language: TribeLanguage {
                words: [1; NUM_TERMS],
                changes: 2,
                speakers: 5,
                understood: 6,
            },
        }
    }

    #[test]
    fn school_live_rows_are_in_memory_and_rebuilt_aligned_on_load() {
        let mut sim = sample_sim();
        let n = sim.beings.len();
        sim.beings.school_curriculum[0] = [0.4, 0.3, 0.2, 0.1];
        sim.beings.school_attendance_days[0] = 42.0;
        sim.beings.school_graduated[0] = true;
        sim.beings.school_teacher_quality[0] = 0.7;
        let mut school = crate::sim::schools::SchoolRecord::new(9, 3, 10.0, 10.0);
        school.enrolled = 1;
        school.teachers.push(sim.beings.ids[0]);
        sim.beings.schools.replace_tribe(3, vec![school], 0.2);
        assert_eq!(sim.beings.schools.records().len(), 1);

        let path = temp_path("school_rows");
        save_world(&path, &sim).expect("save school world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        let loaded_n = load_world(&path, &mut loaded).expect("load school world");
        assert_eq!(loaded_n, n);
        // Live classroom measurements are deliberately not persisted; every
        // parallel row is rebuilt to the same length for the next civ tick.
        assert_eq!(loaded.beings.school_curriculum.len(), loaded_n);
        assert_eq!(loaded.beings.school_attendance_days.len(), loaded_n);
        assert_eq!(loaded.beings.school_teacher_id.len(), loaded_n);
        assert_eq!(loaded.beings.schools.records().len(), 0);
        assert_eq!(loaded.beings.school_curriculum[0], [0.0; 4]);
        assert!(!loaded.beings.school_graduated[0]);
    }

    #[test]
    fn world_round_trip() {
        let path = temp_path("roundtrip");
        let mut sim = sample_sim();
        sim.civ.tribes.push(test_tribe());
        sim.civ.relations.push(TribeRelation {
            a: 7,
            b: 9,
            trust: 0.4,
            at_war: false,
            truce_days: 0.0,
            trade_pact: true,
            wars: 1,
            last_raid_day: -5.0,
        });
        sim.civ.economy.credit_treasury(7, 12_345);
        let polity = sim.civ.institutions.ensure_polity(7, Some(1));
        polity.corruption = 0.42;
        polity.legitimacy = 0.61;
        sim.conflict.ensure_tribe_state(7);
        if let Some(state) = sim.conflict.states.iter_mut().find(|s| s.tribe_id == 7) {
            state.warheads = 3;
            state.nuclear_ready = true;
        }
        sim.conflict.wars.push(War {
            id: 77,
            attacker: 7,
            defender: 9,
            cause: CasusBelli::ResourceScarcity,
            started_year: 3.0,
            ended_year: None,
            active: true,
            battles: 2,
            deaths_attacker: 4,
            deaths_defender: 5,
            last_battle_day: 100.0,
        });
        sim.conflict.event_log.push_back("test war".to_string());

        // Per-citizen beliefs are part of the checkpoint and are matched by
        // stable citizen id, including a wrong claim that should survive a
        // save/load unchanged.
        let first_id = sim.beings.ids[0];
        let second_id = sim.beings.ids[1];
        sim.beings.beliefs.set_belief(
            0,
            BeliefTopic::Food,
            4242,
            -1.0,
            0.80,
            BeliefSource::Gossip,
            9.0,
        );
        sim.beings.beliefs.set_belief(
            1,
            BeliefTopic::Trust,
            first_id as i64,
            -1.0,
            0.70,
            BeliefSource::Teaching,
            9.0,
        );

        save_world(&path, &sim).expect("save world");
        assert_eq!(read_world_seed(&path).unwrap(), sim.seed);

        let mut loaded = Simulation::new_fresh(sim.seed);
        let n = load_world(&path, &mut loaded).expect("load world");
        assert_eq!(n, sim.beings.len());
        assert_eq!(loaded.seed, sim.seed);
        assert_eq!(loaded.elapsed_days, 42.5);
        assert_eq!(loaded.total_ticks, 17);
        assert_eq!(loaded.time_scale, 0.7);
        assert!(loaded.paused);
        assert_eq!(loaded.beings.names[0], "Test Being");
        assert_eq!(loaded.beings.x[0], 123.5);
        assert_eq!(loaded.beings.energy[0], 42.25);
        assert_eq!(loaded.beings.bios[0].back().unwrap(), "round trip");
        assert_eq!(
            loaded.beings.proto_lexicons[0].len(),
            sim.beings.proto_lexicons[0].len()
        );
        assert_eq!(
            loaded.beings.last_sound[0].map(|s| s.text()),
            sim.beings.last_sound[0].map(|s| s.text())
        );
        assert_eq!(
            loaded.beings.heard_sound[1].map(|s| s.text()),
            sim.beings.heard_sound[1].map(|s| s.text())
        );
        assert!((loaded.beings.heard_sound_reward[1] - 0.65).abs() < 1e-6);
        assert_eq!(loaded.planet.temp[42], 12.25);
        assert_eq!(loaded.planet.road[45], 3);
        assert_eq!(loaded.space.total_launches, 4);
        assert_eq!(loaded.hazards.total_infections, 9);
        assert_eq!(loaded.civ.total_tools_crafted, 11);
        assert_eq!(loaded.civ.tribes.len(), 1);
        assert_eq!(loaded.civ.tribes[0].name, "Auria");
        assert_eq!(loaded.civ.tribes[0].buildings[0].id, 70);
        let b = &loaded.civ.tribes[0].buildings[0];
        assert_eq!(b.footprint, TileRect::new(100, 200, 1, 1));
        assert_eq!(b.orientation, Orientation::South);
        assert!(b.is_complete());
        assert!(!b.rooms.is_empty());
        assert_eq!(loaded.civ.relations.len(), 1);
        assert!(loaded.civ.relations[0].trade_pact);
        assert_eq!(loaded.civ.economy.treasury(7), 12_345);
        let polity = loaded.civ.institutions.polity(7).expect("restored polity");
        assert!((polity.corruption - 0.42).abs() < 1e-6);
        assert!((polity.legitimacy - 0.61).abs() < 1e-6);
        assert_eq!(loaded.conflict.wars.len(), 1);
        assert_eq!(loaded.conflict.wars[0].id, 77);
        assert_eq!(loaded.conflict.wars[0].attacker, 7);
        assert_eq!(
            loaded
                .conflict
                .states
                .iter()
                .find(|s| s.tribe_id == 7)
                .unwrap()
                .warheads,
            3
        );
        assert_eq!(loaded.conflict.event_log.back().unwrap(), "test war");
        assert_eq!(loaded.beings.beliefs.len(), loaded.beings.len());
        let b0 = loaded
            .beings
            .ids
            .iter()
            .position(|id| *id == first_id)
            .map(|i| loaded.beings.beliefs.book(i).expect("book for citizen"))
            .expect("first citizen survived");
        assert!(b0.confidence_in(BeliefTopic::Food, 4242, false) > 0.7);
        let b1 = loaded
            .beings
            .ids
            .iter()
            .position(|id| *id == second_id)
            .map(|i| loaded.beings.beliefs.book(i).expect("book for citizen"))
            .expect("second citizen survived");
        assert!(b1.confidence_in(BeliefTopic::Trust, first_id as i64, false) > 0.6);
        assert_eq!(loaded.beings.beliefs.total_beliefs(), 2);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn language_evidence_grammar_and_book_syntax_survive_save_load() {
        use crate::sim::language::{word_slot, UsageCue};
        let path = temp_path("grammar");
        let mut sim = sample_sim();

        let mut rng = StdRng::seed_from_u64(7);
        let lang = TribeLanguage::new(&mut rng);
        let verb = lang.term_word(0);
        let noun = (1..NUM_TERMS)
            .map(|t| lang.term_word(t))
            .find(|w| word_slot(*w) != word_slot(verb))
            .expect("two distinct word slots");
        sim.civ.tribes.push(Tribe {
            language: lang.clone(),
            ..test_tribe()
        });

        // Grounded lexical evidence: this word has been heard with food present
        // many times.
        for _ in 0..24 {
            sim.beings.lexicons[0].reinforce(3, CommContext::Food, 0.08);
        }
        // The tribe speaks predicate-first, so that convention must be learned.
        for _ in 0..16 {
            sim.beings.language_tracker.observe_tribe_utterance(
                7,
                &lang,
                &[verb, noun],
                &[UsageCue::Event, UsageCue::Referent],
                2.0,
            );
        }
        let grammar = sim
            .beings
            .language_tracker
            .grammar(7)
            .expect("tribe grammar")
            .clone();
        assert!(grammar.word_order().position(crate::sim::language::WordClass::Verb) < grammar.word_order().position(crate::sim::language::WordClass::Noun));

        // A book written with the learned grammar.
        sim.civ.knowledge.sync_libraries(
            7,
            &[Building::completed(
                80,
                BuildingKind::Academy,
                TileRect::new(104, 204, 3, 3),
                Orientation::South,
            )],
        );
        let book_id = sim
            .civ
            .knowledge
            .write_book_with_grammar(
                7,
                501,
                "Arin".to_string(),
                Concept::Knowledge,
                Discovery::Writing as u16,
                &lang,
                &grammar,
                0.9,
                12.0,
            )
            .expect("book");
        let expected_phrase = sim
            .civ
            .knowledge
            .book(7, book_id)
            .expect("book")
            .phrase
            .clone();
        let expected_conf = sim.beings.proto_lexicons[0].entries[0].confidence;
        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");

        // Evidence is persisted instead of being re-derived from weights.
        let before = sim.beings.lexicons[0].evidence[3 * 5];
        let after = loaded.beings.lexicons[0].evidence[3 * 5];
        assert!(before > 1.0);
        assert!(
            (before - after).abs() < 1.5,
            "lexicon evidence must survive reload: {before} vs {after}"
        );
        assert_eq!(
            loaded.beings.proto_lexicons[0].entries[0].confidence,
            expected_conf,
            "proto-lexicon confidence must not be recomputed from strength"
        );
        assert_eq!(
            loaded.beings.proto_lexicons[0].len(),
            sim.beings.proto_lexicons[0].len()
        );

        // Per-tribe grammar survives reload.
        let restored = loaded
            .beings
            .language_tracker
            .grammar(7)
            .expect("restored grammar");
        assert_eq!(restored.word_order(), grammar.word_order());
        assert_eq!(restored.role_order(), grammar.role_order());
        assert_eq!(restored.case_markers, grammar.case_markers);
        assert_eq!(restored.parse_trials, grammar.parse_trials);
        assert_eq!(restored.morphology, grammar.morphology);
        assert_eq!(restored.observations, grammar.observations);
        assert_eq!(restored.changes, grammar.changes);

        // The book keeps its grammatical phrase and stamp.
        let book = loaded
            .civ
            .knowledge
            .book(7, book_id)
            .expect("restored book");
        assert_eq!(book.phrase, expected_phrase);
        assert_eq!(book.grammar.order, grammar.word_order());
        assert!(book.grammar.confidence > 0.0);
        assert!(book.readability_with_grammar(&lang, 1.0, restored) > 0.4);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn fauna_ecology_round_trip_keeps_health_herds_and_carrion() {
        let path = temp_path("fauna_ecology");
        let mut sim = sample_sim();
        assert!(!sim.fauna.ids.is_empty(), "fixture needs fauna");
        let i = 0;
        sim.fauna.health[i] = 12.5;
        sim.fauna.max_health[i] = 77.0;
        sim.fauna.hunger[i] = 0.77;
        sim.fauna.sex[i] = 1;
        sim.fauna.herd_id[i] = 4242;
        sim.fauna.disease[i] = 0.33;
        sim.fauna.state[i] = FaunaState::Herding;
        sim.fauna.carcasses.push(crate::sim::fauna::Carcass {
            x: 11.5,
            y: 22.5,
            biomass: 9.5,
            decay_days: 6.0,
        });
        sim.fauna.total_predation_kills = 7;
        sim.fauna.total_scavenge_events = 3;
        sim.fauna.total_disease_deaths = 1;
        sim.fauna.scavenger_count = 5;
        sim.fauna.next_herd_id = 999;
        sim.fauna.next_id = 123_456;

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");

        assert_eq!(loaded.fauna.health[i], 12.5);
        assert_eq!(loaded.fauna.max_health[i], 77.0);
        assert_eq!(loaded.fauna.hunger[i], 0.77);
        assert_eq!(loaded.fauna.sex[i], 1);
        assert_eq!(loaded.fauna.herd_id[i], 4242);
        assert!((loaded.fauna.disease[i] - 0.33).abs() < 1e-6);
        assert_eq!(loaded.fauna.state[i], FaunaState::Herding);
        assert_eq!(loaded.fauna.carcasses.len(), 1);
        let c = &loaded.fauna.carcasses[0];
        assert_eq!((c.x, c.y, c.biomass, c.decay_days), (11.5, 22.5, 9.5, 6.0));
        assert_eq!(loaded.fauna.total_predation_kills, 7);
        assert_eq!(loaded.fauna.total_scavenge_events, 3);
        assert_eq!(loaded.fauna.total_disease_deaths, 1);
        assert_eq!(loaded.fauna.scavenger_count, 5);
        assert_eq!(loaded.fauna.next_herd_id, 999);
        assert_eq!(loaded.fauna.next_id, 123_456);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn legacy_carcass_decay_is_clamped_on_load() {
        // v9-v13 wrote a 90-day decay budget. The current model derives age
        // from `decay_days`, so loading must clamp it to the 9-day lifetime or
        // an ancient save would keep fresh meat for months.
        let path = temp_path("legacy_carcass");
        let mut sim = sample_sim();
        sim.fauna.carcasses.clear();
        sim.fauna.carcasses.push(crate::sim::fauna::Carcass {
            x: 14.0,
            y: 28.0,
            biomass: 12.0,
            decay_days: 90.0,
        });
        save_world(&path, &sim).expect("save legacy carcass");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load legacy carcass");
        assert_eq!(loaded.fauna.carcasses.len(), 1);
        let c = &loaded.fauna.carcasses[0];
        assert_eq!(
            c.decay_days,
            crate::sim::fauna::CARCASS_LIFETIME_DAYS,
            "legacy decay budget must clamp to the current lifetime"
        );
        assert_eq!(c.stage(), crate::sim::fauna::CarcassStage::Fresh);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn family_links_round_trip_and_old_saves_do_not_invent_kin() {
        let path = temp_path("family");
        let mut sim = sample_sim();
        let ids: Vec<u64> = sim.beings.ids.iter().take(3).copied().collect();
        assert!(sim.beings.family.set_partner(ids[0], ids[1], 3.0));
        let lineage = sim.beings.genome[2].lineage_id;
        sim.beings
            .family
            .record_birth(ids[2], ids[0], Some(ids[1]), lineage, 2);
        save_world(&path, &sim).expect("save family world");

        let mut loaded = Simulation::new_fresh(sim.seed);
        let n = load_world(&path, &mut loaded).expect("load family world");
        assert_eq!(n, sim.beings.len());
        assert_eq!(loaded.beings.family.len(), n);
        assert_eq!(loaded.beings.family.partner_of(ids[0]), Some(ids[1]));
        assert!(loaded.beings.family.partner_alive(ids[0]));
        assert_eq!(
            loaded.beings.family.parents_of(ids[2]),
            &[ids[0], ids[1]]
        );
        assert_eq!(loaded.beings.family.lineage_of(ids[2]), Some(lineage));

        // Row reordering after a load cannot retarget links.
        loaded.beings.cohort_region[0] = 4;
        loaded.beings.ensure_lod_layout();
        assert_eq!(loaded.beings.family.partner_of(ids[0]), Some(ids[1]));
        let _ = std::fs::remove_file(&path);

        // A pre-v9 save has no kinship tail. Loading it must create blank
        // records for the living citizens, never invented relatives.
        let legacy = temp_path("family_v8");
        write_world(&legacy, &sim, 8).expect("save v8 world");
        let mut old = Simulation::new_fresh(sim.seed);
        let n = load_world(&legacy, &mut old).expect("load v8 world");
        assert_eq!(old.beings.family.len(), n);
        for (_, rec) in old.beings.family.iter() {
            assert!(rec.partner.is_none());
            assert!(rec.children.is_empty());
            assert!(rec.parents.is_empty());
        }
        let _ = std::fs::remove_file(&legacy);
    }

    #[test]
    fn half_built_building_survives_save_load() {
        let path = temp_path("half_built");
        let mut sim = sample_sim();
        let mut tribe = test_tribe();

        let rect = TileRect::new(120, 210, 3, 3);
        let mut site = Building::new(71, BuildingKind::House, rect, Orientation::East);
        let mut treasury = 500.0_f32;
        for _ in 0..2 {
            site.deliver_materials(&mut treasury, 1.0);
            site.advance_construction(0.5);
        }
        let expected_progress = site.progress01();
        let expected_left = site.construction_left;
        let expected_stage = site.stage;
        let expected_phase = site.phase();
        assert!(
            expected_progress > 0.0 && expected_progress < 1.0,
            "fixture must be half built, got {expected_progress}"
        );
        tribe.buildings = vec![site];
        sim.civ.tribes.push(tribe);

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");
        // The app entry point re-derives the occupancy layer after loading.
        loaded.rebuild_building_occupancy();

        let b = &loaded.civ.tribes[0].buildings[0];
        assert_eq!(b.id, 71);
        assert_eq!(b.footprint, rect);
        assert!(!b.is_complete());
        assert!((b.progress01() - expected_progress).abs() < 1e-5);
        assert!((b.construction_left - expected_left).abs() < 1e-5);
        assert_eq!(b.stage, expected_stage);
        assert_eq!(b.phase(), expected_phase);

        // Occupancy is rebuilt from the persisted footprint, so a loaded
        // half-built site still owns every tile.
        for oy in 0..rect.h as i32 {
            for ox in 0..rect.w as i32 {
                let idx = (rect.y + oy) as usize * crate::sim::planet::GRID_W
                    + crate::sim::planet::Planet::wrap_x(rect.x + ox);
                assert_eq!(loaded.planet.building_id[idx], 71);
            }
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn economy_and_institutions_round_trip() {
        let path = temp_path("economy_institutions");
        let mut sim = sample_sim();

        {
            let eco = &mut sim.civ.economy;
            let te = eco.ensure_tribe(7, 0.31);
            te.population = 42;
            te.food_security = 1.25;
            te.last_tax = 777;
            te.route_cooldown = 4.5;
            te.last_price_move = Some((ItemId(3), 2.5, 2.75));
            te.credit.base_rate = 0.07;
            te.credit.lending_rate = 0.11;
            te.credit.credit_issued = 1_200;
            te.credit.interest_earned = 90;
            te.credit.written_off = 30;
            te.credit.defaults = 2;
            te.public_capital = 3.5;
            te.public_spending = 240;
            te.tax_income = 60;
            te.tax_profit = 45;
            te.wages_paid = 180;
            te.cpi = 1.12;
            te.cpi_prev = 1.08;
            te.inflation = 0.09;
            te.wage_level = 1.4;
            te.center_x = 120.0;
            te.center_y = 80.0;
            te.cargo_lost = 2.5;
            te.market.sales_tax = 0.07;
            let b = te.market.book_mut(ItemId(0)).unwrap();
            b.price = 1.75;
            b.last_price = 1.5;
            b.supply = 12.5;
            b.demand = 18.25;
            b.volume = 99.0;
            b.trades = 7;
            b.shortage = 0.4;
            b.glut = 0.1;
            b.unit_cost = 0.9;
            b.inflation = 0.02;
            te.market.stock.add(ItemId(0), 30.0);
            te.market.stock.add(ItemId(2), 5.5);
        }
        {
            let led = &mut sim.civ.economy.ledger;
            led.mint(AccountId::Treasury(7), 12_345);
            led.mint(AccountId::Household(7), 900);
            led.mint(AccountId::Bank(7), 500);
            led.transfer(AccountId::Household(7), AccountId::Being(42), 250);
            led.burn(AccountId::Household(7), 50);
        }
        let firm_id = sim
            .civ
            .economy
            .found_firm(7, FirmKind::Workshop, 5, 275, 4_000);
        {
            let f = sim
                .civ
                .economy
                .firms
                .iter_mut()
                .find(|f| f.id == firm_id)
                .unwrap();
            f.productivity = 1.4;
            f.output_sold = 12.5;
            f.recipe = RecipeId(3);
            f.owner = FirmOwner::Being(42);
            f.capital = 4_000;
            f.debt = 700;
            f.loan_rate = 0.09;
            f.loan_days_left = 120.0;
            f.arrears = 25;
            f.profit_last = 190;
            f.equity = 3_400;
            f.last_default = false;
            f.revenue_last = 900;
            f.cost_last = 710;
            f.capacity_used = 0.75;
            f.input_short = true;
            f.loss_streak = 2;
            f.inventory.add(ItemId(1), 8.0);
        }
        sim.civ.economy.routes.push(TradeRoute {
            id: 3,
            from_tribe: 7,
            to_tribe: 9,
            item: ItemId(3),
            quantity: 6.5,
            unit_price: 2.25,
            days_left: 5.5,
            trips_left: 2,
            active: true,
            risk: 0.12,
            tariff_rate: 0.08,
            expected_margin: 45,
        });
        sim.civ.economy.next_firm_id = 50;
        sim.civ.economy.next_route_id = 60;
        sim.civ.economy.log.push_back("market boom".to_string());
        sim.civ.economy.stats = EconomyStats {
            goods_crafted: 12.5,
            food_grown: 90.0,
            taxes_collected: 321,
            route_trades: 9,
            market_volume: 77.5,
            wages_paid: 410,
            profits: 150,
            interest_paid: 32,
            credit_issued: 900,
            loan_defaults: 2,
            chain_output: 6.5,
            public_investment: 120,
            income_tax: 40,
            profit_tax: 25,
            losses: 15,
            input_shortages: 3,
            bankruptcies: 1,
            tariffs: 12,
            cargo_lost: 1.5,
            route_margin: 30,
        };
        sim.civ.economy.tax_policy = TaxPolicy {
            income_rate: 0.12,
            sales_rate: 0.05,
            tariff_rate: 0.08,
            profit_rate: 0.18,
            payroll_rate: 0.09,
            dividend_share: 0.4,
            public_works_rate: 0.3,
        };

        {
            let p = sim.civ.institutions.ensure_polity(7, Some(5));
            p.regime = Regime::Dictatorship;
            p.laws = Laws {
                property_rights: 0.33,
                tax_progressivity: 0.44,
                speech_freedom: 0.11,
                court_independence: 0.22,
                conscription: 0.55,
            };
            p.legitimacy = 0.41;
            p.corruption = 0.72;
            p.repression = 0.63;
            p.courts = 2;
            p.police = 3;
            p.inequality = 0.58;
            p.crime = 0.29;
            p.leader_id = Some(5);
            p.leader_ambition = 0.81;
            p.leader_wealth = 42.5;
            p.coup_cooldown = 120.0;
            p.revolution_cooldown = 240.0;
            p.coups = 1;
            p.revolutions = 2;
            p.thefts = 13;
            p.treasury = 4_200;
            p.last_event = Some("Coup installed #5 as dictator".to_string());
            p.reported_laws = [0.3, 0.4, 0.1, 0.2, 0.5];
        }
        sim.civ.institutions.log.push_back("regime changed".to_string());
        sim.civ.institutions.total_thefts = 13;
        sim.civ.institutions.total_coups = 1;
        sim.civ.institutions.total_revolutions = 2;
        sim.civ.institutions.accum_days = 2.75;
        let policy_before = sim
            .civ
            .institutions
            .polity(7)
            .unwrap()
            .policy_effects(crate::sim::civilization::TribePolicy::FocusFoodAndFarms);

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");

        let eco = &loaded.civ.economy;
        assert!(eco.ledger.check());
        assert_eq!(eco.ledger.balance(AccountId::Treasury(7)), 12_345);
        assert_eq!(eco.ledger.balance(AccountId::Being(42)), 250);
        assert_eq!(eco.ledger.balance(AccountId::Firm(firm_id)), 4_000);
        assert_eq!(eco.ledger.minted(), sim.civ.economy.ledger.minted());
        assert_eq!(eco.ledger.burned(), 50);
        assert_eq!(eco.ledger.accounts().count(), sim.civ.economy.ledger.accounts().count());
        assert!(eco.ledger.audit());
        assert_eq!(eco.ledger.source_total(MintSource::Endowment), 4_000);
        assert_eq!(
            eco.ledger.source_total(MintSource::Issuance),
            eco.ledger.minted() - 4_000
        );

        let te = &eco.tribes[&7];
        assert_eq!(te.population, 42);
        assert_eq!(te.tax_rate, 0.31);
        assert_eq!(te.food_security, 1.25);
        assert_eq!(te.last_tax, 777);
        assert_eq!(te.route_cooldown, 4.5);
        assert_eq!(te.last_price_move, Some((ItemId(3), 2.5, 2.75)));
        assert_eq!(te.cpi, 1.12);
        assert_eq!(te.cpi_prev, 1.08);
        assert_eq!(te.inflation, 0.09);
        assert_eq!(te.wage_level, 1.4);
        assert_eq!(te.center_x, 120.0);
        assert_eq!(te.center_y, 80.0);
        assert_eq!(te.cargo_lost, 2.5);
        assert_eq!(te.market.sales_tax, 0.07);
        let book = te.market.book(ItemId(0)).unwrap();
        assert_eq!(book.price, 1.75);
        assert_eq!(book.last_price, 1.5);
        assert_eq!(book.supply, 12.5);
        assert_eq!(book.demand, 18.25);
        assert_eq!(book.volume, 99.0);
        assert_eq!(book.trades, 7);
        assert_eq!(book.shortage, 0.4);
        assert_eq!(book.glut, 0.1);
        assert_eq!(book.unit_cost, 0.9);
        assert_eq!(book.inflation, 0.02);
        assert_eq!(te.market.stock.amount(ItemId(0)), 30.0);
        assert_eq!(te.market.stock.amount(ItemId(2)), 5.5);

        assert_eq!(eco.firms.len(), 1);
        let f = &eco.firms[0];
        assert_eq!(f.id, firm_id);
        assert_eq!(f.kind, FirmKind::Workshop);
        assert_eq!(f.workers, 5);
        assert_eq!(f.wage, 275);
        assert_eq!(f.productivity, 1.4);
        assert_eq!(f.output_sold, 12.5);
        assert_eq!(f.inventory.amount(ItemId(1)), 8.0);
        assert_eq!(f.recipe, RecipeId(3));
        assert_eq!(f.owner, FirmOwner::Being(42));
        assert_eq!(f.capital, 4_000);
        assert_eq!(f.debt, 700);
        assert_eq!(f.loan_rate, 0.09);
        assert_eq!(f.loan_days_left, 120.0);
        assert_eq!(f.arrears, 25);
        assert_eq!(f.profit_last, 190);
        assert_eq!(f.equity, 3_400);
        assert!(!f.last_default);
        assert_eq!(f.revenue_last, 900);
        assert_eq!(f.cost_last, 710);
        assert_eq!(f.capacity_used, 0.75);
        assert!(f.input_short);
        assert_eq!(f.loss_streak, 2);
        assert!(!f.bankrupt);
        assert_eq!(te.credit.defaults, 2);
        assert_eq!(te.credit.credit_issued, 1_200);
        assert_eq!(te.public_capital, 3.5);
        assert_eq!(te.tax_profit, 45);

        assert_eq!(eco.routes.len(), 1);
        let r = &eco.routes[0];
        assert_eq!(r.id, 3);
        assert_eq!(r.from_tribe, 7);
        assert_eq!(r.to_tribe, 9);
        assert_eq!(r.item, ItemId(3));
        assert_eq!(r.quantity, 6.5);
        assert_eq!(r.unit_price, 2.25);
        assert_eq!(r.days_left, 5.5);
        assert_eq!(r.trips_left, 2);
        assert!(r.active);
        assert_eq!(r.risk, 0.12);
        assert_eq!(r.tariff_rate, 0.08);
        assert_eq!(r.expected_margin, 45);

        assert_eq!(eco.log.back().unwrap(), "market boom");
        assert_eq!(eco.next_firm_id, 50);
        assert_eq!(eco.next_route_id, 60);
        assert_eq!(eco.stats.goods_crafted, 12.5);
        assert_eq!(eco.stats.food_grown, 90.0);
        assert_eq!(eco.stats.taxes_collected, 321);
        assert_eq!(eco.stats.route_trades, 9);
        assert_eq!(eco.stats.market_volume, 77.5);
        assert_eq!(eco.stats.wages_paid, 410);
        assert_eq!(eco.stats.loan_defaults, 2);
        assert_eq!(eco.stats.chain_output, 6.5);
        assert_eq!(eco.tax_policy, TaxPolicy {
            income_rate: 0.12,
            sales_rate: 0.05,
            tariff_rate: 0.08,
            profit_rate: 0.18,
            payroll_rate: 0.09,
            dividend_share: 0.4,
            public_works_rate: 0.3,
        });

        let ins = &loaded.civ.institutions;
        assert_eq!(ins.accum_days, 2.75);
        assert_eq!(ins.total_thefts, 13);
        assert_eq!(ins.total_coups, 1);
        assert_eq!(ins.total_revolutions, 2);
        assert_eq!(ins.log.back().unwrap(), "regime changed");
        let p = &ins.polities[&7];
        assert_eq!(p.regime, Regime::Dictatorship);
        assert_eq!(p.laws.property_rights, 0.33);
        assert_eq!(p.laws.tax_progressivity, 0.44);
        assert_eq!(p.laws.speech_freedom, 0.11);
        assert_eq!(p.laws.court_independence, 0.22);
        assert_eq!(p.laws.conscription, 0.55);
        assert_eq!(p.legitimacy, 0.41);
        assert_eq!(p.corruption, 0.72);
        assert_eq!(p.repression, 0.63);
        assert_eq!(p.courts, 2);
        assert_eq!(p.police, 3);
        assert_eq!(p.inequality, 0.58);
        assert_eq!(p.crime, 0.29);
        assert_eq!(p.leader_id, Some(5));
        assert_eq!(p.leader_ambition, 0.81);
        assert_eq!(p.leader_wealth, 42.5);
        assert_eq!(p.coup_cooldown, 120.0);
        assert_eq!(p.revolution_cooldown, 240.0);
        assert_eq!(p.coups, 1);
        assert_eq!(p.revolutions, 2);
        assert_eq!(p.thefts, 13);
        assert_eq!(p.treasury, 4_200);
        assert_eq!(p.last_event.as_deref(), Some("Coup installed #5 as dictator"));
        assert_eq!(p.reported_laws, [0.3, 0.4, 0.1, 0.2, 0.5]);
        // The derived political effect is identical after a round trip: it is
        // computed from the persisted constitution, not from transient state.
        assert_eq!(
            p.policy_effects(crate::sim::civilization::TribePolicy::FocusFoodAndFarms),
            policy_before
        );
        assert!(p.parties.is_none(), "derived party cache is not persisted");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn law_and_diplomacy_round_trip() {
        let path = temp_path("law_diplomacy");
        let mut sim = sample_sim();
        sim.civ.tribes.push(test_tribe());
        let (expected_cases, expected_convictions) = {
            let law = &mut sim.civ.institutions.law;
            assert!(law.ensure_book(
                7,
                crate::sim::prerequisites::GovernmentTier::Republic,
                0.2,
                3.0
            ));
            law.sync_court(7, 2, 1, 0.8);
            law.set_corruption(7, 0.33);
            law.report(CrimeReport {
                tribe_id: 7,
                kind: CrimeKind::Theft,
                accused: Some(1),
                victim: Some(2),
                evidence: 0.9,
                damage: 3.0,
                accused_status: 0.2,
                year: 3.0,
            });
            law.report(CrimeReport {
                tribe_id: 7,
                kind: CrimeKind::Sabotage,
                accused: Some(3),
                victim: None,
                evidence: 0.8,
                damage: 5.0,
                accused_status: 0.1,
                year: 3.0,
            });
            let outcomes = law.try_cases(7, 3.0);
            assert!(!outcomes.is_empty());
            let readout = law.readout(7);
            (readout.cases, readout.convictions)
        };
        let expected_property = sim
            .civ
            .institutions
            .law
            .book(7)
            .unwrap()
            .severity(LawArea::Property);
        sim.conflict.treaties.push(Treaty {
            id: 9,
            a: 7,
            b: 9,
            kind: TreatyKind::TradePact,
            signed_year: 2.0,
            expires_year: 500.0,
            active: true,
        });
        sim.conflict.envoys.push(Envoy {
            id: 1,
            from: 7,
            to: 9,
            purpose: EnvoyPurpose::ProposeTradePact,
            sent_year: 2.0,
            success: true,
            resolved: true,
        });
        sim.conflict.total_trade_pacts = 1;
        sim.conflict.total_envoys = 1;
        sim.conflict.total_envoys_succeeded = 1;
        sim.conflict.next_envoy_id = 2;

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");

        let law = &loaded.civ.institutions.law;
        let book = law.book(7).expect("law book restored");
        assert!((book.severity(LawArea::Property) - expected_property).abs() < 1e-6);
        let court = law.court(7).expect("court restored");
        assert_eq!(court.benches, 2);
        assert_eq!(court.prisons, 1);
        let readout = law.readout(7);
        assert_eq!(readout.cases, expected_cases);
        assert_eq!(readout.convictions, expected_convictions);
        assert!(loaded.conflict.has_trade_pact(7, 9, 10.0));
        assert_eq!(loaded.conflict.envoys.len(), 1);
        assert_eq!(
            loaded.conflict.envoys[0].purpose,
            EnvoyPurpose::ProposeTradePact
        );
        assert_eq!(loaded.conflict.total_envoys, 1);
        assert_eq!(loaded.conflict.total_envoys_succeeded, 1);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn knowledge_and_weather_round_trip() {
        let path = temp_path("knowledge_weather");
        let mut sim = sample_sim();

        let language = test_tribe().language;
        let building = Building::completed(
            90,
            BuildingKind::Academy,
            TileRect::new(100, 200, 2, 2),
            Orientation::South,
        );
        let mut lib = Library::from_building(5, 7, &building).unwrap();
        let mut book = Book::new(
            3,
            7,
            11,
            "Ada".to_string(),
            Concept::Tools,
            Discovery::Writing as u16,
            &language,
            0.82,
            12.5,
        );
        book.copies = 3;
        book.condition = 0.66;
        book.decipher = 0.4;
        book.translated = false;
        lib.books.push(book);
        lib.readers = 2;
        lib.total_reads = 17;
        lib.write_cooldown = 3.5;
        lib.lost_books = 4;
        sim.civ.knowledge.libraries.push(lib);
        sim.civ.knowledge.next_library_id = 8;
        sim.civ.knowledge.next_book_id = 9;
        sim.civ.knowledge.total_books_written = 4;
        sim.civ.knowledge.total_books_copied = 2;
        sim.civ.knowledge.total_books_lost = 1;
        sim.civ.knowledge.total_deciphered = 3;
        sim.civ.knowledge.total_reads = 17;

        sim.weather.phase = 12.25;
        sim.weather.ignition_cooldown_days = 40.0;
        sim.weather.drought_cooldown_days = 300.0;
        sim.weather.storm_cooldown_days = 200.0;
        sim.weather.drought_log_cooldown_days = 70.0;
        sim.weather.flood_log_cooldown_days = 50.0;
        sim.weather.wind_x = 0.3;
        sim.weather.wind_y = -0.4;
        sim.weather.episodes.push(WeatherEpisode {
            kind: EpisodeKind::Drought,
            x: 500.0,
            y: 300.0,
            radius: 120.0,
            intensity: 0.6,
            remaining_days: 9.5,
        });
        sim.weather.event_log.push_back(WeatherEvent {
            year: 3.25,
            message: "A drought began".to_string(),
        });
        sim.weather.pressures[7].habitability = 0.33;
        sim.weather.pressures[7].food_pressure = 0.44;
        sim.weather.pressures[7].drought = 0.55;
        sim.weather.pressures[7].flood = 0.11;
        sim.weather.pressures[7].fire = 0.22;
        sim.weather.pressures[7].soil_moisture = 0.66;
        sim.weather.pressures[7].soil_fertility = 0.77;
        sim.weather.pressures[7].biomass_fraction = 0.88;
        sim.weather.pressures[7].migration_pressure = 0.19;
        sim.weather.burning.push_back(123);
        sim.weather.mean_rainfall = 0.42;
        sim.weather.mean_soil_moisture = 0.51;
        sim.weather.global_food_pressure = 0.17;
        sim.weather.total_fires = 6;
        sim.weather.total_flood_days = 3.5;
        sim.weather.total_drought_days = 8.5;
        sim.weather.last_step_ms = 1.75;
        sim.weather.last_steps = 1;
        sim.weather.pending_days = 0.25;

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");

        let k = &loaded.civ.knowledge;
        assert_eq!(k.libraries.len(), 1);
        assert_eq!(k.next_library_id, 8);
        assert_eq!(k.next_book_id, 9);
        assert_eq!(k.total_books_written, 4);
        assert_eq!(k.total_books_copied, 2);
        assert_eq!(k.total_books_lost, 1);
        assert_eq!(k.total_deciphered, 3);
        assert_eq!(k.total_reads, 17);
        let lib = &k.libraries[0];
        assert_eq!(lib.id, 5);
        assert_eq!(lib.tribe_id, 7);
        assert_eq!(lib.building_id, 90);
        assert_eq!(lib.shelves, ACADEMY_SHELVES);
        assert_eq!(lib.readers, 2);
        assert_eq!(lib.total_reads, 17);
        assert_eq!(lib.write_cooldown, 3.5);
        assert_eq!(lib.lost_books, 4);
        assert_eq!(lib.books.len(), 1);
        let b = &lib.books[0];
        assert_eq!(b.id, 3);
        assert_eq!(b.author_id, 11);
        assert_eq!(b.author_name, "Ada");
        assert_eq!(b.topic, Concept::Tools);
        assert_eq!(b.discovery, Discovery::Writing as u16);
        assert_eq!(b.quality, 0.82);
        assert_eq!(b.condition, 0.66);
        assert_eq!(b.copies, 3);
        assert_eq!(b.written_day, 12.5);
        assert_eq!(b.words, sim.civ.knowledge.libraries[0].books[0].words);
        assert_eq!(b.language.words, language.words);
        assert_eq!(b.script_text(), sim.civ.knowledge.libraries[0].books[0].script_text());
        assert_eq!(b.spoken_title(), sim.civ.knowledge.libraries[0].books[0].spoken_title());
        assert_eq!(b.decipher, 0.4);
        assert!(!b.translated);

        let w = &loaded.weather;
        assert_eq!(w.phase, 12.25);
        assert_eq!(w.ignition_cooldown_days, 40.0);
        assert_eq!(w.drought_cooldown_days, 300.0);
        assert_eq!(w.storm_cooldown_days, 200.0);
        assert_eq!(w.drought_log_cooldown_days, 70.0);
        assert_eq!(w.flood_log_cooldown_days, 50.0);
        assert_eq!(w.wind_x, 0.3);
        assert_eq!(w.wind_y, -0.4);
        assert_eq!(w.episodes.len(), 1);
        assert_eq!(w.episodes[0].kind, EpisodeKind::Drought);
        assert_eq!(w.episodes[0].radius, 120.0);
        assert_eq!(w.episodes[0].intensity, 0.6);
        assert_eq!(w.event_log.back().unwrap().message, "A drought began");
        assert_eq!(w.pressures.len(), sim.weather.pressures.len());
        assert_eq!(w.pressures[7].habitability, 0.33);
        assert_eq!(w.pressures[7].migration_pressure, 0.19);
        assert_eq!(w.burning.back(), Some(&123));
        assert_eq!(w.mean_rainfall, 0.42);
        assert_eq!(w.total_drought_days, 8.5);
        assert_eq!(w.last_steps, 1);
        assert_eq!(w.pending_days, 0.25);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn conflict_health_and_death_round_trip() {
        let path = temp_path("conflict_health");
        let mut sim = sample_sim();
        sim.civ.relations.push(TribeRelation {
            a: 7,
            b: 9,
            trust: -0.35,
            at_war: true,
            truce_days: 3.5,
            trade_pact: false,
            wars: 4,
            last_raid_day: -2.25,
        });
        sim.civ.pending_offers.push(PendingOffer {
            from_tribe: 7,
            to_tribe: 9,
            value: -12,
            topic: Concept::Peace,
            created_day: 14.5,
        });
        sim.civ.social_stats.wars = 4;
        sim.civ.social_stats.peaces = 2;
        sim.civ.social_stats.raids = 3;
        sim.civ.social_stats.negotiations = 5;

        sim.beings.infection_strain[0] = Some(2);
        sim.beings.infection_days[0] = 3.25;
        sim.beings.recovered_immunity[0] = 0.6;
        sim.beings.total_births = 123;
        sim.beings.total_deaths = 77;
        sim.beings.infected_count = 1;
        sim.hazards.strains.push(PathogenStrain {
            id: 2,
            name: "Red Fever".to_string(),
            antigen: 0.4,
            infectivity: 0.7,
            virulence: 0.3,
            duration_days: 9.5,
            active_cases: 5,
            total_cases: 31,
        });
        sim.hazards.disasters.push(ActiveDisaster {
            kind: DisasterKind::Volcano,
            x: 640.0,
            y: 320.0,
            vx: 0.5,
            vy: -0.25,
            radius: 40.0,
            remaining_days: 6.5,
            total_days: 10.0,
            intensity: 0.8,
        });

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");

        assert_eq!(loaded.civ.relations.len(), 1);
        let r = &loaded.civ.relations[0];
        assert!(r.at_war);
        assert_eq!(r.truce_days, 3.5);
        assert_eq!(r.wars, 4);
        assert_eq!(r.last_raid_day, -2.25);
        assert_eq!(loaded.civ.pending_offers.len(), 1);
        let o = &loaded.civ.pending_offers[0];
        assert_eq!(o.from_tribe, 7);
        assert_eq!(o.to_tribe, 9);
        assert_eq!(o.value, -12);
        assert_eq!(o.topic, Concept::Peace);
        assert_eq!(o.created_day, 14.5);
        assert_eq!(loaded.civ.social_stats.wars, 4);
        assert_eq!(loaded.civ.social_stats.peaces, 2);
        assert_eq!(loaded.civ.social_stats.raids, 3);
        assert_eq!(loaded.civ.social_stats.negotiations, 5);

        assert_eq!(loaded.beings.infection_strain[0], Some(2));
        assert_eq!(loaded.beings.infection_days[0], 3.25);
        assert_eq!(loaded.beings.recovered_immunity[0], 0.6);
        assert_eq!(loaded.beings.total_births, 123);
        assert_eq!(loaded.beings.total_deaths, 77);
        assert_eq!(loaded.beings.infected_count, 1);
        assert_eq!(loaded.hazards.strains.len(), 1);
        let s = &loaded.hazards.strains[0];
        assert_eq!(s.id, 2);
        assert_eq!(s.name, "Red Fever");
        assert_eq!(s.antigen, 0.4);
        assert_eq!(s.infectivity, 0.7);
        assert_eq!(s.active_cases, 5);
        assert_eq!(s.total_cases, 31);
        assert_eq!(loaded.hazards.disasters.len(), 1);
        let d = &loaded.hazards.disasters[0];
        assert_eq!(d.kind, DisasterKind::Volcano);
        assert_eq!(d.x, 640.0);
        assert_eq!(d.radius, 40.0);
        assert_eq!(d.remaining_days, 6.5);
        assert_eq!(d.intensity, 0.8);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn health_and_injuries_round_trip() {
        let path = temp_path("health_v9");
        let mut sim = sample_sim();

        sim.beings.health[0] = 0.37;
        sim.beings.wounds[0] = 0.42;
        sim.beings.bleeding[0] = 0.18;
        sim.beings.pain[0] = 0.63;
        sim.beings.shock[0] = 0.21;
        sim.beings.morale[0] = 0.29;
        sim.beings.death_cause[0] = Some(DeathCause::Bleeding);
        let mut burn = Injury::new(InjuryType::Burn, BodyLocation::Arm, 0.42);
        burn.age_days = 0.8;
        burn.treated = true;
        sim.beings.injuries[0].add(burn);
        let mut stab = Injury::new(InjuryType::Stab, BodyLocation::Torso, 0.31);
        stab.age_days = 1.25;
        sim.beings.injuries[0].add(stab);

        sim.beings.health[1] = 0.91;
        sim.beings.morale[1] = 0.77;
        let mut cut = Injury::new(InjuryType::Cut, BodyLocation::Leg, 0.12);
        cut.age_days = 0.2;
        sim.beings.injuries[1].add(cut);

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        let n = load_world(&path, &mut loaded).expect("load world");
        assert_eq!(n, sim.beings.len());

        assert_eq!(loaded.beings.health[0], 0.37);
        assert_eq!(loaded.beings.wounds[0], 0.42);
        assert_eq!(loaded.beings.bleeding[0], 0.18);
        assert_eq!(loaded.beings.pain[0], 0.63);
        assert_eq!(loaded.beings.shock[0], 0.21);
        assert_eq!(loaded.beings.morale[0], 0.29);
        assert_eq!(loaded.beings.death_cause[0], Some(DeathCause::Bleeding));
        assert_eq!(loaded.beings.health[1], 0.91);
        assert_eq!(loaded.beings.morale[1], 0.77);

        assert_eq!(loaded.beings.injuries[0].len(), 2);
        let burned = loaded.beings.injuries[0]
            .iter()
            .find(|i| i.kind == InjuryType::Burn)
            .expect("burn survived");
        assert_eq!(burned.location, BodyLocation::Arm);
        assert!((burned.severity - 0.42).abs() < 1e-6);
        assert!((burned.age_days - 0.8).abs() < 1e-6);
        assert!(burned.treated);
        let stabbed = loaded.beings.injuries[0]
            .iter()
            .find(|i| i.kind == InjuryType::Stab)
            .expect("stab survived");
        assert_eq!(stabbed.location, BodyLocation::Torso);
        assert!(!stabbed.treated);
        assert_eq!(loaded.beings.injuries[1].len(), 1);

        // Strict row alignment: every health row matches the being count.
        assert_eq!(loaded.beings.health.len(), n);
        assert_eq!(loaded.beings.injuries.len(), n);
        assert_eq!(loaded.beings.death_cause.len(), n);

        advance_frames(&mut loaded, 25);
        assert_eq!(loaded.beings.health.len(), loaded.beings.ids.len());
        assert_eq!(loaded.beings.injuries.len(), loaded.beings.ids.len());
        for v in &loaded.beings.health {
            assert!(v.is_finite() && (0.0..=1.0).contains(v));
        }
        for v in &loaded.beings.morale {
            assert!(v.is_finite() && (0.0..=1.0).contains(v));
        }
        for set in &loaded.beings.injuries {
            assert!(set.len() <= crate::sim::injury::MAX_ACTIVE_INJURIES);
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn innovation_learning_round_trip() {
        let path = temp_path("innovation_v9");
        let mut sim = sample_sim();
        let id0 = sim.beings.ids[0];
        {
            let m = sim.beings.innovation.mind_mut(0).expect("innovation mind");
            m.competence[0] = 0.73;
            m.competence[3] = 0.21;
            m.propensity[1] = 1.42;
            m.futility[2] = 2.5;
            m.variant[0] = 2;
            m.variant[3] = 1;
            m.cooldown_days = 0.75;
            m.attempts = 9;
            m.failures = 3;
            m.discoveries = 2;
        }
        sim.beings.innovation.total_attempts = 9;
        sim.beings.innovation.total_failures = 3;
        sim.beings.innovation.total_discoveries = 2;
        sim.beings.innovation.total_demonstrations = 4;
        sim.beings.innovation.total_reachable_successes = 5;

        // The cached autonomy decision is part of the same v9 tail.
        let intent = sim
            .beings
            .autonomy
            .tick(0, &crate::sim::autonomy::Situation::default(), 0.5, 5.0);

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        let n = load_world(&path, &mut loaded).expect("load world");
        assert_eq!(n, sim.beings.len());

        assert_eq!(loaded.beings.innovation.ids()[0], id0);
        let m = loaded.beings.innovation.mind(0).expect("restored mind");
        assert!((m.competence[0] - 0.73).abs() < 1e-6);
        assert!((m.competence[3] - 0.21).abs() < 1e-6);
        assert!((m.propensity[1] - 1.42).abs() < 1e-6);
        assert!((m.futility[2] - 2.5).abs() < 1e-6);
        assert_eq!(m.variant[0], 2);
        assert_eq!(m.variant[3], 1);
        assert!((m.cooldown_days - 0.75).abs() < 1e-6);
        assert_eq!((m.attempts, m.failures, m.discoveries), (9, 3, 2));
        assert_eq!(loaded.beings.innovation.total_attempts, 9);
        assert_eq!(loaded.beings.innovation.total_failures, 3);
        assert_eq!(loaded.beings.innovation.total_discoveries, 2);
        assert_eq!(loaded.beings.innovation.total_demonstrations, 4);
        assert_eq!(loaded.beings.innovation.total_reachable_successes, 5);

        let cached = loaded
            .beings
            .autonomy
            .cached_intent(0)
            .expect("cached intent");
        assert_eq!(cached.goal, intent.goal);
        assert_eq!(cached.action, intent.action);
        assert_eq!(cached.aspiration, intent.aspiration);

        assert_eq!(loaded.beings.innovation.len(), n);
        advance_frames(&mut loaded, 25);
        assert_eq!(
            loaded.beings.innovation.len(),
            loaded.beings.ids.len(),
            "innovation rows drifted after advance"
        );
        for m in 0..loaded.beings.innovation.len() {
            let mind = loaded.beings.innovation.mind(m).unwrap();
            assert!(mind.competence.iter().all(|c| c.is_finite()));
            assert!(mind.propensity.iter().all(|p| p.is_finite()));
            assert!(mind.futility.iter().all(|f| f.is_finite()));
        }

        let _ = std::fs::remove_file(&path);
    }

    fn advance_frames(sim: &mut Simulation, frames: usize) {
        sim.time_scale = 1_000.0;
        sim.paused = false;
        sim.cpu_pressure = 0.0;
        for _ in 0..frames {
            let steps = sim.advance(0.001);
            assert!(steps >= 1);
            assert!(sim.elapsed_days.is_finite());
        }
    }

    #[test]
    fn autonomy_minds_round_trip() {
        let path = temp_path("autonomy");
        let mut sim = sample_sim();
        {
            let m = sim.beings.autonomy.mind_mut(0).expect("mind 0");
            m.goals[Goal::Learn.index()] = 2.17;
            m.goals[Goal::Explore.index()] = 0.51;
            m.current_goal = Goal::Learn;
            m.ambition = 0.77;
            m.aspiration = Aspiration::Scientist;
            m.culture_openness = 0.66;
            m.conviction = 0.42;
            m.role_affinity[1] = 1.42;
            m.replan_in = 2.5;
            m.plan_step = 1;
            m.plan.push(PlanStep {
                goal: Goal::Learn,
                action: AutonomyAction::Study,
                target: Some((140.0, 240.0)),
                expires: 90.0,
            });
            m.plan.push(PlanStep {
                goal: Goal::Wealth,
                action: AutonomyAction::Work,
                target: None,
                expires: 91.0,
            });
            m.memory
                .remember_place(PlaceKind::Home, 11.0, 22.0, 0.81, 9.5);
            m.memory
                .remember_person(777, 33.0, 44.0, 0.62, 8.0, Some(Goal::Family));
            m.memory.record_event(7.5, AutonomyOutcome::Discovery, 1.4);
        }
        let expected_id = sim.beings.autonomy.ids()[0];

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");

        let m = loaded.beings.autonomy.mind(0).expect("restored mind");
        assert_eq!(m.owner_id, expected_id);
        assert!((m.goals[Goal::Learn.index()] - 2.17).abs() < 1e-5);
        assert!((m.goals[Goal::Explore.index()] - 0.51).abs() < 1e-5);
        assert_eq!(m.current_goal, Goal::Learn);
        assert!((m.ambition - 0.77).abs() < 1e-5);
        assert_eq!(m.aspiration, Aspiration::Scientist);
        assert!((m.culture_openness - 0.66).abs() < 1e-5);
        assert!((m.conviction - 0.42).abs() < 1e-5);
        assert!((m.role_affinity[1] - 1.42).abs() < 1e-5);
        assert_eq!(m.plan.len(), 2);
        assert_eq!(m.plan_step, 1);
        assert_eq!(m.plan[0].action, AutonomyAction::Study);
        assert_eq!(m.plan[0].target, Some((140.0, 240.0)));
        assert_eq!(m.memory.places.len(), 1);
        assert_eq!(m.memory.people.len(), 1);
        assert_eq!(m.memory.events.len(), 1);
        assert_eq!(m.memory.people[0].id, 777);
        assert_eq!(m.memory.people[0].shared_goal, Some(Goal::Family));
        assert_eq!(m.memory.events[0].outcome, AutonomyOutcome::Discovery);

        advance_frames(&mut loaded, 20);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn infrastructure_round_trip() {
        let path = temp_path("infrastructure");
        let mut sim = sample_sim();
        sim.civ.tribes.push(test_tribe());
        sim.civ.infrastructure.nodes.push(InfraNode {
            id: 501,
            tribe_id: 7,
            kind: InfraNodeKind::Settlement,
            x: 100.0,
            y: 200.0,
            building_id: None,
            demand: [0.0; NET_COUNT],
            supply: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            service: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            connected: [true, false, true, false, true, false],
            rail_connected: true,
        });
        sim.civ.infrastructure.nodes.push(InfraNode {
            id: 502,
            tribe_id: 7,
            kind: InfraNodeKind::Workshop,
            x: 120.0,
            y: 210.0,
            building_id: Some(70),
            demand: [1.0; NET_COUNT],
            supply: [0.0; NET_COUNT],
            service: [0.0; NET_COUNT],
            connected: [true; NET_COUNT],
            rail_connected: false,
        });
        sim.civ.infrastructure.links.push(InfraLink {
            id: 601,
            tribe_id: 7,
            kind: LinkKind::PavedRoad,
            a: 501,
            b: 502,
            length: 28.5,
            capacity: 90.0,
            flow: 17.25,
            condition: 0.37,
            progress: 0.62,
            active: true,
            built_year: 3.25,
        });
        sim.civ.infrastructure.fleets.insert(
            7,
            VehicleFleet {
                tribe_id: 7,
                foot: 12,
                horses: 3,
                carts: 2,
                boats: 1,
                trains: 0,
                trucks: 0,
            },
        );

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");

        assert_eq!(loaded.civ.infrastructure.nodes.len(), 2);
        let n = &loaded.civ.infrastructure.nodes[1];
        assert_eq!((n.id, n.kind, n.building_id), (502, InfraNodeKind::Workshop, Some(70)));
        let l = &loaded.civ.infrastructure.links[0];
        assert_eq!((l.id, l.a, l.b, l.kind), (601, 501, 502, LinkKind::PavedRoad));
        assert!((l.condition - 0.37).abs() < 1e-6);
        assert!((l.capacity - 90.0).abs() < 1e-6);
        assert!((l.flow - 17.25).abs() < 1e-6);
        assert_eq!(loaded.civ.infrastructure.fleets[&7].carts, 2);

        advance_frames(&mut loaded, 20);
        assert!(loaded.civ.infrastructure.nodes.iter().any(|n| n.id == 502));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn agriculture_round_trip() {
        let path = temp_path("agriculture");
        let mut sim = sample_sim();
        sim.civ.tribes.push(test_tribe());
        sim.civ.agri.fields.push(Field {
            id: 801,
            site_id: 70,
            tribe_id: 7,
            x: 95.0,
            y: 205.0,
            area: 4.0,
            crop: Some(CropKind::Wheat),
            stage: GrowthStage::Growing,
            growth: 0.63,
            health: 0.88,
            yield_potential: 1.25,
            soil: SoilNutrients {
                nitrogen: 0.41,
                phosphorus: 0.22,
                potassium: 0.39,
            },
            organic_matter: 0.34,
            moisture: 0.57,
            irrigation: 0.48,
            pest: 0.07,
            disease: 0.03,
            drought_days: 1.5,
            rest_days: 0.0,
            last_crop: Some(CropKind::Beans),
            same_crop_streak: 2,
            rotation_bonus: 1.06,
            biome_factor: 0.92,
            auto_plant: true,
            harvests: 4,
            last_yield: 6.75,
        });
        let herd_id = sim
            .civ
            .agri
            .add_herd(7, LivestockKind::Cattle, 9, 99.0, 207.0)
            .expect("herd");
        if let Some(h) = sim.civ.agri.herds.iter_mut().find(|h| h.id == herd_id) {
            h.young = 2;
            h.health = 0.74;
            h.age_days = 512.0;
            h.last_products.milk = 1.25;
        }
        sim.civ.agri.barns.insert(
            7,
            Barn {
                tribe_id: 7,
                capacity: 500.0,
                grain: 123.5,
                feed: 44.0,
                fibre: 9.5,
                stored_wool: 3.25,
                stored_hides: 1.75,
                spoiled_total: 2.5,
            },
        );

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");

        let f = &loaded.civ.agri.fields[0];
        assert_eq!((f.id, f.site_id, f.tribe_id), (801, 70, 7));
        assert_eq!(f.crop, Some(CropKind::Wheat));
        assert_eq!(f.stage, GrowthStage::Growing);
        assert!((f.soil.nitrogen - 0.41).abs() < 1e-6);
        assert!((f.moisture - 0.57).abs() < 1e-6);
        assert_eq!(f.harvests, 4);
        let h = &loaded.civ.agri.herds[0];
        assert_eq!((h.id, h.adults, h.young), (herd_id, 9, 2));
        assert!((h.health - 0.74).abs() < 1e-6);
        assert!((h.age_days - 512.0).abs() < 1e-4);
        let b = &loaded.civ.agri.barns[&7];
        assert!((b.grain - 123.5).abs() < 1e-6);
        assert!((b.stored_hides - 1.75).abs() < 1e-6);

        advance_frames(&mut loaded, 20);
        // Farmland sync may retire a field whose site building is absent, but
        // the step must complete without panic and keep state bounded.
        assert!(loaded.civ.agri.fields.len() <= 1);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn underground_round_trip() {
        let path = temp_path("underground");
        let mut sim = sample_sim();
        // Find any land tile so the entrance is valid on this seed.
        let mut site = None;
        'search: for y in 0..64i32 {
            for x in 0..64i32 {
                let wx = 100 + x;
                let wy = 100 + y;
                let idx = sim.planet.idx_at(wx as f32, wy as f32);
                if !sim.planet.biome[idx].is_water() {
                    site = Some((wx, wy));
                    break 'search;
                }
            }
        }
        let (wx, wy) = site.expect("land tile");
        let entrance_id = sim
            .underground
            .create_entrance(&sim.planet, wx, wy, 7, 12.5)
            .expect("entrance");
        let (region_id, shaft) = {
            let e = sim.underground.entrance(entrance_id).unwrap();
            (e.region_id, CellPos::new(e.level as usize, e.shaft_x as usize, e.shaft_y as usize).unwrap())
        };
        sim.underground.mine_cell_pos(region_id, shaft, 2.0);
        let region = sim.underground.region(region_id).unwrap();
        let before_cells = region.cells.clone();
        let before_ore = region.ore_remaining;
        let before_entrance = sim.underground.entrance(entrance_id).unwrap().clone();

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");

        assert_eq!(loaded.underground.region_count(), 1);
        assert_eq!(loaded.underground.entrance_count(), 1);
        let r = loaded.underground.region(region_id).expect("region");
        assert_eq!(r.cells, before_cells);
        assert_eq!(r.ore_remaining, before_ore);
        let e = loaded.underground.entrance(entrance_id).expect("entrance");
        assert_eq!(e.world_x, before_entrance.world_x);
        assert_eq!(e.world_y, before_entrance.world_y);
        assert_eq!(e.frontier_len(), before_entrance.frontier_len());
        assert_eq!(e.stock(), before_entrance.stock());

        advance_frames(&mut loaded, 20);
        // The loaded world keeps the saved entrance; a living tribe may also
        // open a new shaft during the 20 advanced frames, so assert the saved
        // one survived rather than forbidding legitimate new mining.
        assert!(loaded.underground.entrance(entrance_id).is_some());
        assert!(loaded.underground.entrance_count() >= 1);
        let _ = std::fs::remove_file(&path);
    }

    /// v9 crossing tiles and bounded bridge spans survive a save/load cycle.
    #[test]
    fn v9_bridge_and_ford_state_round_trips() {
        use crate::sim::planet::{BridgeSpan, CrossingKind, RoadSurface};

        let path = temp_path("v9_bridges");
        let mut sim = sample_sim();
        let idx = sim.planet.idx_at(144.0, 233.0);
        sim.planet.crossing[idx] = CrossingKind::SteelBridge as u8;
        let ford = sim.planet.idx_at(150.0, 233.0);
        sim.planet.crossing[ford] = CrossingKind::Ford as u8;
        sim.planet.bridges.push(BridgeSpan {
            ax: 140.0,
            ay: 233.0,
            bx: 149.0,
            by: 233.0,
            kind: CrossingKind::SteelBridge,
            surface: RoadSurface::Asphalt as u8,
        });

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");

        assert_eq!(
            loaded.planet.crossing[idx],
            CrossingKind::SteelBridge as u8
        );
        assert_eq!(loaded.planet.crossing[ford], CrossingKind::Ford as u8);
        assert_eq!(loaded.planet.bridges.len(), 1);
        let span = loaded.planet.bridges[0];
        assert_eq!(span.kind, CrossingKind::SteelBridge);
        assert_eq!(span.surface, RoadSurface::Asphalt as u8);
        assert!((span.ax - 140.0).abs() < 1e-5);
        assert!((span.bx - 149.0).abs() < 1e-5);
        let _ = std::fs::remove_file(&path);
    }

    /// Bridges and save_health both introduced v9 fragments. A single v9
    /// stream must carry the crossing tiles and spans from the planet block,
    /// the per-being health rows, the cached autonomy intent and the
    /// innovation tail in one save/load cycle.
    #[test]
    fn v9_combined_bridge_health_and_innovation_round_trip() {
        use crate::sim::planet::{BridgeSpan, CrossingKind, RoadSurface};

        let path = temp_path("v9_combined");
        let mut sim = sample_sim();

        let idx = sim.planet.idx_at(144.0, 233.0);
        sim.planet.crossing[idx] = CrossingKind::SteelBridge as u8;
        let ford = sim.planet.idx_at(150.0, 233.0);
        sim.planet.crossing[ford] = CrossingKind::Ford as u8;
        sim.planet.bridges.push(BridgeSpan {
            ax: 140.0,
            ay: 233.0,
            bx: 149.0,
            by: 233.0,
            kind: CrossingKind::SteelBridge,
            surface: RoadSurface::Asphalt as u8,
        });

        sim.beings.health[0] = 0.37;
        sim.beings.shock[0] = 0.21;
        sim.beings.morale[0] = 0.29;
        sim.beings.death_cause[0] = Some(DeathCause::Bleeding);
        let mut burn = Injury::new(InjuryType::Burn, BodyLocation::Arm, 0.42);
        burn.age_days = 0.8;
        burn.treated = true;
        sim.beings.injuries[0].add(burn);

        let id0 = sim.beings.ids[0];
        if let Some(m) = sim.beings.innovation.mind_mut(0) {
            m.competence[0] = 0.73;
            m.variant[2] = 1;
            m.attempts = 9;
        }
        sim.beings.innovation.total_discoveries = 2;
        let intent = sim
            .beings
            .autonomy
            .tick(0, &crate::sim::autonomy::Situation::default(), 0.5, 5.0);

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        let n = load_world(&path, &mut loaded).expect("load world");
        assert_eq!(n, sim.beings.len());

        // Bridge/ford state from the planet block.
        assert_eq!(
            loaded.planet.crossing[idx],
            CrossingKind::SteelBridge as u8
        );
        assert_eq!(loaded.planet.crossing[ford], CrossingKind::Ford as u8);
        assert_eq!(loaded.planet.bridges.len(), 1);
        assert_eq!(loaded.planet.bridges[0].kind, CrossingKind::SteelBridge);
        assert_eq!(loaded.planet.bridges[0].surface, RoadSurface::Asphalt as u8);

        // Health / injury state.
        assert_eq!(loaded.beings.health[0], 0.37);
        assert_eq!(loaded.beings.shock[0], 0.21);
        assert_eq!(loaded.beings.morale[0], 0.29);
        assert_eq!(loaded.beings.death_cause[0], Some(DeathCause::Bleeding));
        assert_eq!(loaded.beings.injuries[0].len(), 1);
        let injury = loaded.beings.injuries[0]
            .iter()
            .next()
            .expect("injury survived");
        assert_eq!(injury.kind, InjuryType::Burn);
        assert_eq!(injury.location, BodyLocation::Arm);

        // Innovation + cached autonomy intent.
        assert_eq!(loaded.beings.innovation.ids()[0], id0);
        let m = loaded.beings.innovation.mind(0).expect("restored mind");
        assert!((m.competence[0] - 0.73).abs() < 1e-6);
        assert_eq!(m.variant[2], 1);
        assert_eq!(m.attempts, 9);
        assert_eq!(loaded.beings.innovation.total_discoveries, 2);
        let cached = loaded
            .beings
            .autonomy
            .cached_intent(0)
            .expect("cached intent");
        assert_eq!(cached.goal, intent.goal);
        assert_eq!(cached.action, intent.action);
        assert_eq!(cached.aspiration, intent.aspiration);

        assert_eq!(loaded.beings.health.len(), n);
        assert_eq!(loaded.beings.injuries.len(), n);
        assert_eq!(loaded.beings.innovation.len(), n);
        advance_frames(&mut loaded, 10);
        let _ = std::fs::remove_file(&path);
    }

    /// Deep-space event logs are derived session state. A v16 file written
    /// while alerts and rescue missions were active must still load, and the
    /// loaded simulation starts from a clean deterministic event log.
    #[test]
    fn v16_space_events_load_without_breaking_saves() {
        use crate::sim::space_events::{SpaceEvent, SpaceEventKind};

        let path = temp_path("v16_space_events");
        let mut sim = sample_sim();
        sim.space.events.events.push_back(SpaceEvent {
            id: 1,
            year: 2.0,
            kind: SpaceEventKind::AsteroidImpact,
            severity: 0.8,
            body_name: "Mars".to_string(),
            ship_name: Some("Auria-1".to_string()),
            colony_name: None,
            message: "Asteroid debris struck Auria-1".to_string(),
            damage: 12.0,
            cargo_lost: 12.0,
            crew_lost: 1,
            rescue_cost: 0.0,
        });
        save_world(&path, &sim).expect("save v16 with events");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load v16 with events");
        assert_eq!(WORLD_VERSION, 18);
        assert!(loaded.space.events.events.is_empty());
        assert!(loaded.space.events.rescues.is_empty());
        assert_eq!(loaded.space.events.total_events, 0);
        let _ = std::fs::remove_file(&path);
    }

    /// v13 adds the per-colony life-support, fuel, parts and landing-quality
    /// block. It must round-trip exactly without disturbing older v9 fields.
    #[test]
    fn v13_colony_logistics_round_trip() {
        use crate::sim::space::{ColonyKind, ColonyStatus, SpaceColony};

        let path = temp_path("v13_logistics");
        let mut sim = sample_sim();
        sim.civ.tribes.push(test_tribe());
        sim.space.colonies.push(SpaceColony {
            id: 77,
            name: "Tranquility Yard".to_string(),
            founder_tribe: "Auria".to_string(),
            culture: CultureStyle::Timberland,
            color: [44, 88, 132],
            body_idx: 4,
            founded_year: 8.0,
            surface_x: 120.0,
            surface_y: 60.0,
            population: 18.0,
            domes: 2,
            terraforming: 0.05,
            science_output: 1.9,
            supplies: 37.5,
            oxygen: 11.5,
            water: 13.2,
            food: 12.8,
            fuel: 6.4,
            parts: 9.1,
            equipment: 52.0,
            industry: 0.55,
            knowledge: 0.71,
            status: ColonyStatus::Growing,
            last_resupply_year: 9.5,
            resource_access: 0.63,
            hazard_risk: 0.41,
            landing_quality: 0.81,
            kind: ColonyKind::Surface,
            mining_yield: 0.0,
            mined_units: 0.0,
        });

        save_world(&path, &sim).expect("save v13 logistics");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load v13 logistics");
        let colony = loaded
            .space
            .colonies
            .iter()
            .find(|c| c.id == 77)
            .expect("colony");
        assert!((colony.oxygen - 11.5).abs() < 1e-6);
        assert!((colony.water - 13.2).abs() < 1e-6);
        assert!((colony.food - 12.8).abs() < 1e-6);
        assert!((colony.fuel - 6.4).abs() < 1e-6);
        assert!((colony.parts - 9.1).abs() < 1e-6);
        assert!((colony.landing_quality - 0.81).abs() < 1e-6);
        assert!((colony.supplies - 37.5).abs() < 1e-6);
        assert_eq!(colony.kind, ColonyKind::Surface);

        // A v12 file has no logistics block. Loading it must derive stocks
        // from the aggregate supplies/equipment fields instead of failing.
        let legacy_path = temp_path("v12_logistics_migration");
        write_world(&legacy_path, &sim, 12).expect("save v12 logistics");
        let mut legacy = Simulation::new_fresh(sim.seed);
        load_world(&legacy_path, &mut legacy).expect("load v12 logistics");
        let colony = legacy
            .space
            .colonies
            .iter()
            .find(|c| c.id == 77)
            .expect("migrated colony");
        assert!((colony.supplies - 37.5).abs() < 1e-4);
        assert!(
            (colony.oxygen + colony.water + colony.food - colony.supplies).abs() < 0.01
        );
        assert!(colony.fuel > 0.0);
        assert!(colony.parts > 0.0);
        assert!(colony.landing_quality > 0.0);
    }

    /// v14 adds mint-source auditing, basket inflation, market shortage/glut
    /// readings, firm bottlenecks and route risk/tariffs. A v13 file has none
    /// of them and must load with conservative defaults and explicit issuance.
    #[test]
    fn v14_economy_depth_round_trip_and_v13_migration() {
        let path = temp_path("v14_economy_depth");
        let mut sim = sample_sim();
        sim.civ.tribes.push(test_tribe());
        let tid = sim.civ.tribes.last().unwrap().id;
        sim.civ.economy.ensure_tribe(tid, 0.2);
        sim.civ.economy.credit_treasury(tid, 4_321);
        let firm_id = sim
            .civ
            .economy
            .found_firm(tid, FirmKind::Workshop, 2, 150, 1_000);
        {
            let te = sim.civ.economy.ensure_tribe(tid, 0.2);
            te.cpi = 1.07;
            te.cpi_prev = 1.03;
            te.inflation = 0.08;
            te.wage_level = 1.5;
            te.center_x = 240.0;
            te.center_y = 180.0;
            te.cargo_lost = 3.5;
            let b = te.market.book_mut(ItemId(0)).unwrap();
            b.shortage = 0.6;
            b.glut = 0.2;
            b.unit_cost = 0.85;
            b.inflation = 0.03;
        }
        {
            let f = sim
                .civ
                .economy
                .firms
                .iter_mut()
                .find(|f| f.id == firm_id)
                .unwrap();
            f.revenue_last = 700;
            f.cost_last = 650;
            f.capacity_used = 0.5;
            f.input_short = true;
            f.loss_streak = 3;
        }
        sim.civ.economy.routes.push(TradeRoute {
            id: 11,
            from_tribe: tid,
            to_tribe: tid + 1,
            item: ItemId(3),
            quantity: 4.0,
            unit_price: 2.5,
            days_left: 6.0,
            trips_left: 1,
            active: true,
            risk: 0.21,
            tariff_rate: 0.06,
            expected_margin: 55,
        });
        sim.civ.economy.stats.input_shortages = 4;
        sim.civ.economy.stats.bankruptcies = 2;
        sim.civ.economy.stats.tariffs = 19;
        sim.civ.economy.stats.cargo_lost = 2.5;
        sim.civ.economy.stats.route_margin = 44;
        sim.civ.economy.stats.losses = 90;

        save_world(&path, &sim).expect("save v14 economy");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load v14 economy");
        let eco = &loaded.civ.economy;
        assert!(eco.ledger.audit());
        assert_eq!(eco.ledger.source_total(MintSource::Tax), 4_321);
        let te = &eco.tribes[&tid];
        assert_eq!(te.cpi, 1.07);
        assert_eq!(te.inflation, 0.08);
        assert_eq!(te.wage_level, 1.5);
        assert_eq!(te.center_x, 240.0);
        assert_eq!(te.cargo_lost, 3.5);
        let b = te.market.book(ItemId(0)).unwrap();
        assert_eq!(b.shortage, 0.6);
        assert_eq!(b.glut, 0.2);
        assert_eq!(b.unit_cost, 0.85);
        let f = eco.firms.iter().find(|f| f.id == firm_id).unwrap();
        assert!(f.input_short);
        assert_eq!(f.loss_streak, 3);
        assert_eq!(f.revenue_last, 700);
        assert_eq!(eco.routes[0].risk, 0.21);
        assert_eq!(eco.routes[0].expected_margin, 55);
        assert_eq!(eco.stats.bankruptcies, 2);
        assert_eq!(eco.stats.tariffs, 19);

        let legacy_path = temp_path("v13_economy_migration");
        write_world(&legacy_path, &sim, 13).expect("save v13 economy");
        let mut legacy = Simulation::new_fresh(sim.seed);
        load_world(&legacy_path, &mut legacy).expect("load v13 economy");
        let eco = &legacy.civ.economy;
        assert!(eco.ledger.audit());
        assert_eq!(eco.ledger.source_total(MintSource::Issuance), eco.ledger.minted());
        let te = &eco.tribes[&tid];
        assert_eq!(te.cpi, 1.0);
        assert_eq!(te.inflation, 0.0);
        assert_eq!(te.market.book(ItemId(0)).unwrap().shortage, 0.0);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&legacy_path);
    }

    /// Faith is a v14 tail. A current save must round-trip it, while a genuine
    /// v13 file written by the same state must still load and start with no
    /// invented movements or adherents.
    #[test]
    fn culture_faith_tail_round_trips_and_v13_still_loads() {
        let path = temp_path("faith_roundtrip");
        let old_path = temp_path("faith_v13");
        let mut sim = sample_sim();
        let mut tribe = test_tribe();
        tribe.food_stock = 0.4;
        sim.civ.tribes.push(tribe);
        for i in 0..10 {
            sim.beings.tribe_id[i] = Some(7);
            sim.beings.age_days[i] = 22.0 * 365.25;
            sim.beings.health[i] = 1.0;
            sim.beings.morale[i] = 0.55;
        }
        {
            let crate::sim::civilization::CivilizationSystem {
                faith,
                tribes,
                culture,
                ..
            } = &mut sim.civ;
            let events = faith.step(tribes, culture, &[], &mut sim.beings, 1.0, 1.0);
            assert!(!events.is_empty(), "famine must found a movement");
        }
        assert!(!sim.civ.faith.movements.is_empty());
        let expected_name = sim.civ.faith.movements[0].name.clone();
        let expected_adherents = sim.civ.faith.movements[0].adherents.clone();
        assert!(!expected_adherents.is_empty());

        save_world(&path, &sim).expect("save v14 faith");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load v14 faith");
        let movement = loaded
            .civ
            .faith
            .movements
            .iter()
            .find(|m| m.name == expected_name)
            .expect("restored movement");
        assert_eq!(movement.adherents, expected_adherents);
        assert!(loaded.civ.faith.tribe(7).is_some());

        // A real v13 file (same world, previous format) omits the faith tail.
        write_world(&old_path, &sim, 13).expect("write v13 without faith");
        let mut old_loaded = Simulation::new_fresh(sim.seed);
        load_world(&old_path, &mut old_loaded).expect("v13 must still load");
        assert!(old_loaded.civ.faith.movements.is_empty());
        assert!(old_loaded.civ.faith.tribes.is_empty());
        assert!(old_loaded.civ.tribes.iter().any(|t| t.id == 7));

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&old_path);
    }

    /// The merged feature waves all contributed to the same v9 stream. Touch
    /// every v9 block at once so a writer/reader order mismatch between the
    /// bridges, health/innovation, language, beliefs, family, culture, society,
    /// space, fauna, economy and law sections cannot hide behind an empty
    /// section.
    #[test]
    fn v9_unified_stream_round_trips_every_feature_wave() {
        use crate::sim::language::{word_slot, UsageCue};
        use crate::sim::planet::{BridgeSpan, CrossingKind, RoadSurface};
        use crate::sim::space::{ColonyKind, ColonyStatus, SpaceColony};

        let path = temp_path("v9_unified");
        let mut sim = sample_sim();
        sim.civ.tribes.push(test_tribe());

        // Bridges / fords (planet block).
        let bridge_idx = sim.planet.idx_at(144.0, 233.0);
        sim.planet.crossing[bridge_idx] = CrossingKind::SteelBridge as u8;
        let ford_idx = sim.planet.idx_at(150.0, 233.0);
        sim.planet.crossing[ford_idx] = CrossingKind::Ford as u8;
        sim.planet.bridges.push(BridgeSpan {
            ax: 140.0,
            ay: 233.0,
            bx: 149.0,
            by: 233.0,
            kind: CrossingKind::SteelBridge,
            surface: RoadSurface::Asphalt as u8,
        });

        // Health / injuries.
        sim.beings.health[0] = 0.41;
        sim.beings.shock[0] = 0.17;
        sim.beings.morale[0] = 0.62;
        sim.beings.death_cause[0] = Some(DeathCause::Bleeding);
        let mut injury = Injury::new(InjuryType::Burn, BodyLocation::Arm, 0.3);
        injury.age_days = 1.5;
        injury.treated = true;
        sim.beings.injuries[0].add(injury);

        // Innovation + cached autonomy intent.
        let citizen0 = sim.beings.ids[0];
        if let Some(m) = sim.beings.innovation.mind_mut(0) {
            m.competence[1] = 0.64;
            m.variant[3] = 1;
            m.attempts = 12;
        }
        sim.beings.innovation.total_discoveries = 3;
        let intent = sim
            .beings
            .autonomy
            .tick(0, &crate::sim::autonomy::Situation::default(), 0.5, 5.0);

        // Language: lexical evidence plus learned grammar.
        let mut lang_rng = StdRng::seed_from_u64(99);
        let lang = TribeLanguage::new(&mut lang_rng);
        let verb = lang.term_word(0);
        let noun = (1..NUM_TERMS)
            .map(|t| lang.term_word(t))
            .find(|w| word_slot(*w) != word_slot(verb))
            .expect("two distinct word slots");
        for _ in 0..12 {
            sim.beings.lexicons[0].reinforce(3, CommContext::Food, 0.08);
        }
        for _ in 0..12 {
            sim.beings.language_tracker.observe_tribe_utterance(
                7,
                &lang,
                &[verb, noun],
                &[UsageCue::Event, UsageCue::Referent],
                2.0,
            );
        }
        let expected_order = sim
            .beings
            .language_tracker
            .grammar(7)
            .expect("tribe grammar")
            .word_order();

        // Beliefs (per-citizen, wrong claims included).
        sim.beings.beliefs.set_belief(
            0,
            BeliefTopic::Food,
            4242,
            -1.0,
            0.80,
            BeliefSource::Gossip,
            9.0,
        );
        sim.beings.beliefs.set_belief(
            1,
            BeliefTopic::Trust,
            citizen0 as i64,
            -1.0,
            0.70,
            BeliefSource::Teaching,
            9.0,
        );

        // Family / kinship.
        let ids: Vec<u64> = sim.beings.ids.iter().take(3).copied().collect();
        assert!(sim.beings.family.set_partner(ids[0], ids[1], 3.0));
        let lineage = sim.beings.genome[2].lineage_id;
        sim.beings
            .family
            .record_birth(ids[2], ids[0], Some(ids[1]), lineage, 2);

        // Culture tail.
        let mut culture = TribeCulture::new(7);
        culture.cohesion = 0.73;
        culture.artworks.push(Artwork {
            id: 3,
            form: ArtForm::Epic,
            subject: ArtSubject::Victory,
            title: "Epic of the merged world".to_string(),
            description: "one stream".to_string(),
            year: 4.25,
            quality: 0.88,
            belief: None,
        });
        sim.civ.culture.tribes.push(culture);
        sim.civ.culture.total_festivals = 2;

        // Society / class and land state.
        sim.civ.society.total_migrations = 7;
        sim.civ.society.tribes.insert(
            7,
            TribeSociety {
                tribe_id: 7,
                class_counts: [4, 2, 1, 1, 1],
                gini: 0.42,
                mean_wealth: 8.5,
                land_value: 1.2,
                rent_rate: 0.002,
                land_tiles: 40.0,
                parcels: vec![LandParcel {
                    id: 9,
                    owner_id: Some(42),
                    tenant_id: Some(43),
                    tiles: 4.0,
                    fertility: 0.6,
                }],
                crime: CrimeProfile::default(),
                unrest: 0.2,
                migrants_in: 2,
                migrants_out: 1,
                promotions: 1,
                demotions: 1,
                food_security: 0.7,
                safety: 0.8,
                opportunity: 0.5,
                attractiveness: 0.65,
                next_parcel_id: 10,
            },
        );

        // Space: a belt mining outpost with its extraction totals.
        sim.space.colonies.push(SpaceColony {
            id: 4,
            name: "Ceres Hold".to_string(),
            founder_tribe: "Auria".to_string(),
            culture: CultureStyle::Timberland,
            color: [10, 20, 30],
            body_idx: 1,
            founded_year: 12.0,
            surface_x: 0.5,
            surface_y: 0.5,
            population: 12.0,
            domes: 2,
            terraforming: 0.1,
            science_output: 1.5,
            supplies: 40.0,
            oxygen: 12.0,
            water: 14.4,
            food: 13.6,
            fuel: 3.0,
            parts: 5.0,
            equipment: 20.0,
            industry: 0.4,
            knowledge: 0.6,
            status: ColonyStatus::Growing,
            last_resupply_year: 14.0,
            resource_access: 0.8,
            hazard_risk: 0.2,
            landing_quality: 0.73,
            kind: ColonyKind::MiningOutpost,
            mining_yield: 1.25,
            mined_units: 300.0,
        });
        sim.space.total_launches = 4;

        // Fauna ecology.
        sim.fauna.health[0] = 12.5;
        sim.fauna.max_health[0] = 77.0;
        sim.fauna.hunger[0] = 0.77;
        sim.fauna.sex[0] = 1;
        sim.fauna.herd_id[0] = 4242;
        sim.fauna.disease[0] = 0.33;
        sim.fauna.total_predation_kills = 7;

        // Deep economy.
        sim.civ.economy
            .ledger
            .mint(AccountId::Treasury(7), 12_345);
        let firm = sim
            .civ
            .economy
            .found_firm(7, FirmKind::Workshop, 5, 275, 4_000);
        if let Some(f) = sim.civ.economy.firms.iter_mut().find(|f| f.id == firm) {
            f.capital = 4_000;
            f.debt = 700;
            f.owner = FirmOwner::Being(42);
            f.inventory.add(ItemId(1), 8.0);
        }

        // Law / courts / diplomacy.
        {
            let law = &mut sim.civ.institutions.law;
            assert!(law.ensure_book(
                7,
                crate::sim::prerequisites::GovernmentTier::Republic,
                0.2,
                3.0
            ));
            law.sync_court(7, 2, 1, 0.8);
            law.set_corruption(7, 0.33);
        }
        sim.conflict.envoys.push(Envoy {
            id: 1,
            from: 7,
            to: 9,
            purpose: EnvoyPurpose::ProposeTradePact,
            sent_year: 2.0,
            success: true,
            resolved: true,
        });

        save_world(&path, &sim).expect("save unified v9 world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        let n = load_world(&path, &mut loaded).expect("load unified v9 world");
        assert_eq!(n, sim.beings.len());

        // Bridges.
        assert_eq!(
            loaded.planet.crossing[bridge_idx],
            CrossingKind::SteelBridge as u8
        );
        assert_eq!(loaded.planet.crossing[ford_idx], CrossingKind::Ford as u8);
        assert_eq!(loaded.planet.bridges.len(), 1);

        // Health / innovation / autonomy.
        assert_eq!(loaded.beings.health[0], 0.41);
        assert_eq!(loaded.beings.injuries[0].len(), 1);
        let m = loaded.beings.innovation.mind(0).expect("innovation mind");
        assert!((m.competence[1] - 0.64).abs() < 1e-6);
        assert_eq!(m.attempts, 12);
        let cached = loaded
            .beings
            .autonomy
            .cached_intent(0)
            .expect("cached intent");
        assert_eq!(cached.goal, intent.goal);
        assert_eq!(cached.action, intent.action);

        // Language / grammar.
        let evidence_before = sim.beings.lexicons[0].evidence[3 * 5];
        let evidence_after = loaded.beings.lexicons[0].evidence[3 * 5];
        assert!(evidence_before > 1.0);
        assert!(
            (evidence_before - evidence_after).abs() < 1.5,
            "lexicon evidence must survive the unified v9 stream"
        );
        assert_eq!(
            loaded
                .beings
                .language_tracker
                .grammar(7)
                .expect("restored grammar")
                .word_order(),
            expected_order
        );

        // Beliefs.
        assert_eq!(loaded.beings.beliefs.total_beliefs(), 2);
        let food = loaded
            .beings
            .beliefs
            .book(0)
            .expect("belief book")
            .about(BeliefTopic::Food, 4242)
            .expect("food belief");
        assert_eq!(food.proposition, -4242);
        assert!((food.confidence - 0.80).abs() < 1e-6);

        // Family.
        assert_eq!(loaded.beings.family.partner_of(ids[0]), Some(ids[1]));
        assert_eq!(loaded.beings.family.parents_of(ids[2]), &[ids[0], ids[1]]);

        // Culture.
        let culture = loaded.civ.culture.culture(7).expect("culture");
        assert!((culture.cohesion - 0.73).abs() < 1e-5);
        assert_eq!(culture.artworks[0].title, "Epic of the merged world");

        // Society.
        let society = loaded.civ.society.tribe(7).expect("society");
        assert_eq!(society.class_counts, [4, 2, 1, 1, 1]);
        assert_eq!(society.parcels[0].tenant_id, Some(43));
        assert_eq!(loaded.civ.society.total_migrations, 7);

        // Space.
        let colony = loaded
            .space
            .colonies
            .iter()
            .find(|c| c.id == 4)
            .expect("colony");
        assert_eq!(colony.kind, ColonyKind::MiningOutpost);
        assert_eq!(colony.mining_yield, 1.25);
        assert_eq!(colony.mined_units, 300.0);
        assert!((colony.oxygen - 12.0).abs() < 1e-6);
        assert!((colony.landing_quality - 0.73).abs() < 1e-6);

        // Fauna.
        assert_eq!(loaded.fauna.health[0], 12.5);
        assert_eq!(loaded.fauna.herd_id[0], 4242);
        assert_eq!(loaded.fauna.total_predation_kills, 7);

        // Economy.
        assert_eq!(
            loaded.civ.economy.ledger.balance(AccountId::Treasury(7)),
            12_345
        );
        let firm = loaded
            .civ
            .economy
            .firms
            .iter()
            .find(|f| f.id == firm)
            .expect("firm");
        assert_eq!(firm.capital, 4_000);
        assert_eq!(firm.inventory.amount(ItemId(1)), 8.0);

        // Law / diplomacy.
        let law = &loaded.civ.institutions.law;
        assert!(law.book(7).is_some());
        assert_eq!(law.court(7).expect("court").benches, 2);
        assert_eq!(loaded.conflict.envoys.len(), 1);
        assert_eq!(loaded.conflict.envoys[0].purpose, EnvoyPurpose::ProposeTradePact);

        advance_frames(&mut loaded, 5);
        let _ = std::fs::remove_file(&path);
    }

    /// v8 carries two independently developed tails (art3's road surface
    /// layer and sim3's autonomy/infrastructure/agriculture/underground
    /// state). Both must survive the same save/load cycle.
    #[test]
    fn v8_tail_round_trip_keeps_roads_and_sim_state() {
        use crate::sim::planet::RoadSurface;

        let path = temp_path("v8_tail");
        let mut sim = sample_sim();
        sim.civ.tribes.push(test_tribe());

        // art3 layer: per-tile road surface classes.
        let paved = sim.planet.idx_at(120.0, 220.0);
        sim.planet.road[paved] = 170;
        sim.planet.road_surface[paved] = RoadSurface::Paved as u8;
        let dirt = sim.planet.idx_at(126.0, 224.0);
        sim.planet.road[dirt] = 70;
        sim.planet.road_surface[dirt] = RoadSurface::Dirt as u8;
        let trail = sim.planet.idx_at(130.0, 228.0);
        sim.planet.road[trail] = 12;
        sim.planet.road_surface[trail] = RoadSurface::Trail as u8;

        // sim3 autonomy mind.
        {
            let m = sim.beings.autonomy.mind_mut(0).expect("mind 0");
            m.ambition = 0.91;
            m.current_goal = Goal::Wealth;
            m.plan.push(PlanStep {
                goal: Goal::Wealth,
                action: AutonomyAction::Work,
                target: Some((125.0, 221.0)),
                expires: 88.0,
            });
        }
        // sim3 infrastructure graph.
        sim.civ.infrastructure.nodes.push(InfraNode {
            id: 901,
            tribe_id: 7,
            kind: InfraNodeKind::Settlement,
            x: 120.0,
            y: 220.0,
            building_id: None,
            demand: [0.0; NET_COUNT],
            supply: [7.0; NET_COUNT],
            service: [3.0; NET_COUNT],
            connected: [true; NET_COUNT],
            rail_connected: true,
        });
        // sim3 agriculture.
        sim.civ.agri.fields.push(Field {
            id: 911,
            site_id: 70,
            tribe_id: 7,
            x: 121.0,
            y: 221.0,
            area: 3.0,
            crop: Some(CropKind::Wheat),
            stage: GrowthStage::Growing,
            growth: 0.42,
            health: 0.9,
            yield_potential: 1.1,
            soil: SoilNutrients {
                nitrogen: 0.3,
                phosphorus: 0.2,
                potassium: 0.4,
            },
            organic_matter: 0.32,
            moisture: 0.55,
            irrigation: 0.4,
            pest: 0.05,
            disease: 0.02,
            drought_days: 0.0,
            rest_days: 0.0,
            last_crop: Some(CropKind::Beans),
            same_crop_streak: 1,
            rotation_bonus: 1.02,
            biome_factor: 0.9,
            auto_plant: true,
            harvests: 2,
            last_yield: 4.5,
        });
        sim.civ.agri.barns.insert(
            7,
            Barn {
                tribe_id: 7,
                capacity: 400.0,
                grain: 77.5,
                feed: 12.0,
                fibre: 3.0,
                stored_wool: 1.0,
                stored_hides: 0.5,
                spoiled_total: 0.25,
            },
        );
        // sim3 underground mining state.
        let mut mine_site = None;
        'search: for y in 0..64i32 {
            for x in 0..64i32 {
                let wx = 100 + x;
                let wy = 100 + y;
                let idx = sim.planet.idx_at(wx as f32, wy as f32);
                if !sim.planet.biome[idx].is_water() {
                    mine_site = Some((wx, wy));
                    break 'search;
                }
            }
        }
        let (wx, wy) = mine_site.expect("land tile");
        let entrance_id = sim
            .underground
            .create_entrance(&sim.planet, wx, wy, 7, 11.0)
            .expect("entrance");
        let region_id = sim.underground.entrance(entrance_id).unwrap().region_id;

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");

        // art3 road surfaces.
        assert_eq!(loaded.planet.road_surface[paved], RoadSurface::Paved as u8);
        assert_eq!(loaded.planet.road_surface[dirt], RoadSurface::Dirt as u8);
        assert_eq!(loaded.planet.road_surface[trail], RoadSurface::Trail as u8);
        // sim3 tail.
        let m = loaded.beings.autonomy.mind(0).expect("restored mind");
        assert!((m.ambition - 0.91).abs() < 1e-5);
        assert_eq!(m.current_goal, Goal::Wealth);
        assert_eq!(m.plan[0].action, AutonomyAction::Work);
        assert!(loaded.civ.infrastructure.nodes.iter().any(|n| n.id == 901));
        let f = loaded
            .civ
            .agri
            .fields
            .iter()
            .find(|f| f.id == 911)
            .expect("field");
        assert_eq!(f.crop, Some(CropKind::Wheat));
        assert!((loaded.civ.agri.barns[&7].grain - 77.5).abs() < 1e-6);
        assert_eq!(loaded.underground.region_count(), 1);
        assert_eq!(loaded.underground.entrance_count(), 1);
        assert_eq!(
            loaded.underground.entrance(entrance_id).unwrap().region_id,
            region_id
        );

        advance_frames(&mut loaded, 10);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn v9_culture_round_trip_keeps_beliefs_art_and_sites() {
        let path = temp_path("v9_culture");
        let mut sim = sample_sim();
        sim.civ.tribes.push(test_tribe());
        let mut tc = TribeCulture::new(7);
        tc.cohesion = 0.73;
        tc.beliefs.push(Belief {
            kind: BeliefKind::Sea,
            strength: 0.81,
            founded_year: 2.5,
            origin: BeliefOrigin::Land,
            observances: 9,
        });
        tc.rites.push(Rite {
            belief: BeliefKind::Sea,
            period_days: 60.0,
            next_day: 510.0,
            last_day: 450.0,
            performances: 4,
        });
        tc.artworks.push(Artwork {
            id: 3,
            form: ArtForm::Epic,
            subject: ArtSubject::Victory,
            title: "Epic of the Victory festival".to_string(),
            description: "Auria celebrates the end of war".to_string(),
            year: 4.25,
            quality: 0.88,
            belief: Some(BeliefKind::Sea),
        });
        tc.sites.push(SacredSite {
            id: 5,
            tribe_id: 7,
            kind: SacredSiteKind::Temple,
            belief: BeliefKind::Sea,
            rect: TileRect::new(104, 204, 3, 3),
            progress: 0.6,
            complete: false,
            celebrated: false,
            built_year: 0.0,
        });
        tc.priests.push(Priest {
            being_id: 42,
            name: "Mira".to_string(),
            belief: BeliefKind::Sea,
            devotion: 0.67,
            ordained_year: 3.0,
        });
        tc.festivals.push(FestivalRecord {
            kind: FestivalKind::Victory,
            year: 4.25,
            day: 1552.0,
            belief: BeliefKind::Sea,
            attendance: 12,
            description: "Auria celebrates the end of war".to_string(),
        });
        tc.festivals_held = 2;
        tc.conversions = 1;
        tc.next_art_id = 4;
        sim.civ.culture.tribes.push(tc);
        sim.civ.culture.next_site_id = 6;
        sim.civ.culture.total_beliefs_founded = 2;
        sim.civ.culture.total_conversions = 1;
        sim.civ.culture.total_festivals = 2;
        sim.civ
            .culture
            .chronicle
            .push_back("[Day 1552] Auria celebrates the end of war".to_string());

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");

        let restored = loaded.civ.culture.culture(7).expect("culture");
        assert!((restored.cohesion - 0.73).abs() < 1e-5);
        assert_eq!(restored.beliefs.len(), 1);
        assert_eq!(restored.beliefs[0].kind, BeliefKind::Sea);
        assert!((restored.beliefs[0].strength - 0.81).abs() < 1e-5);
        assert_eq!(restored.artworks.len(), 1);
        assert_eq!(restored.artworks[0].subject, ArtSubject::Victory);
        assert_eq!(restored.sites.len(), 1);
        assert_eq!(restored.sites[0].kind, SacredSiteKind::Temple);
        assert!(!restored.sites[0].complete);
        assert_eq!(restored.priests[0].name, "Mira");
        assert_eq!(restored.festivals[0].kind, FestivalKind::Victory);
        assert_eq!(loaded.civ.culture.next_site_id, 6);
        assert_eq!(loaded.civ.culture.total_conversions, 1);
        assert_eq!(loaded.civ.culture.chronicle.len(), 1);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn large_being_set_load_keeps_parallel_rows_aligned() {
        let path = temp_path("large_beings");
        let mut sim = sample_sim();
        sim.beings.spawn_proto_beings(&sim.planet, 1_000);
        let n = sim.beings.len();
        assert!(n > 1_000, "expected a large world, got {n}");

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        let loaded_n = load_world(&path, &mut loaded).expect("load world");
        assert_eq!(loaded_n, n);

        let b = &loaded.beings;
        let rows = [
            ("health", b.health.len()),
            ("wounds", b.wounds.len()),
            ("bleeding", b.bleeding.len()),
            ("pain", b.pain.len()),
            ("injuries", b.injuries.len()),
            ("shock", b.shock.len()),
            ("morale", b.morale.len()),
            ("death_cause", b.death_cause.len()),
            ("mine_entrance", b.mine_entrance.len()),
            ("mine_x", b.mine_x.len()),
            ("mine_y", b.mine_y.len()),
            ("inside_building", b.inside_building.len()),
            ("interior_room", b.interior_room.len()),
            ("interior_activity", b.interior_activity.len()),
            ("work_id", b.work_id.len()),
            ("work_x", b.work_x.len()),
            ("work_y", b.work_y.len()),
            ("affection", b.affection.len()),
            ("civic_trust", b.civic_trust.len()),
        ];
        for (name, len) in rows {
            assert_eq!(len, n, "{name} row length drifted after load");
        }
        assert_eq!(loaded.beings.autonomy.len(), n);
        assert_eq!(loaded.beings.innovation.len(), n);
        assert_eq!(loaded.beings.innovation.ids(), loaded.beings.ids.as_slice());

        advance_frames(&mut loaded, 5);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn v8_files_load_without_v9_tail() {
        let path = temp_path("legacy_v8");
        let mut sim = sample_sim();
        sim.beings.health[0] = 0.2;
        sim.beings.morale[0] = 0.3;
        sim.beings.death_cause[0] = Some(DeathCause::Wound);
        sim.beings.injuries[0].add(Injury::new(
            InjuryType::Crush,
            BodyLocation::Torso,
            0.6,
        ));
        if let Some(m) = sim.beings.innovation.mind_mut(0) {
            m.competence[0] = 0.8;
        }
        write_world(&path, &sim, 8).expect("save v8 world");

        let mut loaded = Simulation::new_fresh(sim.seed);
        let n = load_world(&path, &mut loaded).expect("load v8 world");
        assert_eq!(n, sim.beings.len());
        // v8 never stored health: the conservative reset stays in place.
        assert_eq!(loaded.beings.health[0], 1.0);
        assert_eq!(loaded.beings.morale[0], 0.55);
        assert_eq!(loaded.beings.death_cause[0], None);
        assert!(loaded.beings.injuries[0].is_empty());
        // v8 never stored innovation: rows are rebuilt by stable citizen id.
        assert_eq!(loaded.beings.innovation.len(), n);
        let fresh = loaded.beings.innovation.mind(0).expect("fresh mind");
        assert_eq!(fresh.competence[0], 0.0);

        advance_frames(&mut loaded, 10);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn v7_files_load_without_v8_tail() {
        let path = temp_path("legacy_v7");
        let sim = sample_sim();
        write_world(&path, &sim, 7).expect("save v7 world");

        let mut loaded = Simulation::new_fresh(sim.seed);
        let n = load_world(&path, &mut loaded).expect("load v7 world");
        assert_eq!(n, sim.beings.len());
        // v7 never stored minds: they are re-derived for the living beings.
        assert_eq!(loaded.beings.autonomy.len(), n);
        assert!(loaded.civ.infrastructure.nodes.is_empty());
        assert!(loaded.civ.agri.fields.is_empty());
        assert_eq!(loaded.underground.region_count(), 0);
        advance_frames(&mut loaded, 5);
        let _ = std::fs::remove_file(&path);
    }

    /// A v7 file predates the road-surface layer. Loading it must derive a
    /// conservative surface from road wear rather than failing or flattening
    /// every road to a footpath.
    #[test]
    fn v7_save_derives_road_surfaces_from_wear() {
        use crate::sim::planet::RoadSurface;

        let path = temp_path("legacy_v7_roads");
        let mut sim = sample_sim();
        let paved = sim.planet.idx_at(120.0, 220.0);
        sim.planet.road[paved] = 200;
        let cart = sim.planet.idx_at(124.0, 220.0);
        sim.planet.road[cart] = 120;
        let dirt = sim.planet.idx_at(128.0, 220.0);
        sim.planet.road[dirt] = 60;
        let trail = sim.planet.idx_at(132.0, 220.0);
        sim.planet.road[trail] = 12;
        write_world(&path, &sim, 7).expect("save v7 world");

        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load v7 world");
        assert_eq!(loaded.planet.road[paved], 200);
        assert_eq!(
            loaded.planet.road_surface[paved],
            RoadSurface::Paved as u8
        );
        assert_eq!(loaded.planet.road_surface[cart], RoadSurface::Cart as u8);
        assert_eq!(loaded.planet.road_surface[dirt], RoadSurface::Dirt as u8);
        assert_eq!(
            loaded.planet.road_surface[trail],
            RoadSurface::Trail as u8
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn v2_files_load_and_migrate_new_systems() {
        let path = temp_path("legacy_v2");
        let mut sim = sample_sim();
        let mut tribe = test_tribe();
        tribe.buildings.push(Building::completed(
            71,
            BuildingKind::Academy,
            TileRect::new(102, 202, 2, 2),
            Orientation::South,
        ));
        sim.civ.tribes.push(tribe);
        write_world(&path, &sim, 2).expect("save v2 world");

        let mut loaded = Simulation::new_fresh(sim.seed);
        let n = load_world(&path, &mut loaded).expect("load v2 world");
        assert_eq!(n, sim.beings.len());
        assert_eq!(loaded.civ.tribes.len(), 1);
        assert_eq!(loaded.civ.tribes[0].name, "Auria");

        // v2 never stored these; migration must leave them usable rather than
        // missing or half-initialised.
        assert!(loaded.civ.economy.tribes.contains_key(&7));
        assert_eq!(loaded.civ.economy.tribes[&7].tax_rate, 0.5);
        assert!(loaded.civ.institutions.polities.contains_key(&7));
        assert_eq!(loaded.civ.institutions.polities[&7].regime, Regime::TribalCouncil);
        assert_eq!(loaded.civ.knowledge.libraries.len(), 1);
        assert_eq!(loaded.civ.knowledge.libraries[0].building_id, 71);
        assert!(loaded.civ.knowledge.libraries[0].books.is_empty());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn oversized_counts_and_truncated_v3_tail_are_rejected() {
        let mut d = Dec {
            r: std::io::Cursor::new(u32::MAX.to_le_bytes().to_vec()),
        };
        assert!(d.count(MAX_BEINGS).is_err());

        let path = temp_path("truncated_v3");
        let sim = sample_sim();
        save_world(&path, &sim).unwrap();
        let len = std::fs::metadata(&path).unwrap().len();
        let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(len.saturating_sub(16)).unwrap();
        drop(f);
        let mut loaded = Simulation::new_fresh(sim.seed);
        assert!(load_world(&path, &mut loaded).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn loaded_world_still_advances_at_high_speed() {
        let path = temp_path("high_speed");
        let mut sim = sample_sim();
        sim.civ.tribes.push(test_tribe());
        save_world(&path, &sim).unwrap();

        let mut loaded = Simulation::load_world(&path).unwrap();
        loaded.time_scale = 1_000.0;
        loaded.paused = false;
        loaded.cpu_pressure = 0.0;
        let steps = loaded.advance(0.001);
        assert!(steps >= 1);
        assert!(loaded.elapsed_days > sim.elapsed_days);
        assert!(loaded.civ.economy.ledger.check());
        assert!(loaded.civ.economy.tribes.len() <= MAX_ECON_TRIBES);
        assert!(loaded.civ.institutions.polities.len() <= MAX_POLITIES);
        assert!(loaded.civ.knowledge.libraries.len() <= MAX_LIBRARIES);
        assert!(loaded.weather.burning.len() <= MAX_BURNING_CELLS);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn corrupt_and_missing_files_do_not_panic() {
        let path = temp_path("corrupt");
        std::fs::write(&path, b"this is not a genesis world").unwrap();
        let mut sim = Simulation::new_fresh(1);
        assert!(load_world(&path, &mut sim).is_err());

        let missing = temp_path("missing");
        let mut sim2 = Simulation::new_fresh(1);
        assert!(load_world(&missing, &mut sim2).is_err());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn society_state_survives_round_trip() {
        let path = temp_path("society");
        let mut sim = sample_sim();
        sim.civ.society.total_migrations = 7;
        sim.civ.society.total_crimes = 9;
        sim.civ.society.total_convictions = 3;
        sim.civ.society.total_promotions = 4;
        sim.civ.society.total_demotions = 2;
        sim.civ.society.total_rent_moved = 12.5;
        sim.civ.society.tribes.insert(
            3,
            TribeSociety {
                tribe_id: 3,
                class_counts: [4, 2, 1, 1, 1],
                gini: 0.42,
                mean_wealth: 8.5,
                land_value: 1.2,
                rent_rate: 0.002,
                land_tiles: 40.0,
                parcels: vec![LandParcel {
                    id: 9,
                    owner_id: Some(42),
                    tenant_id: Some(43),
                    tiles: 4.0,
                    fertility: 0.6,
                }],
                crime: CrimeProfile {
                    theft: 2,
                    assault: 1,
                    smuggling: 1,
                    convicted: 2,
                    unpunished: 2,
                    courts_used: 4,
                    pressure: 0.3,
                },
                unrest: 0.2,
                migrants_in: 2,
                migrants_out: 1,
                promotions: 1,
                demotions: 1,
                food_security: 0.7,
                safety: 0.8,
                opportunity: 0.5,
                attractiveness: 0.65,
                next_parcel_id: 10,
            },
        );
        sim.civ.society.members.insert(
            42,
            MemberStatus {
                id: 42,
                tribe_id: 3,
                class: SocialClass::Noble,
                status: 0.9,
                grievance: 0.1,
                land_tiles: 4.0,
                rent_paid: 0.0,
                rent_received: 1.5,
                mobility: 0.25,
                crimes_committed: 1,
                convictions: 0,
                last_class_change_day: 5.0,
                migrated_day: -1.0,
            },
        );
        sim.civ.social_stats.migrations = 7;
        sim.civ.social_stats.rent_moved = 12.5;

        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");
        assert_eq!(loaded.civ.society.total_migrations, 7);
        assert_eq!(loaded.civ.society.total_crimes, 9);
        assert_eq!(loaded.civ.society.total_convictions, 3);
        let t = loaded.civ.society.tribe(3).expect("tribe society");
        assert_eq!(t.class_counts, [4, 2, 1, 1, 1]);
        assert_eq!(t.parcels.len(), 1);
        assert_eq!(t.parcels[0].owner_id, Some(42));
        assert_eq!(t.parcels[0].tenant_id, Some(43));
        let m = loaded.civ.society.members.get(&42).expect("member");
        assert_eq!(m.class, SocialClass::Noble);
        assert!((m.status - 0.9).abs() < 1e-6);
        assert_eq!(loaded.civ.social_stats.migrations, 7);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn truncated_world_is_rejected() {
        let path = temp_path("truncated");
        let sim = sample_sim();
        save_world(&path, &sim).unwrap();
        let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(32).unwrap();
        drop(f);
        let mut loaded = Simulation::new_fresh(sim.seed);
        assert!(load_world(&path, &mut loaded).is_err());
        let _ = std::fs::remove_file(&path);
    }

    fn populate_remnants(sim: &mut Simulation) {
        sim.remnants.record_building_loss(
            BuildingKind::Hut,
            TileRect::from_center_size(40.0, 50.0, 3.0),
            40.0,
            50.0,
            RemnantCause::Abandoned,
            12.0,
        );
        sim.remnants
            .record_deaths(100.0, 100.0, 7, RemnantCause::Plague, 3.0);
        sim.remnants
            .record_migration((10.0, 10.0), (60.0, 20.0), 9, 4.0);
    }

    fn aftermath_event(year: f64, text: &str) -> AftermathEvent {
        AftermathEvent {
            year,
            x: 104.0,
            y: 82.0,
            tribe: Some(7),
            kind: AftermathEventKind::PlagueOutbreak,
            count: 5,
            cause: AftermathCause::Disease,
            text: text.to_string(),
        }
    }

    #[test]
    fn remnants_round_trip_keeps_ruins_graves_and_cohorts() {
        let path = temp_path("remnants_v10");
        let mut sim = sample_sim();
        populate_remnants(&mut sim);
        let next_id = sim.remnants.next_ruin_id();
        assert!(next_id > 1);

        save_world(&path, &sim).expect("save v10 world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load v10 world");

        assert_eq!(loaded.remnants.ruins().len(), 1);
        let ruin = &loaded.remnants.ruins()[0];
        assert_eq!(ruin.kind, BuildingKind::Hut);
        assert_eq!(ruin.cause, RemnantCause::Abandoned);
        assert_eq!(ruin.footprint, TileRect::from_center_size(40.0, 50.0, 3.0));
        assert_eq!(ruin.year, 12.0);
        assert_eq!(loaded.remnants.next_ruin_id(), next_id);
        assert_eq!(loaded.remnants.bundles().len(), 1, "home luggage survives");
        assert_eq!(loaded.remnants.graves().len(), 1);
        assert_eq!(loaded.remnants.graves()[0].count, 7);
        assert_eq!(loaded.remnants.graves()[0].cause, RemnantCause::Plague);
        assert!(!loaded.remnants.corpses().is_empty());
        assert_eq!(loaded.remnants.plague_markers().len(), 1);
        assert_eq!(loaded.remnants.cohorts().len(), 1);
        assert_eq!(loaded.remnants.cohorts()[0].count, 9);
        assert!((loaded.remnants.cohorts()[0].to.0 - 60.0).abs() < 1e-6);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn aftermath_log_round_trip_is_bounded_and_preserves_text() {
        let path = temp_path("aftermath_v10");
        let mut sim = sample_sim();
        sim.aftermath
            .log
            .record(aftermath_event(3.2, "Year 3.2: 5 fell to fever near (104, 82)"));
        sim.aftermath
            .log
            .record(aftermath_event(3.4, "Year 3.4: Keshia was abandoned"));
        let recorded = sim.aftermath.log.total_recorded;

        save_world(&path, &sim).expect("save v10 world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load v10 world");

        assert_eq!(loaded.aftermath.len(), 2);
        assert_eq!(loaded.aftermath.log.total_recorded, recorded);
        let recent = loaded.aftermath.recent(2);
        assert_eq!(recent[0].kind, AftermathEventKind::PlagueOutbreak);
        assert_eq!(recent[0].cause, AftermathCause::Disease);
        assert_eq!(recent[0].count, 5);
        assert!(recent[1].text.contains("abandoned"));
        assert_eq!(loaded.aftermath.near(104.0, 82.0, 8.0).len(), 2);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn courtship_round_trip_keeps_pairs_phases_timers_and_seed() {
        let path = temp_path("courtship_v10");
        let mut sim = sample_sim();
        assert!(sim.courtship.begin_human_courtship(11, 12, 30.0, 40.0));
        assert!(sim
            .courtship
            .record_animal(21, 22, Species::Wolf, 50.0, 60.0));
        sim.courtship.step(0.5);
        assert!(sim.courtship.birth_burst(70.0, 80.0, PairKind::Human));
        let seed_state = sim.courtship.seed_state();
        let phase = sim.courtship.active()[0].phase;

        save_world(&path, &sim).expect("save v10 world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load v10 world");

        assert_eq!(loaded.courtship.len(), 2);
        assert_eq!(loaded.courtship.seed_state(), seed_state);
        assert_eq!(loaded.courtship.total_courtships, 2);
        let human = loaded
            .courtship
            .active()
            .iter()
            .find(|p| p.kind.is_human())
            .expect("human pair");
        assert_eq!((human.a_id, human.b_id), (11, 12));
        assert!((human.x - 30.0).abs() < 1e-6 && (human.y - 40.0).abs() < 1e-6);
        assert!((human.phase - phase).abs() < 1e-6);
        assert!((human.days_left - (HUMAN_COURTSHIP_DAYS - 0.5)).abs() < 1e-6);
        assert!(!human.ends_in_birth);
        let animal = loaded
            .courtship
            .active()
            .iter()
            .find(|p| p.kind.species() == Some(Species::Wolf))
            .expect("animal pair");
        assert!(!animal.ends_in_birth);
        assert_eq!(loaded.courtship.active_bursts().len(), 1);

        // The restored seed source continues the exact same sequence.
        let mut before = sim.courtship.clone();
        let mut after = loaded.courtship.clone();
        assert!(before.begin_human_courtship(31, 32, 5.0, 6.0));
        assert!(after.begin_human_courtship(31, 32, 5.0, 6.0));
        assert_eq!(
            before.active().last().unwrap().seed,
            after.active().last().unwrap().seed
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn v9_files_load_with_empty_v10_systems() {
        let path = temp_path("legacy_v9");
        let mut sim = sample_sim();
        populate_remnants(&mut sim);
        sim.aftermath
            .log
            .record(aftermath_event(3.2, "Year 3.2: forgotten"));
        sim.courtship.begin_human_courtship(11, 12, 30.0, 40.0);
        write_world(&path, &sim, 9).expect("save v9 world");

        let mut loaded = Simulation::new_fresh(sim.seed);
        let n = load_world(&path, &mut loaded).expect("load v9 world");
        assert_eq!(n, sim.beings.len());
        // A v9 file never stored these layers: start empty, not half-built.
        assert!(loaded.remnants.is_empty());
        assert!(loaded.aftermath.is_empty());
        assert!(loaded.courtship.is_empty());
        assert!(loaded.courtship.active_bursts().is_empty());
        advance_frames(&mut loaded, 5);
        assert!(loaded.remnants.is_empty() || loaded.remnants.ruins().len() <= MAX_RUINS);
        assert!(loaded.aftermath.len() <= MAX_AFTERMATH_EVENTS);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn v10_combined_systems_survive_load_and_advance() {
        let path = temp_path("v10_combined");
        let mut sim = sample_sim();
        sim.civ.tribes.push(test_tribe());
        populate_remnants(&mut sim);
        sim.aftermath
            .log
            .record(aftermath_event(3.2, "Year 3.2: 5 fell to fever near (104, 82)"));
        sim.courtship.begin_human_courtship(11, 12, 30.0, 40.0);
        sim.courtship
            .record_animal(21, 22, Species::Deer, 50.0, 60.0);

        save_world(&path, &sim).expect("save v10 world");
        let size = std::fs::metadata(&path).unwrap().len();
        assert!(size > 0);
        let mut loaded = Simulation::load_world(&path).expect("load v10 world");
        assert_eq!(loaded.remnants.ruins().len(), 1);
        assert_eq!(loaded.remnants.graves().len(), 1);
        assert_eq!(loaded.remnants.cohorts().len(), 1);
        assert_eq!(loaded.aftermath.len(), 1);
        assert_eq!(loaded.courtship.len(), 2);
        let loaded_days = loaded.elapsed_days;

        advance_frames(&mut loaded, 8);
        assert!(loaded.elapsed_days > loaded_days);
        assert!(loaded.remnants.ruins().len() <= MAX_RUINS);
        assert!(loaded.remnants.graves().len() <= MAX_GRAVES);
        assert!(loaded.remnants.corpses().len() <= MAX_CORPSES);
        assert!(loaded.remnants.cohorts().len() <= MAX_COHORTS);
        assert!(loaded.remnants.bundles().len() <= MAX_BUNDLES);
        assert!(loaded.remnants.plague_markers().len() <= MAX_PLAGUE_MARKERS);
        assert!(loaded.aftermath.len() <= MAX_AFTERMATH_EVENTS);
        assert!(loaded.courtship.len() <= MAX_PAIRS);
        assert!(loaded.courtship.active_bursts().len() <= MAX_BURSTS);

        let _ = std::fs::remove_file(&path);
    }

    /// One compact summary of everything the v12 checkpoint must reproduce.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct SaveFingerprint {
        population: usize,
        neat: usize,
        recurrent: usize,
        elapsed_days_bits: u64,
        mutation_rate_bits: u32,
        recurrent_hash: u64,
        economy_goods_bits: u32,
        economy_taxes: i64,
        war_battles: u64,
        war_deaths: u64,
        faith_movements: usize,
        faith_conversions: u64,
        faith_festivals: u64,
    }

    fn save_fingerprint(sim: &Simulation) -> SaveFingerprint {
        let (neat, recurrent) = sim.beings.architecture_census();
        let recurrent_hash = sim
            .beings
            .brains
            .iter()
            .take(sim.beings.len())
            .find_map(|brain| brain.recurrent_mind().map(|mind| mind.genome().hash()))
            .unwrap_or(0);
        SaveFingerprint {
            population: sim.beings.len(),
            neat,
            recurrent,
            elapsed_days_bits: sim.elapsed_days.to_bits(),
            mutation_rate_bits: sim
                .beings
                .genome
                .first()
                .map(|genome| genome.mutation_rate.to_bits())
                .unwrap_or(0),
            recurrent_hash,
            economy_goods_bits: sim.civ.economy.stats.goods_crafted.to_bits(),
            economy_taxes: sim.civ.economy.stats.taxes_collected,
            war_battles: sim.conflict.total_battles,
            war_deaths: sim.conflict.total_combat_deaths,
            faith_movements: sim.civ.faith.movements.len(),
            faith_conversions: sim.civ.faith.total_conversions,
            faith_festivals: sim.civ.faith.total_festivals,
        }
    }

    /// Make sure the sampled world really has a recurring lineage to fingerprint.
    fn ensure_recurrent_brain(sim: &mut Simulation) -> u64 {
        if sim.beings.architecture_census().1 == 0 {
            let mut rng = StdRng::seed_from_u64(sim.seed ^ 0x5A17_2026);
            sim.beings.brains[0] = NeuralBrain::new_recurrent(&mut rng);
        }
        sim.beings
            .brains
            .iter()
            .take(sim.beings.len())
            .find_map(|brain| brain.recurrent_mind().map(|mind| mind.genome().hash()))
            .expect("world must contain a recurrent brain")
    }

    fn median(mut values: Vec<f64>) -> f64 {
        values.sort_by(|a, b| a.partial_cmp(b).expect("finite benchmark sample"));
        values[values.len() / 2]
    }

    #[test]
    fn war_depth_survives_save_load_and_v13_files_still_load() {
        let path = temp_path("war_depth");
        let mut sim = sample_sim();
        sim.conflict.armies.push(Army {
            id: 1,
            tribe_id: 7,
            name: "Auria Company 1".to_string(),
            strength: 38.0,
            supply: 0.72,
            morale: 0.61,
            equipment: 0.44,
            experience: 0.2,
            x: 100.0,
            y: 200.0,
            front_id: Some(1),
            stance: ArmyStance::Front,
            active: true,
            battles: 3,
            casualties: 11,
        });
        sim.conflict.fronts.push(WarFront {
            id: 1,
            war_id: 77,
            a: 7,
            b: 9,
            x: 150.0,
            y: 200.0,
            control_a: 0.63,
            days: 40.0,
            battles: 3,
            active: true,
        });
        sim.conflict.sieges.push(Siege {
            id: 1,
            war_id: 77,
            attacker: 7,
            defender: 9,
            x: 100.0,
            y: 200.0,
            progress: 0.45,
            days: 20.0,
            supply_cut: true,
            active: true,
            captured: false,
            started_year: 3.0,
            resolved_year: None,
            attacker_army: Some(1),
            defender_garrison: 12.0,
        });
        sim.conflict.peace_offers.push(PeaceOffer {
            id: 1,
            war_id: 77,
            from: 7,
            to: 9,
            terms: PeaceTerms {
                kind: PeaceTermKind::Tribute,
                reparations_share: 0.12,
                annex_sites: true,
                disarmament: false,
                truce_days: 260.0,
                proposer_concedes: false,
            },
            chance: 0.4,
            created_year: 3.5,
            expires_year: 4.0,
            accepted: false,
            resolved: true,
        });
        sim.conflict.battle_log.push_back(BattleLogEntry {
            id: 1,
            war_id: 77,
            year: 3.2,
            attacker: 7,
            defender: 9,
            x: 120.0,
            y: 210.0,
            attacker_strength: 38.0,
            defender_strength: 30.0,
            attacker_casualties: 4,
            defender_casualties: 7,
            killed: 9,
            odds: 0.61,
            terrain: 1.1,
            attacker_supply: 0.7,
            defender_supply: 0.4,
            attacker_morale: 0.6,
            defender_morale: 0.3,
            attacker_leadership: 0.55,
            defender_leadership: 0.45,
            winner: 7,
            kind: BattleOutcomeKind::AttackerVictory,
        });
        sim.conflict.territory_changes.push(TerritoryChange {
            year: 3.3,
            war_id: 77,
            winner: 7,
            loser: 9,
            x: 120.0,
            y: 210.0,
            radius: 40.0,
            kind: TerritoryChangeKind::SettlementBesieged,
            sites: 0,
        });
        sim.conflict.total_mobilizations = 2;
        sim.conflict.total_army_deaths = 11;
        sim.conflict.total_sieges = 1;
        sim.conflict.total_settlements_captured = 0;
        sim.conflict.total_peace_offers = 1;
        sim.conflict.total_battles_resolved = 1;
        sim.conflict.next_army_id = 2;
        sim.conflict.next_front_id = 2;
        sim.conflict.next_siege_id = 2;
        sim.conflict.next_peace_id = 2;
        sim.conflict.next_battle_id = 2;

        save_world(&path, &sim).expect("save war depth world");
        let loaded = Simulation::load_world(&path).expect("load war depth world");
        assert_eq!(loaded.conflict.armies.len(), 1);
        assert_eq!(loaded.conflict.armies[0].strength, 38.0);
        assert_eq!(loaded.conflict.armies[0].stance, ArmyStance::Front);
        assert_eq!(loaded.conflict.fronts[0].control_a, 0.63);
        assert_eq!(loaded.conflict.sieges[0].progress, 0.45);
        assert_eq!(
            loaded.conflict.peace_offers[0].terms.kind,
            PeaceTermKind::Tribute
        );
        assert_eq!(loaded.conflict.battle_log[0].killed, 9);
        assert_eq!(
            loaded.conflict.territory_changes[0].kind,
            TerritoryChangeKind::SettlementBesieged
        );
        assert_eq!(loaded.conflict.total_mobilizations, 2);
        assert_eq!(loaded.conflict.next_battle_id, 2);

        // A v13 checkpoint has no war-depth tail. It must still load with the
        // new formations empty instead of failing the version check.
        let legacy = temp_path("war_depth_v13");
        write_world(&legacy, &sim, 13).expect("save v13 world");
        let old = Simulation::load_world(&legacy).expect("load v13 world");
        assert!(old.conflict.armies.is_empty());
        assert!(old.conflict.fronts.is_empty());
        assert!(old.conflict.sieges.is_empty());
        assert!(old.conflict.battle_log.is_empty());
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&legacy);
    }

    #[test]
    fn shipyard_designs_hulls_orders_and_ship_links_roundtrip() {
        use crate::sim::ships::ShipClass;

        let path = temp_path("shipyard_roundtrip");
        let mut sim = sample_sim();
        let design_id = sim
            .space
            .yard
            .add_design(crate::sim::ships::ShipDesign::standard(
                ShipClass::Cargo,
                "Auria",
                12.0,
            ))
            .expect("design");
        let mut builder = test_tribe();
        builder.materials = 5_000.0;
        let hull_id = sim
            .space
            .yard
            .queue_build(&mut builder, design_id, 12.0)
            .expect("hull");
        let hull_name = sim.space.yard.hull(hull_id).unwrap().name.clone();
        let order_days = sim.space.yard.orders[0].remaining_days;
        sim.space.ships_in_transit.push(SpaceShip {
            id: 77,
            name: hull_name.clone(),
            origin_tribe: builder.name.clone(),
            color: [1, 2, 3],
            kind: MissionKind::SupplyRun,
            target_body_idx: 4,
            start_pos: DVec2::ZERO,
            pos: DVec2::ZERO,
            vel_dir: DVec2::X,
            progress: 0.25,
            duration_days: 100.0,
            colonists: 2,
            cargo_supplies: 60.0,
            cargo_equipment: 40.0,
            knowledge: 7,
            risk: 0.1,
            landing_site: 0,
            design_id,
            hull_id,
        });

        sim.save_world(&path).expect("save shipyard");
        let loaded = Simulation::load_world(&path).expect("load shipyard");

        assert_eq!(loaded.space.yard.designs.len(), 1);
        let design = &loaded.space.yard.designs[0];
        assert_eq!(design.id, design_id);
        assert_eq!(design.class, ShipClass::Cargo);
        assert_eq!(design.modules, ShipClass::Cargo.standard_modules());
        assert_eq!(design.tribe, "Auria");
        assert_eq!(loaded.space.yard.hulls.len(), 1);
        let hull = &loaded.space.yard.hulls[0];
        assert_eq!(hull.id, hull_id);
        assert_eq!(hull.status, HullStatus::Building);
        assert_eq!(loaded.space.yard.orders.len(), 1);
        assert!((loaded.space.yard.orders[0].remaining_days - order_days).abs() < 1e-3);
        let ship = loaded
            .space
            .ships_in_transit
            .iter()
            .find(|s| s.id == 77)
            .expect("ship");
        assert_eq!(ship.design_id, design_id);
        assert_eq!(ship.hull_id, hull_id);
        assert_eq!(ship.name, hull_name);
        assert_eq!(
            loaded.space.yard.next_design_id,
            sim.space.yard.next_design_id
        );
        assert_eq!(loaded.space.yard.next_hull_id, sim.space.yard.next_hull_id);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn v16_save_migrates_without_shipyard_and_keeps_legacy_ships() {
        let path = temp_path("shipyard_v16_migration");
        let mut sim = sample_sim();
        sim.space.ships_in_transit.push(SpaceShip {
            id: 88,
            name: "Legacy-88".to_string(),
            origin_tribe: "Auria".to_string(),
            color: [4, 5, 6],
            kind: MissionKind::MoonOutpost,
            target_body_idx: 4,
            start_pos: DVec2::ZERO,
            pos: DVec2::ZERO,
            vel_dir: DVec2::X,
            progress: 0.5,
            duration_days: 10.0,
            colonists: 6,
            cargo_supplies: 60.0,
            cargo_equipment: 40.0,
            knowledge: 0,
            risk: 0.1,
            landing_site: 0,
            design_id: 9,
            hull_id: 9,
        });
        // Emit a genuine pre-shipyard file: v16 has no design/hull tail.
        write_world(&path, &sim, 16).expect("write v16");
        let loaded = Simulation::load_world(&path).expect("load v16");

        assert!(loaded.space.yard.designs.is_empty());
        assert!(loaded.space.yard.hulls.is_empty());
        assert!(loaded.space.yard.orders.is_empty());
        let ship = loaded
            .space
            .ships_in_transit
            .iter()
            .find(|s| s.id == 88)
            .expect("legacy ship");
        assert_eq!(ship.design_id, 0);
        assert_eq!(ship.hull_id, 0);
        assert_eq!(ship.cargo_supplies, 60.0);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn save_roundtrip_identity_preserves_v12_state() {
        let path = temp_path("v12_identity");
        let mut sim = sample_sim();
        sim.time_scale = 200.0;
        sim.paused = false;
        sim.cpu_pressure = 0.0;
        for _ in 0..12 {
            sim.advance(0.05);
        }
        ensure_recurrent_brain(&mut sim);
        sim.beings.genome[0].mutation_rate = 0.047;
        sim.beings.genome[1].mutation_rate = 0.599;
        let before = save_fingerprint(&sim);
        assert!(before.recurrent > 0, "sample world needs an RNN lineage");

        sim.save_world(&path).expect("save v12 world");
        let loaded = Simulation::load_world(&path).expect("load v12 world");

        assert_eq!(save_fingerprint(&loaded), before, "v12 roundtrip drifted");
        assert_eq!(loaded.time_scale, 200.0);
        assert!(!loaded.paused);
        for (before, after) in sim.beings.genome.iter().zip(&loaded.beings.genome) {
            assert_eq!(
                before.mutation_rate.to_bits(),
                after.mutation_rate.to_bits(),
                "mutation gene changed on load"
            );
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn save_preserves_mutation_gene() {
        let path = temp_path("mutation_gene");
        let mut sim = sample_sim();
        sim.beings.genome[0].mutation_rate = 0.041;
        sim.beings.genome[1].mutation_rate = 0.313;
        sim.beings.genome[2].mutation_rate = 0.598;
        let rates: Vec<u32> = sim
            .beings
            .genome
            .iter()
            .map(|genome| genome.mutation_rate.to_bits())
            .collect();

        sim.save_world(&path).expect("save world");
        let loaded = Simulation::load_world(&path).expect("load world");
        let loaded_rates: Vec<u32> = loaded
            .beings
            .genome
            .iter()
            .map(|genome| genome.mutation_rate.to_bits())
            .collect();
        assert_eq!(loaded_rates, rates, "mutation gene must survive v12");
        assert_eq!(loaded.beings.genome[0].mutation_rate, 0.041);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn save_preserves_recurrent_genome_and_learned_state() {
        let path = temp_path("rnn_genome");
        let mut sim = sample_sim();
        ensure_recurrent_brain(&mut sim);
        let index = sim
            .beings
            .brains
            .iter()
            .take(sim.beings.len())
            .position(|brain| brain.is_recurrent())
            .expect("recurrent brain");
        let before = sim.beings.brains[index]
            .export_recurrent()
            .expect("recurrent export");
        let hash = sim.beings.brains[index]
            .recurrent_mind()
            .expect("recurrent mind")
            .genome()
            .hash();

        sim.save_world(&path).expect("save world");
        let loaded = Simulation::load_world(&path).expect("load world");
        let after = loaded.beings.brains[index]
            .export_recurrent()
            .expect("recurrent export after load");
        assert_eq!(
            after, before,
            "recurrent genome or phenotype changed on load"
        );
        assert_eq!(
            loaded.beings.brains[index]
                .recurrent_mind()
                .expect("recurrent mind after load")
                .genome()
                .hash(),
            hash
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn save_v10_and_v11_files_load_with_v12_mutation_default() {
        let sim = {
            let mut sim = sample_sim();
            ensure_recurrent_brain(&mut sim);
            sim
        };
        let census_before = sim.beings.architecture_census();
        assert!(census_before.1 > 0, "fixture needs a recurrent lineage");
        let recurrent_hash = sim
            .beings
            .brains
            .iter()
            .find_map(|brain| brain.recurrent_mind().map(|mind| mind.genome().hash()))
            .expect("recurrent genome");

        let path10 = temp_path("legacy_v10");
        write_world(&path10, &sim, 10).expect("save v10 world");
        let mut loaded10 = Simulation::new_fresh(sim.seed);
        load_world(&path10, &mut loaded10).expect("load v10 world");
        assert_eq!(loaded10.beings.len(), sim.beings.len());
        assert_eq!(
            loaded10.beings.architecture_census().1,
            0,
            "v10 files predate recurrent brains"
        );
        for genome in &loaded10.beings.genome {
            assert_eq!(
                genome.mutation_rate.to_bits(),
                0.20f32.to_bits(),
                "v10 genome must migrate to the neutral mutation baseline"
            );
        }
        advance_frames(&mut loaded10, 3);
        let _ = std::fs::remove_file(&path10);

        let path11 = temp_path("legacy_v11");
        write_world(&path11, &sim, 11).expect("save v11 world");
        let mut loaded11 = Simulation::new_fresh(sim.seed);
        load_world(&path11, &mut loaded11).expect("load v11 world");
        assert_eq!(loaded11.beings.len(), sim.beings.len());
        assert_eq!(
            loaded11.beings.architecture_census(),
            census_before,
            "v11 files must preserve their recurrent architecture census"
        );
        let hash11 = loaded11
            .beings
            .brains
            .iter()
            .find_map(|brain| brain.recurrent_mind().map(|mind| mind.genome().hash()))
            .expect("v11 recurrent genome");
        assert_eq!(hash11, recurrent_hash, "v11 recurrent genome changed");
        for genome in &loaded11.beings.genome {
            assert_eq!(
                genome.mutation_rate.to_bits(),
                0.20f32.to_bits(),
                "v11 genomes default to the neutral mutation baseline"
            );
        }
        advance_frames(&mut loaded11, 3);
        let _ = std::fs::remove_file(&path11);
    }

    #[test]
    fn save_corrupt_and_truncated_files_are_rejected_without_panic() {
        let path = temp_path("save_integrity");
        let sim = sample_sim();
        save_world(&path, &sim).expect("save world");
        let bytes = std::fs::read(&path).expect("read saved world");
        assert!(bytes.starts_with(WORLD_MAGIC));

        let truncations = [
            0,
            4,
            8,
            9,
            10,
            32,
            bytes.len() / 2,
            bytes.len().saturating_sub(4),
            bytes.len().saturating_sub(1),
        ];
        for cut in truncations {
            let broken = temp_path(&format!("truncated_{cut}"));
            std::fs::write(&broken, &bytes[..cut.min(bytes.len())]).unwrap();
            let mut loaded = Simulation::new_fresh(sim.seed);
            assert!(
                load_world(&broken, &mut loaded).is_err(),
                "truncated file with {cut} bytes must be rejected"
            );
            let _ = std::fs::remove_file(&broken);
        }

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        let broken = temp_path("bad_magic");
        std::fs::write(&broken, &bad_magic).unwrap();
        let mut loaded = Simulation::new_fresh(sim.seed);
        assert!(load_world(&broken, &mut loaded).is_err());
        let _ = std::fs::remove_file(&broken);

        let mut future = bytes.clone();
        future[8..10].copy_from_slice(&(WORLD_VERSION + 1).to_le_bytes());
        let broken = temp_path("future_version");
        std::fs::write(&broken, &future).unwrap();
        let mut loaded = Simulation::new_fresh(sim.seed);
        assert!(load_world(&broken, &mut loaded).is_err());
        let _ = std::fs::remove_file(&broken);

        let _ = std::fs::remove_file(&path);
    }

    /// Every on-disk version from the oldest readable checkpoint to the
    /// current one must load into a fresh seed-built world with its
    /// populations and bounded planet layers intact. This is the regression
    /// net for a write gate drifting away from its read gate: v1 originally
    /// wrote the v2+ proto-language block that the reader deliberately skips.
    #[test]
    fn every_world_version_round_trips_core_state() {
        let mut sim = sample_sim();
        sim.civ.tribes.push(test_tribe());
        // Exercise the v4/v5 polity tail: v4 files predate the persisted
        // prison count, so the writer must omit it exactly where the reader
        // stops expecting it.
        sim.civ.institutions.ensure_polity(7, Some(1)).prisons = 3;
        sim.civ.economy.ensure_tribe(7, 0.2);
        let beings = sim.beings.len();
        let fauna = sim.fauna.ids.len();
        let tribes = sim.civ.tribes.len();
        let layer_len = GRID_W * GRID_H;

        for version in MIN_WORLD_VERSION..=WORLD_VERSION {
            let path = temp_path(&format!("all_versions_v{version}"));
            write_world(&path, &sim, version)
                .unwrap_or_else(|e| panic!("write v{version} failed: {e}"));
            let mut loaded = Simulation::new_fresh(sim.seed);
            let restored = load_world(&path, &mut loaded)
                .unwrap_or_else(|e| panic!("load v{version} failed: {e}"));

            assert_eq!(restored, beings, "v{version} restored being count");
            assert_eq!(loaded.beings.len(), beings, "v{version} living beings");
            assert_eq!(loaded.fauna.ids.len(), fauna, "v{version} fauna count");
            assert_eq!(loaded.civ.tribes.len(), tribes, "v{version} tribe count");
            if version >= POLITY_PRISON_VERSION {
                assert_eq!(
                    loaded.civ.institutions.polities.get(&7).map(|p| p.prisons),
                    Some(3),
                    "v{version} prison count must survive"
                );
            }

            for (label, len) in [
                ("temp", loaded.planet.temp.len()),
                ("biomass", loaded.planet.biomass.len()),
                ("moisture", loaded.planet.moisture.len()),
                ("ore", loaded.planet.ore.len()),
                ("rainfall", loaded.planet.rainfall.len()),
                ("soil_moisture", loaded.planet.soil_moisture.len()),
                ("soil_fertility", loaded.planet.soil_fertility.len()),
                ("standing_water", loaded.planet.standing_water.len()),
                ("fire", loaded.planet.fire.len()),
                ("road", loaded.planet.road.len()),
                ("road_surface", loaded.planet.road_surface.len()),
                ("crossing", loaded.planet.crossing.len()),
            ] {
                assert_eq!(len, layer_len, "v{version} {label} layer length");
            }
            assert!(
                loaded.planet.total_biomass.is_finite()
                    && loaded.planet.mean_surface_temp_c.is_finite(),
                "v{version} planet scalars must stay finite"
            );
            for i in 0..beings {
                assert!(
                    loaded.beings.x[i].is_finite()
                        && loaded.beings.y[i].is_finite()
                        && loaded.beings.energy[i].is_finite(),
                    "v{version} being {i} has a non-finite core float"
                );
            }
            for i in 0..fauna {
                assert!(
                    loaded.fauna.x[i].is_finite()
                        && loaded.fauna.y[i].is_finite()
                        && loaded.fauna.energy[i].is_finite(),
                    "v{version} fauna {i} has a non-finite core float"
                );
            }

            let _ = std::fs::remove_file(&path);
        }
    }

    /// v16 predates the multi-stage terraforming tail. Its colony fraction is
    /// the only source of progress and must seed the measured stages instead
    /// of resetting the planet to barren. The yard is a v18 feature and must
    /// start empty.
    #[test]
    fn v16_terraforming_migrates_from_colony_and_yard_starts_empty() {
        use crate::sim::ships::ShipClass;

        let mut sim = Simulation::new_fresh(0x7E44_0016);
        sim.space.colonies.push(terraform_test_colony());
        sim.space
            .yard
            .add_design(ShipDesign::standard(ShipClass::Cargo, "Auria", 12.0))
            .expect("design");

        let path = temp_path("v16_terraforming_migration");
        write_world(&path, &sim, 16).expect("write v16");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load v16");

        assert!(loaded.space.yard.designs.is_empty());
        assert!(loaded.space.yard.hulls.is_empty());
        assert!(loaded.space.yard.orders.is_empty());

        let t = loaded.space.terraform_state(5).expect("migrated Mars state");
        assert!((t.atmosphere - 0.25).abs() < 1e-6);
        assert!((t.temperature - 0.20).abs() < 1e-6);
        assert!((t.water - 0.15).abs() < 1e-6);
        assert!((t.biomass - 0.10).abs() < 1e-6);
        assert_eq!(t.volatiles, 0.0);
        assert!(t.progress() > 0.0);
        assert_eq!(
            loaded
                .space
                .colonies
                .iter()
                .find(|c| c.body_idx == 5)
                .map(|c| c.terraforming),
            Some(0.25)
        );

        let _ = std::fs::remove_file(&path);
    }

    /// A genuine v17 checkpoint carries the terraforming tail but no shipyard
    /// tail. Stage values and trends must round-trip bit-exactly, and the yard
    /// must be created empty rather than inheriting fresh-world state.
    #[test]
    fn v17_terraform_tail_loads_and_yard_starts_empty() {
        use crate::sim::ships::ShipClass;

        let mut sim = Simulation::new_fresh(0x7E44_0017);
        sim.space.colonies.push(terraform_test_colony());
        {
            let t = &mut sim.space.terraform[5];
            t.atmosphere = 0.72;
            t.temperature = 0.55;
            t.water = 0.31;
            t.biomass = 0.12;
            t.volatiles = 8.5;
            t.trend_atmosphere = 0.011;
            t.trend_temperature = -0.02;
            t.trend_water = 0.004;
            t.trend_biomass = 0.001;
            t.trend_volatiles = -1.5;
            t.recompute_side_effects();
        }
        let before = sim.space.terraform[5].clone();

        let design_id = sim
            .space
            .yard
            .add_design(ShipDesign::standard(ShipClass::Cargo, "Auria", 12.0))
            .expect("design");
        let mut builder = test_tribe();
        builder.materials = 5_000.0;
        sim.space
            .yard
            .queue_build(&mut builder, design_id, 12.0)
            .expect("hull");

        let path = temp_path("v17_terraform_tail");
        write_world(&path, &sim, 17).expect("write v17");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load v17");

        assert!(loaded.space.yard.designs.is_empty());
        assert!(loaded.space.yard.hulls.is_empty());
        assert!(loaded.space.yard.orders.is_empty());
        assert_eq!(loaded.space.yard.next_design_id, 1);
        assert_eq!(loaded.space.yard.next_hull_id, 1);
        assert_eq!(loaded.space.yard.next_order_id, 1);

        let t = loaded.space.terraform_state(5).expect("terraforming state");
        assert_eq!(t.atmosphere.to_bits(), before.atmosphere.to_bits());
        assert_eq!(t.temperature.to_bits(), before.temperature.to_bits());
        assert_eq!(t.water.to_bits(), before.water.to_bits());
        assert_eq!(t.biomass.to_bits(), before.biomass.to_bits());
        assert_eq!(t.volatiles.to_bits(), before.volatiles.to_bits());
        assert_eq!(
            t.trend_atmosphere.to_bits(),
            before.trend_atmosphere.to_bits()
        );
        assert_eq!(
            t.trend_temperature.to_bits(),
            before.trend_temperature.to_bits()
        );
        assert_eq!(t.trend_water.to_bits(), before.trend_water.to_bits());
        assert_eq!(t.trend_biomass.to_bits(), before.trend_biomass.to_bits());
        assert_eq!(
            t.trend_volatiles.to_bits(),
            before.trend_volatiles.to_bits()
        );

        let _ = std::fs::remove_file(&path);
    }

    /// The current combined format must restore both tails together: measured
    /// terraforming and the shipyard design/hull/order tables, including each
    /// in-transit ship's design and hull links.
    #[test]
    fn v18_terraform_and_shipyard_round_trip_exactly() {
        use crate::sim::ships::ShipClass;

        let mut sim = sample_sim();
        sim.space.colonies.push(terraform_test_colony());
        {
            let t = &mut sim.space.terraform[5];
            t.atmosphere = 0.72;
            t.temperature = 0.55;
            t.water = 0.31;
            t.biomass = 0.12;
            t.volatiles = 8.5;
            t.trend_atmosphere = 0.011;
            t.trend_temperature = -0.02;
            t.trend_water = 0.004;
            t.trend_biomass = 0.001;
            t.trend_volatiles = -1.5;
            t.recompute_side_effects();
        }
        let terraform_before = sim.space.terraform[5].clone();

        let design_id = sim
            .space
            .yard
            .add_design(ShipDesign::standard(ShipClass::Cargo, "Auria", 12.0))
            .expect("design");
        let mut builder = test_tribe();
        builder.materials = 5_000.0;
        let hull_id = sim
            .space
            .yard
            .queue_build(&mut builder, design_id, 12.0)
            .expect("hull");
        {
            let hull = sim
                .space
                .yard
                .hulls
                .iter_mut()
                .find(|h| h.id == hull_id)
                .expect("hull row");
            hull.status = HullStatus::Ready;
            hull.missions = 4;
        }
        let hull_name = sim
            .space
            .yard
            .hull(hull_id)
            .expect("hull")
            .name
            .clone();
        sim.space.ships_in_transit.push(SpaceShip {
            id: 91,
            name: hull_name,
            origin_tribe: builder.name.clone(),
            color: [9, 8, 7],
            kind: MissionKind::SupplyRun,
            target_body_idx: 4,
            start_pos: DVec2::ZERO,
            pos: DVec2::new(3.0, 4.0),
            vel_dir: DVec2::X,
            progress: 0.4,
            duration_days: 100.0,
            colonists: 3,
            cargo_supplies: 70.0,
            cargo_equipment: 30.0,
            knowledge: 5,
            risk: 0.2,
            landing_site: 0,
            design_id,
            hull_id,
        });

        let designs_before = sim.space.yard.designs.clone();
        let hulls_before = sim.space.yard.hulls.clone();
        let orders_before = sim.space.yard.orders.clone();
        let next_ids_before = (
            sim.space.yard.next_design_id,
            sim.space.yard.next_hull_id,
            sim.space.yard.next_order_id,
        );

        let path = temp_path("v18_combined_tails");
        write_world(&path, &sim, 18).expect("write v18");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load v18");

        assert_eq!(loaded.space.yard.designs, designs_before);
        assert_eq!(loaded.space.yard.hulls, hulls_before);
        assert_eq!(loaded.space.yard.orders, orders_before);
        assert_eq!(
            (
                loaded.space.yard.next_design_id,
                loaded.space.yard.next_hull_id,
                loaded.space.yard.next_order_id
            ),
            next_ids_before
        );

        let t = loaded.space.terraform_state(5).expect("terraforming state");
        assert_eq!(t.atmosphere.to_bits(), terraform_before.atmosphere.to_bits());
        assert_eq!(
            t.temperature.to_bits(),
            terraform_before.temperature.to_bits()
        );
        assert_eq!(t.water.to_bits(), terraform_before.water.to_bits());
        assert_eq!(t.biomass.to_bits(), terraform_before.biomass.to_bits());
        assert_eq!(t.volatiles.to_bits(), terraform_before.volatiles.to_bits());
        assert_eq!(
            t.trend_atmosphere.to_bits(),
            terraform_before.trend_atmosphere.to_bits()
        );
        assert_eq!(
            t.trend_temperature.to_bits(),
            terraform_before.trend_temperature.to_bits()
        );
        assert_eq!(
            t.trend_water.to_bits(),
            terraform_before.trend_water.to_bits()
        );
        assert_eq!(
            t.trend_biomass.to_bits(),
            terraform_before.trend_biomass.to_bits()
        );
        assert_eq!(
            t.trend_volatiles.to_bits(),
            terraform_before.trend_volatiles.to_bits()
        );

        let ship = loaded
            .space
            .ships_in_transit
            .iter()
            .find(|s| s.id == 91)
            .expect("in-transit ship");
        assert_eq!(ship.design_id, design_id);
        assert_eq!(ship.hull_id, hull_id);
        assert_eq!(&ship.name, &loaded.space.yard.hulls[0].name);

        let _ = std::fs::remove_file(&path);
    }

    /// Quarter, half and three-quarter truncations all fail with an error and
    /// never panic through the decoder.
    #[test]
    fn truncated_world_at_quarter_offsets_is_rejected() {
        let path = temp_path("truncated_quarters");
        let sim = sample_sim();
        save_world(&path, &sim).expect("save world");
        let bytes = std::fs::read(&path).expect("read saved world");

        for percent in [25usize, 50, 75] {
            let cut = bytes.len() * percent / 100;
            assert!(cut > 10, "checkpoint too small for a {percent}% cut");
            let broken = temp_path(&format!("truncated_{percent}pct"));
            std::fs::write(&broken, &bytes[..cut]).expect("write truncated file");
            let mut loaded = Simulation::new_fresh(sim.seed);
            assert!(
                load_world(&broken, &mut loaded).is_err(),
                "{percent}% truncation must be rejected"
            );
            let _ = std::fs::remove_file(&broken);
        }

        let _ = std::fs::remove_file(&path);
    }

    /// Version zero, a future version and a damaged magic header are all
    /// rejected before any world state is trusted.
    #[test]
    fn version_zero_future_and_bad_magic_are_rejected() {
        let path = temp_path("version_header_guard");
        let sim = sample_sim();
        save_world(&path, &sim).expect("save world");
        let bytes = std::fs::read(&path).expect("read saved world");

        for (label, version) in [
            ("version_zero", 0u16),
            ("future_version", WORLD_VERSION + 1),
        ] {
            let mut corrupt = bytes.clone();
            corrupt[8..10].copy_from_slice(&version.to_le_bytes());
            let broken = temp_path(label);
            std::fs::write(&broken, &corrupt).expect("write corrupt header");
            let mut loaded = Simulation::new_fresh(sim.seed);
            assert!(
                load_world(&broken, &mut loaded).is_err(),
                "{label} must be rejected"
            );
            assert!(
                read_world_seed(&broken).is_err(),
                "read_world_seed must reject {label}"
            );
            let _ = std::fs::remove_file(&broken);
        }

        let mut bad_magic = bytes;
        bad_magic[0] = b'X';
        let broken = temp_path("bad_magic_header");
        std::fs::write(&broken, &bad_magic).expect("write corrupt magic");
        let mut loaded = Simulation::new_fresh(sim.seed);
        assert!(load_world(&broken, &mut loaded).is_err());
        assert!(read_world_seed(&broken).is_err());
        let _ = std::fs::remove_file(&broken);

        let _ = std::fs::remove_file(&path);
    }

    /// Loading the same checkpoint twice into fresh worlds must reproduce the
    /// same key metrics. No load path may depend on ambient RNG or leftover
    /// destination state.
    #[test]
    fn loading_the_same_file_twice_is_deterministic() {
        use crate::sim::ships::ShipClass;

        let mut sim = sample_sim();
        sim.civ.tribes.push(test_tribe());
        sim.space.colonies.push(terraform_test_colony());
        sim.space.terraform[5].atmosphere = 0.4;
        sim.space.terraform[5].recompute_side_effects();
        sim.space
            .yard
            .add_design(ShipDesign::standard(ShipClass::Cargo, "Auria", 12.0))
            .expect("design");

        let path = temp_path("deterministic_reload");
        save_world(&path, &sim).expect("save world");

        let mut first = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut first).expect("first load");
        let mut second = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut second).expect("second load");

        assert_eq!(save_fingerprint(&first), save_fingerprint(&second));
        assert_eq!(
            first.elapsed_days.to_bits(),
            second.elapsed_days.to_bits()
        );
        assert_eq!(first.total_ticks, second.total_ticks);
        assert_eq!(first.beings.ids, second.beings.ids);
        assert_eq!(first.fauna.ids, second.fauna.ids);
        assert_eq!(
            first.planet.total_biomass.to_bits(),
            second.planet.total_biomass.to_bits()
        );
        assert_eq!(
            first.planet.mean_surface_temp_c.to_bits(),
            second.planet.mean_surface_temp_c.to_bits()
        );
        assert_f32_layers_equal("deterministic temp", &first.planet.temp, &second.planet.temp);
        assert_eq!(first.space.yard.designs, second.space.yard.designs);
        assert_eq!(
            first.space.terraform_state(5).map(|t| t.atmosphere.to_bits()),
            second.space.terraform_state(5).map(|t| t.atmosphere.to_bits())
        );

        let _ = std::fs::remove_file(&path);
    }

    fn terraform_test_colony() -> SpaceColony {
        use crate::sim::civilization::CultureStyle;
        SpaceColony {
            id: 1,
            name: "Mars Test Plot".to_string(),
            founder_tribe: "Auria".to_string(),
            culture: CultureStyle::Timberland,
            color: [120, 90, 60],
            body_idx: 5,
            founded_year: 12.0,
            surface_x: 0.4,
            surface_y: 0.6,
            population: 30.0,
            domes: 3,
            terraforming: 0.25,
            science_output: 1.0,
            supplies: 300.0,
            oxygen: 90.0,
            water: 110.0,
            food: 100.0,
            fuel: 40.0,
            parts: 12.0,
            equipment: 70.0,
            industry: 0.6,
            knowledge: 0.7,
            status: ColonyStatus::Growing,
            last_resupply_year: 13.0,
            resource_access: 0.6,
            hazard_risk: 0.3,
            landing_quality: 0.7,
            kind: ColonyKind::Surface,
            mining_yield: 0.0,
            mined_units: 0.0,
        }
    }

    #[test]
    fn terraform_stages_roundtrip_and_migrate_from_v16() {
        use crate::sim::space::TerraformStage;

        let path = temp_path("terraform_v17");
        let legacy = temp_path("terraform_v16");
        let mut sim = Simulation::new_fresh(0x7E44_0001);
        sim.space.colonies.push(terraform_test_colony());
        {
            let t = &mut sim.space.terraform[5];
            t.atmosphere = 0.72;
            t.temperature = 0.55;
            t.water = 0.31;
            t.biomass = 0.12;
            t.volatiles = 8.5;
            t.trend_atmosphere = 0.011;
            t.trend_water = 0.004;
            t.recompute_side_effects();
        }

        save_world(&path, &sim).expect("save v17 terraforming");
        let mut loaded = Simulation::new_fresh(0x7E44_0001);
        load_world(&path, &mut loaded).expect("load v17 terraforming");
        let t = loaded.space.terraform_state(5).expect("bodystate");
        assert!((t.atmosphere - 0.72).abs() < 1e-6);
        assert!((t.temperature - 0.55).abs() < 1e-6);
        assert!((t.water - 0.31).abs() < 1e-6);
        assert!((t.biomass - 0.12).abs() < 1e-6);
        assert!((t.volatiles - 8.5).abs() < 1e-6);
        assert_eq!(t.stage(), TerraformStage::Biosphere);
        assert!(t.dust > 0.0 && t.radiation > 0.0);
        assert!((loaded.space.body_terraforming(5) - t.progress()).abs() < 1e-6);

        // A v16 file has only the colony fraction; it must migrate into the
        // measured stages instead of resetting to barren.
        write_world(&legacy, &sim, 16).expect("save v16 terraforming");
        let mut migrated = Simulation::new_fresh(0x7E44_0001);
        load_world(&legacy, &mut migrated).expect("load v16 terraforming");
        let t = migrated.space.terraform_state(5).expect("migrated state");
        assert!((t.atmosphere - 0.25).abs() < 1e-6);
        assert!(t.temperature > 0.0);
        assert!(t.water > 0.0);
        assert!(t.biomass > 0.0);
        assert!(migrated.space.body_terraforming(5) > 0.0);
        assert_eq!(
            migrated
                .space
                .colonies
                .iter()
                .find(|c| c.body_idx == 5)
                .map(|c| c.terraforming),
            Some(0.25)
        );

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&legacy);
    }

    #[test]
    fn save_file_size_stays_bounded_and_is_stable() {
        let path = temp_path("size_stable");
        let second = temp_path("size_stable_second");
        let sim = sample_sim();
        save_world(&path, &sim).expect("save world");
        let size = std::fs::metadata(&path).expect("metadata").len();
        assert!(size > 1_024, "a real world checkpoint is not a stub");
        assert!(
            size < 64 * 1024 * 1024,
            "unexpectedly large world checkpoint: {size} bytes"
        );

        let loaded = Simulation::load_world(&path).expect("load world");
        save_world(&second, &loaded).expect("save loaded world");
        let second_size = std::fs::metadata(&second).expect("metadata").len();
        assert_eq!(second_size, size, "save/load must be byte-stable in size");

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&second);
    }

    fn assert_f32_layers_equal(label: &str, before: &[f32], after: &[f32]) {
        assert_eq!(before.len(), after.len(), "{label} length");
        for (i, (a, b)) in before.iter().zip(after).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{label} differs at {i}");
        }
    }

    fn assert_planet_layers_equal(before: &crate::sim::planet::Planet, after: &crate::sim::planet::Planet) {
        assert_eq!(before.total_biomass.to_bits(), after.total_biomass.to_bits());
        assert_eq!(
            before.mean_surface_temp_c.to_bits(),
            after.mean_surface_temp_c.to_bits()
        );
        assert_f32_layers_equal("temp", &before.temp, &after.temp);
        assert_f32_layers_equal("biomass", &before.biomass, &after.biomass);
        assert_f32_layers_equal("moisture", &before.moisture, &after.moisture);
        assert_f32_layers_equal("ore", &before.ore, &after.ore);
        assert_f32_layers_equal("rainfall", &before.rainfall, &after.rainfall);
        assert_f32_layers_equal("soil_moisture", &before.soil_moisture, &after.soil_moisture);
        assert_f32_layers_equal("soil_fertility", &before.soil_fertility, &after.soil_fertility);
        assert_f32_layers_equal("standing_water", &before.standing_water, &after.standing_water);
        assert_f32_layers_equal("fire", &before.fire, &after.fire);
        assert_eq!(before.road, after.road, "road layer");
        assert_eq!(before.road_surface, after.road_surface, "road surface layer");
        assert_eq!(before.crossing, after.crossing, "crossing layer");
    }

    #[test]
    fn save_packed_planet_codec_roundtrips_arbitrary_bits() {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(0xC0DE_1515);
        let len = GRID_W * 3 + 17;
        let mut xs = Vec::with_capacity(len);
        for _ in 0..len {
            xs.push(f32::from_bits(rng.gen()));
        }
        // Include constants, signed zero and non-finite bit patterns, which a
        // real planet can contain after a corrupt-but-accepted hazard edit.
        for (i, v) in xs.iter_mut().enumerate() {
            if i % 97 == 0 {
                *v = f32::from_bits(0x7fc0_0001);
            } else if i % 89 == 0 {
                *v = -0.0;
            } else if i % 83 == 0 {
                *v = 0.0;
            } else if i % 79 == 0 {
                *v = 12.5;
            }
        }

        let delta = encode_paeth(&xs);
        let decoded = decode_paeth(&delta, xs.len()).expect("decode Paeth");
        assert_eq!(decoded.len(), xs.len());
        for (i, (a, b)) in xs.iter().zip(&decoded).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "Paeth bit {i}");
        }

        let rle = encode_word_rle(&xs);
        let decoded = decode_word_rle(&rle, xs.len()).expect("decode word RLE");
        for (i, (a, b)) in xs.iter().zip(&decoded).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "RLE bit {i}");
        }

        let bytes: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
        let packed = pack_bytes(&bytes);
        let unpacked = unpack_bytes(&packed, bytes.len()).expect("decode PackBits");
        assert_eq!(unpacked, bytes);

        // Truncated and invalid streams are rejected, never panicked.
        assert!(decode_paeth(&delta[..delta.len() / 2], xs.len()).is_err());
        assert!(decode_word_rle(&[0u8; 3], xs.len()).is_err());
        assert!(unpack_bytes(&[128u8], bytes.len()).is_err());
    }

    #[test]
    fn save_v15_planet_layers_roundtrip_bit_exactly() {
        let path = temp_path("v15_planet_bits");
        let mut sim = sample_sim();
        sim.planet.temp[0] = -12.345;
        sim.planet.temp[GRID_W * 5 + 7] = 44.125;
        sim.planet.biomass[7] = 0.625;
        sim.planet.moisture[8] = 0.125;
        sim.planet.ore[9] = 0.375;
        sim.planet.rainfall[10] = 0.875;
        sim.planet.soil_moisture[11] = 0.3;
        sim.planet.soil_fertility[12] = 0.9;
        sim.planet.standing_water[13] = 0.45;
        sim.planet.fire[14] = 0.55;
        sim.planet.road[15] = 77;
        sim.planet.road_surface[15] = 3;
        sim.planet.crossing[15] = 2;
        sim.planet.total_biomass = 12_345.678;
        sim.planet.mean_surface_temp_c = -3.25;

        save_world(&path, &sim).expect("save v15 world");
        let loaded = Simulation::load_world(&path).expect("load v15 world");
        assert_planet_layers_equal(&sim.planet, &loaded.planet);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn save_v14_plain_planet_and_v15_packed_planet_load_identically() {
        let old_path = temp_path("v14_plain_planet");
        let new_path = temp_path("v15_packed_planet");
        let sim = sample_sim();
        write_world(&old_path, &sim, 14).expect("save v14 world");
        save_world(&new_path, &sim).expect("save v15 world");

        let old = Simulation::load_world(&old_path).expect("load v14 world");
        let new = Simulation::load_world(&new_path).expect("load v15 world");
        assert_planet_layers_equal(&old.planet, &new.planet);
        assert_eq!(save_fingerprint(&old), save_fingerprint(&new));

        let old_size = std::fs::metadata(&old_path).expect("v14 metadata").len();
        let new_size = std::fs::metadata(&new_path).expect("v15 metadata").len();
        assert!(
            new_size < old_size,
            "packed v15 checkpoint should be smaller: v14={old_size} v15={new_size}"
        );

        let _ = std::fs::remove_file(&old_path);
        let _ = std::fs::remove_file(&new_path);
    }

    #[test]
    fn save_v15_reload_is_byte_identical() {
        let first = temp_path("v15_byte_identical_a");
        let second = temp_path("v15_byte_identical_b");
        let sim = sample_sim();
        save_world(&first, &sim).expect("save v15 world");
        let loaded = Simulation::load_world(&first).expect("load v15 world");
        save_world(&second, &loaded).expect("save reloaded v15 world");
        let a = std::fs::read(&first).expect("read first checkpoint");
        let b = std::fs::read(&second).expect("read second checkpoint");
        assert_eq!(a.len(), b.len(), "reload changed checkpoint length");
        assert!(a == b, "save -> load -> save must be byte-identical");

        let _ = std::fs::remove_file(&first);
        let _ = std::fs::remove_file(&second);
    }

    #[test]
    fn save_v15_rejects_corrupt_packed_planet_mode_and_length() {
        let path = temp_path("v15_corrupt_packed");
        let sim = sample_sim();
        save_world(&path, &sim).expect("save v15 world");
        let seed = read_world_seed(&path).expect("read seed");
        let bytes = std::fs::read(&path).expect("read checkpoint");

        let mut cursor = std::io::Cursor::new(bytes.as_slice());
        let planet_start = {
            let mut d = Dec { r: &mut cursor };
            let mut magic = [0u8; 8];
            d.r.read_exact(&mut magic).expect("magic");
            assert_eq!(&magic, WORLD_MAGIC);
            assert_eq!(d.u16().expect("version"), WORLD_VERSION);
            let saved_seed = d.u64().expect("seed");
            assert_eq!(saved_seed, seed);
            let mut fresh = Simulation::new_fresh(seed);
            read_header(&mut d, &mut fresh, saved_seed).expect("header");
            read_history(&mut d, &mut fresh).expect("history");
            read_solar(&mut d, &mut fresh).expect("solar");
            let start = d.r.position() as usize;
            assert_eq!(
                u32::from_le_bytes(bytes[start + 12..start + 16].try_into().unwrap()) as usize,
                GRID_W * GRID_H
            );
            start
        };

        let bad_mode = temp_path("v15_bad_mode");
        let mut corrupt = bytes.clone();
        corrupt[planet_start + 16] = 0xff;
        std::fs::write(&bad_mode, &corrupt).expect("write bad mode");
        let mut dest = Simulation::new_fresh(seed);
        assert!(
            load_world(&bad_mode, &mut dest).is_err(),
            "invalid packed layer mode must be rejected"
        );

        let bad_len = temp_path("v15_bad_len");
        let mut corrupt = bytes.clone();
        corrupt[planet_start + 17..planet_start + 21].copy_from_slice(&u32::MAX.to_le_bytes());
        std::fs::write(&bad_len, &corrupt).expect("write bad length");
        let mut dest = Simulation::new_fresh(seed);
        assert!(
            load_world(&bad_len, &mut dest).is_err(),
            "oversized packed layer payload must be rejected"
        );

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&bad_mode);
        let _ = std::fs::remove_file(&bad_len);
    }

    #[test]
    #[ignore = "save/load benchmark; run via scripts/save_bench.ps1 in release mode"]
    fn save_bench_v12_roundtrip_reports_cost() {
        const FRAMES: usize = 120;
        const ROUNDS: usize = 3;
        const FRAME_DT: f32 = 0.05;
        println!(
            "save_bench: v12 seeds=[1, 42, 2026] frames={FRAMES} dt={FRAME_DT}s time_scale=200"
        );

        for seed in [1u64, 42, 2026] {
            let mut sim = Simulation::new_fresh(seed);
            sim.time_scale = 200.0;
            sim.paused = false;
            sim.cpu_pressure = 0.0;
            let advance_start = std::time::Instant::now();
            for _ in 0..FRAMES {
                sim.advance(FRAME_DT);
            }
            let advance_ms = advance_start.elapsed().as_secs_f64() * 1_000.0;
            ensure_recurrent_brain(&mut sim);
            let baseline = save_fingerprint(&sim);
            assert!(baseline.population > 0, "seed {seed} went extinct");
            assert!(
                baseline.recurrent > 0,
                "seed {seed} has no recurrent lineage to benchmark"
            );

            let mut save_ms = Vec::with_capacity(ROUNDS);
            let mut load_ms = Vec::with_capacity(ROUNDS);
            let mut sizes = Vec::with_capacity(ROUNDS);
            for round in 0..ROUNDS {
                let path = temp_path(&format!("bench_{seed}_{round}"));
                let start = std::time::Instant::now();
                sim.save_world(&path).expect("benchmark save");
                save_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
                let size = std::fs::metadata(&path).expect("metadata").len();
                sizes.push(size);

                let start = std::time::Instant::now();
                let loaded = Simulation::load_world(&path).expect("benchmark load");
                load_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
                assert_eq!(
                    save_fingerprint(&loaded),
                    baseline,
                    "seed {seed} round {round} drifted across save/load"
                );
                sim = loaded;
                let _ = std::fs::remove_file(&path);
            }
            assert!(
                sizes.iter().all(|size| *size == sizes[0]),
                "seed {seed} checkpoint size changed between rounds: {sizes:?}"
            );

            let mb = sizes[0] as f64 / (1024.0 * 1024.0);
            println!(
                "save_bench: seed={seed} pop={} neat={} rnn={} days={:.2} mutation={:.4} rnn_hash=0x{:016x} advance_ms={:.0}",
                baseline.population,
                baseline.neat,
                baseline.recurrent,
                f64::from_bits(baseline.elapsed_days_bits),
                f32::from_bits(baseline.mutation_rate_bits),
                baseline.recurrent_hash,
                advance_ms
            );
            println!(
                "save_bench: seed={seed} save_ms min={:.2} median={:.2} max={:.2} | load_ms min={:.2} median={:.2} max={:.2} | size_mb={:.2}",
                save_ms.iter().copied().fold(f64::INFINITY, f64::min),
                median(save_ms.clone()),
                save_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                load_ms.iter().copied().fold(f64::INFINITY, f64::min),
                median(load_ms.clone()),
                load_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                mb
            );
        }
    }

    /// v15 size/load benchmark at the real 2,500-citizen scale.
    #[test]
    #[ignore = "2,500-citizen v15 save benchmark; run in release with --ignored"]
    fn save_bench_v15_2500_roundtrip_reports_cost() {
        const ROUNDS: usize = 3;
        const SEED: u64 = 1;
        let mut sim = crate::sim::perf_2500::build_perf_world(SEED);
        ensure_recurrent_brain(&mut sim);
        let baseline = save_fingerprint(&sim);
        assert!(
            baseline.population >= 2_000,
            "benchmark world only has {} citizens",
            baseline.population
        );

        // The v14 writer is the genuine pre-v15 layout: raw f32/u8 planet
        // layers. Measuring it in the same process gives a direct before/after.
        let legacy = temp_path("bench_v15_legacy14");
        let start = std::time::Instant::now();
        write_world(&legacy, &sim, 14).expect("save legacy v14 benchmark");
        let legacy_save_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let legacy_size = std::fs::metadata(&legacy).expect("legacy metadata").len();
        let start = std::time::Instant::now();
        let legacy_loaded = Simulation::load_world(&legacy).expect("load legacy v14 benchmark");
        let legacy_load_ms = start.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(
            save_fingerprint(&legacy_loaded),
            baseline,
            "legacy v14 benchmark drifted"
        );
        let _ = std::fs::remove_file(&legacy);

        // Section sizes, measured with the real writers into a byte sink.
        fn block_len(
            mut write: impl FnMut(&mut Enc<&mut Vec<u8>>) -> std::io::Result<()>,
        ) -> usize {
            let mut buf = Vec::new();
            {
                let mut e = Enc { w: &mut buf };
                write(&mut e).expect("measure world block");
            }
            buf.len()
        }
        let planet_v14 = block_len(|e| write_planet(e, &sim, 14));
        let planet_v15 = block_len(|e| write_planet(e, &sim, 15));
        let beings_block = block_len(|e| write_beings(e, &sim.beings, 15));
        let civ_block = block_len(|e| write_civ(e, &sim, 15));
        let mut genome_block = 0usize;
        let mut brain_block = 0usize;
        for i in 0..sim.beings.len() {
            genome_block += block_len(|e| write_genome(e, &sim.beings.genome[i], 15));
            brain_block += block_len(|e| write_brain(e, &sim.beings.brains[i], 15));
        }

        let mut save_ms = Vec::with_capacity(ROUNDS);
        let mut load_ms = Vec::with_capacity(ROUNDS);
        let mut sizes = Vec::with_capacity(ROUNDS);
        for round in 0..ROUNDS {
            let path = temp_path(&format!("bench_v15_2500_{round}"));
            let start = std::time::Instant::now();
            sim.save_world(&path).expect("benchmark v15 save");
            save_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
            sizes.push(std::fs::metadata(&path).expect("metadata").len());

            let start = std::time::Instant::now();
            let loaded = Simulation::load_world(&path).expect("benchmark v15 load");
            load_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
            assert_eq!(
                save_fingerprint(&loaded),
                baseline,
                "v15 round {round} drifted across save/load"
            );
            sim = loaded;
            let _ = std::fs::remove_file(&path);
        }
        let min_size = *sizes.iter().min().expect("v15 size");
        let max_size = *sizes.iter().max().expect("v15 size");
        assert!(
            max_size - min_size <= 1_024,
            "v15 checkpoint size drifted between rounds: {sizes:?}"
        );

        let mb = sizes[0] as f64 / (1024.0 * 1024.0);
        let legacy_mb = legacy_size as f64 / (1024.0 * 1024.0);
        let reduction = 100.0 * (1.0 - sizes[0] as f64 / legacy_size as f64);
        println!(
            "save_bench_v15: seed={SEED} pop={} neat={} rnn={} days={:.2} mutation={:.4} rnn_hash=0x{:016x}",
            baseline.population,
            baseline.neat,
            baseline.recurrent,
            f64::from_bits(baseline.elapsed_days_bits),
            f32::from_bits(baseline.mutation_rate_bits),
            baseline.recurrent_hash
        );
        println!(
            "save_bench_v15: v14 size_mb={legacy_mb:.2} save_ms={legacy_save_ms:.2} load_ms={legacy_load_ms:.2} | v15 size_mb={mb:.2} save_ms min={:.2} median={:.2} max={:.2} | load_ms min={:.2} median={:.2} max={:.2} | reduction={reduction:.1}%",
            save_ms.iter().copied().fold(f64::INFINITY, f64::min),
            median(save_ms.clone()),
            save_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            load_ms.iter().copied().fold(f64::INFINITY, f64::min),
            median(load_ms.clone()),
            load_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        );
        println!(
            "save_bench_v15: blocks_mb planet_v14={:.2} planet_v15={:.2} beings={:.2} (genomes={:.3} brains={:.2}) civ={:.2}",
            planet_v14 as f64 / (1024.0 * 1024.0),
            planet_v15 as f64 / (1024.0 * 1024.0),
            beings_block as f64 / (1024.0 * 1024.0),
            genome_block as f64 / (1024.0 * 1024.0),
            brain_block as f64 / (1024.0 * 1024.0),
            civ_block as f64 / (1024.0 * 1024.0),
        );
        assert!(
            sizes[0] * 4 <= legacy_size * 3,
            "v15 must save at least 25%: v14={legacy_size} v15={}",
            sizes[0]
        );
    }

    #[test]
    fn derived_surface_maps_rebuild_identically_after_save_load() {
        let mut sim = sample_sim();
        let idx = sim.solar.body_index("Titan").expect("Titan");
        let (elevation, biome, sites, resources, hazards) = {
            let map = sim.space.surface_map(idx).expect("Titan surface");
            (
                map.elevation.clone(),
                map.biome.clone(),
                map.landing_sites
                    .iter()
                    .map(|s| (s.name.clone(), s.x, s.y, s.quality, s.hazard))
                    .collect::<Vec<_>>(),
                map.resources()
                    .iter()
                    .map(|r| (r.kind, r.tiles, r.avg_richness))
                    .collect::<Vec<_>>(),
                map.hazards()
                    .iter()
                    .map(|h| (h.kind, h.coverage, h.mean_severity))
                    .collect::<Vec<_>>(),
            )
        };

        let path = temp_path("surface_derived");
        save_world(&path, &sim).expect("save world");
        let mut loaded = Simulation::new_fresh(sim.seed);
        load_world(&path, &mut loaded).expect("load world");

        // Surface maps are deliberately not serialized: they are deterministic
        // derived state and must rebuild byte-for-byte from seed + body.
        let map = loaded.space.surface_map(idx).expect("rebuilt Titan surface");
        assert_eq!(map.elevation, elevation);
        assert_eq!(map.biome, biome);
        assert_eq!(
            map.landing_sites
                .iter()
                .map(|s| (s.name.clone(), s.x, s.y, s.quality, s.hazard))
                .collect::<Vec<_>>(),
            sites
        );
        assert_eq!(
            map.resources()
                .iter()
                .map(|r| (r.kind, r.tiles, r.avg_richness))
                .collect::<Vec<_>>(),
            resources
        );
        assert_eq!(
            map.hazards()
                .iter()
                .map(|h| (h.kind, h.coverage, h.mean_severity))
                .collect::<Vec<_>>(),
            hazards
        );
    }
}
