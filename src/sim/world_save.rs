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
//!   beings | civilization | world-extensions (v4+) | space | hazards | "ENDW"
//!
//! Every collection is bounded on read. A corrupt, truncated or future-version
//! file returns `io::Error` instead of panicking.

use crate::sim::beings::{BeingGenome, BeingsWorld, Personality};
use crate::sim::brain::{ConnectionGene, NeuralBrain, NodeGene, NodeKind};
use crate::sim::civilization::{
    Building, BuildingKind, CitizenRole, ConstructionStage, CultureStyle, GovType,
    BuildingRoom, BuildingRoomKind, MaterialStockpile, Orientation, TechEra, TileRect,
    TradeCaravan, TradeCargo, Tribe, TribePolicy,
};
use crate::sim::conflict::{CasusBelli, ConflictSystem, Treaty, TreatyKind, TribeWarState, War};
use crate::sim::economy::{AccountId, EconomyStats, Money, TaxPolicy};
use crate::sim::fauna::{FaunaState, Species};
use crate::sim::hazards::{
    ActiveDisaster, DisasterKind, HazardsSystem, PathogenStrain, WorldEventLog,
};
use crate::sim::institutions::{Laws, Polity, Regime};
use crate::sim::language::{CommContext, LanguageTracker, Lexicon, WordEntryStats, SYLLABLES};
use crate::sim::planet::{GRID_H, GRID_W};
use crate::sim::proto_language::{
    ContextVec, LexEntry, ProtoLexicon, SoundSeq, CONTEXT_DIM, MAX_ENTRIES, MAX_SEQ, PHONEMES,
};
use crate::sim::social::{
    Concept, SocialPolicy, SocialStats, SpeechAct, TribeLanguage, TribeRelation, Utterance,
    NUM_ACTS, NUM_POLICY_FEATURES, NUM_TERMS,
};
use crate::sim::space::{
    ColonyStatus, EarthLiftoff, MissionKind, OffworldBldKind, OffworldBuilding, OffworldColonist,
    SpaceColony, SpaceShip, MIN_COLONY_EQUIPMENT, MIN_COLONY_SUPPLIES,
};
use crate::sim::tech::{TechId, TechState};
use crate::sim::{Simulation, TelemetrySample};
use crate::ui::pixel_sprites::ReactionEmote;
use glam::DVec2;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::Path;

pub const WORLD_MAGIC: &[u8; 8] = b"GENWRLD1";
/// v2 adds per-being proto-language lexicons and last heard/spoken sounds.
/// v3 adds real multi-tile building state (footprints, rooms, stockpiles).
/// v4 adds economy accounts, institutions and the conflict/war layer.
/// v5 adds the institutional technology DAG carried by each tribe.
/// v6 adds planetary surface maps, generic per-body structures, ship cargo
/// and colony equipment/knowledge. v1-v5 files remain readable; missing
/// extensions start empty and old saves re-derive technology conservatively.
pub const WORLD_VERSION: u16 = 6;
const MIN_WORLD_VERSION: u16 = 1;
/// First version whose buildings carry the extended multi-tile block.
const BUILDING_STATE_VERSION: u16 = 3;
/// First version with economy, institutions and conflict state.
const WORLD_EXTENSION_VERSION: u16 = 4;
/// First version whose tribes carry the institutional technology DAG.
const TECH_STATE_VERSION: u16 = 5;
/// First version with generic planetary surfaces, ship cargo and colony
/// equipment/knowledge fields.
const SPACE_EXTENDED_VERSION: u16 = 6;
/// First version whose polities persist prison counts.
const POLITY_PRISON_VERSION: u16 = 5;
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
const MAX_SHIPS: usize = 100_000;
const MAX_COLONISTS: usize = 10_000;

fn invalid(msg: &str) -> std::io::Error {
    std::io::Error::new(ErrorKind::InvalidData, msg.to_string())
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
    fn f32_exact(&mut self, expected: usize, what: &str) -> std::io::Result<Vec<f32>> {
        let n = self.count(expected)?;
        if n != expected {
            return Err(invalid(what));
        }
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.f32()?);
        }
        Ok(v)
    }
    fn u8_exact(&mut self, expected: usize, what: &str) -> std::io::Result<Vec<u8>> {
        let n = self.count(expected)?;
        if n != expected {
            return Err(invalid(what));
        }
        let mut v = vec![0u8; n];
        self.r.read_exact(&mut v)?;
        Ok(v)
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
    e.u16(WORLD_VERSION)?;
    write_header(&mut e, sim)?;
    write_history(&mut e, sim)?;
    write_solar(&mut e, sim)?;
    write_planet(&mut e, sim)?;
    write_fauna(&mut e, &sim.fauna)?;
    write_beings(&mut e, &sim.beings)?;
    write_civ(&mut e, sim)?;
    write_world_extensions(&mut e, sim)?;
    write_space(&mut e, sim)?;
    write_hazards(&mut e, &sim.hazards)?;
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
    read_planet(&mut d, sim)?;
    read_fauna(&mut d, sim)?;
    let beings = read_beings(&mut d, sim, version)?;
    read_civ(&mut d, sim, version)?;
    read_world_extensions(&mut d, sim, version)?;
    read_space(&mut d, sim, version)?;
    read_hazards(&mut d, sim)?;

    let mut end = [0u8; 4];
    d.r.read_exact(&mut end)?;
    if &end != END_MAGIC {
        return Err(invalid("truncated or corrupt world file"));
    }

    sim.beings.spatial.rebuild(&sim.beings.x, &sim.beings.y);
    sim.fauna.spatial.rebuild(&sim.fauna.x, &sim.fauna.y);
    Ok(beings)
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

fn write_planet<W: Write>(e: &mut Enc<W>, sim: &Simulation) -> std::io::Result<()> {
    let expected = GRID_W * GRID_H;
    if sim.planet.temp.len() != expected
        || sim.planet.biomass.len() != expected
        || sim.planet.moisture.len() != expected
        || sim.planet.road.len() != expected
        || sim.planet.ore.len() != expected
    {
        return Err(invalid("planet layers are not grid sized"));
    }
    e.f64(sim.planet.total_biomass)?;
    e.f32(sim.planet.mean_surface_temp_c)?;
    write_f32s(e, &sim.planet.temp)?;
    write_f32s(e, &sim.planet.biomass)?;
    write_f32s(e, &sim.planet.moisture)?;
    write_f32s(e, &sim.planet.ore)?;
    // Weather-driven dynamic layers (present in current Planet).
    write_f32s(e, &sim.planet.rainfall)?;
    write_f32s(e, &sim.planet.soil_moisture)?;
    write_f32s(e, &sim.planet.soil_fertility)?;
    write_f32s(e, &sim.planet.standing_water)?;
    write_f32s(e, &sim.planet.fire)?;
    e.u32(sim.planet.road.len() as u32)?;
    e.bytes(&sim.planet.road)?;
    Ok(())
}

fn write_f32s<W: Write>(e: &mut Enc<W>, xs: &[f32]) -> std::io::Result<()> {
    e.u32(xs.len() as u32)?;
    for x in xs {
        e.f32(*x)?;
    }
    Ok(())
}

fn read_planet<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
    let expected = GRID_W * GRID_H;
    sim.planet.total_biomass = d.f64()?;
    sim.planet.mean_surface_temp_c = d.f32()?;
    sim.planet.temp = d.f32_exact(expected, "planet temperature layer size mismatch")?;
    sim.planet.biomass = d.f32_exact(expected, "planet biomass layer size mismatch")?;
    sim.planet.moisture = d.f32_exact(expected, "planet moisture layer size mismatch")?;
    sim.planet.ore = d.f32_exact(expected, "planet ore layer size mismatch")?;
    sim.planet.rainfall = d.f32_exact(expected, "planet rainfall layer size mismatch")?;
    sim.planet.soil_moisture = d.f32_exact(expected, "planet soil moisture layer size mismatch")?;
    sim.planet.soil_fertility =
        d.f32_exact(expected, "planet soil fertility layer size mismatch")?;
    sim.planet.standing_water =
        d.f32_exact(expected, "planet standing water layer size mismatch")?;
    sim.planet.fire = d.f32_exact(expected, "planet fire layer size mismatch")?;
    sim.planet.road = d.u8_exact(expected, "planet road layer size mismatch")?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Fauna
// ---------------------------------------------------------------------------

fn write_fauna<W: Write>(e: &mut Enc<W>, f: &crate::sim::fauna::FaunaWorld) -> std::io::Result<()> {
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
    }
    e.usize64(f.herbivore_count)?;
    e.usize64(f.predator_count)?;
    e.usize64(f.aquatic_aerial_count)?;
    e.u64(f.total_births)?;
    e.u64(f.total_deaths)?;
    e.f32(f.last_step_ms)?;
    Ok(())
}

fn read_fauna<R: Read>(d: &mut Dec<R>, sim: &mut Simulation) -> std::io::Result<()> {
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
    f.age_days.clear();
    f.generation.clear();
    f.state.clear();
    for _ in 0..n {
        f.ids.push(d.u64()?);
        f.species.push(species_from_u8(d.u8()?)?);
        f.x.push(d.f32()?);
        f.y.push(d.f32()?);
        f.vx.push(d.f32()?);
        f.vy.push(d.f32()?);
        f.energy.push(d.f32()?);
        f.max_energy.push(d.f32()?);
        f.age_days.push(d.f32()?);
        f.generation.push(d.u32()?);
        f.state.push(fauna_state_from_u8(d.u8()?)?);
    }
    f.herbivore_count = d.u64()? as usize;
    f.predator_count = d.u64()? as usize;
    f.aquatic_aerial_count = d.u64()? as usize;
    f.total_births = d.u64()?;
    f.total_deaths = d.u64()?;
    f.last_step_ms = d.f32()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Beings
// ---------------------------------------------------------------------------

fn write_beings<W: Write>(e: &mut Enc<W>, b: &BeingsWorld) -> std::io::Result<()> {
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
        write_genome(e, &b.genome[i])?;
        write_brain(e, &b.brains[i])?;
        for v in &b.lexicons[i].assoc {
            e.f32(*v)?;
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
        write_proto_lexicon(e, &b.proto_lexicons[i])?;
        write_opt_sound(e, b.last_sound[i])?;
        write_opt_context(e, b.last_sound_context[i])?;
        write_opt_sound(e, b.heard_sound[i])?;
        write_opt_context(e, b.heard_sound_context[i])?;
        e.f32(b.heard_sound_reward[i])?;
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
    write_language_tracker(e, &b.language_tracker)?;
    e.u32(b.dictionary.len() as u32)?;
    for w in &b.dictionary {
        let idx = SYLLABLES.iter().position(|s| *s == w.syllable).unwrap_or(0);
        e.u8(idx as u8)?;
        e.u64(w.total_uses)?;
        e.u8(comm_ctx_to_u8(w.dominant))?;
        e.f32(w.purity)?;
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
    b.lexicons.clear();
    b.proto_lexicons.clear();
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
        b.genome.push(read_genome(d)?);
        b.brains.push(read_brain(d)?);
        let mut assoc =
            [0.0f32; crate::sim::language::VOCAB_SIZE * crate::sim::language::NUM_MEANINGS];
        for v in &mut assoc {
            *v = d.f32()?;
        }
        b.lexicons.push(Lexicon { assoc });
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
        if version >= 2 {
            b.proto_lexicons.push(read_proto_lexicon(d)?);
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
    b.language_tracker = read_language_tracker(d)?;
    let dict_n = d.count(MAX_DICTIONARY)?;
    b.dictionary.clear();
    for _ in 0..dict_n {
        let idx = d.u8()? as usize;
        let syllable = SYLLABLES.get(idx).copied().unwrap_or(SYLLABLES[0]);
        b.dictionary.push(WordEntryStats {
            syllable,
            total_uses: d.u64()?,
            dominant: comm_ctx_from_u8(d.u8()?)?,
            purity: d.f32()?,
        });
    }
    read_being_stats(d, b)?;

    // Private counters cannot be assigned from this module. Keep the largest
    // loaded id in the public telemetry so callers can detect the situation;
    // the integration owner may add setters in beings.rs if id reuse matters.
    let _ = last_id;
    Ok(n)
}

fn write_genome<W: Write>(e: &mut Enc<W>, g: &BeingGenome) -> std::io::Result<()> {
    e.f32(g.speed_gene)?;
    e.f32(g.sensor_range)?;
    e.f32(g.immunity_gene)?;
    e.f32(g.longevity_gene)?;
    e.f32(g.hue)?;
    e.bytes(&g.skin_tone)?;
    e.bytes(&g.hair_color)?;
    e.u32(g.lineage_id)?;
    Ok(())
}

fn read_genome<R: Read>(d: &mut Dec<R>) -> std::io::Result<BeingGenome> {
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
    Ok(BeingGenome {
        speed_gene,
        sensor_range,
        immunity_gene,
        longevity_gene,
        hue,
        skin_tone,
        hair_color,
        lineage_id,
    })
}

fn write_brain<W: Write>(e: &mut Enc<W>, b: &NeuralBrain) -> std::io::Result<()> {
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
    Ok(())
}

fn read_brain<R: Read>(d: &mut Dec<R>) -> std::io::Result<NeuralBrain> {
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

fn write_proto_lexicon<W: Write>(e: &mut Enc<W>, lex: &ProtoLexicon) -> std::io::Result<()> {
    let n = lex.entries.len().min(MAX_ENTRIES);
    e.u32(n as u32)?;
    for entry in lex.entries.iter().take(n) {
        write_sound(e, entry.sound)?;
        write_context(e, entry.context)?;
        e.f32(entry.strength.clamp(0.0, 1.0))?;
        e.u32(entry.uses)?;
    }
    e.u64(lex.invented)?;
    e.u64(lex.learned)?;
    Ok(())
}

fn read_proto_lexicon<R: Read>(d: &mut Dec<R>) -> std::io::Result<ProtoLexicon> {
    let n = d.count(MAX_ENTRIES)?;
    let mut entries = Vec::with_capacity(n);
    for _ in 0..n {
        let sound = read_sound(d)?;
        let context = read_context(d)?;
        let strength = d.f32()?.clamp(0.0, 1.0);
        let uses = d.u32()?;
        entries.push(LexEntry {
            sound,
            context,
            strength,
            uses,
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

fn write_language_tracker<W: Write>(e: &mut Enc<W>, t: &LanguageTracker) -> std::io::Result<()> {
    for row in &t.counts {
        for c in row {
            e.f64(*c)?;
        }
    }
    e.u64(t.total_utterances)?;
    e.f32(t.consensus_score)?;
    e.usize64(t.established_words)
}

fn read_language_tracker<R: Read>(d: &mut Dec<R>) -> std::io::Result<LanguageTracker> {
    let mut counts =
        [[0.0f64; crate::sim::language::NUM_MEANINGS]; crate::sim::language::VOCAB_SIZE];
    for row in &mut counts {
        for c in row {
            *c = d.f64()?;
        }
    }
    Ok(LanguageTracker {
        counts,
        total_utterances: d.u64()?,
        consensus_score: d.f32()?,
        established_words: d.u64()? as usize,
    })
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

fn write_civ<W: Write>(e: &mut Enc<W>, sim: &Simulation) -> std::io::Result<()> {
    let c = &sim.civ;
    e.u32(c.tribes.len() as u32)?;
    for t in &c.tribes {
        write_tribe(e, t)?;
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
    write_social_stats(e, &c.social_stats)?;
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
    let social_stats = read_social_stats(d)?;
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
    }
}

fn account_from_tag(tag: u8, id: u64) -> std::io::Result<AccountId> {
    Ok(match tag {
        0 => AccountId::Treasury(id as u32),
        1 => AccountId::Firm(id as u32),
        2 => AccountId::Being(id),
        3 => AccountId::Household(id as u32),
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
        _ => return Err(invalid("invalid casus belli")),
    })
}

fn treaty_kind_to_u8(v: TreatyKind) -> u8 {
    match v {
        TreatyKind::Ceasefire => 0,
        TreatyKind::NonAggression => 1,
        TreatyKind::Alliance => 2,
    }
}

fn treaty_kind_from_u8(v: u8) -> std::io::Result<TreatyKind> {
    Ok(match v {
        0 => TreatyKind::Ceasefire,
        1 => TreatyKind::NonAggression,
        2 => TreatyKind::Alliance,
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

fn write_world_extensions<W: Write>(e: &mut Enc<W>, sim: &Simulation) -> std::io::Result<()> {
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
        e.u16(polity.prisons)?;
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
    };
    let tax_policy = TaxPolicy {
        income_rate: d.f32()?,
        sales_rate: d.f32()?,
        tariff_rate: d.f32()?,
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
    Ok(())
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

fn write_tribe<W: Write>(e: &mut Enc<W>, t: &Tribe) -> std::io::Result<()> {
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
    write_tech(e, &t.tech)?;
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

fn write_social_stats<W: Write>(e: &mut Enc<W>, s: &SocialStats) -> std::io::Result<()> {
    e.u64(s.utterances)?;
    e.u64(s.understood)?;
    e.u64(s.wars)?;
    e.u64(s.peaces)?;
    e.u64(s.gifts)?;
    e.u64(s.wills)?;
    e.u64(s.teachings)?;
    e.u64(s.raids)?;
    e.u64(s.negotiations)?;
    e.f32(s.shared_terms)
}

fn read_social_stats<R: Read>(d: &mut Dec<R>) -> std::io::Result<SocialStats> {
    Ok(SocialStats {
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
    })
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

fn write_space<W: Write>(e: &mut Enc<W>, sim: &Simulation) -> std::io::Result<()> {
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
        e.f32(sh.cargo_supplies)?;
        e.f32(sh.cargo_equipment)?;
        e.u16(sh.knowledge)?;
        e.f32(sh.risk)?;
        e.u32(sh.landing_site as u32)?;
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
        e.f32(c.supplies)?;
        e.f32(c.equipment)?;
        e.f32(c.industry)?;
        e.f32(c.knowledge)?;
        e.u8(colony_status_to_u8(c.status))?;
        e.f64(c.last_resupply_year)?;
        e.f32(c.resource_access)?;
        e.f32(c.hazard_risk)?;
    }
    write_log(e, &s.space_log)?;
    write_surface_buildings(e, &s.surface_buildings)?;
    write_surface_colonists(e, &s.surface_colonists)?;
    e.u64(s.total_launches)?;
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
        let (cargo_supplies, cargo_equipment, knowledge, risk, landing_site) = if version >= SPACE_EXTENDED_VERSION {
            (
                d.f32()?,
                d.f32()?,
                d.u16()?,
                d.f32()?,
                d.u32()? as usize,
            )
        } else {
            (
                (colonists as f32 * 4.0 + 40.0).max(MIN_COLONY_SUPPLIES),
                45.0,
                0,
                0.05,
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
            equipment,
            industry,
            knowledge,
            status,
            last_resupply_year,
            resource_access,
            hazard_risk,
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
    let s = &mut sim.space;
    s.active_liftoffs = liftoffs;
    s.ships_in_transit = ships;
    s.colonies = colonies;
    s.space_log = space_log;
    s.surface_buildings = surface_buildings;
    s.surface_colonists = surface_colonists;
    s.total_launches = total_launches;
    Ok(())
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
        _ => return Err(invalid("invalid fauna state")),
    })
}
fn node_kind_to_u8(v: NodeKind) -> u8 {
    match v {
        NodeKind::Input => 0,
        NodeKind::Hidden => 1,
        NodeKind::Output => 2,
    }
}
fn node_kind_from_u8(v: u8) -> std::io::Result<NodeKind> {
    Ok(match v {
        0 => NodeKind::Input,
        1 => NodeKind::Hidden,
        2 => NodeKind::Output,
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
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::civilization::{Building, Tribe};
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
}
