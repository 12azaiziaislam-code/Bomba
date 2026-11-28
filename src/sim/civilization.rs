use crate::sim::beings::{BeingsWorld, Personality};
use crate::sim::brain::Discovery;
use crate::sim::fauna::SpatialGrid;
use crate::sim::planet::{Biome, Planet, GRID_H, GRID_W};
use crate::ui::pixel_sprites::ReactionEmote;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TechEra {
    StoneAndFire = 0,
    Agriculture = 1,
    Medicine = 2,
    Metallurgy = 3,
    WritingAndSchools = 4,
    Engineering = 5,
    Computing = 6,
    Aerospace = 7,
}

impl TechEra {
    pub fn name(self) -> &'static str {
        match self {
            TechEra::StoneAndFire => "0: Stone & Fire",
            TechEra::Agriculture => "1: Agriculture",
            TechEra::Medicine => "2: Medicine",
            TechEra::Metallurgy => "3: Metallurgy",
            TechEra::WritingAndSchools => "4: Academies",
            TechEra::Engineering => "5: Engineering",
            TechEra::Computing => "6: Computing",
            TechEra::Aerospace => "7: Aerospace",
        }
    }

    pub fn from_discoveries(mask: u16) -> Self {
        if (mask & (Discovery::Rocketry as u16)) != 0 {
            TechEra::Aerospace
        } else if (mask & (Discovery::Computing as u16)) != 0 {
            TechEra::Computing
        } else if (mask & (Discovery::Engineering as u16)) != 0 {
            TechEra::Engineering
        } else if (mask & (Discovery::Writing as u16)) != 0 {
            TechEra::WritingAndSchools
        } else if (mask & (Discovery::Smelting as u16)) != 0 {
            TechEra::Metallurgy
        } else if (mask & (Discovery::Herbalism as u16)) != 0 {
            TechEra::Medicine
        } else if (mask & (Discovery::Agriculture as u16)) != 0 {
            TechEra::Agriculture
        } else {
            TechEra::StoneAndFire
        }
    }
}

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
            Biome::Mountain | Biome::Taiga | Biome::Tundra | Biome::SnowPeak => CultureStyle::Highland,
            Biome::Forest => CultureStyle::Timberland,
            _ => CultureStyle::Verdant,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GovType {
    TribalCouncil,
    Republic,
    Technocracy,
    EmergencyRule,
}

impl GovType {
    pub fn name(self) -> &'static str {
        match self {
            GovType::TribalCouncil => "Tribal Council",
            GovType::Republic => "Elected Republic",
            GovType::Technocracy => "Scientific Technocracy",
            GovType::EmergencyRule => "Emergency Crisis Rule",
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
    Clinic,
    Academy,
    Workshop,
    Lab,
    Market,
    Launchpad,
}

impl BuildingKind {
    pub fn is_home(self) -> bool {
        matches!(self, BuildingKind::Hut | BuildingKind::House | BuildingKind::Estate)
    }

    pub fn home_capacity(self) -> usize {
        match self {
            BuildingKind::Hut => 3,
            BuildingKind::House => 5,
            BuildingKind::Estate => 8,
            _ => 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Building {
    pub id: u32,
    pub kind: BuildingKind,
    pub x: f32,
    pub y: f32,
    pub residents: usize,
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
    /// Real collective discoveries currently alive in citizens + preserved in Academies
    pub known_discoveries: u16,
    pub archived_discoveries: u16,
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
        }
    }

    fn push_log(&mut self, year: f64, msg: String) {
        if self.civ_log.len() >= 28 {
            self.civ_log.pop_front();
        }
        self.civ_log.push_back(format!("[Yr {:.1}] {}", year, msg));
    }

    fn push_trade_log(&mut self, year: f64, msg: String) {
        if self.trade_log.len() >= 28 {
            self.trade_log.pop_front();
        }
        self.trade_log.push_back(format!("[Yr {:.1}] {}", year, msg));
    }

    pub fn step(
        &mut self,
        planet: &mut Planet,
        beings: &mut BeingsWorld,
        dt_days: f32,
        year: f64,
    ) {
        if dt_days <= 0.0 || beings.len() == 0 {
            return;
        }

        // 1. Scan for clusters to found organic Villages
        self.check_cooldown_days -= dt_days;
        if self.check_cooldown_days <= 0.0 && self.tribes.len() < 22 {
            self.check_cooldown_days = 14.0;
            self.try_found_tribe(planet, beings, year);
        }

        // 2. Sync membership & assign Homes inside villages
        for t in &mut self.tribes {
            t.member_count = 0;
            for b in &mut t.buildings {
                b.residents = 0;
            }
        }

        let n = beings.len();
        for i in 0..n {
            if let Some(tid) = beings.tribe_id[i] {
                if let Some(t_idx) = self.tribes.iter().position(|t| t.id == tid) {
                    let dx = SpatialGrid::wrapped_dx(beings.x[i], self.tribes[t_idx].center_x);
                    let dy = beings.y[i] - self.tribes[t_idx].center_y;
                    if dx * dx + dy * dy <= (self.tribes[t_idx].territory_radius * 2.2).powi(2) {
                        self.tribes[t_idx].member_count += 1;
                    } else {
                        beings.tribe_id[i] = None;
                        beings.home_id[i] = None;
                        beings.inside_home[i] = false;
                    }
                } else {
                    beings.tribe_id[i] = None;
                    beings.home_id[i] = None;
                    beings.inside_home[i] = false;
                }
            }

            if beings.tribe_id[i].is_none() {
                for t in &mut self.tribes {
                    let dx = SpatialGrid::wrapped_dx(beings.x[i], t.center_x);
                    let dy = beings.y[i] - t.center_y;
                    if dx * dx + dy * dy <= t.territory_radius * t.territory_radius {
                        beings.tribe_id[i] = Some(t.id);
                        beings.culture[i] = t.culture;
                        t.member_count += 1;
                        beings.add_bio(i, year, format!("Settled in {}", t.name));
                        break;
                    }
                }
            }

            if let Some(tid) = beings.tribe_id[i] {
                if let Some(t) = self.tribes.iter_mut().find(|tr| tr.id == tid) {
                    let mut valid_home = false;
                    if let Some(hid) = beings.home_id[i] {
                        if let Some(b) = t.buildings.iter_mut().find(|bld| bld.id == hid && bld.kind.is_home()) {
                            b.residents += 1;
                            valid_home = true;
                        }
                    }
                    if !valid_home {
                        beings.home_id[i] = None;
                        if let Some(b) = t.buildings.iter_mut().find(|bld| {
                            bld.kind.is_home() && bld.residents < bld.kind.home_capacity()
                        }) {
                            b.residents += 1;
                            beings.home_id[i] = Some(b.id);
                            beings.home_x[i] = b.x;
                            beings.home_y[i] = b.y;
                        }
                    }
                }
            }
        }

        self.tribes.retain(|t| t.member_count > 0);

        let mut logs: Vec<String> = Vec::new();
        let mut new_highest = self.highest_era;

        for t in &mut self.tribes {
            let pop = t.member_count as f32;
            t.territory_radius = (34.0 + pop.sqrt() * 3.6).clamp(34.0, 82.0);

            let mut members: Vec<usize> = Vec::new();
            let mut sick_in_tribe = 0usize;
            let mut hungry_in_tribe = 0usize;
            let mut homeless_count = 0usize;
            let mut sum_complexity = 0.0_f32;
            let mut living_disc_union = 0_u16;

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
                }
            }
            if members.is_empty() {
                continue;
            }
            let avg_comp = sum_complexity / members.len() as f32;

            // Real Cultural Knowledge: if Academies exist, preserve discoveries permanently in books!
            if t.schools > 0 {
                t.archived_discoveries |= living_disc_union;
            }
            let prev_era = t.era;
            t.known_discoveries = living_disc_union | t.archived_discoveries;
            t.era = TechEra::from_discoveries(t.known_discoveries);
            if t.era > new_highest {
                new_highest = t.era;
            }
            if t.era > prev_era {
                logs.push(format!("{} reached Era {}!", t.name, t.era.name()));
            } else if t.era < prev_era {
                logs.push(format!("⚠ Dark Age in {} (lost unarchived knowledge!)", t.name));
            }

            // Emergent Citizen Roles & Real Physical Academy Schooling Assignments
            let school_pos = t
                .buildings
                .iter()
                .find(|b| b.kind == BuildingKind::Academy)
                .map(|b| (b.x, b.y));
            for &m_idx in &members {
                beings.era[m_idx] = t.era;
                if let Some((ax, ay)) = school_pos {
                    beings.has_school_target[m_idx] = true;
                    beings.school_x[m_idx] = ax;
                    beings.school_y[m_idx] = ay;
                    beings.school_archive_mask[m_idx] = t.archived_discoveries;
                } else {
                    beings.has_school_target[m_idx] = false;
                    beings.school_archive_mask[m_idx] = 0;
                }
                let disc = beings.discoveries[m_idx];
                beings.role[m_idx] = if beings.carried_mats[m_idx] > 2.5 || beings.build_intent[m_idx] {
                    CitizenRole::Builder
                } else if (disc & (Discovery::Herbalism as u16)) != 0 && sick_in_tribe > 0 {
                    CitizenRole::Healer
                } else if beings.studying_at_school[m_idx]
                    || beings.education_level[m_idx] > 0.45
                    || disc.count_ones() >= 3
                    || beings.personality[m_idx] == Personality::Curious
                {
                    CitizenRole::Scholar
                } else {
                    CitizenRole::Forager
                };
            }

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
                if beings.food_inv[m_idx] > 4.0 {
                    let f_dep = beings.food_inv[m_idx] * 0.50;
                    beings.food_inv[m_idx] -= f_dep;
                    food_income += f_dep;
                    beings.wealth[m_idx] += f_dep * 0.20;
                }
                if beings.role[m_idx] == CitizenRole::Forager {
                    food_income += 0.35 * era_mult * dt_days;
                }
            }

            if t.farms > 0 {
                let farm_yield = (t.farms as f32) * 1.1 * era_mult * dt_days;
                food_income += farm_yield;
                let cx = t.center_x as i32;
                let cy = t.center_y as i32;
                for oy in -6..=6 {
                    let ty = (cy + oy).clamp(0, (GRID_H - 1) as i32) as usize;
                    for ox in -6..=6 {
                        let tx = (cx + ox).rem_euclid(GRID_W as i32) as usize;
                        let pidx = ty * GRID_W + tx;
                        if !planet.biome[pidx].is_water() {
                            planet.biomass[pidx] = (planet.biomass[pidx] + 0.025 * dt_days).min(1.0);
                        }
                    }
                }
            }
            t.food_stock = (t.food_stock + food_income * t.tax_rate).min(4000.0);

            // Real Manufacturing: Workshops & Labs convert Wood + Ore -> Finished Goods!
            if t.workshops > 0 || t.labs > 0 {
                let cap = (t.workshops as f32 * 1.45 + t.labs as f32 * 2.5)
                    * (1.0 + t.era as usize as f32 * 0.22)
                    * dt_days;
                let use_w = (cap * 0.55).min(t.wood_stock);
                let use_o = (cap * 0.45).min(t.ore_stock);
                let mut crafted = (use_w + use_o) * 1.2;
                t.wood_stock -= use_w;
                t.ore_stock -= use_o;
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
                    if let Some(&b_idx) = members
                        .iter()
                        .find(|&&m| beings.goods_inv[m] < 4.0 && beings.role[m] == CitizenRole::Builder)
                    {
                        beings.goods_inv[b_idx] = (beings.goods_inv[b_idx] + crafted.min(1.5)).min(12.0);
                    }
                }
            }
            if t.markets > 0 {
                t.food_stock = (t.food_stock + (t.markets as f32) * 0.28 * dt_days).min(4000.0);
                t.approval = (t.approval + 0.002 * t.markets as f32 * dt_days).min(0.99);
            }

            // Welfare & Tool Crafting (only if citizen/tribe knows FlintTools or Smelting!)
            let healer_power = members.iter().filter(|&&m| beings.role[m] == CitizenRole::Healer).count() as f32
                + (t.clinics as f32) * 2.5;
            let can_craft_tools = (t.known_discoveries & ((Discovery::FlintTools as u16) | (Discovery::Smelting as u16))) != 0;

            for &m_idx in &members {
                if beings.energy[m_idx] < beings.max_energy[m_idx] * 0.48 && t.food_stock > 2.0 {
                    let ration = (18.0 * dt_days).min(t.food_stock);
                    t.food_stock -= ration;
                    beings.energy[m_idx] = (beings.energy[m_idx] + ration * 1.15).min(beings.max_energy[m_idx]);
                }
                if beings.infection_strain[m_idx].is_some() && healer_power > 0.5 && t.clinics > 0 {
                    beings.infection_days[m_idx] -= healer_power * 0.45 * dt_days;
                }
                if can_craft_tools && !beings.has_tool[m_idx] && t.materials >= 4.0 {
                    t.materials -= 4.0;
                    beings.has_tool[m_idx] = true;
                    t.tools_crafted += 1;
                    self.total_tools_crafted += 1;
                }
            }

            // AUTONOMOUS NEURAL BUILDING: Citizens with `build_intent == true` construct what THEY know!
            for &m_idx in &members {
                if !beings.build_intent[m_idx] {
                    continue;
                }
                let disc = beings.discoveries[m_idx];
                let mut built_kind: Option<BuildingKind> = None;

                let has_shelter = (disc & (Discovery::ShelterCraft as u16)) != 0;
                let has_masonry = (disc & (Discovery::Masonry as u16)) != 0;
                let has_arch = (disc & (Discovery::Architecture as u16)) != 0;
                let has_agri = (disc & (Discovery::Agriculture as u16)) != 0;
                let has_herb = (disc & (Discovery::Herbalism as u16)) != 0;
                let has_writ = (disc & (Discovery::Writing as u16)) != 0;
                let has_smelt = (disc & (Discovery::Smelting as u16)) != 0;
                let has_comp = (disc & (Discovery::Computing as u16)) != 0;
                let has_rocket = (disc & (Discovery::Rocketry as u16)) != 0;

                let home_count = t.buildings.iter().filter(|b| b.kind.is_home()).count();

                // Check if citizen upgrades an existing Hut -> House -> Estate first
                if has_masonry || has_arch {
                    if let Some(bld) = t.buildings.iter_mut().find(|b| {
                        (b.kind == BuildingKind::Hut && has_masonry && t.materials >= 10.0)
                            || (b.kind == BuildingKind::House && has_arch && t.materials >= 16.0)
                    }) {
                        if bld.kind == BuildingKind::Hut {
                            t.materials -= 10.0;
                            bld.kind = BuildingKind::House;
                        } else {
                            t.materials -= 16.0;
                            bld.kind = BuildingKind::Estate;
                        }
                        beings.carried_mats[m_idx] = (beings.carried_mats[m_idx] - 4.0).max(0.0);
                        beings.trigger_emote(m_idx, ReactionEmote::Build, 3.0);
                        beings.brains[m_idx].apply_reward(0.45);
                        continue;
                    }
                }

                // Otherwise pick what structure this citizen knows how to build!
                if has_rocket && !t.has_launchpad && t.materials >= 80.0 {
                    t.materials -= 80.0;
                    t.has_launchpad = true;
                    built_kind = Some(BuildingKind::Launchpad);
                } else if homeless_count > 0 && has_shelter && home_count < 64 && beings.carried_mats[m_idx] + t.materials >= 12.0 {
                    let take = beings.carried_mats[m_idx].min(12.0);
                    beings.carried_mats[m_idx] -= take;
                    t.materials = (t.materials - (12.0 - take)).max(0.0);
                    built_kind = Some(if has_arch { BuildingKind::Estate } else if has_masonry { BuildingKind::House } else { BuildingKind::Hut });
                    self.total_homes_built += 1;
                    homeless_count = homeless_count.saturating_sub(3);
                } else if has_agri && t.farms < 8 && t.materials >= 16.0 && (t.policy == TribePolicy::FocusFoodAndFarms || t.farms == 0) {
                    t.materials -= 16.0;
                    t.farms += 1;
                    built_kind = Some(BuildingKind::FarmPlot);
                } else if has_herb && t.clinics < 4 && t.materials >= 20.0 && (t.policy == TribePolicy::FocusDefenseAndMedicine || t.clinics == 0) {
                    t.materials -= 20.0;
                    t.clinics += 1;
                    built_kind = Some(BuildingKind::Clinic);
                } else if has_writ && t.schools < 4 && t.materials >= 24.0 {
                    t.materials -= 24.0;
                    t.schools += 1;
                    built_kind = Some(BuildingKind::Academy);
                } else if has_smelt && t.workshops < 4 && t.materials >= 26.0 {
                    t.materials -= 26.0;
                    t.workshops += 1;
                    built_kind = Some(BuildingKind::Workshop);
                } else if (has_agri || has_writ) && t.markets < 3 && t.materials >= 18.0 && (t.farms > 0 || t.schools > 0) {
                    t.materials -= 18.0;
                    t.markets += 1;
                    built_kind = Some(BuildingKind::Market);
                } else if has_comp && t.labs < 3 && t.materials >= 35.0 {
                    t.materials -= 35.0;
                    t.labs += 1;
                    built_kind = Some(BuildingKind::Lab);
                }

                if let Some(bk) = built_kind {
                    if let Some((bx, by)) = find_build_spot(planet, t, &mut self.rng) {
                        let bid = self.next_building_id;
                        self.next_building_id += 1;
                        t.buildings.push(Building { id: bid, kind: bk, x: bx, y: by, residents: 0 });
                        beings.trigger_emote(m_idx, ReactionEmote::Build, 3.2);
                        beings.brains[m_idx].apply_reward(0.65);
                        if bk == BuildingKind::Launchpad {
                            logs.push(format!("🚀 {}'s engineers built an Orbital Launchpad!", t.name));
                        } else if matches!(bk, BuildingKind::Academy | BuildingKind::Lab | BuildingKind::Clinic | BuildingKind::Market | BuildingKind::Workshop) {
                            logs.push(format!("{} citizen #{} built {:?}", t.name, beings.ids[m_idx], bk));
                        }
                    }
                }
            }

            // Elections (driven by citizen Personality + crisis + neural traits!)
            let hunger_ratio = hungry_in_tribe as f32 / members.len() as f32;
            let sick_ratio = sick_in_tribe as f32 / members.len() as f32;
            let target_approval = (0.92 - hunger_ratio * 0.6 - sick_ratio * 0.5).clamp(0.15, 0.98);
            t.approval = t.approval * 0.96 + target_approval * 0.04;

            t.election_timer_days -= dt_days;
            if t.election_timer_days <= 0.0 {
                t.election_timer_days = 140.0;
                self.total_elections_held += 1;

                let mut best_scholar = (members[0], -1.0_f32);
                let mut best_provider = (members[0], -1.0_f32);
                let mut best_protector = (members[0], -1.0_f32);

                for &m_idx in &members {
                    let s_score = beings.brains[m_idx].complexity_score() + beings.discoveries[m_idx].count_ones() as f32 * 3.0;
                    if s_score > best_scholar.1 {
                        best_scholar = (m_idx, s_score);
                    }
                    let f_score = beings.food_eaten[m_idx] + beings.offspring_count[m_idx] as f32 * 2.0;
                    if f_score > best_provider.1 {
                        best_provider = (m_idx, f_score);
                    }
                    let p_score = beings.prey_hunted[m_idx] as f32 * 4.0 + beings.genome[m_idx].immunity_gene * 10.0;
                    if p_score > best_protector.1 {
                        best_protector = (m_idx, p_score);
                    }
                }

                let mut v_prov = 0u32;
                let mut v_schol = 0u32;
                let mut v_prot = 0u32;

                for &m_idx in &members {
                    let pers_prov = if beings.personality[m_idx] == Personality::Industrious { 1.4 } else { 0.0 };
                    let pers_prot = if matches!(beings.personality[m_idx], Personality::Brave | Personality::Cautious) { 1.4 } else { 0.0 };
                    let pers_schol = if beings.personality[m_idx] == Personality::Curious { 1.4 } else { 0.0 };

                    let w_prov = 1.1 + pers_prov + hunger_ratio * 4.0 + if beings.energy[m_idx] < 60.0 { 1.5 } else { 0.0 };
                    let w_prot = 0.9 + pers_prot + sick_ratio * 4.5 + if beings.infection_strain[m_idx].is_some() { 1.8 } else { 0.0 };
                    let w_schol = 0.8 + pers_schol + (beings.brains[m_idx].hidden_count() as f32 * 0.15) + if hunger_ratio < 0.18 && sick_ratio < 0.15 { 0.8 } else { 0.0 };

                    if w_prov >= w_prot && w_prov >= w_schol {
                        v_prov += 1;
                    } else if w_prot >= w_prov && w_prot >= w_schol {
                        v_prot += 1;
                    } else {
                        v_schol += 1;
                    }
                }

                let (winner_idx, winner_arch, new_policy) = if v_prot >= v_prov && v_prot >= v_schol {
                    (best_protector.0, "Protector", TribePolicy::FocusDefenseAndMedicine)
                } else if v_prov >= v_schol {
                    (best_provider.0, "Provider", TribePolicy::FocusFoodAndFarms)
                } else if t.era >= TechEra::Engineering {
                    (best_scholar.0, "Scholar", TribePolicy::FocusIndustryAndSpace)
                } else {
                    (best_scholar.0, "Scholar", TribePolicy::FocusResearchAndSchools)
                };

                t.leader_id = Some(beings.ids[winner_idx]);
                t.policy = new_policy;
                t.tax_rate = if t.approval < 0.45 { 0.42 } else { 0.62 };
                if sick_ratio > 0.45 || hunger_ratio > 0.55 {
                    t.gov_type = GovType::EmergencyRule;
                } else if t.era >= TechEra::Computing && avg_comp > 20.0 {
                    t.gov_type = GovType::Technocracy;
                } else if t.era >= TechEra::WritingAndSchools {
                    t.gov_type = GovType::Republic;
                } else {
                    t.gov_type = GovType::TribalCouncil;
                }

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
        }

        self.highest_era = new_highest;
        for msg in logs {
            self.push_log(year, msg);
        }

        // 3. Inter-Village Trade Caravans traveling across Earth roads!
        self.step_caravans(planet, dt_days, year);
    }

    fn step_caravans(&mut self, planet: &mut Planet, dt_days: f32, year: f64) {
        let mut arrived: Vec<TradeCaravan> = Vec::new();
        let mut kept: Vec<TradeCaravan> = Vec::with_capacity(self.caravans.len());

        for mut c in self.caravans.drain(..) {
            if let Some(dest) = self.tribes.iter().find(|t| t.id == c.to_tribe) {
                let dx = SpatialGrid::wrapped_dx(c.x, dest.center_x);
                let dy = dest.center_y - c.y;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist < 9.0 {
                    arrived.push(c);
                } else {
                    let speed = 13.5 * dt_days.min(0.6);
                    c.vx = (dx / dist) * speed;
                    c.vy = (dy / dist) * speed;
                    c.x = (c.x + c.vx).rem_euclid(GRID_W as f32);
                    c.y = (c.y + c.vy).clamp(10.0, (GRID_H - 11) as f32);
                    c.walk_phase = (c.walk_phase + dt_days * 7.5).rem_euclid(std::f32::consts::TAU);
                    planet.wear_road_at(c.x, c.y);
                    kept.push(c);
                }
            }
        }
        self.caravans = kept;

        for c in arrived {
            if let Some(dest) = self.tribes.iter_mut().find(|t| t.id == c.to_tribe) {
                match c.cargo {
                    TradeCargo::Food => dest.food_stock = (dest.food_stock + c.amount).min(4000.0),
                    TradeCargo::Ore => {
                        dest.ore_stock = (dest.ore_stock + c.amount).min(4000.0);
                        dest.materials = (dest.materials + c.amount * 0.5).min(4000.0);
                    }
                    TradeCargo::Goods => dest.goods_stock = (dest.goods_stock + c.amount).min(4000.0),
                }
                if c.knowledge_bit != 0 {
                    dest.known_discoveries |= c.knowledge_bit;
                    if dest.schools > 0 {
                        dest.archived_discoveries |= c.knowledge_bit;
                    }
                }
            }
            if let Some(src) = self.tribes.iter_mut().find(|t| t.id == c.from_tribe) {
                src.food_stock = (src.food_stock + 4.5).min(4000.0);
                src.goods_stock = (src.goods_stock + 2.5).min(4000.0);
            }
            self.total_caravan_trades += 1;
            self.push_trade_log(
                year,
                format!("Caravan: {} -> {} delivered {:.0} {}", c.from_name, c.to_name, c.amount, c.cargo.name()),
            );
        }

        self.caravan_spawn_cooldown -= dt_days;
        if self.caravan_spawn_cooldown <= 0.0 && self.tribes.len() >= 2 && self.caravans.len() < 12 {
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
            let mut chosen: Option<(TradeCargo, f32)> = None;
            {
                let src = &mut self.tribes[a_idx];
                if src.goods_stock >= 16.0 {
                    src.goods_stock -= 10.0;
                    chosen = Some((TradeCargo::Goods, 12.0));
                } else if src.ore_stock >= 14.0 {
                    src.ore_stock -= 9.0;
                    chosen = Some((TradeCargo::Ore, 11.0));
                } else if src.food_stock >= 20.0 {
                    src.food_stock -= 10.0;
                    chosen = Some((TradeCargo::Food, 12.0));
                }
            }
            if let Some((cargo, amount)) = chosen {
                let diff = fdisc & !tdisc;
                let kbit = if diff != 0 { 1u16 << diff.trailing_zeros() } else { 0 };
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
                });
            }
        }
    }

    fn try_found_tribe(&mut self, planet: &Planet, beings: &mut BeingsWorld, year: f64) {
        let n = beings.len();
        if n < 12 {
            return;
        }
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

            if cluster.len() >= 8 {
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
                buildings.push(Building {
                    id: hearth_id,
                    kind: BuildingKind::Hearth,
                    x: cx,
                    y: cy,
                    residents: 0,
                });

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
                    center_x: cx,
                    center_y: cy,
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
                    era: TechEra::from_discoveries(init_disc),
                    tools_crafted: 0,
                    buildings,
                    farms: 0,
                    clinics: 0,
                    schools: 0,
                    workshops: 0,
                    labs: 0,
                    markets: 0,
                    has_launchpad: false,
                });
                self.push_log(year, format!("Village '{}' ({}) founded", name, culture.name()));
                break;
            }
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
}

fn find_build_spot(planet: &Planet, tribe: &Tribe, rng: &mut StdRng) -> Option<(f32, f32)> {
    for _ in 0..24 {
        let ang = rng.gen_range(0.0..std::f32::consts::TAU);
        let dist = rng.gen_range(8.0..(tribe.territory_radius * 0.82).max(16.0));
        let bx = (tribe.center_x + ang.cos() * dist).rem_euclid(GRID_W as f32);
        let by = (tribe.center_y + ang.sin() * dist).clamp(12.0, (GRID_H - 13) as f32);
        if planet.is_water_at(bx, by) {
            continue;
        }
        let overlap = tribe.buildings.iter().any(|b| {
            let dx = SpatialGrid::wrapped_dx(bx, b.x);
            let dy = by - b.y;
            dx * dx + dy * dy < 30.0
        });
        if !overlap {
            return Some((bx, by));
        }
    }
    None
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
