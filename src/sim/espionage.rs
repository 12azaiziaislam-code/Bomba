//! Espionage as an emergent consequence of skill, personality and
//! institutions.
//!
//! There are no scripted missions here. Every infiltration begins because a
//! real citizen has the education, curiosity and opportunity to become an
//! agent. Agents pick a neighbouring settlement whose workshops, academies or
//! libraries hold something their own people lack. They travel, observe,
//! memorise a technique or physically carry off a volume. Every action leaves
//! traces, and a caught agent becomes a public accusation with a real trust
//! cost between two settlements.
//!
//! The system deliberately keeps knowledge physical: a stolen book keeps the
//! language snapshot of the people who wrote it, so the thief must still
//! decipher it. "Knowledge theft" is the narrower case of watching a working
//! process closely enough to reproduce it.
use crate::sim::beings::{BeingsWorld, Personality};
use crate::sim::brain::Discovery;
use crate::sim::civilization::{BuildingKind, GovType, TechEra, Tribe, TribePolicy};
use crate::sim::fauna::SpatialGrid;
use crate::sim::knowledge::KnowledgeWorld;
use crate::sim::social::TribeRelation;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::VecDeque;

/// No settlement maintains more than a small covert network.
pub const MAX_AGENTS_PER_TRIBE: usize = 2;
/// Children do not become agents.
pub const AGENT_MIN_AGE_DAYS: f32 = 18.0;
/// How often the institutions of a settlement can produce a new agent.
pub const RECRUIT_INTERVAL_DAYS: f32 = 12.0;
/// A suspicion meter of 1.0 is enough for a public accusation.
pub const DETECTION_THRESHOLD: f32 = 1.0;
/// Agents who survive this long quietly come home.
pub const MAX_AGENT_DAYS: f32 = 95.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpyState {
    Traveling,
    Observing,
    Stealing,
    Exfiltrating,
    Detected,
}

impl SpyState {
    pub fn name(self) -> &'static str {
        match self {
            SpyState::Traveling => "Traveling",
            SpyState::Observing => "Observing",
            SpyState::Stealing => "Stealing",
            SpyState::Exfiltrating => "Exfiltrating",
            SpyState::Detected => "Detected",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpyIncidentKind {
    Recruited,
    KnowledgeStolen,
    BookStolen,
    Caught,
    Accused,
    WarDeclared,
}

impl SpyIncidentKind {
    pub fn name(self) -> &'static str {
        match self {
            SpyIncidentKind::Recruited => "Agent recruited",
            SpyIncidentKind::KnowledgeStolen => "Knowledge stolen",
            SpyIncidentKind::BookStolen => "Volume stolen",
            SpyIncidentKind::Caught => "Agent caught",
            SpyIncidentKind::Accused => "Public accusation",
            SpyIncidentKind::WarDeclared => "War declared",
        }
    }
}

/// One living covert agent. The being keeps its normal identity and home;
/// the agent position is the covert itinerary, not a teleport of the citizen.
#[derive(Clone, Debug)]
pub struct SpyAgent {
    pub id: u32,
    pub being_id: u64,
    pub name: String,
    pub origin_tribe: u32,
    pub target_tribe: u32,
    pub target_building_id: u32,
    pub state: SpyState,
    /// Tradecraft: derived from education, neural complexity and personality.
    pub skill: f32,
    /// Ability to pass as a local, degraded by repeated risky actions.
    pub cover: f32,
    /// Target settlement's accumulated suspicion of this agent.
    pub suspicion: f32,
    pub days_active: f32,
    pub action_cooldown: f32,
    pub x: f32,
    pub y: f32,
    pub stolen_discoveries: u16,
    pub books_stolen: u32,
    pub last_note: String,
}

impl SpyAgent {
    pub fn is_active(&self) -> bool {
        self.state != SpyState::Detected
    }
}

#[derive(Clone, Debug)]
pub struct SpyIncident {
    pub id: u32,
    pub day: f64,
    pub origin_tribe: u32,
    pub target_tribe: u32,
    pub agent_name: String,
    pub kind: SpyIncidentKind,
    pub trust_delta: f32,
    pub detail: String,
}

#[derive(Clone, Debug, Default)]
pub struct EspionageReport {
    pub events: Vec<String>,
    pub agents_recruited: u32,
    pub agents_lost: u32,
    pub books_stolen: u32,
    pub knowledge_stolen: u16,
    pub agents_caught: u32,
    pub accusations: u32,
}

pub struct EspionageSystem {
    pub agents: Vec<SpyAgent>,
    pub incidents: Vec<SpyIncident>,
    pub log: VecDeque<String>,
    pub total_agents: u64,
    pub total_thefts: u64,
    pub total_books_stolen: u64,
    pub total_knowledge_stolen: u64,
    pub total_detections: u64,
    pub total_accusations: u64,
    pub total_wars_from_spying: u64,
    next_agent_id: u32,
    next_incident_id: u32,
    recruit_cooldown: f32,
    rng: StdRng,
}

impl EspionageSystem {
    pub fn new(seed: u64) -> Self {
        Self {
            agents: Vec::new(),
            incidents: Vec::new(),
            log: VecDeque::with_capacity(48),
            total_agents: 0,
            total_thefts: 0,
            total_books_stolen: 0,
            total_knowledge_stolen: 0,
            total_detections: 0,
            total_accusations: 0,
            total_wars_from_spying: 0,
            next_agent_id: 1,
            next_incident_id: 1,
            recruit_cooldown: 7.0,
            rng: StdRng::seed_from_u64(seed ^ 0x5EED_5EED),
        }
    }

    pub fn active_agents(&self) -> impl Iterator<Item = &SpyAgent> {
        self.agents.iter().filter(|a| a.is_active())
    }

    pub fn agents_for_origin(&self, tribe_id: u32) -> impl Iterator<Item = &SpyAgent> {
        self.agents
            .iter()
            .filter(move |a| a.origin_tribe == tribe_id)
    }

    pub fn agents_for_target(&self, tribe_id: u32) -> impl Iterator<Item = &SpyAgent> {
        self.agents
            .iter()
            .filter(move |a| a.target_tribe == tribe_id)
    }

    pub fn agents_at_building(&self, building_id: u32) -> impl Iterator<Item = &SpyAgent> {
        self.agents
            .iter()
            .filter(move |a| a.target_building_id == building_id && a.is_active())
    }

    pub fn agent_for_being(&self, being_id: u64) -> Option<&SpyAgent> {
        self.agents.iter().find(|a| a.being_id == being_id)
    }

    pub fn recent_incidents(&self, limit: usize) -> impl Iterator<Item = &SpyIncident> {
        self.incidents.iter().rev().take(limit)
    }

    fn note(&mut self, year: f64, msg: String) {
        if self.log.len() >= 48 {
            self.log.pop_front();
        }
        self.log.push_back(format!("[Yr {:.1}] {}", year, msg));
    }

    fn record_incident(
        &mut self,
        day: f64,
        origin_tribe: u32,
        target_tribe: u32,
        agent_name: &str,
        kind: SpyIncidentKind,
        trust_delta: f32,
        detail: String,
    ) {
        let id = self.next_incident_id;
        self.next_incident_id += 1;
        self.incidents.push(SpyIncident {
            id,
            day,
            origin_tribe,
            target_tribe,
            agent_name: agent_name.to_string(),
            kind,
            trust_delta,
            detail,
        });
        if self.incidents.len() > 96 {
            self.incidents.remove(0);
        }
    }

    /// Institutional covert capacity. Academies, labs, markets and a
    /// research-oriented government create the recruiters, forgers and safe
    /// houses that make sustained espionage possible.
    pub fn intelligence_capacity(t: &Tribe) -> f32 {
        let mut c = 0.03 + t.era as usize as f32 * 0.055;
        if t.schools > 0 {
            c += 0.10;
        }
        if t.labs > 0 {
            c += 0.09;
        }
        if t.markets > 0 {
            c += 0.035;
        }
        c += match t.gov_type {
            GovType::TribalCouncil => 0.0,
            GovType::Chiefdom => 0.02,
            GovType::Kingdom => 0.04,
            GovType::Empire => 0.06,
            GovType::Republic => 0.07,
            GovType::Technocracy => 0.15,
            GovType::EmergencyRule => 0.11,
            GovType::Chiefdom => 0.03,
            GovType::Kingdom => 0.06,
            GovType::Empire => 0.10,
        };
        if t.policy == TribePolicy::FocusResearchAndSchools {
            c += 0.055;
        }
        if t.era >= TechEra::WritingAndSchools && t.schools == 0 {
            c += 0.02;
        }
        c.clamp(0.0, 0.95)
    }

    /// The target's ability to notice an outsider: era, schools, labs and a
    /// technocratic or emergency state all matter.
    pub fn counterintelligence(t: &Tribe) -> f32 {
        let mut s = 0.06 + t.era as usize as f32 * 0.055;
        if t.schools > 0 {
            s += 0.075;
        }
        if t.labs > 0 {
            s += 0.10;
        }
        s += match t.gov_type {
            GovType::TribalCouncil => 0.0,
            GovType::Chiefdom => 0.03,
            GovType::Kingdom => 0.06,
            GovType::Empire => 0.09,
            GovType::Republic => 0.09,
            GovType::Technocracy => 0.16,
            GovType::EmergencyRule => 0.12,
            GovType::Chiefdom => 0.02,
            GovType::Kingdom => 0.05,
            GovType::Empire => 0.09,
        };
        if t.policy == TribePolicy::FocusDefenseAndMedicine {
            s += 0.035;
        }
        s += (t.member_count as f32 / 260.0).min(0.10);
        s.clamp(0.05, 0.95)
    }

    /// Individual aptitude comes from actual skill proxies, not a job title.
    /// Curiosity motivates, caution protects, sociability blends in and
    /// industriousness contributes patience.
    pub fn spy_aptitude(beings: &BeingsWorld, idx: usize) -> f32 {
        let personality = match beings.personality[idx] {
            Personality::Curious => 0.88,
            Personality::Social => 0.70,
            Personality::Cautious => 0.67,
            Personality::Brave => 0.62,
            Personality::Industrious => 0.54,
        };
        let education = beings.education_level[idx].clamp(0.0, 1.0);
        let complexity = (beings.brains[idx].complexity_score() / 32.0).clamp(0.0, 1.0);
        (personality * 0.32 + education * 0.43 + complexity * 0.25).clamp(0.03, 1.0)
    }

    fn cover_bonus(personality: Personality) -> f32 {
        match personality {
            Personality::Social => 0.10,
            Personality::Cautious => 0.12,
            Personality::Curious => 0.03,
            Personality::Brave => 0.01,
            Personality::Industrious => 0.04,
        }
    }

    fn choose_target(
        tribes: &[Tribe],
        origin_index: usize,
        knowledge: &KnowledgeWorld,
    ) -> Option<usize> {
        let origin = &tribes[origin_index];
        let mut best: Option<(usize, f32)> = None;
        for (ti, target) in tribes.iter().enumerate() {
            if ti == origin_index {
                continue;
            }
            let has_place = target.buildings.iter().any(|b| b.construction_left <= 0.0);
            if !has_place {
                continue;
            }
            let gap = (target.known_discoveries & !origin.known_discoveries).count_ones() as f32
                + (target.archived_discoveries & !origin.archived_discoveries).count_ones() as f32
                    * 0.5;
            let books = knowledge.volumes(target.id) as f32;
            let distance = {
                let dx = SpatialGrid::wrapped_dx(origin.center_x, target.center_x);
                let dy = target.center_y - origin.center_y;
                (dx * dx + dy * dy).sqrt()
            };
            let score = 2.0 + gap * 5.5 + books.min(12.0) * 0.25 - distance * 0.015;
            if score <= 0.0 {
                continue;
            }
            if best.map(|(_, s)| score > s).unwrap_or(true) {
                best = Some((ti, score));
            }
        }
        best.map(|(i, _)| i)
    }

    fn pick_target_building(
        target: &Tribe,
        knowledge: &KnowledgeWorld,
        rng: &mut StdRng,
    ) -> Option<u32> {
        let mut candidates: Vec<(u32, f32)> = target
            .buildings
            .iter()
            .filter(|b| b.construction_left <= 0.0)
            .map(|b| {
                let library = knowledge.library_at_building(b.id).is_some();
                let weight = match b.kind {
                    BuildingKind::Academy => 8.0,
                    BuildingKind::Lab => 7.0,
                    BuildingKind::Workshop => 4.0,
                    BuildingKind::Market => 3.0,
                    BuildingKind::Hearth => 2.0,
                    BuildingKind::Clinic => 2.5,
                    _ => 0.8,
                } + if library { 3.0 } else { 0.0 };
                (b.id, weight)
            })
            .collect();
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top = candidates.len().min(3);
        Some(candidates[rng.gen_range(0..top)].0)
    }

    /// Try to create one agent from the best available citizen. This is
    /// public so tests and future institutions can drive recruitment without
    /// introducing scripted mission data.
    pub fn try_recruit(
        &mut self,
        tribes: &[Tribe],
        knowledge: &KnowledgeWorld,
        beings: &BeingsWorld,
        year: f64,
    ) -> Option<u32> {
        if tribes.len() < 2 || beings.len() == 0 {
            return None;
        }
        let mut best: Option<(usize, usize, f32, usize, f32)> = None;
        for (oi, origin) in tribes.iter().enumerate() {
            if self
                .agents
                .iter()
                .filter(|a| a.origin_tribe == origin.id)
                .count()
                >= MAX_AGENTS_PER_TRIBE
            {
                continue;
            }
            let capacity = Self::intelligence_capacity(origin);
            let Some(ti) = Self::choose_target(tribes, oi, knowledge) else {
                continue;
            };
            let target = &tribes[ti];
            for i in 0..beings.len() {
                if beings.tribe_id[i] != Some(origin.id) || beings.age_days[i] < AGENT_MIN_AGE_DAYS
                {
                    continue;
                }
                if self.agent_for_being(beings.ids[i]).is_some() {
                    continue;
                }
                let aptitude = Self::spy_aptitude(beings, i);
                if aptitude < 0.16 {
                    continue;
                }
                let curiosity = if beings.personality[i] == Personality::Curious {
                    0.16
                } else {
                    0.0
                };
                let gap =
                    (target.known_discoveries & !origin.known_discoveries).count_ones() as f32;
                let at_war = false; // relations are resolved by the caller's step
                let motivation = (0.18
                    + capacity * 0.45
                    + curiosity
                    + gap.min(7.0) * 0.035
                    + if at_war { 0.10 } else { 0.0 })
                .clamp(0.0, 1.0);
                let score = aptitude * 0.62 + motivation * 0.30 + capacity * 0.18;
                if best.map(|(_, _, s, _, _)| score > s).unwrap_or(true) {
                    best = Some((oi, i, score, ti, capacity));
                }
            }
        }
        let Some((oi, candidate, score, ti, capacity)) = best else {
            return None;
        };
        let chance = (0.06 + capacity * 0.32 + score * 0.34).clamp(0.04, 0.92);
        if !self.rng.gen_bool(chance as f64) {
            return None;
        }

        let origin = &tribes[oi];
        let target = &tribes[ti];
        let target_building_id = Self::pick_target_building(target, knowledge, &mut self.rng)?;
        let aptitude = Self::spy_aptitude(beings, candidate);
        let skill = (0.16 + aptitude * 0.62 + capacity * 0.22).clamp(0.08, 0.98);
        let cover = (0.20
            + aptitude * 0.30
            + capacity * 0.25
            + Self::cover_bonus(beings.personality[candidate]) * 0.55)
            .clamp(0.08, 0.94);
        let id = self.next_agent_id;
        self.next_agent_id += 1;
        let agent = SpyAgent {
            id,
            being_id: beings.ids[candidate],
            name: beings.names[candidate].clone(),
            origin_tribe: origin.id,
            target_tribe: target.id,
            target_building_id,
            state: SpyState::Traveling,
            skill,
            cover,
            suspicion: 0.0,
            days_active: 0.0,
            action_cooldown: 2.0 + self.rng.gen_range(0.0..4.0),
            x: origin.center_x,
            y: origin.center_y,
            stolen_discoveries: 0,
            books_stolen: 0,
            last_note: "Preparing cover".to_string(),
        };
        self.note(
            year,
            format!(
                "🕵 {} recruited {} (skill {:.0}%, cover {:.0}%) to observe {}",
                origin.name,
                agent.name,
                skill * 100.0,
                cover * 100.0,
                target.name
            ),
        );
        self.record_incident(
            year * 365.25,
            origin.id,
            target.id,
            &agent.name,
            SpyIncidentKind::Recruited,
            0.0,
            format!("agent emerged from education, personality and institutions"),
        );
        self.total_agents += 1;
        self.agents.push(agent);
        Some(id)
    }

    #[allow(clippy::too_many_arguments)]
    fn attempt_book_theft(
        &mut self,
        agent: &mut SpyAgent,
        origin_index: usize,
        target_index: usize,
        tribes: &[Tribe],
        knowledge: &mut KnowledgeWorld,
        year: f64,
        report: &mut EspionageReport,
    ) -> bool {
        let origin = &tribes[origin_index];
        let target = &tribes[target_index];
        if !knowledge
            .libraries
            .iter()
            .any(|l| l.tribe_id == origin.id && l.has_room())
        {
            return false;
        }
        let (mut choices, library_id) = {
            let Some(library) = knowledge.library_at_building(agent.target_building_id) else {
                return false;
            };
            if library.tribe_id != target.id || library.books.is_empty() {
                return false;
            }
            let choices: Vec<(u32, f32)> = library
                .books
                .iter()
                .filter(|b| b.copies > 0 && b.condition > 0.12)
                .map(|b| {
                    let unknown = (b.discovery & !origin.known_discoveries) != 0;
                    (
                        b.id,
                        b.quality + b.condition * 0.5 + if unknown { 0.8 } else { 0.0 },
                    )
                })
                .collect();
            (choices, library.id)
        };
        if choices.is_empty() {
            return false;
        }
        choices.sort_by(|a, b| b.1.total_cmp(&a.1));
        let pick = self.rng.gen_range(0..choices.len().min(4));
        let book_id = choices[pick].0;
        let Some(new_id) = knowledge.steal_volume(
            target.id,
            agent.target_building_id,
            book_id,
            origin.id,
            year * 365.25,
        ) else {
            return false;
        };
        agent.books_stolen += 1;
        agent.suspicion = (agent.suspicion + 0.26).min(2.0);
        agent.state = SpyState::Stealing;
        let title = knowledge
            .book_in_tribe(origin.id, new_id)
            .map(|b| b.script_text())
            .unwrap_or_else(|| "a volume".to_string());
        let msg = format!(
            "📕 {} stole a volume from {}'s library ({})",
            agent.name, target.name, title
        );
        self.total_thefts += 1;
        self.total_books_stolen += 1;
        report.books_stolen += 1;
        report.events.push(msg.clone());
        agent.last_note = "Volume concealed, avoiding shelves".to_string();
        self.note(year, msg);
        self.record_incident(
            year * 365.25,
            origin.id,
            target.id,
            &agent.name,
            SpyIncidentKind::BookStolen,
            0.0,
            format!("physical volume stolen from library #{}", library_id),
        );
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn attempt_knowledge_theft(
        &mut self,
        agent: &mut SpyAgent,
        origin_index: usize,
        target_index: usize,
        tribes: &[Tribe],
        beings: &mut BeingsWorld,
        security: f32,
        year: f64,
        report: &mut EspionageReport,
    ) -> bool {
        let Some(spy_idx) = beings.index_of_id(agent.being_id) else {
            return false;
        };
        let origin = &tribes[origin_index];
        let target = &tribes[target_index];
        let missing = target.known_discoveries & !origin.known_discoveries;
        if missing == 0 {
            return false;
        }
        let candidates: Vec<(u16, &'static str)> = Discovery::ALL
            .iter()
            .filter(|d| {
                let bit = **d as u16;
                (missing & bit) != 0
                    && (beings.discoveries[spy_idx] & d.prereq_mask()) == d.prereq_mask()
                    && (beings.discoveries[spy_idx] & bit) == 0
            })
            .map(|d| (*d as u16, d.name()))
            .collect();
        if candidates.is_empty() {
            return false;
        }
        let pick = self.rng.gen_range(0..candidates.len());
        let (bit, name) = candidates[pick];
        let success =
            (0.16 + agent.skill * 0.60 + agent.cover * 0.12 - security * 0.40).clamp(0.03, 0.92);
        if !self.rng.gen_bool(success as f64) {
            agent.suspicion = (agent.suspicion + 0.05).min(2.0);
            agent.last_note = "Observation inconclusive".to_string();
            return false;
        }
        beings.discoveries[spy_idx] |= bit;
        beings.education_level[spy_idx] = (beings.education_level[spy_idx] + 0.04).min(1.0);
        beings.add_bio(
            spy_idx,
            year,
            format!("Observed {} at {} (espionage)", name, target.name),
        );
        agent.stolen_discoveries |= bit;
        agent.suspicion = (agent.suspicion + 0.20).min(2.0);
        agent.state = SpyState::Stealing;
        let msg = format!(
            "🧠 {} observed {} in {} and memorised it for {}",
            agent.name, name, target.name, origin.name
        );
        self.total_thefts += 1;
        self.total_knowledge_stolen += 1;
        report.knowledge_stolen |= bit;
        report.events.push(msg.clone());
        agent.last_note = format!("Memorised {}", name);
        self.note(year, msg);
        self.record_incident(
            year * 365.25,
            origin.id,
            target.id,
            &agent.name,
            SpyIncidentKind::KnowledgeStolen,
            0.0,
            format!("observed and reproduced {}", name),
        );
        true
    }

    fn resolve_caught_agent(
        &mut self,
        agent: &SpyAgent,
        origin_index: usize,
        target_index: usize,
        tribes: &mut [Tribe],
        relations: &mut Vec<TribeRelation>,
        year: f64,
        report: &mut EspionageReport,
    ) {
        let origin_id = tribes[origin_index].id;
        let target_id = tribes[target_index].id;
        let origin_name = tribes[origin_index].name.clone();
        let target_name = tribes[target_index].name.clone();
        let trust_delta = -(0.12 + agent.skill * 0.12 + agent.suspicion.min(0.5) * 0.12);
        let rel = relation_mut(relations, origin_id, target_id);
        rel.trust = (rel.trust + trust_delta).max(0.0);
        let mut war = false;
        if rel.trust < 0.18 && !rel.at_war && self.rng.gen_bool(0.34) {
            rel.at_war = true;
            rel.wars += 1;
            war = true;
        }
        tribes[target_index].approval = (tribes[target_index].approval + 0.020).min(0.99);
        tribes[origin_index].approval = (tribes[origin_index].approval - 0.030).max(0.05);

        self.total_detections += 1;
        self.total_accusations += 1;
        report.agents_caught += 1;
        report.accusations += 1;
        report.agents_lost += 1;
        let caught = format!(
            "🚨 {} caught {} of {} inside a building (suspicion {:.0}%)",
            target_name,
            agent.name,
            origin_name,
            agent.suspicion * 100.0
        );
        let accused = format!(
            "🗣 {} publicly accused {} of espionage (trust {:.2})",
            target_name, origin_name, rel.trust
        );
        report.events.push(caught.clone());
        report.events.push(accused.clone());
        self.note(year, caught);
        self.note(year, accused);
        self.record_incident(
            year * 365.25,
            origin_id,
            target_id,
            &agent.name,
            SpyIncidentKind::Caught,
            trust_delta,
            format!(
                "agent detained with {:.0}% suspicion",
                agent.suspicion * 100.0
            ),
        );
        self.record_incident(
            year * 365.25,
            origin_id,
            target_id,
            &agent.name,
            SpyIncidentKind::Accused,
            trust_delta,
            format!("{} accused {} in public", target_name, origin_name),
        );
        if war {
            self.total_wars_from_spying += 1;
            let msg = format!(
                "⚔ The spy scandal drove {} to declare war on {}",
                target_name, origin_name
            );
            report.events.push(msg.clone());
            self.note(year, msg);
            self.record_incident(
                year * 365.25,
                origin_id,
                target_id,
                &agent.name,
                SpyIncidentKind::WarDeclared,
                trust_delta,
                "espionage scandal escalated to war".to_string(),
            );
        }
    }

    /// Advance all covert activity. Returns a report so the civilization layer
    /// can put the events into its normal chronicle without coupling logging.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        tribes: &mut [Tribe],
        knowledge: &mut KnowledgeWorld,
        beings: &mut BeingsWorld,
        relations: &mut Vec<TribeRelation>,
        dt_days: f32,
        year: f64,
    ) -> EspionageReport {
        let mut report = EspionageReport::default();
        if dt_days <= 0.0 || tribes.len() < 2 {
            return report;
        }

        self.recruit_cooldown -= dt_days;
        if self.recruit_cooldown <= 0.0 {
            self.recruit_cooldown = RECRUIT_INTERVAL_DAYS;
            if self.try_recruit(tribes, knowledge, beings, year).is_some() {
                report.agents_recruited += 1;
                if let Some(agent) = self.agents.last() {
                    report.events.push(format!(
                        "🕵 {} agent {} began observing {}",
                        agent.name, agent.origin_tribe, agent.target_tribe
                    ));
                }
            }
        }

        let mut survivors: Vec<SpyAgent> = Vec::with_capacity(self.agents.len());
        for mut agent in std::mem::take(&mut self.agents) {
            let Some(oi) = tribes.iter().position(|t| t.id == agent.origin_tribe) else {
                continue;
            };
            let Some(ti) = tribes.iter().position(|t| t.id == agent.target_tribe) else {
                continue;
            };
            if beings.index_of_id(agent.being_id).is_none() {
                continue;
            }

            let mut building_id = agent.target_building_id;
            let mut building_pos = tribes[ti]
                .buildings
                .iter()
                .find(|b| b.id == building_id && b.construction_left <= 0.0)
                .map(|b| (b.x, b.y));
            if building_pos.is_none() {
                if let Some(new_id) =
                    Self::pick_target_building(&tribes[ti], knowledge, &mut self.rng)
                {
                    building_id = new_id;
                    agent.target_building_id = new_id;
                    building_pos = tribes[ti]
                        .buildings
                        .iter()
                        .find(|b| b.id == new_id)
                        .map(|b| (b.x, b.y));
                }
            }
            let Some((bx, by)) = building_pos else {
                continue;
            };

            let dx = SpatialGrid::wrapped_dx(agent.x, bx);
            let dy = by - agent.y;
            let distance = (dx * dx + dy * dy).sqrt();
            agent.days_active += dt_days;
            if distance > 2.2 {
                let speed = 11.0 * dt_days;
                agent.x =
                    (agent.x + dx / distance * speed).rem_euclid(crate::sim::planet::GRID_W as f32);
                agent.y = (agent.y + dy / distance * speed)
                    .clamp(10.0, (crate::sim::planet::GRID_H - 11) as f32);
                agent.state = SpyState::Traveling;
                agent.last_note = format!("Moving to target building #{}", building_id);
            } else {
                agent.x = bx;
                agent.y = by;
                agent.state = SpyState::Observing;
            }

            let security = Self::counterintelligence(&tribes[ti]);
            if distance <= 2.2 {
                let activity_risk = match agent.state {
                    SpyState::Stealing => 1.25,
                    SpyState::Observing => 0.72,
                    _ => 0.40,
                };
                let gain = dt_days
                    * (0.020 + 0.035 * activity_risk)
                    * (1.0 - agent.cover * 0.55)
                    * (0.45 + security);
                agent.suspicion = (agent.suspicion + gain).min(2.5);

                let exposure = (agent.suspicion * 0.0045 + security * 0.011)
                    * (1.0 - agent.cover * 0.55)
                    * dt_days;
                let caught = agent.suspicion >= DETECTION_THRESHOLD
                    || self.rng.gen_bool(exposure.clamp(0.0, 0.35) as f64);
                if caught {
                    agent.state = SpyState::Detected;
                    self.resolve_caught_agent(&agent, oi, ti, tribes, relations, year, &mut report);
                    continue;
                }

                agent.action_cooldown -= dt_days;
                if agent.action_cooldown <= 0.0 {
                    agent.action_cooldown = 4.5 + self.rng.gen_range(0.0..4.5);
                    let origin_known = tribes[oi].known_discoveries;
                    let target_known = tribes[ti].known_discoveries;
                    let missing = target_known & !origin_known;
                    let library_here = knowledge
                        .library_at_building(agent.target_building_id)
                        .map(|l| l.tribe_id == tribes[ti].id && !l.books.is_empty())
                        .unwrap_or(false);
                    let book_possible = library_here
                        && knowledge
                            .libraries
                            .iter()
                            .any(|l| l.tribe_id == tribes[oi].id && l.has_room());
                    let theft_roll = self.rng.gen::<f32>();
                    if book_possible && theft_roll < 0.52 {
                        self.attempt_book_theft(
                            &mut agent,
                            oi,
                            ti,
                            tribes,
                            knowledge,
                            year,
                            &mut report,
                        );
                    } else if missing != 0 {
                        self.attempt_knowledge_theft(
                            &mut agent,
                            oi,
                            ti,
                            tribes,
                            beings,
                            security,
                            year,
                            &mut report,
                        );
                    } else {
                        agent.last_note = "Observed routines, no new technique".to_string();
                        agent.suspicion = (agent.suspicion + 0.015).min(2.0);
                    }
                }

                if agent.books_stolen > 0
                    && agent.days_active > 14.0
                    && self
                        .rng
                        .gen_bool((0.0025 * dt_days).clamp(0.0, 0.12) as f64)
                {
                    agent.state = SpyState::Exfiltrating;
                }
            }

            if agent.days_active > MAX_AGENT_DAYS {
                report.agents_lost += 1;
                let msg = format!(
                    "🕵 {} returned home after {:.0} days among {}",
                    agent.name, agent.days_active, tribes[ti].name
                );
                report.events.push(msg.clone());
                self.note(year, msg);
                continue;
            }
            survivors.push(agent);
        }
        self.agents = survivors;
        report
    }
}

fn relation_mut(relations: &mut Vec<TribeRelation>, a: u32, b: u32) -> &mut TribeRelation {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    if let Some(i) = relations.iter().position(|r| (r.a, r.b) == (lo, hi)) {
        return &mut relations[i];
    }
    relations.push(TribeRelation::new(lo, hi));
    let i = relations.len() - 1;
    &mut relations[i]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::civilization::{
        Building, BuildingKind, CitizenRole, CultureStyle, Orientation, TileRect,
    };
    use crate::sim::knowledge::Library;
    use crate::sim::planet::Planet;
    use crate::sim::tech::TechState;
    use crate::sim::social::{Concept, TribeLanguage};
    use rand::rngs::StdRng;

    fn lang(seed: u64) -> TribeLanguage {
        let mut rng = StdRng::seed_from_u64(seed);
        TribeLanguage::new(&mut rng)
    }

    fn building(id: u32, kind: BuildingKind, x: f32, y: f32) -> Building {
        Building::completed(
            id,
            kind,
            TileRect::new(x as i32 - 1, y as i32 - 1, 2, 2),
            Orientation::South,
        )
    }

    fn tribe(id: u32, name: &str, x: f32, known: u16) -> Tribe {
        Tribe {
            id,
            name: name.to_string(),
            culture: CultureStyle::Timberland,
            color: [40, 90, 130],
            center_x: x,
            center_y: 200.0,
            territory_radius: 40.0,
            founded_year: 1.0,
            member_count: 6,
            gov_type: GovType::Technocracy,
            policy: TribePolicy::FocusResearchAndSchools,
            leader_id: None,
            approval: 0.6,
            tax_rate: 0.5,
            election_timer_days: 100.0,
            last_election: None,
            food_stock: 100.0,
            wood_stock: 50.0,
            ore_stock: 50.0,
            goods_stock: 30.0,
            materials: 100.0,
            known_discoveries: known,
            archived_discoveries: 0,
            tech: TechState::new(),
            era: TechEra::from_discoveries(known),
            tools_crafted: 0,
            buildings: vec![building(100 + id, BuildingKind::Academy, x, 200.0)],
            farms: 0,
            clinics: 0,
            schools: 1,
            workshops: 1,
            labs: 1,
            markets: 1,
            has_launchpad: false,
            language: lang(id as u64 + 7),
        }
    }

    fn test_beings() -> BeingsWorld {
        let planet = Planet::generate(0xE5F1);
        let mut beings = BeingsWorld::new(0xD00D, &planet, 8);
        for i in 0..beings.len() {
            beings.tribe_id[i] = Some(1);
            beings.age_days[i] = 30.0;
            beings.education_level[i] = 0.8;
            beings.personality[i] = Personality::Curious;
            beings.role[i] = CitizenRole::Scholar;
            if let Some(brain) = beings.brains.get_mut(i) {
                brain.apply_reward(0.2);
            }
        }
        beings
    }

    #[test]
    fn agents_emerge_from_skill_personality_and_institutions() {
        let mut tribes = vec![
            tribe(1, "Auria", 100.0, 0),
            tribe(
                2,
                "Veyra",
                180.0,
                (Discovery::Agriculture as u16) | (Discovery::Writing as u16),
            ),
        ];
        tribes[1].buildings[0].x = 180.0;
        let beings = test_beings();
        let mut knowledge = KnowledgeWorld::new();
        knowledge.sync_libraries(1, &tribes[0].buildings);
        knowledge.sync_libraries(2, &tribes[1].buildings);
        // Put a real volume on the target's shelf to reward a physical target.
        let lang = tribes[1].language.clone();
        knowledge.write_book(
            2,
            0,
            "stolen target".to_string(),
            Concept::Knowledge,
            Discovery::Writing as u16,
            &lang,
            0.8,
            10.0,
        );
        let mut esp = EspionageSystem::new(42);
        esp.recruit_cooldown = 0.0;
        let mut found = false;
        for _ in 0..80 {
            if esp.try_recruit(&tribes, &knowledge, &beings, 5.0).is_some() {
                found = true;
                break;
            }
        }
        assert!(found, "a skilled, curious citizen should be recruited");
        let agent = &esp.agents[0];
        assert_eq!(agent.origin_tribe, 1);
        assert_eq!(agent.target_tribe, 2);
        assert!(agent.skill > 0.3);
        assert!(agent.cover > 0.2);
        assert_eq!(agent.target_building_id, 102);
        assert!(EspionageSystem::intelligence_capacity(&tribes[0]) > 0.25);
        assert!(EspionageSystem::counterintelligence(&tribes[1]) > 0.2);
    }

    #[test]
    fn observing_a_working_site_transfers_real_knowledge() {
        let mut tribes = vec![
            tribe(1, "Auria", 100.0, Discovery::Agriculture as u16),
            tribe(
                2,
                "Veyra",
                140.0,
                (Discovery::Agriculture as u16) | (Discovery::Writing as u16),
            ),
        ];
        tribes[1].buildings[0].x = 140.0;
        tribes[1].buildings[0].y = 100.0;
        let mut beings = test_beings();
        let spy_idx = beings.index_of_id(beings.ids[0]).unwrap();
        beings.discoveries[spy_idx] = Discovery::Agriculture as u16;
        let mut knowledge = KnowledgeWorld::new();
        knowledge.sync_libraries(1, &tribes[0].buildings);
        knowledge.sync_libraries(2, &tribes[1].buildings);
        let mut esp = EspionageSystem::new(7);
        esp.recruit_cooldown = 10_000.0;
        esp.agents.push(SpyAgent {
            id: 1,
            being_id: beings.ids[0],
            name: beings.names[0].clone(),
            origin_tribe: 1,
            target_tribe: 2,
            target_building_id: 102,
            state: SpyState::Traveling,
            skill: 0.95,
            cover: 0.30,
            suspicion: 0.0,
            days_active: 0.0,
            action_cooldown: 0.0,
            x: 140.0,
            y: 100.0,
            stolen_discoveries: 0,
            books_stolen: 0,
            last_note: String::new(),
        });
        let mut relations = Vec::new();
        let mut got = false;
        for i in 0..40 {
            let report = esp.step(
                &mut tribes,
                &mut knowledge,
                &mut beings,
                &mut relations,
                1.0,
                10.0 + i as f64,
            );
            if report.knowledge_stolen & (Discovery::Writing as u16) != 0 {
                got = true;
                break;
            }
        }
        assert!(got, "spy should copy a missing technique");
        let spy_idx = beings.index_of_id(beings.ids[0]).unwrap();
        assert_ne!(beings.discoveries[spy_idx] & (Discovery::Writing as u16), 0);
        assert!(esp.total_knowledge_stolen >= 1);
        assert!(beings.discoveries[spy_idx].count_ones() >= 2);
    }

    #[test]
    fn detection_becomes_a_public_accusation_and_trust_loss() {
        let mut tribes = vec![
            tribe(1, "Auria", 100.0, 0),
            tribe(2, "Veyra", 130.0, Discovery::Writing as u16),
        ];
        let mut beings = test_beings();
        let mut knowledge = KnowledgeWorld::new();
        knowledge.sync_libraries(2, &tribes[1].buildings);
        let mut esp = EspionageSystem::new(9);
        esp.recruit_cooldown = 10_000.0;
        esp.agents.push(SpyAgent {
            id: 1,
            being_id: beings.ids[0],
            name: "Arin".to_string(),
            origin_tribe: 1,
            target_tribe: 2,
            target_building_id: 102,
            state: SpyState::Observing,
            skill: 0.5,
            cover: 0.0,
            suspicion: 1.2,
            days_active: 4.0,
            action_cooldown: 99.0,
            x: 130.0,
            y: 200.0,
            stolen_discoveries: 0,
            books_stolen: 0,
            last_note: String::new(),
        });
        let mut relations = vec![TribeRelation::new(1, 2)];
        let report = esp.step(
            &mut tribes,
            &mut knowledge,
            &mut beings,
            &mut relations,
            0.5,
            20.0,
        );
        assert_eq!(report.agents_caught, 1);
        assert_eq!(report.accusations, 1);
        assert!(esp.agents.is_empty());
        assert_eq!(esp.total_detections, 1);
        assert_eq!(esp.total_accusations, 1);
        assert!(relations[0].trust < 0.35);
        assert!(esp
            .incidents
            .iter()
            .any(|i| i.kind == SpyIncidentKind::Accused));
    }

    #[test]
    fn stolen_books_move_between_physical_shelves() {
        let mut tribes = vec![
            tribe(1, "Auria", 100.0, 0),
            tribe(2, "Veyra", 120.0, Discovery::Writing as u16),
        ];
        let mut knowledge = KnowledgeWorld::new();
        knowledge.sync_libraries(1, &tribes[0].buildings);
        knowledge.sync_libraries(2, &tribes[1].buildings);
        let lang = tribes[1].language.clone();
        let book_id = knowledge
            .write_book(
                2,
                0,
                "Veyra scholar".to_string(),
                Concept::Knowledge,
                Discovery::Writing as u16,
                &lang,
                0.9,
                2.0,
            )
            .unwrap();
        assert_eq!(knowledge.volumes(2), 1);
        let new_id = knowledge
            .steal_volume(2, 102, book_id, 1, 3.0)
            .expect("thief has shelf room");
        assert_eq!(knowledge.volumes(2), 0);
        assert_eq!(knowledge.volumes(1), 1);
        let stolen = knowledge.book_in_tribe(1, new_id).unwrap();
        assert_eq!(stolen.stolen_from, Some(2));
        assert_eq!(stolen.author_name, "Veyra scholar");
        assert!(stolen.language_match(&tribes[0].language) < 0.42);
        assert_eq!(knowledge.total_books_stolen, 1);
        assert_eq!(knowledge.libraries[1].stolen_volumes, 1);
        // Keep the library type referenced so this test also documents the
        // public shelf API used by the UI.
        let lib: &Library = knowledge.library_at_building(101).unwrap();
        assert_eq!(lib.building_id, 101);
        assert_eq!(lib.tribe_id, 1);
    }
}
