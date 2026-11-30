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

/// A concrete covert task. Mission choice is driven by the origin's needs and
/// the target's visible weaknesses, never by a scripted table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissionKind {
    Observe,
    Steal,
    Sabotage,
    Incite,
}

impl MissionKind {
    pub const ALL: [MissionKind; 4] = [
        MissionKind::Observe,
        MissionKind::Steal,
        MissionKind::Sabotage,
        MissionKind::Incite,
    ];

    pub fn name(self) -> &'static str {
        match self {
            MissionKind::Observe => "Observe",
            MissionKind::Steal => "Steal",
            MissionKind::Sabotage => "Sabotage",
            MissionKind::Incite => "Incite",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            MissionKind::Observe => "👁",
            MissionKind::Steal => "📕",
            MissionKind::Sabotage => "🔧",
            MissionKind::Incite => "📢",
        }
    }

    /// Extra danger on top of the target's counter-intelligence.
    pub fn risk(self) -> f32 {
        match self {
            MissionKind::Observe => 0.20,
            MissionKind::Steal => 0.46,
            MissionKind::Sabotage => 0.70,
            MissionKind::Incite => 0.55,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntelKind {
    Military,
    Technology,
    Economy,
    Political,
}

impl IntelKind {
    pub fn name(self) -> &'static str {
        match self {
            IntelKind::Military => "military",
            IntelKind::Technology => "technology",
            IntelKind::Economy => "economy",
            IntelKind::Political => "political",
        }
    }
}

/// A real piece of intelligence. `confidence` is deliberately stored instead
/// of a perfect truth value: the UI shows a band and the simulation uses the
/// value only for the effects the agent could actually verify.
#[derive(Clone, Debug)]
pub struct IntelReport {
    pub id: u32,
    pub day: f64,
    pub origin_tribe: u32,
    pub target_tribe: u32,
    pub kind: IntelKind,
    pub summary: String,
    pub confidence: f32,
    /// 1.0 when fresh, decaying to 0 over roughly two months.
    pub freshness: f32,
    /// Operational value in 0..1. Not a display of the target's exact stock.
    pub value: f32,
    pub agent_name: String,
}

impl IntelReport {
    pub fn confidence_band(&self) -> &'static str {
        if self.confidence >= 0.78 {
            "high"
        } else if self.confidence >= 0.50 {
            "medium"
        } else {
            "low"
        }
    }

    pub fn actionable(&self) -> bool {
        self.freshness > 0.18 && self.confidence > 0.20
    }
}

/// A detected network, not a detected agent. Exposure raises the chance that
/// future agents from the same origin are noticed by the same target.
#[derive(Clone, Debug)]
pub struct NetworkExposure {
    pub origin_tribe: u32,
    pub target_tribe: u32,
    pub level: f32,
    pub days_left: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpyIncidentKind {
    Recruited,
    KnowledgeStolen,
    BookStolen,
    MissionSucceeded,
    MissionFailed,
    Sabotage,
    Incitement,
    Extracted,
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
            SpyIncidentKind::MissionSucceeded => "Mission succeeded",
            SpyIncidentKind::MissionFailed => "Mission failed",
            SpyIncidentKind::Sabotage => "Sabotage",
            SpyIncidentKind::Incitement => "Incitement",
            SpyIncidentKind::Extracted => "Agent extracted",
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
    pub mission: MissionKind,
    /// Tradecraft: derived from education, neural complexity and personality.
    pub skill: f32,
    /// Ability to pass as a local, degraded by repeated risky actions.
    pub cover: f32,
    /// Target settlement's accumulated suspicion of this agent.
    pub suspicion: f32,
    /// How much of the agent's network the target has already exposed.
    pub exposure: f32,
    pub days_active: f32,
    pub action_cooldown: f32,
    pub x: f32,
    pub y: f32,
    pub stolen_discoveries: u16,
    pub books_stolen: u32,
    pub intel_reports: u16,
    pub extraction_attempts: u8,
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
    pub missions_attempted: u32,
    pub missions_succeeded: u32,
    pub intel_gathered: u32,
    pub sabotage_events: u32,
    pub incitements: u32,
    pub extractions: u32,
}

pub struct EspionageSystem {
    pub agents: Vec<SpyAgent>,
    pub incidents: Vec<SpyIncident>,
    pub intel: Vec<IntelReport>,
    pub network_exposure: Vec<NetworkExposure>,
    pub log: VecDeque<String>,
    pub total_agents: u64,
    pub total_thefts: u64,
    pub total_books_stolen: u64,
    pub total_knowledge_stolen: u64,
    pub total_detections: u64,
    pub total_accusations: u64,
    pub total_wars_from_spying: u64,
    pub total_missions: u64,
    pub total_missions_succeeded: u64,
    pub total_intel: u64,
    pub total_sabotage: u64,
    pub total_incitements: u64,
    pub total_extractions: u64,
    next_agent_id: u32,
    next_incident_id: u32,
    next_intel_id: u32,
    recruit_cooldown: f32,
    rng: StdRng,
}

impl EspionageSystem {
    pub fn new(seed: u64) -> Self {
        Self {
            agents: Vec::new(),
            incidents: Vec::new(),
            intel: Vec::new(),
            network_exposure: Vec::new(),
            log: VecDeque::with_capacity(48),
            total_agents: 0,
            total_thefts: 0,
            total_books_stolen: 0,
            total_knowledge_stolen: 0,
            total_detections: 0,
            total_accusations: 0,
            total_wars_from_spying: 0,
            total_missions: 0,
            total_missions_succeeded: 0,
            total_intel: 0,
            total_sabotage: 0,
            total_incitements: 0,
            total_extractions: 0,
            next_agent_id: 1,
            next_incident_id: 1,
            next_intel_id: 1,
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

    pub fn recent_intel(&self, limit: usize) -> impl Iterator<Item = &IntelReport> {
        self.intel.iter().rev().take(limit)
    }

    pub fn intel_for_origin(&self, tribe_id: u32) -> impl Iterator<Item = &IntelReport> {
        self.intel
            .iter()
            .filter(move |i| i.origin_tribe == tribe_id && i.actionable())
    }

    pub fn intel_summary(&self, tribe_id: u32) -> (usize, f32) {
        let mut count = 0usize;
        let mut confidence = 0.0f32;
        for report in self.intel_for_origin(tribe_id) {
            count += 1;
            confidence += report.confidence * report.freshness;
        }
        (count, if count > 0 { confidence / count as f32 } else { 0.0 })
    }

    /// Operational bonus from fresh, relevant intel. Never creates a free
    /// success: it adds at most 0.16 to the next mission roll.
    pub fn intel_bonus(&self, origin: u32, target: u32, kind: IntelKind) -> f32 {
        self.intel
            .iter()
            .filter(|i| {
                i.origin_tribe == origin
                    && i.target_tribe == target
                    && i.kind == kind
                    && i.actionable()
            })
            .map(|i| i.confidence * i.freshness * 0.16)
            .sum::<f32>()
            .min(0.16)
    }

    pub fn exposure_between(&self, origin: u32, target: u32) -> f32 {
        self.network_exposure
            .iter()
            .filter(|e| e.origin_tribe == origin && e.target_tribe == target)
            .map(|e| e.level)
            .sum::<f32>()
            .min(0.45)
    }

    /// Pure probability model exposed for tests and UI. Success is never
    /// guaranteed: the clamp keeps a floor and a ceiling.
    pub fn mission_success_chance(
        skill: f32,
        cover: f32,
        security: f32,
        kind: MissionKind,
        intel_bonus: f32,
    ) -> f32 {
        let base = match kind {
            MissionKind::Observe => 0.30,
            MissionKind::Steal => 0.20,
            MissionKind::Sabotage => 0.15,
            MissionKind::Incite => 0.20,
        };
        (base + skill.clamp(0.0, 1.0) * 0.55 + cover.clamp(0.0, 1.0) * 0.16
            - security.clamp(0.0, 1.0) * kind.risk() * 0.62
            + intel_bonus.clamp(0.0, 0.16))
        .clamp(0.03, 0.94)
    }

    /// Daily detection pressure. Suspicion is the agent's own footprint;
    /// network exposure is what the target learned from previous captures.
    pub fn detection_chance(
        suspicion: f32,
        cover: f32,
        security: f32,
        kind: MissionKind,
        network_exposure: f32,
        dt_days: f32,
    ) -> f32 {
        let pressure = 0.004
            + suspicion.clamp(0.0, 2.0) * 0.026
            + security.clamp(0.0, 1.0) * (0.018 + kind.risk() * 0.030)
            + network_exposure.clamp(0.0, 1.0) * 0.040;
        (pressure * (1.0 - cover.clamp(0.0, 1.0) * 0.52) * dt_days.clamp(0.0, 8.0))
            .clamp(0.0, 0.40)
    }

    /// Once noticed, the target may or may not detain the agent. A skilled,
    /// well-covered agent can slip away; there is no automatic capture.
    pub fn capture_chance(skill: f32, cover: f32, security: f32, suspicion: f32) -> f32 {
        (0.22 + security.clamp(0.0, 1.0) * 0.42 - skill.clamp(0.0, 1.0) * 0.30
            - cover.clamp(0.0, 1.0) * 0.16
            + suspicion.clamp(0.0, 2.0) * 0.06)
            .clamp(0.04, 0.95)
    }

    /// Chance that an exposed agent can be pulled out before capture.
    pub fn extraction_chance(skill: f32, cover: f32, exposure: f32, network: f32) -> f32 {
        (0.10 + skill.clamp(0.0, 1.0) * 0.42 + cover.clamp(0.0, 1.0) * 0.20
            - exposure.clamp(0.0, 1.0) * 0.30
            - network.clamp(0.0, 1.0) * 0.20)
            .clamp(0.02, 0.86)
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

    fn record_intel(
        &mut self,
        agent: &SpyAgent,
        kind: IntelKind,
        summary: String,
        confidence: f32,
        value: f32,
        year: f64,
    ) -> IntelReport {
        let report = IntelReport {
            id: self.next_intel_id,
            day: year * 365.25,
            origin_tribe: agent.origin_tribe,
            target_tribe: agent.target_tribe,
            kind,
            summary,
            confidence: confidence.clamp(0.05, 0.96),
            freshness: 1.0,
            value: value.clamp(0.0, 1.0),
            agent_name: agent.name.clone(),
        };
        self.next_intel_id = self.next_intel_id.saturating_add(1).max(1);
        self.intel.push(report.clone());
        if self.intel.len() > 64 {
            self.intel.remove(0);
        }
        self.total_intel += 1;
        report
    }

    fn expose_network(&mut self, origin: u32, target: u32, amount: f32) {
        if let Some(e) = self
            .network_exposure
            .iter_mut()
            .find(|e| e.origin_tribe == origin && e.target_tribe == target)
        {
            e.level = (e.level + amount).clamp(0.0, 0.55);
            e.days_left = e.days_left.max(70.0);
        } else {
            self.network_exposure.push(NetworkExposure {
                origin_tribe: origin,
                target_tribe: target,
                level: amount.clamp(0.0, 0.55),
                days_left: 70.0,
            });
        }
    }

    fn age_intel(&mut self, dt_days: f32) {
        for report in &mut self.intel {
            report.freshness = (report.freshness - dt_days / 75.0).max(0.0);
        }
        self.intel.retain(|r| r.freshness > 0.02);
        for e in &mut self.network_exposure {
            e.days_left = (e.days_left - dt_days).max(0.0);
            e.level = (e.level - dt_days * 0.0025).max(0.0);
        }
        self.network_exposure.retain(|e| e.days_left > 0.0 && e.level > 0.005);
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
            mission: MissionKind::Observe,
            skill,
            cover,
            suspicion: 0.0,
            exposure: 0.0,
            days_active: 0.0,
            action_cooldown: 2.0 + self.rng.gen_range(0.0..4.0),
            x: origin.center_x,
            y: origin.center_y,
            stolen_discoveries: 0,
            books_stolen: 0,
            intel_reports: 0,
            extraction_attempts: 0,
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
        agent.intel_reports += 1;
        agent.suspicion = (agent.suspicion + 0.26).min(2.0);
        agent.state = SpyState::Stealing;
        let confidence =
            (0.30 + agent.skill * 0.45 + agent.cover * 0.10 - agent.suspicion * 0.12)
                .clamp(0.08, 0.92);
        self.record_intel(
            agent,
            IntelKind::Economy,
            format!("Library holdings and copying capacity in {}", target.name),
            confidence,
            0.55,
            year,
        );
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
        already_observed: bool,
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
        if !already_observed && !self.rng.gen_bool(success as f64) {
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
        agent.intel_reports += 1;
        agent.suspicion = (agent.suspicion + 0.20).min(2.0);
        agent.state = SpyState::Stealing;
        let confidence = (0.34 + agent.skill * 0.44 - security * 0.20).clamp(0.08, 0.94);
        self.record_intel(
            agent,
            IntelKind::Technology,
            format!("Observed working technique: {}", name),
            confidence,
            0.7,
            year,
        );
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

    fn choose_mission(&mut self, origin: &Tribe, target: &Tribe, agent: &SpyAgent) -> MissionKind {
        let missing = (target.known_discoveries & !origin.known_discoveries).count_ones();
        // A target with a market, school or workshop has material worth
        // stealing; the actual shelf is checked when the mission resolves.
        let has_library = target.markets > 0 || target.schools > 0 || target.workshops > 0;
        let mut options: Vec<(MissionKind, f32)> = Vec::with_capacity(4);
        if missing > 0 || !has_library {
            options.push((
                MissionKind::Observe,
                0.55 + missing.min(6) as f32 * 0.10 + agent.skill * 0.25,
            ));
        }
        if has_library {
            options.push((
                MissionKind::Steal,
                0.45 + agent.skill * 0.35 + if target.schools > 0 { 0.10 } else { 0.0 },
            ));
        }
        if target.materials > 12.0 || target.goods_stock > 6.0 {
            options.push((
                MissionKind::Sabotage,
                0.22 + (target.workshops as f32 * 0.05).min(0.20) + agent.skill * 0.20,
            ));
        }
        if target.approval < 0.66 || target.member_count > origin.member_count {
            options.push((
                MissionKind::Incite,
                (0.72 - target.approval) * 1.5 + agent.skill * 0.20,
            ));
        }
        // A real technology gap is the strongest mission driver. Sabotage and
        // incitement are reserved for agents whose origin already knows what
        // the target knows.
        if missing > 0 {
            options.retain(|(kind, _)| matches!(kind, MissionKind::Observe | MissionKind::Steal));
        }
        if options.is_empty() {
            return MissionKind::Observe;
        }
        let total: f32 = options.iter().map(|(_, w)| *w).sum();
        let mut roll = self.rng.gen::<f32>() * total;
        for (kind, weight) in options {
            if roll <= weight {
                return kind;
            }
            roll -= weight;
        }
        MissionKind::Observe
    }

    #[allow(clippy::too_many_arguments)]
    fn attempt_observe(
        &mut self,
        agent: &mut SpyAgent,
        origin_index: usize,
        target_index: usize,
        tribes: &[Tribe],
        beings: &mut BeingsWorld,
        security: f32,
        media: Option<&mut crate::sim::media::MediaSystem>,
        year: f64,
        report: &mut EspionageReport,
    ) {
        let target = &tribes[target_index];
        let origin = &tribes[origin_index];
        let intel_bonus = self.intel_bonus(agent.origin_tribe, agent.target_tribe, IntelKind::Military)
            .max(self.intel_bonus(agent.origin_tribe, agent.target_tribe, IntelKind::Technology));
        let chance = Self::mission_success_chance(
            agent.skill,
            agent.cover,
            security,
            MissionKind::Observe,
            intel_bonus,
        );
        if !self.rng.gen_bool(chance as f64) {
            agent.suspicion = (agent.suspicion + 0.06).min(2.0);
            agent.last_note = "Observation inconclusive; no reliable intel".to_string();
            report.missions_attempted += 1;
            self.note(
                year,
                format!("👁 {} failed to observe anything useful in {}", agent.name, target.name),
            );
            return;
        }

        report.missions_attempted += 1;
        report.missions_succeeded += 1;
        self.total_missions += 1;
        self.total_missions_succeeded += 1;
        agent.intel_reports += 1;
        agent.suspicion = (agent.suspicion + 0.10).min(2.0);
        agent.state = SpyState::Stealing;

        let missing = target.known_discoveries & !origin.known_discoveries;
        let kind = if missing != 0 {
            IntelKind::Technology
        } else if target.workshops > 0 || target.labs > 0 {
            IntelKind::Military
        } else if target.markets > 0 {
            IntelKind::Economy
        } else {
            IntelKind::Political
        };
        let confidence = (0.30 + agent.skill * 0.48 + agent.cover * 0.10 - security * 0.22)
            .clamp(0.08, 0.94);
        let summary = match kind {
            IntelKind::Technology => format!(
                "Working techniques and workshop practice observed in {}",
                target.name
            ),
            IntelKind::Military => format!(
                "Garrison routines and defensive works around {}",
                target.name
            ),
            IntelKind::Economy => format!(
                "Supply routes and storehouse activity in {}",
                target.name
            ),
            IntelKind::Political => format!("Court and faction alignments in {}", target.name),
        };
        self.record_intel(agent, kind, summary.clone(), confidence, 0.55, year);
        report.intel_gathered += 1;

        // Real war effect: verified military/trade intel raises the origin's
        // willingness to sustain a conflict. It is small and decays.
        if let Some(media) = media {
            let support = match kind {
                IntelKind::Military => 0.020 + confidence * 0.055,
                IntelKind::Political => 0.010 + confidence * 0.030,
                _ => confidence * 0.015,
            };
            media.apply_political_pressure(agent.origin_tribe, 0.0, 0.0, 0.0, support);
        }

        // Observation can also reproduce a missing technique, but only when
        // the agent can actually follow the prerequisites.
        if missing != 0 {
            self.attempt_knowledge_theft(
                agent,
                origin_index,
                target_index,
                tribes,
                beings,
                security,
                true,
                year,
                report,
            );
        }
        let msg = format!(
            "👁 {} gathered {} intel in {} ({}, confidence {:.0}%)",
            agent.name,
            kind.name(),
            target.name,
            summary,
            confidence * 100.0
        );
        agent.last_note = format!("{} intel gathered", kind.name());
        report.events.push(msg.clone());
        self.note(year, msg);
        self.record_incident(
            year * 365.25,
            origin.id,
            target.id,
            &agent.name,
            SpyIncidentKind::MissionSucceeded,
            0.0,
            format!("observed {} intelligence", kind.name()),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn attempt_sabotage(
        &mut self,
        agent: &mut SpyAgent,
        origin_index: usize,
        target_index: usize,
        tribes: &mut [Tribe],
        security: f32,
        year: f64,
        report: &mut EspionageReport,
    ) {
        let origin_id = tribes[origin_index].id;
        let target_id = tribes[target_index].id;
        let target_name = tribes[target_index].name.clone();
        let intel_bonus =
            self.intel_bonus(origin_id, target_id, IntelKind::Economy).min(0.12);
        let chance = Self::mission_success_chance(
            agent.skill,
            agent.cover,
            security,
            MissionKind::Sabotage,
            intel_bonus,
        );
        report.missions_attempted += 1;
        if !self.rng.gen_bool(chance as f64) {
            agent.suspicion = (agent.suspicion + 0.18).min(2.0);
            agent.exposure = (agent.exposure + 0.05).min(1.0);
            self.expose_network(origin_id, target_id, 0.025);
            agent.last_note = "Sabotage attempt left signs of tampering".to_string();
            let msg = format!("🔧 {}'s sabotage in {} failed and left traces", agent.name, target_name);
            report.events.push(msg.clone());
            self.note(year, msg);
            self.record_incident(
                year * 365.25,
                origin_id,
                target_id,
                &agent.name,
                SpyIncidentKind::MissionFailed,
                0.0,
                "sabotage attempt failed".to_string(),
            );
            return;
        }

        self.total_missions += 1;
        self.total_missions_succeeded += 1;
        self.total_sabotage += 1;
        report.missions_succeeded += 1;
        report.sabotage_events += 1;
        let t = &mut tribes[target_index];
        // Damage is physical and proportional to the agent's tradecraft.
        let severity = (0.05 + agent.skill * 0.15 + intel_bonus * 0.25).clamp(0.03, 0.22);
        let (what, before, after) = if t.materials >= 8.0 {
            let before = t.materials;
            t.materials = (t.materials * (1.0 - severity)).max(0.0);
            ("materials", before, t.materials)
        } else if t.goods_stock >= 4.0 {
            let before = t.goods_stock;
            t.goods_stock = (t.goods_stock * (1.0 - severity)).max(0.0);
            ("goods", before, t.goods_stock)
        } else {
            let before = t.food_stock;
            t.food_stock = (t.food_stock * (1.0 - severity * 0.7)).max(0.0);
            ("food", before, t.food_stock)
        };
        t.approval = (t.approval - 0.004).max(0.05);
        agent.suspicion = (agent.suspicion + 0.24).min(2.0);
        agent.exposure = (agent.exposure + 0.06).min(1.0);
        self.expose_network(origin_id, target_id, 0.02);
        agent.last_note = format!("Sabotaged {} in {}", what, target_name);
        let confidence = (0.36 + agent.skill * 0.45 - security * 0.20).clamp(0.08, 0.92);
        self.record_intel(
            agent,
            IntelKind::Economy,
            format!("Storehouse and supply losses in {}", target_name),
            confidence,
            0.6,
            year,
        );
        report.intel_gathered += 1;
        let msg = format!(
            "🔧 {} sabotaged {}'s {} ({:.0} -> {:.0})",
            agent.name, target_name, what, before, after
        );
        report.events.push(msg.clone());
        self.note(year, msg);
        self.record_incident(
            year * 365.25,
            origin_id,
            target_id,
            &agent.name,
            SpyIncidentKind::Sabotage,
            0.0,
            format!("destroyed {:.0} {}", before - after, what),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn attempt_incite(
        &mut self,
        agent: &mut SpyAgent,
        origin_index: usize,
        target_index: usize,
        tribes: &mut [Tribe],
        security: f32,
        media: Option<&mut crate::sim::media::MediaSystem>,
        year: f64,
        report: &mut EspionageReport,
    ) {
        let origin_id = tribes[origin_index].id;
        let target_id = tribes[target_index].id;
        let target_name = tribes[target_index].name.clone();
        let intel_bonus =
            self.intel_bonus(origin_id, target_id, IntelKind::Political).min(0.12);
        let chance = Self::mission_success_chance(
            agent.skill,
            agent.cover,
            security,
            MissionKind::Incite,
            intel_bonus,
        );
        report.missions_attempted += 1;
        if !self.rng.gen_bool(chance as f64) {
            agent.suspicion = (agent.suspicion + 0.14).min(2.0);
            agent.exposure = (agent.exposure + 0.04).min(1.0);
            self.expose_network(origin_id, target_id, 0.018);
            agent.last_note = "Incitement met with suspicion".to_string();
            let msg = format!(
                "📢 {} failed to incite unrest in {}; locals grew wary",
                agent.name, target_name
            );
            report.events.push(msg.clone());
            self.note(year, msg);
            self.record_incident(
                year * 365.25,
                origin_id,
                target_id,
                &agent.name,
                SpyIncidentKind::MissionFailed,
                0.0,
                "incitement failed".to_string(),
            );
            return;
        }

        self.total_missions += 1;
        self.total_missions_succeeded += 1;
        self.total_incitements += 1;
        report.missions_succeeded += 1;
        report.incitements += 1;
        let severity = (0.020 + agent.skill * 0.055 + intel_bonus * 0.10).clamp(0.01, 0.10);
        let unrest = (0.025 + severity * 0.9).clamp(0.0, 0.16);
        let election_bias = -(0.06 + severity * 1.1);
        {
            let t = &mut tribes[target_index];
            t.approval = (t.approval - severity).max(0.05);
        }
        if let Some(media) = media {
            media.apply_political_pressure(
                target_id,
                unrest,
                severity * 0.45,
                election_bias,
                -0.015,
            );
        }
        agent.suspicion = (agent.suspicion + 0.22).min(2.0);
        agent.exposure = (agent.exposure + 0.05).min(1.0);
        agent.last_note = format!("Incited unrest in {}", target_name);
        let confidence = (0.34 + agent.skill * 0.46 - security * 0.18).clamp(0.08, 0.92);
        self.record_intel(
            agent,
            IntelKind::Political,
            format!("Grievances and faction leaders in {}", target_name),
            confidence,
            0.65,
            year,
        );
        report.intel_gathered += 1;
        let msg = format!(
            "📢 {} incited unrest in {} (approval -{:.1}%, election pressure {:.2})",
            agent.name,
            target_name,
            severity * 100.0,
            election_bias
        );
        report.events.push(msg.clone());
        self.note(year, msg);
        self.record_incident(
            year * 365.25,
            origin_id,
            target_id,
            &agent.name,
            SpyIncidentKind::Incitement,
            0.0,
            format!("stoked unrest with {:.0}% confidence", confidence * 100.0),
        );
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
        self.expose_network(
            origin_id,
            target_id,
            0.12 + agent.skill * 0.16 + agent.suspicion.min(0.5) * 0.10,
        );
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
        media: Option<&mut crate::sim::media::MediaSystem>,
        dt_days: f32,
        year: f64,
    ) -> EspionageReport {
        let mut report = EspionageReport::default();
        if dt_days <= 0.0 || tribes.len() < 2 {
            return report;
        }
        self.age_intel(dt_days);
        let mut media = media;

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

            // Extraction is physical travel home, not a teleport. The agent
            // leaves only after reaching the origin settlement.
            if agent.state == SpyState::Exfiltrating {
                let ox = tribes[oi].center_x;
                let oy = tribes[oi].center_y;
                let dx = SpatialGrid::wrapped_dx(agent.x, ox);
                let dy = oy - agent.y;
                let distance = (dx * dx + dy * dy).sqrt();
                if distance <= 3.0 {
                    report.agents_lost += 1;
                    let msg = format!(
                        "🧭 {} returned to {} with {} intel reports",
                        agent.name, tribes[oi].name, agent.intel_reports
                    );
                    report.events.push(msg.clone());
                    self.note(year, msg);
                    continue;
                }
                let speed = 12.0 * dt_days;
                agent.x =
                    (agent.x + dx / distance * speed).rem_euclid(crate::sim::planet::GRID_W as f32);
                agent.y = (agent.y + dy / distance * speed)
                    .clamp(10.0, (crate::sim::planet::GRID_H - 11) as f32);
                agent.days_active += dt_days;
                agent.last_note = "Extracting to friendly territory".to_string();
                survivors.push(agent);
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

                let network = self.exposure_between(agent.origin_tribe, agent.target_tribe);
                let exposure = Self::detection_chance(
                    agent.suspicion,
                    agent.cover,
                    security,
                    agent.mission,
                    network,
                    dt_days,
                );
                let caught = agent.suspicion >= DETECTION_THRESHOLD
                    || self.rng.gen_bool(exposure.clamp(0.0, 0.40) as f64);
                if caught {
                    let extraction = Self::extraction_chance(
                        agent.skill,
                        agent.cover,
                        agent.suspicion.min(1.0),
                        network,
                    );
                    let worth_extracting = agent.intel_reports > 0 || agent.books_stolen > 0;
                    if worth_extracting && self.rng.gen_bool(extraction as f64) {
                        agent.state = SpyState::Exfiltrating;
                        agent.suspicion = (agent.suspicion * 0.55).min(0.9);
                        agent.extraction_attempts += 1;
                        report.extractions += 1;
                        self.total_extractions += 1;
                        let msg = format!(
                            "🧭 {} slipped out of {} before capture (extraction {:.0}%)",
                            agent.name,
                            tribes[ti].name,
                            extraction * 100.0
                        );
                        report.events.push(msg.clone());
                        self.note(year, msg);
                        self.record_incident(
                            year * 365.25,
                            agent.origin_tribe,
                            agent.target_tribe,
                            &agent.name,
                            SpyIncidentKind::Extracted,
                            0.0,
                            "network extracted the agent before detention".to_string(),
                        );
                    } else {
                        agent.state = SpyState::Detected;
                        self.resolve_caught_agent(
                            &agent,
                            oi,
                            ti,
                            tribes,
                            relations,
                            year,
                            &mut report,
                        );
                        continue;
                    }
                }

                agent.action_cooldown -= dt_days;
                if agent.action_cooldown <= 0.0 {
                    agent.action_cooldown = 4.5 + self.rng.gen_range(0.0..4.5);
                    let mission = self.choose_mission(&tribes[oi], &tribes[ti], &agent);
                    agent.mission = mission;
                    let library_here = knowledge
                        .library_at_building(agent.target_building_id)
                        .map(|l| l.tribe_id == tribes[ti].id && !l.books.is_empty())
                        .unwrap_or(false);
                    let book_possible = library_here
                        && knowledge
                            .libraries
                            .iter()
                            .any(|l| l.tribe_id == tribes[oi].id && l.has_room());
                    let missing = tribes[ti].known_discoveries & !tribes[oi].known_discoveries;
                    match mission {
                        MissionKind::Observe => self.attempt_observe(
                            &mut agent,
                            oi,
                            ti,
                            tribes,
                            beings,
                            security,
                            media.as_deref_mut(),
                            year,
                            &mut report,
                        ),
                        MissionKind::Steal if book_possible => {
                            report.missions_attempted += 1;
                            let chance = Self::mission_success_chance(
                                agent.skill,
                                agent.cover,
                                security,
                                MissionKind::Steal,
                                self.intel_bonus(
                                    agent.origin_tribe,
                                    agent.target_tribe,
                                    IntelKind::Economy,
                                ),
                            );
                            if self.rng.gen_bool(chance as f64) {
                                report.missions_succeeded += 1;
                                self.total_missions += 1;
                                self.total_missions_succeeded += 1;
                                if !self.attempt_book_theft(
                                    &mut agent,
                                    oi,
                                    ti,
                                    tribes,
                                    knowledge,
                                    year,
                                    &mut report,
                                ) {
                                    agent.last_note =
                                        "No suitable volume on the shelf".to_string();
                                }
                            } else {
                                agent.suspicion = (agent.suspicion + 0.16).min(2.0);
                                agent.last_note =
                                    "Theft attempt failed; shelves checked".to_string();
                                self.expose_network(
                                    agent.origin_tribe,
                                    agent.target_tribe,
                                    0.02,
                                );
                            }
                        }
                        MissionKind::Steal if missing != 0 => {
                            report.missions_attempted += 1;
                            let got = self.attempt_knowledge_theft(
                                &mut agent,
                                oi,
                                ti,
                                tribes,
                                beings,
                                security,
                                false,
                                year,
                                &mut report,
                            );
                            if got {
                                self.total_missions += 1;
                                self.total_missions_succeeded += 1;
                                report.missions_succeeded += 1;
                            }
                        }
                        MissionKind::Sabotage => self.attempt_sabotage(
                            &mut agent,
                            oi,
                            ti,
                            tribes,
                            security,
                            year,
                            &mut report,
                        ),
                        MissionKind::Incite => self.attempt_incite(
                            &mut agent,
                            oi,
                            ti,
                            tribes,
                            security,
                            media.as_deref_mut(),
                            year,
                            &mut report,
                        ),
                        MissionKind::Steal => {
                            agent.last_note = "No obtainable volume or technique".to_string();
                            agent.suspicion = (agent.suspicion + 0.012).min(2.0);
                        }
                    }
                }

                // A compromised agent is pulled out before the target can
                // act, but only with a real chance based on tradecraft.
                let withdraw = agent.suspicion > 0.72
                    && agent.days_active > 12.0
                    && self.rng.gen_bool(
                        (dt_days * 0.012 * (0.4 + agent.skill)).clamp(0.0, 0.20) as f64,
                    );
                if withdraw || agent.books_stolen > 0 && agent.days_active > 14.0
                    && self
                        .rng
                        .gen_bool((0.0025 * dt_days).clamp(0.0, 0.12) as f64)
                {
                    agent.state = SpyState::Exfiltrating;
                    agent.last_note = "Withdrawing with collected material".to_string();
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
            mission: MissionKind::Observe,
            skill: 0.95,
            cover: 0.30,
            suspicion: 0.0,
            exposure: 0.0,
            days_active: 0.0,
            action_cooldown: 0.0,
            x: 140.0,
            y: 100.0,
            stolen_discoveries: 0,
            books_stolen: 0,
            intel_reports: 0,
            extraction_attempts: 0,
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
                None,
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
            mission: MissionKind::Observe,
            skill: 0.5,
            cover: 0.0,
            suspicion: 1.2,
            exposure: 0.0,
            days_active: 4.0,
            action_cooldown: 99.0,
            x: 130.0,
            y: 200.0,
            stolen_discoveries: 0,
            books_stolen: 0,
            intel_reports: 0,
            extraction_attempts: 0,
            last_note: String::new(),
        });
        let mut relations = vec![TribeRelation::new(1, 2)];
        let report = esp.step(
            &mut tribes,
            &mut knowledge,
            &mut beings,
            &mut relations,
            None,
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

    fn test_agent(
        being_id: u64,
        name: &str,
        origin: u32,
        target: u32,
        building_id: u32,
        x: f32,
        y: f32,
    ) -> SpyAgent {
        SpyAgent {
            id: 1,
            being_id,
            name: name.to_string(),
            origin_tribe: origin,
            target_tribe: target,
            target_building_id: building_id,
            state: SpyState::Observing,
            mission: MissionKind::Observe,
            skill: 0.92,
            cover: 0.80,
            suspicion: 0.05,
            exposure: 0.0,
            days_active: 5.0,
            action_cooldown: 0.0,
            x,
            y,
            stolen_discoveries: 0,
            books_stolen: 0,
            intel_reports: 0,
            extraction_attempts: 0,
            last_note: String::new(),
        }
    }

    #[test]
    fn mission_odds_reward_skill_and_punish_exposure() {
        let low = EspionageSystem::mission_success_chance(0.15, 0.10, 0.80, MissionKind::Observe, 0.0);
        let high =
            EspionageSystem::mission_success_chance(0.90, 0.80, 0.15, MissionKind::Observe, 0.0);
        assert!(high > low + 0.30, "skill/cover must matter: low={low} high={high}");
        let risky = EspionageSystem::mission_success_chance(0.65, 0.50, 0.50, MissionKind::Sabotage, 0.0);
        let quiet = EspionageSystem::mission_success_chance(0.65, 0.50, 0.50, MissionKind::Observe, 0.0);
        assert!(quiet > risky, "sabotage is riskier than observation");
        assert!(high < 1.0 && low > 0.0, "success is never certain");

        let clean = EspionageSystem::detection_chance(0.2, 0.8, 0.3, MissionKind::Observe, 0.0, 1.0);
        let exposed =
            EspionageSystem::detection_chance(0.2, 0.8, 0.3, MissionKind::Observe, 0.4, 1.0);
        let sloppy =
            EspionageSystem::detection_chance(0.9, 0.1, 0.8, MissionKind::Sabotage, 0.4, 1.0);
        assert!(exposed > clean, "network exposure raises detection");
        assert!(sloppy > exposed, "suspicion and security raise detection");
        assert!(sloppy <= 0.40, "daily detection is bounded");

        let skilled = EspionageSystem::capture_chance(0.95, 0.80, 0.20, 0.2);
        let clumsy = EspionageSystem::capture_chance(0.10, 0.05, 0.90, 1.2);
        assert!(clumsy > skilled + 0.30, "capture follows tradecraft");
        assert!(EspionageSystem::extraction_chance(0.9, 0.8, 0.1, 0.0)
            > EspionageSystem::extraction_chance(0.2, 0.1, 0.9, 0.4));
    }

    #[test]
    fn observation_produces_bounded_intel_and_real_technology() {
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
        let mut media = crate::sim::media::MediaSystem::new(31);
        media.auto_build = false;
        media.story_cooldown = f32::MAX;
        media.ensure_tribe(&tribes[0]);
        media.ensure_tribe(&tribes[1]);
        let mut esp = EspionageSystem::new(11);
        esp.recruit_cooldown = 10_000.0;
        let mut agent = test_agent(beings.ids[0], "Ilya", 1, 2, 102, 140.0, 100.0);
        agent.mission = MissionKind::Observe;
        esp.agents.push(agent);
        let mut relations = Vec::new();
        let mut gathered = 0;
        for i in 0..80 {
            let report = esp.step(
                &mut tribes,
                &mut knowledge,
                &mut beings,
                &mut relations,
                Some(&mut media),
                i as f32 + 1.0,
                12.0 + i as f64,
            );
            gathered += report.intel_gathered;
            if gathered > 0 {
                break;
            }
        }
        assert!(gathered > 0, "a skilled observer should gather intel");
        let report = esp.intel.last().expect("intel stored");
        assert_eq!(report.kind, IntelKind::Technology);
        assert!(report.confidence > 0.05 && report.confidence < 0.97);
        assert!(report.actionable());
        assert!(report.confidence_band() == "low"
            || report.confidence_band() == "medium"
            || report.confidence_band() == "high");
        assert!(
            media.war_support(1) > 0.50,
            "verified intel should reach the origin's war support"
        );
        // The observed technique is real, not a fake intel readout.
        let spy_idx = beings.index_of_id(beings.ids[0]).unwrap();
        assert_ne!(beings.discoveries[spy_idx] & (Discovery::Writing as u16), 0);
        assert!(esp.total_missions >= 1);
    }

    #[test]
    fn sabotage_damages_real_stock_and_incitement_changes_politics() {
        let mut tribes = vec![
            tribe(1, "Auria", 100.0, 0),
            tribe(2, "Veyra", 130.0, Discovery::Writing as u16),
        ];
        tribes[1].materials = 120.0;
        tribes[1].goods_stock = 40.0;
        tribes[1].approval = 0.30;
        let mut beings = test_beings();
        let mut media = crate::sim::media::MediaSystem::new(77);
        media.auto_build = false;
        media.story_cooldown = f32::MAX;
        media.ensure_tribe(&tribes[0]);
        media.ensure_tribe(&tribes[1]);
        let mut esp = EspionageSystem::new(19);
        esp.recruit_cooldown = 10_000.0;
        let mut agent = test_agent(beings.ids[0], "Mira", 1, 2, 102, 130.0, 200.0);
        agent.mission = MissionKind::Sabotage;
        let mut report = EspionageReport::default();
        let before = tribes[1].materials;
        for _ in 0..120 {
            esp.attempt_sabotage(&mut agent, 0, 1, &mut tribes, 0.05, 9.0, &mut report);
            if report.sabotage_events > 0 {
                break;
            }
        }
        assert_eq!(report.sabotage_events, 1);
        assert!(tribes[1].materials < before, "sabotage removes real stock");
        assert!(esp.total_sabotage == 1);

        agent.mission = MissionKind::Incite;
        let before_approval = tribes[1].approval;
        let mut incite = EspionageReport::default();
        for _ in 0..120 {
            esp.attempt_incite(
                &mut agent,
                0,
                1,
                &mut tribes,
                0.05,
                Some(&mut media),
                10.0,
                &mut incite,
            );
            if incite.incitements > 0 {
                break;
            }
        }
        assert_eq!(incite.incitements, 1);
        assert!(tribes[1].approval < before_approval);
        assert!(media.election_bias(2) < 0.0, "incitement pressures the next election");
        assert!(media.settlement(2).map(|s| s.unrest).unwrap_or(0.0) > 0.0);
        assert!(esp.intel.iter().any(|i| i.kind == IntelKind::Political));
    }

    #[test]
    fn espionage_is_deterministic_for_the_same_seed() {
        let build = || {
            let tribes = vec![
                tribe(1, "Auria", 100.0, 0),
                tribe(2, "Veyra", 180.0, Discovery::Writing as u16),
            ];
            let beings = test_beings();
            let mut knowledge = KnowledgeWorld::new();
            knowledge.sync_libraries(1, &tribes[0].buildings);
            knowledge.sync_libraries(2, &tribes[1].buildings);
            (tribes, beings, knowledge)
        };
        let mut a = EspionageSystem::new(4242);
        let mut b = EspionageSystem::new(4242);
        a.recruit_cooldown = 0.0;
        b.recruit_cooldown = 0.0;
        let (tribes_a, beings_a, knowledge_a) = build();
        let (tribes_b, beings_b, knowledge_b) = build();
        let mut ids_a = Vec::new();
        let mut ids_b = Vec::new();
        for _ in 0..30 {
            ids_a.push(a.try_recruit(&tribes_a, &knowledge_a, &beings_a, 3.0));
            ids_b.push(b.try_recruit(&tribes_b, &knowledge_b, &beings_b, 3.0));
        }
        assert_eq!(ids_a, ids_b, "same seed must produce the same recruit rolls");
        assert_eq!(a.total_agents, b.total_agents);
    }

    #[test]
    fn old_agents_remain_usable_after_new_mission_fields() {
        // Save compatibility at the type level: an agent created by the old
        // fields still has valid defaults for mission, exposure and intel.
        let agent = test_agent(1, "Old", 1, 2, 102, 100.0, 100.0);
        assert_eq!(agent.mission, MissionKind::Observe);
        assert_eq!(agent.exposure, 0.0);
        assert_eq!(agent.intel_reports, 0);
        let esp = EspionageSystem::new(1);
        assert!(esp.intel.is_empty());
        assert!(esp.network_exposure.is_empty());
    }
}
