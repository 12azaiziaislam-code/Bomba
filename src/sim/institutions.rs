//! Institutions and political economy: regimes, laws, courts, police,
//! corruption, inequality, crime, ambitious leaders, coups and revolutions.
//!
//! Nothing here is an authored event. A polity becomes a dictatorship when a
//! weak government, a rich/ambitious elite and a permissive security apparatus
//! make a power grab profitable. It becomes a revolution when grievance,
//! hunger and inequality outrun repression. The same public functions that
//! the simulation calls are used directly by the tests with deterministic
//! random rolls.

use crate::sim::economy::{money_to_units, Money};
use crate::sim::law::{CourtOutcome, CrimeKind, CrimeReport, LawSystem, Verdict};
use crate::sim::prerequisites::{CivProfile, CivRequirements, GovernmentTier, InstitutionKind};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::{BTreeMap, VecDeque};

/// The institutions engine runs less often than the daily economy.
pub const INSTITUTION_INTERVAL_DAYS: f32 = 5.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Regime {
    TribalCouncil,
    Chiefdom,
    Kingdom,
    Empire,
    Republic,
    Technocracy,
    EmergencyRule,
    Dictatorship,
    Revolutionary,
}

impl Regime {
    pub fn name(self) -> &'static str {
        match self {
            Regime::TribalCouncil => "Tribal Council",
            Regime::Chiefdom => "Chiefdom",
            Regime::Kingdom => "Kingdom",
            Regime::Empire => "Empire",
            Regime::Republic => "Republic",
            Regime::Technocracy => "Technocracy",
            Regime::EmergencyRule => "Emergency Rule",
            Regime::Dictatorship => "Dictatorship",
            Regime::Revolutionary => "Revolutionary Committee",
        }
    }

    pub fn from_tier(tier: GovernmentTier) -> Self {
        match tier {
            GovernmentTier::TribalCouncil => Regime::TribalCouncil,
            GovernmentTier::Chiefdom => Regime::Chiefdom,
            GovernmentTier::Kingdom => Regime::Kingdom,
            GovernmentTier::Empire => Regime::Empire,
            GovernmentTier::Republic => Regime::Republic,
            GovernmentTier::Technocracy => Regime::Technocracy,
        }
    }

    pub fn is_authoritarian(self) -> bool {
        matches!(
            self,
            Regime::Dictatorship | Regime::EmergencyRule | Regime::Revolutionary
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Laws {
    /// 0 = no enforceable property, 1 = strong courts/protection.
    pub property_rights: f32,
    /// 0 = flat tax, 1 = strongly progressive.
    pub tax_progressivity: f32,
    /// 0 = silenced, 1 = free press and assembly.
    pub speech_freedom: f32,
    /// 0 = courts serve the ruler, 1 = independent judiciary.
    pub court_independence: f32,
    /// 0 = peace, 1 = mass conscription.
    pub conscription: f32,
}

impl Default for Laws {
    fn default() -> Self {
        Self {
            property_rights: 0.45,
            tax_progressivity: 0.20,
            speech_freedom: 0.65,
            court_independence: 0.20,
            conscription: 0.10,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WealthSnapshot {
    pub id: u64,
    pub wealth: f32,
}

#[derive(Clone, Debug)]
pub struct SocietyInputs {
    pub tribe_id: u32,
    pub population: u32,
    pub hungry: u32,
    pub sick: u32,
    pub homeless: u32,
    pub at_war: bool,
    pub era: u8,
    pub approval: f32,
    pub tax_rate: f32,
    pub food_price: f32,
    pub food_stock: f32,
    pub treasury: Money,
    pub members: Vec<WealthSnapshot>,
    pub leader_id: Option<u64>,
    pub leader_ambition: f32,
    pub government_tier: GovernmentTier,
    /// Real prerequisites snapshot used to gate courts, police, prisons and
    /// other institutions.
    pub profile: CivProfile,
}

/// Material and security pressures that a war economy imposes on a polity.
/// Kept separate from `SocietyInputs` so conflict can report every step while
/// the slower institutional census still runs on its own cadence.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConflictStress {
    pub war_pressure: f32,
    pub resource_scarcity: f32,
    pub refugee_ratio: f32,
    pub battle_deaths: f32,
}

impl SocietyInputs {
    pub fn hunger_ratio(&self) -> f32 {
        if self.population == 0 {
            0.0
        } else {
            (self.hungry as f32 / self.population as f32).clamp(0.0, 1.0)
        }
    }

    pub fn sick_ratio(&self) -> f32 {
        if self.population == 0 {
            0.0
        } else {
            (self.sick as f32 / self.population as f32).clamp(0.0, 1.0)
        }
    }

    pub fn homeless_ratio(&self) -> f32 {
        if self.population == 0 {
            0.0
        } else {
            (self.homeless as f32 / self.population as f32).clamp(0.0, 1.0)
        }
    }

    pub fn total_wealth(&self) -> f32 {
        self.members.iter().map(|m| m.wealth.max(0.0)).sum()
    }

    pub fn avg_wealth(&self) -> f32 {
        if self.members.is_empty() {
            0.0
        } else {
            self.total_wealth() / self.members.len() as f32
        }
    }

    pub fn leader_wealth(&self) -> f32 {
        let Some(leader) = self.leader_id else {
            return 0.0;
        };
        self.members
            .iter()
            .find(|m| m.id == leader)
            .map(|m| m.wealth.max(0.0))
            .unwrap_or(0.0)
    }

    /// Gini coefficient of the member wealth distribution.
    pub fn gini(&self) -> f32 {
        let mut values: Vec<f32> = self.members.iter().map(|m| m.wealth.max(0.0)).collect();
        let n = values.len();
        if n == 0 {
            return 0.0;
        }
        let sum: f32 = values.iter().sum();
        if sum <= 1e-5 {
            return 0.0;
        }
        values.sort_by(|a, b| a.total_cmp(b));
        let weight: f32 = values
            .iter()
            .enumerate()
            .map(|(i, v)| (i as f32 + 1.0) * v)
            .sum();
        ((2.0 * weight) / (n as f32 * sum) - (n as f32 + 1.0) / n as f32).clamp(0.0, 1.0)
    }

    fn richest_excluding(&self, excluded: Option<u64>) -> Option<(u64, f32)> {
        self.members
            .iter()
            .filter(|m| Some(m.id) != excluded && m.wealth > 0.0)
            .max_by(|a, b| a.wealth.total_cmp(&b.wealth))
            .map(|m| (m.id, m.wealth))
    }

    fn middle_wealth_id(&self, excluded: Option<u64>) -> Option<u64> {
        let mut members: Vec<&WealthSnapshot> = self
            .members
            .iter()
            .filter(|m| Some(m.id) != excluded)
            .collect();
        if members.is_empty() {
            return None;
        }
        members.sort_by(|a, b| a.wealth.total_cmp(&b.wealth));
        Some(members[members.len() / 2].id)
    }
}

#[derive(Clone, Debug)]
pub struct Polity {
    pub tribe_id: u32,
    pub regime: Regime,
    pub laws: Laws,
    /// 0 = no consent, 1 = fully accepted government.
    pub legitimacy: f32,
    /// 0 = clean, 1 = captured by office-holders.
    pub corruption: f32,
    pub repression: f32,
    pub courts: u16,
    pub police: u16,
    pub prisons: u16,
    pub inequality: f32,
    /// Expected theft pressure, 0..1.
    pub crime: f32,
    pub leader_id: Option<u64>,
    pub leader_ambition: f32,
    pub leader_wealth: f32,
    pub coup_cooldown: f32,
    pub revolution_cooldown: f32,
    pub coups: u32,
    pub revolutions: u32,
    pub thefts: u64,
    /// Mirror of the economy treasury kept for institutions decisions.
    pub treasury: Money,
    pub last_event: Option<String>,
    /// Last law values that were announced, to avoid log spam.
    pub(crate) reported_laws: [f32; 5],
}

impl Polity {
    pub fn new(tribe_id: u32, leader_id: Option<u64>) -> Self {
        Self {
            tribe_id,
            regime: Regime::TribalCouncil,
            laws: Laws::default(),
            legitimacy: 0.62,
            corruption: 0.12,
            repression: 0.10,
            courts: 0,
            police: 0,
            prisons: 0,
            inequality: 0.0,
            crime: 0.08,
            leader_id,
            leader_ambition: 0.3,
            leader_wealth: 0.0,
            coup_cooldown: 0.0,
            revolution_cooldown: 0.0,
            coups: 0,
            revolutions: 0,
            thefts: 0,
            treasury: 0,
            last_event: None,
            reported_laws: [0.45, 0.20, 0.65, 0.20, 0.10],
        }
    }

    /// How much of the nominal tax base the state can actually collect.
    /// Property rights and independent courts raise it; corruption, repression
    /// and a captured bureaucracy lower it. This is the link between the
    /// political layer and the economy's treasury: the same tax rate yields
    /// different revenue depending on institutions.
    pub fn fiscal_capacity(&self) -> f32 {
        (self.laws.property_rights * 0.34
            + self.laws.court_independence * 0.24
            + self.laws.tax_progressivity * 0.08
            + self.courts as f32 * 0.03
            + self.police as f32 * 0.01
            - self.corruption * 0.42
            - self.repression * 0.12)
            .clamp(0.05, 1.0)
    }

    /// Normalised public goods supplied by the state (courts, policing,
    /// prisons and the fiscal base). Low values make taxation feel extractive
    /// while high values buy consent.
    pub fn public_goods(&self) -> f32 {
        (self.courts as f32 * 0.12
            + self.police as f32 * 0.09
            + self.prisons as f32 * 0.05
            + self.laws.property_rights * 0.35
            + self.laws.court_independence * 0.20
            + self.fiscal_capacity() * 0.20)
            .clamp(0.0, 1.0)
    }

    /// Fiscal stress: the gap between what the state extracts and what it
    /// gives back. Used by both coup and revolution pressure.
    pub fn fiscal_stress(&self) -> f32 {
        (self.laws.tax_progressivity * 0.25 + (1.0 - self.fiscal_capacity()) * 0.35
            - self.public_goods() * 0.40)
            .clamp(0.0, 1.0)
    }
}

#[derive(Clone, Debug)]
pub enum InstitutionEvent {
    Theft {
        tribe_id: u32,
        thief_id: u64,
        victim_id: u64,
        amount: f32,
    },
    Coup {
        tribe_id: u32,
        leader_id: Option<u64>,
        success: bool,
        new_leader: Option<u64>,
    },
    Revolution {
        tribe_id: u32,
        success: bool,
        new_regime: Regime,
        new_leader: Option<u64>,
    },
    RegimeChanged {
        tribe_id: u32,
        regime: Regime,
        leader_id: Option<u64>,
    },
    LawAdopted {
        tribe_id: u32,
        law: &'static str,
        value: f32,
    },
    LawEnacted {
        tribe_id: u32,
        tier: &'static str,
        development: f32,
    },
    CourtRuling(CourtOutcome),
    CourtBuilt {
        tribe_id: u32,
        cost: Money,
    },
    PoliceHired {
        tribe_id: u32,
        cost: Money,
    },
    PrisonBuilt {
        tribe_id: u32,
        cost: Money,
    },
    CorruptionScandal {
        tribe_id: u32,
        stolen: Money,
    },
    OfficialCorruption {
        tribe_id: u32,
        official: Option<u64>,
        kind: &'static str,
        amount: Money,
    },
}

impl InstitutionEvent {
    pub fn describe(&self) -> String {
        match self {
            InstitutionEvent::Theft {
                thief_id,
                victim_id,
                amount,
                ..
            } => format!("Theft: #{thief_id} stole {:.2} from #{victim_id}", amount),
            InstitutionEvent::Coup {
                success: true,
                new_leader,
                ..
            } => format!(
                "Coup succeeded; leader #{} now rules",
                new_leader.unwrap_or(0)
            ),
            InstitutionEvent::Coup { success: false, .. } => "A coup attempt failed".to_string(),
            InstitutionEvent::Revolution {
                success: true,
                new_regime,
                ..
            } => format!("Revolution succeeded: {}", new_regime.name()),
            InstitutionEvent::Revolution { success: false, .. } => {
                "A revolution was crushed".to_string()
            }
            InstitutionEvent::RegimeChanged { regime, .. } => {
                format!("Regime changed to {}", regime.name())
            }
            InstitutionEvent::LawAdopted { law, value, .. } => {
                format!("Law adopted: {} = {:.2}", law, value)
            }
            InstitutionEvent::LawEnacted {
                tier, development, ..
            } => format!(
                "Law code revised under the {} (development {:.2})",
                tier, development
            ),
            InstitutionEvent::CourtRuling(outcome) => format!("⚖ {}", outcome.describe()),
            InstitutionEvent::CourtBuilt { cost, .. } => {
                format!("A courthouse was funded ({} wealth)", money_to_units(*cost))
            }
            InstitutionEvent::PoliceHired { cost, .. } => {
                format!(
                    "A police company was hired ({} wealth)",
                    money_to_units(*cost)
                )
            }
            InstitutionEvent::PrisonBuilt { cost, .. } => {
                format!("A lawful prison opened ({} wealth)", money_to_units(*cost))
            }
            InstitutionEvent::CorruptionScandal { stolen, .. } => format!(
                "Corruption scandal: {} wealth diverted",
                money_to_units(*stolen)
            ),
            InstitutionEvent::OfficialCorruption {
                official,
                kind,
                amount,
                ..
            } => format!(
                "Official {} {} took {:.2} wealth",
                official.map(|id| format!("#{id}")).unwrap_or_else(|| "clerk".to_string()),
                kind,
                money_to_units(*amount)
            ),
        }
    }
}

pub struct Institutions {
    pub polities: BTreeMap<u32, Polity>,
    pub log: VecDeque<String>,
    pub total_thefts: u64,
    pub total_coups: u64,
    pub total_revolutions: u64,
    /// Formal law codes, courts, punishments and recorded corruption.
    pub law: LawSystem,
    pub(crate) accum_days: f32,
    rng: StdRng,
}

impl Institutions {
    pub fn new(seed: u64) -> Self {
        Self {
            polities: BTreeMap::new(),
            log: VecDeque::with_capacity(40),
            total_thefts: 0,
            total_coups: 0,
            total_revolutions: 0,
            law: LawSystem::new(seed ^ 0x1A2B_3C4D),
            accum_days: 0.0,
            rng: StdRng::seed_from_u64(seed ^ 0x1A57_1F0E),
        }
    }

    pub fn push_log(&mut self, year: f64, message: String) {
        if self.log.len() >= 40 {
            self.log.pop_front();
        }
        self.log.push_back(format!("[Yr {:.1}] {}", year, message));
    }

    pub fn ensure_polity(&mut self, tribe_id: u32, leader_id: Option<u64>) -> &mut Polity {
        self.polities
            .entry(tribe_id)
            .or_insert_with(|| Polity::new(tribe_id, leader_id))
    }

    pub fn polity(&self, tribe_id: u32) -> Option<&Polity> {
        self.polities.get(&tribe_id)
    }

    /// Accept a crime report from another subsystem (conflict, espionage).
    /// The law layer hears it on the next institutional cycle.
    pub fn report_crime(&mut self, report: CrimeReport) {
        self.law.report(report);
    }

    fn status_of(inputs: &SocietyInputs, id: u64) -> f32 {
        let richest = inputs
            .members
            .iter()
            .map(|m| m.wealth.max(0.0))
            .fold(0.0_f32, f32::max);
        if richest <= 1e-4 {
            return 0.0;
        }
        inputs
            .members
            .iter()
            .find(|m| m.id == id)
            .map(|m| (m.wealth.max(0.0) / richest).clamp(0.0, 1.0))
            .unwrap_or(0.0)
    }

    /// Evidence comes from real police work, courts and written property law.
    fn evidence_for(&self, inputs: &SocietyInputs, kind: CrimeKind) -> f32 {
        let Some(polity) = self.polities.get(&inputs.tribe_id) else {
            return 0.10;
        };
        let area = kind.law_area();
        let coverage = self
            .law
            .book(inputs.tribe_id)
            .map(|b| b.coverage(area))
            .unwrap_or(0.0);
        (0.18
            + polity.police as f32 * 0.045
            + polity.courts as f32 * 0.025
            + polity.laws.property_rights * 0.10
            + coverage * 0.20)
            .clamp(0.02, 0.95)
    }

    pub fn regime(&self, tribe_id: u32) -> Regime {
        self.polities
            .get(&tribe_id)
            .map(|p| p.regime)
            .unwrap_or(Regime::TribalCouncil)
    }

    pub fn is_authoritarian(&self, tribe_id: u32) -> bool {
        self.regime(tribe_id).is_authoritarian()
    }

    pub fn crime_pressure(&self, tribe_id: u32) -> f32 {
        self.polities.get(&tribe_id).map(|p| p.crime).unwrap_or(0.0)
    }

    pub fn corruption(&self, tribe_id: u32) -> f32 {
        self.polities
            .get(&tribe_id)
            .map(|p| p.corruption)
            .unwrap_or(0.0)
    }

    pub fn inequality(&self, tribe_id: u32) -> f32 {
        self.polities
            .get(&tribe_id)
            .map(|p| p.inequality)
            .unwrap_or(0.0)
    }

    /// War and scarcity erode consent and harden the state. Effects are small
    /// per step and clamped: a war can make a government unpopular and more
    /// repressive, but it cannot directly rewrite the regime. Coups and
    /// revolutions still have to pass the normal pressure tests.
    pub fn apply_conflict_stress(&mut self, tribe_id: u32, stress: ConflictStress, dt_days: f32) {
        let dt = dt_days.clamp(0.0, 4.0);
        if dt <= 0.0 {
            return;
        }
        let polity = self.ensure_polity(tribe_id, None);
        let war = stress.war_pressure.clamp(0.0, 1.0);
        let scarcity = stress.resource_scarcity.clamp(0.0, 1.0);
        let refugees = stress.refugee_ratio.clamp(0.0, 1.0);
        let deaths = (stress.battle_deaths / 500.0).clamp(0.0, 1.0);
        let drag = war * 0.55 + scarcity * 0.25 + refugees * 0.15 + deaths * 0.05;
        polity.legitimacy = (polity.legitimacy - drag * 0.010 * dt).clamp(0.0, 1.0);
        polity.repression = (polity.repression + (war * 0.007 + refugees * 0.004) * dt)
            .clamp(0.0, 1.0);
        polity.crime =
            (polity.crime + (scarcity * 0.010 + refugees * 0.006) * dt).clamp(0.0, 1.0);
        polity.leader_ambition =
            (polity.leader_ambition + war * 0.004 * dt).clamp(0.0, 1.0);
    }

    fn update_beliefs(&mut self, inputs: &SocietyInputs) {
        let polity = self.ensure_polity(inputs.tribe_id, inputs.leader_id);
        let hunger = inputs.hunger_ratio();
        let sick = inputs.sick_ratio();
        let homeless = inputs.homeless_ratio();
        let leader_wealth = inputs.leader_wealth();
        polity.inequality = inputs.gini();
        polity.leader_ambition = inputs.leader_ambition.clamp(0.0, 1.0);
        polity.leader_wealth = leader_wealth;
        polity.treasury = inputs.treasury;
        if !polity.regime.is_authoritarian() {
            // Elections still choose the leader in a non-authoritarian polity.
            polity.leader_id = inputs.leader_id;
            // The constitution follows the real prerequisite ladder. A regime
            // installed by a coup stays authoritarian until another successful
            // power shift replaces it.
            polity.regime = Regime::from_tier(inputs.government_tier);
        }

        let court_effect = polity.courts as f32 * 0.09;
        let police_effect = polity.police as f32 * 0.06;
        let monopoly = if polity.regime.is_authoritarian() {
            0.22
        } else {
            0.0
        };
        let corruption_target = (0.55 - court_effect * 0.8
            + inputs.tax_rate.clamp(0.0, 1.0) * 0.22
            + monopoly
            + (1.0 - polity.laws.court_independence) * 0.18
            + polity.inequality * 0.10)
            .clamp(0.02, 0.98);
        polity.corruption += (corruption_target - polity.corruption) * 0.18;

        let secured = if inputs.at_war { -0.08 } else { 0.04 };
        let food_price_grievance = ((inputs.food_price - 1.0) * 0.12).clamp(0.0, 0.28);
        // Institutions mediate the fiscal bargain: a capable state turns the
        // same tax rate into consent-buying public goods, while a captured one
        // turns it into grievance.
        let fiscal_capacity = polity.fiscal_capacity();
        let public_goods = polity.public_goods();
        let tax_burden = (inputs.tax_rate.clamp(0.0, 1.0) - fiscal_capacity * 0.35)
            .max(0.0)
            .min(0.5);
        let legitimacy_target = (0.15 + inputs.approval.clamp(0.0, 1.0) * 0.75
            - hunger * 0.35
            - sick * 0.18
            - homeless * 0.12
            - polity.corruption * 0.20
            - polity.inequality * 0.15
            - food_price_grievance
            + public_goods * 0.10
            - tax_burden * 0.18
            + secured)
            .clamp(0.02, 0.99);
        polity.legitimacy += (legitimacy_target - polity.legitimacy) * 0.20;

        let repression_target = (if polity.regime.is_authoritarian() {
            0.45
        } else {
            0.08
        } + if inputs.at_war { 0.15 } else { 0.0 }
            + polity.crime * 0.25
            - polity.laws.speech_freedom * 0.20)
            .clamp(0.0, 0.95);
        polity.repression += (repression_target - polity.repression) * 0.15;

        let crime_target = (polity.inequality * 0.30
            + hunger * 0.45
            + homeless * 0.10
            + (1.0 - polity.laws.property_rights) * 0.15
            + polity.corruption * 0.20
            + (1.0 - polity.legitimacy) * 0.10
            + (1.0 / (1.0 + inputs.food_stock.max(0.0) * 0.02)) * 0.12
            - police_effect * 0.70
            - polity.courts as f32 * 0.015)
            .clamp(0.0, 0.90);
        polity.crime += (crime_target - polity.crime) * 0.30;

        let property_target =
            (0.30 + polity.police as f32 * 0.05 + polity.courts as f32 * 0.04).clamp(0.1, 0.95);
        polity.laws.property_rights += (property_target - polity.laws.property_rights) * 0.08;

        let speech_target = if polity.regime.is_authoritarian() {
            0.12
        } else {
            0.68
        };
        polity.laws.speech_freedom += (speech_target - polity.laws.speech_freedom) * 0.10;

        let court_target =
            (0.15 + polity.courts as f32 * 0.08 - polity.corruption * 0.25).clamp(0.05, 0.95);
        polity.laws.court_independence += (court_target - polity.laws.court_independence) * 0.10;

        let progressivity_target = if polity.regime.is_authoritarian() {
            0.10
        } else {
            (0.20 + polity.inequality * 0.65).clamp(0.15, 0.85)
        };
        polity.laws.tax_progressivity +=
            (progressivity_target - polity.laws.tax_progressivity) * 0.10;

        let conscription_target = if inputs.at_war { 0.45 } else { 0.08 };
        polity.laws.conscription += (conscription_target - polity.laws.conscription) * 0.10;
    }

    fn choose_thief(
        inputs: &SocietyInputs,
        victim: &WealthSnapshot,
        rng: &mut StdRng,
    ) -> Option<u64> {
        let mut candidates: Vec<&WealthSnapshot> = inputs
            .members
            .iter()
            .filter(|m| m.id != victim.id)
            .collect();
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_by(|a, b| a.wealth.total_cmp(&b.wealth));
        // Crime is concentrated among the poorer half, but the thief is not
        // always the very poorest: a hungry but capable person may be tempted.
        let cutoff = (candidates.len() / 2).max(1);
        let pick = rng.gen_range(0..cutoff);
        Some(candidates[pick].id)
    }

    fn maybe_theft(&mut self, inputs: &SocietyInputs, dt_days: f32) -> Option<InstitutionEvent> {
        let polity = self.polities.get(&inputs.tribe_id)?;
        let crime = polity.crime;
        if crime <= 0.02 {
            return None;
        }
        let attempts = 1.0 + crime * 2.0;
        let probability = (1.0 - (-crime * dt_days / 2.5).exp()).clamp(0.0, 0.75);
        let mut event = None;
        for _ in 0..attempts.round() as usize {
            if !self.rng.gen_bool(probability as f64) {
                continue;
            }
            let victim_wealth: f32 = inputs.members.iter().map(|m| m.wealth.max(0.0)).sum();
            if victim_wealth < 0.5 {
                continue;
            }
            let mut roll = self.rng.gen_range(0.0..victim_wealth);
            let mut victim: Option<&WealthSnapshot> = None;
            for m in &inputs.members {
                if m.wealth <= 0.0 {
                    continue;
                }
                if roll <= m.wealth {
                    victim = Some(m);
                    break;
                }
                roll -= m.wealth;
            }
            let Some(victim) = victim else { continue };
            let share = self.rng.gen_range(0.04..0.12);
            let amount = ((victim.wealth * share).min(12.0) * 100.0).round() / 100.0;
            if amount < 0.05 {
                continue;
            }
            let Some(thief) = Self::choose_thief(inputs, victim, &mut self.rng) else {
                continue;
            };
            if let Some(p) = self.polities.get_mut(&inputs.tribe_id) {
                p.thefts += 1;
                p.crime = (p.crime + 0.01).min(0.95);
            }
            self.total_thefts += 1;
            let evidence = self.evidence_for(inputs, CrimeKind::Theft);
            self.law.report(CrimeReport {
                tribe_id: inputs.tribe_id,
                kind: CrimeKind::Theft,
                accused: Some(thief),
                victim: Some(victim.id),
                evidence,
                damage: amount,
                accused_status: Self::status_of(inputs, thief),
                year: 0.0,
            });
            event = Some(InstitutionEvent::Theft {
                tribe_id: inputs.tribe_id,
                thief_id: thief,
                victim_id: victim.id,
                amount,
            });
            break;
        }
        event
    }

    /// Assaults emerge from the same real crime pressure as theft, but they
    /// target a real person and reach the court as a violent crime.
    fn maybe_assault(&mut self, inputs: &SocietyInputs, dt_days: f32) -> Option<CrimeReport> {
        let crime = self.polities.get(&inputs.tribe_id)?.crime;
        if crime < 0.20 || inputs.members.len() < 2 {
            return None;
        }
        let probability =
            (1.0 - (-(crime - 0.20) * dt_days / 8.0).exp()).clamp(0.0, 0.30);
        if !self.rng.gen_bool(probability as f64) {
            return None;
        }
        let total: f32 = inputs.members.iter().map(|m| m.wealth.max(0.0)).sum();
        if total < 0.5 {
            return None;
        }
        let mut roll = self.rng.gen_range(0.0..total);
        let mut victim_id = None;
        for m in &inputs.members {
            if m.wealth <= 0.0 {
                continue;
            }
            if roll <= m.wealth {
                victim_id = Some((m.id, m.wealth));
                break;
            }
            roll -= m.wealth;
        }
        let (victim_id, victim_wealth) = victim_id?;
        let victim = WealthSnapshot {
            id: victim_id,
            wealth: victim_wealth,
        };
        let accused = Self::choose_thief(inputs, &victim, &mut self.rng)?;
        let damage = 0.4 + self.rng.gen_range(0.0..2.6);
        if let Some(p) = self.polities.get_mut(&inputs.tribe_id) {
            p.crime = (p.crime + 0.004).min(0.95);
        }
        let evidence = self.evidence_for(inputs, CrimeKind::Assault);
        Some(CrimeReport {
            tribe_id: inputs.tribe_id,
            kind: CrimeKind::Assault,
            accused: Some(accused),
            victim: Some(victim_id),
            evidence,
            damage,
            accused_status: Self::status_of(inputs, accused),
            year: 0.0,
        })
    }

    fn coup_pressure(polity: &Polity, inputs: &SocietyInputs) -> f32 {        let avg = inputs.avg_wealth().max(0.5);
        let wealth_ratio = (inputs.leader_wealth() / avg).clamp(0.0, 6.0);
        let security =
            polity.police as f32 * 0.06 + polity.courts as f32 * 0.02 + polity.repression * 0.45;
        ((1.0 - polity.legitimacy) * 0.95
            + polity.corruption * 0.55
            + polity.inequality * 0.45
            + (wealth_ratio - 1.0).max(0.0) * 0.16
            + polity.leader_ambition * 0.75
            + polity.fiscal_stress() * 0.22
            + if inputs.at_war { 0.12 } else { 0.0 }
            - security)
            .max(0.0)
    }

    fn revolution_pressure(polity: &Polity, inputs: &SocietyInputs) -> f32 {
        let hunger = inputs.hunger_ratio();
        let sick = inputs.sick_ratio();
        let authoritarian = if polity.regime.is_authoritarian() {
            0.32
        } else {
            0.0
        };
        ((1.0 - polity.legitimacy) * 1.05
            + polity.inequality * 0.72
            + hunger * 0.70
            + sick * 0.18
            + polity.corruption * 0.55
            + authoritarian
            + ((inputs.food_price - 1.0) * 0.15).clamp(0.0, 0.40)
            + polity.fiscal_stress() * 0.28
            - polity.repression * 0.70
            - polity.police as f32 * 0.035
            - polity.courts as f32 * 0.012)
            .max(0.0)
    }

    /// Evaluate a possible power shift. This is the same function the normal
    /// step uses; tests pass deterministic rolls instead of random ones.
    /// Evaluate a possible power shift. This is the same function the normal
    /// step uses; tests pass deterministic rolls instead of random ones.
    pub fn evaluate_power_shift(
        &mut self,
        inputs: &SocietyInputs,
        coup_roll: f32,
        revolution_roll: f32,
    ) -> Option<InstitutionEvent> {
        self.ensure_polity(inputs.tribe_id, inputs.leader_id);
        {
            let polity = self.polities.get_mut(&inputs.tribe_id).unwrap();
            polity.inequality = inputs.gini();
            polity.leader_ambition = inputs.leader_ambition.clamp(0.0, 1.0);
            polity.leader_wealth = inputs.leader_wealth();
            polity.treasury = inputs.treasury;
        }
        let (coup_pressure, coup_ready) = {
            let polity = self.polities.get(&inputs.tribe_id).unwrap();
            (
                Self::coup_pressure(polity, inputs),
                polity.coup_cooldown <= 0.0,
            )
        };

        if coup_ready && coup_pressure > 0.90 {
            let avg = inputs.avg_wealth().max(0.5);
            let candidate = {
                let polity = self.polities.get(&inputs.tribe_id).unwrap();
                let leader_quality =
                    polity.leader_ambition > 0.65 && polity.leader_wealth > avg * 1.4;
                if leader_quality {
                    polity.leader_id
                } else {
                    inputs.richest_excluding(polity.leader_id).map(|(id, _)| id)
                }
            };
            if let Some(candidate) = candidate {
                let chance = ((coup_pressure - 0.50) * 0.55).clamp(0.05, 0.95);
                let success = coup_roll < chance;
                {
                    let polity = self.polities.get_mut(&inputs.tribe_id).unwrap();
                    polity.coup_cooldown = if success { 210.0 } else { 80.0 };
                    if success {
                        polity.regime = Regime::Dictatorship;
                        polity.leader_id = Some(candidate);
                        polity.legitimacy = (polity.legitimacy * 0.6 + 0.18).clamp(0.05, 0.9);
                        polity.repression = polity.repression.max(0.50);
                        polity.corruption = (polity.corruption + 0.10).min(0.98);
                        polity.laws.speech_freedom =
                            (polity.laws.speech_freedom * 0.4).clamp(0.02, 0.3);
                        polity.laws.court_independence *= 0.5;
                        polity.coups += 1;
                        polity.revolution_cooldown = polity.revolution_cooldown.max(30.0);
                        polity.last_event =
                            Some(format!("Coup installed #{} as dictator", candidate));
                    } else {
                        polity.legitimacy = (polity.legitimacy - 0.08).max(0.02);
                        polity.repression = (polity.repression + 0.12).min(0.95);
                        polity.last_event = Some("Coup attempt failed".to_string());
                    }
                }
                if success {
                    self.total_coups += 1;
                    return Some(InstitutionEvent::Coup {
                        tribe_id: inputs.tribe_id,
                        leader_id: Some(candidate),
                        success: true,
                        new_leader: Some(candidate),
                    });
                }
                return Some(InstitutionEvent::Coup {
                    tribe_id: inputs.tribe_id,
                    leader_id: None,
                    success: false,
                    new_leader: None,
                });
            }
        }

        let (grievance, revolution_ready) = {
            let polity = self.polities.get(&inputs.tribe_id).unwrap();
            (
                Self::revolution_pressure(polity, inputs),
                polity.revolution_cooldown <= 0.0,
            )
        };
        if revolution_ready && grievance > 1.00 {
            let repression = self
                .polities
                .get(&inputs.tribe_id)
                .map(|p| p.repression)
                .unwrap_or(0.0);
            let chance = ((grievance - 0.85) * 0.55 - repression * 0.15).clamp(0.05, 0.95);
            let success = revolution_roll < chance;
            // A revolution can only restore a constitution whose real
            // prerequisites the society already satisfies. It cannot invent a
            // republic or technocracy from slogans alone.
            let new_regime = Regime::from_tier(inputs.government_tier);
            let new_leader = if success {
                inputs.middle_wealth_id(
                    self.polities
                        .get(&inputs.tribe_id)
                        .and_then(|p| p.leader_id),
                )
            } else {
                None
            };
            {
                let polity = self.polities.get_mut(&inputs.tribe_id).unwrap();
                polity.revolution_cooldown = if success { 260.0 } else { 110.0 };
                if success {
                    polity.regime = new_regime;
                    polity.leader_id = new_leader;
                    polity.legitimacy = 0.52;
                    polity.repression = 0.15;
                    polity.corruption = (polity.corruption * 0.45).clamp(0.02, 0.6);
                    polity.laws.speech_freedom = 0.72;
                    polity.laws.tax_progressivity =
                        (polity.laws.tax_progressivity + 0.18).clamp(0.2, 0.9);
                    polity.laws.property_rights =
                        (polity.laws.property_rights + 0.10).clamp(0.1, 0.9);
                    polity.revolutions += 1;
                    polity.coup_cooldown = polity.coup_cooldown.max(120.0);
                    polity.last_event = Some(format!(
                        "Revolution replaced the government with {}",
                        new_regime.name()
                    ));
                } else {
                    polity.legitimacy = (polity.legitimacy - 0.12).max(0.02);
                    polity.repression = (polity.repression + 0.20).min(0.98);
                    polity.last_event = Some("Revolution crushed".to_string());
                }
            }
            if success {
                self.total_revolutions += 1;
                return Some(InstitutionEvent::Revolution {
                    tribe_id: inputs.tribe_id,
                    success: true,
                    new_regime,
                    new_leader,
                });
            }
            return Some(InstitutionEvent::Revolution {
                tribe_id: inputs.tribe_id,
                success: false,
                new_regime,
                new_leader: None,
            });
        }
        None
    }

    fn budget_institutions(&mut self, inputs: &SocietyInputs, events: &mut Vec<InstitutionEvent>) {
        let polity = self.ensure_polity(inputs.tribe_id, inputs.leader_id);
        polity.treasury = inputs.treasury;
        let requirements = CivRequirements::new(inputs.profile.clone());
        let court_cost = 900 as Money;
        let police_cost = 650 as Money;
        let prison_cost = 1_200 as Money;
        if polity.corruption > 0.42
            && polity.courts < 4
            && polity.treasury >= court_cost
            && requirements.institution_allowed(InstitutionKind::Court)
        {
            polity.treasury -= court_cost;
            polity.courts += 1;
            polity.last_event = Some("Funded a courthouse".to_string());
            events.push(InstitutionEvent::CourtBuilt {
                tribe_id: inputs.tribe_id,
                cost: court_cost,
            });
        } else if polity.crime > 0.30
            && polity.police < 6
            && polity.treasury >= police_cost
            && requirements.institution_allowed(InstitutionKind::Police)
        {
            polity.treasury -= police_cost;
            polity.police += 1;
            polity.last_event = Some("Hired a police company".to_string());
            events.push(InstitutionEvent::PoliceHired {
                tribe_id: inputs.tribe_id,
                cost: police_cost,
            });
        } else if polity.crime > 0.24
            && polity.courts > 0
            && polity.prisons < 3
            && polity.treasury >= prison_cost
            && requirements.institution_allowed(InstitutionKind::Prison)
        {
            polity.treasury -= prison_cost;
            polity.prisons += 1;
            polity.last_event = Some("Opened a lawful prison".to_string());
            events.push(InstitutionEvent::PrisonBuilt {
                tribe_id: inputs.tribe_id,
                cost: prison_cost,
            });
        }

        // Corruption skims the treasury through the law layer's officials
        // (`LawSystem::maybe_corruption`), which also records the offender and
        // feeds approval/productivity feedback.
    }

    /// Advance institutions. The internal timer throttles expensive social
    /// analysis to every few simulated days.
    pub fn step(
        &mut self,
        inputs: &[SocietyInputs],
        dt_days: f32,
        year: f64,
    ) -> Vec<InstitutionEvent> {
        self.accum_days += dt_days.max(0.0);
        if self.accum_days < INSTITUTION_INTERVAL_DAYS || inputs.is_empty() {
            return Vec::new();
        }
        let dt = self.accum_days;
        self.accum_days = 0.0;
        let mut events = Vec::new();

        for input in inputs {
            self.ensure_polity(input.tribe_id, input.leader_id);
            self.update_beliefs(input);
            let (corruption, courts, prisons, independence) = self
                .polities
                .get(&input.tribe_id)
                .map(|p| (p.corruption, p.courts, p.prisons, p.laws.court_independence))
                .unwrap_or((0.0, 0, 0, 0.0));
            self.law.set_corruption(input.tribe_id, corruption);
            self.law
                .sync_court(input.tribe_id, courts, prisons, independence);
            if self
                .law
                .ensure_book(input.tribe_id, input.government_tier, corruption, year)
            {
                let development = self
                    .law
                    .book(input.tribe_id)
                    .map(|b| b.development())
                    .unwrap_or(0.0);
                events.push(InstitutionEvent::LawEnacted {
                    tribe_id: input.tribe_id,
                    tier: input.government_tier.name(),
                    development,
                });
            }
            // Laws change gradually; publish only meaningful shifts.
            let law_update = {
                let Some(p) = self.polities.get(&input.tribe_id) else {
                    continue;
                };
                let current = [
                    p.laws.property_rights,
                    p.laws.tax_progressivity,
                    p.laws.speech_freedom,
                    p.laws.court_independence,
                    p.laws.conscription,
                ];
                let names = [
                    "property rights",
                    "tax progressivity",
                    "speech freedom",
                    "court independence",
                    "conscription",
                ];
                let changed = current
                    .iter()
                    .zip(p.reported_laws.iter())
                    .enumerate()
                    .find(|(_, (now, before))| (*now - **before).abs() > 0.08)
                    .map(|(i, _)| (names[i], current[i], current));
                changed
            };
            if let Some((law, value, current)) = law_update {
                if let Some(p) = self.polities.get_mut(&input.tribe_id) {
                    p.reported_laws = current;
                }
                events.push(InstitutionEvent::LawAdopted {
                    tribe_id: input.tribe_id,
                    law,
                    value,
                });
            }
            for p in self.polities.get_mut(&input.tribe_id).into_iter() {
                p.coup_cooldown = (p.coup_cooldown - dt).max(0.0);
                p.revolution_cooldown = (p.revolution_cooldown - dt).max(0.0);
            }

            self.budget_institutions(input, &mut events);

            if let Some(theft) = self.maybe_theft(input, dt) {
                events.push(theft);
            }
            if let Some(report) = self.maybe_assault(input, dt) {
                self.law.report(report);
            }

            // Real crimes are heard by the real court. A polity without a
            // funded bench dismisses the case, which is itself a grievance.
            let outcomes = self.law.try_cases(input.tribe_id, year);
            if !outcomes.is_empty() {
                let mut crime_delta = 0.0_f32;
                let mut legitimacy_delta = 0.0_f32;
                let independent = independence > 0.50;
                for outcome in &outcomes {
                    match outcome.verdict {
                        Verdict::Convicted => {
                            crime_delta -= 0.005;
                            if independent {
                                legitimacy_delta += 0.001;
                            }
                        }
                        Verdict::Acquitted => crime_delta += 0.001,
                        Verdict::Dismissed => {
                            crime_delta += 0.006;
                            legitimacy_delta -= 0.001;
                        }
                        Verdict::Bribed => {
                            crime_delta += 0.008;
                            legitimacy_delta -= 0.003;
                        }
                    }
                }
                if let Some(p) = self.polities.get_mut(&input.tribe_id) {
                    p.crime = (p.crime + crime_delta).clamp(0.0, 0.95);
                    p.legitimacy = (p.legitimacy + legitimacy_delta).clamp(0.02, 0.99);
                }
                events.extend(outcomes.into_iter().map(InstitutionEvent::CourtRuling));
            }

            // Officials skim the treasury and take bribes when oversight is
            // weak. The law layer records the offender; the polity pays.
            let treasury = self
                .polities
                .get(&input.tribe_id)
                .map(|p| p.treasury)
                .unwrap_or(0);
            let official = self
                .polities
                .get(&input.tribe_id)
                .and_then(|p| p.leader_id)
                .or(input.leader_id);
            let corruption_roll = self.rng.gen_range(0.0..1.0_f32);
            if let Some(record) = self.law.maybe_corruption(
                input.tribe_id,
                treasury,
                corruption,
                official,
                year,
                dt,
                corruption_roll,
            ) {
                if let Some(p) = self.polities.get_mut(&input.tribe_id) {
                    p.treasury = (p.treasury - record.amount).max(0);
                    p.corruption = (p.corruption + 0.002).min(0.98);
                    p.legitimacy = (p.legitimacy - 0.0015).max(0.02);
                }
                events.push(InstitutionEvent::OfficialCorruption {
                    tribe_id: input.tribe_id,
                    official: record.official,
                    kind: record.kind.name(),
                    amount: record.amount,
                });
            }

            let coup_roll = self.rng.gen_range(0.0..1.0_f32);
            let revolution_roll = self.rng.gen_range(0.0..1.0_f32);
            if let Some(event) = self.evaluate_power_shift(input, coup_roll, revolution_roll) {
                match &event {
                    InstitutionEvent::Coup {
                        success: true,
                        new_leader,
                        ..
                    } => {
                        events.push(event.clone());
                        events.push(InstitutionEvent::RegimeChanged {
                            tribe_id: input.tribe_id,
                            regime: Regime::Dictatorship,
                            leader_id: *new_leader,
                        });
                    }
                    InstitutionEvent::Revolution {
                        success: true,
                        new_regime,
                        new_leader,
                        ..
                    } => {
                        events.push(event.clone());
                        events.push(InstitutionEvent::RegimeChanged {
                            tribe_id: input.tribe_id,
                            regime: *new_regime,
                            leader_id: *new_leader,
                        });
                    }
                    _ => events.push(event),
                }
            }
        }

        for e in &events {
            self.push_log(year, e.describe());
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unequal_inputs() -> SocietyInputs {
        let mut members = vec![WealthSnapshot {
            id: 1,
            wealth: 90.0,
        }];
        for id in 2..=12 {
            members.push(WealthSnapshot { id, wealth: 0.6 });
        }
        SocietyInputs {
            tribe_id: 1,
            population: 12,
            hungry: 9,
            sick: 0,
            homeless: 2,
            at_war: false,
            era: 5,
            approval: 0.25,
            tax_rate: 0.5,
            food_price: 3.0,
            food_stock: 5.0,
            treasury: 0,
            members,
            leader_id: Some(1),
            leader_ambition: 0.95,
            government_tier: GovernmentTier::TribalCouncil,
            profile: CivProfile::default(),
        }
    }

    #[test]
    fn theft_occurs_and_only_moves_existing_wealth() {
        let mut institutions = Institutions::new(42);
        let mut inputs = unequal_inputs();
        let total_before: f32 = inputs.members.iter().map(|m| m.wealth).sum();
        let mut wallets: BTreeMap<u64, f32> =
            inputs.members.iter().map(|m| (m.id, m.wealth)).collect();
        let mut thefts = 0;
        for _ in 0..120 {
            for event in institutions.step(&[inputs.clone()], 5.0, 1.0) {
                if let InstitutionEvent::Theft {
                    thief_id,
                    victim_id,
                    amount,
                    ..
                } = event
                {
                    let available = wallets.get(&victim_id).copied().unwrap_or(0.0).max(0.0);
                    let moved = amount.min(available);
                    if moved <= 0.0 {
                        continue;
                    }
                    thefts += 1;
                    *wallets.get_mut(&thief_id).unwrap() += moved;
                    *wallets.get_mut(&victim_id).unwrap() -= moved;
                }
            }
            for member in &mut inputs.members {
                member.wealth = wallets.get(&member.id).copied().unwrap_or(0.0);
            }
        }
        let total_after: f32 = wallets.values().sum();
        assert!(thefts > 0, "high crime conditions produced no theft");
        assert!(
            (total_after - total_before).abs() < 0.05,
            "theft created or destroyed wealth: {} -> {}",
            total_before,
            total_after
        );
        assert!(wallets.values().all(|w| *w >= -0.01));
        assert!(institutions.total_thefts > 0);
    }

    #[test]
    fn coup_turns_weak_republic_into_dictatorship() {
        let mut institutions = Institutions::new(7);
        let inputs = unequal_inputs();
        {
            let polity = institutions.ensure_polity(1, Some(1));
            polity.regime = Regime::Republic;
            polity.legitimacy = 0.05;
            polity.corruption = 0.9;
            polity.repression = 0.0;
            polity.police = 0;
            polity.courts = 0;
            polity.coup_cooldown = 0.0;
            polity.revolution_cooldown = 999.0;
        }
        let event = institutions
            .evaluate_power_shift(&inputs, 0.0, 1.0)
            .expect("coup should be attempted");
        assert!(matches!(
            event,
            InstitutionEvent::Coup {
                success: true,
                new_leader: Some(1),
                ..
            }
        ));
        assert_eq!(institutions.regime(1), Regime::Dictatorship);
        assert!(institutions.is_authoritarian(1));
    }

    #[test]
    fn no_coup_when_legitimate_and_equal() {
        let mut institutions = Institutions::new(9);
        let mut inputs = unequal_inputs();
        inputs.members = (1..=12)
            .map(|id| WealthSnapshot { id, wealth: 4.0 })
            .collect();
        inputs.hungry = 0;
        inputs.approval = 0.95;
        inputs.leader_ambition = 0.1;
        inputs.leader_id = Some(1);
        {
            let polity = institutions.ensure_polity(1, Some(1));
            polity.regime = Regime::Republic;
            polity.legitimacy = 0.95;
            polity.corruption = 0.05;
            polity.repression = 0.0;
            polity.coup_cooldown = 0.0;
            polity.revolution_cooldown = 0.0;
        }
        assert!(institutions
            .evaluate_power_shift(&inputs, 0.0, 0.0)
            .is_none());
        assert_eq!(institutions.regime(1), Regime::Republic);
    }

    #[test]
    fn revolution_overthrows_a_corrupt_dictatorship() {
        let mut institutions = Institutions::new(13);
        let mut inputs = unequal_inputs();
        inputs.leader_ambition = 0.0;
        inputs.era = 5;
        inputs.government_tier = GovernmentTier::Republic;
        {
            let polity = institutions.ensure_polity(1, Some(1));
            polity.regime = Regime::Dictatorship;
            polity.legitimacy = 0.04;
            polity.corruption = 0.95;
            polity.repression = 0.02;
            polity.police = 0;
            polity.courts = 0;
            polity.coup_cooldown = 999.0;
            polity.revolution_cooldown = 0.0;
        }
        let event = institutions
            .evaluate_power_shift(&inputs, 1.0, 0.0)
            .expect("revolution should be attempted");
        match event {
            InstitutionEvent::Revolution {
                success: true,
                new_regime,
                ..
            } => {
                assert_ne!(new_regime, Regime::Dictatorship);
                assert_eq!(new_regime, Regime::Republic);
            }
            other => panic!("expected successful revolution, got {:?}", other),
        }
        assert_eq!(institutions.regime(1), Regime::Republic);
        assert!(institutions.total_revolutions > 0);
    }

    #[test]
    fn oppression_can_crush_a_revolution() {
        let mut institutions = Institutions::new(17);
        let mut inputs = unequal_inputs();
        inputs.leader_ambition = 0.0;
        {
            let polity = institutions.ensure_polity(1, Some(1));
            polity.regime = Regime::Dictatorship;
            polity.legitimacy = 0.04;
            polity.corruption = 0.95;
            polity.repression = 0.95;
            polity.police = 12;
            polity.courts = 4;
            polity.coup_cooldown = 999.0;
            polity.revolution_cooldown = 0.0;
        }
        let event = institutions
            .evaluate_power_shift(&inputs, 1.0, 0.99)
            .expect("revolution should at least be attempted");
        assert!(matches!(
            event,
            InstitutionEvent::Revolution { success: false, .. }
        ));
        assert_eq!(institutions.regime(1), Regime::Dictatorship);
    }

    #[test]
    fn court_budget_is_blocked_without_written_law() {
        let mut institutions = Institutions::new(21);
        let mut inputs = unequal_inputs();
        inputs.population = 30;
        inputs.treasury = 5_000;
        {
            let polity = institutions.ensure_polity(1, Some(1));
            polity.corruption = 0.90;
            polity.courts = 0;
        }
        let mut events = Vec::new();
        institutions.budget_institutions(&inputs, &mut events);
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, InstitutionEvent::CourtBuilt { .. })),
            "a court appeared without writing/laws: {:?}",
            events
        );
        assert_eq!(institutions.polity(1).unwrap().courts, 0);

        inputs.profile = CivProfile {
            population: 30,
            discoveries: crate::sim::brain::Discovery::Writing as u16,
            buildings: 3,
            laws: 0.35,
            ..CivProfile::default()
        };
        let mut events = Vec::new();
        institutions.budget_institutions(&inputs, &mut events);
        assert!(events
            .iter()
            .any(|e| matches!(e, InstitutionEvent::CourtBuilt { .. })));
        assert_eq!(institutions.polity(1).unwrap().courts, 1);
    }
}
