//! Formal law codes, courts, punishment and official corruption.
//!
//! Law is not an authored policy switch. A government tier slowly codifies
//! property, trade, violence, tax and labour rules; the resulting code decides
//! how much evidence a court needs and which punishment is available. Courts
//! receive real crime reports from the rest of the simulation (theft, assault,
//! wartime sabotage, treason and bribery), weigh evidence against their own
//! independence and social bias, and return a verdict. Officials can skim the
//! treasury or take bribes, which feeds back into approval and productivity.
//!
//! Everything here is deterministic: `judge_case` and `maybe_corruption` take
//! explicit rolls, and the owning system uses its own seeded RNG.

use crate::sim::economy::{money_from_units, money_to_units, Money};
use crate::sim::prerequisites::GovernmentTier;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::{BTreeMap, VecDeque};

pub const MAX_PENDING_CASES: usize = 256;
pub const MAX_CASE_HISTORY: usize = 32;
pub const MAX_CORRUPTION_HISTORY: usize = 32;

// ---------------------------------------------------------------------------
// Law codes
// ---------------------------------------------------------------------------

/// The five areas a polity writes rules for. Different government tiers codify
/// different areas: a tribal council has custom about violence and property,
/// while trade, taxes and labour law arrive with chiefdoms and kingdoms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LawArea {
    Property,
    Trade,
    Violence,
    Taxes,
    Labor,
}

impl LawArea {
    pub const ALL: [LawArea; 5] = [
        LawArea::Property,
        LawArea::Trade,
        LawArea::Violence,
        LawArea::Taxes,
        LawArea::Labor,
    ];

    pub fn name(self) -> &'static str {
        match self {
            LawArea::Property => "property",
            LawArea::Trade => "trade",
            LawArea::Violence => "violence",
            LawArea::Taxes => "taxes",
            LawArea::Labor => "labour",
        }
    }

    pub fn index(self) -> usize {
        match self {
            LawArea::Property => 0,
            LawArea::Trade => 1,
            LawArea::Violence => 2,
            LawArea::Taxes => 3,
            LawArea::Labor => 4,
        }
    }

    /// The first tier that writes a real code for this area.
    pub fn first_tier(self) -> GovernmentTier {
        match self {
            LawArea::Property | LawArea::Violence => GovernmentTier::TribalCouncil,
            LawArea::Trade => GovernmentTier::Chiefdom,
            LawArea::Taxes | LawArea::Labor => GovernmentTier::Kingdom,
        }
    }
}

/// One written rule. `severity` is how hard the penalty is; `coverage` is how
/// consistently the rule is actually enforced across the settlement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LawCode {
    pub area: LawArea,
    pub severity: f32,
    pub coverage: f32,
    pub enacted_year: f64,
    pub tier: GovernmentTier,
}

/// A tribe's written code. Areas above the current tier stay unwritten.
#[derive(Clone, Debug, PartialEq)]
pub struct LawBook {
    pub tribe_id: u32,
    pub codes: [Option<LawCode>; 5],
    pub last_revision_year: f64,
}

impl LawBook {
    pub fn for_tier(tribe_id: u32, tier: GovernmentTier) -> Self {
        let mut book = Self {
            tribe_id,
            codes: [None; 5],
            last_revision_year: -999.0,
        };
        book.revise(tier, 0.0, 0.0);
        book
    }

    pub fn code(&self, area: LawArea) -> Option<&LawCode> {
        self.codes[area.index()].as_ref()
    }

    pub fn severity(&self, area: LawArea) -> f32 {
        self.code(area).map(|c| c.severity).unwrap_or(0.0)
    }

    pub fn coverage(&self, area: LawArea) -> f32 {
        self.code(area).map(|c| c.coverage).unwrap_or(0.0)
    }

    /// Composite legal development, 0..1. Used by prerequisites and readouts.
    pub fn development(&self) -> f32 {
        let sum: f32 = self.codes.iter().flatten().map(|c| c.coverage).sum();
        (sum / LawArea::ALL.len() as f32).clamp(0.0, 1.0)
    }

    /// Re-write the code for a new tier and corruption level. Returns true when
    /// anything materially changed, so callers can publish one bounded event.
    pub fn revise(&mut self, tier: GovernmentTier, corruption: f32, year: f64) -> bool {
        let mut changed = false;
        for area in LawArea::ALL {
            let idx = area.index();
            if tier.index() < area.first_tier().index() {
                if self.codes[idx].is_some() {
                    self.codes[idx] = None;
                    changed = true;
                }
                continue;
            }
            let target = severity_for(tier, area, corruption);
            let coverage = coverage_for(tier);
            let should_write = match self.codes[idx] {
                Some(code) => {
                    code.tier != tier
                        || (code.severity - target).abs() > 0.05
                        || (code.coverage - coverage).abs() > 0.05
                }
                None => true,
            };
            if should_write {
                self.codes[idx] = Some(LawCode {
                    area,
                    severity: target,
                    coverage,
                    enacted_year: year,
                    tier,
                });
                changed = true;
            }
        }
        if changed {
            self.last_revision_year = year;
        }
        changed
    }
}

fn severity_for(tier: GovernmentTier, area: LawArea, corruption: f32) -> f32 {
    let i = tier.index().min(5) as usize;
    let base = match area {
        LawArea::Property => [0.18, 0.36, 0.55, 0.66, 0.80, 0.86][i],
        LawArea::Trade => [0.08, 0.22, 0.46, 0.60, 0.76, 0.84][i],
        LawArea::Violence => [0.78, 0.72, 0.66, 0.60, 0.46, 0.34][i],
        LawArea::Taxes => [0.12, 0.34, 0.58, 0.68, 0.52, 0.56][i],
        LawArea::Labor => [0.46, 0.54, 0.62, 0.58, 0.26, 0.16][i],
    };
    let capture = (corruption.clamp(0.0, 1.0) - 0.35).max(0.0);
    let adjusted = match area {
        // Captured states gut the rules that protect property and trade, and
        // harden the rules used against the poor.
        LawArea::Property | LawArea::Trade => base * (1.0 - capture * 0.55),
        LawArea::Violence => base + capture * 0.28,
        LawArea::Taxes => base + capture * 0.15,
        LawArea::Labor => base * (1.0 - capture * 0.20),
    };
    adjusted.clamp(0.02, 0.98)
}

fn coverage_for(tier: GovernmentTier) -> f32 {
    (0.20 + tier.index() as f32 * 0.135).clamp(0.0, 0.92)
}

// ---------------------------------------------------------------------------
// Crimes and courts
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrimeKind {
    Theft,
    Assault,
    Sabotage,
    Treason,
    Bribery,
}

impl CrimeKind {
    pub fn name(self) -> &'static str {
        match self {
            CrimeKind::Theft => "theft",
            CrimeKind::Assault => "assault",
            CrimeKind::Sabotage => "sabotage",
            CrimeKind::Treason => "treason",
            CrimeKind::Bribery => "bribery",
        }
    }

    pub fn law_area(self) -> LawArea {
        match self {
            CrimeKind::Theft => LawArea::Property,
            CrimeKind::Assault => LawArea::Violence,
            CrimeKind::Sabotage => LawArea::Property,
            CrimeKind::Treason => LawArea::Violence,
            CrimeKind::Bribery => LawArea::Trade,
        }
    }

    pub fn seriousness(self) -> f32 {
        match self {
            CrimeKind::Theft => 0.30,
            CrimeKind::Assault => 0.52,
            CrimeKind::Sabotage => 0.72,
            CrimeKind::Treason => 0.92,
            CrimeKind::Bribery => 0.60,
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => CrimeKind::Theft,
            1 => CrimeKind::Assault,
            2 => CrimeKind::Sabotage,
            3 => CrimeKind::Treason,
            4 => CrimeKind::Bribery,
            _ => return None,
        })
    }

    pub fn to_u8(self) -> u8 {
        match self {
            CrimeKind::Theft => 0,
            CrimeKind::Assault => 1,
            CrimeKind::Sabotage => 2,
            CrimeKind::Treason => 3,
            CrimeKind::Bribery => 4,
        }
    }
}

/// A reported crime. Evidence and the accused's social status are measured by
/// the caller from real people and real institutions; nothing is scripted.
#[derive(Clone, Debug)]
pub struct CrimeReport {
    pub tribe_id: u32,
    pub kind: CrimeKind,
    pub accused: Option<u64>,
    pub victim: Option<u64>,
    /// 0..1 strength of the case (witnesses, physical traces, police work).
    pub evidence: f32,
    /// Material damage in wealth units, used to bound fines.
    pub damage: f32,
    /// 0 = poorest citizen, 1 = richest/leader. A captured court protects it.
    pub accused_status: f32,
    pub year: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Acquitted,
    Convicted,
    Dismissed,
    /// A guilty accused bought the verdict. The court still records the case.
    Bribed,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::Acquitted => "acquitted",
            Verdict::Convicted => "convicted",
            Verdict::Dismissed => "dismissed",
            Verdict::Bribed => "bribe accepted",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Punishment {
    None,
    Fine { amount: Money },
    Labor { days: f32 },
    Exile,
    Prison { days: f32 },
}

impl Punishment {
    pub fn name(self) -> &'static str {
        match self {
            Punishment::None => "none",
            Punishment::Fine { .. } => "fine",
            Punishment::Labor { .. } => "labour",
            Punishment::Exile => "exile",
            Punishment::Prison { .. } => "prison",
        }
    }
}

/// Per-tribe court. `benches` and `prisons` mirror real funded institutions.
#[derive(Clone, Debug)]
pub struct Court {
    pub tribe_id: u32,
    pub benches: u16,
    pub prisons: u16,
    pub independence: f32,
    /// 1 - independence, plus capture. A biased court convicts the poor and
    /// lets the wealthy walk.
    pub bias: f32,
    pub backlog: u32,
    pub cases: u64,
    pub convictions: u64,
    pub acquittals: u64,
    pub bribes: Money,
}

impl Court {
    pub fn new(tribe_id: u32) -> Self {
        Self {
            tribe_id,
            benches: 0,
            prisons: 0,
            independence: 0.2,
            bias: 0.84,
            backlog: 0,
            cases: 0,
            convictions: 0,
            acquittals: 0,
            bribes: 0,
        }
    }

    pub fn sync(&mut self, benches: u16, prisons: u16, independence: f32) {
        self.benches = benches;
        self.prisons = prisons;
        self.independence = independence.clamp(0.0, 1.0);
        self.bias = (1.0 - self.independence * 0.78).clamp(0.0, 1.0);
    }

    /// Two cases per bench per institutional cycle.
    pub fn capacity(&self) -> usize {
        (self.benches as usize).saturating_mul(2)
    }
}

/// Result of one court hearing.
#[derive(Clone, Debug)]
pub struct CourtOutcome {
    pub id: u64,
    pub tribe_id: u32,
    pub kind: CrimeKind,
    pub accused: Option<u64>,
    pub victim: Option<u64>,
    pub evidence: f32,
    pub effective_evidence: f32,
    pub bias: f32,
    pub verdict: Verdict,
    pub punishment: Punishment,
    pub bribe: Money,
    pub year: f64,
}

impl CourtOutcome {
    pub fn guilty(&self) -> bool {
        matches!(self.verdict, Verdict::Convicted | Verdict::Bribed)
    }

    pub fn describe(&self) -> String {
        let who = self
            .accused
            .map(|id| format!("#{id}"))
            .unwrap_or_else(|| "an unknown defendant".to_string());
        let sentence = match self.punishment {
            Punishment::None => String::new(),
            Punishment::Fine { amount } => format!(", fine {:.2}", money_to_units(amount)),
            Punishment::Labor { days } => format!(", {:.0} days labour", days),
            Punishment::Exile => ", exile".to_string(),
            Punishment::Prison { days } => format!(", {:.0} days prison", days),
        };
        format!(
            "{} {} for {}{}{}",
            who,
            self.verdict.name(),
            self.kind.name(),
            sentence,
            if self.bribe > 0 {
                format!(" (bribe {:.2})", money_to_units(self.bribe))
            } else {
                String::new()
            }
        )
    }
}

/// Pure, deterministic judgment. The same function is used by the simulation
/// and by tests with explicit rolls.
pub fn judge_case(
    report: &CrimeReport,
    book: Option<&LawBook>,
    court: &Court,
    case_id: u64,
    roll: f32,
) -> CourtOutcome {
    let area = report.kind.law_area();
    let severity = book.map(|b| b.severity(area)).unwrap_or(0.0);
    let coverage = book.map(|b| b.coverage(area)).unwrap_or(0.0);
    let bias = court.bias.clamp(0.0, 1.0);
    let status = report.accused_status.clamp(0.0, 1.0);
    let law_support = coverage * 0.22 + severity * 0.12;
    let status_shift = bias * (0.30 * (1.0 - status) - 0.42 * status);
    let effective =
        (report.evidence.clamp(0.0, 1.0) * (0.65 + 0.35 * coverage) + law_support + status_shift)
            .clamp(0.0, 1.0);
    let convict_probability = 1.0 / (1.0 + (-(effective - 0.5) * 7.0).exp());
    let convict = report.accused.is_some()
        && court.benches > 0
        && roll.clamp(0.0, 1.0) < convict_probability;

    let mut verdict = if report.accused.is_none() || court.benches == 0 {
        Verdict::Dismissed
    } else if convict {
        Verdict::Convicted
    } else {
        Verdict::Acquitted
    };

    // A captured court can sell a guilty verdict when the accused is elite.
    let bribe_roll = (roll.clamp(0.0, 1.0) * 7.31 + 0.17).fract();
    let bribe_chance = bias * 0.30 * status;
    let mut bribe = 0;
    if convict && bribe_roll < bribe_chance {
        let amount =
            money_from_units((report.damage.max(0.5) * (0.6 + severity)).clamp(0.5, 40.0));
        if amount > 0 {
            verdict = Verdict::Bribed;
            bribe = amount;
        }
    }

    let punishment = if verdict == Verdict::Convicted {
        sentence_for(report, severity, court, roll)
    } else {
        Punishment::None
    };

    CourtOutcome {
        id: case_id,
        tribe_id: report.tribe_id,
        kind: report.kind,
        accused: report.accused,
        victim: report.victim,
        evidence: report.evidence.clamp(0.0, 1.0),
        effective_evidence: effective,
        bias,
        verdict,
        punishment,
        bribe,
        year: report.year,
    }
}

fn sentence_for(
    report: &CrimeReport,
    severity: f32,
    court: &Court,
    roll: f32,
) -> Punishment {
    let fine = money_from_units(
        (report.damage.max(0.4) * (0.7 + severity * 1.6)).clamp(0.5, 80.0),
    );
    let labor_days = 4.0 + severity * 18.0;
    let prison_days = 15.0 + severity * 45.0;
    match report.kind {
        CrimeKind::Theft => {
            if severity < 0.40 && roll > 0.18 {
                Punishment::Fine { amount: fine }
            } else if court.prisons > 0 {
                Punishment::Prison { days: prison_days }
            } else {
                Punishment::Labor { days: labor_days }
            }
        }
        CrimeKind::Assault => {
            if court.prisons > 0 {
                Punishment::Prison { days: prison_days }
            } else if severity > 0.66 {
                Punishment::Labor { days: labor_days }
            } else {
                Punishment::Fine { amount: fine }
            }
        }
        CrimeKind::Sabotage => {
            if court.prisons > 0 {
                Punishment::Prison { days: prison_days }
            } else {
                Punishment::Exile
            }
        }
        CrimeKind::Treason => {
            if severity > 0.72 && court.prisons == 0 {
                Punishment::Exile
            } else if court.prisons > 0 {
                Punishment::Prison { days: prison_days }
            } else {
                Punishment::Exile
            }
        }
        CrimeKind::Bribery => Punishment::Fine { amount: fine },
    }
}

// ---------------------------------------------------------------------------
// Corruption
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CorruptionKind {
    Skim,
    Bribe,
}

impl CorruptionKind {
    pub fn name(self) -> &'static str {
        match self {
            CorruptionKind::Skim => "skimming",
            CorruptionKind::Bribe => "bribe",
        }
    }
}

#[derive(Clone, Debug)]
pub struct CorruptionRecord {
    pub id: u64,
    pub tribe_id: u32,
    pub official: Option<u64>,
    pub kind: CorruptionKind,
    pub amount: Money,
    pub year: f64,
}

#[derive(Clone, Debug)]
pub struct LawStats {
    pub tribe_id: u32,
    pub cases: u64,
    pub convictions: u64,
    pub acquittals: u64,
    pub dismissed: u64,
    pub bribed: u64,
    pub fines: Money,
    pub labor_days: f32,
    pub exiles: u32,
    pub prison_days: f32,
    pub bribes: Money,
    pub skimmed: Money,
    pub last_verdict: Option<String>,
}

impl LawStats {
    pub fn new(tribe_id: u32) -> Self {
        Self {
            tribe_id,
            cases: 0,
            convictions: 0,
            acquittals: 0,
            dismissed: 0,
            bribed: 0,
            fines: 0,
            labor_days: 0.0,
            exiles: 0,
            prison_days: 0.0,
            bribes: 0,
            skimmed: 0,
            last_verdict: None,
        }
    }
}

/// Numbers-only snapshot for UI and telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LegalReadout {
    pub tribe_id: u32,
    pub law_development: f32,
    pub cases: u64,
    pub convictions: u64,
    pub acquittals: u64,
    pub dismissed: u64,
    pub bribed: u64,
    pub fines: Money,
    pub labor_days: f32,
    pub exiles: u32,
    pub prison_days: f32,
    pub bribes: Money,
    pub skimmed: Money,
    pub corruption: f32,
    pub productivity: f32,
    pub approval_effect: f32,
}

// ---------------------------------------------------------------------------
// System
// ---------------------------------------------------------------------------

pub struct LawSystem {
    pub books: BTreeMap<u32, LawBook>,
    pub courts: BTreeMap<u32, Court>,
    pub stats: BTreeMap<u32, LawStats>,
    pub pending: VecDeque<CrimeReport>,
    pub outcomes: VecDeque<CourtOutcome>,
    pub corruption: VecDeque<CorruptionRecord>,
    pub levels: BTreeMap<u32, f32>,
    pub total_crimes: u64,
    pub total_convictions: u64,
    pub total_acquittals: u64,
    pub total_dismissed: u64,
    pub total_bribes: u64,
    pub total_fines: Money,
    pub total_labor_days: f32,
    pub next_case_id: u64,
    pub next_corruption_id: u64,
    rng: StdRng,
}

impl LawSystem {
    pub fn new(seed: u64) -> Self {
        Self {
            books: BTreeMap::new(),
            courts: BTreeMap::new(),
            stats: BTreeMap::new(),
            pending: VecDeque::new(),
            outcomes: VecDeque::new(),
            corruption: VecDeque::new(),
            levels: BTreeMap::new(),
            total_crimes: 0,
            total_convictions: 0,
            total_acquittals: 0,
            total_dismissed: 0,
            total_bribes: 0,
            total_fines: 0,
            total_labor_days: 0.0,
            next_case_id: 1,
            next_corruption_id: 1,
            rng: StdRng::seed_from_u64(seed ^ 0x1A2B_3C4D_5E6F),
        }
    }

    /// Create or revise a tribe's code. Returns true when a new rule or a
    /// material revision was written.
    pub fn ensure_book(
        &mut self,
        tribe_id: u32,
        tier: GovernmentTier,
        corruption: f32,
        year: f64,
    ) -> bool {
        let existed = self.books.contains_key(&tribe_id);
        let book = self
            .books
            .entry(tribe_id)
            .or_insert_with(|| LawBook::for_tier(tribe_id, tier));
        let revised = book.revise(tier, corruption, year);
        !existed || revised
    }

    pub fn book(&self, tribe_id: u32) -> Option<&LawBook> {
        self.books.get(&tribe_id)
    }

    pub fn sync_court(&mut self, tribe_id: u32, benches: u16, prisons: u16, independence: f32) {
        self.courts
            .entry(tribe_id)
            .or_insert_with(|| Court::new(tribe_id))
            .sync(benches, prisons, independence);
    }

    pub fn court(&self, tribe_id: u32) -> Option<&Court> {
        self.courts.get(&tribe_id)
    }

    pub fn set_corruption(&mut self, tribe_id: u32, level: f32) {
        self.levels.insert(tribe_id, level.clamp(0.0, 1.0));
    }

    pub fn report(&mut self, report: CrimeReport) {
        if self.pending.len() >= MAX_PENDING_CASES {
            self.pending.pop_front();
        }
        self.total_crimes = self.total_crimes.saturating_add(1);
        self.pending.push_back(report);
    }

    /// Hear up to the court's capacity for this tribe. Cases without a court
    /// are dismissed (recorded as a failure of justice, not silently dropped).
    pub fn try_cases(&mut self, tribe_id: u32, year: f64) -> Vec<CourtOutcome> {
        let court = self
            .courts
            .get(&tribe_id)
            .cloned()
            .unwrap_or_else(|| Court::new(tribe_id));
        let book = self.books.get(&tribe_id).cloned();
        let capacity = court.capacity();
        let mut selected: Vec<CrimeReport> = Vec::new();
        let mut remaining: VecDeque<CrimeReport> = VecDeque::with_capacity(self.pending.len());
        for report in self.pending.drain(..) {
            if report.tribe_id == tribe_id
                && selected.len() < if capacity == 0 { usize::MAX } else { capacity }
            {
                selected.push(report);
            } else {
                remaining.push_back(report);
            }
        }
        self.pending = remaining;
        if selected.is_empty() {
            return Vec::new();
        }

        let mut outcomes = Vec::with_capacity(selected.len());
        for mut report in selected {
            report.year = year;
            let roll = self.rng.gen_range(0.0..1.0_f32);
            let case_id = self.next_case_id;
            self.next_case_id = self.next_case_id.saturating_add(1);
            let outcome = judge_case(&report, book.as_ref(), &court, case_id, roll);
            let stats = self
                .stats
                .entry(tribe_id)
                .or_insert_with(|| LawStats::new(tribe_id));
            Self::record_outcome(stats, &outcome, &mut self.total_fines, &mut self.total_labor_days);
            outcomes.push(outcome);
        }
        {
            let court = self.courts.entry(tribe_id).or_insert_with(|| Court::new(tribe_id));
            for outcome in &outcomes {
                court.cases += 1;
                match outcome.verdict {
                    Verdict::Convicted => court.convictions += 1,
                    Verdict::Acquitted => court.acquittals += 1,
                    Verdict::Bribed => {
                        court.convictions += 1;
                        court.bribes += outcome.bribe;
                    }
                    Verdict::Dismissed => {}
                }
            }
            court.backlog = self
                .pending
                .iter()
                .filter(|r| r.tribe_id == tribe_id)
                .count() as u32;
        }
        for outcome in &outcomes {
            if self.outcomes.len() >= MAX_CASE_HISTORY {
                self.outcomes.pop_front();
            }
            self.outcomes.push_back(outcome.clone());
            match outcome.verdict {
                Verdict::Convicted => self.total_convictions += 1,
                Verdict::Acquitted => self.total_acquittals += 1,
                Verdict::Dismissed => self.total_dismissed += 1,
                Verdict::Bribed => self.total_bribes += 1,
            }
        }
        outcomes
    }

    fn record_outcome(
        stats: &mut LawStats,
        outcome: &CourtOutcome,
        total_fines: &mut Money,
        total_labor_days: &mut f32,
    ) {
        stats.cases += 1;
        match outcome.verdict {
            Verdict::Convicted => {
                stats.convictions += 1;
                match outcome.punishment {
                    Punishment::Fine { amount } => {
                        stats.fines += amount;
                        *total_fines += amount;
                    }
                    Punishment::Labor { days } => {
                        stats.labor_days += days;
                        *total_labor_days += days;
                    }
                    Punishment::Exile => stats.exiles += 1,
                    Punishment::Prison { days } => stats.prison_days += days,
                    Punishment::None => {}
                }
            }
            Verdict::Acquitted => stats.acquittals += 1,
            Verdict::Dismissed => stats.dismissed += 1,
            Verdict::Bribed => {
                stats.bribed += 1;
                stats.bribes += outcome.bribe;
            }
        }
        stats.last_verdict = Some(outcome.describe());
    }

    /// An official skims the treasury or takes a bribe. Probability is the
    /// official corruption level times the elapsed institutional period.
    #[allow(clippy::too_many_arguments)]
    pub fn maybe_corruption(
        &mut self,
        tribe_id: u32,
        treasury: Money,
        corruption: f32,
        official: Option<u64>,
        year: f64,
        dt_days: f32,
        roll: f32,
    ) -> Option<CorruptionRecord> {
        let level = corruption.clamp(0.0, 1.0);
        if treasury < 120 || level < 0.08 {
            return None;
        }
        let probability = (level * dt_days.clamp(0.0, 10.0) / 110.0).clamp(0.0, 0.50);
        if roll.clamp(0.0, 1.0) >= probability {
            return None;
        }
        let amount = ((treasury as f64 * level as f64 * 0.012).round() as Money)
            .max(1)
            .min((treasury / 3).max(1));
        let secondary = (roll.clamp(0.0, 1.0) * 7.31 + 0.17).fract();
        let kind = if secondary < 0.68 {
            CorruptionKind::Skim
        } else {
            CorruptionKind::Bribe
        };
        let record = CorruptionRecord {
            id: self.next_corruption_id,
            tribe_id,
            official,
            kind,
            amount,
            year,
        };
        self.next_corruption_id = self.next_corruption_id.saturating_add(1);
        if self.corruption.len() >= MAX_CORRUPTION_HISTORY {
            self.corruption.pop_front();
        }
        self.corruption.push_back(record.clone());
        let stats = self
            .stats
            .entry(tribe_id)
            .or_insert_with(|| LawStats::new(tribe_id));
        match kind {
            CorruptionKind::Skim => stats.skimmed += amount,
            CorruptionKind::Bribe => stats.bribes += amount,
        }
        Some(record)
    }

    pub fn approval_effect(&self, tribe_id: u32) -> f32 {
        let level = self.levels.get(&tribe_id).copied().unwrap_or(0.0);
        let stats = self.stats.get(&tribe_id);
        let cases = stats.map(|s| s.cases.max(1) as f32).unwrap_or(1.0);
        let convictions = stats.map(|s| s.convictions as f32).unwrap_or(0.0);
        let bribed = stats.map(|s| s.bribed as f32).unwrap_or(0.0);
        let dismissed = stats.map(|s| s.dismissed as f32).unwrap_or(0.0);
        let independence = self
            .courts
            .get(&tribe_id)
            .map(|c| c.independence)
            .unwrap_or(0.0);
        ((convictions / cases) * independence * 0.05
            - level * 0.12
            - (bribed / cases) * 0.20
            - (dismissed / cases) * 0.10)
            .clamp(-0.24, 0.05)
    }

    pub fn productivity_multiplier(&self, tribe_id: u32) -> f32 {
        let level = self.levels.get(&tribe_id).copied().unwrap_or(0.0);
        let skim = self.stats.get(&tribe_id).map(|s| s.skimmed).unwrap_or(0);
        let skim_ratio = if skim > 0 {
            (skim as f32 / (skim as f32 + 2_000.0)).min(1.0)
        } else {
            0.0
        };
        (1.0 - level * 0.15 - skim_ratio * 0.10).clamp(0.55, 1.0)
    }

    pub fn readout(&self, tribe_id: u32) -> LegalReadout {
        let stats = self.stats.get(&tribe_id);
        LegalReadout {
            tribe_id,
            law_development: self
                .books
                .get(&tribe_id)
                .map(|b| b.development())
                .unwrap_or(0.0),
            cases: stats.map(|s| s.cases).unwrap_or(0),
            convictions: stats.map(|s| s.convictions).unwrap_or(0),
            acquittals: stats.map(|s| s.acquittals).unwrap_or(0),
            dismissed: stats.map(|s| s.dismissed).unwrap_or(0),
            bribed: stats.map(|s| s.bribed).unwrap_or(0),
            fines: stats.map(|s| s.fines).unwrap_or(0),
            labor_days: stats.map(|s| s.labor_days).unwrap_or(0.0),
            exiles: stats.map(|s| s.exiles).unwrap_or(0),
            prison_days: stats.map(|s| s.prison_days).unwrap_or(0.0),
            bribes: stats.map(|s| s.bribes).unwrap_or(0),
            skimmed: stats.map(|s| s.skimmed).unwrap_or(0),
            corruption: self.levels.get(&tribe_id).copied().unwrap_or(0.0),
            productivity: self.productivity_multiplier(tribe_id),
            approval_effect: self.approval_effect(tribe_id),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn court(independence: f32, benches: u16, prisons: u16) -> Court {
        let mut court = Court::new(1);
        court.sync(benches, prisons, independence);
        court
    }

    fn report(kind: CrimeKind, evidence: f32, status: f32) -> CrimeReport {
        CrimeReport {
            tribe_id: 1,
            kind,
            accused: Some(10),
            victim: Some(11),
            evidence,
            damage: 4.0,
            accused_status: status,
            year: 3.0,
        }
    }

    #[test]
    fn law_codes_follow_government_tier() {
        let tribal = LawBook::for_tier(1, GovernmentTier::TribalCouncil);
        assert!(tribal.code(LawArea::Property).is_some());
        assert!(tribal.code(LawArea::Violence).is_some());
        assert!(
            tribal.code(LawArea::Trade).is_none(),
            "tribal custom should not write trade law"
        );
        assert!(tribal.code(LawArea::Taxes).is_none());

        let republic = LawBook::for_tier(1, GovernmentTier::Republic);
        assert!(republic.code(LawArea::Trade).is_some());
        assert!(republic.development() > tribal.development());
        assert!(
            republic.severity(LawArea::Property) > tribal.severity(LawArea::Property),
            "republican property law should be stronger"
        );
        assert!(
            republic.severity(LawArea::Violence) < tribal.severity(LawArea::Violence),
            "republican violence law should be less brutal"
        );
    }

    #[test]
    fn corruption_weakens_property_law_and_hardens_violence_law() {
        let clean = LawBook::for_tier(1, GovernmentTier::Kingdom);
        let mut captured = clean.clone();
        captured.revise(GovernmentTier::Kingdom, 0.9, 5.0);
        assert!(
            captured.severity(LawArea::Property) < clean.severity(LawArea::Property),
            "captured state gutted property protection"
        );
        assert!(
            captured.severity(LawArea::Violence) > clean.severity(LawArea::Violence),
            "captured state hardened violence law"
        );
    }

    #[test]
    fn court_convicts_on_strong_evidence_and_acquits_on_weak() {
        let book = LawBook::for_tier(1, GovernmentTier::Kingdom);
        let court = court(0.8, 1, 0);
        let strong = judge_case(&report(CrimeKind::Theft, 0.95, 0.2), Some(&book), &court, 1, 0.5);
        let weak = judge_case(&report(CrimeKind::Theft, 0.10, 0.2), Some(&book), &court, 2, 0.5);
        assert_eq!(strong.verdict, Verdict::Convicted);
        assert_eq!(weak.verdict, Verdict::Acquitted);
        assert!(strong.effective_evidence > weak.effective_evidence);
    }

    #[test]
    fn biased_court_favours_the_elite() {
        let book = LawBook::for_tier(1, GovernmentTier::Kingdom);
        let biased = court(0.1, 1, 0);
        let independent = court(0.95, 1, 0);
        let poor = report(CrimeKind::Theft, 0.55, 0.05);
        let elite = report(CrimeKind::Theft, 0.55, 0.95);

        let poor_biased = judge_case(&poor, Some(&book), &biased, 1, 0.45);
        let elite_biased = judge_case(&elite, Some(&book), &biased, 2, 0.45);
        assert_eq!(
            poor_biased.verdict,
            Verdict::Convicted,
            "a biased court convicts the poor"
        );
        assert_eq!(
            elite_biased.verdict,
            Verdict::Acquitted,
            "a biased court protects the elite"
        );

        let elite_independent = judge_case(&elite, Some(&book), &independent, 3, 0.45);
        assert_eq!(
            elite_independent.verdict,
            Verdict::Convicted,
            "an independent court judges the same evidence without status bias"
        );
        assert!(elite_independent.bias < elite_biased.bias);
    }

    #[test]
    fn punishments_use_real_institutions() {
        let book = LawBook::for_tier(1, GovernmentTier::Republic);
        let no_prison = court(0.8, 1, 0);
        let prison = court(0.8, 1, 1);
        let theft = report(CrimeKind::Theft, 0.95, 0.1);
        assert!(matches!(
            judge_case(&theft, Some(&book), &no_prison, 1, 0.9).punishment,
            Punishment::Fine { .. } | Punishment::Labor { .. }
        ));
        assert!(matches!(
            judge_case(&theft, Some(&book), &prison, 2, 0.9).punishment,
            Punishment::Prison { .. } | Punishment::Fine { .. }
        ));

        let sabotage = report(CrimeKind::Sabotage, 0.95, 0.1);
        assert_eq!(
            judge_case(&sabotage, Some(&book), &no_prison, 3, 0.9).punishment,
            Punishment::Exile,
            "without a prison a serious sabotage conviction exiles the culprit"
        );
        assert!(matches!(
            judge_case(&sabotage, Some(&book), &prison, 4, 0.9).punishment,
            Punishment::Prison { .. }
        ));
        let treason = report(CrimeKind::Treason, 0.95, 0.1);
        assert!(matches!(
            judge_case(&treason, Some(&book), &prison, 5, 0.9).punishment,
            Punishment::Prison { .. } | Punishment::Exile
        ));
    }

    #[test]
    fn no_court_dismisses_the_case() {
        let book = LawBook::for_tier(1, GovernmentTier::Kingdom);
        let court = court(0.8, 0, 0);
        let outcome = judge_case(&report(CrimeKind::Theft, 0.99, 0.1), Some(&book), &court, 1, 0.0);
        assert_eq!(outcome.verdict, Verdict::Dismissed);
        assert_eq!(outcome.punishment, Punishment::None);
    }

    #[test]
    fn corruption_skims_treasury_and_reduces_productivity() {
        let mut law = LawSystem::new(7);
        law.set_corruption(1, 0.9);
        let base = law.productivity_multiplier(1);
        let record = law
            .maybe_corruption(1, 10_000, 0.9, Some(5), 4.0, 5.0, 0.0)
            .expect("corruption should occur");
        assert!(record.amount > 0);
        assert!(record.amount < 10_000);
        assert!(law.productivity_multiplier(1) < base);
        assert!(law.approval_effect(1) < 0.0);
        assert!(law.readout(1).skimmed + law.readout(1).bribes > 0);
    }

    #[test]
    fn no_corruption_without_opportunity() {
        let mut law = LawSystem::new(9);
        law.set_corruption(1, 0.9);
        assert!(law.maybe_corruption(1, 50, 0.9, None, 1.0, 5.0, 0.0).is_none());
        assert!(law.maybe_corruption(1, 10_000, 0.9, None, 1.0, 5.0, 0.99).is_none());
    }

    #[test]
    fn trial_statistics_and_backlog_are_recorded() {
        let mut law = LawSystem::new(11);
        assert!(law.ensure_book(1, GovernmentTier::Kingdom, 0.1, 1.0));
        law.sync_court(1, 1, 1, 0.8);
        for _ in 0..4 {
            law.report(report(CrimeKind::Theft, 0.9, 0.1));
        }
        let handled = law.try_cases(1, 2.0);
        assert_eq!(handled.len(), 2, "one bench hears two cases per cycle");
        assert_eq!(law.court(1).unwrap().backlog, 2);
        assert_eq!(law.readout(1).cases, 2);
        assert_eq!(law.readout(1).convictions, 2);
        assert!(law.readout(1).fines + law.total_fines >= 0);
    }

    #[test]
    fn bribe_can_replace_a_conviction_for_an_elite_defendant() {
        let book = LawBook::for_tier(1, GovernmentTier::Empire);
        let court = court(0.05, 1, 0);
        // roll 0.0: convicted, and the derived bribe roll lands below the cap.
        let outcome = judge_case(&report(CrimeKind::Bribery, 0.9, 1.0), Some(&book), &court, 1, 0.0);
        assert_eq!(outcome.verdict, Verdict::Bribed);
        assert!(outcome.bribe > 0);
        assert_eq!(outcome.punishment, Punishment::None);
    }
}
