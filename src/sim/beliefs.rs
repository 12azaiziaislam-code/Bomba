//! Per-citizen beliefs: fallible, transmissible, and correctable.
//!
//! Before this module, misinformation only existed at the level of a book
//! edition: a careless scribe could corrupt a volume and later readers either
//! accepted or rejected it. Citizens themselves had no opinions that could be
//! wrong. This module gives every living being a small bounded book of beliefs
//! that is built from observation, spread by teaching and gossip, eroded by
//! contradictory evidence, and consulted by real decisions.
//!
//! A belief is deliberately *not* a view of the simulation's ground truth. It
//! is what one citizen thinks, encoded as a signed proposition:
//!
//! * [`BeliefTopic::Food`] – the patch is a good (+) or bad (−) food source.
//! * [`BeliefTopic::Danger`] – the patch is dangerous (+).
//! * [`BeliefTopic::Trust`] – another being is trustworthy (+) or a traitor (−).
//! * [`BeliefTopic::Efficacy`] – a tool/crop/treatment works (+) or not (−).
//! * [`BeliefTopic::DiseaseCause`] – this is what makes people sick (+).
//!
//! A wrong belief is not scripted: it emerges from a noisy witness, a
//! low-fidelity retelling, or a correlation mistaken for a cause. Because the
//! decision layer reads the belief rather than the truth, a citizen can avoid a
//! good berry patch, trust a cheater, refuse a working tool, or reject a clinic
//! that would have cured them. Contradictory first-hand evidence reduces the
//! confidence of the claim and eventually replaces it.
//!
//! Everything here is bounded ([`MAX_BELIEFS`] per citizen) and deterministic:
//! all randomness is supplied by the caller's seeded RNG.

use rand::Rng;

/// Hard cap on remembered claims per citizen. When the book is full the
/// weakest claim is displaced only by a stronger candidate, so a citizen
/// cannot be made to forget a strong conviction by a stream of trivia.
pub const MAX_BELIEFS: usize = 12;
/// Evidence is a bounded accumulator, not a free-floating score.
pub const MAX_EVIDENCE: f32 = 24.0;
/// Claims below this confidence are forgotten.
pub const FORGET_CONFIDENCE: f32 = 0.06;
/// Neutral prior for interpersonal trust.
pub const NEUTRAL_TRUST: f32 = 0.5;
/// A citizen below this trust belief refuses an otherwise valid exchange.
pub const TRADE_TRUST_FLOOR: f32 = 0.22;
/// Confidence of a negative treatment belief needed to refuse care.
pub const TREATMENT_REJECT_CONFIDENCE: f32 = 0.38;
/// Side of a foraging patch key. Eight tiles is a plausible "berry patch" or
/// "the hollow by the old tree" that one citizen can point another toward.
pub const PATCH_TILES: f32 = 8.0;

// Efficacy subjects. These are internal ids, not English claims: the observer
// label is only used by inspectors/UI after the fact.
pub const TOOL_EFFICACY: i64 = 1;
pub const CROP_EFFICACY: i64 = 2;
pub const CLINIC_EFFICACY: i64 = 3;

// Disease-cause subjects. Attribution is heuristic and may be wrong.
pub const DISEASE_WATER: i64 = 1;
pub const DISEASE_NEIGHBOUR: i64 = 2;
pub const DISEASE_ANIMAL: i64 = 3;
pub const DISEASE_AIR: i64 = 4;
pub const DISEASE_CLINIC: i64 = 5;

/// What a claim is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BeliefTopic {
    Food,
    Danger,
    Trust,
    Efficacy,
    DiseaseCause,
}

impl BeliefTopic {
    pub const ALL: [BeliefTopic; 5] = [
        BeliefTopic::Food,
        BeliefTopic::Danger,
        BeliefTopic::Trust,
        BeliefTopic::Efficacy,
        BeliefTopic::DiseaseCause,
    ];

    pub fn code(self) -> u8 {
        match self {
            BeliefTopic::Food => 1,
            BeliefTopic::Danger => 2,
            BeliefTopic::Trust => 3,
            BeliefTopic::Efficacy => 4,
            BeliefTopic::DiseaseCause => 5,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(BeliefTopic::Food),
            2 => Some(BeliefTopic::Danger),
            3 => Some(BeliefTopic::Trust),
            4 => Some(BeliefTopic::Efficacy),
            5 => Some(BeliefTopic::DiseaseCause),
            _ => None,
        }
    }

    /// Observer-side wording. Citizens do not think in English; this is a
    /// translation shown to the player, exactly like `Book::observer_translation`.
    pub fn observer_name(self) -> &'static str {
        match self {
            BeliefTopic::Food => "food patch",
            BeliefTopic::Danger => "danger",
            BeliefTopic::Trust => "a neighbour",
            BeliefTopic::Efficacy => "a technique",
            BeliefTopic::DiseaseCause => "sickness",
        }
    }
}

/// Where the citizen got the claim. `Observation` is first-hand and therefore
/// the only source that can decisively refute a rumour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BeliefSource {
    Observation,
    Teaching,
    Gossip,
    Tradition,
}

impl BeliefSource {
    pub fn code(self) -> u8 {
        match self {
            BeliefSource::Observation => 0,
            BeliefSource::Teaching => 1,
            BeliefSource::Gossip => 2,
            BeliefSource::Tradition => 3,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(BeliefSource::Observation),
            1 => Some(BeliefSource::Teaching),
            2 => Some(BeliefSource::Gossip),
            3 => Some(BeliefSource::Tradition),
            _ => None,
        }
    }

    /// How much a claim from this source moves confidence.
    fn weight(self) -> f32 {
        match self {
            BeliefSource::Observation => 1.0,
            BeliefSource::Teaching => 0.85,
            BeliefSource::Gossip => 0.70,
            BeliefSource::Tradition => 0.60,
        }
    }

    fn decays(self) -> bool {
        !matches!(self, BeliefSource::Observation)
    }
}

/// One claim held by one citizen.
#[derive(Clone, Debug)]
pub struct Belief {
    pub topic: BeliefTopic,
    /// Signed proposition. The magnitude identifies the subject (patch key,
    /// being id, technique id, cause id); the sign is the believed stance
    /// (+ supports, − opposes). A trust belief in being 42 is `42`; the belief
    /// that 42 is a traitor is `-42`.
    pub proposition: i64,
    pub confidence: f32,
    pub source: BeliefSource,
    /// Who supplied the claim; 0 means the citizen's own observation.
    pub source_id: u64,
    /// Accumulated absolute evidence weight, bounded by [`MAX_EVIDENCE`].
    pub evidence: f32,
    pub last_update: f64,
}

impl Belief {
    pub fn new(
        topic: BeliefTopic,
        proposition: i64,
        confidence: f32,
        source: BeliefSource,
        source_id: u64,
        evidence: f32,
        last_update: f64,
    ) -> Self {
        Self {
            topic,
            proposition,
            confidence: confidence.clamp(0.0, 1.0),
            source,
            source_id,
            evidence: evidence.clamp(0.0, MAX_EVIDENCE),
            last_update,
        }
    }

    /// Magnitude of the proposition, i.e. *what* the claim is about.
    pub fn subject(&self) -> i64 {
        self.proposition.abs()
    }

    /// Sign of the proposition as -1.0 / +1.0.
    pub fn stance(&self) -> f32 {
        if self.proposition >= 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// Observer-side sentence for inspectors. Never used by decisions.
    pub fn observer_text(&self) -> String {
        let subject = self.subject();
        let stance = self.stance();
        match self.topic {
            BeliefTopic::Food => format!(
                "{} food patch #{}",
                if stance > 0.0 { "good" } else { "bad" },
                subject
            ),
            BeliefTopic::Danger => format!(
                "{} at patch #{}",
                if stance > 0.0 { "danger" } else { "safety" },
                subject
            ),
            BeliefTopic::Trust => format!(
                "being {} is {}",
                subject,
                if stance > 0.0 { "trustworthy" } else { "a traitor" }
            ),
            BeliefTopic::Efficacy => format!(
                "{} #{}",
                if stance > 0.0 { "works" } else { "fails" },
                subject
            ),
            BeliefTopic::DiseaseCause => format!("sickness comes from #{}", subject),
        }
    }
}

/// Bounded belief book for a single citizen.
#[derive(Clone, Debug, Default)]
pub struct BeliefBook {
    beliefs: Vec<Belief>,
}

impl BeliefBook {
    pub fn new() -> Self {
        Self {
            beliefs: Vec::new(),
        }
    }

    /// Rebuild a book from a checkpoint. Confidence/evidence are clamped and
    /// the per-citizen cap is enforced, so a corrupt length or absurd float
    /// cannot create an unbounded or impossible conviction.
    pub(crate) fn from_restored(mut beliefs: Vec<Belief>) -> Self {
        for b in &mut beliefs {
            b.confidence = b.confidence.clamp(0.0, 1.0);
            b.evidence = b.evidence.clamp(0.0, MAX_EVIDENCE);
        }
        beliefs.truncate(MAX_BELIEFS);
        Self { beliefs }
    }

    pub fn len(&self) -> usize {
        self.beliefs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.beliefs.is_empty()
    }

    pub fn beliefs(&self) -> &[Belief] {
        &self.beliefs
    }

    pub fn clear(&mut self) {
        self.beliefs.clear();
    }

    pub fn get(&self, topic: BeliefTopic, proposition: i64) -> Option<&Belief> {
        self.beliefs
            .iter()
            .find(|b| b.topic == topic && b.proposition == proposition)
    }

    /// Any claim about `subject`, regardless of stance.
    pub fn about(&self, topic: BeliefTopic, subject: i64) -> Option<&Belief> {
        let subject = subject.abs();
        self.beliefs
            .iter()
            .find(|b| b.topic == topic && b.subject() == subject)
    }

    /// Net signed confidence about a subject in -1..1. Positive means the
    /// positive stance dominates.
    pub fn net_stance(&self, topic: BeliefTopic, subject: i64) -> f32 {
        let subject = subject.abs();
        self.beliefs
            .iter()
            .filter(|b| b.topic == topic && b.subject() == subject)
            .map(|b| b.stance() * b.confidence)
            .sum::<f32>()
            .clamp(-1.0, 1.0)
    }

    /// Confidence in one particular stance (not its opposite).
    pub fn confidence_in(&self, topic: BeliefTopic, subject: i64, positive: bool) -> f32 {
        let subject = subject.abs();
        let sign = if positive { 1 } else { -1 };
        self.beliefs
            .iter()
            .find(|b| b.topic == topic && b.proposition == sign * subject)
            .map(|b| b.confidence)
            .unwrap_or(0.0)
    }

    /// Insert or strengthen a claim. Contradictory evidence against the
    /// opposite stance is applied first, so correction and formation share one
    /// path and cannot double-count.
    pub fn reinforce(
        &mut self,
        topic: BeliefTopic,
        subject: i64,
        stance: f32,
        support: f32,
        source: BeliefSource,
        source_id: u64,
        day: f64,
    ) {
        let subject = subject.abs();
        if subject == 0 || stance == 0.0 {
            return;
        }
        let support = support.clamp(0.0, 1.0);
        if support <= 0.0 {
            return;
        }
        let sign = if stance > 0.0 { 1 } else { -1 };
        let proposition = sign * subject;
        let weight = source.weight();

        // First, contradictory evidence against the other pole.
        if let Some(pos) = self
            .beliefs
            .iter()
            .position(|b| b.topic == topic && b.proposition == -proposition)
        {
            let decay = (support * weight * 0.90).clamp(0.0, 1.0);
            let extra = 0.02 * support;
            let b = &mut self.beliefs[pos];
            b.confidence = (b.confidence * (1.0 - decay) - extra).max(0.0);
            b.evidence = (b.evidence + support * 1.5).min(MAX_EVIDENCE);
            b.last_update = day;
            if b.confidence <= FORGET_CONFIDENCE {
                self.beliefs.remove(pos);
            }
        }

        if let Some(pos) = self
            .beliefs
            .iter()
            .position(|b| b.topic == topic && b.proposition == proposition)
        {
            let b = &mut self.beliefs[pos];
            let gain = (0.18 + 0.62 * support) * weight;
            b.confidence = (b.confidence + (1.0 - b.confidence) * gain).clamp(0.0, 1.0);
            b.evidence = (b.evidence + support * 2.0).min(MAX_EVIDENCE);
            b.last_update = day;
            // First-hand evidence is stronger provenance than a rumour.
            if source == BeliefSource::Observation || b.source != BeliefSource::Observation {
                b.source = source;
                b.source_id = source_id;
            }
            return;
        }

        let confidence = (0.08 + 0.48 * support * weight).clamp(0.05, 0.92);
        let fresh = Belief::new(
            topic,
            proposition,
            confidence,
            source,
            source_id,
            support * 2.0,
            day,
        );
        self.insert(fresh);
    }

    /// Contradictory first-hand evidence. Reduces the accepted claim and, when
    /// it collapses, leaves the opposite stance instead of silently deleting
    /// the subject from the citizen's world.
    pub fn refute(
        &mut self,
        topic: BeliefTopic,
        subject: i64,
        stance: f32,
        support: f32,
        day: f64,
    ) {
        let subject = subject.abs();
        if subject == 0 || stance == 0.0 {
            return;
        }
        let support = support.clamp(0.0, 1.0);
        let sign = if stance > 0.0 { 1 } else { -1 };
        let proposition = sign * subject;
        let mut collapsed = false;
        if let Some(pos) = self
            .beliefs
            .iter()
            .position(|b| b.topic == topic && b.proposition == proposition)
        {
            let decay = (0.30 + 0.60 * support).clamp(0.0, 1.0);
            let b = &mut self.beliefs[pos];
            b.confidence = (b.confidence * (1.0 - decay) - 0.03 * support).max(0.0);
            b.evidence = (b.evidence + support * 2.5).min(MAX_EVIDENCE);
            b.last_update = day;
            collapsed = b.confidence <= FORGET_CONFIDENCE;
            if collapsed {
                self.beliefs.remove(pos);
            }
        }
        // Direct, strong contradiction can establish the opposite claim. Weak
        // doubts only erode; they do not manufacture a new conviction.
        if collapsed && support >= 0.55 {
            self.reinforce(
                topic,
                subject,
                -stance,
                (support * 0.55).clamp(0.1, 0.9),
                BeliefSource::Observation,
                0,
                day,
            );
        }
    }

    /// Noisy first-hand witness. `misread` is the chance the citizen draws the
    /// wrong conclusion from what they saw (bad light, panic, a confusing
    /// scene). This is the main source of honest but wrong beliefs.
    #[allow(clippy::too_many_arguments)]
    pub fn witness<R: Rng>(
        &mut self,
        topic: BeliefTopic,
        subject: i64,
        stance: f32,
        support: f32,
        day: f64,
        misread: f32,
        rng: &mut R,
    ) {
        let chance = misread.clamp(0.0, 0.9);
        let (stance, support) = if chance > 0.0 && rng.gen_bool(chance as f64) {
            (-stance, support * 0.55)
        } else {
            (stance, support)
        };
        self.reinforce(
            topic,
            subject,
            stance,
            support,
            BeliefSource::Observation,
            0,
            day,
        );
    }

    /// Retell one claim to another citizen with imperfect fidelity. Distortion
    /// flips the stance and, for spatial claims, can move the subject to a
    /// neighbouring patch. Returns whether a claim was actually transmitted.
    pub fn transmit_to<R: Rng>(
        &self,
        other: &mut BeliefBook,
        fidelity: f32,
        source: BeliefSource,
        day: f64,
        rng: &mut R,
    ) -> bool {
        if self.beliefs.is_empty() {
            return false;
        }
        let fidelity = fidelity.clamp(0.0, 1.0);
        let idx = rng.gen_range(0..self.beliefs.len());
        let mut claim = self.beliefs[idx].clone();
        let miss = 1.0 - fidelity;
        if miss > 0.0 && rng.gen_bool((miss * 0.55) as f64) {
            claim.proposition = -claim.proposition;
        }
        if matches!(claim.topic, BeliefTopic::Food | BeliefTopic::Danger)
            && miss > 0.0
            && rng.gen_bool((miss * 0.30) as f64)
        {
            let shift = if rng.gen_bool(0.5) { 1 } else { -1 };
            claim.proposition = claim.proposition.saturating_add(shift);
        }
        let support = (0.22 + 0.58 * fidelity) * claim.confidence.max(0.25);
        other.reinforce(
            claim.topic,
            claim.subject(),
            claim.stance(),
            support,
            source,
            claim.source_id,
            day,
        );
        true
    }

    /// Slow forgetting of hearsay. First-hand observations persist; a rumour
    /// nobody repeats fades. Bounded and O(n).
    pub fn decay(&mut self, dt_days: f64) {
        if dt_days <= 0.0 {
            return;
        }
        let keep = (1.0 - 0.00045 * dt_days).clamp(0.90, 1.0) as f32;
        for b in &mut self.beliefs {
            if b.source.decays() {
                b.confidence *= keep;
            }
            b.evidence = (b.evidence - 0.01 * dt_days as f32).max(0.0);
        }
        self.beliefs
            .retain(|b| b.confidence > FORGET_CONFIDENCE.min(0.05));
    }

    /// Add a claim while respecting the cap. Only displaces a weaker claim.
    fn insert(&mut self, belief: Belief) {
        if self.beliefs.len() < MAX_BELIEFS {
            self.beliefs.push(belief);
            return;
        }
        // Weakest by (confidence, evidence), with the earlier index winning
        // ties so the result is deterministic.
        let mut weakest = 0usize;
        for i in 1..self.beliefs.len() {
            let a = &self.beliefs[i];
            let b = &self.beliefs[weakest];
            if a.confidence < b.confidence
                || (a.confidence == b.confidence && a.evidence < b.evidence)
            {
                weakest = i;
            }
        }
        let w = &self.beliefs[weakest];
        if belief.confidence > w.confidence + 0.04 {
            self.beliefs[weakest] = belief;
        }
    }
}

/// Patch key used by food and danger beliefs. Tiles are grouped into
/// [`PATCH_TILES`]-wide cells so a claim is about a place a citizen could
/// actually point at, not one exact tile.
pub fn patch_key(x: f32, y: f32) -> i64 {
    let cx = (x / PATCH_TILES).floor() as i64;
    let cy = (y / PATCH_TILES).floor() as i64;
    cy.saturating_mul(4096).saturating_add(cx)
}

/// One belief book per living being, aligned with `BeingsWorld` rows by stable
/// citizen id. The ugly parallel-vector bookkeeping is confined here, following
/// the same pattern as `AutonomySystem`.
#[derive(Clone, Debug, Default)]
pub struct BeliefSystem {
    ids: Vec<u64>,
    books: Vec<BeliefBook>,
    /// Number of successful retellings (rumours/gossip/teaching).
    pub total_spread: u64,
    /// Number of times first-hand evidence contradicted an accepted claim.
    pub total_corrected: u64,
    /// Claims formed from observation.
    pub total_observed: u64,
}

impl BeliefSystem {
    pub fn new() -> Self {
        Self {
            ids: Vec::new(),
            books: Vec::new(),
            total_spread: 0,
            total_corrected: 0,
            total_observed: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.books.len()
    }

    pub fn is_empty(&self) -> bool {
        self.books.is_empty()
    }

    pub fn ids(&self) -> &[u64] {
        &self.ids
    }

    pub fn book(&self, idx: usize) -> Option<&BeliefBook> {
        self.books.get(idx)
    }

    pub fn book_mut(&mut self, idx: usize) -> Option<&mut BeliefBook> {
        self.books.get_mut(idx)
    }

    pub fn push_being(&mut self, id: u64) {
        self.ids.push(id);
        self.books.push(BeliefBook::new());
    }

    /// Install a book restored from a checkpoint. Rows are reconciled with the
    /// live being list immediately afterwards by [`Self::ensure_synced`].
    pub(crate) fn push_restored(&mut self, id: u64, book: BeliefBook) {
        self.ids.push(id);
        self.books.push(book);
    }

    pub(crate) fn clear(&mut self) {
        self.ids.clear();
        self.books.clear();
    }

    pub fn remove(&mut self, idx: usize) {
        if idx < self.ids.len() {
            self.ids.swap_remove(idx);
            self.books.swap_remove(idx);
        }
    }

    pub fn swap(&mut self, a: usize, b: usize) {
        if a < self.ids.len() && b < self.ids.len() {
            self.ids.swap(a, b);
            self.books.swap(a, b);
        }
    }

    pub fn pop(&mut self) {
        self.ids.pop();
        self.books.pop();
    }

    /// Keep belief rows aligned after a world load or an LOD compaction that
    /// changed row order. Books are matched by stable citizen id, so an old
    /// save without beliefs simply gets empty books (no invented convictions).
    pub fn ensure_synced(&mut self, ids: &[u64]) {
        if self.ids.len() == ids.len() && self.ids.iter().eq(ids.iter()) {
            return;
        }
        let old_ids = std::mem::take(&mut self.ids);
        let old_books = std::mem::take(&mut self.books);
        self.ids.reserve(ids.len());
        self.books.reserve(ids.len());
        for id in ids {
            let book = old_ids
                .iter()
                .position(|old| old == id)
                .and_then(|old_idx| old_books.get(old_idx).cloned())
                .unwrap_or_default();
            self.ids.push(*id);
            self.books.push(book);
        }
    }

    /// Age every book. Called once per simulated day by the beings layer.
    pub fn tick(&mut self, dt_days: f64) {
        for book in &mut self.books {
            book.decay(dt_days);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn witness(
        &mut self,
        idx: usize,
        topic: BeliefTopic,
        subject: i64,
        stance: f32,
        support: f32,
        misread: f32,
        day: f64,
        rng: &mut impl Rng,
    ) {
        let Some(book) = self.books.get_mut(idx) else {
            return;
        };
        book.witness(
            topic,
            subject,
            stance,
            support,
            day,
            misread,
            rng,
        );
        self.total_observed = self.total_observed.saturating_add(1);
    }

    /// A citizen found food (or failed to) at this place.
    pub fn observe_food(
        &mut self,
        idx: usize,
        x: f32,
        y: f32,
        good: bool,
        strength: f32,
        day: f64,
        rng: &mut impl Rng,
    ) {
        let stance = if good { 1.0 } else { -1.0 };
        let support = strength.clamp(0.15, 1.0);
        // A weak/ambiguous find is easier to misread than a full belly or an
        // empty patch.
        let misread = (0.16 * (1.0 - support)).clamp(0.0, 0.16);
        self.witness(
            idx,
            BeliefTopic::Food,
            patch_key(x, y),
            stance,
            support,
            misread,
            day,
            rng,
        );
    }

    /// A predator, disaster or other harm happened at this place.
    pub fn observe_danger(
        &mut self,
        idx: usize,
        x: f32,
        y: f32,
        strength: f32,
        day: f64,
        rng: &mut impl Rng,
    ) {
        let support = strength.clamp(0.2, 1.0);
        // Fear makes people generalize, so a harrowing event can be misread as
        // danger where there was none.
        self.witness(
            idx,
            BeliefTopic::Danger,
            patch_key(x, y),
            1.0,
            support,
            0.12,
            day,
            rng,
        );
    }

    /// Personal experience with another being: a fair exchange or a cheat.
    pub fn observe_trust(
        &mut self,
        idx: usize,
        other_id: u64,
        trustworthy: bool,
        strength: f32,
        day: f64,
        rng: &mut impl Rng,
    ) {
        let stance = if trustworthy { 1.0 } else { -1.0 };
        self.witness(
            idx,
            BeliefTopic::Trust,
            other_id as i64,
            stance,
            strength.clamp(0.2, 1.0),
            0.08,
            day,
            rng,
        );
    }

    /// A tool, crop or treatment either worked or did not.
    pub fn observe_efficacy(
        &mut self,
        idx: usize,
        subject: i64,
        effective: bool,
        strength: f32,
        day: f64,
        rng: &mut impl Rng,
    ) {
        let stance = if effective { 1.0 } else { -1.0 };
        self.witness(
            idx,
            BeliefTopic::Efficacy,
            subject,
            stance,
            strength.clamp(0.15, 1.0),
            0.10,
            day,
            rng,
        );
    }

    /// Attribute a sickness to a cause. The heuristic is deliberately local
    /// and fallible: proximity and recent experience, not ground truth.
    pub fn attribute_disease(
        &mut self,
        idx: usize,
        cause: i64,
        strength: f32,
        day: f64,
        rng: &mut impl Rng,
    ) {
        self.witness(
            idx,
            BeliefTopic::DiseaseCause,
            cause,
            1.0,
            strength.clamp(0.2, 1.0),
            0.10,
            day,
            rng,
        );
    }

    /// One citizen tells another something they believe. `fidelity` combines
    /// comprehension, closeness and the listener's trust of the speaker.
    pub fn transmit(
        &mut self,
        from: usize,
        to: usize,
        fidelity: f32,
        source: BeliefSource,
        day: f64,
        rng: &mut impl Rng,
    ) -> bool {
        if from == to || from >= self.books.len() || to >= self.books.len() {
            return false;
        }
        let (lo, hi) = if from < to { (from, to) } else { (to, from) };
        let (left, right) = self.books.split_at_mut(hi);
        let (teacher, learner) = if from < to {
            (&left[lo], &mut right[0])
        } else {
            (&right[0], &mut left[lo])
        };
        let sent = teacher.transmit_to(learner, fidelity, source, day, rng);
        if sent {
            self.total_spread = self.total_spread.saturating_add(1);
        }
        sent
    }

    /// First-hand correction. `stance` identifies the claim being contradicted
    /// (evidence against that claim). Returns true when an existing accepted
    /// claim was weakened (telemetry only; decisions never depend on it).
    pub fn correct(
        &mut self,
        idx: usize,
        topic: BeliefTopic,
        subject: i64,
        stance: f32,
        support: f32,
        day: f64,
    ) -> bool {
        let Some(book) = self.books.get_mut(idx) else {
            return false;
        };
        let sign = if stance > 0.0 { 1 } else { -1 };
        let had = book
            .get(topic, sign * subject.abs())
            .map(|b| b.confidence)
            .unwrap_or(0.0);
        book.refute(topic, subject, stance, support, day);
        if had > 0.0 {
            self.total_corrected = self.total_corrected.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Belief that a patch is good/bad food, in -1..1.
    pub fn food_quality(&self, idx: usize, x: f32, y: f32) -> f32 {
        self.books
            .get(idx)
            .map(|b| b.net_stance(BeliefTopic::Food, patch_key(x, y)))
            .unwrap_or(0.0)
    }

    /// Multiplier applied to the citizen's remembered food spot. A believed
    /// bad patch is strongly suppressed, so a wrong rumour can steer someone
    /// away from a genuinely good source.
    pub fn food_memory_bias(&self, idx: usize, x: f32, y: f32) -> f32 {
        let quality = self.food_quality(idx, x, y);
        if quality >= 0.0 {
            (1.0 + 0.25 * quality).clamp(1.0, 1.25)
        } else {
            (1.0 + 0.85 * quality).clamp(0.08, 1.0)
        }
    }

    /// Believed danger at a patch, 0..1. Fed to the brain as if it were real
    /// hazard, so a false fear changes steering without doing damage.
    pub fn believed_danger(&self, idx: usize, x: f32, y: f32) -> f32 {
        self.books
            .get(idx)
            .map(|b| {
                b.confidence_in(BeliefTopic::Danger, patch_key(x, y), true)
                    .clamp(0.0, 1.0)
            })
            .unwrap_or(0.0)
    }

    /// Social trust in another being, 0..1 with a neutral prior.
    pub fn trust_of(&self, idx: usize, other_id: u64) -> f32 {
        let net = self
            .books
            .get(idx)
            .map(|b| b.net_stance(BeliefTopic::Trust, other_id as i64))
            .unwrap_or(0.0);
        (NEUTRAL_TRUST + 0.5 * net).clamp(0.0, 1.0)
    }

    /// Does the citizen refuse a working treatment because they believe it
    /// fails (or caused their sickness)?
    pub fn rejects_treatment(&self, idx: usize) -> bool {
        let net = self
            .books
            .get(idx)
            .map(|b| b.net_stance(BeliefTopic::Efficacy, CLINIC_EFFICACY))
            .unwrap_or(0.0);
        net <= -TREATMENT_REJECT_CONFIDENCE
    }

    /// Does the citizen refuse to adopt a crafted tool?
    pub fn rejects_tools(&self, idx: usize) -> bool {
        let net = self
            .books
            .get(idx)
            .map(|b| b.net_stance(BeliefTopic::Efficacy, TOOL_EFFICACY))
            .unwrap_or(0.0);
        net <= -TREATMENT_REJECT_CONFIDENCE
    }

    /// The citizen's current explanation of sickness, if any.
    pub fn disease_cause(&self, idx: usize) -> Option<i64> {
        let book = self.books.get(idx)?;
        book.beliefs()
            .iter()
            .filter(|b| b.topic == BeliefTopic::DiseaseCause && b.stance() > 0.0)
            .max_by(|a, b| a.confidence.total_cmp(&b.confidence))
            .map(|b| b.subject())
    }

    /// Does the citizen already have any explanation of sickness?
    pub fn knows_disease_cause(&self, idx: usize) -> bool {
        self.disease_cause(idx).is_some()
    }

    /// Plant a claim directly. Used by tests and by scripted historical
    /// traditions; gameplay normally goes through observation and speech.
    pub fn set_belief(
        &mut self,
        idx: usize,
        topic: BeliefTopic,
        subject: i64,
        stance: f32,
        confidence: f32,
        source: BeliefSource,
        day: f64,
    ) {
        let Some(book) = self.books.get_mut(idx) else {
            return;
        };
        let subject = subject.abs();
        book.beliefs.retain(|b| !(b.topic == topic && b.subject() == subject));
        let sign = if stance >= 0.0 { 1 } else { -1 };
        let b = Belief::new(
            topic,
            sign * subject,
            confidence,
            source,
            0,
            confidence * 2.0,
            day,
        );
        book.insert(b);
    }

    /// Total claims held across all citizens, for telemetry/tests.
    pub fn total_beliefs(&self) -> usize {
        self.books.iter().map(|b| b.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn system(ids: &[u64]) -> (BeliefSystem, StdRng) {
        let mut sys = BeliefSystem::new();
        for id in ids {
            sys.push_being(*id);
        }
        (sys, StdRng::seed_from_u64(0xBEEF_1234))
    }

    #[test]
    fn observation_forms_a_belief_and_stays_bounded() {
        let (mut sys, mut rng) = system(&[1]);
        for _ in 0..12 {
            sys.observe_food(0, 40.0, 40.0, true, 1.0, 1.0, &mut rng);
        }
        let book = sys.book(0).expect("book");
        assert_eq!(book.len(), 1);
        let b = book.about(BeliefTopic::Food, patch_key(40.0, 40.0)).unwrap();
        assert!(b.stance() > 0.0);
        assert!(b.confidence > 0.75, "repeated evidence must accumulate");
        assert_eq!(b.source, BeliefSource::Observation);

        // Twenty distinct patches cannot exceed the hard cap.
        for i in 0..20 {
            sys.observe_danger(0, 100.0 + i as f32 * 9.0, 100.0, 0.9, 2.0, &mut rng);
        }
        assert!(sys.book(0).unwrap().len() <= MAX_BELIEFS);
    }

    #[test]
    fn contradictory_evidence_corrects_a_wrong_belief() {
        let (mut sys, mut rng) = system(&[1]);
        let patch = patch_key(200.0, 160.0);
        // A rumour: this good patch is poisonous.
        sys.set_belief(0, BeliefTopic::Food, patch, -1.0, 0.82, BeliefSource::Gossip, 1.0);
        assert!(sys.food_quality(0, 200.0, 160.0) < -0.5);
        assert!(sys.food_memory_bias(0, 200.0, 160.0) < 0.4);

        // First-hand eating at the patch contradicts the rumour.
        let mut previous = sys.book(0).unwrap().confidence_in(BeliefTopic::Food, patch, false);
        for _ in 0..8 {
            sys.correct(0, BeliefTopic::Food, patch, -1.0, 0.85, 3.0);
            let after = sys.book(0).unwrap().confidence_in(BeliefTopic::Food, patch, false);
            assert!(after <= previous, "contradiction must not strengthen the rumour");
            previous = after;
        }
        assert!(previous < 0.1);
        assert!(
            sys.food_quality(0, 200.0, 160.0) >= 0.0,
            "correction must remove the false aversion"
        );
    }

    #[test]
    fn teaching_spreads_beliefs_with_fidelity() {
        // A teacher with a firm belief, many listeners. High fidelity should
        // convert far more listeners than a garbled account.
        fn convert(fidelity: f32, seed: u64) -> usize {
            let mut sys = BeliefSystem::new();
            sys.push_being(1);
            sys.set_belief(
                0,
                BeliefTopic::Danger,
                patch_key(64.0, 64.0),
                1.0,
                0.95,
                BeliefSource::Observation,
                1.0,
            );
            let mut rng = StdRng::seed_from_u64(seed);
            for id in 2..102u64 {
                sys.push_being(id);
                let idx = (id - 1) as usize;
                sys.transmit(0, idx, fidelity, BeliefSource::Gossip, 2.0, &mut rng);
            }
            (0..sys.len())
                .filter(|&i| {
                    sys.book(i)
                        .map(|b| {
                            b.confidence_in(BeliefTopic::Danger, patch_key(64.0, 64.0), true) > 0.15
                        })
                        .unwrap_or(false)
                })
                .count()
        }
        let faithful = convert(1.0, 7);
        let garbled = convert(0.15, 7);
        assert!(faithful >= 90, "faithful teaching should mostly land: {faithful}");
        assert!(
            garbled < faithful / 2,
            "low fidelity must corrupt most retellings: {garbled} vs {faithful}"
        );
    }

    #[test]
    fn wrong_beliefs_change_decision_queries() {
        let (mut sys, _rng) = system(&[1, 2]);
        // Trust: a false accusation makes citizen 1 refuse citizen 2, while
        // citizen 2 still treats them neutrally.
        sys.set_belief(0, BeliefTopic::Trust, 2, -1.0, 0.9, BeliefSource::Gossip, 1.0);
        assert!(sys.trust_of(0, 2) < TRADE_TRUST_FLOOR);
        assert!((sys.trust_of(1, 2) - NEUTRAL_TRUST).abs() < 1e-6);

        // Treatment refusal.
        sys.set_belief(
            0,
            BeliefTopic::Efficacy,
            CLINIC_EFFICACY,
            -1.0,
            0.8,
            BeliefSource::Gossip,
            1.0,
        );
        assert!(sys.rejects_treatment(0));
        assert!(!sys.rejects_treatment(1));

        // Tool refusal is independent of the clinic belief.
        assert!(!sys.rejects_tools(0));
        sys.set_belief(
            0,
            BeliefTopic::Efficacy,
            TOOL_EFFICACY,
            -1.0,
            0.7,
            BeliefSource::Teaching,
            1.0,
        );
        assert!(sys.rejects_tools(0));
        assert!(sys.rejects_treatment(0), "separate claims, separate subjects");

        // A believed-bad patch suppresses remembered food there.
        let patch = patch_key(320.0, 240.0);
        sys.set_belief(0, BeliefTopic::Food, patch, -1.0, 0.95, BeliefSource::Gossip, 1.0);
        assert!(sys.food_memory_bias(0, 320.0, 240.0) < 0.2);
        assert!(sys.food_memory_bias(1, 320.0, 240.0) > 1.0 - 1e-6);

        // Believed danger feeds the brain like real hazard, without being real.
        sys.set_belief(0, BeliefTopic::Danger, patch, 1.0, 0.7, BeliefSource::Tradition, 1.0);
        assert!(sys.believed_danger(0, 320.0, 240.0) > 0.6);
        assert_eq!(sys.believed_danger(1, 320.0, 240.0), 0.0);
    }

    #[test]
    fn a_false_belief_changes_real_citizen_decisions() {
        use crate::sim::beings::BeingsWorld;
        use crate::sim::planet::Planet;

        let planet = Planet::generate(0xBEE5);
        let mut world = BeingsWorld::new(0xBEE5, &planet, 2);
        world.cohort_lod_enabled = false;
        let partner_id = world.ids[1];

        // Baseline: both citizens would trade and accept care/tools.
        assert!(world.willing_to_trade(0, 1));
        assert!(world.accepts_treatment(0));
        assert!(world.adopts_tools(0));

        // A false accusation (or a real cheat blamed on the wrong neighbour)
        // blocks a profitable exchange.
        world.beliefs.set_belief(
            0,
            BeliefTopic::Trust,
            partner_id as i64,
            -1.0,
            0.9,
            BeliefSource::Gossip,
            1.0,
        );
        assert!(!world.willing_to_trade(0, 1));
        assert!(
            world.willing_to_trade(1, 0),
            "the other citizen has no such belief"
        );

        // A false treatment belief makes a sick citizen refuse the clinic.
        world.beliefs.set_belief(
            0,
            BeliefTopic::Efficacy,
            CLINIC_EFFICACY,
            -1.0,
            0.8,
            BeliefSource::Gossip,
            1.0,
        );
        assert!(!world.accepts_treatment(0));
        assert!(world.accepts_treatment(1));

        // A remembered food patch becomes unattractive only for the believer.
        world.mem_food_x[0] = 120.0;
        world.mem_food_y[0] = 120.0;
        world.mem_food_str[0] = 0.8;
        let before = world.believed_food_strength(0);
        assert!(before > 0.7);
        world.beliefs.set_belief(
            0,
            BeliefTopic::Food,
            patch_key(120.0, 120.0),
            -1.0,
            0.9,
            BeliefSource::Gossip,
            1.0,
        );
        assert!(world.believed_food_strength(0) < 0.2);
        let neighbor_strength = (world.mem_food_str[1]
            * world
                .beliefs
                .food_memory_bias(1, world.mem_food_x[1], world.mem_food_y[1]))
        .clamp(0.0, 1.0);
        assert_eq!(world.believed_food_strength(1), neighbor_strength);
    }

    #[test]
    fn alignment_follows_stable_ids_across_swap_and_reload() {
        let (mut sys, _rng) = system(&[10, 20, 30]);
        sys.set_belief(
            0,
            BeliefTopic::Trust,
            30,
            -1.0,
            0.9,
            BeliefSource::Observation,
            1.0,
        );
        assert!(sys.trust_of(0, 30) < 0.5);

        sys.swap(0, 2);
        assert!(sys.trust_of(2, 30) < 0.5, "book must follow the row");

        // A reload presents the canonical id order; books are matched by id,
        // not by row position.
        sys.ensure_synced(&[10, 20, 30]);
        assert!(sys.trust_of(0, 30) < 0.5, "id 10 kept its own book");
        assert!((sys.trust_of(1, 30) - NEUTRAL_TRUST).abs() < 1e-6);
    }
}
