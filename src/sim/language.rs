use rand::Rng;

use crate::sim::proto_language::{is_consonant, is_vowel, SoundSeq, MAX_SEQ, PHONEMES};
use crate::sim::social::{word_text, TribeLanguage};

pub const VOCAB_SIZE: usize = 16;
pub const NUM_MEANINGS: usize = 5;

pub const SYLLABLES: [&str; VOCAB_SIZE] = [
    "KA", "KO", "TA", "TI", "MA", "MO", "RU", "RA", "ZE", "ZO", "NU", "NA", "VE", "VA", "LU", "LO",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommContext {
    Food = 0,
    Predator = 1,
    Gather = 2,
    Disease = 3,
    Disaster = 4,
}

impl CommContext {
    pub fn name(self) -> &'static str {
        match self {
            CommContext::Food => "Food",
            CommContext::Predator => "Predator",
            CommContext::Gather => "Gather",
            CommContext::Disease => "Disease",
            CommContext::Disaster => "Disaster",
        }
    }

    pub fn from_index(i: usize) -> Self {
        match i {
            0 => CommContext::Food,
            1 => CommContext::Predator,
            2 => CommContext::Gather,
            3 => CommContext::Disease,
            _ => CommContext::Disaster,
        }
    }
}

/// Per-being associative lexicon mapping 16 syllables to 5 semantic meanings.
#[derive(Clone, Debug)]
pub struct Lexicon {
    /// Flattened [word * NUM_MEANINGS + meaning] weights in 0.0..1.0
    pub assoc: [f32; VOCAB_SIZE * NUM_MEANINGS],
    /// Grounded evidence per word->meaning link. Confidence is derived from
    /// these counts, so a word heard once is not as trustworthy as one heard
    /// in the presence of the same referent many times. Not serialized; it is
    /// rebuilt from `assoc` on load.
    pub evidence: [f32; VOCAB_SIZE * NUM_MEANINGS],
}

impl Lexicon {
    pub fn new<R: Rng>(rng: &mut R) -> Self {
        let mut assoc = [0.0_f32; VOCAB_SIZE * NUM_MEANINGS];
        for v in &mut assoc {
            *v = rng.gen_range(0.02..0.18);
        }
        Self {
            assoc,
            evidence: [0.0; VOCAB_SIZE * NUM_MEANINGS],
        }
    }

    /// Strengthens word -> meaning link when speaker or listener gets grounded
    /// feedback. The same call records one piece of real evidence.
    pub fn reinforce(&mut self, word: usize, ctx: CommContext, strength: f32) {
        let w = word.min(VOCAB_SIZE - 1);
        let base = w * NUM_MEANINGS;
        let c = ctx as usize;
        for m in 0..NUM_MEANINGS {
            if m == c {
                self.assoc[base + m] = (self.assoc[base + m] + strength).clamp(0.0, 1.0);
                self.evidence[base + m] += strength.max(0.0) * 12.0;
            } else {
                // Gentle lateral inhibition sharpens word meaning over time
                self.assoc[base + m] = (self.assoc[base + m] - strength * 0.25).clamp(0.0, 1.0);
            }
        }
        // Evidence is bounded so a long-lived speaker cannot saturate forever.
        for ev in &mut self.evidence[base..base + NUM_MEANINGS] {
            *ev = ev.min(400.0);
        }
    }

    /// Evidence-weighted confidence that `word` means its dominant context.
    /// This couples separation between meanings with the amount of grounded
    /// exposure, so random initial weights score near zero.
    pub fn confidence(&self, word: usize) -> f32 {
        let base = word.min(VOCAB_SIZE - 1) * NUM_MEANINGS;
        let mut best = 0.0_f32;
        let mut second = 0.0_f32;
        let mut ev = 0.0_f32;
        for m in 0..NUM_MEANINGS {
            let a = self.assoc[base + m];
            ev += self.evidence[base + m];
            if a >= best {
                second = best;
                best = a;
            } else if a > second {
                second = a;
            }
        }
        let separation = if best > 1e-4 {
            ((best - second) / best).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let exposure = 1.0 - (-ev / 14.0).exp();
        (separation * exposure).clamp(0.0, 1.0)
    }

    /// Long silence: associations and their evidence fade together. A word
    /// that is never grounded again eventually returns to a guess.
    pub fn decay(&mut self, dt_days: f32) {
        let d = dt_days.clamp(0.0, 30.0);
        if d <= 0.0 {
            return;
        }
        let keep = (1.0 - 0.012 * d).clamp(0.55, 1.0);
        for (assoc, ev) in self.assoc.iter_mut().zip(self.evidence.iter_mut()) {
            *assoc = (*assoc * keep).clamp(0.0, 1.0);
            *ev *= keep;
        }
    }

    /// Dominant interpreted meaning of a heard word for this individual.
    pub fn dominant_meaning(&self, word: usize) -> (CommContext, f32) {
        let base = word.min(VOCAB_SIZE - 1) * NUM_MEANINGS;
        let mut best_m = 0;
        let mut best_v = -1.0_f32;
        for m in 0..NUM_MEANINGS {
            if self.assoc[base + m] > best_v {
                best_v = self.assoc[base + m];
                best_m = m;
            }
        }
        (CommContext::from_index(best_m), best_v)
    }

    /// Cultural transmission to offspring with slight drift/innovation.
    pub fn inherit<R: Rng>(&self, rng: &mut R) -> Self {
        let mut child = self.clone();
        for v in &mut child.assoc {
            // Inherit ~85% of learned cultural associations + tiny noise
            *v = (*v * 0.88 + rng.gen_range(-0.02..0.02)).clamp(0.0, 1.0);
        }
        for ev in &mut child.evidence {
            *ev *= 0.55;
        }
        child
    }
}

/// Maps continuous 2D neural phonetic vector (v0, v1 in -1..1) into 16 discrete syllables.
#[inline]
pub fn quantize_word(v0: f32, v1: f32) -> usize {
    let bx = (((v0 + 1.0) * 0.5).clamp(0.0, 0.999) * 4.0) as usize;
    let by = (((v1 + 1.0) * 0.5).clamp(0.0, 0.999) * 4.0) as usize;
    (by * 4 + bx).min(VOCAB_SIZE - 1)
}

#[derive(Clone, Debug)]
pub struct WordEntryStats {
    pub syllable: &'static str,
    pub total_uses: u64,
    pub dominant: CommContext,
    pub purity: f32,
    /// Word class inferred from grounded usage (v9 saves persist this).
    pub class: WordClass,
    /// Evidence-weighted confidence in `class`.
    pub class_confidence: f32,
}

/// Global scientific tracker recording emergent vocabulary & consensus across the planet.
pub struct LanguageTracker {
    /// Rolling decayed co-occurrence counts [word][context]
    pub counts: [[f64; NUM_MEANINGS]; VOCAB_SIZE],
    pub total_utterances: u64,
    pub consensus_score: f32,
    pub established_words: usize,
    /// Pan-tribe grounded evidence for each word's syntactic class. Fed by
    /// every real utterance (`record`), so classes are bootstrapped from the
    /// situations words are used in, not from a table.
    pub classes: [ClassEvidence; VOCAB_SIZE],
    /// Learned grammar conventions per tribe, evolved by contact and
    /// transmission. Bounded; persisted since v9.
    pub grammars: GrammarBook,
    /// Most recent listener parse, for the inspector. In-memory only: it is
    /// rebuilt from live speech after a load.
    pub last_parse_confidence: f32,
    pub last_parse_grammaticality: f32,
    pub last_parse_ambiguity: f32,
    pub last_parse_accuracy: f32,
}

/// Population-level grammar health, derived only from learned grammars and
/// real listener parses.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GrammarMetrics {
    /// Communities with any grammar evidence.
    pub grammars: usize,
    /// Mean learned grammar confidence, 0..1.
    pub grammaticality: f32,
    /// Role assignments that matched grounded expectations / parse trials.
    pub parse_accuracy: f32,
    /// Share of communities whose modal surface word order agrees.
    pub word_order_consensus: f32,
    /// Mean share of vocabulary with confident roles, blended with role-order
    /// agreement.
    pub compositionality: f32,
}

impl LanguageTracker {
    pub fn new() -> Self {
        Self {
            counts: [[0.0; NUM_MEANINGS]; VOCAB_SIZE],
            total_utterances: 0,
            consensus_score: 0.0,
            established_words: 0,
            classes: [ClassEvidence::default(); VOCAB_SIZE],
            grammars: GrammarBook::new(),
            last_parse_confidence: 0.0,
            last_parse_grammaticality: 0.0,
            last_parse_ambiguity: 0.0,
            last_parse_accuracy: 0.0,
        }
    }

    /// A spoken word is also a piece of grammatical evidence: a word used
    /// while a resource is present names an entity, one used while a predator
    /// or disaster unfolds describes a state/event. This is semantic
    /// bootstrapping, not a class table.
    pub fn record(&mut self, word: usize, ctx: CommContext) {
        let w = word.min(VOCAB_SIZE - 1);
        self.counts[w][ctx as usize] += 1.0;
        self.total_utterances += 1;
        self.classes[w].observe(cue_from_context(ctx), 0.30);
    }

    /// Learn one tribe's grammar from an observed multi-word utterance whose
    /// per-word roles are grounded in the world. `words` and `cues` are
    /// parallel; excess cues default to `UsageCue::Referent`.
    pub fn observe_tribe_utterance(
        &mut self,
        tribe_id: u32,
        language: &TribeLanguage,
        words: &[u16],
        cues: &[UsageCue],
        weight: f32,
    ) {
        let grammar = self.grammars.ensure(tribe_id, language);
        grammar.observe_sequence(words, cues, weight);
        grammar.regenerate_morphology(language);
    }

    /// Compose a grammatical phrase for `tribe_id` using that tribe's learned
    /// conventions (bootstrapping a fresh grammar from its phonology the first
    /// time the tribe speaks).
    pub fn compose_phrase(
        &mut self,
        tribe_id: u32,
        language: &TribeLanguage,
        phrase: &EventPhrase,
    ) -> SpokenPhrase {
        let grammar = self.grammars.ensure(tribe_id, language);
        grammar.compose(phrase)
    }

    pub fn grammar(&self, tribe_id: u32) -> Option<&TribeGrammar> {
        self.grammars.get(tribe_id)
    }

    /// A listener parses a real sequence it just heard and learns from the
    /// outcome. `roles` are grounded expectations (who did what, to what,
    /// where); `comprehension` is how well the exchange fitted the listener's
    /// own situation. The parse is made before learning, so accuracy measures
    /// the grammar the listener actually had.
    pub fn observe_grammar(
        &mut self,
        tribe_id: u32,
        language: &TribeLanguage,
        words: &[u16],
        roles: &[SemRole],
        comprehension: f32,
        attention: f32,
        child: bool,
    ) -> ParseResult {
        let grammar = self.grammars.ensure(tribe_id, language);
        let result = grammar.comprehend(words, roles, comprehension, attention, child);
        self.last_parse_confidence = result.confidence;
        self.last_parse_grammaticality = result.grammaticality;
        self.last_parse_ambiguity = result.ambiguity;
        self.last_parse_accuracy = result.accuracy;
        result
    }

    /// Parse a sequence with a tribe's current grammar without learning.
    pub fn parse_utterance(
        &self,
        tribe_id: u32,
        words: &[u16],
        expected: &[SemRole],
    ) -> Option<ParseResult> {
        self.grammars
            .get(tribe_id)
            .map(|g| g.parse(words, expected))
    }

    /// Aggregate grammar metrics from learned grammars only. No authored
    /// baseline is mixed in.
    pub fn grammar_metrics(&self) -> GrammarMetrics {
        let mut metrics = GrammarMetrics::default();
        let mut conf_sum = 0.0f32;
        let mut comp_sum = 0.0f32;
        let mut trials = 0u64;
        let mut correct = 0u64;
        let mut orders: Vec<(String, u32)> = Vec::new();
        for g in &self.grammars.tribes {
            if g.observations == 0 && g.parse_trials == 0 {
                continue;
            }
            metrics.grammars += 1;
            conf_sum += g.confidence();
            comp_sum += g.compositionality();
            trials += g.parse_trials as u64;
            correct += g.parse_correct as u64;
            let name = g.word_order().name();
            if let Some(row) = orders.iter_mut().find(|(n, _)| *n == name) {
                row.1 = row.1.saturating_add(1);
            } else {
                orders.push((name, 1));
            }
        }
        if metrics.grammars > 0 {
            let n = metrics.grammars as f32;
            metrics.grammaticality = (conf_sum / n).clamp(0.0, 1.0);
            metrics.compositionality = (comp_sum / n).clamp(0.0, 1.0);
            if let Some((_, modal)) = orders.iter().max_by_key(|(_, count)| *count) {
                metrics.word_order_consensus = (*modal as f32 / n).clamp(0.0, 1.0);
            }
        }
        metrics.parse_accuracy = if trials == 0 {
            0.0
        } else {
            (correct as f32 / trials as f32).clamp(0.0, 1.0)
        };
        metrics
    }

    pub fn decay_and_summarize(&mut self) -> Vec<WordEntryStats> {
        let mut entries = Vec::with_capacity(VOCAB_SIZE);
        let mut weighted_purity = 0.0_f64;
        let mut total_weight = 0.0_f64;
        let mut established = 0usize;

        let mut ctx_totals = [1.0_f64; NUM_MEANINGS];
        for w in 0..VOCAB_SIZE {
            for m in 0..NUM_MEANINGS {
                self.counts[w][m] *= 0.996;
                ctx_totals[m] += self.counts[w][m];
            }
        }

        // Class evidence fades much more slowly than raw co-occurrence: a
        // convention learned over a lifetime should not vanish because one
        // quiet week passed.
        for c in &mut self.classes {
            for cue in &mut c.cues {
                *cue *= 0.9995;
            }
            c.exposures *= 0.9995;
        }
        self.grammars.compact();

        for w in 0..VOCAB_SIZE {
            let mut sum = 0.0_f64;
            let mut norm_sum = 0.0_f64;
            let mut best_m = 0usize;
            let mut best_norm = -1.0_f64;

            for m in 0..NUM_MEANINGS {
                let c = self.counts[w][m];
                sum += c;
                // Context-normalized (PMI-style) specificity prevents one frequent alarm from dominating all 16 words!
                let norm = c / ctx_totals[m];
                norm_sum += norm;
                if norm > best_norm {
                    best_norm = norm;
                    best_m = m;
                }
            }

            let purity = if sum > 1.0 && norm_sum > 0.0 {
                (best_norm / norm_sum) as f32
            } else {
                0.0
            };
            if sum > 8.0 && purity >= 0.42 {
                established += 1;
            }
            if sum > 1.0 {
                weighted_purity += (purity as f64) * sum;
                total_weight += sum;
            }

            let (class, class_confidence) = self.classes[w].infer();

            entries.push(WordEntryStats {
                syllable: SYLLABLES[w],
                total_uses: sum.round() as u64,
                dominant: CommContext::from_index(best_m),
                purity,
                class,
                class_confidence,
            });
        }

        entries.sort_by(|a, b| b.total_uses.cmp(&a.total_uses));
        self.established_words = established;
        self.consensus_score = if total_weight > 0.0 {
            (weighted_purity / total_weight) as f32
        } else {
            0.0
        };
        entries
    }
}

// ---------------------------------------------------------------------------
// Emergent grammar: word classes, order, morphology and composition
// ---------------------------------------------------------------------------
//
// Nothing here is a hand-written grammar. A learner records what it observed
// when a word was used: was a concrete referent present (argument), was an
// event unfolding (predicate), did the word directly qualify a neighbour
// (attributive), or did it carry relation/time at a clause edge (structural)?
// Those grounded cues decide the word class. Word order is the ranking of
// class-to-class precedence observed in real two-word utterances. Affixes are
// generated from the tribe's own sound distribution, not chosen from a list.

/// A syntactic role inferred from a grounded situation rather than declared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsageCue {
    /// A concrete referent was present while the word was used.
    Referent = 0,
    /// An action, threat or change was unfolding.
    Event = 1,
    /// The word directly qualified an adjacent word.
    Qualifier = 2,
    /// The word carried relation/time/emphasis at a clause edge.
    Relator = 3,
}

pub const NUM_CUES: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WordClass {
    Noun = 0,
    Verb = 1,
    Modifier = 2,
    Particle = 3,
}

pub const NUM_CLASSES: usize = 4;

impl WordClass {
    pub const ALL: [WordClass; NUM_CLASSES] = [
        WordClass::Noun,
        WordClass::Verb,
        WordClass::Modifier,
        WordClass::Particle,
    ];

    pub fn from_index(i: usize) -> Self {
        Self::ALL[i.min(NUM_CLASSES - 1)]
    }

    pub fn name(self) -> &'static str {
        match self {
            WordClass::Noun => "noun",
            WordClass::Verb => "verb",
            WordClass::Modifier => "adjective",
            WordClass::Particle => "particle",
        }
    }

    /// Single-letter shorthand used in order names such as `V-N-M-P`.
    pub fn letter(self) -> char {
        match self {
            WordClass::Noun => 'N',
            WordClass::Verb => 'V',
            WordClass::Modifier => 'M',
            WordClass::Particle => 'P',
        }
    }
}

/// The four semantic roles a grounded utterance can carry. A community is not
/// given an order for these roles: precedence is learned from the sequences
/// its members actually produce and from whether listeners understood them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SemRole {
    Agent = 0,
    Object = 1,
    Action = 2,
    Place = 3,
}

pub const NUM_ROLES: usize = 4;

impl SemRole {
    pub const ALL: [SemRole; NUM_ROLES] = [
        SemRole::Agent,
        SemRole::Object,
        SemRole::Action,
        SemRole::Place,
    ];

    pub fn from_index(i: usize) -> Self {
        Self::ALL[i.min(NUM_ROLES - 1)]
    }

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            SemRole::Agent => "agent",
            SemRole::Object => "object",
            SemRole::Action => "action",
            SemRole::Place => "place",
        }
    }

    /// Single-letter shorthand for compact rule names such as `A-V-O`.
    pub fn letter(self) -> char {
        match self {
            SemRole::Agent => 'A',
            SemRole::Object => 'O',
            SemRole::Action => 'V',
            SemRole::Place => 'P',
        }
    }

    /// The surface word class a role usually occupies. This is only a weak
    /// prior when a word has no grounded role evidence yet.
    pub fn default_class(self) -> WordClass {
        match self {
            SemRole::Action => WordClass::Verb,
            SemRole::Place => WordClass::Particle,
            SemRole::Agent | SemRole::Object => WordClass::Noun,
        }
    }

    /// Grounded role from the real situation a word was used in. Callers that
    /// know more (who acted, what was acted on, where) pass that directly;
    /// this coarse mapping only bootstraps from the five public contexts.
    pub fn from_context(ctx: CommContext) -> Self {
        match ctx {
            CommContext::Food | CommContext::Gather => SemRole::Object,
            CommContext::Predator | CommContext::Disease | CommContext::Disaster => {
                SemRole::Action
            }
        }
    }

    pub fn from_cue(cue: UsageCue) -> Self {
        match cue {
            UsageCue::Referent => SemRole::Object,
            UsageCue::Event => SemRole::Action,
            UsageCue::Qualifier => SemRole::Agent,
            UsageCue::Relator => SemRole::Place,
        }
    }
}

impl WordClass {
    /// Weak role prior used only when a word has no grounded role evidence.
    pub fn role_hint(self) -> SemRole {
        match self {
            WordClass::Noun => SemRole::Object,
            WordClass::Verb => SemRole::Action,
            WordClass::Modifier => SemRole::Agent,
            WordClass::Particle => SemRole::Place,
        }
    }
}

/// The observed ordering of semantic roles. Like `WordOrder`, this is read off
/// a precedence matrix instead of being assigned to a tribe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoleOrder {
    pub slots: [SemRole; NUM_ROLES],
}

impl Default for RoleOrder {
    fn default() -> Self {
        Self {
            slots: [
                SemRole::Agent,
                SemRole::Object,
                SemRole::Action,
                SemRole::Place,
            ],
        }
    }
}

impl RoleOrder {
    pub fn name(self) -> String {
        self.slots
            .iter()
            .map(|r| r.letter().to_string())
            .collect::<Vec<_>>()
            .join("-")
    }

    pub fn position(self, role: SemRole) -> usize {
        self.slots
            .iter()
            .position(|r| *r == role)
            .unwrap_or(NUM_ROLES)
    }
}

/// One listener's parse of a heard sequence.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ParseResult {
    pub roles: [Option<SemRole>; MAX_PHRASE_WORDS],
    /// Evidence- and order-weighted confidence in the assignment.
    pub confidence: f32,
    /// How rule-like the sequence is: order fit minus ambiguity/omission.
    pub grammaticality: f32,
    /// Gap between the best and second-best role assignment, 0..1.
    pub ambiguity: f32,
    /// Expected roles the parse could not place.
    pub omissions: u8,
    /// Grounded role accuracy when expectations were supplied, else 0.
    pub accuracy: f32,
    /// How closely positions follow the community's role order.
    pub order_fit: f32,
}

#[inline]
fn position_fit(role_rank: usize, position: usize) -> f32 {
    1.0 / (1.0 + (role_rank as f32 - position as f32).abs())
}

/// A role-bearing phrase to express. Any role can be absent, and number/tense
/// marking is optional, so omission is a normal surface strategy.
#[derive(Clone, Copy, Debug, Default)]
pub struct RolePhrase {
    pub agent: Option<u16>,
    pub object: Option<u16>,
    pub action: Option<u16>,
    pub place: Option<u16>,
    pub plural: bool,
    pub past: bool,
}

impl RolePhrase {
    pub fn word(&self, role: SemRole) -> Option<u16> {
        match role {
            SemRole::Agent => self.agent,
            SemRole::Object => self.object,
            SemRole::Action => self.action,
            SemRole::Place => self.place,
        }
    }
}

/// The surface result of composing a role phrase. Case markers and number or
/// tense affixes are included in `sounds`; `words` stays the analytic form.
#[derive(Clone, Debug)]
pub struct SpokenUtterance {
    pub words: Vec<u16>,
    pub roles: Vec<SemRole>,
    pub sounds: Vec<SoundSeq>,
    pub order: RoleOrder,
    pub confidence: f32,
}

impl SpokenUtterance {
    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub fn text(&self) -> String {
        self.sounds
            .iter()
            .map(|s| s.text())
            .collect::<Vec<_>>()
            .join(" ")
    }

    pub fn words_text(&self) -> String {
        self.words
            .iter()
            .map(|w| word_text(*w))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Semantic bootstrapping from the situation a word was heard in. A resource
/// or kin word used while the referent is actually present names a thing; an
/// alarm used while a predator, illness or disaster is unfolding describes a
/// state or event.
pub fn cue_from_context(ctx: CommContext) -> UsageCue {
    match ctx {
        CommContext::Food | CommContext::Gather => UsageCue::Referent,
        CommContext::Predator | CommContext::Disaster | CommContext::Disease => UsageCue::Event,
    }
}

/// Grounded evidence that a word occupies one syntactic class.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClassEvidence {
    /// Cue channel counts in `UsageCue` order.
    pub cues: [f32; NUM_CUES],
    /// Total grounded observations, used to weight the inference.
    pub exposures: f32,
}

pub const MAX_CLASS_EVIDENCE: f32 = 600.0;

impl ClassEvidence {
    pub fn observe(&mut self, cue: UsageCue, weight: f32) {
        let w = weight.clamp(0.0, 4.0);
        if w <= 0.0 {
            return;
        }
        self.cues[cue as usize] = (self.cues[cue as usize] + w).min(MAX_CLASS_EVIDENCE);
        self.exposures = (self.exposures + w).min(MAX_CLASS_EVIDENCE * 2.0);
    }

    pub fn total(&self) -> f32 {
        self.cues.iter().sum()
    }

    /// Deterministic argmax over the grounded cues with an evidence-weighted
    /// confidence. Random, ungrounded words score near zero.
    pub fn infer(&self) -> (WordClass, f32) {
        let total = self.total();
        if total <= 1e-4 {
            return (WordClass::Noun, 0.0);
        }
        let mut best = 0usize;
        let mut best_v = -1.0f32;
        for (i, v) in self.cues.iter().enumerate() {
            if *v > best_v + 1e-6 {
                best_v = *v;
                best = i;
            }
        }
        let second = self
            .cues
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != best)
            .map(|(_, v)| *v)
            .fold(0.0f32, f32::max);
        let margin = ((best_v - second) / total).clamp(0.0, 1.0);
        let exposure = 1.0 - (-self.exposures / 8.0).exp();
        (WordClass::from_index(best), (margin * exposure).clamp(0.0, 1.0))
    }

    fn decay(&mut self, keep: f32) {
        for cue in &mut self.cues {
            *cue *= keep;
        }
        self.exposures *= keep;
    }
}

/// The observed phrase-template of a speech community: a permutation of the
/// four classes. It is read off the precedence matrix, never assigned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordOrder {
    pub slots: [WordClass; NUM_CLASSES],
}

impl Default for WordOrder {
    fn default() -> Self {
        // No evidence yet: the least marked surface. Every real community
        // overwrites this as soon as it has uttered two-word phrases.
        Self {
            slots: [
                WordClass::Noun,
                WordClass::Verb,
                WordClass::Modifier,
                WordClass::Particle,
            ],
        }
    }
}

impl WordOrder {
    pub fn name(self) -> String {
        self.slots
            .iter()
            .map(|c| c.letter().to_string())
            .collect::<Vec<_>>()
            .join("-")
    }

    pub fn position(self, class: WordClass) -> usize {
        self.slots.iter().position(|c| *c == class).unwrap_or(NUM_CLASSES)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MorphKind {
    Plural,
    Past,
}

/// A tribe's sound inventory learned from the words it actually uses. Affixes
/// are generated from the most frequent nucleus and onset, so a community whose
/// phonology drifts also drifts its morphology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Phonology {
    pub onset: [u16; PHONEMES.len()],
    pub vowel: [u16; PHONEMES.len()],
    pub consonant: [u16; PHONEMES.len()],
    pub coda: [u16; PHONEMES.len()],
    pub forms: u16,
}

impl Phonology {
    pub const EMPTY: Self = Self {
        onset: [0; PHONEMES.len()],
        vowel: [0; PHONEMES.len()],
        consonant: [0; PHONEMES.len()],
        coda: [0; PHONEMES.len()],
        forms: 0,
    };

    pub fn from_words(words: impl IntoIterator<Item = u16>) -> Self {
        let mut p = Self::EMPTY;
        for w in words {
            p.observe(SoundSeq::from_word(w));
        }
        p
    }

    pub fn from_language(lang: &TribeLanguage) -> Self {
        Self::from_words(lang.words.iter().copied())
    }

    pub fn observe(&mut self, sound: SoundSeq) {
        if sound.len == 0 {
            return;
        }
        let phones: Vec<u8> = sound.phonemes().collect();
        let first = phones[0] as usize;
        let last = phones[phones.len() - 1] as usize;
        self.onset[first] = self.onset[first].saturating_add(1);
        self.coda[last] = self.coda[last].saturating_add(1);
        for p in phones {
            let i = p as usize;
            if is_vowel(p) {
                self.vowel[i] = self.vowel[i].saturating_add(1);
            } else {
                self.consonant[i] = self.consonant[i].saturating_add(1);
            }
        }
        self.forms = self.forms.saturating_add(1);
    }

    /// Stable fingerprint of the inventory's *rankings*, which is what
    /// morphology depends on. Two tribes can share a fingerprint while their
    /// word forms differ, as long as the same sounds dominate.
    pub fn fingerprint(&self) -> u64 {
        let v = self.top_vowel(0, &[]);
        let c1 = self.top_consonant(&[]);
        let c2 = self.top_consonant(&[c1]);
        (v as u64) | ((c1 as u64) << 8) | ((c2 as u64) << 16) | ((self.forms as u64) << 32)
    }

    fn top_vowel(&self, rank: usize, skip: &[u8]) -> u8 {
        let mut order: Vec<(u16, u8)> = (0..PHONEMES.len() as u8)
            .filter(|p| is_vowel(*p) && !skip.contains(p))
            .map(|p| (self.vowel[p as usize], p))
            .collect();
        order.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        order
            .get(rank.min(order.len().saturating_sub(1)))
            .map(|(_, p)| *p)
            .unwrap_or(0)
    }

    fn top_consonant(&self, skip: &[u8]) -> u8 {
        let mut order: Vec<(u16, u8)> = (0..PHONEMES.len() as u8)
            .filter(|p| is_consonant(*p) && !skip.contains(p))
            .map(|p| (self.consonant[p as usize], p))
            .collect();
        order.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        order.first().map(|(_, p)| *p).unwrap_or(5)
    }

    /// Generate the tribe's affixes from its own phonology.
    pub fn derive_morphology(&self, prefix: bool) -> Morphology {
        let v1 = self.top_vowel(0, &[]);
        let c1 = self.top_consonant(&[]);
        let c2 = self.top_consonant(&[c1]);
        let plural = SoundSeq::from_phones(&[c1, v1]);
        let mut past = SoundSeq::from_phones(&[c2, v1]);
        if past == plural {
            let v2 = self.top_vowel(0, &[v1]);
            past = SoundSeq::from_phones(&[c1, v2]);
        }
        if past == plural {
            let v2 = self.top_vowel(1, &[v1]);
            past = SoundSeq::from_phones(&[c2, v2]);
        }
        let confidence = (self.forms as f32 / 16.0).clamp(0.0, 1.0);
        Morphology {
            plural: plural.unwrap_or_else(Morphology::neutral_plural),
            past: past.unwrap_or_else(Morphology::neutral_past),
            prefix,
            confidence,
        }
    }

    /// Case markers generated from the community's own sound distribution.
    /// They are not looked up from a table: a shift in the dominant onset or
    /// nucleus shifts the markers with the rest of the morphology. Markers are
    /// optional surface material composed for agent/object roles.
    pub fn derive_case_markers(&self) -> [SoundSeq; NUM_ROLES] {
        let v1 = self.top_vowel(0, &[]);
        let v2 = self.top_vowel(1, &[v1]);
        let c1 = self.top_consonant(&[]);
        let c2 = self.top_consonant(&[c1]);
        let candidates = [[c1, v1], [c2, v1], [c1, v2], [c2, v2]];
        let mut markers = [SoundSeq::ZERO; NUM_ROLES];
        for (i, phones) in candidates.iter().enumerate() {
            if let Some(marker) = SoundSeq::from_phones(phones) {
                markers[i] = marker;
            }
        }
        markers
    }
}

/// Affix forms generated from a tribe's phonology. A marked word is bounded by
/// `MAX_SEQ`; morphology can therefore never make an utterance unbounded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Morphology {
    pub plural: SoundSeq,
    pub past: SoundSeq,
    /// True when marks precede the stem (dependent-before-head order).
    pub prefix: bool,
    pub confidence: f32,
}

impl Morphology {
    pub fn neutral_plural() -> SoundSeq {
        SoundSeq::from_phones(&[0]).unwrap_or(SoundSeq {
            len: 1,
            phones: [0; MAX_SEQ],
        })
    }

    pub fn neutral_past() -> SoundSeq {
        SoundSeq::from_phones(&[1]).unwrap_or(SoundSeq {
            len: 1,
            phones: [0; MAX_SEQ],
        })
    }

    pub fn neutral() -> Self {
        Self {
            plural: Self::neutral_plural(),
            past: Self::neutral_past(),
            prefix: false,
            confidence: 0.0,
        }
    }

    pub fn marker(&self, kind: MorphKind) -> SoundSeq {
        match kind {
            MorphKind::Plural => self.plural,
            MorphKind::Past => self.past,
        }
    }

    /// Attach the generated marker in the direction the community's order
    /// convention implies.
    pub fn apply(&self, stem: SoundSeq, kind: MorphKind) -> SoundSeq {
        let marker = self.marker(kind);
        if self.prefix {
            marker.concat(stem)
        } else {
            stem.concat(marker)
        }
    }

    /// 0..1 agreement with another morphology, used for book legibility.
    pub fn match_score(&self, other: &Morphology) -> f32 {
        let plural = if self.plural.same_form(other.plural) { 1.0f32 } else { 0.0 };
        let past = if self.past.same_form(other.past) { 1.0f32 } else { 0.0 };
        let side = if self.prefix == other.prefix { 1.0f32 } else { 0.0 };
        (0.4 * plural + 0.4 * past + 0.2 * side).clamp(0.0, 1.0)
    }
}

/// Map a social-language word to the tracker's 16-slot vocabulary. A word is
/// indexed by its leading syllable, which is the head of the two-syllable
/// form, so 256 written words share the 16 analytic slots the tracker models.
#[inline]
pub fn word_slot(word: u16) -> usize {
    ((word >> 4) & 0x0f) as usize
}

pub const MAX_ORDER_EVIDENCE: f32 = 240.0;
pub const MAX_PHRASE_WORDS: usize = 4;
pub const MAX_TRIBE_GRAMMARS: usize = 512;

/// One tribe's learned conventions.
#[derive(Clone, Debug)]
pub struct TribeGrammar {
    pub tribe_id: u32,
    pub classes: [ClassEvidence; VOCAB_SIZE],
    /// `order[a][b]` counts grounded observations of class `a` before class
    /// `b`. The word-order convention is the ranking of this matrix.
    pub order: [[f32; NUM_CLASSES]; NUM_CLASSES],
    /// Grounded evidence that a word slot fills a semantic role. Learned from
    /// real utterances whose roles were observable (who acted, on what, where).
    pub roles: [[f32; NUM_ROLES]; VOCAB_SIZE],
    /// Precedence counts between semantic roles, learned from the same
    /// utterances. The role order is a ranking of this matrix.
    pub role_order: [[f32; NUM_ROLES]; NUM_ROLES],
    /// Optional case markers derived from the tribe's phonology.
    pub case_markers: [SoundSeq; NUM_ROLES],
    pub morphology: Morphology,
    pub phonology: Phonology,
    pub observations: u32,
    pub changes: u32,
    /// Listener parse attempts and those whose role assignment was correct.
    /// These make parse accuracy an observed quantity rather than a guess.
    pub parse_trials: u32,
    pub parse_correct: u32,
}

impl TribeGrammar {
    /// First contact with a tribe: only its sound system is known, so the
    /// affixes are already phonetic but no word order has been observed.
    pub fn bootstrap(tribe_id: u32, language: &TribeLanguage) -> Self {
        let phonology = Phonology::from_language(language);
        let morphology = phonology.derive_morphology(false);
        let case_markers = phonology.derive_case_markers();
        Self {
            tribe_id,
            classes: [ClassEvidence::default(); VOCAB_SIZE],
            order: [[0.0; NUM_CLASSES]; NUM_CLASSES],
            roles: [[0.0; NUM_ROLES]; VOCAB_SIZE],
            role_order: [[0.0; NUM_ROLES]; NUM_ROLES],
            case_markers,
            morphology,
            phonology,
            observations: 0,
            changes: 0,
            parse_trials: 0,
            parse_correct: 0,
        }
    }

    pub fn observe_word(&mut self, word: u16, cue: UsageCue, weight: f32) {
        let slot = word_slot(word);
        self.classes[slot].observe(cue, weight);
        self.observations = self.observations.saturating_add(1);
    }

    /// Observe a grounded multi-word utterance. `cues[i]` describes the real
    /// situation behind `words[i]`; adjacent pairs feed the precedence matrix.
    pub fn observe_sequence(&mut self, words: &[u16], cues: &[UsageCue], weight: f32) {
        if words.is_empty() {
            return;
        }
        let before = self.word_order();
        let before_roles = self.role_order();
        let w = weight.clamp(0.0, 4.0);
        for (i, word) in words.iter().enumerate().take(MAX_PHRASE_WORDS) {
            let cue = cues.get(i).copied().unwrap_or(UsageCue::Referent);
            self.observe_word(*word, cue, w);
        }
        for pair in words.windows(2).take(MAX_PHRASE_WORDS.saturating_sub(1)) {
            let (a, _) = self.class_of(pair[0]);
            let (b, _) = self.class_of(pair[1]);
            if a != b {
                let cell = &mut self.order[a as usize][b as usize];
                *cell = (*cell + w).min(MAX_ORDER_EVIDENCE);
            }
        }
        let derived: Vec<SemRole> = words
            .iter()
            .enumerate()
            .take(MAX_PHRASE_WORDS)
            .map(|(i, _)| {
                cues.get(i)
                    .copied()
                    .map(SemRole::from_cue)
                    .unwrap_or(SemRole::Object)
            })
            .collect();
        self.observe_roles(words, &derived, w);
        self.realign_morphology();
        // A convention that actually changed surface order is a real language
        // change, not just another observation.
        if self.observations >= 4 && (self.word_order() != before || self.role_order() != before_roles) {
            self.changes = self.changes.saturating_add(1);
        }
    }

    /// Observe grounded semantic roles for a real utterance. This is the only
    /// way role evidence and role order enter the grammar, so a community's
    /// case system and argument order can only come from use.
    pub fn observe_roles(&mut self, words: &[u16], roles: &[SemRole], weight: f32) {
        let w = weight.clamp(0.0, 4.0);
        if w <= 0.0 {
            return;
        }
        for (i, word) in words.iter().enumerate().take(MAX_PHRASE_WORDS) {
            let Some(role) = roles.get(i) else { continue };
            let slot = word_slot(*word);
            let cell = &mut self.roles[slot][role.index()];
            *cell = (*cell + w).min(MAX_ORDER_EVIDENCE);
        }
        for pair in roles.windows(2).take(MAX_PHRASE_WORDS.saturating_sub(1)) {
            let (a, b) = (pair[0].index(), pair[1].index());
            if a != b {
                let cell = &mut self.role_order[a][b];
                *cell = (*cell + w).min(MAX_ORDER_EVIDENCE);
            }
        }
    }

    pub fn class_of(&self, word: u16) -> (WordClass, f32) {
        self.classes[word_slot(word)].infer()
    }

    /// Precedence score per class; a higher score means "comes earlier".
    fn order_scores(&self) -> [(f32, usize); NUM_CLASSES] {
        let mut scored = [(0.0f32, 0usize); NUM_CLASSES];
        for c in 0..NUM_CLASSES {
            let mut score = 0.0;
            for b in 0..NUM_CLASSES {
                if b != c {
                    score += self.order[c][b] - self.order[b][c];
                }
            }
            scored[c] = (score, c);
        }
        scored
    }

    /// The emergent phrase template. Ties resolve deterministically so the
    /// same evidence always yields the same grammar.
    pub fn word_order(&self) -> WordOrder {
        let mut scored = self.order_scores();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        WordOrder {
            slots: [
                WordClass::from_index(scored[0].1),
                WordClass::from_index(scored[1].1),
                WordClass::from_index(scored[2].1),
                WordClass::from_index(scored[3].1),
            ],
        }
    }

    /// Precedence score per role. A role scores for every other role it is
    /// observed before. Grounded role evidence breaks ties, so a role that is
    /// actually used outranks an unobserved one instead of falling back to
    /// enum order.
    fn role_order_scores(&self) -> [(f32, usize); NUM_ROLES] {
        let mut evidence = [0.0f32; NUM_ROLES];
        for row in &self.roles {
            for r in 0..NUM_ROLES {
                evidence[r] += row[r];
            }
        }
        let mut scored = [(0.0f32, 0usize); NUM_ROLES];
        for r in 0..NUM_ROLES {
            let mut score = 0.0;
            for b in 0..NUM_ROLES {
                if b != r {
                    let forward = self.role_order[r][b];
                    let backward = self.role_order[b][r];
                    if forward > backward + 1e-6 {
                        score += 1.0 + (forward - backward).min(1.0) * 0.01;
                    }
                }
            }
            score += evidence[r] * 0.001;
            scored[r] = (score, r);
        }
        scored
    }

    /// The emergent argument order. Ties resolve by role index, so identical
    /// evidence always yields the same order.
    pub fn role_order(&self) -> RoleOrder {
        let mut scored = self.role_order_scores();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        RoleOrder {
            slots: [
                SemRole::from_index(scored[0].1),
                SemRole::from_index(scored[1].1),
                SemRole::from_index(scored[2].1),
                SemRole::from_index(scored[3].1),
            ],
        }
    }

    fn role_order_margin(&self) -> f32 {
        let mut best = 0.0f32;
        let mut total = 0.0f32;
        for row in &self.role_order {
            for v in row {
                total += *v;
                if *v > best {
                    best = *v;
                }
            }
        }
        if total > 0.0 {
            (best / total).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Grounded role inference for a word slot. Returns a weak class prior with
    /// zero confidence when no role evidence exists.
    pub fn infer_role(&self, word: u16) -> (SemRole, f32) {
        let slot = word_slot(word);
        let total: f32 = self.roles[slot].iter().sum();
        if total <= 1e-4 {
            return (self.class_of(word).0.role_hint(), 0.0);
        }
        let mut best = 0usize;
        let mut best_v = -1.0f32;
        for (i, v) in self.roles[slot].iter().enumerate() {
            if *v > best_v + 1e-6 {
                best_v = *v;
                best = i;
            }
        }
        let second = self.roles[slot]
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != best)
            .map(|(_, v)| *v)
            .fold(0.0f32, f32::max);
        let margin = ((best_v - second) / total).clamp(0.0, 1.0);
        let exposure = 1.0 - (-total / 6.0).exp();
        (SemRole::from_index(best), (margin * exposure).clamp(0.0, 1.0))
    }

    /// Fraction of observed vocabulary with a confident role, blended with how
    /// strongly the community agrees on argument order. This is the measurable
    /// sense in which utterances are built from parts rather than holistically.
    pub fn compositionality(&self) -> f32 {
        let mut confident = 0usize;
        let mut observed = 0usize;
        for slot in 0..VOCAB_SIZE {
            let total: f32 = self.roles[slot].iter().sum();
            if total > 0.0 {
                observed += 1;
                let (_, conf) = self.infer_role((slot as u16) << 4);
                if conf > 0.30 {
                    confident += 1;
                }
            }
        }
        let coverage = if observed > 0 {
            confident as f32 / observed as f32
        } else {
            0.0
        };
        (0.55 * coverage + 0.45 * self.role_order_margin()).clamp(0.0, 1.0)
    }

    /// Parse a heard word sequence into semantic roles using only learned
    /// evidence and the community's role order. Every assignment of roles to
    /// positions is scored; the best and runner-up give an explicit ambiguity
    /// measure. `expected` may be empty, otherwise it supplies the grounded
    /// roles the listener needs and drives omission penalties.
    pub fn parse(&self, words: &[u16], expected: &[SemRole]) -> ParseResult {
        let n = words.len().min(MAX_PHRASE_WORDS);
        let mut result = ParseResult::default();
        if n == 0 {
            return result;
        }
        let order = self.role_order();
        let mut best_score = f32::NEG_INFINITY;
        let mut second_score = f32::NEG_INFINITY;
        let mut best_assignment = [0usize; MAX_PHRASE_WORDS];
        let mut used = [false; NUM_ROLES];
        let mut current = [0usize; MAX_PHRASE_WORDS];
        self.search_assignments(
            words,
            &order,
            0,
            n,
            &mut used,
            &mut current,
            &mut best_score,
            &mut second_score,
            &mut best_assignment,
        );
        for i in 0..n {
            result.roles[i] = Some(SemRole::from_index(best_assignment[i]));
        }
        let mut evidence_sum = 0.0f32;
        let mut fit_sum = 0.0f32;
        for i in 0..n {
            let role = SemRole::from_index(best_assignment[i]);
            let slot = word_slot(words[i]);
            let total: f32 = self.roles[slot].iter().sum();
            let ev = if total > 1e-4 {
                self.roles[slot][role.index()] / total
            } else if self.class_of(words[i]).0.role_hint() == role {
                0.10
            } else {
                0.02
            };
            evidence_sum += ev;
            fit_sum += position_fit(order.position(role), i);
        }
        let order_fit = fit_sum / n as f32;
        result.order_fit = order_fit.clamp(0.0, 1.0);
        result.ambiguity = if best_score > 1e-4 && second_score.is_finite() {
            ((best_score - second_score) / best_score).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let mut omissions = 0usize;
        for role in expected {
            if !best_assignment[..n].contains(&role.index()) {
                omissions += 1;
            }
        }
        result.omissions = omissions.min(u8::MAX as usize) as u8;
        let omission_ratio = if expected.is_empty() {
            0.0
        } else {
            omissions as f32 / expected.len() as f32
        };
        let mean_evidence = evidence_sum / n as f32;
        result.confidence = (mean_evidence
            * (0.45 + 0.55 * result.order_fit)
            * (1.0 - 0.45 * result.ambiguity))
            .clamp(0.0, 1.0);
        result.grammaticality = (result.order_fit
            * (1.0 - 0.40 * result.ambiguity)
            * (1.0 - 0.55 * omission_ratio))
            .clamp(0.0, 1.0);
        if expected.is_empty() {
            result.accuracy = 0.0;
        } else {
            let matched = expected
                .iter()
                .filter(|r| best_assignment[..n].contains(&r.index()))
                .count();
            result.accuracy = (matched as f32 / expected.len() as f32).clamp(0.0, 1.0);
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn search_assignments(
        &self,
        words: &[u16],
        order: &RoleOrder,
        position: usize,
        n: usize,
        used: &mut [bool; NUM_ROLES],
        current: &mut [usize; MAX_PHRASE_WORDS],
        best_score: &mut f32,
        second_score: &mut f32,
        best_assignment: &mut [usize; MAX_PHRASE_WORDS],
    ) {
        if position >= n {
            let score = self.assignment_score(words, order, current, n);
            if score > *best_score {
                *second_score = *best_score;
                *best_score = score;
                *best_assignment = *current;
            } else if score > *second_score {
                *second_score = score;
            }
            return;
        }
        for role in 0..NUM_ROLES {
            if used[role] {
                continue;
            }
            used[role] = true;
            current[position] = role;
            self.search_assignments(
                words,
                order,
                position + 1,
                n,
                used,
                current,
                best_score,
                second_score,
                best_assignment,
            );
            used[role] = false;
        }
    }

    fn assignment_score(
        &self,
        words: &[u16],
        order: &RoleOrder,
        assignment: &[usize; MAX_PHRASE_WORDS],
        n: usize,
    ) -> f32 {
        let mut score = 0.0f32;
        for i in 0..n {
            let role = SemRole::from_index(assignment[i]);
            let slot = word_slot(words[i]);
            let total: f32 = self.roles[slot].iter().sum();
            let ev = if total > 1e-4 {
                self.roles[slot][role.index()] / total
            } else if self.class_of(words[i]).0.role_hint() == role {
                0.10
            } else {
                0.02
            };
            score += ev * 4.0 + position_fit(order.position(role), i) * 0.8;
        }
        score
    }

    /// Learn roles and role order from a real utterance, weighted by whether
    /// the listener actually understood it. Children carry a larger learning
    /// rate (over-regularization), so the same exposure changes them more.
    /// Returns the parse the listener formed *before* learning.
    pub fn comprehend(
        &mut self,
        words: &[u16],
        expected: &[SemRole],
        comprehension: f32,
        attention: f32,
        child: bool,
    ) -> ParseResult {
        let result = self.parse(words, expected);
        if !words.is_empty() && !expected.is_empty() {
            self.parse_trials = self.parse_trials.saturating_add(1);
            if result.accuracy >= 0.5 {
                self.parse_correct = self.parse_correct.saturating_add(1);
            }
        }
        let comp = comprehension.clamp(0.0, 1.0);
        if comp > 0.20 && !expected.is_empty() {
            self.observations = self.observations.saturating_add(1);
            let mut weight = comp * attention.clamp(0.0, 1.0) * 0.40;
            if child {
                weight *= 1.6;
            }
            self.observe_roles(words, expected, weight.max(0.04));
        }
        result
    }

    /// Parse accuracy observed on real utterances.
    pub fn parse_accuracy(&self) -> f32 {
        if self.parse_trials == 0 {
            0.0
        } else {
            (self.parse_correct as f32 / self.parse_trials as f32).clamp(0.0, 1.0)
        }
    }

    fn modifier_leads_noun(&self) -> bool {
        self.order[WordClass::Modifier as usize][WordClass::Noun as usize]
            > self.order[WordClass::Noun as usize][WordClass::Modifier as usize] + 0.5
    }

    /// Affixes follow the head/dependent order the tribe actually uses:
    /// dependent-before-head communities mark by prefix, head-first ones by
    /// suffix. This makes morphological drift a consequence of syntactic drift.
    pub fn realign_morphology(&mut self) {
        let prefix = self.modifier_leads_noun();
        if prefix != self.morphology.prefix {
            self.morphology.prefix = prefix;
            self.changes = self.changes.saturating_add(1);
        }
    }

    /// Re-read the sound system from the living language. A new dominant
    /// nucleus/onset produces new affixes and counts as a language change.
    pub fn regenerate_morphology(&mut self, language: &TribeLanguage) {
        let phonology = Phonology::from_language(language);
        if phonology.fingerprint() != self.phonology.fingerprint() || self.phonology.forms == 0 {
            let prefix = self.modifier_leads_noun();
            self.morphology = phonology.derive_morphology(prefix);
            self.phonology = phonology;
            self.changes = self.changes.saturating_add(1);
        } else {
            self.phonology = phonology;
        }
    }

    fn order_margin(&self) -> f32 {
        let mut best = 0.0f32;
        let mut total = 0.0f32;
        for row in &self.order {
            for v in row {
                total += *v;
                if *v > best {
                    best = *v;
                }
            }
        }
        if total > 0.0 {
            (best / total).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// How well supported this grammar is by grounded usage.
    pub fn confidence(&self) -> f32 {
        let exposure = 1.0 - (-(self.observations as f32) / 16.0).exp();
        let mut class_sum = 0.0f32;
        let mut class_n = 0usize;
        for c in &self.classes {
            if c.total() > 0.0 {
                class_sum += c.infer().1;
                class_n += 1;
            }
        }
        let class_conf = if class_n > 0 {
            class_sum / class_n as f32
        } else {
            0.0
        };
        let mut role_sum = 0.0f32;
        let mut role_n = 0usize;
        for (slot, row) in self.roles.iter().enumerate() {
            if row.iter().sum::<f32>() > 0.0 {
                role_sum += self.infer_role((slot as u16) << 4).1;
                role_n += 1;
            }
        }
        let role_conf = if role_n > 0 {
            role_sum / role_n as f32
        } else {
            0.0
        };
        let syntax = 0.40 * class_conf
            + 0.25 * self.order_margin()
            + 0.20 * role_conf
            + 0.15 * self.role_order_margin();
        (exposure * syntax).clamp(0.0, 1.0)
    }

    /// Next-generation reanalysis: one precedence pair is reinforced and, now
    /// and then, a marker phoneme shifts. Repeated over generations this is how
    /// an order convention drifts instead of freezing.
    pub fn drift<R: Rng>(&mut self, rng: &mut R) {
        let a = rng.gen_range(0..NUM_CLASSES);
        let offset = rng.gen_range(1..NUM_CLASSES);
        let b = (a + offset) % NUM_CLASSES;
        let strength = rng.gen_range(0.8..2.6);
        let cell = &mut self.order[a][b];
        *cell = (*cell + strength).min(MAX_ORDER_EVIDENCE);
        // Generational reanalysis can also reassign argument order without any
        // new word order evidence: the two conventions drift independently.
        if rng.gen_bool(0.45) {
            let ra = rng.gen_range(0..NUM_ROLES);
            let rb = (ra + rng.gen_range(1..NUM_ROLES)) % NUM_ROLES;
            let rc = &mut self.role_order[ra][rb];
            *rc = (*rc + strength * 0.8).min(MAX_ORDER_EVIDENCE);
        }
        if rng.gen_bool(0.35) {
            let kind = if rng.gen_bool(0.5) {
                MorphKind::Plural
            } else {
                MorphKind::Past
            };
            let mut phones: Vec<u8> = self.morphology.marker(kind).phonemes().collect();
            if !phones.is_empty() {
                let i = rng.gen_range(0..phones.len());
                let mut p = rng.gen_range(0..PHONEMES.len()) as u8;
                if p == phones[i] {
                    p = (p + 1) % PHONEMES.len() as u8;
                }
                phones[i] = p;
                if let Some(new_marker) = SoundSeq::from_phones(&phones) {
                    match kind {
                        MorphKind::Plural => self.morphology.plural = new_marker,
                        MorphKind::Past => self.morphology.past = new_marker,
                    }
                }
            }
        }
        self.changes = self.changes.saturating_add(1);
    }

    /// A learner acquires a model's grammar. Attention/fidelity decide how
    /// much of the convention survives; a child re-regularizes what it heard.
    pub fn learn_from<R: Rng>(&mut self, model: &TribeGrammar, attention: f32, rng: &mut R) -> usize {
        let a = rng.gen_range(0..NUM_CLASSES);
        let offset = rng.gen_range(1..NUM_CLASSES);
        let b = (a + offset) % NUM_CLASSES;
        let mut adopted = 0usize;
        if model.order[a][b] > self.order[a][b] + 0.5 && rng.gen_bool(attention.clamp(0.0, 1.0) as f64) {
            self.order[a][b] = self.order[a][b] * 0.45 + model.order[a][b] * 0.55;
            adopted += 1;
        }
        // Argument order spreads with the same contact as surface word order.
        if rng.gen_bool((attention * 0.45).clamp(0.0, 0.7) as f64) {
            let ra = rng.gen_range(0..NUM_ROLES);
            let rb = (ra + rng.gen_range(1..NUM_ROLES)) % NUM_ROLES;
            if model.role_order[ra][rb] > self.role_order[ra][rb] + 0.5 {
                self.role_order[ra][rb] =
                    self.role_order[ra][rb] * 0.45 + model.role_order[ra][rb] * 0.55;
                adopted += 1;
            }
        }
        if rng.gen_bool((attention * 0.35).clamp(0.0, 0.6) as f64) {
            if !model.morphology.plural.same_form(self.morphology.plural) {
                self.morphology.plural = model.morphology.plural;
                adopted += 1;
            }
            if !model.morphology.past.same_form(self.morphology.past) {
                self.morphology.past = model.morphology.past;
                adopted += 1;
            }
        }
        if adopted > 0 {
            self.changes = self.changes.saturating_add(adopted as u32);
            self.realign_morphology();
        }
        adopted
    }

    /// Vertical transmission. Most of the parent's analysis survives, but the
    /// child drops weak cues (over-regularization) and reanalyzes once.
    pub fn inherit<R: Rng>(&self, tribe_id: u32, rng: &mut R, fidelity: f32) -> Self {
        let mut child = self.clone();
        child.tribe_id = tribe_id;
        let keep = (0.45 + 0.50 * fidelity.clamp(0.0, 1.0)).clamp(0.35, 0.95);
        for c in &mut child.classes {
            c.decay(keep);
            let max = c.cues.iter().cloned().fold(0.0f32, f32::max);
            if max > 0.0 {
                if let Some((i, min)) = c
                    .cues
                    .iter()
                    .cloned()
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                {
                    if min < max * 0.35 {
                        c.cues[i] = 0.0;
                    }
                }
            }
        }
        for row in &mut child.order {
            for v in row {
                *v *= keep;
            }
        }
        for row in &mut child.roles {
            for v in row {
                *v *= keep;
            }
        }
        for row in &mut child.role_order {
            for v in row {
                *v *= keep;
            }
        }
        child.case_markers = child.phonology.derive_case_markers();
        child.morphology.confidence *= 0.8;
        child.observations = 0;
        child.changes = 0;
        child.parse_trials = 0;
        child.parse_correct = 0;
        child.drift(rng);
        child
    }

    /// Compose an event into this tribe's grammatical surface. Slots follow the
    /// learned order, absent roles are skipped, and tense/number are realised
    /// with the generated affixes.
    pub fn compose(&self, phrase: &EventPhrase) -> SpokenPhrase {
        let order = self.word_order();
        let mut words = Vec::with_capacity(MAX_PHRASE_WORDS);
        let mut sounds = Vec::with_capacity(MAX_PHRASE_WORDS);
        let mut complete = 0usize;
        let mut wanted = 0usize;
        for class in order.slots {
            let (word, morph) = match class {
                WordClass::Noun => {
                    if phrase.noun.is_some() {
                        wanted += 1;
                    }
                    (
                        phrase.noun,
                        if phrase.plural {
                            Some(MorphKind::Plural)
                        } else {
                            None
                        },
                    )
                }
                WordClass::Verb => {
                    if phrase.verb.is_some() {
                        wanted += 1;
                    }
                    (
                        phrase.verb,
                        if phrase.past { Some(MorphKind::Past) } else { None },
                    )
                }
                WordClass::Modifier => {
                    if phrase.modifier.is_some() {
                        wanted += 1;
                    }
                    (phrase.modifier, None)
                }
                WordClass::Particle => {
                    if phrase.particle.is_some() {
                        wanted += 1;
                    }
                    (phrase.particle, None)
                }
            };
            if let Some(w) = word {
                if words.len() >= MAX_PHRASE_WORDS {
                    break;
                }
                let stem = SoundSeq::from_word(w);
                words.push(w);
                sounds.push(match morph {
                    Some(kind) => self.morphology.apply(stem, kind),
                    None => stem,
                });
                complete += 1;
            }
        }
        let completeness = if wanted > 0 {
            complete as f32 / wanted as f32
        } else {
            0.0
        };
        SpokenPhrase {
            words,
            sounds,
            order,
            confidence: (self.confidence() * (0.55 + 0.45 * completeness)).clamp(0.0, 1.0),
        }
    }

    /// Compose a role-bearing utterance using the community's learned role
    /// order. Agent and object receive the generated case markers; plural and
    /// past remain optional. Nothing here selects a canonical order.
    pub fn compose_roles(&self, phrase: &RolePhrase) -> SpokenUtterance {
        let order = self.role_order();
        let mut words = Vec::with_capacity(MAX_PHRASE_WORDS);
        let mut roles = Vec::with_capacity(MAX_PHRASE_WORDS);
        let mut sounds = Vec::with_capacity(MAX_PHRASE_WORDS);
        let mut wanted = 0usize;
        let mut complete = 0usize;
        for role in order.slots {
            if phrase.word(role).is_some() {
                wanted += 1;
            }
        }
        for role in order.slots {
            let Some(word) = phrase.word(role) else { continue };
            if words.len() >= MAX_PHRASE_WORDS {
                break;
            }
            let stem = SoundSeq::from_word(word);
            let morph = match role {
                SemRole::Action if phrase.past => Some(MorphKind::Past),
                SemRole::Agent | SemRole::Object if phrase.plural => Some(MorphKind::Plural),
                _ => None,
            };
            let mut sound = match morph {
                Some(kind) => self.morphology.apply(stem, kind),
                None => stem,
            };
            if matches!(role, SemRole::Agent | SemRole::Object) {
                sound = self.case_markers[role.index()].concat(sound);
            }
            words.push(word);
            roles.push(role);
            sounds.push(sound);
            complete += 1;
        }
        let completeness = if wanted > 0 {
            complete as f32 / wanted as f32
        } else {
            0.0
        };
        SpokenUtterance {
            words,
            roles,
            sounds,
            order,
            confidence: (self.confidence() * (0.55 + 0.45 * completeness)).clamp(0.0, 1.0),
        }
    }
}

/// A phrase to express. All roles are optional so the same machinery covers
/// "hunt food" (verb + noun) and "danger near" (noun + modifier).
#[derive(Clone, Copy, Debug, Default)]
pub struct EventPhrase {
    pub verb: Option<u16>,
    pub noun: Option<u16>,
    pub modifier: Option<u16>,
    pub particle: Option<u16>,
    pub plural: bool,
    pub past: bool,
}

impl EventPhrase {
    pub fn two(verb: u16, noun: u16) -> Self {
        Self {
            verb: Some(verb),
            noun: Some(noun),
            ..Self::default()
        }
    }
}

/// The surface result of composition: ordered words plus their phonetic forms.
#[derive(Clone, Debug)]
pub struct SpokenPhrase {
    pub words: Vec<u16>,
    pub sounds: Vec<SoundSeq>,
    pub order: WordOrder,
    pub confidence: f32,
}

impl SpokenPhrase {
    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Phonetic surface, including the generated morphology.
    pub fn text(&self) -> String {
        self.sounds
            .iter()
            .map(|s| s.text())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The underlying social-language words (unmarked stems).
    pub fn words_text(&self) -> String {
        self.words
            .iter()
            .map(|w| word_text(*w))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Bounded registry of per-tribe grammars. This is the unit that persists with
/// the world, so conventions survive a reload instead of being re-invented.
#[derive(Clone, Debug, Default)]
pub struct GrammarBook {
    pub tribes: Vec<TribeGrammar>,
    pub dropped: u64,
    pub inheritances: u64,
}

impl GrammarBook {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, tribe_id: u32) -> Option<&TribeGrammar> {
        self.tribes.iter().find(|g| g.tribe_id == tribe_id)
    }

    pub fn get_mut(&mut self, tribe_id: u32) -> Option<&mut TribeGrammar> {
        self.tribes.iter_mut().find(|g| g.tribe_id == tribe_id)
    }

    pub fn ensure(&mut self, tribe_id: u32, language: &TribeLanguage) -> &mut TribeGrammar {
        if let Some(i) = self.tribes.iter().position(|g| g.tribe_id == tribe_id) {
            return &mut self.tribes[i];
        }
        self.prune_for_room();
        self.tribes
            .push(TribeGrammar::bootstrap(tribe_id, language));
        let last = self.tribes.len() - 1;
        &mut self.tribes[last]
    }

    /// Evict the least-supported grammar so the registry stays bounded. Ties
    /// resolve by tribe id, keeping the choice deterministic.
    fn prune_for_room(&mut self) {
        while self.tribes.len() >= MAX_TRIBE_GRAMMARS {
            let victim = self
                .tribes
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    a.confidence()
                        .total_cmp(&b.confidence())
                        .then(a.observations.cmp(&b.observations))
                        .then(a.tribe_id.cmp(&b.tribe_id))
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            self.tribes.remove(victim);
            self.dropped = self.dropped.saturating_add(1);
        }
    }

    pub fn observe(
        &mut self,
        tribe_id: u32,
        language: &TribeLanguage,
        words: &[u16],
        cues: &[UsageCue],
        weight: f32,
    ) {
        let grammar = self.ensure(tribe_id, language);
        grammar.observe_sequence(words, cues, weight);
    }

    /// Observe a real role-bearing utterance. This is the comprehension-driven
    /// path used by living listeners, and the only source of role order.
    pub fn observe_roles(
        &mut self,
        tribe_id: u32,
        language: &TribeLanguage,
        words: &[u16],
        roles: &[SemRole],
        weight: f32,
    ) {
        let grammar = self.ensure(tribe_id, language);
        grammar.observe_roles(words, roles, weight);
    }

    /// Horizontal transmission: a neighbouring tribe's convention spreads in
    /// proportion to how much attention its speakers command.
    pub fn learn_between<R: Rng>(
        &mut self,
        model_tribe: u32,
        learner_tribe: u32,
        language: &TribeLanguage,
        attention: f32,
        rng: &mut R,
    ) -> usize {
        let Some(model) = self.get(model_tribe).cloned() else {
            return 0;
        };
        let learner = self.ensure(learner_tribe, language);
        learner.learn_from(&model, attention, rng)
    }

    /// A child tribe starts from its parent's grammar with reanalysis.
    pub fn inherit_tribe<R: Rng>(
        &mut self,
        parent_tribe: u32,
        child_tribe: u32,
        language: &TribeLanguage,
        fidelity: f32,
        rng: &mut R,
    ) {
        if let Some(parent) = self.get(parent_tribe).cloned() {
            self.prune_for_room();
            let child = parent.inherit(child_tribe, rng, fidelity);
            self.tribes.push(child);
            self.inheritances = self.inheritances.saturating_add(1);
        } else {
            self.ensure(child_tribe, language);
        }
    }

    /// Generational drift for every community that still exists.
    pub fn drift_all<R: Rng>(&mut self, rng: &mut R, chance: f32) {
        for g in &mut self.tribes {
            if rng.gen_bool(chance.clamp(0.0, 1.0) as f64) {
                g.drift(rng);
            }
        }
    }

    /// Re-read every community's sound system after the tribe languages drift.
    pub fn refresh_phonology(&mut self, languages: &[(u32, TribeLanguage)]) {
        for (tribe_id, lang) in languages {
            if let Some(g) = self.get_mut(*tribe_id) {
                g.regenerate_morphology(lang);
            }
        }
    }

    /// Language loss: conventions nobody uses any more lose confidence, and
    /// empty grammars are forgotten.
    pub fn decay(&mut self, dt_days: f32) {
        let d = dt_days.clamp(0.0, 30.0);
        if d <= 0.0 {
            return;
        }
        let keep = (1.0 - 0.002 * d).clamp(0.6, 1.0);
        for g in &mut self.tribes {
            for row in &mut g.order {
                for v in row {
                    *v *= keep;
                }
            }
            for row in &mut g.role_order {
                for v in row {
                    *v *= keep;
                }
            }
            for row in &mut g.roles {
                for v in row {
                    *v *= keep;
                }
            }
            for c in &mut g.classes {
                c.decay(keep);
            }
            g.morphology.confidence *= keep;
        }
        self.tribes.retain(|g| {
            g.observations > 0 || g.confidence() > 0.02 || g.changes > 0
        });
    }

    pub fn compact(&mut self) {
        if self.tribes.len() > MAX_TRIBE_GRAMMARS {
            self.prune_for_room();
        }
    }

    pub fn len(&self) -> usize {
        self.tribes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tribes.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn grounded_evidence_raises_word_confidence() {
        let mut rng = StdRng::seed_from_u64(4);
        let mut lex = Lexicon::new(&mut rng);
        let word = 3usize;
        let before = lex.confidence(word);
        assert!(before < 0.05, "random weights must not look confident");
        for _ in 0..30 {
            lex.reinforce(word, CommContext::Food, 0.08);
        }
        let after = lex.confidence(word);
        assert!(
            after > before + 0.5,
            "grounded exposure should raise confidence: {before} -> {after}"
        );
        assert_eq!(lex.dominant_meaning(word).0, CommContext::Food);
    }

    #[test]
    fn confidence_falls_when_a_word_is_never_grounded() {
        let mut rng = StdRng::seed_from_u64(5);
        let mut lex = Lexicon::new(&mut rng);
        for _ in 0..30 {
            lex.reinforce(2, CommContext::Predator, 0.08);
        }
        let trained = lex.confidence(2);
        for _ in 0..8 {
            lex.decay(30.0);
        }
        let faded = lex.confidence(2);
        assert!(
            faded < trained * 0.5,
            "no exposure should erode confidence: {trained} -> {faded}"
        );
    }

    #[test]
    fn child_inheritance_keeps_less_evidence_than_the_parent() {
        let mut rng = StdRng::seed_from_u64(6);
        let mut parent = Lexicon::new(&mut rng);
        for _ in 0..20 {
            parent.reinforce(1, CommContext::Gather, 0.06);
        }
        let child = parent.inherit(&mut rng);
        let pe: f32 = parent.evidence.iter().sum();
        let ce: f32 = child.evidence.iter().sum();
        assert!(ce < pe);
        assert!(child.evidence.iter().all(|e| e.is_finite()));
    }

    // -- grammar -----------------------------------------------------------

    fn tribe_lang(seed: u64) -> TribeLanguage {
        let mut rng = StdRng::seed_from_u64(seed);
        TribeLanguage::new(&mut rng)
    }

    /// Every term is the same form, so the tribe's phonology is exactly known.
    fn uniform_lang(word: u16) -> TribeLanguage {
        TribeLanguage {
            words: [word; crate::sim::social::NUM_TERMS],
            changes: 0,
            speakers: 0,
            understood: 0,
        }
    }

    #[test]
    fn word_classes_are_inferred_from_grounded_usage() {
        let lang = tribe_lang(11);
        let mut g = TribeGrammar::bootstrap(1, &lang);
        let noun = 0x12u16;
        let verb = 0x34u16;
        let adjective = 0x56u16;
        let particle = 0x78u16;
        for _ in 0..12 {
            g.observe_word(noun, UsageCue::Referent, 1.0);
            g.observe_word(verb, UsageCue::Event, 1.0);
            g.observe_word(adjective, UsageCue::Qualifier, 1.0);
            g.observe_word(particle, UsageCue::Relator, 1.0);
        }
        let (c, conf) = g.class_of(noun);
        assert_eq!(c, WordClass::Noun);
        assert!(conf > 0.5, "grounded noun evidence must be confident: {conf}");
        assert_eq!(g.class_of(verb).0, WordClass::Verb);
        assert_eq!(g.class_of(adjective).0, WordClass::Modifier);
        assert_eq!(g.class_of(particle).0, WordClass::Particle);

        // A word nobody has grounded carries no class confidence at all.
        let (_, unknown) = g.class_of(0x9Au16);
        assert_eq!(unknown, 0.0);
        assert!(g.confidence() > 0.0);
    }

    #[test]
    fn ambiguous_usage_yields_weak_class_confidence() {
        let lang = tribe_lang(12);
        let mut g = TribeGrammar::bootstrap(2, &lang);
        // The same form is used both to name things and to describe events, so
        // no class dominates and the learner stays unsure.
        for _ in 0..20 {
            g.observe_word(0x21, UsageCue::Referent, 1.0);
            g.observe_word(0x21, UsageCue::Event, 1.0);
        }
        let (_, conf) = g.class_of(0x21);
        assert!(conf < 0.12, "mixed evidence must not be confident: {conf}");
    }

    #[test]
    fn word_order_emerges_per_tribe_and_can_drift() {
        let lang = tribe_lang(13);
        let verb = 0x3Au16;
        let noun = 0x4Bu16;

        let mut verb_first = TribeGrammar::bootstrap(10, &lang);
        let mut noun_first = TribeGrammar::bootstrap(11, &lang);
        for _ in 0..24 {
            verb_first.observe_sequence(&[verb, noun], &[UsageCue::Event, UsageCue::Referent], 2.0);
            noun_first.observe_sequence(&[noun, verb], &[UsageCue::Referent, UsageCue::Event], 2.0);
        }
        let a = verb_first.word_order();
        let b = noun_first.word_order();
        assert!(
            a.position(WordClass::Verb) < a.position(WordClass::Noun),
            "tribe A should put the predicate first: {}",
            a.name()
        );
        assert!(
            b.position(WordClass::Noun) < b.position(WordClass::Verb),
            "tribe B should put the referent first: {}",
            b.name()
        );
        assert_ne!(a.name(), b.name());

        // Composition must obey each tribe's own convention.
        let phrase = EventPhrase::two(verb, noun);
        assert_eq!(verb_first.compose(&phrase).words, vec![verb, noun]);
        assert_eq!(noun_first.compose(&phrase).words, vec![noun, verb]);

        // Contact: repeated exposure to the neighbour's utterances can flip a
        // convention. This is horizontal transmission, not a hard-coded swap.
        let model = verb_first.clone();
        let before = noun_first.word_order();
        for _ in 0..60 {
            noun_first.observe_sequence(&[verb, noun], &[UsageCue::Event, UsageCue::Referent], 2.0);
        }
        let after = noun_first.word_order();
        assert_ne!(
            before.name(),
            after.name(),
            "heavy contact should be able to change the order convention"
        );
        assert_eq!(after, model.word_order());
        assert!(noun_first.changes > 0);

        // Phonetic/generational drift keeps a grammar from freezing.
        let mut rng = StdRng::seed_from_u64(99);
        let changes_before = verb_first.changes;
        for _ in 0..10 {
            verb_first.drift(&mut rng);
        }
        assert!(verb_first.changes > changes_before);
        assert!(verb_first.morphology.plural.len >= 1);
    }

    #[test]
    fn morphology_is_generated_from_the_tribes_phonology() {
        // `SoundSeq::from_word(0x70)` is "ma": onset m, nucleus a.
        let ma_lang = uniform_lang(0x70);
        let mut g = TribeGrammar::bootstrap(21, &ma_lang);
        assert_eq!(g.morphology.plural.text(), "ma");
        assert_eq!(g.morphology.past.text(), "ka");
        assert!(!g.morphology.prefix);

        // The sound system shifts to "ke": the affixes are re-generated from
        // the new dominant nucleus/onset instead of being looked up.
        let ke_lang = uniform_lang(0x51);
        g.regenerate_morphology(&ke_lang);
        assert_eq!(g.morphology.plural.text(), "ke");
        assert_ne!(g.morphology.plural.text(), "ma");
        assert!(g.changes > 0);

        // Affix direction follows the observed order convention.
        let noun = 0x11u16;
        let modifier = 0x22u16;
        for _ in 0..16 {
            g.observe_sequence(&[modifier, noun], &[UsageCue::Qualifier, UsageCue::Referent], 1.5);
        }
        assert!(
            g.word_order().position(WordClass::Modifier) < g.word_order().position(WordClass::Noun)
        );
        assert!(g.morphology.prefix, "dependent-first order should prefix marks");

        // Marking is bounded no matter how long the stem is.
        let long_stem = SoundSeq::from_phones(&[5, 0, 6, 1, 7, 2]).unwrap();
        let marked = g.morphology.apply(long_stem, MorphKind::Plural);
        assert!(marked.len as usize <= MAX_SEQ);
        assert!(marked.phonemes().all(|p| (p as usize) < PHONEMES.len()));
    }

    #[test]
    fn phrases_compose_role_tense_and_number() {
        let lang = uniform_lang(0x70);
        let mut g = TribeGrammar::bootstrap(31, &lang);
        let verb = 0x10u16;
        let noun = 0x20u16;
        let modifier = 0x30u16;
        let particle = 0x40u16;
        for _ in 0..16 {
            g.observe_sequence(&[verb, noun], &[UsageCue::Event, UsageCue::Referent], 2.0);
            g.observe_word(modifier, UsageCue::Qualifier, 1.0);
            g.observe_word(particle, UsageCue::Relator, 1.0);
        }

        // "hunt food", past + plural.
        let phrase = EventPhrase {
            verb: Some(verb),
            noun: Some(noun),
            past: true,
            plural: true,
            ..EventPhrase::default()
        };
        let spoken = g.compose(&phrase);
        assert_eq!(spoken.words[0], verb);
        assert_eq!(spoken.words[1], noun);
        assert!(spoken.sounds[0].text().ends_with(&g.morphology.past.text()));
        assert!(spoken.sounds[1].text().ends_with(&g.morphology.plural.text()));
        assert!(!spoken.text().is_empty());
        assert!(spoken.confidence > 0.0);

        // "danger near": a noun qualified by an adjective, no verb.
        let warning = EventPhrase {
            noun: Some(noun),
            modifier: Some(modifier),
            ..EventPhrase::default()
        };
        let spoken = g.compose(&warning);
        assert_eq!(spoken.words.len(), 2);
        assert!(spoken.words.contains(&modifier));

        // Every role present is still bounded.
        let full = EventPhrase {
            verb: Some(verb),
            noun: Some(noun),
            modifier: Some(modifier),
            particle: Some(particle),
            plural: true,
            past: true,
        };
        let spoken = g.compose(&full);
        assert!(spoken.len() <= MAX_PHRASE_WORDS);
        assert_eq!(spoken.sounds.len(), spoken.words.len());
    }

    #[test]
    fn grammar_is_inherited_with_reanalysis_and_stays_finite() {
        let lang = tribe_lang(41);
        let mut rng = StdRng::seed_from_u64(5);
        let verb = 0x31u16;
        let noun = 0x42u16;
        let mut parent = TribeGrammar::bootstrap(50, &lang);
        for _ in 0..30 {
            parent.observe_sequence(&[verb, noun], &[UsageCue::Event, UsageCue::Referent], 2.0);
        }
        let parent_order = parent.word_order();
        let child = parent.inherit(51, &mut rng, 0.85);
        assert_eq!(child.tribe_id, 51);
        assert_eq!(child.observations, 0);
        assert!(child.changes > 0, "a learner always reanalyzes once");
        assert!(child.classes.iter().all(|c| c.cues.iter().all(|v| v.is_finite())));
        assert!(child.order.iter().flatten().all(|v| v.is_finite()));
        // The inherited analysis keeps the parent's core convention even
        // though the child reanalyzed one precedence claim.
        assert!(
            child.word_order().position(WordClass::Verb)
                < child.word_order().position(WordClass::Noun),
            "core order must survive transmission: parent {} child {}",
            parent_order.name(),
            child.word_order().name()
        );

        // A low-fidelity learner does not simply freeze the parent's grammar.
        let mut changed = false;
        for seed in 0..16 {
            let mut r = StdRng::seed_from_u64(seed);
            let c = parent.inherit(60 + seed as u32, &mut r, 0.30);
            if c.word_order() != parent_order || c.morphology.plural != parent.morphology.plural {
                changed = true;
            }
        }
        assert!(changed, "imperfect transmission must allow variant grammars");
    }

    #[test]
    fn grammar_registry_is_bounded_and_deterministic() {
        let lang = uniform_lang(0x70);
        let mut book = GrammarBook::new();
        for id in 0..(MAX_TRIBE_GRAMMARS as u32 * 2 + 7) {
            book.ensure(id, &lang);
        }
        assert_eq!(book.len(), MAX_TRIBE_GRAMMARS);
        assert!(book.dropped > 0);

        let ids: Vec<u32> = book.tribes.iter().map(|g| g.tribe_id).collect();
        let mut again = GrammarBook::new();
        for id in 0..(MAX_TRIBE_GRAMMARS as u32 * 2 + 7) {
            again.ensure(id, &lang);
        }
        let ids_again: Vec<u32> = again.tribes.iter().map(|g| g.tribe_id).collect();
        assert_eq!(ids, ids_again, "eviction must be deterministic");
    }

    // -- emergent compositional grammar ------------------------------------

    fn role_utterance() -> ([u16; 3], [SemRole; 3]) {
        ([0x13, 0x27, 0x3B], [SemRole::Agent, SemRole::Action, SemRole::Place])
    }

    #[test]
    fn grammar_roles_and_order_emerge_and_improve_parse_accuracy() {
        let lang = uniform_lang(0x70);
        let mut g = TribeGrammar::bootstrap(70, &lang);
        let (words, roles) = role_utterance();

        // Before any usage the parser has no role knowledge.
        let cold = g.parse(&words, &roles);
        assert!(cold.accuracy <= 0.67, "no grounded evidence cannot parse all roles: {}", cold.accuracy);
        assert!(cold.confidence < 0.5);

        // Every real, comprehended utterance teaches grounded roles and their
        // precedence. No role order is assigned to the tribe.
        for _ in 0..24 {
            g.comprehend(&words, &roles, 1.0, 0.9, false);
        }
        let warm = g.parse(&words, &roles);
        assert!(
            warm.accuracy > cold.accuracy + 0.30,
            "parse accuracy must improve from use: {} -> {}",
            cold.accuracy,
            warm.accuracy
        );
        assert!(warm.confidence > cold.confidence);
        assert!(warm.grammaticality > cold.grammaticality);
        assert_eq!(warm.roles[0], Some(SemRole::Agent));
        assert_eq!(warm.roles[1], Some(SemRole::Action));
        assert_eq!(warm.roles[2], Some(SemRole::Place));
        assert_eq!(g.role_order().position(SemRole::Agent), 0);
        assert_eq!(g.parse_accuracy(), g.parse_correct as f32 / g.parse_trials as f32);
        assert!(g.compositionality() > 0.4);
    }

    #[test]
    fn children_learn_grammar_faster_than_adults() {
        let lang = uniform_lang(0x70);
        let (words, roles) = role_utterance();
        let mut adult = TribeGrammar::bootstrap(80, &lang);
        let mut child = TribeGrammar::bootstrap(81, &lang);
        for _ in 0..8 {
            adult.comprehend(&words, &roles, 0.9, 0.7, false);
            child.comprehend(&words, &roles, 0.9, 0.7, true);
        }
        let adult_evidence: f32 = adult.roles.iter().flatten().sum();
        let child_evidence: f32 = child.roles.iter().flatten().sum();
        assert!(
            child_evidence > adult_evidence * 1.2,
            "a child must regularize faster: adult {adult_evidence}, child {child_evidence}"
        );
        assert!(child.parse(&words, &roles).accuracy >= adult.parse(&words, &roles).accuracy);
    }

    #[test]
    fn grammar_ambiguous_sequences_carry_lower_confidence_and_omissions_are_penalized() {
        let lang = uniform_lang(0x70);
        let mut g = TribeGrammar::bootstrap(82, &lang);
        // The same form is used for two incompatible roles, so nothing can
        // decide which role it fills.
        for _ in 0..12 {
            g.observe_roles(&[0x13], &[SemRole::Agent], 2.0);
            g.observe_roles(&[0x13], &[SemRole::Action], 2.0);
        }
        let (ambiguous_role, role_conf) = g.infer_role(0x13);
        assert!(role_conf < 0.20, "mixed role evidence must stay unsure: {role_conf}");
        let ambiguous = g.parse(&[0x13, 0x27], &[SemRole::Agent, SemRole::Action]);
        assert!(ambiguous.ambiguity > 0.0 || ambiguous.confidence < 0.6);
        let _ = ambiguous_role;

        // A well-learned grammar still pays for omitting an expected role.
        let (words, roles) = role_utterance();
        for _ in 0..20 {
            g.comprehend(&words, &roles, 1.0, 0.9, false);
        }
        let full = g.parse(&words, &roles);
        let truncated = g.parse(&words[..2], &[SemRole::Agent, SemRole::Action, SemRole::Place]);
        assert!(truncated.omissions > 0);
        assert!(
            truncated.grammaticality < full.grammaticality,
            "omitting a role must cost grammaticality: {} vs {}",
            truncated.grammaticality,
            full.grammaticality
        );
    }

    #[test]
    fn grammar_parser_is_bounded_deterministic_and_marks_every_role_once() {
        let lang = uniform_lang(0x70);
        let mut g = TribeGrammar::bootstrap(83, &lang);
        let (words, roles) = role_utterance();
        for _ in 0..12 {
            g.comprehend(&words, &roles, 1.0, 1.0, false);
        }
        let a = g.parse(&words, &roles);
        let b = g.parse(&words, &roles);
        assert_eq!(a, b, "same grammar and input must parse identically");
        let order = g.role_order();
        for (i, role) in order.slots.iter().enumerate() {
            for other in order.slots.iter().skip(i + 1) {
                assert_ne!(role, other, "role order must be a permutation");
            }
        }
        // Over-long input is truncated to the bounded phrase length.
        let long = [0x13u16; MAX_PHRASE_WORDS + 5];
        let parsed = g.parse(&long, &roles);
        assert!(parsed.roles[MAX_PHRASE_WORDS - 1].is_some());
        assert!(parsed.confidence.is_finite());
        let mut seen = [false; NUM_ROLES];
        for role in parsed.roles.iter().flatten() {
            assert!(!seen[role.index()], "no role may be assigned twice");
            seen[role.index()] = true;
        }
    }

    #[test]
    fn grammar_tracker_reports_grammaticality_parse_accuracy_consensus_and_compositionality() {
        let lang = uniform_lang(0x70);
        let mut tracker = LanguageTracker::new();
        let (words, roles) = role_utterance();
        for _ in 0..24 {
            tracker.observe_grammar(7, &lang, &words, &roles, 1.0, 0.9, false);
        }
        let metrics = tracker.grammar_metrics();
        assert_eq!(metrics.grammars, 1);
        assert!(metrics.grammaticality > 0.0);
        assert!(metrics.parse_accuracy > 0.0);
        assert!((metrics.word_order_consensus - 1.0).abs() < 1e-6);
        assert!(metrics.compositionality > 0.0);
        assert!(tracker.last_parse_confidence > 0.0);
        assert!(tracker.last_parse_grammaticality > 0.0);
        let parsed = tracker.parse_utterance(7, &words, &roles).expect("grammar");
        assert!(parsed.accuracy > 0.9);
        assert!(tracker.parse_utterance(999, &words, &roles).is_none());
    }

    #[test]
    fn grammar_role_order_drifts_from_use_and_survives_reanalysis() {
        let lang = uniform_lang(0x70);
        let mut action_first = TribeGrammar::bootstrap(90, &lang);
        let mut agent_first = TribeGrammar::bootstrap(91, &lang);
        let agent = 0x13u16;
        let action = 0x27u16;
        for _ in 0..20 {
            action_first.observe_roles(&[action, agent], &[SemRole::Action, SemRole::Agent], 2.0);
            agent_first.observe_roles(&[agent, action], &[SemRole::Agent, SemRole::Action], 2.0);
        }
        assert_eq!(action_first.role_order().position(SemRole::Action), 0);
        assert_eq!(agent_first.role_order().position(SemRole::Agent), 0);
        assert_ne!(action_first.role_order(), agent_first.role_order());

        let phrase = RolePhrase {
            agent: Some(agent),
            object: Some(0x31),
            action: Some(action),
            place: None,
            plural: true,
            past: true,
        };
        let spoken = action_first.compose_roles(&phrase);
        assert_eq!(spoken.words[0], action, "compose must follow learned role order");
        assert!(spoken.len() <= MAX_PHRASE_WORDS);
        assert!(spoken.sounds.iter().all(|s| s.len as usize <= MAX_SEQ));

        let mut rng = StdRng::seed_from_u64(3);
        let before = action_first.role_order();
        for _ in 0..8 {
            action_first.drift(&mut rng);
        }
        assert!(action_first.changes > 0);
        let _ = before;
    }
}
