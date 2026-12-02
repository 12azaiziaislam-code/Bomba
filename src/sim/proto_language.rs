//! Open-ended proto-language substrate.
//!
//! There are no words and no meanings here. The engine supplies a phoneme
//! inventory and a context vector; creatures invent sound sequences and bind
//! them to their own private contexts. The old Concept/SpeechAct layer is a
//! UI translation aid only and is deliberately not used by this module.

use rand::Rng;
use rayon::prelude::*;

use crate::sim::gpu;

pub const MAX_SEQ: usize = 6;
pub const PHONEMES: [&str; 12] = ["a", "e", "i", "o", "u", "k", "t", "m", "n", "s", "r", "l"];
/// The first five phonemes are vowels; the rest are consonants. Morphology is
/// generated from this split, never from a fixed affix table.
pub const VOWEL_COUNT: usize = 5;
pub const CONTEXT_DIM: usize = 8;
pub const MAX_ENTRIES: usize = 96;

/// A known context this close to what a creature is experiencing counts as
/// "the same meaning" for variant competition. Also the per-query gate used by
/// the batched (GPU or CPU) grounding pass.
pub const SAME_MEANING_RADIUS: f32 = 0.26;

#[inline]
pub fn is_vowel(p: u8) -> bool {
    (p as usize) < VOWEL_COUNT
}

#[inline]
pub fn is_consonant(p: u8) -> bool {
    (p as usize) < PHONEMES.len() && !is_vowel(p)
}

/// The eight axes a creature samples from its real situation before speaking.
/// Positive values mean "more of" the axis (full, abundant, close predator,
/// lonely, dangerous, crowded with kin, advanced, sick); negative means less.
pub const CONTEXT_AXES: [&str; CONTEXT_DIM] = [
    "energy", "food", "predator", "social", "hazard", "kin", "tech", "sickness",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SoundSeq {
    pub len: u8,
    pub phones: [u8; MAX_SEQ],
}

impl SoundSeq {
    /// Smallest valid form. Used as a neutral placeholder for generated
    /// morphology tables, which are still bounded by `MAX_SEQ`.
    pub const ZERO: Self = Self {
        len: 1,
        phones: [0; MAX_SEQ],
    };

    pub fn random<R: Rng>(rng: &mut R) -> Self {
        let len = rng.gen_range(2..=4) as u8;
        let mut phones = [0u8; MAX_SEQ];
        for p in phones.iter_mut().take(len as usize) {
            *p = rng.gen_range(0..PHONEMES.len()) as u8;
        }
        Self { len, phones }
    }

    /// Validated constructor used by save/load. A corrupt length or phoneme
    /// index is rejected instead of panicking later in `text()`.
    pub fn from_parts(len: u8, phones: [u8; MAX_SEQ]) -> Option<Self> {
        if len == 0 || len as usize > MAX_SEQ {
            return None;
        }
        if phones[..len as usize]
            .iter()
            .any(|&p| p as usize >= PHONEMES.len())
        {
            return None;
        }
        Some(Self { len, phones })
    }

    pub fn text(self) -> String {
        self.phones[..self.len as usize]
            .iter()
            .map(|&p| PHONEMES[p as usize])
            .collect()
    }

    /// Derive a pronounceable sound sequence from an invented-language word.
    /// Nibbles are folded into the phoneme inventory, so every written symbol
    /// stays inside the creatures' own sound system.
    pub fn from_word(word: u16) -> Self {
        let mut phones = [0u8; MAX_SEQ];
        phones[0] = (((word >> 4) & 0x0f) as usize % PHONEMES.len()) as u8;
        phones[1] = ((word & 0x0f) as usize % PHONEMES.len()) as u8;
        Self { len: 2, phones }
    }

    /// Build a sound from an explicit phoneme list. Rejects empty or over-long
    /// forms and out-of-inventory phonemes, so callers that generate affixes
    /// cannot produce an unpronounceable sequence.
    pub fn from_phones(phones: &[u8]) -> Option<Self> {
        if phones.is_empty() || phones.len() > MAX_SEQ {
            return None;
        }
        if phones.iter().any(|&p| p as usize >= PHONEMES.len()) {
            return None;
        }
        let mut out = [0u8; MAX_SEQ];
        out[..phones.len()].copy_from_slice(phones);
        Some(Self {
            len: phones.len() as u8,
            phones: out,
        })
    }

    #[inline]
    pub fn phonemes(self) -> impl Iterator<Item = u8> {
        (0..self.len as usize).map(move |i| self.phones[i])
    }

    #[inline]
    pub fn last(self) -> u8 {
        self.phones[(self.len as usize).saturating_sub(1)]
    }

    /// Concatenate two forms, bounded by `MAX_SEQ`. Affixation never produces
    /// an unbounded word: excess phonemes are dropped from the end.
    pub fn concat(self, other: Self) -> Self {
        let mut phones = [0u8; MAX_SEQ];
        let mut len = 0usize;
        for p in self.phonemes().chain(other.phonemes()) {
            if len >= MAX_SEQ {
                break;
            }
            phones[len] = p;
            len += 1;
        }
        Self {
            len: len.max(1) as u8,
            phones,
        }
    }

    /// Same underlying form (no similarity slack). Used by grammar comparison.
    pub fn same_form(self, other: Self) -> bool {
        self.len == other.len && self.phones[..self.len as usize] == other.phones[..other.len as usize]
    }

    /// Analytic two-syllable word used by the grammar layer. The form itself
    /// is unchanged; this is only the view the parser indexes (its first two
    /// phonemes). One-phone forms repeat their only phoneme.
    pub fn analytic_word(self) -> u16 {
        let first = self.phones[0] as u16;
        let second = if self.len > 1 {
            self.phones[1] as u16
        } else {
            first
        };
        (first << 4) | second
    }

    pub fn similarity(self, other: Self) -> u8 {
        let n = self.len.min(other.len) as usize;
        let same = (0..n)
            .filter(|&i| self.phones[i] == other.phones[i])
            .count();
        (same * 100 / n.max(1)) as u8
    }

    /// One-phoneme imitation error. Learners rarely copy a word exactly, and
    /// this is the substrate for dialect drift: the same underlying form can
    /// split into variants that then compete by prestige.
    pub fn mutated<R: Rng>(self, rng: &mut R) -> Self {
        let mut out = self;
        let i = rng.gen_range(0..out.len as usize);
        let mut p = rng.gen_range(0..PHONEMES.len()) as u8;
        if p == out.phones[i] {
            p = (p + 1) % PHONEMES.len() as u8;
        }
        out.phones[i] = p;
        out
    }
}

/// What a learner knows about the person it is copying. Transmission is not a
/// constant: attention to a close, prestigious, more-skilled model is faithful,
/// while a distracted learner copies noisily. `child` models the tendency of
/// young learners to over-regularize what they hear.
#[derive(Clone, Copy, Debug)]
pub struct SpeakerProfile {
    /// 0..1 social standing / success of the model.
    pub prestige: f32,
    /// Signed skill difference (model - learner); positive means the model is
    /// better at the domain being discussed.
    pub skill_gap: f32,
    /// 0..1 relationship quality / proximity / attention.
    pub closeness: f32,
    /// Young learners over-regularize and add noise.
    pub child: bool,
}

impl SpeakerProfile {
    pub const fn neutral() -> Self {
        Self {
            prestige: 0.3,
            skill_gap: 0.0,
            closeness: 0.5,
            child: false,
        }
    }

    /// How much of the utterance is actually attended to.
    pub fn attention(self) -> f32 {
        let base = self.closeness.clamp(0.0, 1.0) * (0.35 + 0.65 * self.prestige.clamp(0.0, 1.0));
        if self.child {
            base * 0.85
        } else {
            base
        }
        .clamp(0.0, 1.0)
    }

    /// Copy fidelity in 0..1. Relationship and prestige raise it; a large
    /// positive skill gap makes the learner imitate the model more carefully.
    pub fn fidelity(self) -> f32 {
        let gap = self.skill_gap.clamp(-1.0, 1.0).max(0.0);
        let f = 0.30
            + 0.34 * self.closeness.clamp(0.0, 1.0)
            + 0.20 * self.prestige.clamp(0.0, 1.0)
            + 0.16 * gap;
        let f = if self.child { f - 0.08 } else { f };
        f.clamp(0.10, 0.98)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextVec {
    pub v: [i16; CONTEXT_DIM],
}

impl ContextVec {
    pub const ZERO: Self = Self {
        v: [0; CONTEXT_DIM],
    };

    pub fn new(v: [i16; CONTEXT_DIM]) -> Self {
        Self { v }
    }

    /// Strongest axis and its signed value. Used by the inspector to describe
    /// what a creature was experiencing when it invented a sound.
    pub fn dominant_axis(self) -> (usize, i16) {
        let mut best = 0usize;
        let mut best_abs = 0i16;
        for (i, v) in self.v.iter().enumerate() {
            let a = v.saturating_abs();
            if a > best_abs {
                best_abs = a;
                best = i;
            }
        }
        (best, self.v[best])
    }

    pub fn summary(self) -> String {
        let (axis, value) = self.dominant_axis();
        if value.abs() < 120 {
            "neutral".to_string()
        } else {
            format!(
                "{} {}",
                CONTEXT_AXES[axis],
                if value > 0 { "high" } else { "low" }
            )
        }
    }

    /// Plain-language meaning for the inspector: what the speaker was living
    /// through when it used or invented this word. This is a translation aid
    /// only; the simulation never stores these strings.
    pub fn describe(self) -> String {
        let (axis, value) = self.dominant_axis();
        if value.abs() < 120 {
            return "everyday mood".to_string();
        }
        let high = value > 0;
        let text = match axis {
            0 => {
                if high { "restless energy" } else { "tired / low energy" }
            }
            1 => {
                if high { "full belly" } else { "hungry" }
            }
            2 => {
                if high { "predator nearby" } else { "feels safe" }
            }
            3 => {
                if high { "wants company" } else { "lonely" }
            }
            4 => {
                if high { "in danger" } else { "safe ground" }
            }
            5 => {
                if high { "kin nearby" } else { "alone" }
            }
            6 => {
                if high { "thinking about tools" } else { "no tools yet" }
            }
            7 => {
                if high { "sick" } else { "healthy" }
            }
            _ => "everyday mood",
        };
        text.to_string()
    }

    pub fn distance(self, other: Self) -> f32 {
        let sum: f32 = self
            .v
            .iter()
            .zip(other.v.iter())
            .map(|(a, b)| {
                let d = (*a as f32 - *b as f32) / 1000.0;
                d * d
            })
            .sum();
        sum.sqrt()
    }

    pub fn blend(self, other: Self, t: f32) -> Self {
        let mut v = [0i16; CONTEXT_DIM];
        for i in 0..CONTEXT_DIM {
            v[i] = (self.v[i] as f32 * (1.0 - t) + other.v[i] as f32 * t) as i16;
        }
        Self { v }
    }
}

#[derive(Clone, Debug)]
pub struct LexEntry {
    pub sound: SoundSeq,
    pub context: ContextVec,
    pub strength: f32,
    pub uses: u32,
    /// 0..1 evidence that this sound really refers to `context`. Raised only
    /// by grounded exposure (hearing the word while the referent is present)
    /// and lowered by contradiction or long silence.
    pub confidence: f32,
}

#[derive(Clone, Debug, Default)]
pub struct ProtoLexicon {
    pub entries: Vec<LexEntry>,
    pub invented: u64,
    pub learned: u64,
}

/// Precomputed nearest-knowledge result for one listener's grounding step.
///
/// The per-being loop used to scan a lexicon twice (sound similarity, then
/// distance). That scan is now hoisted into one batched pass per tick so an
/// optional GPU accelerator can evaluate every listener at once; the loop only
/// applies the resulting learning update.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GroundingHint {
    /// First entry whose sound is ≥80% similar, if any. When set, the listener
    /// already knows the form and no distance matching is needed.
    pub exact: Option<usize>,
    /// Nearest entry inside [`SAME_MEANING_RADIUS`], with its exact distance.
    pub same_meaning: Option<(usize, f32)>,
}

impl ProtoLexicon {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Forms strong enough that the creature can use them in production.
    /// This mirrors the strength gate in [`ProtoLexicon::say`], so a composed
    /// utterance can never contain a form the speaker does not hold.
    pub fn known_forms(&self) -> impl Iterator<Item = (usize, &LexEntry)> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.strength > 0.15)
    }

    /// Cultural transmission to a child: most of the parent's private sounds
    /// survive, but occasional phoneme drift keeps lineages from freezing.
    pub fn inherit<R: Rng>(&self, rng: &mut R) -> Self {
        let mut child = Self::new();
        for e in self.entries.iter().take(MAX_ENTRIES) {
            let mut sound = e.sound;
            if rng.gen_bool(0.10) {
                let i = rng.gen_range(0..sound.len as usize);
                sound.phones[i] = rng.gen_range(0..PHONEMES.len()) as u8;
            }
            child.entries.push(LexEntry {
                sound,
                context: e.context,
                strength: (e.strength * 0.80).max(0.20),
                uses: 0,
                confidence: (e.confidence * 0.65).max(0.05),
            });
        }
        child
    }

    /// Produce a sound for this internal context. If no learned sound fits,
    /// the creature invents one. This is the only source of new words.
    pub fn say<R: Rng>(&mut self, context: ContextVec, rng: &mut R) -> SoundSeq {
        let mut best: Option<(usize, f32)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            let d = e.context.distance(context);
            if e.strength > 0.15 && d < 0.55 {
                if best.map(|(_, bd)| d < bd).unwrap_or(true) {
                    best = Some((i, d));
                }
            }
        }
        if let Some((i, d)) = best {
            let fit = (1.0 - d / 0.55).clamp(0.0, 1.0);
            let e = &mut self.entries[i];
            e.uses = e.uses.saturating_add(1);
            e.strength = (e.strength + 0.012 * fit).min(1.0);
            // Speaking a word in the situation that evoked it is practice:
            // the meaning drifts toward what the speaker is actually living,
            // and confidence grows only while the fit is real.
            e.confidence = (e.confidence + 0.02 * fit * (1.0 - e.confidence)).min(1.0);
            e.context = e.context.blend(context, 0.04 * fit);
            return e.sound;
        }
        let sound = SoundSeq::random(rng);
        // A creature that cannot express itself is also not practising its
        // old forms: unused words lose a little grounding before the new coinage
        // is added. This is language loss, not a permanent hard-coded reset.
        self.decay_grounding(1.0);
        self.entries.push(LexEntry {
            sound,
            context,
            strength: 0.35,
            uses: 0,
            confidence: 0.30,
        });
        self.invented += 1;
        self.prune();
        sound
    }

    /// Hear a sound in a context. The listener either strengthens an existing
    /// association or learns a new one if the outcome was positive.
    pub fn hear(&mut self, sound: SoundSeq, context: ContextVec, reward: f32) {
        let mut found: Option<usize> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if e.sound.similarity(sound) >= 80 {
                found = Some(i);
                break;
            }
        }
        if let Some(i) = found {
            let e = &mut self.entries[i];
            if reward > 0.0 {
                e.context = e.context.blend(context, 0.12);
                e.strength = (e.strength + reward * 0.08).min(1.0);
            } else {
                e.strength = (e.strength - 0.02).max(0.0);
            }
            e.uses += 1;
        } else if reward > 0.0 {
            self.entries.push(LexEntry {
                sound,
                context,
                strength: (0.25 + reward * 0.1).min(0.8),
                uses: 1,
                confidence: (0.18 + reward * 0.10).min(0.75),
            });
            self.learned += 1;
            self.prune();
        }
    }

    /// Grounded, socially weighted learning. The listener infers meaning only
    /// from co-occurrence with the real situation vector, not from a table. The
    /// model's prestige, relationship, skill gap and age decide how faithfully
    /// the sound is copied, so variants drift and spread instead of freezing.
    ///
    /// Returns the attention weight actually applied (useful for tests and
    /// telemetry). A non-positive reward with no prior knowledge teaches
    /// nothing.
    pub fn hear_from<R: Rng>(
        &mut self,
        sound: SoundSeq,
        context: ContextVec,
        reward: f32,
        profile: SpeakerProfile,
        rng: &mut R,
    ) -> f32 {
        let hint = self.grounding_hint(sound, context);
        self.hear_from_prepared(sound, context, reward, profile, hint, rng)
    }

    /// The two lexicon scans [`hear_from`] needs, without any mutation. Used by
    /// the batched per-tick grounding pass and by `hear_from` itself.
    pub fn grounding_hint(&self, sound: SoundSeq, context: ContextVec) -> GroundingHint {
        let exact = self.exact_sound_index(sound);
        GroundingHint {
            exact,
            same_meaning: if exact.is_none() {
                self.same_meaning_index(context)
            } else {
                None
            },
        }
    }

    /// First stored form that is ≥80% similar to `sound`.
    pub fn exact_sound_index(&self, sound: SoundSeq) -> Option<usize> {
        self.entries
            .iter()
            .position(|e| e.sound.similarity(sound) >= 80)
    }

    /// Nearest stored context inside [`SAME_MEANING_RADIUS`]. Strict `<` keeps
    /// the lowest entry index on ties, matching the GPU kernel.
    pub fn same_meaning_index(&self, context: ContextVec) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            let d = e.context.distance(context);
            if d < SAME_MEANING_RADIUS && best.map(|(_, bd)| d < bd).unwrap_or(true) {
                best = Some((i, d));
            }
        }
        best
    }

    /// [`hear_from`] with the lexicon lookups already resolved. Results are
    /// identical; this only avoids rescanning entries when a batch pass has
    /// already done it.
    pub fn hear_from_prepared<R: Rng>(
        &mut self,
        sound: SoundSeq,
        context: ContextVec,
        reward: f32,
        profile: SpeakerProfile,
        hint: GroundingHint,
        rng: &mut R,
    ) -> f32 {
        let reward = reward.clamp(-0.5, 1.0);
        let attention = profile.attention();
        let fidelity = profile.fidelity();

        let exact = hint.exact;
        let same_meaning = hint.same_meaning;

        if let Some(i) = exact {
            if i >= self.entries.len() {
                return 0.0;
            }
            let e = &mut self.entries[i];
            e.uses = e.uses.saturating_add(1);
            if reward > 0.0 {
                let w = (0.04 + 0.16 * attention * (0.5 + reward * 0.5)).clamp(0.0, 0.26);
                e.context = e.context.blend(context, w);
                e.strength = (e.strength + reward * 0.06 * (0.4 + attention)).min(1.0);
                // Grounded evidence: only a positive, attended outcome raises
                // confidence, and it saturates instead of growing forever.
                e.confidence =
                    (e.confidence + reward * attention * (1.0 - e.confidence) * 0.30).min(1.0);
            } else {
                e.strength = (e.strength - 0.015).max(0.0);
                e.confidence = (e.confidence - 0.02 * (1.0 - attention * 0.5)).max(0.0);
            }
            return attention;
        }

        if reward <= 0.0 {
            return 0.0;
        }

        // Variant competition: the same meaning already has a different form.
        // A prestigious model can replace a learner's variant; a marginal
        // speaker cannot, so rare forms really are lost.
        if let Some((i, _)) = same_meaning {
            let incumbent = self.entries[i].confidence;
            // A well-grounded word is not replaced by a passing remark. The
            // challenger has to be attended to, and a child still yields more
            // readily than an adult who has used the old form for a long time.
            let pull = (0.12
                + 0.55 * profile.prestige.clamp(0.0, 1.0)
                + 0.28 * reward.max(0.0))
                * attention
                + if profile.child { 0.18 } else { 0.0 };
            let gate = incumbent * if profile.child { 0.45 } else { 0.70 };
            if pull > gate && rng.gen_bool(pull.clamp(0.05, 0.90) as f64) {
                let adopt = if rng.gen_bool(((1.0 - fidelity) * 0.45) as f64) {
                    sound.mutated(rng)
                } else {
                    sound
                };
                let e = &mut self.entries[i];
                e.sound = adopt;
                e.context = e.context.blend(context, 0.10);
                e.strength = (e.strength + 0.05).min(1.0);
                e.confidence = (e.confidence + 0.07 * attention).min(1.0);
                e.uses = e.uses.saturating_add(1);
            } else {
                let e = &mut self.entries[i];
                e.uses = e.uses.saturating_add(1);
                e.context = e.context.blend(context, 0.03 * attention);
                e.confidence = (e.confidence + 0.01 * attention * (1.0 - e.confidence)).min(1.0);
            }
            return attention;
        }

        // New word: imitation error is likelier when attention/fidelity is low.
        let learned = if rng.gen_bool(((1.0 - fidelity) * 0.45).clamp(0.0, 0.45) as f64) {
            sound.mutated(rng)
        } else {
            sound
        };
        self.entries.push(LexEntry {
            sound: learned,
            context,
            strength: (0.22 + reward * attention * 0.25).min(0.75),
            uses: 1,
            confidence: (0.10 + reward * attention * 0.30).min(0.75),
        });
        self.learned += 1;
        self.prune();
        attention
    }

    /// Confidence that `sound` refers to its stored context, as this creature
    /// understands it.
    pub fn confidence_for(&self, sound: SoundSeq) -> f32 {
        self.entries
            .iter()
            .filter(|e| e.sound.similarity(sound) >= 80)
            .map(|e| e.confidence)
            .fold(0.0, f32::max)
    }

    /// Long silence. Unused words lose grounding and are eventually forgotten;
    /// the creature can re-invent a form later, which is rediscovery rather
    /// than a permanent hard-coded loss.
    pub fn decay_grounding(&mut self, dt_days: f32) {
        let d = dt_days.clamp(0.0, 30.0);
        if d <= 0.0 {
            return;
        }
        let conf_keep = (1.0 - 0.010 * d).clamp(0.55, 1.0);
        let str_keep = (1.0 - 0.004 * d).clamp(0.75, 1.0);
        for e in &mut self.entries {
            e.confidence = (e.confidence * conf_keep).clamp(0.0, 1.0);
            e.strength = (e.strength * str_keep).clamp(0.0, 1.0);
        }
        self.entries
            .retain(|e| e.strength > 0.05 || e.confidence > 0.04);
        self.prune();
    }

    /// Approximate meaning for an observer, or None if the sound is unknown.
    pub fn nearest(&self, sound: SoundSeq) -> Option<ContextVec> {
        self.entries
            .iter()
            .filter(|e| e.sound.similarity(sound) >= 60)
            .max_by(|a, b| a.strength.total_cmp(&b.strength))
            .map(|e| e.context)
    }

    fn prune(&mut self) {
        // Insertion happens once per heard word; a full sort of the lexicon on
        // every overflow was the expensive part. Keeping the strongest
        // `MAX_ENTRIES` only needs the weakest row, so remove that (the last
        // minimum, matching the stable sort's tie-break) until the cap holds.
        while self.entries.len() > MAX_ENTRIES {
            let mut worst = 0usize;
            for (index, entry) in self.entries.iter().enumerate() {
                if entry.strength <= self.entries[worst].strength {
                    worst = index;
                }
            }
            self.entries.swap_remove(worst);
        }
    }
}

/// Batched per-tick grounding pass.
///
/// `sounds[i]`/`queries[i]` describe listener `i` (both `None` when the being
/// is not hearing anyone this tick). Every pending listener's private lexicon
/// is flattened into one contiguous entry array and matched in a single batch
/// through [`gpu::Accelerator`], which routes to the GPU only when the batch
/// clears [`gpu::GPU_MIN_BATCH_PAIRS`] and an adapter is enabled; otherwise the
/// identical CPU kernel runs.
///
/// The returned hints are exactly what [`ProtoLexicon::grounding_hint`] would
/// return. The winning distance is recomputed on the CPU and the radius gate is
/// re-applied, so a GPU rounding difference can never flip the
/// "same meaning" decision; only a near-tie between two entries can change
/// *which* entry wins, within [`gpu::PARITY_TOLERANCE`].
pub fn grounding_hints(
    lexicons: &[ProtoLexicon],
    sounds: &[Option<SoundSeq>],
    queries: &[Option<ContextVec>],
    accel: &mut gpu::Accelerator,
) -> Vec<GroundingHint> {
    let n = lexicons.len().min(sounds.len()).min(queries.len());
    let mut hints = vec![GroundingHint::default(); n];

    // Sound lookups are cheap but independent per listener; do them in
    // parallel, then keep the deterministic row order for the batch below.
    let exact_scan: Vec<(Option<usize>, bool)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (Some(sound), Some(_)) = (sounds[i], queries[i]) else {
                return (None, false);
            };
            let exact = lexicons[i].exact_sound_index(sound);
            let pending = exact.is_none() && !lexicons[i].entries.is_empty();
            (exact, pending)
        })
        .collect();
    let mut pending: Vec<usize> = Vec::new();
    for (i, (exact, wants)) in exact_scan.into_iter().enumerate() {
        hints[i].exact = exact;
        if wants {
            pending.push(i);
        }
    }
    if pending.is_empty() {
        return hints;
    }

    // Without an enabled accelerator, use the per-lexicon CPU scan directly:
    // zero flattening cost and bit-identical to `hear_from`.
    if !accel.is_enabled() {
        // Each listener scans only its own lexicon, so this independent work
        // parallelizes without changing the result or the RNG stream.
        let matches: Vec<Option<(usize, f32)>> = pending
            .par_iter()
            .map(|&i| lexicons[i].same_meaning_index(queries[i].unwrap()))
            .collect();
        for (&i, meaning) in pending.iter().zip(matches) {
            hints[i].same_meaning = meaning;
        }
        return hints;
    }

    let mut entries: Vec<[i16; CONTEXT_DIM]> = Vec::new();
    let mut starts: Vec<u32> = Vec::with_capacity(pending.len());
    let mut lens: Vec<u32> = Vec::with_capacity(pending.len());
    let mut batch_queries: Vec<[i16; CONTEXT_DIM]> = Vec::with_capacity(pending.len());
    for &i in &pending {
        starts.push(entries.len() as u32);
        lens.push(lexicons[i].entries.len() as u32);
        entries.extend(lexicons[i].entries.iter().map(|e| e.context.v));
        batch_queries.push(queries[i].unwrap().v);
    }

    let matches = accel.nearest_matches_ranged(&batch_queries, &entries, &starts, &lens);
    for (k, &i) in pending.iter().enumerate() {
        let Some(m) = matches.get(k) else { continue };
        let start = starts[k] as usize;
        let end = start.saturating_add(lens[k] as usize).min(entries.len());
        let idx = m.index as usize;
        if idx < start || idx >= end {
            continue;
        }
        let ctx = queries[i].unwrap();
        // Recompute exactly so the radius gate is decided in CPU precision.
        let dist = lexicons[i].entries[idx - start].context.distance(ctx);
        if dist < SAME_MEANING_RADIUS {
            hints[i].same_meaning = Some((idx - start, dist));
        } else if accel.last_route == gpu::BatchRoute::Gpu {
            // Borderline GPU result: redo this one query exactly on the CPU so
            // an approximate distance cannot suppress a real same-meaning hit.
            hints[i].same_meaning = lexicons[i].same_meaning_index(ctx);
        }
    }
    hints
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn creatures_invent_and_learn_open_sounds() {
        let mut rng = StdRng::seed_from_u64(5);
        let ctx = ContextVec::new([100, 0, -50, 20, 0, 0, 0, 0]);
        let mut speaker = ProtoLexicon::new();
        let mut listener = ProtoLexicon::new();
        let word = speaker.say(ctx, &mut rng);
        assert!(!word.text().is_empty());
        assert_eq!(listener.len(), 0);
        listener.hear(word, ctx, 1.0);
        assert_eq!(listener.len(), 1);
        assert!(listener.nearest(word).is_some());
    }

    #[test]
    fn written_sound_symbols_stay_inside_the_phoneme_inventory() {
        let seq = SoundSeq::from_word(0xAB);
        assert_eq!(seq.len, 2);
        assert!(seq.phones[0] < PHONEMES.len() as u8);
        assert!(seq.phones[1] < PHONEMES.len() as u8);
        assert!(!seq.text().is_empty());
    }

    #[test]
    fn two_creatures_converge_on_the_same_invented_sound() {
        let mut rng = StdRng::seed_from_u64(17);
        let ctx = ContextVec::new([420, 700, -600, 200, -800, 300, -150, -900]);
        let mut speaker = ProtoLexicon::new();
        let mut listener = ProtoLexicon::new();

        let invented = speaker.say(ctx, &mut rng);
        for _ in 0..8 {
            listener.hear(invented, ctx, 1.0);
        }

        let reply = listener.say(ctx, &mut rng);
        assert_eq!(
            reply.text(),
            invented.text(),
            "listener should reuse the grounded sound"
        );
        assert!(speaker.nearest(reply).is_some());
        assert!(listener.nearest(invented).is_some());
    }

    #[test]
    fn unknown_sound_has_no_human_translation() {
        let mut rng = StdRng::seed_from_u64(23);
        let mut lex = ProtoLexicon::new();
        let ctx = ContextVec::new([-900, -500, 800, 0, 0, 0, 0, 0]);
        let known = lex.say(ctx, &mut rng);
        assert!(lex.nearest(known).is_some());

        let mut unknown = known;
        // Make every phoneme different so the similarity gate cannot match.
        for p in unknown.phones.iter_mut().take(unknown.len as usize) {
            *p = (*p + 5) % PHONEMES.len() as u8;
        }
        assert!(lex.nearest(unknown).is_none());
    }

    #[test]
    fn invented_language_is_bounded() {
        let mut rng = StdRng::seed_from_u64(6);
        let mut lex = ProtoLexicon::new();
        for i in 0..500 {
            let ctx = ContextVec::new([i as i16 % 100, 0, 0, 0, 0, 0, 0, 0]);
            let _ = lex.say(ctx, &mut rng);
        }
        assert!(lex.len() <= MAX_ENTRIES);
        for i in 0..500 {
            let sound = SoundSeq::random(&mut rng);
            let ctx = ContextVec::new([0, i as i16 % 100, 0, 0, 0, 0, 0, 0]);
            lex.hear(sound, ctx, 0.8);
        }
        assert!(lex.len() <= MAX_ENTRIES);
    }

    fn grounded_profile() -> SpeakerProfile {
        SpeakerProfile {
            prestige: 0.85,
            skill_gap: 0.6,
            closeness: 0.9,
            child: false,
        }
    }

    #[test]
    fn context_describe_is_plain_language() {
        assert_eq!(
            ContextVec::new([0, -800, 0, 0, 0, 0, 0, 0]).describe(),
            "hungry"
        );
        assert_eq!(
            ContextVec::new([0, 900, 0, 0, 0, 0, 0, 0]).describe(),
            "full belly"
        );
        assert_eq!(
            ContextVec::new([0, 0, 0, 0, 0, 0, 0, 0]).describe(),
            "everyday mood"
        );
    }

    #[test]
    fn meaning_confidence_rises_with_grounded_exposure_and_fades_without_it() {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(31);
        let ctx = ContextVec::new([500, 700, -200, 100, 0, 300, 0, 0]);
        let mut lex = ProtoLexicon::new();
        let word = lex.say(ctx, &mut rng);
        let before = lex.confidence_for(word);

        for _ in 0..24 {
            lex.hear_from(word, ctx, 1.0, grounded_profile(), &mut rng);
        }
        let after = lex.confidence_for(word);
        assert!(
            after > before + 0.15,
            "grounded exposure must raise confidence: {before} -> {after}"
        );

        // Silence: no referent, no teaching, so the association fades.
        for _ in 0..6 {
            lex.decay_grounding(30.0);
        }
        let faded = lex.confidence_for(word);
        assert!(
            faded < after * 0.6,
            "confidence must decay without grounded exposure: {after} -> {faded}"
        );
        let _ = rng.gen_bool(1.0);
    }

    #[test]
    fn transmission_drifts_between_learners() {
        let mut rng = StdRng::seed_from_u64(77);
        let ctx = ContextVec::new([200, -300, 800, 0, 100, 0, 0, -400]);
        let mut speaker = ProtoLexicon::new();
        let word = speaker.say(ctx, &mut rng);
        // A distracted, low-status model gives learners a noisy copy.
        let profile = SpeakerProfile {
            prestige: 0.05,
            skill_gap: -0.2,
            closeness: 0.1,
            child: false,
        };
        let mut forms = std::collections::BTreeSet::new();
        for _ in 0..24 {
            let mut learner = ProtoLexicon::new();
            learner.hear_from(word, ctx, 1.0, profile, &mut rng);
            forms.insert(learner.entries[0].sound.text());
        }
        assert!(
            forms.len() > 1,
            "low-fidelity imitation should produce more than one variant"
        );
    }

    #[test]
    fn prestige_bias_spreads_a_successful_speakers_variant() {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(101);
        let ctx = ContextVec::new([750, 650, -500, 400, 0, 0, 0, 0]);
        let mut base = ProtoLexicon::new();
        let s1 = base.say(ctx, &mut rng);
        let mut s2 = s1;
        for p in s2.phones.iter_mut().take(s2.len as usize) {
            *p = (*p + 5) % PHONEMES.len() as u8;
        }

        let mut high = ProtoLexicon::new();
        let mut low = ProtoLexicon::new();
        high.hear_from(s2, ctx, 1.0, SpeakerProfile::neutral(), &mut rng);
        low.hear_from(s2, ctx, 1.0, SpeakerProfile::neutral(), &mut rng);

        let famous = SpeakerProfile {
            prestige: 0.95,
            skill_gap: 0.9,
            closeness: 0.95,
            child: false,
        };
        let marginal = SpeakerProfile {
            prestige: 0.02,
            skill_gap: 0.0,
            closeness: 0.10,
            child: false,
        };
        for _ in 0..12 {
            high.hear_from(s1, ctx, 1.0, famous, &mut rng);
            low.hear_from(s1, ctx, 1.0, marginal, &mut rng);
        }
        let high_switched = high.nearest(s1).is_some();
        let low_switched = low.nearest(s1).is_some();
        assert!(
            high_switched,
            "high-prestige speaker's variant should be adopted"
        );
        assert!(
            !low_switched,
            "a marginal speaker should not overturn an established variant"
        );
        let _ = rng.gen_bool(1.0);
    }

    #[test]
    fn fidelity_tracks_relationship_attention_and_skill_gap() {
        let close = SpeakerProfile {
            prestige: 0.8,
            skill_gap: 0.8,
            closeness: 0.9,
            child: false,
        };
        let distant = SpeakerProfile {
            prestige: 0.1,
            skill_gap: 0.0,
            closeness: 0.1,
            child: false,
        };
        assert!(close.fidelity() > distant.fidelity() + 0.25);
        assert!(close.attention() > distant.attention() + 0.25);
        // Young learners attend but copy less faithfully (over-regularization).
        let child = SpeakerProfile {
            child: true,
            ..close
        };
        assert!(child.fidelity() < close.fidelity());
    }

    #[test]
    fn grounded_lexicon_stays_bounded_over_long_runs() {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(9);
        let mut lex = ProtoLexicon::new();
        for i in 0..8000u32 {
            let a = ((i * 37) % 2000) as i16 - 1000;
            let b = ((i * 91) % 2000) as i16 - 1000;
            let ctx = ContextVec::new([a, b, 0, 0, 0, 0, 0, 0]);
            let sound = lex.say(ctx, &mut rng);
            let profile = SpeakerProfile {
                prestige: rng.gen_range(0.0..1.0),
                skill_gap: rng.gen_range(-1.0..1.0),
                closeness: rng.gen_range(0.0..1.0),
                child: false,
            };
            lex.hear_from(sound, ctx, 0.8, profile, &mut rng);
        }
        lex.decay_grounding(5.0);
        assert!(lex.len() <= MAX_ENTRIES);
        assert!(lex.entries.iter().all(|e| e.confidence.is_finite()));
    }
}
