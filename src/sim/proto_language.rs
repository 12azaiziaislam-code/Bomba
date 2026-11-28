//! Open-ended proto-language substrate.
//!
//! There are no words and no meanings here. The engine supplies a phoneme
//! inventory and a context vector; creatures invent sound sequences and bind
//! them to their own private contexts. The old Concept/SpeechAct layer is a
//! UI translation aid only and is deliberately not used by this module.

use rand::Rng;

pub const MAX_SEQ: usize = 6;
pub const PHONEMES: [&str; 12] = ["a", "e", "i", "o", "u", "k", "t", "m", "n", "s", "r", "l"];
pub const CONTEXT_DIM: usize = 8;
pub const MAX_ENTRIES: usize = 96;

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

    pub fn similarity(self, other: Self) -> u8 {
        let n = self.len.min(other.len) as usize;
        let same = (0..n)
            .filter(|&i| self.phones[i] == other.phones[i])
            .count();
        (same * 100 / n.max(1)) as u8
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
}

#[derive(Clone, Debug, Default)]
pub struct ProtoLexicon {
    pub entries: Vec<LexEntry>,
    pub invented: u64,
    pub learned: u64,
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
        if let Some((i, _)) = best {
            self.entries[i].uses += 1;
            self.entries[i].strength = (self.entries[i].strength + 0.01).min(1.0);
            return self.entries[i].sound;
        }
        let sound = SoundSeq::random(rng);
        self.entries.push(LexEntry {
            sound,
            context,
            strength: 0.35,
            uses: 0,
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
            });
            self.learned += 1;
            self.prune();
        }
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
        if self.entries.len() <= MAX_ENTRIES {
            return;
        }
        self.entries
            .sort_by(|a, b| b.strength.total_cmp(&a.strength));
        self.entries.truncate(MAX_ENTRIES);
    }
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
}
