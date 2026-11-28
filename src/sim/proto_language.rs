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

#[derive(Clone, Copy, Debug)]
pub struct ContextVec {
    pub v: [i16; CONTEXT_DIM],
}

impl ContextVec {
    pub fn new(v: [i16; CONTEXT_DIM]) -> Self {
        Self { v }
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
    fn invented_language_is_bounded() {
        let mut rng = StdRng::seed_from_u64(6);
        let mut lex = ProtoLexicon::new();
        for i in 0..500 {
            let ctx = ContextVec::new([i as i16 % 100, 0, 0, 0, 0, 0, 0, 0]);
            let _ = lex.say(ctx, &mut rng);
        }
        assert!(lex.len() <= MAX_ENTRIES);
    }
}
