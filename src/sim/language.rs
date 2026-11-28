use rand::Rng;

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
}

/// Global scientific tracker recording emergent vocabulary & consensus across the planet.
pub struct LanguageTracker {
    /// Rolling decayed co-occurrence counts [word][context]
    pub counts: [[f64; NUM_MEANINGS]; VOCAB_SIZE],
    pub total_utterances: u64,
    pub consensus_score: f32,
    pub established_words: usize,
}

impl LanguageTracker {
    pub fn new() -> Self {
        Self {
            counts: [[0.0; NUM_MEANINGS]; VOCAB_SIZE],
            total_utterances: 0,
            consensus_score: 0.0,
            established_words: 0,
        }
    }

    pub fn record(&mut self, word: usize, ctx: CommContext) {
        let w = word.min(VOCAB_SIZE - 1);
        self.counts[w][ctx as usize] += 1.0;
        self.total_utterances += 1;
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

            entries.push(WordEntryStats {
                syllable: SYLLABLES[w],
                total_uses: sum.round() as u64,
                dominant: CommContext::from_index(best_m),
                purity,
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
}
