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
}

impl Lexicon {
    pub fn new<R: Rng>(rng: &mut R) -> Self {
        let mut assoc = [0.0_f32; VOCAB_SIZE * NUM_MEANINGS];
        for v in &mut assoc {
            *v = rng.gen_range(0.02..0.18);
        }
        Self { assoc }
    }

    /// Strengthens word -> meaning link when speaker or listener gets grounded feedback.
    pub fn reinforce(&mut self, word: usize, ctx: CommContext, strength: f32) {
        let w = word.min(VOCAB_SIZE - 1);
        let base = w * NUM_MEANINGS;
        let c = ctx as usize;
        for m in 0..NUM_MEANINGS {
            if m == c {
                self.assoc[base + m] = (self.assoc[base + m] + strength).clamp(0.0, 1.0);
            } else {
                // Gentle lateral inhibition sharpens word meaning over time
                self.assoc[base + m] = (self.assoc[base + m] - strength * 0.25).clamp(0.0, 1.0);
            }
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
