use crate::sim::language::SYLLABLES;
use rand::Rng;

pub use crate::sim::society::SocialClass;

/// Social standing changes who is heard. A noble or scholar can command a
/// diplomatic exchange that a labourer would not. This is used as a real
/// speaker-score weight by `civilization::process_social`.
pub fn social_standing_weight(class: SocialClass) -> f32 {
    class.social_influence()
}

pub const NUM_CONCEPTS: usize = 12;
pub const NUM_ACTS: usize = 12;
pub const NUM_TERMS: usize = NUM_CONCEPTS + NUM_ACTS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Concept {
    Food,
    Water,
    Danger,
    Kin,
    Home,
    Land,
    Tools,
    Knowledge,
    Wealth,
    Peace,
    War,
    Death,
}

impl Concept {
    pub const ALL: [Concept; NUM_CONCEPTS] = [
        Concept::Food,
        Concept::Water,
        Concept::Danger,
        Concept::Kin,
        Concept::Home,
        Concept::Land,
        Concept::Tools,
        Concept::Knowledge,
        Concept::Wealth,
        Concept::Peace,
        Concept::War,
        Concept::Death,
    ];

    pub fn from_index(i: usize) -> Self {
        Self::ALL[i.min(NUM_CONCEPTS - 1)]
    }

    pub fn name(self) -> &'static str {
        match self {
            Concept::Food => "food",
            Concept::Water => "water",
            Concept::Danger => "danger",
            Concept::Kin => "kin",
            Concept::Home => "home",
            Concept::Land => "land",
            Concept::Tools => "tools",
            Concept::Knowledge => "knowledge",
            Concept::Wealth => "wealth",
            Concept::Peace => "peace",
            Concept::War => "war",
            Concept::Death => "death",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeechAct {
    Inform,
    Ask,
    Offer,
    Accept,
    Reject,
    Threaten,
    DeclareWar,
    ProposePeace,
    Gift,
    Teach,
    Discuss,
    Will,
}

impl SpeechAct {
    pub const ALL: [SpeechAct; NUM_ACTS] = [
        SpeechAct::Inform,
        SpeechAct::Ask,
        SpeechAct::Offer,
        SpeechAct::Accept,
        SpeechAct::Reject,
        SpeechAct::Threaten,
        SpeechAct::DeclareWar,
        SpeechAct::ProposePeace,
        SpeechAct::Gift,
        SpeechAct::Teach,
        SpeechAct::Discuss,
        SpeechAct::Will,
    ];

    pub fn from_index(i: usize) -> Self {
        Self::ALL[i.min(NUM_ACTS - 1)]
    }

    pub fn name(self) -> &'static str {
        match self {
            SpeechAct::Inform => "inform",
            SpeechAct::Ask => "ask",
            SpeechAct::Offer => "offer",
            SpeechAct::Accept => "accept",
            SpeechAct::Reject => "reject",
            SpeechAct::Threaten => "threaten",
            SpeechAct::DeclareWar => "declare war",
            SpeechAct::ProposePeace => "propose peace",
            SpeechAct::Gift => "gift",
            SpeechAct::Teach => "teach",
            SpeechAct::Discuss => "discuss",
            SpeechAct::Will => "will",
        }
    }
}

#[inline]
pub fn concept_term(c: Concept) -> usize {
    c as usize
}

#[inline]
pub fn act_term(a: SpeechAct) -> usize {
    NUM_CONCEPTS + a as usize
}

/// A tribe-wide conventional vocabulary. Words are two syllables from the
/// existing phoneme inventory, so they are real pronounceable forms rather
/// than opaque enum labels.
#[derive(Clone, Debug)]
pub struct TribeLanguage {
    pub words: [u16; NUM_TERMS],
    pub changes: u32,
    pub speakers: u64,
    pub understood: u64,
}

impl TribeLanguage {
    pub fn new<R: Rng>(rng: &mut R) -> Self {
        let base = rng.gen_range(0..256) as u16;
        let mut words = [0u16; NUM_TERMS];
        for (i, w) in words.iter_mut().enumerate() {
            // 11 is coprime with 256, so the first 24 terms are unique.
            *w = (base + i as u16 * 11) & 0xff;
        }
        Self {
            words,
            changes: 0,
            speakers: 0,
            understood: 0,
        }
    }

    #[inline]
    pub fn term_word(&self, term: usize) -> u16 {
        self.words[term.min(NUM_TERMS - 1)]
    }

    pub fn surface(&self, term: usize) -> String {
        word_text(self.term_word(term))
    }

    #[inline]
    pub fn understand(&mut self, _comprehension: f32) {
        self.understood += 1;
    }

    /// Fraction of terms that mean the same thing in both tribes.
    pub fn comprehension(&self, other: &Self) -> f32 {
        let shared = self
            .words
            .iter()
            .zip(other.words.iter())
            .filter(|(a, b)| a == b)
            .count();
        shared as f32 / NUM_TERMS as f32
    }

    /// Hear a neighbour and adopt some of its conventions. This is how a
    /// dialect spreads through contact instead of being hard-coded.
    pub fn learn_from<R: Rng>(&mut self, other: &Self, attempts: usize, rng: &mut R) -> usize {
        let mut learned = 0;
        for _ in 0..attempts {
            let term = rng.gen_range(0..NUM_TERMS);
            if self.words[term] != other.words[term] {
                self.words[term] = other.words[term];
                self.changes += 1;
                learned += 1;
            }
        }
        learned
    }

    /// Small pronunciation drift keeps languages alive instead of frozen.
    pub fn drift<R: Rng>(&mut self, rng: &mut R) {
        let term = rng.gen_range(0..NUM_TERMS);
        let old = self.words[term];
        let next = (old as u16 + rng.gen_range(1..255)) & 0xff;
        if next != old {
            self.words[term] = next;
            self.changes += 1;
        }
    }
}

pub fn word_text(word: u16) -> String {
    let a = SYLLABLES[((word >> 4) & 0x0f) as usize];
    let b = SYLLABLES[(word & 0x0f) as usize];
    format!("{}{}", a, b)
}

/// How readily customs (and therefore beliefs) can pass from one tribe to
/// another. Shared words make a practice intelligible, trust makes it
/// acceptable, and an active war closes the channel completely. Trade pacts
/// are stronger contact than a shared border. This is deliberately a pure
/// function so the culture layer can use the same rule everywhere.
pub fn cultural_pressure(
    comprehension: f32,
    trust: f32,
    trade_pact: bool,
    at_war: bool,
) -> f32 {
    if at_war {
        return 0.0;
    }
    let contact = if trade_pact { 1.0 } else { 0.45 };
    ((comprehension.clamp(0.0, 1.0) * 0.55 + trust.clamp(0.0, 1.0) * 0.45) * contact)
        .clamp(0.0, 1.0)
}

#[derive(Clone, Copy, Debug)]
pub struct Utterance {
    pub speaker_tribe: u32,
    pub target_tribe: u32,
    pub act: SpeechAct,
    pub topic: Concept,
    pub object: Concept,
    pub value: i16,
    pub comprehension: f32,
    pub words: [u16; 3],
}

impl Utterance {
    pub fn meaning_text(&self) -> String {
        format!(
            "{} [{} -> {}]{}",
            self.act.name(),
            self.topic.name(),
            self.object.name(),
            if self.value != 0 {
                format!(" {}", self.value)
            } else {
                String::new()
            }
        )
    }

    pub fn surface_text(&self) -> String {
        let mut s = String::new();
        for (i, w) in self.words.iter().enumerate() {
            if *w == u16::MAX {
                continue;
            }
            if i > 0 {
                s.push(' ');
            }
            s.push_str(&word_text(*w));
        }
        s
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TribeRelation {
    pub a: u32,
    pub b: u32,
    pub trust: f32,
    pub at_war: bool,
    pub truce_days: f32,
    pub trade_pact: bool,
    pub wars: u32,
    pub last_raid_day: f64,
}

impl TribeRelation {
    pub fn new(a: u32, b: u32) -> Self {
        Self {
            a,
            b,
            trust: 0.35,
            at_war: false,
            truce_days: 0.0,
            trade_pact: false,
            wars: 0,
            last_raid_day: -999.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SocialStats {
    pub utterances: u64,
    pub understood: u64,
    pub wars: u64,
    pub peaces: u64,
    pub gifts: u64,
    pub wills: u64,
    pub teachings: u64,
    pub raids: u64,
    pub negotiations: u64,
    pub shared_terms: f32,
    /// People who changed settlement because of real push-pull.
    pub migrations: u64,
    /// Crimes recorded by the society layer.
    pub crimes: u64,
    /// Cases a court actually resolved.
    pub convictions: u64,
    /// Rank changes, upward and downward.
    pub promotions: u64,
    pub demotions: u64,
    /// Total rent transferred between households.
    pub rent_moved: f32,
}

pub const NUM_POLICY_FEATURES: usize = 9;

/// A learned social action policy. There is no personality match statement:
/// the being samples an act from its own weights and updates those weights
/// from whether the act was accepted. Personality enters only as a feature
/// and as a mutation source, never as a hard-coded rule.
#[derive(Clone, Debug)]
pub struct SocialPolicy {
    pub weights: [[f32; NUM_ACTS]; NUM_POLICY_FEATURES],
    pub learning_rate: f32,
}

impl SocialPolicy {
    pub fn new<R: Rng>(rng: &mut R) -> Self {
        let mut weights = [[0.0_f32; NUM_ACTS]; NUM_POLICY_FEATURES];
        for row in &mut weights {
            for w in row {
                *w = rng.gen_range(-0.15..0.15);
            }
        }
        Self {
            weights,
            learning_rate: rng.gen_range(0.02..0.08),
        }
    }

    pub fn choose<R: Rng>(&self, features: &[f32; NUM_POLICY_FEATURES], rng: &mut R) -> usize {
        if rng.gen_bool(0.08) {
            return rng.gen_range(0..NUM_ACTS);
        }
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for act in 0..NUM_ACTS {
            let mut score = 0.0;
            for f in 0..NUM_POLICY_FEATURES {
                score += features[f] * self.weights[f][act];
            }
            if score > best_score {
                best_score = score;
                best = act;
            }
        }
        best
    }

    pub fn reinforce(&mut self, features: &[f32; NUM_POLICY_FEATURES], act: usize, reward: f32) {
        if reward.abs() < 1e-4 {
            return;
        }
        for f in 0..NUM_POLICY_FEATURES {
            self.weights[f][act] =
                (self.weights[f][act] + self.learning_rate * reward * features[f]).clamp(-4.0, 4.0);
        }
    }

    pub fn mutated<R: Rng>(&self, rng: &mut R) -> Self {
        let mut child = self.clone();
        for row in &mut child.weights {
            for w in row {
                if rng.gen_bool(0.12) {
                    *w = (*w + rng.gen_range(-0.08..0.08)).clamp(-4.0, 4.0);
                }
            }
        }
        child
    }
}

#[cfg(test)]
mod tests {
    use super::cultural_pressure;

    #[test]
    fn cultural_pressure_needs_comprehension_trust_and_peace() {
        let low = cultural_pressure(0.0, 0.0, false, false);
        let shared = cultural_pressure(0.9, 0.8, true, false);
        let war = cultural_pressure(1.0, 1.0, true, true);
        assert!(low < 0.05);
        assert!(shared > 0.7);
        assert_eq!(war, 0.0, "war closes cultural contact");
    }
}
