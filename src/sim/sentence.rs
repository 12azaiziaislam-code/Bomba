//! Grammar-ordered multi-word utterances built from real known forms.
//!
//! A citizen can only use a word it already holds in its own proto-language
//! lexicon. This module chooses the semantic roles that are actually present
//! in the citizen's situation, maps each role to a real stored form, and orders
//! the words with the tribe's learned role order. Composition never calls
//! `say` and never invents a form: the same lexicon, grammar and situation
//! always produce the same bounded sequence.

use crate::sim::language::{RoleOrder, SemRole, TribeGrammar};
use crate::sim::proto_language::{ContextVec, LexEntry, ProtoLexicon, SoundSeq};

/// A short utterance is at most three words: actor, action and object/topic.
/// The grammar parser accepts up to `MAX_PHRASE_WORDS`; this producer stays
/// deliberately smaller so a sentence always describes a single situation.
pub const MAX_SENTENCE_WORDS: usize = 3;

/// Which roles the current situation can express. The speaker fills a role
/// only when the situation grounds it *and* the lexicon holds a form for it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SentenceSituation {
    pub agent: bool,
    pub action: bool,
    pub object: bool,
    pub place: bool,
}

impl SentenceSituation {
    /// Roles in priority order. At most `MAX_SENTENCE_WORDS` are requested, so
    /// a caller that turns every flag on still gets a bounded utterance.
    fn roles(self) -> Vec<SemRole> {
        let mut roles = Vec::with_capacity(MAX_SENTENCE_WORDS);
        if self.agent {
            roles.push(SemRole::Agent);
        }
        if self.object {
            roles.push(SemRole::Object);
        }
        if self.action {
            roles.push(SemRole::Action);
        }
        if self.place {
            roles.push(SemRole::Place);
        }
        roles.truncate(MAX_SENTENCE_WORDS);
        roles
    }
}

/// One word of a composed sentence: a grounded role, the real form used for
/// it, and the analytic word the grammar parser indexes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SentenceWord {
    pub role: SemRole,
    /// Analytic word used by the grammar layer; a view of `sound`, not a new
    /// form. `SoundSeq::from_word(word)` round-trips the first two phonemes.
    pub word: u16,
    /// Exact form held by the speaker's lexicon.
    pub sound: SoundSeq,
    /// Plain-language meaning of the stored form in the situation it names.
    pub gloss: String,
}

/// A spoken multi-word sentence plus the information the inspector needs.
#[derive(Clone, Debug, PartialEq)]
pub struct SpokenSentence {
    /// Surface order: already sorted by `order`.
    pub words: Vec<SentenceWord>,
    /// The speaker's learned role order at composition time.
    pub order: RoleOrder,
    /// Plain translation built from the role labels and form glosses.
    pub translation: String,
    /// Mean grounded confidence of the forms that were used.
    pub confidence: f32,
}

impl SpokenSentence {
    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Phonetic surface, one real stored form per word.
    pub fn sounds_text(&self) -> String {
        self.words
            .iter()
            .map(|w| w.sound.text())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Legacy written form of the analytic words. This is the same word index
    /// the grammar parser uses internally.
    pub fn words_text(&self) -> String {
        self.words
            .iter()
            .map(|w| crate::sim::social::word_text(w.word))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Role labels in surface order, for the inspector.
    pub fn roles_text(&self) -> String {
        self.words
            .iter()
            .map(|w| w.role.name())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Compose the roles in `situation` from forms the speaker already knows.
///
/// The returned sentence may contain fewer than two words when the lexicon
/// lacks a form for a requested role; callers should then keep the normal
/// single-word speech fallback instead of displaying a fragment.
pub fn compose_sentence(
    lexicon: &ProtoLexicon,
    grammar: &TribeGrammar,
    situation: SentenceSituation,
) -> SpokenSentence {
    let order = grammar.role_order();
    let mut words: Vec<SentenceWord> = Vec::with_capacity(MAX_SENTENCE_WORDS);
    let mut used_words: Vec<u16> = Vec::with_capacity(MAX_SENTENCE_WORDS);
    let mut used_sounds: Vec<SoundSeq> = Vec::with_capacity(MAX_SENTENCE_WORDS);
    let mut confidence_sum = 0.0f32;

    for role in situation.roles() {
        let Some(idx) = best_entry_index(lexicon, role, &used_words, &used_sounds) else {
            // No known form for this role: omit it rather than invent one.
            continue;
        };
        let entry = &lexicon.entries[idx];
        let word = entry.sound.analytic_word();
        used_words.push(word);
        used_sounds.push(entry.sound);
        confidence_sum += entry.confidence;
        words.push(SentenceWord {
            role,
            word,
            sound: entry.sound,
            gloss: entry.context.describe(),
        });
    }

    // Surface order is the tribe's learned argument order, not enum order.
    words.sort_by_key(|w| order.position(w.role));

    let translation = words
        .iter()
        .map(|w| format!("{}: {}", w.role.name(), w.gloss))
        .collect::<Vec<_>>()
        .join(" \u{00b7} ");

    let confidence = if words.is_empty() {
        0.0
    } else {
        (confidence_sum / words.len() as f32).clamp(0.0, 1.0)
    };

    SpokenSentence {
        words,
        order,
        translation,
        confidence,
    }
}

/// Strongest known form whose grounded situation names `role`. Ties are
/// broken by the lower lexicon index, so composition is deterministic.
fn best_entry_index(
    lexicon: &ProtoLexicon,
    role: SemRole,
    used_words: &[u16],
    used_sounds: &[SoundSeq],
) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (idx, entry) in lexicon.known_forms() {
        if form_role(entry.context) != Some(role) {
            continue;
        }
        let word = entry.sound.analytic_word();
        if used_words.contains(&word) {
            continue;
        }
        if used_sounds.iter().any(|s| s.same_form(entry.sound)) {
            continue;
        }
        let score = form_score(entry);
        if best.map(|(_, b)| score > b + 1e-6).unwrap_or(true) {
            best = Some((idx, score));
        }
    }
    best.map(|(idx, _)| idx)
}

/// Production score for a known form. Strength and grounded confidence decide;
/// real use is only a small tie-breaker.
fn form_score(entry: &LexEntry) -> f32 {
    let uses = (entry.uses as f32 / 24.0).clamp(0.0, 1.0);
    (entry.strength * 0.55 + entry.confidence * 0.35 + uses * 0.10).clamp(0.0, 1.0)
}

/// Grounded role of a stored form, read from the strongest axis of the
/// situation it was coined in. This is not a word-class table: every axis is
/// part of the real 8-axis context a speaker sampled before inventing or
/// reusing the form.
fn form_role(context: ContextVec) -> Option<SemRole> {
    let (axis, value) = context.dominant_axis();
    if value.abs() < 120 {
        return None;
    }
    let role = match axis {
        // Energy / tiredness is a state-predicate.
        0 => SemRole::Action,
        // Food present is a thing; hunger is a state.
        1 if value > 0 => SemRole::Object,
        1 => SemRole::Action,
        // Predator or sickness is an event. Safe ground names a place.
        2 if value > 0 => SemRole::Action,
        2 | 4 if value < 0 => SemRole::Place,
        // Social need is a state; it does not name an actor.
        3 => SemRole::Action,
        4 => SemRole::Action,
        // Kin nearby names an actor; being alone is a state.
        5 if value > 0 => SemRole::Agent,
        5 => SemRole::Action,
        // Tools are things.
        6 if value > 0 => SemRole::Object,
        7 if value > 0 => SemRole::Action,
        _ => return None,
    };
    Some(role)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::language::MAX_PHRASE_WORDS;
    use crate::sim::proto_language::CONTEXT_DIM;
    use crate::sim::social::{TribeLanguage, NUM_TERMS};

    fn lang() -> TribeLanguage {
        TribeLanguage {
            words: [0x70; NUM_TERMS],
            changes: 0,
            speakers: 0,
            understood: 0,
        }
    }

    fn form(phones: &[u8], axis: usize, value: i16, strength: f32) -> LexEntry {
        let mut context = [0i16; CONTEXT_DIM];
        context[axis] = value;
        LexEntry {
            sound: SoundSeq::from_phones(phones).expect("test form"),
            context: ContextVec::new(context),
            strength,
            uses: 4,
            confidence: 0.70,
        }
    }

    /// One known form per role. Each context is grounded in a real axis:
    /// kin nearby (agent), predator nearby (action), food present (object),
    /// safe ground (place).
    fn lexicon() -> ProtoLexicon {
        let mut lex = ProtoLexicon::new();
        lex.entries.push(form(&[5, 0], 5, 900, 0.90));
        lex.entries.push(form(&[6, 0], 2, 900, 0.80));
        lex.entries.push(form(&[7, 0], 1, 900, 0.85));
        lex.entries.push(form(&[8, 0], 4, -900, 0.50));
        lex
    }

    fn all_roles() -> SentenceSituation {
        SentenceSituation {
            agent: true,
            action: true,
            object: true,
            place: false,
        }
    }

    fn trained_grammar(words: &[u16], roles: &[SemRole]) -> TribeGrammar {
        let mut g = TribeGrammar::bootstrap(7, &lang());
        for _ in 0..16 {
            g.observe_roles(words, roles, 2.0);
        }
        g
    }

    /// A three-word sequence only records two adjacent role pairs. Add the
    /// missing pair so the learned order is a total order, not a tie that the
    /// deterministic role index has to break.
    fn trained_grammar_with_pair(
        words: &[u16],
        roles: &[SemRole],
        pair: &[u16],
        pair_roles: &[SemRole],
    ) -> TribeGrammar {
        let mut g = trained_grammar(words, roles);
        for _ in 0..16 {
            g.observe_roles(pair, pair_roles, 2.0);
        }
        g
    }

    fn role_words(lex: &ProtoLexicon) -> (u16, u16, u16) {
        (
            lex.entries[0].sound.analytic_word(),
            lex.entries[1].sound.analytic_word(),
            lex.entries[2].sound.analytic_word(),
        )
    }

    #[test]
    fn sentence_order_follows_the_learned_role_order() {
        let lex = lexicon();
        let (agent, action, object) = role_words(&lex);

        let predicate_first = trained_grammar_with_pair(
            &[action, agent, object],
            &[SemRole::Action, SemRole::Agent, SemRole::Object],
            &[action, object],
            &[SemRole::Action, SemRole::Object],
        );
        let agent_first = trained_grammar_with_pair(
            &[agent, object, action],
            &[SemRole::Agent, SemRole::Object, SemRole::Action],
            &[agent, action],
            &[SemRole::Agent, SemRole::Action],
        );

        let a = compose_sentence(&lex, &predicate_first, all_roles());
        let b = compose_sentence(&lex, &agent_first, all_roles());

        assert_eq!(a.roles_text(), "action agent object");
        assert_eq!(b.roles_text(), "agent object action");
        assert_eq!(a.order, predicate_first.role_order());
        assert_eq!(b.order, agent_first.role_order());
        assert_eq!(a.len(), 3);
        assert_eq!(b.len(), 3);
        assert_ne!(a.roles_text(), b.roles_text());
    }

    #[test]
    fn sentence_translation_matches_roles_and_forms() {
        let lex = lexicon();
        let (agent, action, object) = role_words(&lex);
        let grammar = trained_grammar_with_pair(
            &[action, agent, object],
            &[SemRole::Action, SemRole::Agent, SemRole::Object],
            &[action, object],
            &[SemRole::Action, SemRole::Object],
        );
        let sentence = compose_sentence(&lex, &grammar, all_roles());

        assert_eq!(sentence.roles_text(), "action agent object");
        assert_eq!(
            sentence.translation,
            "action: predator nearby \u{00b7} agent: kin nearby \u{00b7} object: full belly"
        );
        for word in &sentence.words {
            assert!(sentence.translation.contains(word.role.name()));
            assert!(sentence.translation.contains(&word.gloss));
            assert!(!word.gloss.is_empty());
        }
    }

    #[test]
    fn sentence_never_uses_a_form_outside_the_lexicon() {
        let lex = lexicon();
        let (agent, action, object) = role_words(&lex);
        let grammar = trained_grammar(
            &[action, agent, object],
            &[SemRole::Action, SemRole::Agent, SemRole::Object],
        );
        let sentence = compose_sentence(&lex, &grammar, all_roles());

        assert_eq!(sentence.len(), 3);
        for word in &sentence.words {
            assert!(
                lex.entries.iter().any(|e| e.sound.same_form(word.sound)),
                "every spoken form must already exist in the speaker's lexicon"
            );
            assert_eq!(word.word, word.sound.analytic_word());
        }
        // No role is spoken twice and no sound is reused.
        let mut sounds: Vec<SoundSeq> = Vec::new();
        for word in &sentence.words {
            assert!(!sounds.iter().any(|s| s.same_form(word.sound)));
            sounds.push(word.sound);
        }
    }

    #[test]
    fn sentence_composition_is_deterministic_and_bounded() {
        let lex = lexicon();
        let (agent, action, object) = role_words(&lex);
        let grammar = trained_grammar(
            &[agent, object, action],
            &[SemRole::Agent, SemRole::Object, SemRole::Action],
        );

        let first = compose_sentence(&lex, &grammar, all_roles());
        let second = compose_sentence(&lex, &grammar, all_roles());
        assert_eq!(first, second);
        assert!(first.len() <= MAX_SENTENCE_WORDS);
        assert!(first.len() <= MAX_PHRASE_WORDS);
        assert!(first.translation.len() < 256);

        // Asking for every role still cannot exceed the sentence bound.
        let wide = SentenceSituation {
            agent: true,
            action: true,
            object: true,
            place: true,
        };
        let bounded = compose_sentence(&lex, &grammar, wide);
        assert!(bounded.len() <= MAX_SENTENCE_WORDS);
        assert!(!bounded.words.iter().any(|w| w.role == SemRole::Place));
    }

    #[test]
    fn sentence_omits_a_role_without_a_known_word() {
        let lex = lexicon();
        let mut sparse = ProtoLexicon::new();
        sparse.entries.push(lex.entries[0].clone());
        let (agent, action, object) = role_words(&lex);
        let grammar = trained_grammar(
            &[action, agent, object],
            &[SemRole::Action, SemRole::Agent, SemRole::Object],
        );

        let sentence = compose_sentence(&sparse, &grammar, all_roles());
        assert_eq!(sentence.len(), 1);
        assert_eq!(sentence.words[0].role, SemRole::Agent);
        assert!(
            sentence.len() < 2,
            "callers keep the single-word fallback for a fragment"
        );
    }

    #[test]
    fn sentence_listeners_parse_it_and_only_grounded_sequences_teach() {
        let lex = lexicon();
        let (agent, action, object) = role_words(&lex);
        let mut grammar = trained_grammar(
            &[action, agent, object],
            &[SemRole::Action, SemRole::Agent, SemRole::Object],
        );
        let sentence = compose_sentence(&lex, &grammar, all_roles());
        let heard: Vec<u16> = sentence.words.iter().map(|w| w.word).collect();
        let expected: Vec<SemRole> = sentence.words.iter().map(|w| w.role).collect();

        let evidence_before: f32 = grammar.roles.iter().flatten().sum();
        let cold = grammar.comprehend(&heard, &expected, 0.0, 0.9, false);
        let evidence_cold: f32 = grammar.roles.iter().flatten().sum();
        assert!(
            (evidence_cold - evidence_before).abs() < 1e-5,
            "an ungrounded sequence must not strengthen role forms"
        );
        assert!(cold.confidence > 0.0);

        let warm = grammar.comprehend(&heard, &expected, 1.0, 0.9, false);
        let evidence_warm: f32 = grammar.roles.iter().flatten().sum();
        assert!(
            evidence_warm > evidence_cold,
            "a grounded sequence must strengthen role forms"
        );
        assert!(warm.accuracy >= 0.99);

        let parsed: Vec<Option<SemRole>> = warm.roles[..expected.len()].to_vec();
        let wanted: Vec<Option<SemRole>> = expected.iter().copied().map(Some).collect();
        assert_eq!(parsed, wanted, "listener recovers the speaker's roles");
    }
}
