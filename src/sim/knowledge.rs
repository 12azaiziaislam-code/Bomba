//! Physical knowledge: books, libraries, scholars and the fragility of
//! writing.
//!
//! A book is not a boolean tech flag. It is an object written by a named
//! scholar in the tribe's invented sound language, stored on a shelf inside a
//! real Academy or Lab building. Its words are a snapshot of the language at
//! the moment of writing, so language drift makes old books opaque. Scholars
//! must copy, decipher or translate them before the knowledge can be used
//! again. Fire, raids and simple decay destroy the physical copies; when the
//! last copy is gone and no living citizen remembers the discovery, the
//! tribe's era can fall.
use crate::sim::brain::Discovery;
use crate::sim::civilization::{Building, BuildingKind};
use crate::sim::language::{EventPhrase, Morphology, TribeGrammar, WordOrder};
use crate::sim::proto_language::SoundSeq;
use crate::sim::social::{
    act_term, concept_term, word_text, Concept, SpeechAct, TribeLanguage, NUM_TERMS,
};
use rand::Rng;

/// The grammar of the edition at the moment of writing. A book is not only
/// words: its word order and its affixes are frozen too, so a later reader
/// whose community reanalyzed the language has to decipher the syntax as well.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrammarStamp {
    pub order: WordOrder,
    pub morphology: Morphology,
    pub confidence: f32,
}

impl GrammarStamp {
    pub fn from_grammar(grammar: &TribeGrammar) -> Self {
        Self {
            order: grammar.word_order(),
            morphology: grammar.morphology,
            confidence: grammar.confidence(),
        }
    }

    /// 0..1 agreement with a reader's current grammar.
    pub fn match_score(&self, reader: &TribeGrammar) -> f32 {
        let order = if self.order == reader.word_order() {
            1.0
        } else {
            0.0
        };
        let morph = self.morphology.match_score(&reader.morphology);
        (0.55 * order + 0.45 * morph).clamp(0.0, 1.0)
    }
}

/// Bookshelves an Academy can hold (counted in physical volumes).
pub const ACADEMY_SHELVES: usize = 28;
/// Bookshelves a Lab can hold. Labs are smaller but more specialized.
pub const LAB_SHELVES: usize = 18;
/// Below this condition a volume is too damaged to be consulted.
pub const MIN_LEGIBLE_CONDITION: f32 = 0.16;
/// How close a scholar must be to a library to read or write there.
pub const LIBRARY_WORK_RADIUS: f32 = 13.0;
/// Oral tradition can preserve these basics without any physical book.
/// Everything above Writing needs a library copy to survive a generation.
pub const ORAL_TRADITION_MASK: u16 = (Discovery::Fire as u16)
    | (Discovery::FlintTools as u16)
    | (Discovery::ShelterCraft as u16)
    | (Discovery::Agriculture as u16)
    | (Discovery::Herbalism as u16)
    | (Discovery::Masonry as u16)
    | (Discovery::Writing as u16);

/// One physical volume. `copies` counts identical volumes on the shelves;
/// every copy shares the same edition, language snapshot and condition.
#[derive(Clone, Debug)]
pub struct Book {
    pub id: u32,
    pub tribe_id: u32,
    pub author_id: u64,
    pub author_name: String,
    pub topic: Concept,
    /// A single `Discovery` bit, or 0 for a general treatise.
    pub discovery: u16,
    pub quality: f32,
    pub condition: f32,
    pub copies: u16,
    pub written_day: f64,
    /// Invented-language surface words (social vocabulary ids).
    pub words: Vec<u16>,
    /// Language snapshot used when the edition was written.
    pub language: TribeLanguage,
    /// Phonetic sound-symbol sequence shown to the observer.
    pub script: Vec<SoundSeq>,
    /// 0..1 progress of a scholar deciphering this edition.
    pub decipher: f32,
    /// True once a translation into a newer dialect was completed in place.
    pub translated: bool,
    /// If this physical volume was taken by a spy, the tribe it was taken
    /// from. The language snapshot is intentionally preserved, so a stolen
    /// book is still foreign and must be deciphered by its new owner.
    pub stolen_from: Option<u32>,
    /// 0..1 chance the edition's technical claim is wrong. Low-quality scribes
    /// and careless copying introduce errors; they are not serialized, so a
    /// loaded world conservatively re-derives them from edition quality.
    pub errors: f32,
    /// 0..1 observational corroboration accumulated by readers who checked
    /// the claim against the world. Enough evidence cancels the errors.
    pub verified: f32,
    /// The edition's words in the writer's grammatical order. This is the
    /// surface a reader actually has to parse.
    pub phrase: Vec<u16>,
    /// Word order and morphology frozen at writing time.
    pub grammar: GrammarStamp,
}

impl Book {
    /// Write a new edition. No English text is stored: `words` are drawn from
    /// `language`, and `script` is the corresponding phonetic sequence.
    ///
    /// The writer has no learned grammar handle here, so the edition is stamped
    /// with the grammar bootstrapped from the tribe's own phonology.
    pub fn new(
        id: u32,
        tribe_id: u32,
        author_id: u64,
        author_name: String,
        topic: Concept,
        discovery: u16,
        language: &TribeLanguage,
        quality: f32,
        written_day: f64,
    ) -> Self {
        let grammar = TribeGrammar::bootstrap(tribe_id, language);
        Self::new_with_grammar(
            id,
            tribe_id,
            author_id,
            author_name,
            topic,
            discovery,
            language,
            &grammar,
            quality,
            written_day,
        )
    }

    /// Write a new edition using a community's learned grammar. Word order and
    /// morphology are snapshotted with the text.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_grammar(
        id: u32,
        tribe_id: u32,
        author_id: u64,
        author_name: String,
        topic: Concept,
        discovery: u16,
        language: &TribeLanguage,
        grammar: &TribeGrammar,
        quality: f32,
        written_day: f64,
    ) -> Self {
        let words = encode_words(language, topic, discovery, author_id, id);
        let script = words
            .iter()
            .map(|w| SoundSeq::from_word(*w))
            .collect::<Vec<_>>();
        // The title itself is a composed phrase: "know-past <topic> <claim>".
        let phrase = grammar
            .compose(&EventPhrase {
                verb: words.first().copied(),
                noun: words.get(1).copied(),
                modifier: words.get(2).copied(),
                particle: words.get(3).copied(),
                plural: false,
                past: true,
            })
            .words;
        Self {
            id,
            tribe_id,
            author_id,
            author_name,
            topic,
            discovery,
            quality: quality.clamp(0.10, 1.0),
            condition: 1.0,
            copies: 1,
            written_day,
            words,
            language: language.clone(),
            script,
            decipher: 0.0,
            translated: false,
            stolen_from: None,
            errors: ((1.0 - quality.clamp(0.0, 1.0)) * 0.12).clamp(0.0, 0.20),
            verified: 0.0,
            phrase,
            grammar: GrammarStamp::from_grammar(grammar),
        }
    }

    /// The written surface using the social syllable inventory.
    pub fn spoken_title(&self) -> String {
        self.words
            .iter()
            .map(|w| word_text(*w))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The phonetic sound-symbol sequence (proto-language inventory).
    pub fn script_text(&self) -> String {
        self.script
            .iter()
            .map(|s| s.text())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The grammatical surface of the edition: words in the writer's order.
    pub fn phrase_text(&self) -> String {
        self.phrase
            .iter()
            .map(|w| word_text(*w))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// 0..1 agreement between the edition's frozen grammar and a reader's
    /// current community grammar.
    pub fn grammar_match(&self, reader: &TribeGrammar) -> f32 {
        self.grammar.match_score(reader)
    }

    /// Readability including syntactic drift: the words may still be
    /// recognisable while the sentence structure is no longer.
    pub fn readability_with_grammar(
        &self,
        language: &TribeLanguage,
        literacy: f32,
        reader: &TribeGrammar,
    ) -> f32 {
        let base = self.readability(language, literacy);
        let syntax = self.grammar_match(reader);
        (base * (0.70 + 0.30 * syntax)).clamp(0.0, 1.0)
    }

    /// Fraction of the edition's vocabulary that still means the same thing
    /// in the reader's dialect. This is the source of language opacity.
    pub fn language_match(&self, language: &TribeLanguage) -> f32 {
        self.language.comprehension(language)
    }

    /// Can this edition be used at all by a reader of `language`?
    pub fn is_legible(&self, language: &TribeLanguage) -> bool {
        self.copies > 0
            && self.condition > MIN_LEGIBLE_CONDITION
            && (self.language_match(language) >= 0.42 || self.decipher >= 0.60)
    }

    /// Practical comprehension in 0..1, combining script familiarity, physical
    /// condition, edition quality and the reader's literacy.
    pub fn readability(&self, language: &TribeLanguage, literacy: f32) -> f32 {
        if self.copies == 0 || self.condition <= MIN_LEGIBLE_CONDITION {
            return 0.0;
        }
        let matched = self.language_match(language).clamp(0.0, 1.0);
        // A completed/partial deciphering bridges the dialect gap.
        let access = (matched + self.decipher * (1.0 - matched)).clamp(0.0, 1.0);
        let reader = (0.25 + 0.75 * literacy.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let wear = self.condition.clamp(0.0, 1.0).sqrt();
        let edition = (0.60 + 0.40 * self.quality).clamp(0.0, 1.0);
        (access * reader * wear * edition).clamp(0.0, 1.0)
    }

    pub fn can_teach(&self, discovery_bit: u16) -> bool {
        discovery_bit != 0 && (self.discovery & discovery_bit) != 0
    }

    /// Read this volume. Returns the discovery it transmits, or `None` when
    /// the script is opaque, the copy is too damaged, or it is a general
    /// treatise with no technical content.
    pub fn read(&self, language: &TribeLanguage, literacy: f32) -> Option<u16> {
        if self.discovery == 0 || self.readability(language, literacy) < 0.20 {
            None
        } else {
            Some(self.discovery)
        }
    }

    /// Residual chance that this edition's claim is wrong after taking
    /// corroboration into account.
    pub fn error_rate(&self) -> f32 {
        (self.errors * (1.0 - self.verified.clamp(0.0, 1.0))).clamp(0.0, 0.75)
    }

    /// Does a reader of this edition inherit its residual error as a false
    /// belief about the technique it describes? This is the bridge between
    /// edition-level misinformation and per-citizen beliefs: a corrupt volume
    /// can plant a claim that survives after the book is closed.
    pub fn propagates_error<R: Rng>(&self, rng: &mut R) -> bool {
        let rate = self.error_rate();
        rate > 0.0 && rng.gen_bool(rate.min(0.75) as f64)
    }

    /// A copy made by an imperfect scribe accumulates errors. Copies share the
    /// edition, so a mistake enters the textual tradition and is inherited by
    /// every later reader until somebody checks it against the world.
    pub fn copy_error(&mut self, scribe_quality: f32) {
        let q = scribe_quality.clamp(0.0, 1.0);
        let risk = ((1.0 - q) * 0.035).clamp(0.0, 0.05);
        self.errors = (self.errors + risk + self.errors * 0.02).min(0.60);
        self.verified *= 0.85;
    }

    /// Grounded corroboration. `evidence` 0..1 is how strongly the reader's own
    /// observation supports the written claim. Repeated evidence erodes the
    /// error, so a wrong book can be corrected in place by a later generation.
    pub fn observe(&mut self, evidence: f32) {
        let e = evidence.clamp(0.0, 1.0);
        if e <= 0.0 {
            return;
        }
        self.verified = (self.verified + 0.08 + 0.22 * e).min(1.0);
        self.errors *= (1.0 - 0.12 * e).clamp(0.55, 1.0);
        if self.verified > 0.70 {
            self.errors *= 0.88;
        }
    }

    /// Read a volume against the reader's own experience.
    ///
    /// A corrupt edition may be rejected outright (a wrong claim the scholar
    /// refuses to copy). That failed reading is itself evidence and gradually
    /// corrects the book. On a usable reading the claim is corroborated.
    pub fn read_checked<R: Rng>(
        &mut self,
        language: &TribeLanguage,
        literacy: f32,
        observation: f32,
        rng: &mut R,
    ) -> Option<u16> {
        if self.discovery == 0 {
            return None;
        }
        let readability = self.readability(language, literacy);
        if readability < 0.20 {
            return None;
        }
        let obs = observation.clamp(0.0, 1.0);
        let rate = self.error_rate();
        if rate > 0.01 && rng.gen_bool((rate * 0.60) as f64) {
            // Misread: the claim does not survive contact with reality.
            self.verified = (self.verified + 0.10 + 0.18 * obs).min(1.0);
            self.errors *= 0.90;
            return None;
        }
        self.observe(0.02 + 0.06 * obs);
        Some(self.discovery)
    }

    /// Observer-side approximation. This is deliberately not the book's text:
    /// the creatures never wrote English, the inspector is just translating for
    /// the player after the fact.
    pub fn observer_translation(&self) -> String {
        let subject = Discovery::ALL
            .iter()
            .find(|&&d| (self.discovery & (d as u16)) != 0)
            .map(|d| d.name())
            .unwrap_or_else(|| self.topic.name());
        let fidelity = if self.translated {
            "translated edition"
        } else {
            "observer approximation"
        };
        format!(
            "≈ On {} — {} (quality {:.0}%, condition {:.0}%)",
            subject,
            fidelity,
            self.quality * 100.0,
            self.condition * 100.0
        )
    }

    fn retranslate(&mut self, language: &TribeLanguage) {
        self.words = encode_words(
            language,
            self.topic,
            self.discovery,
            self.author_id,
            self.id,
        );
        self.script = self.words.iter().map(|w| SoundSeq::from_word(*w)).collect();
        self.language = language.clone();
        // The translation is re-composed in the translator's sound system.
        let grammar = TribeGrammar::bootstrap(self.tribe_id, language);
        self.phrase = grammar
            .compose(&EventPhrase {
                verb: self.words.first().copied(),
                noun: self.words.get(1).copied(),
                modifier: self.words.get(2).copied(),
                particle: self.words.get(3).copied(),
                plural: false,
                past: true,
            })
            .words;
        self.grammar = GrammarStamp::from_grammar(&grammar);
        self.decipher = 1.0;
        self.translated = true;
        // Translation is also an editing pass: many scribal errors are caught.
        self.errors *= 0.35;
        self.verified = (self.verified + 0.30).min(1.0);
    }
}

fn encode_words(
    language: &TribeLanguage,
    topic: Concept,
    discovery: u16,
    author_id: u64,
    book_id: u32,
) -> Vec<u16> {
    let mut words = Vec::with_capacity(4);
    words.push(language.term_word(concept_term(Concept::Knowledge)));
    words.push(language.term_word(concept_term(topic)));
    if discovery != 0 {
        // The technical subject is encoded as a derived word in the same
        // syllable system rather than an English enum label.
        let base = language.term_word(concept_term(Concept::Tools)) as u32;
        words.push(((base + discovery as u32 * 37) & 0xff) as u16);
    } else {
        words.push(language.term_word(act_term(SpeechAct::Discuss)));
    }
    let seal_idx = ((author_id as usize).wrapping_mul(7) + book_id as usize * 13) % NUM_TERMS;
    words.push(language.term_word(seal_idx));
    words
}

/// A shelf inside one Academy or Lab. Libraries are building-bound: when the
/// building disappears, the shelf and its books disappear with it.
#[derive(Clone, Debug)]
pub struct Library {
    pub id: u32,
    pub tribe_id: u32,
    pub building_id: u32,
    pub x: f32,
    pub y: f32,
    pub shelves: usize,
    pub books: Vec<Book>,
    pub readers: usize,
    pub total_reads: u64,
    pub write_cooldown: f32,
    pub lost_books: u32,
    /// Volumes removed by infiltration rather than fire or decay.
    pub stolen_volumes: u32,
}

impl Library {
    pub fn from_building(id: u32, tribe_id: u32, building: &Building) -> Option<Self> {
        let shelves = match building.kind {
            BuildingKind::Academy => ACADEMY_SHELVES,
            BuildingKind::Lab => LAB_SHELVES,
            _ => return None,
        };
        Some(Self {
            id,
            tribe_id,
            building_id: building.id,
            x: building.x,
            y: building.y,
            shelves,
            books: Vec::new(),
            readers: 0,
            total_reads: 0,
            write_cooldown: 0.0,
            lost_books: 0,
            stolen_volumes: 0,
        })
    }

    pub fn used_shelves(&self) -> usize {
        self.books.iter().map(|b| b.copies as usize).sum()
    }

    pub fn has_room(&self) -> bool {
        self.used_shelves() < self.shelves
    }

    /// Any physical copy, even one currently unreadable.
    pub fn documented_mask(&self) -> u16 {
        self.books
            .iter()
            .filter(|b| b.copies > 0 && b.condition > MIN_LEGIBLE_CONDITION)
            .fold(0, |m, b| m | b.discovery)
    }

    /// Knowledge that can actually be consulted by a reader of `language`.
    /// An opaque foreign-language book is paper, not usable tech.
    pub fn archive_mask(&self, language: &TribeLanguage) -> u16 {
        self.books
            .iter()
            .filter(|b| b.copies > 0 && b.is_legible(language))
            .fold(0, |m, b| m | b.discovery)
    }

    pub fn best_book_for(
        &self,
        discovery_bit: u16,
        language: &TribeLanguage,
        literacy: f32,
    ) -> Option<usize> {
        self.books
            .iter()
            .enumerate()
            .filter(|(_, b)| b.can_teach(discovery_bit) && b.readability(language, literacy) > 0.20)
            .max_by(|(_, a), (_, b)| {
                a.readability(language, literacy)
                    .total_cmp(&b.readability(language, literacy))
            })
            .map(|(i, _)| i)
    }

    pub fn add_book(&mut self, book: Book) -> bool {
        if !self.has_room() {
            return false;
        }
        self.books.push(book);
        true
    }

    /// Add one copied volume of an existing edition.
    pub fn copy_book(&mut self, index: usize, quality: f32) -> bool {
        if !self.has_room() {
            return false;
        }
        let Some(book) = self.books.get_mut(index) else {
            return false;
        };
        if book.copies >= 24 {
            return false;
        }
        book.copies += 1;
        book.quality = ((book.quality * 0.85) + quality * 0.15).clamp(0.10, 1.0);
        book.copy_error(quality);
        true
    }

    /// Work on a drifted dialect. Returns true only when the edition has been
    /// fully translated and its language snapshot moved to the current one.
    pub fn decipher(
        &mut self,
        index: usize,
        language: &TribeLanguage,
        skill: f32,
        dt_days: f32,
    ) -> bool {
        let Some(book) = self.books.get_mut(index) else {
            return false;
        };
        if book.copies == 0 || book.translated {
            return false;
        }
        if book.language_match(language) >= 0.98 {
            book.decipher = 1.0;
            return false;
        }
        let rate = (0.006 + skill.clamp(0.0, 1.0) * 0.034) * dt_days.max(0.0);
        book.decipher = (book.decipher + rate * (1.0 - book.decipher * 0.5)).min(1.0);
        if book.decipher >= 1.0 {
            book.retranslate(language);
            return true;
        }
        false
    }

    /// General wear, damp and insects. Returns the number of volumes lost.
    pub fn decay(&mut self, dt_days: f32) -> u32 {
        let mut lost = 0u32;
        for book in &mut self.books {
            if book.copies == 0 {
                continue;
            }
            book.condition = (book.condition - dt_days.max(0.0) * 0.00045).max(0.0);
            if book.condition <= 0.0 {
                lost += book.copies as u32;
                book.copies = 0;
            }
        }
        self.books.retain(|b| b.copies > 0);
        self.lost_books = self.lost_books.saturating_add(lost);
        lost
    }

    /// Fire. A severity of 1.0 consumes every volume on the shelves.
    pub fn burn<R: Rng>(&mut self, severity: f32, rng: &mut R) -> u32 {
        let sev = severity.clamp(0.0, 1.0);
        if sev <= 0.0 {
            return 0;
        }
        let mut lost = 0u32;
        for book in &mut self.books {
            if book.copies == 0 {
                continue;
            }
            let destroyed = if sev >= 1.0 {
                book.copies as u32
            } else {
                let chance = (sev * 1.15).clamp(0.0, 1.0) as f64;
                let mut n = 0u32;
                for _ in 0..book.copies {
                    if rng.gen_bool(chance) {
                        n += 1;
                    }
                }
                if n == 0 && sev > 0.45 {
                    book.condition = (book.condition - sev * 0.5).max(0.0);
                }
                n
            };
            if destroyed > 0 {
                book.copies = book.copies.saturating_sub(destroyed as u16);
                lost += destroyed;
            }
        }
        self.books.retain(|b| b.copies > 0);
        self.lost_books = self.lost_books.saturating_add(lost);
        lost
    }
}

/// All physical knowledge in the world, keyed by tribe through its libraries.
#[derive(Clone, Debug)]
pub struct KnowledgeWorld {
    pub libraries: Vec<Library>,
    pub(crate) next_library_id: u32,
    pub(crate) next_book_id: u32,
    pub total_books_written: u64,
    pub total_books_copied: u64,
    pub total_books_lost: u64,
    pub total_books_stolen: u64,
    pub total_deciphered: u64,
    pub total_reads: u64,
}

impl KnowledgeWorld {
    pub fn new() -> Self {
        Self {
            libraries: Vec::new(),
            next_library_id: 1,
            next_book_id: 1,
            total_books_written: 0,
            total_books_copied: 0,
            total_books_lost: 0,
            total_books_stolen: 0,
            total_deciphered: 0,
            total_reads: 0,
        }
    }

    /// Create/remove shelves so they exactly match completed Academy and Lab
    /// buildings. A library cannot exist without its building.
    pub fn sync_libraries(&mut self, tribe_id: u32, buildings: &[Building]) {
        self.libraries.retain(|lib| {
            lib.tribe_id != tribe_id
                || buildings.iter().any(|b| {
                    b.id == lib.building_id
                        && matches!(b.kind, BuildingKind::Academy | BuildingKind::Lab)
                        && b.construction_left <= 0.0
                })
        });
        for b in buildings {
            if b.construction_left > 0.0 {
                continue;
            }
            if !matches!(b.kind, BuildingKind::Academy | BuildingKind::Lab) {
                continue;
            }
            if self
                .libraries
                .iter()
                .any(|l| l.tribe_id == tribe_id && l.building_id == b.id)
            {
                continue;
            }
            let id = self.next_library_id;
            self.next_library_id += 1;
            if let Some(lib) = Library::from_building(id, tribe_id, b) {
                self.libraries.push(lib);
            }
        }
    }

    /// Drop shelves belonging to villages that no longer exist. Their volumes
    /// are lost with the settlement rather than leaking into a later library.
    pub fn retain_tribes(&mut self, alive: &[u32]) {
        self.libraries.retain(|l| alive.contains(&l.tribe_id));
    }

    pub fn libraries_for(&self, tribe_id: u32) -> impl Iterator<Item = &Library> {
        self.libraries
            .iter()
            .filter(move |l| l.tribe_id == tribe_id)
    }

    /// Shelf attached to a physical building, if it is an Academy or Lab.
    pub fn library_at_building(&self, building_id: u32) -> Option<&Library> {
        self.libraries.iter().find(|l| l.building_id == building_id)
    }

    pub fn library_at_building_mut(&mut self, building_id: u32) -> Option<&mut Library> {
        self.libraries
            .iter_mut()
            .find(|l| l.building_id == building_id)
    }

    /// A book anywhere in a tribe's libraries, regardless of shelf.
    pub fn book_in_tribe(&self, tribe_id: u32, book_id: u32) -> Option<&Book> {
        self.libraries_for(tribe_id)
            .flat_map(|l| l.books.iter())
            .find(|b| b.id == book_id && b.copies > 0)
    }

    /// One physical volume is moved from the owner's shelf to the thief's
    /// shelf. The edition keeps its original authored language snapshot, so
    /// stealing a book is not the same as understanding it. Returns the new
    /// book id owned by `thief_tribe`.
    ///
    /// Both a source building and a destination shelf with room are required:
    /// books are physical objects, not abstract tech bits.
    pub fn steal_volume(
        &mut self,
        owner_tribe: u32,
        building_id: u32,
        book_id: u32,
        thief_tribe: u32,
        day: f64,
    ) -> Option<u32> {
        if owner_tribe == thief_tribe {
            return None;
        }
        let src_idx = self.libraries.iter().position(|l| {
            l.tribe_id == owner_tribe
                && l.building_id == building_id
                && l.books.iter().any(|b| b.id == book_id && b.copies > 0)
        })?;
        let dst_idx = self
            .libraries
            .iter()
            .enumerate()
            .filter(|(_, l)| l.tribe_id == thief_tribe && l.has_room())
            .min_by_key(|(_, l)| l.used_shelves())
            .map(|(i, _)| i)?;

        let src_book_idx = self.libraries[src_idx]
            .books
            .iter()
            .position(|b| b.id == book_id && b.copies > 0)?;
        let mut stolen = self.libraries[src_idx].books[src_book_idx].clone();
        self.libraries[src_idx].books[src_book_idx].copies -= 1;
        if self.libraries[src_idx].books[src_book_idx].copies == 0 {
            self.libraries[src_idx].books.remove(src_book_idx);
        }
        self.libraries[src_idx].stolen_volumes =
            self.libraries[src_idx].stolen_volumes.saturating_add(1);

        let id = self.next_book_id;
        self.next_book_id += 1;
        stolen.id = id;
        stolen.tribe_id = thief_tribe;
        // The author and the authored language survive the theft; only the
        // owning shelf changes.
        stolen.copies = 1;
        stolen.condition = (stolen.condition * 0.94).clamp(0.05, 1.0);
        stolen.decipher = 0.0;
        stolen.translated = false;
        stolen.written_day = stolen.written_day.min(day);
        stolen.stolen_from = Some(owner_tribe);
        self.libraries[dst_idx].add_book(stolen);
        self.total_books_stolen = self.total_books_stolen.saturating_add(1);
        Some(id)
    }

    pub fn library_count(&self, tribe_id: u32) -> usize {
        self.libraries_for(tribe_id).count()
    }

    /// Knowledge encoded in physical books that this dialect can actually read.
    pub fn archive_mask(&self, tribe_id: u32, language: &TribeLanguage) -> u16 {
        self.libraries_for(tribe_id)
            .fold(0, |m, lib| m | lib.archive_mask(language))
    }

    /// Knowledge present on paper, readable or not.
    pub fn documented_mask(&self, tribe_id: u32) -> u16 {
        self.libraries_for(tribe_id)
            .fold(0, |m, lib| m | lib.documented_mask())
    }

    pub fn volumes(&self, tribe_id: u32) -> usize {
        self.libraries_for(tribe_id).map(|l| l.used_shelves()).sum()
    }

    pub fn write_book(
        &mut self,
        tribe_id: u32,
        author_id: u64,
        author_name: String,
        topic: Concept,
        discovery: u16,
        language: &TribeLanguage,
        quality: f32,
        written_day: f64,
    ) -> Option<u32> {
        let grammar = TribeGrammar::bootstrap(tribe_id, language);
        self.write_book_with_grammar(
            tribe_id,
            author_id,
            author_name,
            topic,
            discovery,
            language,
            &grammar,
            quality,
            written_day,
        )
    }

    /// Write an edition stamped with a community's learned grammar, so the
    /// written word order and affixes are the ones the tribe actually uses.
    #[allow(clippy::too_many_arguments)]
    pub fn write_book_with_grammar(
        &mut self,
        tribe_id: u32,
        author_id: u64,
        author_name: String,
        topic: Concept,
        discovery: u16,
        language: &TribeLanguage,
        grammar: &TribeGrammar,
        quality: f32,
        written_day: f64,
    ) -> Option<u32> {
        let lib = self
            .libraries
            .iter_mut()
            .filter(|l| l.tribe_id == tribe_id && l.has_room())
            .min_by_key(|l| l.used_shelves())?;
        let id = self.next_book_id;
        self.next_book_id += 1;
        let book = Book::new_with_grammar(
            id,
            tribe_id,
            author_id,
            author_name,
            topic,
            discovery,
            language,
            grammar,
            quality,
            written_day,
        );
        if lib.add_book(book) {
            self.total_books_written += 1;
            Some(id)
        } else {
            None
        }
    }

    pub fn book(&self, tribe_id: u32, book_id: u32) -> Option<&Book> {
        self.libraries_for(tribe_id)
            .flat_map(|l| l.books.iter())
            .find(|b| b.id == book_id && b.tribe_id == tribe_id)
    }

    /// Copy an existing edition. Returns the number of copies made (0 or 1).
    pub fn copy_book(&mut self, tribe_id: u32, book_id: u32, quality: f32) -> Option<usize> {
        for lib in self.libraries.iter_mut().filter(|l| l.tribe_id == tribe_id) {
            if let Some(i) = lib.books.iter().position(|b| b.id == book_id) {
                if lib.copy_book(i, quality) {
                    self.total_books_copied += 1;
                    return Some(i);
                }
            }
        }
        None
    }

    /// A war raid burns or loots part of the target's library.
    pub fn raid<R: Rng>(&mut self, tribe_id: u32, severity: f32, rng: &mut R) -> u32 {
        let mut lost = 0u32;
        for lib in self.libraries.iter_mut().filter(|l| l.tribe_id == tribe_id) {
            lost += lib.burn(severity, rng);
        }
        self.total_books_lost = self.total_books_lost.saturating_add(lost as u64);
        lost
    }

    /// Age every shelf and forget books whose condition reaches zero.
    pub fn tick(&mut self, dt_days: f32) -> u32 {
        let mut lost = 0u32;
        for lib in &mut self.libraries {
            lib.write_cooldown = (lib.write_cooldown - dt_days.max(0.0)).max(0.0);
            lost += lib.decay(dt_days);
        }
        self.total_books_lost = self.total_books_lost.saturating_add(lost as u64);
        lost
    }
}

impl Default for KnowledgeWorld {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::civilization::{BuildingKind, Orientation, TileRect};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn academy(id: u32, x: f32, y: f32) -> Building {
        let kind = BuildingKind::Academy;
        Building::completed(
            id,
            kind,
            TileRect::new(x as i32, y as i32, 3, 3),
            Orientation::South,
        )
    }

    fn language(seed: u64) -> TribeLanguage {
        let mut rng = StdRng::seed_from_u64(seed);
        TribeLanguage::new(&mut rng)
    }

    fn world_with_book(seed: u64) -> (KnowledgeWorld, TribeLanguage, StdRng) {
        let mut rng = StdRng::seed_from_u64(seed);
        let lang = TribeLanguage::new(&mut rng);
        let mut world = KnowledgeWorld::new();
        world.sync_libraries(7, &[academy(40, 100.0, 120.0)]);
        let id = world
            .write_book(
                7,
                501,
                "Arin".to_string(),
                Concept::Knowledge,
                Discovery::Writing as u16,
                &lang,
                0.9,
                12.0,
            )
            .expect("academy shelf should accept a book");
        assert!(id > 0);
        (world, lang, rng)
    }

    #[test]
    fn book_writing_and_reading_use_invented_language() {
        let (world, lang, _rng) = world_with_book(11);
        let book = world.book(7, 1).expect("book exists");
        assert_eq!(book.copies, 1);
        assert!(!book.spoken_title().is_empty());
        assert!(!book.script_text().is_empty());
        assert!(!book.spoken_title().contains("Writing"));
        assert!(!book.script_text().contains("Writing"));
        assert!(book.language_match(&lang) > 0.99);
        assert!(book.readability(&lang, 1.0) > 0.55);
        assert_eq!(
            world.archive_mask(7, &lang) & (Discovery::Writing as u16),
            Discovery::Writing as u16
        );
        let lib = world.libraries_for(7).next().expect("library");
        let idx = lib
            .best_book_for(Discovery::Writing as u16, &lang, 1.0)
            .expect("scholar can find the volume");
        assert!(lib.books[idx].can_teach(Discovery::Writing as u16));
        assert_eq!(
            lib.books[idx].read(&lang, 1.0),
            Some(Discovery::Writing as u16)
        );
    }

    #[test]
    fn syncing_one_tribe_does_not_erase_another_tribes_shelves() {
        let (mut world, _lang, _rng) = world_with_book(16);
        world.sync_libraries(8, &[academy(41, 300.0, 220.0)]);
        assert_eq!(world.volumes(7), 1);
        world.sync_libraries(7, &[academy(40, 100.0, 120.0)]);
        world.sync_libraries(8, &[academy(41, 300.0, 220.0)]);
        assert_eq!(world.volumes(7), 1, "tribe 7's volume must survive");
        assert_eq!(world.library_count(7), 1);
        assert_eq!(world.library_count(8), 1);
    }

    #[test]
    fn books_are_opaque_to_another_language_until_deciphered() {
        let (mut world, _writer_lang, mut rng) = world_with_book(12);
        let other = language(999);
        let book = world.book(7, 1).expect("book exists");
        assert!(book.language_match(&other) < 0.42);
        assert!(book.readability(&other, 1.0) < 0.25);
        assert_eq!(world.archive_mask(7, &other), 0);

        let lib = world.libraries_for(7).next().expect("library");
        assert_eq!(lib.documented_mask(), Discovery::Writing as u16);
        assert!(lib.archive_mask(&other) == 0);

        let mut done = false;
        for _ in 0..40 {
            let lib = world.libraries.get_mut(0).expect("library");
            if lib.decipher(0, &other, 1.0, 30.0) {
                done = true;
                break;
            }
        }
        assert!(done, "scholar should finish a translation");
        let book = world.book(7, 1).expect("translated book exists");
        assert!(book.translated);
        assert!(book.language_match(&other) > 0.99);
        assert!(book.readability(&other, 1.0) > 0.5);
        assert_eq!(
            world.archive_mask(7, &other) & (Discovery::Writing as u16),
            Discovery::Writing as u16
        );
        // Keep the rng live for the raid test signature style, but this path
        // intentionally does not destroy anything.
        assert!(rng.gen_bool(1.0));
    }

    #[test]
    fn library_loss_destroys_archived_knowledge() {
        let (mut world, lang, mut rng) = world_with_book(13);
        assert_eq!(world.volumes(7), 1);
        assert_ne!(world.archive_mask(7, &lang), 0);

        let lost = world.raid(7, 1.0, &mut rng);
        assert_eq!(lost, 1);
        assert_eq!(world.volumes(7), 0);
        assert_eq!(world.archive_mask(7, &lang), 0);
        assert!(world.book(7, 1).is_none());
        assert!(world.total_books_lost >= 1);
    }

    #[test]
    fn copying_preserves_language_but_adds_physical_volumes() {
        let (mut world, lang, _rng) = world_with_book(14);
        world
            .copy_book(7, 1, 0.8)
            .expect("copying should find the edition");
        assert_eq!(world.volumes(7), 2);
        let book = world.book(7, 1).expect("book exists");
        assert_eq!(book.copies, 2);
        assert!(book.language_match(&lang) > 0.99);
        assert_eq!(world.total_books_copied, 1);
    }

    #[test]
    fn readable_archive_is_lost_with_the_library() {
        let (mut world, lang, mut rng) = world_with_book(15);
        let archive = world.archive_mask(7, &lang);
        assert_eq!(
            archive & (Discovery::Writing as u16),
            Discovery::Writing as u16
        );
        // Era transitions require the supporting chain, so this archive also
        // carries the earlier knowledge a real writing culture must have.
        let writing_chain = archive
            | (Discovery::Agriculture as u16)
            | (Discovery::Fire as u16)
            | (Discovery::FlintTools as u16);
        assert_eq!(
            crate::sim::civilization::TechEra::from_discoveries(writing_chain),
            crate::sim::civilization::TechEra::WritingAndSchools
        );

        // With no living inventor left, the book is the only archive. Losing
        // it is a real loss of readable knowledge, not a cosmetic counter.
        // Institutional technology remains tracked separately by `TechState`;
        // a book bit alone cannot complete a DAG node.
        let _ = world.raid(7, 1.0, &mut rng);
        let archive = world.archive_mask(7, &lang);
        assert_eq!(archive, 0);
    }

    #[test]
    fn books_preserve_errors_and_observation_corrects_them() {
        let (mut world, lang, mut rng) = world_with_book(21);
        // A careless copy injects a transcription error into the edition.
        for _ in 0..4 {
            world
                .copy_book(7, 1, 0.12)
                .expect("copying should find the edition");
        }
        let lib = world.libraries_for(7).next().expect("library");
        let book = &lib.books[0];
        assert!(book.error_rate() > 0.0, "bad copies must preserve errors");
        let before = book.error_rate();

        // A scholar checks the claim against the world several times. Each
        // observation is evidence, so the edition is corrected in place.
        let mut misreads = 0;
        for _ in 0..40 {
            let lib = world.libraries.get_mut(0).expect("library");
            if lib.books[0]
                .read_checked(&lang, 1.0, 0.9, &mut rng)
                .is_none()
            {
                misreads += 1;
            }
        }
        let after = world.libraries[0].books[0].error_rate();
        assert!(
            after < before * 0.25,
            "observation must cancel scribal errors: {before} -> {after}"
        );
        assert!(misreads > 0, "a corrupt edition should sometimes mislead");
        assert!(after <= 0.01);
    }

    #[test]
    fn a_corrected_edition_reads_cleanly() {
        let (mut world, lang, mut rng) = world_with_book(22);
        world
            .copy_book(7, 1, 0.05)
            .expect("copying should find the edition");
        for _ in 0..80 {
            let _ = world.libraries[0].books[0].read_checked(&lang, 1.0, 1.0, &mut rng);
        }
        let lib = world.libraries_for(7).next().expect("library");
        let book = &lib.books[0];
        assert!(book.verified > 0.7);
        assert!(book.error_rate() < 0.02);
        assert_eq!(book.read(&lang, 1.0), Some(Discovery::Writing as u16));
    }

    #[test]
    fn books_freeze_word_order_and_morphology() {
        use crate::sim::language::{word_slot, UsageCue, MAX_PHRASE_WORDS};
        let mut rng = StdRng::seed_from_u64(31);
        let lang = TribeLanguage::new(&mut rng);
        let mut writer = TribeGrammar::bootstrap(7, &lang);
        let verb = lang.term_word(0);
        let noun = (1..NUM_TERMS)
            .map(|t| lang.term_word(t))
            .find(|w| word_slot(*w) != word_slot(verb))
            .expect("two distinct word slots");
        // This community habitually puts the predicate before the object.
        for _ in 0..20 {
            writer.observe_sequence(&[verb, noun], &[UsageCue::Event, UsageCue::Referent], 2.0);
        }

        let mut world = KnowledgeWorld::new();
        world.sync_libraries(7, &[academy(40, 100.0, 120.0)]);
        let id = world
            .write_book_with_grammar(
                7,
                501,
                "Arin".to_string(),
                Concept::Knowledge,
                Discovery::Writing as u16,
                &lang,
                &writer,
                0.9,
                12.0,
            )
            .expect("grammatical edition should be shelved");
        let book = world.book(7, id).expect("book exists");
        assert_eq!(book.grammar.order, writer.word_order());
        assert!(!book.phrase.is_empty());
        assert!(book.phrase.len() <= MAX_PHRASE_WORDS);
        assert!(!book.phrase_text().contains("Writing"));
        let readable = book.readability_with_grammar(&lang, 1.0, &writer);
        assert!(readable > 0.5, "same grammar should stay readable: {readable}");

        // A reader whose community reanalyzed the order still recognises the
        // words, but parses the sentence less well.
        let mut reader = TribeGrammar::bootstrap(7, &lang);
        for _ in 0..20 {
            reader.observe_sequence(&[noun, verb], &[UsageCue::Referent, UsageCue::Event], 2.0);
        }
        assert!(book.grammar_match(&reader) < 0.75);
        let drifted = book.readability_with_grammar(&lang, 1.0, &reader);
        assert!(
            drifted < readable,
            "syntactic drift must cost comprehension: {drifted} vs {readable}"
        );
    }
}
