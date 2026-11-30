//! Real classrooms: teachers, students, curriculum, capacity and literacy.
//!
//! A school is not a free technology dispenser. Every effect in this module is
//! derived from living teachers and students who actually reached a classroom:
//!
//! * a completed Academy supplies a bounded number of seats,
//! * a teacher must be an educated living citizen assigned to that Academy,
//! * a student must be admitted (capacity) and physically attend,
//! * curriculum progress accumulates only while attending,
//! * a lesson copies an *organic* skill from the teacher's live culture, never
//!   an institutional technology bit,
//! * graduates and dropouts are counted from real attendance history.
//!
//! The model is in-memory only (like live culture/tool wear). Rows are rebuilt
//! from the persisted citizens, buildings and education level on load, so the
//! save format and version stay unchanged.

use crate::sim::civilization::BuildingRoomKind;

/// The four things a village school can teach.
pub const SUBJECT_COUNT: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Subject {
    Reading = 0,
    Mathematics = 1,
    Craft = 2,
    Medicine = 3,
}

impl Subject {
    pub const ALL: [Subject; SUBJECT_COUNT] = [
        Subject::Reading,
        Subject::Mathematics,
        Subject::Craft,
        Subject::Medicine,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn label(self) -> &'static str {
        match self {
            Subject::Reading => "Reading",
            Subject::Mathematics => "Mathematics",
            Subject::Craft => "Craft",
            Subject::Medicine => "Medicine",
        }
    }
}

/// Reading mastery needed before a student can use the school archive.
pub const READING_FOR_BOOKS: f32 = 0.15;
/// Reading mastery needed to graduate.
pub const GRADUATION_READING: f32 = 0.65;
/// Mean subject mastery needed to graduate.
pub const GRADUATION_OVERALL: f32 = 0.38;
/// Consecutive missed school days before a student is counted as a dropout.
pub const ABSENCE_DROPOUT_DAYS: f32 = 24.0;
/// Days between two real classroom lessons for one student.
pub const LESSON_INTERVAL_DAYS: f32 = 6.0;
/// Per-day curriculum points at a fully attended, well-run school.
pub const BASE_DAILY_GAIN: f32 = 0.020;
/// Additional per-day points supplied by a stocked library.
pub const BOOK_DAILY_GAIN: f32 = 0.015;
/// Education points per attended day at a perfect school.
pub const BASE_LITERACY_GAIN: f32 = 0.010;

const EPS: f32 = 1e-6;

fn unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Weighted curriculum for one school. Weights are normalized to sum to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Curriculum {
    pub weights: [f32; SUBJECT_COUNT],
}

impl Default for Curriculum {
    fn default() -> Self {
        Self {
            weights: [0.35, 0.25, 0.20, 0.20],
        }
    }
}

impl Curriculum {
    pub fn balanced() -> Self {
        Self::default()
    }

    /// Build an emphasis from real resources and teacher quality. A school
    /// without books still teaches reading, but slowly; a workshop or clinic
    /// makes craft or medicine a practical part of the day.
    pub fn for_school(
        books: u32,
        has_workshop: bool,
        has_clinic: bool,
        teacher_quality: f32,
        literacy: f32,
    ) -> Self {
        let books_factor = (books as f32 / 12.0).clamp(0.0, 1.0);
        let quality = unit(teacher_quality);
        let literacy = unit(literacy);
        let mut w = [
            0.30 + 0.20 * books_factor + 0.10 * literacy,
            0.15 + 0.15 * quality + 0.10 * literacy,
            0.20 + if has_workshop { 0.15 } else { 0.0 },
            0.20 + if has_clinic { 0.15 } else { 0.0 },
        ];
        let sum: f32 = w.iter().sum();
        if sum > EPS {
            for value in &mut w {
                *value /= sum;
            }
        }
        Self { weights: w }
    }

    pub fn weight(&self, subject: Subject) -> f32 {
        self.weights
            .get(subject.index())
            .copied()
            .unwrap_or(0.0)
            .clamp(0.0, 1.0)
    }

    /// Human-readable curriculum line for the inspector.
    pub fn summary(&self) -> String {
        Subject::ALL
            .iter()
            .map(|s| format!("{} {:.0}%", s.label(), self.weight(*s) * 100.0))
            .collect::<Vec<_>>()
            .join(" · ")
    }
}

/// Quality of one teacher in `0.05..=1.0`.
///
/// Education is the largest term. Live craft/tool skill and real teaching
/// experience add, while an overloaded classroom subtracts.
pub fn teacher_quality(
    education: f32,
    skill: f32,
    experience_days: f32,
    class_ratio: f32,
) -> f32 {
    let base = 0.12
        + 0.50 * unit(education)
        + 0.24 * unit(skill)
        + 0.10 * unit(experience_days / 120.0);
    let ratio = if class_ratio.is_finite() {
        class_ratio.max(0.0)
    } else {
        1.0
    };
    let overload = 1.0 - 0.16 * (ratio - 1.0).clamp(0.0, 3.0);
    (base * overload).clamp(0.05, 1.0)
}

/// Seats in a completed Academy. Each Study room contributes its real room
/// capacity; the building condition reduces usable seats.
pub fn classroom_capacity(rooms: &[crate::sim::civilization::BuildingRoom], condition: f32) -> usize {
    let seats: usize = rooms
        .iter()
        .filter(|room| room.kind == BuildingRoomKind::Study)
        .map(|room| room.capacity as usize)
        .sum();
    let base = seats.max(2) * 2;
    let usable = base as f32 * unit(condition).max(0.35);
    (usable.round() as usize).max(1)
}

/// Deterministic admission: the caller supplies priority (higher first) and a
/// stable citizen id. Returns the admitted ids; the remainder are turned away.
pub fn select_students(candidates: &[(u8, u64)], capacity: usize) -> Vec<u64> {
    let mut sorted = candidates.to_vec();
    sorted.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    sorted
        .into_iter()
        .take(capacity)
        .map(|(_, id)| id)
        .collect()
}

/// Curriculum points earned by one attending day.
pub fn daily_gain(weight: f32, quality: f32, books: u32, attention: f32) -> f32 {
    let books_factor = (books as f32 / 12.0).clamp(0.0, 1.0);
    (unit(weight) * unit(quality) * unit(attention))
        * (BASE_DAILY_GAIN + BOOK_DAILY_GAIN * books_factor)
}

/// Education/literacy added by one attending day.
pub fn literacy_gain(reading_mastery: f32, quality: f32) -> f32 {
    BASE_LITERACY_GAIN
        * unit(quality)
        * (0.30 + 0.70 * unit(reading_mastery))
}

/// True when a student has met the real graduation conditions.
pub fn ready_to_graduate(mastery: &[f32; SUBJECT_COUNT]) -> bool {
    let reading = mastery[Subject::Reading.index()];
    let mean = mastery.iter().sum::<f32>() / SUBJECT_COUNT as f32;
    reading >= GRADUATION_READING && mean >= GRADUATION_OVERALL
}

/// Snapshot of one physical Academy.
#[derive(Clone, Debug)]
pub struct SchoolRecord {
    pub building_id: u32,
    pub tribe_id: u32,
    pub x: f32,
    pub y: f32,
    pub capacity: u32,
    pub enrolled: u32,
    pub attending: u32,
    pub waiting: u32,
    pub teachers: Vec<u64>,
    pub students: Vec<u64>,
    pub curriculum: Curriculum,
    pub teacher_quality: f32,
    pub books: u32,
    pub avg_mastery: [f32; SUBJECT_COUNT],
    pub graduates: u32,
    pub dropouts: u32,
    pub lessons: u64,
    pub attendance_days: f64,
}

impl SchoolRecord {
    pub fn new(building_id: u32, tribe_id: u32, x: f32, y: f32) -> Self {
        Self {
            building_id,
            tribe_id,
            x,
            y,
            capacity: 0,
            enrolled: 0,
            attending: 0,
            waiting: 0,
            teachers: Vec::new(),
            students: Vec::new(),
            curriculum: Curriculum::balanced(),
            teacher_quality: 0.0,
            books: 0,
            avg_mastery: [0.0; SUBJECT_COUNT],
            graduates: 0,
            dropouts: 0,
            lessons: 0,
            attendance_days: 0.0,
        }
    }
}

/// Live effect multipliers for a settlement, all in `0..=1`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SchoolEffects {
    pub literacy: f32,
    pub research: f32,
    pub construction: f32,
    pub health: f32,
    pub administration: f32,
    pub teachers: u32,
    pub students: u32,
    pub graduates: u32,
    pub dropouts: u32,
}

impl SchoolEffects {
    pub fn has_school(&self) -> bool {
        self.teachers > 0 || self.students > 0 || self.graduates > 0
    }
}

/// In-memory school system. Not serialized; rebuilt from the living world.
#[derive(Clone, Debug)]
pub struct Schools {
    records: Vec<SchoolRecord>,
    effects: Vec<(u32, SchoolEffects)>,
    pub total_lessons: u64,
    pub total_graduates: u64,
    pub total_dropouts: u64,
    pub total_attendance_days: f64,
}

impl Default for Schools {
    fn default() -> Self {
        Self::new()
    }
}

impl Schools {
    pub fn new() -> Self {
        Self {
            records: Vec::new(),
            effects: Vec::new(),
            total_lessons: 0,
            total_graduates: 0,
            total_dropouts: 0,
            total_attendance_days: 0.0,
        }
    }

    /// Drop every live row. Called when a world is loaded; the next
    /// civilization tick rebuilds the roster from persisted citizens.
    pub fn reset(&mut self) {
        self.records.clear();
        self.effects.clear();
        self.total_lessons = 0;
        self.total_graduates = 0;
        self.total_dropouts = 0;
        self.total_attendance_days = 0.0;
    }

    pub fn records(&self) -> &[SchoolRecord] {
        &self.records
    }

    pub fn records_for(&self, tribe_id: u32) -> impl Iterator<Item = &SchoolRecord> {
        self.records
            .iter()
            .filter(move |record| record.tribe_id == tribe_id)
    }

    pub fn record(&self, building_id: u32) -> Option<&SchoolRecord> {
        self.records
            .iter()
            .find(|record| record.building_id == building_id)
    }

    pub fn record_mut(&mut self, building_id: u32) -> Option<&mut SchoolRecord> {
        self.records
            .iter_mut()
            .find(|record| record.building_id == building_id)
    }

    pub fn effects(&self, tribe_id: u32) -> SchoolEffects {
        self.effects
            .iter()
            .find(|(id, _)| *id == tribe_id)
            .map(|(_, effects)| *effects)
            .unwrap_or_default()
    }

    /// Replace one settlement's roster after a civilization assignment pass.
    /// Cumulative counters survive for a building that still exists.
    pub fn replace_tribe(&mut self, tribe_id: u32, mut records: Vec<SchoolRecord>, literacy: f32) {
        for record in &mut records {
            if let Some(old) = self
                .records
                .iter()
                .find(|old| old.building_id == record.building_id)
            {
                record.graduates = old.graduates;
                record.dropouts = old.dropouts;
                record.lessons = old.lessons;
                record.attendance_days = old.attendance_days;
            }
        }
        self.records
            .retain(|record| record.tribe_id != tribe_id);
        self.records.extend(records);
        let effects = compute_effects(&self.records, tribe_id, literacy);
        self.effects.retain(|(id, _)| *id != tribe_id);
        self.effects.push((tribe_id, effects));
    }

    /// One real attending student-day. Called only after the student physically
    /// reached the classroom.
    pub fn note_attendance(&mut self, building_id: u32, days: f32) {
        let days = days.max(0.0);
        if let Some(record) = self.record_mut(building_id) {
            record.attendance_days += f64::from(days);
        }
        self.total_attendance_days += f64::from(days);
    }

    pub fn note_lesson(&mut self, building_id: u32) {
        if let Some(record) = self.record_mut(building_id) {
            record.lessons = record.lessons.saturating_add(1);
        }
        self.total_lessons = self.total_lessons.saturating_add(1);
    }

    pub fn note_graduation(&mut self, building_id: u32) {
        if let Some(record) = self.record_mut(building_id) {
            record.graduates = record.graduates.saturating_add(1);
        }
        self.total_graduates = self.total_graduates.saturating_add(1);
    }

    pub fn note_dropout(&mut self, building_id: u32) {
        if let Some(record) = self.record_mut(building_id) {
            record.dropouts = record.dropouts.saturating_add(1);
        }
        self.total_dropouts = self.total_dropouts.saturating_add(1);
    }
}

/// Aggregate the school roster into settlement-level effects. A building with
/// no attending students produces no effect, no matter how good its teacher.
pub fn compute_effects(records: &[SchoolRecord], tribe_id: u32, literacy: f32) -> SchoolEffects {
    let mut teachers = 0u32;
    let mut enrolled = 0u32;
    let mut graduates = 0u32;
    let mut dropouts = 0u32;
    let mut mastery = [0.0f32; SUBJECT_COUNT];
    let mut quality_sum = 0.0f32;
    let mut books = 0u32;
    let mut scheduled = 0u32;

    for record in records.iter().filter(|r| r.tribe_id == tribe_id) {
        teachers = teachers.saturating_add(record.teachers.len() as u32);
        enrolled = enrolled.saturating_add(record.enrolled);
        graduates = graduates.saturating_add(record.graduates);
        dropouts = dropouts.saturating_add(record.dropouts);
        books = books.saturating_add(record.books);
        if record.attending > 0 {
            let n = record.attending as f32;
            scheduled += record.attending;
            for (slot, value) in mastery.iter_mut().enumerate() {
                *value += record.avg_mastery[slot] * n;
            }
            quality_sum += record.teacher_quality * n;
        }
    }

    if scheduled == 0 || teachers == 0 {
        return SchoolEffects {
            teachers,
            students: enrolled,
            graduates,
            dropouts,
            ..Default::default()
        };
    }

    let inv = 1.0 / scheduled as f32;
    for value in &mut mastery {
        *value *= inv;
    }
    let quality = unit(quality_sum * inv);
    let books_factor = (books as f32 / 12.0).clamp(0.0, 1.0);
    let support = 0.45 + 0.55 * books_factor;
    let reading = mastery[Subject::Reading.index()];
    let math = mastery[Subject::Mathematics.index()];
    let craft = mastery[Subject::Craft.index()];
    let medicine = mastery[Subject::Medicine.index()];
    SchoolEffects {
        literacy: unit(reading * quality * support * 0.85 + unit(literacy) * 0.15),
        research: unit((math * 0.70 + reading * 0.30) * quality * support),
        construction: unit(craft * quality * support),
        health: unit(medicine * quality * support),
        administration: unit(reading * quality * support),
        teachers,
        students: enrolled,
        graduates,
        dropouts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teacher_quality_rises_with_education_skill_and_shrinks_with_overload() {
        let novice = teacher_quality(0.20, 0.10, 0.0, 1.0);
        let expert = teacher_quality(0.90, 0.80, 180.0, 1.0);
        assert!(expert > novice + 0.40, "{expert} vs {novice}");
        let crowded = teacher_quality(0.90, 0.80, 180.0, 4.0);
        assert!(crowded < expert, "an overloaded class is worse");
        assert!((0.0..=1.0).contains(&expert));
    }

    #[test]
    fn curriculum_emphasises_real_resources_and_stays_normalized() {
        let bare = Curriculum::for_school(0, false, false, 0.20, 0.10);
        let stocked = Curriculum::for_school(20, true, true, 0.80, 0.70);
        let stocked_plain = Curriculum::for_school(20, false, false, 0.80, 0.70);
        assert!((bare.weights.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!((stocked.weights.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(
            stocked.weight(Subject::Reading) > bare.weight(Subject::Reading),
            "books and literacy must raise the reading share"
        );
        assert!(stocked.weight(Subject::Craft) > stocked_plain.weight(Subject::Craft));
        assert!(stocked.weight(Subject::Medicine) > stocked_plain.weight(Subject::Medicine));
    }

    #[test]
    fn daily_gain_depends_on_quality_books_and_attention() {
        let weak = daily_gain(0.4, 0.15, 0, 0.3);
        let strong = daily_gain(0.4, 0.9, 12, 0.9);
        assert!(strong > weak * 5.0, "{strong} vs {weak}");
        assert_eq!(daily_gain(f32::NAN, f32::INFINITY, 0, f32::NAN), 0.0);
    }

    #[test]
    fn classroom_capacity_uses_real_desks_and_condition() {
        use crate::sim::civilization::{BuildingRoom, BuildingRoomKind, TileRect};
        let rooms = vec![
            BuildingRoom {
                kind: BuildingRoomKind::Study,
                rect: TileRect::new(0, 0, 2, 2),
                capacity: 4,
                occupants: 0,
            },
            BuildingRoom {
                kind: BuildingRoomKind::Storage,
                rect: TileRect::new(2, 0, 1, 2),
                capacity: 0,
                occupants: 0,
            },
        ];
        assert_eq!(classroom_capacity(&rooms, 1.0), 8);
        assert!(classroom_capacity(&rooms, 0.5) < 8);
        assert_eq!(classroom_capacity(&rooms, 0.0), 3);
    }

    #[test]
    fn admission_is_bounded_and_deterministic() {
        let candidates = vec![(2, 90), (9, 12), (2, 40), (5, 7), (1, 3)];
        let first = select_students(&candidates, 3);
        let second = select_students(&candidates, 3);
        assert_eq!(first, second);
        assert_eq!(first.len(), 3);
        assert_eq!(first, vec![12, 7, 40]);
    }

    #[test]
    fn no_students_means_no_effect_even_with_a_teacher() {
        let mut school = SchoolRecord::new(1, 7, 10.0, 10.0);
        school.teachers.push(42);
        school.teacher_quality = 1.0;
        let effects = compute_effects(&[school], 7, 0.5);
        assert_eq!(effects.students, 0);
        assert_eq!(effects.research, 0.0);
        assert_eq!(effects.health, 0.0);
    }

    #[test]
    fn better_teaching_and_attendance_raise_effects() {
        let mut poor = SchoolRecord::new(1, 7, 10.0, 10.0);
        poor.teachers.push(42);
        poor.enrolled = 6;
        poor.attending = 6;
        poor.teacher_quality = 0.20;
        poor.avg_mastery = [0.45, 0.30, 0.25, 0.20];
        let mut good = poor.clone();
        good.teacher_quality = 0.90;
        good.avg_mastery = [0.80, 0.70, 0.65, 0.60];
        good.books = 12;
        let low = compute_effects(&[poor], 7, 0.2);
        let high = compute_effects(&[good], 7, 0.7);
        assert!(high.research > low.research);
        assert!(high.construction > low.construction);
        assert!(high.health > low.health);
        assert!(high.administration > low.administration);
        assert!(high.literacy > low.literacy);
    }
}
