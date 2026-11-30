//! Real kinship: partners, parents and children keyed by stable citizen id.
//!
//! The simulation historically treated "family" as an offspring counter. This
//! registry stores only links that were produced by a real event:
//!
//! * a partner link is created when two adults have a mutual social bond and
//!   choose each other (or when they become co-parents), never at random;
//! * a parent/child link is recorded at an actual birth and carries the child's
//!   lineage and generation.
//!
//! Everything is keyed by the stable `u64` citizen id, so LOD row swaps,
//! swap-removals and whole-world loads cannot silently point a relationship at
//! the wrong person. The registry is intentionally small and bounded:
//! at most [`MAX_CHILDREN`] children and [`MAX_PARENTS`] parents per living
//! being, and one record per living citizen. Records of the dead are dropped;
//! a surviving partner keeps the id with `partner_alive == false` as a truthful
//! widowhood marker.
//!
//! Persistence: the registry is serialized in world saves from v9 onwards
//! (`world_save::FAMILY_VERSION`). Older saves are loaded with no invented
//! links; records are re-created as link-free rows for their living citizens so
//! new births can attach to them normally.

use std::collections::{BTreeMap, BTreeSet};

/// A being can remember at most this many living children. Older links are
/// dropped first so a long life cannot grow memory without bound.
pub const MAX_CHILDREN: usize = 8;
/// Biological parents stored for one being (two is the model's maximum).
pub const MAX_PARENTS: usize = 2;
/// Upper bound for one relationship listing handed to the inspector.
pub const MAX_KIN_LINKS: usize = MAX_CHILDREN + MAX_PARENTS + 1;

// --- Real gestation and birth spacing ---------------------------------------
//
// The civilization clock is compressed: a human lifespan is ~280 simulated
// days (~80 real years), so one simulated day is roughly 104 real days. A real
// human gestation of ~270 days is therefore ~2.6 simulated days. Expressing it
// this way keeps the biological relationship honest while staying on the same
// clock as ageing, seasons and food.
/// Real-world human gestation, in real days.
pub const HUMAN_GESTATION_REAL_DAYS: f32 = 270.0;
/// Simulated days per real day (280 sim-day lifespan / ~80 real years).
pub const SIM_DAYS_PER_REAL_DAY: f32 = 280.0 / (80.0 * 365.25);
/// Gestation before a human child can appear, in simulated days (~2.6).
pub const HUMAN_GESTATION_DAYS: f32 = HUMAN_GESTATION_REAL_DAYS * SIM_DAYS_PER_REAL_DAY;
/// Minimum spacing between two births of the same couple (~3.3 real years).
/// A real pregnancy, recovery and nursing interval, not a per-frame dice roll.
pub const BIRTH_COOLDOWN_DAYS: f32 = 12.0;
/// Hard bound on simultaneous pregnancies. Only fertile couples occupy rows.
pub const MAX_PREGNANCIES: usize = 512;

/// One real pregnancy: both parents (when a partner exists), the conception
/// day, the due day and where the couple conceived. Keyed by the birth parent's
/// stable citizen id, never by a row index.
#[derive(Clone, Copy, Debug)]
pub struct Pregnancy {
    pub parent_a: u64,
    pub parent_b: Option<u64>,
    pub conceived_day: f64,
    pub due_day: f64,
    pub x: f32,
    pub y: f32,
    pub home_id: Option<u32>,
    pub tribe_id: Option<u32>,
}

impl Pregnancy {
    #[inline]
    pub fn is_due(&self, day: f64) -> bool {
        day >= self.due_day
    }

    /// 0 at conception, 1 at the due day.
    #[inline]
    pub fn progress(&self, day: f64) -> f32 {
        let span = (self.due_day - self.conceived_day) as f32;
        if span <= 0.0 {
            1.0
        } else {
            (((day - self.conceived_day) as f32) / span).clamp(0.0, 1.0)
        }
    }
}

/// Bounded gestation registry plus per-couple and per-parent birth spacing.
/// This is *simulation* state (unlike the courtship presentation layer): the
/// child is only created when a real due date is reached. It is intentionally
/// keyed by citizen id so LOD row swaps cannot point a pregnancy at a stranger.
#[derive(Clone, Debug, Default)]
pub struct PregnancyRegistry {
    /// At most one pregnancy per birth parent.
    rows: BTreeMap<u64, Pregnancy>,
    /// Last completed birth day per couple (ids sorted).
    pair_last_birth: BTreeMap<(u64, u64), f64>,
    /// Last completed birth day per birth parent, so a new partner cannot be
    /// used to bypass the recovery interval.
    mother_last_birth: BTreeMap<u64, f64>,
    pub total_conceptions: u64,
    pub total_completed_births: u64,
}

impl PregnancyRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// 0 when this citizen is not the birth parent of a live pregnancy.
    /// The renderer uses it for the belly and birth pose; it does not spawn a child.
    pub fn progress_of(&self, id: u64, day: f64) -> f32 {
        self.rows
            .get(&id)
            .map(|p| p.progress(day))
            .unwrap_or(0.0)
    }

    fn pair_key(a: u64, b: Option<u64>) -> (u64, u64) {
        let b = b.unwrap_or(0);
        if a <= b {
            (a, b)
        } else {
            (b, a)
        }
    }

    /// True when this couple may conceive now: mother is not already pregnant,
    /// the pair has completed its spacing interval, the mother has recovered,
    /// and the registry is not full.
    pub fn can_conceive(&self, parent_a: u64, parent_b: Option<u64>, day: f64) -> bool {
        if parent_a == 0 || self.rows.len() >= MAX_PREGNANCIES || self.rows.contains_key(&parent_a)
        {
            return false;
        }
        let cooldown = BIRTH_COOLDOWN_DAYS as f64;
        if let Some(last) = self.mother_last_birth.get(&parent_a) {
            if day - *last < cooldown {
                return false;
            }
        }
        if let Some(last) = self.pair_last_birth.get(&Self::pair_key(parent_a, parent_b)) {
            if day - *last < cooldown {
                return false;
            }
        }
        if let Some(b) = parent_b {
            if b == parent_a || self.rows.contains_key(&b) {
                return false;
            }
            // A person who is already a parent (carrying or co-parent) in an
            // active pregnancy does not start a second one.
            if self
                .rows
                .values()
                .any(|p| p.parent_a == b || p.parent_b == Some(b))
            {
                return false;
            }
        }
        true
    }

    /// Record a conception. Returns false when the couple is not eligible or
    /// the inputs are invalid; never creates an impossible row.
    pub fn conceive(
        &mut self,
        parent_a: u64,
        parent_b: Option<u64>,
        day: f64,
        x: f32,
        y: f32,
        home_id: Option<u32>,
        tribe_id: Option<u32>,
    ) -> bool {
        if !day.is_finite() || !x.is_finite() || !y.is_finite() {
            return false;
        }
        if !self.can_conceive(parent_a, parent_b, day) {
            return false;
        }
        self.rows.insert(
            parent_a,
            Pregnancy {
                parent_a,
                parent_b,
                conceived_day: day,
                due_day: day + HUMAN_GESTATION_DAYS as f64,
                x,
                y,
                home_id,
                tribe_id,
            },
        );
        self.total_conceptions += 1;
        true
    }

    pub fn pregnancy_of(&self, parent_a: u64) -> Option<&Pregnancy> {
        self.rows.get(&parent_a)
    }

    /// The pregnancy if it has reached its due day. The row stays until
    /// [`Self::complete`] is called, so a starving or homeless parent can be
    /// delayed instead of silently losing the child.
    pub fn due(&self, parent_a: u64, day: f64) -> Option<Pregnancy> {
        self.rows
            .get(&parent_a)
            .filter(|p| p.is_due(day))
            .copied()
    }

    /// Finish a pregnancy and start the couple's birth-spacing interval.
    pub fn complete(&mut self, parent_a: u64, day: f64) -> Option<Pregnancy> {
        let row = self.rows.remove(&parent_a)?;
        self.pair_last_birth
            .insert(Self::pair_key(row.parent_a, row.parent_b), day);
        self.mother_last_birth.insert(row.parent_a, day);
        self.total_completed_births += 1;
        Some(row)
    }

    /// Drop a dead parent's row (the child is not born) and forget old
    /// cooldown entries so a long world cannot grow the registry forever.
    pub fn remove(&mut self, id: u64) {
        if id == 0 {
            return;
        }
        self.rows.remove(&id);
        self.mother_last_birth.remove(&id);
        self.pair_last_birth
            .retain(|(a, b), _| *a != id && *b != id);
    }

    /// Bound the cooldown maps; called once per simulation step.
    pub fn prune(&mut self, day: f64) {
        let horizon = (BIRTH_COOLDOWN_DAYS * 4.0) as f64;
        self.mother_last_birth
            .retain(|_, last| day - *last <= horizon);
        self.pair_last_birth
            .retain(|_, last| day - *last <= horizon);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn clear(&mut self) {
        self.rows.clear();
        self.pair_last_birth.clear();
        self.mother_last_birth.clear();
    }

    /// Deterministic iteration order (raised ids) for saves, inspectors and
    /// tests.
    pub fn iter(&self) -> impl Iterator<Item = (u64, &Pregnancy)> {
        self.rows.iter().map(|(id, p)| (*id, p))
    }
}

/// How `to` is related to the queried citizen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KinKind {
    Partner,
    Child,
    Parent,
    Sibling,
}

impl KinKind {
    pub fn name(self) -> &'static str {
        match self {
            KinKind::Partner => "Partner",
            KinKind::Child => "Child",
            KinKind::Parent => "Parent",
            KinKind::Sibling => "Sibling",
        }
    }
}

/// One resolved relationship, used by dossiers and the inspector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KinLink {
    pub id: u64,
    pub kind: KinKind,
}

/// Bounded kinship row for one living being.
#[derive(Clone, Debug, Default)]
pub struct KinRecord {
    pub partner: Option<u64>,
    /// False once the partner has died. The id is kept as a widowhood marker.
    pub partner_alive: bool,
    pub partner_since_day: f64,
    /// Newest children first-class links; oldest are evicted at the bound.
    pub children: Vec<u64>,
    pub parents: Vec<u64>,
    pub lineage_id: u32,
    pub generation: u32,
}

impl KinRecord {
    fn normalize(&mut self) {
        dedupe(&mut self.children);
        if self.children.len() > MAX_CHILDREN {
            let drop = self.children.len() - MAX_CHILDREN;
            self.children.drain(0..drop);
        }
        dedupe(&mut self.parents);
        if self.parents.len() > MAX_PARENTS {
            self.parents.truncate(MAX_PARENTS);
        }
        if self.partner == Some(0) {
            self.partner = None;
            self.partner_alive = false;
        }
        if self.partner.is_none() {
            self.partner_alive = false;
        }
    }
}

fn dedupe(ids: &mut Vec<u64>) {
    let mut seen = BTreeSet::new();
    ids.retain(|id| *id != 0 && seen.insert(*id));
}

fn push_link(out: &mut Vec<KinLink>, other: u64, kind: KinKind) {
    if other == 0 || out.len() >= MAX_KIN_LINKS {
        return;
    }
    if !out.iter().any(|l| l.id == other && l.kind == kind) {
        out.push(KinLink { id: other, kind });
    }
}

/// Per-citizen kinship table. Keyed by citizen id, never by row index.
#[derive(Clone, Debug, Default)]
pub struct FamilyRegistry {
    records: BTreeMap<u64, KinRecord>,
}

impl FamilyRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.records.clear();
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn record(&self, id: u64) -> Option<&KinRecord> {
        self.records.get(&id)
    }

    /// Deterministic iteration order (raised ids), which keeps save files and
    /// tests reproducible.
    pub fn iter(&self) -> impl Iterator<Item = (u64, &KinRecord)> {
        self.records.iter().map(|(id, rec)| (*id, rec))
    }

    /// Create the blank row for a newly spawned citizen. Existing links are
    /// preserved if the id was already known.
    pub fn register(&mut self, id: u64, lineage_id: u32, generation: u32) {
        if id == 0 {
            return;
        }
        let rec = self.records.entry(id).or_default();
        rec.lineage_id = lineage_id;
        rec.generation = generation;
    }

    /// Restore one serialized row. Lengths are clamped so a corrupt save file
    /// cannot create an oversized kinship record.
    pub fn insert_record(&mut self, id: u64, mut rec: KinRecord) {
        if id == 0 {
            return;
        }
        rec.normalize();
        self.records.insert(id, rec);
    }

    /// Form a mutual partner bond. Refuses to overwrite an existing different
    /// partner, so a link is never stolen or fabricated by accident.
    pub fn set_partner(&mut self, a: u64, b: u64, day: f64) -> bool {
        if a == 0 || b == 0 || a == b {
            return false;
        }
        let (Some(ra), Some(rb)) = (self.records.get(&a), self.records.get(&b)) else {
            return false;
        };
        if let Some(existing) = ra.partner {
            if existing != b {
                return false;
            }
        }
        if let Some(existing) = rb.partner {
            if existing != a {
                return false;
            }
        }
        if let Some(ra) = self.records.get_mut(&a) {
            ra.partner = Some(b);
            ra.partner_alive = true;
            ra.partner_since_day = day;
        }
        if let Some(rb) = self.records.get_mut(&b) {
            rb.partner = Some(a);
            rb.partner_alive = true;
            rb.partner_since_day = day;
        }
        true
    }

    /// Link one real birth. `parent_a` is the birth parent, `parent_b` a real
    /// co-parent when one exists. Both directions are stored. At most two
    /// parents and [`MAX_CHILDREN`] children are kept per being.
    pub fn record_birth(
        &mut self,
        child: u64,
        parent_a: u64,
        parent_b: Option<u64>,
        lineage_id: u32,
        generation: u32,
    ) {
        if child == 0 || parent_a == 0 || child == parent_a {
            return;
        }
        self.register(child, lineage_id, generation);
        self.link_parent(child, parent_a);
        if let Some(parent_b) = parent_b {
            if parent_b != 0 && parent_b != parent_a && parent_b != child {
                self.link_parent(child, parent_b);
            }
        }
    }

    fn link_parent(&mut self, child: u64, parent: u64) {
        let Some(child_rec) = self.records.get_mut(&child) else {
            return;
        };
        if !child_rec.parents.contains(&parent) && child_rec.parents.len() < MAX_PARENTS {
            child_rec.parents.push(parent);
        }
        let Some(parent_rec) = self.records.get_mut(&parent) else {
            return;
        };
        if parent_rec.children.contains(&child) {
            return;
        }
        if parent_rec.children.len() >= MAX_CHILDREN {
            parent_rec.children.remove(0);
        }
        parent_rec.children.push(child);
    }

    pub fn partner_of(&self, id: u64) -> Option<u64> {
        self.records.get(&id).and_then(|r| r.partner)
    }

    /// Partner id only while that partner is still alive.
    pub fn live_partner(&self, id: u64) -> Option<u64> {
        self.records
            .get(&id)
            .filter(|r| r.partner_alive)
            .and_then(|r| r.partner)
    }

    pub fn partner_alive(&self, id: u64) -> bool {
        self.records.get(&id).is_some_and(|r| r.partner_alive)
    }

    pub fn children_of(&self, id: u64) -> &[u64] {
        self.records
            .get(&id)
            .map(|r| r.children.as_slice())
            .unwrap_or(&[])
    }

    pub fn parents_of(&self, id: u64) -> &[u64] {
        self.records
            .get(&id)
            .map(|r| r.parents.as_slice())
            .unwrap_or(&[])
    }

    /// Living children only (a dead child's row is gone from the registry).
    pub fn living_children(&self, id: u64) -> impl Iterator<Item = u64> + '_ {
        self.children_of(id)
            .iter()
            .copied()
            .filter(|cid| self.records.contains_key(cid))
    }

    pub fn living_children_count(&self, id: u64) -> usize {
        self.living_children(id).count()
    }

    pub fn lineage_of(&self, id: u64) -> Option<u32> {
        self.records.get(&id).map(|r| r.lineage_id)
    }

    /// All living members of a lineage, oldest recorded id first.
    pub fn lineage_members(&self, lineage_id: u32) -> Vec<u64> {
        self.records
            .iter()
            .filter(|(_, r)| r.lineage_id == lineage_id)
            .map(|(id, _)| *id)
            .collect()
    }

    /// Bounded breadth-first descendants of `id` through real child links.
    pub fn descendants_of(&self, id: u64, max: usize) -> Vec<u64> {
        let limit = max.min(MAX_CHILDREN * 32);
        let mut out = Vec::new();
        let mut queue = std::collections::VecDeque::new();
        if let Some(rec) = self.records.get(&id) {
            queue.extend(rec.children.iter().copied());
        }
        let mut seen = BTreeSet::new();
        seen.insert(id);
        while let Some(next) = queue.pop_front() {
            if out.len() >= limit || !seen.insert(next) {
                continue;
            }
            if let Some(rec) = self.records.get(&next) {
                out.push(next);
                queue.extend(rec.children.iter().copied());
            }
        }
        out
    }

    /// Direct kin for a dossier, deduplicated and bounded. Siblings share a
    /// stored parent and are included because they are real links too.
    pub fn relationships(&self, id: u64) -> Vec<KinLink> {
        let Some(rec) = self.records.get(&id) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(MAX_KIN_LINKS);
        if let Some(partner) = rec.partner {
            push_link(&mut out, partner, KinKind::Partner);
        }
        for child in &rec.children {
            push_link(&mut out, *child, KinKind::Child);
        }
        for parent in &rec.parents {
            push_link(&mut out, *parent, KinKind::Parent);
        }
        let parents = rec.parents.clone();
        if !parents.is_empty() {
            for (other_id, other) in &self.records {
                if *other_id == id || out.len() >= MAX_KIN_LINKS {
                    continue;
                }
                if other.parents.iter().any(|p| parents.contains(p)) {
                    push_link(&mut out, *other_id, KinKind::Sibling);
                }
            }
        }
        out
    }

    pub fn is_kin(&self, a: u64, b: u64) -> bool {
        if a == 0 || b == 0 || a == b {
            return false;
        }
        let Some(ra) = self.records.get(&a) else {
            return false;
        };
        if ra.partner == Some(b)
            || ra.children.contains(&b)
            || ra.parents.contains(&b)
        {
            return true;
        }
        let Some(rb) = self.records.get(&b) else {
            return false;
        };
        rb.children.contains(&a)
            || rb.parents.contains(&a)
            || ra.parents.iter().any(|p| rb.parents.contains(p))
    }

    /// Called when a citizen really dies. Drops the dead row and marks the
    /// survivor widowed. Child/parent history already stored on other rows is
    /// left intact: it is a true historical link, not a fabricated one.
    pub fn remove(&mut self, id: u64) {
        let Some(dead) = self.records.remove(&id) else {
            return;
        };
        if let Some(partner) = dead.partner {
            if let Some(rec) = self.records.get_mut(&partner) {
                if rec.partner == Some(id) {
                    rec.partner_alive = false;
                }
            }
        }
    }

    /// Reconcile the registry with the authoritative living population after a
    /// load or a large cohort removal. Missing records are registered without
    /// links; stale records are dropped; widowhood flags are revalidated.
    pub fn ensure_living(&mut self, living: &[(u64, u32, u32)]) {
        let ids: BTreeSet<u64> = living.iter().map(|(id, _, _)| *id).collect();
        self.records.retain(|id, _| ids.contains(id));
        for (id, lineage, generation) in living {
            let rec = self.records.entry(*id).or_default();
            rec.lineage_id = *lineage;
            rec.generation = *generation;
        }
        let alive: BTreeSet<u64> = self.records.keys().copied().collect();
        for rec in self.records.values_mut() {
            if let Some(partner) = rec.partner {
                rec.partner_alive = rec.partner_alive && alive.contains(&partner);
            }
            rec.normalize();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partners_and_children_are_mutual() {
        let mut fam = FamilyRegistry::new();
        for id in 1..=4 {
            fam.register(id, 10 + id as u32, 1);
        }
        assert!(fam.set_partner(1, 2, 12.0));
        assert_eq!(fam.partner_of(1), Some(2));
        assert_eq!(fam.live_partner(2), Some(1));

        fam.record_birth(3, 1, Some(2), 11, 2);
        fam.record_birth(4, 1, Some(2), 11, 2);
        assert_eq!(fam.children_of(1), &[3, 4]);
        assert_eq!(fam.children_of(2), &[3, 4]);
        assert_eq!(fam.parents_of(3), &[1, 2]);
        assert_eq!(fam.parents_of(4), &[1, 2]);

        assert_eq!(fam.lineage_of(3), Some(11));
        // The parent and both children share the lineage.
        assert_eq!(fam.lineage_members(11), vec![1, 3, 4]);
        assert_eq!(fam.descendants_of(1, 16), vec![3, 4]);
        assert!(fam.is_kin(1, 3));
        assert!(fam.is_kin(3, 4), "siblings share a real parent");
        assert!(!fam.is_kin(1, 99));
    }

    #[test]
    fn child_and_parent_lists_are_bounded() {
        let mut fam = FamilyRegistry::new();
        fam.register(1, 7, 1);
        for id in 100..120 {
            fam.register(id, 7, 2);
            fam.record_birth(id, 1, None, 7, 2);
        }
        assert_eq!(fam.children_of(1).len(), MAX_CHILDREN);
        // Newest links are kept.
        assert_eq!(*fam.children_of(1).last().unwrap(), 119);

        let mut child = KinRecord::default();
        for parent in 1..=10 {
            child.parents.push(parent);
        }
        fam.insert_record(500, child);
        assert_eq!(fam.parents_of(500).len(), MAX_PARENTS);
    }

    #[test]
    fn death_marks_widow_and_removes_only_the_dead_row() {
        let mut fam = FamilyRegistry::new();
        fam.register(1, 1, 1);
        fam.register(2, 2, 1);
        fam.register(3, 1, 2);
        fam.set_partner(1, 2, 5.0);
        fam.record_birth(3, 1, Some(2), 1, 2);

        fam.remove(1);
        assert!(fam.record(1).is_none());
        assert_eq!(fam.partner_of(2), Some(1));
        assert!(!fam.partner_alive(2));
        assert_eq!(fam.live_partner(2), None);
        // The child still knows its parent id and lineage.
        assert!(fam.parents_of(3).contains(&1));
        assert_eq!(fam.lineage_of(3), Some(1));
    }

    #[test]
    fn ensure_living_prunes_stale_rows_and_keeps_links_by_id() {
        let mut fam = FamilyRegistry::new();
        fam.register(1, 1, 1);
        fam.register(2, 1, 1);
        fam.register(9, 9, 1);
        fam.set_partner(1, 2, 1.0);
        fam.record_birth(9, 1, Some(2), 1, 2);

        // Simulate an LOD reorder: only id stability matters.
        fam.ensure_living(&[(2, 1, 1), (1, 1, 1), (7, 5, 3)]);
        assert_eq!(fam.len(), 3);
        assert_eq!(fam.partner_of(1), Some(2));
        assert!(fam.partner_alive(1));
        assert!(fam.record(7).is_some());
        assert!(fam.record(9).is_none());
        assert_eq!(fam.lineage_members(5), vec![7]);
    }

    #[test]
    fn relationships_are_bounded_and_labelled() {
        let mut fam = FamilyRegistry::new();
        fam.register(1, 1, 1);
        fam.register(2, 2, 1);
        fam.register(3, 1, 2);
        fam.register(4, 1, 2);
        fam.set_partner(1, 2, 1.0);
        fam.record_birth(3, 1, Some(2), 1, 2);
        fam.record_birth(4, 1, Some(2), 1, 2);

        let rel = fam.relationships(1);
        assert!(rel.len() <= MAX_KIN_LINKS);
        assert!(rel.iter().any(|l| l.id == 2 && l.kind == KinKind::Partner));
        assert!(rel.iter().any(|l| l.id == 3 && l.kind == KinKind::Child));
        assert!(rel.iter().any(|l| l.id == 4 && l.kind == KinKind::Child));

        let child_rel = fam.relationships(3);
        assert!(child_rel.iter().any(|l| l.id == 1 && l.kind == KinKind::Parent));
        assert!(child_rel.iter().any(|l| l.id == 4 && l.kind == KinKind::Sibling));
    }

    #[test]
    fn pregnancy_needs_real_gestation_and_enforces_couple_cooldown() {
        let mut reg = PregnancyRegistry::new();
        assert!(HUMAN_GESTATION_DAYS > 1.0, "gestation must span real days");
        assert!(BIRTH_COOLDOWN_DAYS > HUMAN_GESTATION_DAYS);

        // A couple conceives on day 100 and the child is not due immediately.
        assert!(reg.conceive(1, Some(2), 100.0, 10.0, 20.0, Some(7), Some(3)));
        assert_eq!(reg.len(), 1);
        assert!(reg.due(1, 100.0).is_none());
        assert!(reg.due(1, 100.0 + HUMAN_GESTATION_DAYS as f64 * 0.5).is_none());
        assert!(!reg.can_conceive(1, Some(2), 101.0), "no overlapping pregnancy");
        assert!(
            !reg.can_conceive(3, Some(2), 101.0),
            "the partner is already expecting"
        );

        let due = 100.0 + HUMAN_GESTATION_DAYS as f64;
        let born = reg.due(1, due).expect("real due day");
        assert_eq!(born.parent_b, Some(2));
        assert_eq!(reg.complete(1, due).map(|p| p.parent_a), Some(1));
        assert_eq!(reg.total_completed_births, 1);
        assert!(reg.pregnancy_of(1).is_none());

        // The same couple must wait out the spacing interval.
        assert!(!reg.can_conceive(1, Some(2), due + 1.0));
        assert!(
            reg.can_conceive(1, Some(2), due + BIRTH_COOLDOWN_DAYS as f64),
            "cooldown expires"
        );
        // A different partner does not bypass the mother's recovery.
        assert!(!reg.can_conceive(1, Some(9), due + 1.0));
    }

    #[test]
    fn dead_parent_drops_pregnancy_and_registry_stays_bounded() {
        let mut reg = PregnancyRegistry::new();
        assert!(reg.conceive(11, Some(12), 0.0, 1.0, 2.0, None, None));
        reg.remove(12);
        // The carrying parent keeps the pregnancy; the partner id just has no
        // surviving link. Killing the carrying parent drops the row.
        assert!(reg.pregnancy_of(11).is_some());
        reg.remove(11);
        assert!(reg.is_empty());

        for id in 1..=(MAX_PREGNANCIES as u64 * 2) {
            reg.conceive(id, Some(id + 10_000), 500.0, 0.0, 0.0, None, None);
        }
        assert!(reg.len() <= MAX_PREGNANCIES);
    }
}
