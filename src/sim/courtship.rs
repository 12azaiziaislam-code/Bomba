//! Courtship, mating and birth presentation.
//!
//! This is a bounded, in-memory *presentation* layer recorded by the real
//! reproduction paths (`beings` conception and `fauna` breeding). For humans a
//! pair is recorded when the couple conceives, lives for several simulated days
//! and follows the two real beings; the child itself is only created later by
//! the gestation registry. Animal pairs are recorded at the actual breeding
//! event. The renderer reads the pairs to draw a ring/hearts around the two
//! normal citizen sprites and then a birth burst. Active pairs, their phases
//! and timers, the pending birth flashes and the deterministic seed source are
//! persisted from `WORLD_VERSION` 10 on; older saves start empty.
//!
//! All advancement is a pure function of the pair's total duration and the
//! elapsed simulated days; the small `seed` values are produced by a local
//! deterministic xorshift, so replaying the same world produces the same
//! animation ordering.

use crate::sim::fauna::Species;
use crate::sim::planet::GRID_W;

/// Shortest signed horizontal delta on the toroidal map, in tiles.
#[inline]
fn wrap_dx(dx: f32) -> f32 {
    let w = GRID_W as f32;
    (dx + w * 0.5).rem_euclid(w) - w * 0.5
}

/// Hard cap on concurrent courting pairs. Beyond this new pairs are dropped
/// rather than evicting animation that is already on screen.
pub const MAX_PAIRS: usize = 128;
/// Hard cap on concurrent birth flashes.
pub const MAX_BURSTS: usize = 96;
/// Human courtship runs for 2.5 simulated days (~260 real days on the
/// compressed clock) before the pair settles. It is shorter than gestation, so
/// the child appears after the courtship has ended rather than during it.
pub const HUMAN_COURTSHIP_DAYS: f32 = 2.5;
/// Animal courtship is a little shorter; herd births are frequent.
pub const ANIMAL_COURTSHIP_DAYS: f32 = 1.4;
/// A birth flash lives for a fraction of a day and then expires.
pub const BIRTH_FLASH_DAYS: f32 = 0.40;

/// Who is courting. The renderer uses this to pick silhouettes and tints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairKind {
    Human,
    Animal(Species),
}

impl PairKind {
    #[inline]
    pub fn is_human(self) -> bool {
        matches!(self, PairKind::Human)
    }

    #[inline]
    pub fn species(self) -> Option<Species> {
        match self {
            PairKind::Human => None,
            PairKind::Animal(sp) => Some(sp),
        }
    }
}

/// One courting pair. `phase` is the normalized progress (0 at the start, 1 at
/// the end of the courtship) and `days_left` counts down. `ax..by` are the two
/// participants' live positions, refreshed every tick from the real beings, so
/// the renderer never has to invent a place for them.
#[derive(Clone, Copy, Debug)]
pub struct CourtingPair {
    pub a_id: u64,
    pub b_id: u64,
    pub kind: PairKind,
    /// Pair midpoint. Updated together with the individual positions.
    pub x: f32,
    pub y: f32,
    pub ax: f32,
    pub ay: f32,
    pub bx: f32,
    pub by: f32,
    pub phase: f32,
    pub days_left: f32,
    pub seed: u32,
    /// Total duration, kept so `phase` can be derived without drift.
    pub duration: f32,
    /// True when the pair is recorded at a birth (animal breeding and the
    /// legacy human presentation path). Human conception courtships end
    /// silently and the real birth later emits its own flash.
    pub ends_in_birth: bool,
}

impl CourtingPair {
    /// Re-derive progress from the remaining lifetime. Pure and drift-free so
    /// the renderer and tests agree at any frame rate.
    #[inline]
    pub fn progress(&self) -> f32 {
        if self.duration <= 0.0 {
            1.0
        } else {
            (1.0 - self.days_left / self.duration).clamp(0.0, 1.0)
        }
    }
}

/// Body-level pose for one member of a human courtship. The renderer applies
/// this to the *real* citizen sprite, so the couple steps toward each other,
/// faces the partner and leans into an embrace instead of standing still under
/// static hearts.
#[derive(Clone, Copy, Debug)]
pub struct CourtshipPose {
    /// -1 facing west, +1 facing east.
    pub face: f32,
    /// Visual offset toward the partner, in world tiles.
    pub toward_x: f32,
    pub toward_y: f32,
    /// Small vertical bob, in world tiles.
    pub bob: f32,
    /// 0..1 weight of the hand-holding/embrace phase.
    pub embrace: f32,
    /// 0..1 weight of the forehead-touch phase.
    pub kiss: f32,
    pub phase: f32,
    pub partner_x: f32,
    pub partner_y: f32,
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A short birth flash at the place a pair was recorded.
#[derive(Clone, Copy, Debug)]
pub struct BirthFlash {
    pub kind: PairKind,
    pub x: f32,
    pub y: f32,
    /// Elapsed days since the flash started.
    pub age: f32,
    pub seed: u32,
}

impl BirthFlash {
    #[inline]
    pub fn progress(&self) -> f32 {
        (self.age / BIRTH_FLASH_DAYS).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn alive(&self) -> bool {
        self.age < BIRTH_FLASH_DAYS
    }
}

/// Bounded courtship/birth animation state. Cheap to clone, never saved.
#[derive(Clone, Debug)]
pub struct CourtshipSystem {
    pairs: Vec<CourtingPair>,
    bursts: Vec<BirthFlash>,
    /// Deterministic seed source. Only consumed when a pair is recorded, so
    /// the sequence of recorded pairs is replay-stable.
    seed_state: u64,
    pub total_courtships: u64,
    pub total_birth_flashes: u64,
}

impl Default for CourtshipSystem {
    fn default() -> Self {
        Self::new(0)
    }
}

impl CourtshipSystem {
    pub fn new(world_seed: u64) -> Self {
        Self {
            pairs: Vec::with_capacity(MAX_PAIRS),
            bursts: Vec::with_capacity(MAX_BURSTS),
            seed_state: world_seed ^ 0x9E37_79B9_7F4A_7C15,
            total_courtships: 0,
            total_birth_flashes: 0,
        }
    }

    /// Deterministic xorshift64* step. Never uses wall-clock time or OS RNG.
    fn next_seed(&mut self) -> u32 {
        let mut x = self.seed_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.seed_state = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    /// Record a human courtship that ends in a birth flash. Kept for the few
    /// legacy/presentation paths that record a pair at the birth moment.
    pub fn record_human(&mut self, a_id: u64, b_id: u64, x: f32, y: f32) -> bool {
        let seed = self.next_seed();
        self.record(CourtingPair {
            a_id,
            b_id,
            kind: PairKind::Human,
            x,
            y,
            ax: x,
            ay: y,
            bx: x,
            by: y,
            phase: 0.0,
            days_left: HUMAN_COURTSHIP_DAYS,
            seed,
            duration: HUMAN_COURTSHIP_DAYS,
            ends_in_birth: true,
        })
    }

    /// Start a real human courtship at conception. It lasts several simulated
    /// days, follows the couple and ends silently: the child appears only
    /// after the actual gestation, when the birth flash is emitted.
    pub fn begin_human_courtship(
        &mut self,
        a_id: u64,
        b_id: u64,
        x: f32,
        y: f32,
    ) -> bool {
        let seed = self.next_seed();
        self.record(CourtingPair {
            a_id,
            b_id,
            kind: PairKind::Human,
            x,
            y,
            ax: x,
            ay: y,
            bx: x,
            by: y,
            phase: 0.0,
            days_left: HUMAN_COURTSHIP_DAYS,
            seed,
            duration: HUMAN_COURTSHIP_DAYS,
            ends_in_birth: false,
        })
    }

    /// Refresh a live pair's positions from the real beings. Returns false when
    /// the pair is not currently recorded, so a dead or separated pair can be
    /// cleaned up by the caller.
    pub fn track_human(&mut self, a_id: u64, b_id: u64, ax: f32, ay: f32, bx: f32, by: f32) -> bool {
        if !ax.is_finite() || !ay.is_finite() || !bx.is_finite() || !by.is_finite() {
            return false;
        }
        let Some(pair) = self
            .pairs
            .iter_mut()
            .find(|p| p.kind.is_human() && p.a_id == a_id && p.b_id == b_id)
        else {
            return false;
        };
        pair.ax = ax;
        pair.ay = ay;
        pair.bx = bx;
        pair.by = by;
        // Midpoint on the wrapped map, never across the seam.
        pair.x = (ax + wrap_dx(bx - ax) * 0.5).rem_euclid(GRID_W as f32);
        pair.y = (ay + by) * 0.5;
        true
    }

    /// Body pose for a human participant. Returns `None` for anybody who is
    /// not in a recorded human pair. Pure function of the pair state.
    pub fn pose_for(&self, id: u64) -> Option<CourtshipPose> {
        let pair = self
            .pairs
            .iter()
            .find(|p| p.kind.is_human() && (p.a_id == id || p.b_id == id))?;
        self.pose_for_pair(pair, id)
    }

    /// Pose for one participant of a pair the caller already selected. The
    /// renderer builds a per-frame id -> pose lookup once instead of scanning
    /// the pair list for every citizen.
    pub fn pose_for_pair(&self, pair: &CourtingPair, id: u64) -> Option<CourtshipPose> {
        if !pair.kind.is_human() || (pair.a_id != id && pair.b_id != id) {
            return None;
        }
        let is_a = pair.a_id == id;
        let (sx, sy, px, py) = if is_a {
            (pair.ax, pair.ay, pair.bx, pair.by)
        } else {
            (pair.bx, pair.by, pair.ax, pair.ay)
        };
        let dx = wrap_dx(px - sx);
        let dy = py - sy;
        let dist = (dx * dx + dy * dy).sqrt();
        let (nx, ny) = if dist > 1e-4 {
            (dx / dist, dy / dist)
        } else {
            (0.0, 0.0)
        };
        let phase = pair.progress();
        let approach = smoothstep(0.0, 0.22, phase);
        let embrace = smoothstep(0.38, 0.68, phase);
        let kiss = smoothstep(0.68, 0.88, phase);
        let leave = smoothstep(0.92, 1.0, phase);
        // Two people cannot occupy one tile; cap the visual step so the
        // sprites approach each other without merging into one silhouette.
        let amount = (0.04 + 0.20 * approach + 0.10 * embrace - 0.09 * leave)
            .clamp(0.0, 0.30)
            .min(dist * 0.32);
        let sway = ((phase * std::f32::consts::TAU * 3.0)
            + seed_unit(pair.seed, if is_a { 11 } else { 29 }) * std::f32::consts::TAU)
            .sin()
            * 0.012
            * (1.0 - embrace);
        Some(CourtshipPose {
            face: if dx >= 0.0 { 1.0 } else { -1.0 },
            toward_x: nx * amount,
            toward_y: ny * amount + sway,
            bob: ((phase * std::f32::consts::TAU * 2.0)
                + seed_unit(pair.seed, 7) * std::f32::consts::TAU)
                .sin()
                * 0.018
                * (1.0 - 0.7 * embrace),
            embrace,
            kiss,
            phase,
            partner_x: px,
            partner_y: py,
        })
    }

    /// Keep recorded animal celebrations attached to the real herd. A pair
    /// whose members died, despawned or moved out of the active cohort is
    /// removed, so a heart can never linger over empty ground.
    pub fn follow_animals(&mut self, ids: &[u64], xs: &[f32], ys: &[f32]) {
        let mut i = 0;
        while i < self.pairs.len() {
            if self.pairs[i].kind.is_human() {
                i += 1;
                continue;
            }
            let a = self.pairs[i].a_id;
            let b = self.pairs[i].b_id;
            let ia = ids.iter().position(|&id| id == a);
            let ib = ids
                .iter()
                .position(|&id| id == b)
                .or_else(|| if a == b { ia } else { None });
            match (ia, ib) {
                (Some(ia), Some(ib)) => {
                    let pair = &mut self.pairs[i];
                    pair.ax = xs[ia];
                    pair.ay = ys[ia];
                    pair.bx = xs[ib];
                    pair.by = ys[ib];
                    // Anchor the celebration to the mother, not to the empty
                    // midpoint between two animals that may be tiles apart.
                    pair.x = pair.ax;
                    pair.y = pair.ay;
                    i += 1;
                }
                _ => {
                    self.pairs.remove(i);
                }
            }
        }
    }

    /// End a courtship without a birth (partner died, pair separated for good).
    pub fn end_human(&mut self, a_id: u64, b_id: u64) {
        self.pairs
            .retain(|p| !(p.kind.is_human() && p.a_id == a_id && p.b_id == b_id));
    }

    /// True when this citizen is currently part of a recorded courtship. The
    /// renderer uses it to keep both partners out of the crowd culling pass.
    pub fn is_courting(&self, id: u64) -> bool {
        self.pairs
            .iter()
            .any(|p| p.kind.is_human() && (p.a_id == id || p.b_id == id))
    }

    pub fn is_courting_between(&self, a: u64, b: u64) -> bool {
        self.pairs.iter().any(|p| {
            p.kind.is_human()
                && ((p.a_id == a && p.b_id == b) || (p.a_id == b && p.b_id == a))
        })
    }

    /// Record an animal courtship at a real breeding event.
    pub fn record_animal(
        &mut self,
        a_id: u64,
        b_id: u64,
        species: Species,
        x: f32,
        y: f32,
    ) -> bool {
        let seed = self.next_seed();
        self.record(CourtingPair {
            a_id,
            b_id,
            kind: PairKind::Animal(species),
            x,
            y,
            ax: x,
            ay: y,
            bx: x,
            by: y,
            phase: 0.0,
            days_left: ANIMAL_COURTSHIP_DAYS,
            seed,
            duration: ANIMAL_COURTSHIP_DAYS,
            // Animals give birth immediately at the recorded event. The pair
            // is a short family celebration that follows the live herd; it
            // must not emit a second, delayed "birth" on empty ground.
            ends_in_birth: false,
        })
    }

    fn record(&mut self, pair: CourtingPair) -> bool {
        if !pair.x.is_finite() || !pair.y.is_finite() {
            return false;
        }
        if self.pairs.len() >= MAX_PAIRS {
            return false;
        }
        self.pairs.push(pair);
        self.total_courtships += 1;
        true
    }

    /// Directly add a birth flash. The same flash is emitted automatically when
    /// a recorded pair reaches the end of its courtship.
    pub fn birth_burst(&mut self, x: f32, y: f32, kind: PairKind) -> bool {
        if !x.is_finite() || !y.is_finite() {
            return false;
        }
        if self.bursts.len() >= MAX_BURSTS {
            // Drop the oldest flash; a burst is a short effect, so the newest
            // event is the one a player should see.
            self.bursts.remove(0);
        }
        let seed = self.next_seed();
        self.bursts.push(BirthFlash {
            kind,
            x,
            y,
            age: 0.0,
            seed,
        });
        self.total_birth_flashes += 1;
        true
    }

    /// Advance the sequence. Expired courtships become birth flashes; flashes
    /// age out. Deterministic for a given dt and recording order.
    pub fn step(&mut self, dt_days: f32) {
        if !dt_days.is_finite() || dt_days <= 0.0 {
            return;
        }
        // Age existing flashes first so a flash born this tick is not aged by
        // the same dt and dropped before it can be seen.
        for burst in &mut self.bursts {
            burst.age += dt_days;
        }
        self.bursts.retain(BirthFlash::alive);

        // Age in place, collecting the pairs that reached the birth moment.
        let mut born: Vec<(f32, f32, PairKind, u32)> = Vec::new();
        for pair in &mut self.pairs {
            pair.days_left -= dt_days;
            pair.phase = pair.progress();
            if pair.days_left <= 0.0 && pair.ends_in_birth {
                born.push((pair.x, pair.y, pair.kind, pair.seed));
            }
        }
        // A human conception courtship ends silently; its child is born later,
        // when the gestation registry says so and the birth flash is emitted.
        self.pairs.retain(|p| p.days_left > 0.0);

        for (x, y, kind, seed) in born {
            if self.bursts.len() >= MAX_BURSTS {
                self.bursts.remove(0);
            }
            self.bursts.push(BirthFlash {
                kind,
                x,
                y,
                age: 0.0,
                seed,
            });
            self.total_birth_flashes += 1;
        }
    }

    #[inline]
    pub fn active(&self) -> &[CourtingPair] {
        &self.pairs
    }

    #[inline]
    pub fn active_bursts(&self) -> &[BirthFlash] {
        &self.bursts
    }

    /// Deterministic animation seed source, persisted so a loaded world
    /// continues the same sequence instead of restarting it.
    #[inline]
    pub fn seed_state(&self) -> u64 {
        self.seed_state
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Number of courting pairs whose center lies within `r` tiles of `(x, y)`.
    /// Used by tests and by the inspector to describe nearby family life.
    pub fn near(&self, x: f32, y: f32, r: f32) -> usize {
        let r2 = r * r;
        self.pairs
            .iter()
            .filter(|p| {
                let dx = p.x - x;
                let dy = p.y - y;
                dx * dx + dy * dy <= r2
            })
            .count()
    }

    pub fn clear(&mut self) {
        self.pairs.clear();
        self.bursts.clear();
    }

    /// Rebuild the animation state from a checkpoint. Restored vectors keep
    /// only the newest `MAX_PAIRS`/`MAX_BURSTS` rows, and the saved seed source
    /// keeps future animation ordering replay-stable.
    pub fn restore(
        mut pairs: Vec<CourtingPair>,
        mut bursts: Vec<BirthFlash>,
        seed_state: u64,
        total_courtships: u64,
        total_birth_flashes: u64,
    ) -> Self {
        if pairs.len() > MAX_PAIRS {
            let excess = pairs.len() - MAX_PAIRS;
            pairs.drain(..excess);
        }
        if bursts.len() > MAX_BURSTS {
            let excess = bursts.len() - MAX_BURSTS;
            bursts.drain(..excess);
        }
        Self {
            pairs,
            bursts,
            seed_state,
            total_courtships,
            total_birth_flashes,
        }
    }
}

// --- Pure, deterministic animation helpers --------------------------------
//
// Kept here (not in the renderer) so both the painter and the tests use the
// exact same math and so `cargo test courtship` covers them.

/// Deterministic 0..1 hash of a seed and a salt.
#[inline]
pub fn seed_unit(seed: u32, salt: u32) -> f32 {
    let mut x = (seed as u64) | ((salt as u64) << 32);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    (x & 0xFFFF) as f32 / 65_535.0
}

/// Heart scale oscillation in roughly `0.85..1.15`. Pure function of time and
/// seed; stable across frames and independent of frame rate.
#[inline]
pub fn heart_pulse(anim_time: f32, seed: u32) -> f32 {
    let phase = anim_time * 5.2 + seed_unit(seed, 7) * std::f32::consts::TAU;
    1.0 + 0.15 * phase.sin()
}

/// Slow left/right lean of a courting figure, in `-1..1`.
#[inline]
pub fn dance_lean(anim_time: f32, seed: u32) -> f32 {
    let phase = anim_time * 1.35 + seed_unit(seed, 3) * std::f32::consts::TAU;
    phase.sin()
}

/// Angle (radians) of the pair's slow circling dance at `progress` (0..1).
#[inline]
pub fn dance_orbit(progress: f32, anim_time: f32, seed: u32) -> f32 {
    progress * std::f32::consts::TAU * 0.75
        + anim_time * 0.55
        + seed_unit(seed, 11) * std::f32::consts::TAU
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recorded_pair_expires_into_a_birth_flash() {
        let mut c = CourtshipSystem::new(42);
        assert!(c.record_human(1, 2, 100.0, 100.0));
        assert_eq!(c.len(), 1);
        assert_eq!(c.near(100.0, 100.0, 1.0), 1);
        assert_eq!(c.near(140.0, 100.0, 1.0), 0);
        assert_eq!(c.active_bursts().len(), 0);

        c.step(HUMAN_COURTSHIP_DAYS * 0.5);
        assert_eq!(c.len(), 1);
        let phase = c.active()[0].phase;
        assert!((phase - 0.5).abs() < 0.01, "phase {phase}");

        c.step(HUMAN_COURTSHIP_DAYS * 0.5 + 0.01);
        assert!(c.is_empty(), "pair should expire at the birth moment");
        assert_eq!(c.active_bursts().len(), 1);
        assert_eq!(c.total_birth_flashes, 1);

        // The flash itself is short-lived.
        c.step(BIRTH_FLASH_DAYS + 0.01);
        assert_eq!(c.active_bursts().len(), 0);
    }

    #[test]
    fn courtship_pose_faces_partner_and_closes_distance() {
        let mut c = CourtshipSystem::new(5);
        assert!(c.record_human(1, 2, 10.0, 10.0));
        assert!(c.track_human(1, 2, 10.0, 10.0, 14.0, 10.0));
        let early = c.pose_for(1).expect("pair pose");
        assert!(early.face > 0.5, "left partner must face east");
        assert!(early.toward_x > 0.0, "partner must step toward the middle");
        assert!(early.embrace < 0.1, "no embrace at the start");
        let other = c.pose_for(2).expect("pair pose");
        assert!(other.face < -0.5, "right partner must face west");
        assert!(other.toward_x < 0.0);

        c.step(HUMAN_COURTSHIP_DAYS * 0.6);
        assert!(c.track_human(1, 2, 10.0, 10.0, 14.0, 10.0));
        let mid = c.pose_for(1).expect("pair pose");
        assert!(mid.embrace > 0.5, "mid courtship must embrace");
        assert!(mid.phase > 0.5);

        c.step(HUMAN_COURTSHIP_DAYS * 0.2);
        assert!(c.track_human(1, 2, 10.0, 10.0, 14.0, 10.0));
        let kiss = c.pose_for(1).expect("forehead pose");
        assert!(kiss.kiss > 0.5, "late courtship must reach the forehead touch");
        assert!(kiss.embrace > 0.5);
    }

    #[test]
    fn ending_a_courtship_removes_both_poses() {
        let mut c = CourtshipSystem::new(3);
        assert!(c.record_human(7, 8, 4.0, 4.0));
        assert!(c.pose_for(7).is_some());
        c.end_human(7, 8);
        assert!(c.pose_for(7).is_none());
        assert!(c.pose_for(8).is_none());
        assert!(!c.is_courting(7));
        assert!(c.active_bursts().is_empty());
    }

    #[test]
    fn animal_pair_follows_the_herd_and_never_emits_a_delayed_birth() {
        let mut c = CourtshipSystem::new(9);
        assert!(c.record_animal(10, 11, Species::Deer, 20.0, 20.0));
        c.step(ANIMAL_COURTSHIP_DAYS + 0.1);
        assert_eq!(
            c.active_bursts().len(),
            0,
            "an animal birth is immediate; the pair must not fake a second one"
        );
        assert!(c.active().is_empty());

        assert!(c.record_animal(20, 21, Species::Wolf, 30.0, 30.0));
        c.follow_animals(&[20, 21], &[31.0, 35.0], &[30.0, 34.0]);
        let pair = c.active().last().expect("tracked pair");
        // Anchor on the mother, not the empty midpoint.
        assert!((pair.x - 31.0).abs() < 1e-4);
        assert!((pair.y - 30.0).abs() < 1e-4);

        // Either parent disappearing removes the marker instead of leaving a
        // heart over empty ground.
        c.follow_animals(&[20], &[31.0], &[30.0]);
        assert!(!c.active().iter().any(|p| p.a_id == 20));
    }

    #[test]
    fn pair_markers_use_the_shortest_wrapped_path() {
        let mut c = CourtshipSystem::new(77);
        assert!(c.begin_human_courtship(1, 2, 1270.0, 100.0));
        assert!(c.track_human(1, 2, 1270.0, 100.0, 5.0, 100.0));
        let pair = &c.active()[0];
        // 15 tiles east across the seam, not 1,265 tiles west.
        assert!((pair.x - 1277.5).abs() < 1e-4, "midpoint {}", pair.x);
        let pose = c.pose_for(1).expect("pose");
        assert!(pose.face > 0.5, "partner is east across the seam");
        assert!(pose.toward_x > 0.0);
    }

    #[test]
    fn animal_and_human_courtship_durations_differ_but_stay_short() {
        let mut c = CourtshipSystem::new(7);
        c.record_animal(10, 11, Species::Deer, 20.0, 30.0);
        c.record_human(12, 13, 40.0, 50.0);
        assert_eq!(c.len(), 2);
        assert!((c.active()[0].days_left - ANIMAL_COURTSHIP_DAYS).abs() < 1e-6);
        assert!((c.active()[1].days_left - HUMAN_COURTSHIP_DAYS).abs() < 1e-6);
        assert!(ANIMAL_COURTSHIP_DAYS <= HUMAN_COURTSHIP_DAYS);
    }

    #[test]
    fn pair_capacity_is_bounded() {
        let mut c = CourtshipSystem::new(1);
        for i in 0..(MAX_PAIRS as u64 * 3) {
            c.record_human(i, i + 1, (i % 64) as f32, 10.0);
        }
        assert_eq!(c.len(), MAX_PAIRS);
        assert_eq!(c.active().len(), MAX_PAIRS);

        // Bursts are bounded too, even when requested directly.
        for i in 0..(MAX_BURSTS as u32 * 2) {
            c.birth_burst(i as f32, 0.0, PairKind::Human);
        }
        assert_eq!(c.active_bursts().len(), MAX_BURSTS);
    }

    #[test]
    fn step_is_deterministic_and_ignores_non_positive_dt() {
        let mut a = CourtshipSystem::new(99);
        let mut b = CourtshipSystem::new(99);
        for i in 0..8 {
            a.record_animal(i, i + 1, Species::Wolf, i as f32, 4.0);
            b.record_animal(i, i + 1, Species::Wolf, i as f32, 4.0);
        }
        a.step(0.0);
        a.step(-1.0);
        assert_eq!(a.len(), 8);
        for _ in 0..4 {
            a.step(0.5);
            b.step(0.5);
        }
        assert_eq!(a.len(), b.len());
        assert_eq!(a.active_bursts().len(), b.active_bursts().len());
        for (pa, pb) in a.active().iter().zip(b.active()) {
            assert_eq!(pa.seed, pb.seed);
            assert_eq!(pa.phase.to_bits(), pb.phase.to_bits());
            assert_eq!(pa.days_left.to_bits(), pb.days_left.to_bits());
        }
    }

    #[test]
    fn real_fauna_breeding_records_and_expires_a_courtship() {
        let mut sim = crate::sim::Simulation::new_fresh(0xC0FF_EE12);
        let n = sim.fauna.active_len();
        assert!(n > 0, "fresh world should have fauna");
        for i in 0..n {
            sim.fauna.age_days[i] = 24.0;
            sim.fauna.energy[i] = sim.fauna.max_energy[i];
        }
        let births_before = sim.fauna.total_births;
        sim.fauna.step(
            &mut sim.planet,
            0.25,
            sim.max_population,
            &mut sim.courtship,
        );

        assert!(
            sim.fauna.total_births > births_before,
            "setup should produce real juvenile births"
        );
        assert!(
            sim.courtship.total_courtships > 0,
            "a real breeding event must record a courtship"
        );
        assert!(sim.courtship.len() <= MAX_PAIRS);
        assert!(sim.courtship.active().iter().all(|p| p.kind.species().is_some()));

        // The birth flash is immediate; the pair is only a celebration that
        // follows the herd and must not emit a second, delayed "birth".
        assert!(
            !sim.courtship.active_bursts().is_empty(),
            "a real breeding event emits its birth flash immediately"
        );
        sim.courtship.step(ANIMAL_COURTSHIP_DAYS + 0.01);
        assert!(sim.courtship.is_empty());
        // The immediate flash is shorter than the pair and has aged out by now.
        assert!(sim.courtship.active_bursts().is_empty());
        sim.courtship.step(BIRTH_FLASH_DAYS + 0.01);
        assert!(sim.courtship.active_bursts().is_empty());
    }

    #[test]
    fn human_conception_courtship_lasts_days_follows_the_pair_and_ends_silently() {
        let mut c = CourtshipSystem::new(1234);
        assert!(c.begin_human_courtship(7, 8, 10.0, 20.0));
        assert!(c.is_courting(7) && c.is_courting(8));
        assert!(c.is_courting_between(8, 7));
        assert!(!c.is_courting(9));
        let seed = c.active()[0].seed;

        // It survives for several simulated days instead of one frame.
        assert!(HUMAN_COURTSHIP_DAYS >= 2.0);
        c.step(HUMAN_COURTSHIP_DAYS * 0.5);
        assert_eq!(c.len(), 1);
        assert_eq!(c.active()[0].seed, seed);
        let phase = c.active()[0].progress();
        assert!((phase - 0.5).abs() < 0.02, "phase {phase}");

        // The pair is refreshed from the real beings and never teleports:
        // the midpoint and the two participant positions move together.
        assert!(c.track_human(7, 8, 14.0, 24.0, 18.0, 28.0));
        let pair = c.active()[0];
        assert_eq!((pair.ax, pair.ay, pair.bx, pair.by), (14.0, 24.0, 18.0, 28.0));
        assert!((pair.x - 16.0).abs() < 1e-6 && (pair.y - 26.0).abs() < 1e-6);

        c.step(HUMAN_COURTSHIP_DAYS * 0.5 + 0.01);
        assert!(c.is_empty(), "courtship ends after its duration");
        assert!(
            c.active_bursts().is_empty(),
            "a conception courtship must not fake a birth flash"
        );
        assert!(!c.is_courting(7));
    }

    #[test]
    fn human_courtship_advancement_is_deterministic_in_game_time() {
        let mut a = CourtshipSystem::new(77);
        let mut b = CourtshipSystem::new(77);
        a.begin_human_courtship(1, 2, 30.0, 40.0);
        b.begin_human_courtship(1, 2, 30.0, 40.0);
        for _ in 0..12 {
            a.track_human(1, 2, 30.0, 40.0, 31.0, 40.0);
            b.track_human(1, 2, 30.0, 40.0, 31.0, 40.0);
            a.step(0.2);
            b.step(0.2);
        }
        let pa = a.active()[0];
        let pb = b.active()[0];
        assert_eq!(pa.seed, pb.seed);
        assert_eq!(pa.phase.to_bits(), pb.phase.to_bits());
        assert_eq!(pa.days_left.to_bits(), pb.days_left.to_bits());
        assert_eq!(pa.x.to_bits(), pb.x.to_bits());
        // Phase is driven by in-game days, not by wall-clock frames.
        assert!((pa.progress() - (1.0 - pa.days_left / HUMAN_COURTSHIP_DAYS)).abs() < 1e-6);
    }

    #[test]
    fn animation_helpers_are_pure_and_bounded() {
        for seed in [0u32, 1, 7, 0xDEAD_BEEF] {
            for k in 0..20 {
                let t = k as f32 * 0.37;
                assert_eq!(heart_pulse(t, seed).to_bits(), heart_pulse(t, seed).to_bits());
                assert_eq!(dance_lean(t, seed).to_bits(), dance_lean(t, seed).to_bits());
                let p = heart_pulse(t, seed);
                assert!((0.84..=1.16).contains(&p), "pulse {p}");
                let lean = dance_lean(t, seed);
                assert!((-1.0..=1.0).contains(&lean), "lean {lean}");
                let u = seed_unit(seed, k);
                assert!((0.0..=1.0).contains(&u), "unit {u}");
                let o = dance_orbit(0.5, t, seed);
                assert!(o.is_finite());
            }
        }
        // Different seeds should not collapse to the same constant.
        assert_ne!(seed_unit(1, 0).to_bits(), seed_unit(2, 0).to_bits());
    }
}
