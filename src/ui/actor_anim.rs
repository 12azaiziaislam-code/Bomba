//! Pose selection for citizens and wildlife.
//!
//! Every frame index stays inside the four gait cells the atlases store.
//! Direction is a quadrant of the citizen's real heading: south is the
//! authored front, north reads from a dedicated back sheet (back body, back
//! skull and back hair), and east/west read from a dedicated side profile.
//! Feet stay on the same ground rect; nothing here scales the body.
//!
//! [`PoseStabilizer`] adds a short cross-fade when the pose or facing changes
//! (idle <-> walk, work loops, court/kiss, birth/cradle). Walk-frame changes
//! inside one pose never fade, so the four-frame gait stays crisp.

use std::collections::HashMap;

use crate::sim::beings::walk_frame_from_phase;
use crate::sim::civilization::CitizenRole;
use crate::sim::fauna::FaunaState;
use crate::ui::pixel_sprites::ReactionEmote;

const TAU: f32 = std::f32::consts::TAU;

/// Authored sheet faces the camera (south). The other three quadrants are
/// authored sheets of their own, not tints of the front.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Facing4 {
    East,
    South,
    West,
    North,
}

impl Facing4 {
    pub const ALL: [Facing4; 4] = [Facing4::East, Facing4::South, Facing4::West, Facing4::North];

    pub fn flip_x(self) -> bool {
        matches!(self, Facing4::West)
    }

    /// North uses the authored back sheet: back body, back skull and back hair.
    pub fn rear(self) -> bool {
        matches!(self, Facing4::North)
    }

    pub fn side(self) -> bool {
        matches!(self, Facing4::East | Facing4::West)
    }
}

/// Quadrant of a world heading. Non-finite angles fall back to the authored front.
pub fn facing4(angle: f32) -> Facing4 {
    if !angle.is_finite() {
        return Facing4::South;
    }
    let (s, c) = angle.sin_cos();
    if c.abs() >= s.abs() {
        if c >= 0.0 {
            Facing4::East
        } else {
            Facing4::West
        }
    } else if s >= 0.0 {
        Facing4::South
    } else {
        Facing4::North
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CitizenPose {
    Idle,
    Walk,
    Work,
    Carry,
    Farm,
    Build,
    Fight,
    Court,
    Pregnant,
    Birth,
    Child,
    Elder,
    Death,
}

impl CitizenPose {
    pub const ALL: [CitizenPose; 13] = [
        CitizenPose::Idle,
        CitizenPose::Walk,
        CitizenPose::Work,
        CitizenPose::Carry,
        CitizenPose::Farm,
        CitizenPose::Build,
        CitizenPose::Fight,
        CitizenPose::Court,
        CitizenPose::Pregnant,
        CitizenPose::Birth,
        CitizenPose::Child,
        CitizenPose::Elder,
        CitizenPose::Death,
    ];

    /// True for poses that are carried by the four gait cells.
    pub fn is_locomotion(self) -> bool {
        matches!(self, CitizenPose::Walk | CitizenPose::Pregnant)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CitizenAnimInput {
    pub walk_phase: f32,
    pub working: bool,
    pub studying: bool,
    pub carried_mats: f32,
    pub role: CitizenRole,
    pub age_days: f32,
    pub health: f32,
    pub emote: ReactionEmote,
    pub courting: bool,
    pub court_phase: f32,
    pub court_face: f32,
    pub pregnancy: f32,
    /// Real heading in radians. Non-finite values read as the front.
    pub angle: f32,
    /// UI animation clock in seconds. Drives only secondary pose phases
    /// (breathing, tool swing, kiss hold), never gait or outfit selection.
    pub anim_time: f32,
    /// Stable citizen id, used for a per-person phase offset so a crowd does
    /// not breathe and swing in lockstep.
    pub seed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CitizenPoseFrame {
    pub pose: CitizenPose,
    pub frame: u8,
}

/// One resolved sprite pose: which pose, which gait cell, which authored view
/// and an optional secondary phase (idle breath, tool swing, kiss hold).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoseView {
    pub pose: CitizenPose,
    pub frame: u8,
    pub facing: Facing4,
    /// 0 or 1. Idle breath, work up/down, carry contact pair, court kiss.
    pub phase: u8,
}

impl PoseView {
    pub fn new(pose: CitizenPose, frame: u8, facing: Facing4, phase: u8) -> Self {
        Self {
            pose,
            frame: frame.min(3),
            facing,
            phase: phase & 1,
        }
    }

    /// A citizen is travelling when the gait cell is not the planted cell of a
    /// locomotion pose.
    pub fn moving(self) -> bool {
        self.pose.is_locomotion() && self.frame != 0
    }

    /// The portrait keeps the live pose but always shows the readable side of
    /// the citizen: front for most poses, profile for a court/kiss pose.
    pub fn portrait(self) -> Self {
        if matches!(self.pose, CitizenPose::Court) {
            let facing = if self.facing == Facing4::West {
                Facing4::West
            } else {
                Facing4::East
            };
            Self { facing, ..self }
        } else {
            Self {
                facing: Facing4::South,
                ..self
            }
        }
    }
}

/// Travel is a phase that is neither planted nor the two work-shift contacts
/// the simulation writes while a citizen is standing and working.
fn travelling(phase: f32) -> bool {
    if !phase.is_finite() {
        return false;
    }
    let p = phase.rem_euclid(TAU);
    let planted = p < 0.08 || p > TAU - 0.08;
    let work_shift = (p - TAU * 0.51).abs() < 0.08;
    !planted && !work_shift
}

fn gait(phase: f32) -> u8 {
    if travelling(phase) {
        walk_frame_from_phase(phase)
    } else {
        0
    }
}

fn weight_shift(phase: f32) -> u8 {
    if !phase.is_finite() {
        return 0;
    }
    if phase.rem_euclid(TAU) < TAU * 0.5 {
        0
    } else {
        2
    }
}

/// Deterministic per-person phase offset in radians.
fn seed_phase(seed: u64) -> f32 {
    ((seed % 997) as f32) * 0.061_803_4
}

fn breath_phase(anim_time: f32, seed: u64) -> u8 {
    if !anim_time.is_finite() {
        return 0;
    }
    ((anim_time * 1.05 + seed_phase(seed)).sin() >= 0.0) as u8
}

fn work_phase(anim_time: f32, seed: u64) -> u8 {
    if !anim_time.is_finite() {
        return 0;
    }
    ((anim_time * 3.2 + seed_phase(seed)).sin() >= 0.0) as u8
}

/// Pick one pose and one of the four existing walk cells.
/// Life states (death, courtship, birth, pregnancy) win over the job,
/// because those are the body the player is looking at.
pub fn citizen_pose(input: &CitizenAnimInput) -> CitizenPoseFrame {
    let frame_of = |pose: CitizenPose, frame: u8| CitizenPoseFrame {
        pose,
        frame: frame.min(3),
    };
    if !input.health.is_finite() || input.health <= 0.05 {
        return frame_of(CitizenPose::Death, 0);
    }
    if input.courting {
        return frame_of(CitizenPose::Court, 0);
    }
    if input.pregnancy >= 0.85 {
        return frame_of(CitizenPose::Birth, 0);
    }
    if input.pregnancy >= 0.25 {
        return frame_of(CitizenPose::Pregnant, gait(input.walk_phase));
    }
    if input.emote == ReactionEmote::Alert {
        let swing = if weight_shift(input.walk_phase) == 0 {
            1
        } else {
            3
        };
        return frame_of(CitizenPose::Fight, swing);
    }
    if input.working && (input.emote == ReactionEmote::Build || input.role == CitizenRole::Builder)
    {
        return frame_of(CitizenPose::Build, weight_shift(input.walk_phase));
    }
    if input.working
        && (input.emote == ReactionEmote::Harvest || input.role == CitizenRole::Forager)
    {
        return frame_of(CitizenPose::Farm, weight_shift(input.walk_phase));
    }
    if input.working {
        return frame_of(CitizenPose::Work, weight_shift(input.walk_phase));
    }
    if input.studying {
        return frame_of(CitizenPose::Idle, 0);
    }
    if input.carried_mats > 5.0 {
        return frame_of(CitizenPose::Carry, gait(input.walk_phase));
    }
    if input.age_days < 14.0 {
        let pose = if travelling(input.walk_phase) {
            CitizenPose::Walk
        } else {
            CitizenPose::Child
        };
        return frame_of(pose, gait(input.walk_phase));
    }
    if input.age_days >= 170.0 {
        let pose = if travelling(input.walk_phase) {
            CitizenPose::Walk
        } else {
            CitizenPose::Elder
        };
        return frame_of(pose, gait(input.walk_phase));
    }
    if travelling(input.walk_phase) {
        frame_of(CitizenPose::Walk, gait(input.walk_phase))
    } else {
        frame_of(CitizenPose::Idle, 0)
    }
}

/// Resolve the full sprite view: pose, gait cell, authored facing and the
/// secondary phase that selects idle breath, tool swing, carry pair or kiss.
pub fn citizen_view(input: &CitizenAnimInput) -> PoseView {
    let base = citizen_pose(input);
    let facing = if input.courting {
        if input.court_face.is_finite() && input.court_face < 0.0 {
            Facing4::West
        } else {
            Facing4::East
        }
    } else {
        facing4(input.angle)
    };
    let phase = match base.pose {
        CitizenPose::Idle | CitizenPose::Child | CitizenPose::Elder | CitizenPose::Pregnant => {
            breath_phase(input.anim_time, input.seed)
        }
        CitizenPose::Carry => base.frame & 1,
        CitizenPose::Work
        | CitizenPose::Build
        | CitizenPose::Farm
        | CitizenPose::Fight => work_phase(input.anim_time, input.seed),
        CitizenPose::Court => {
            u8::from(input.court_phase.is_finite() && input.court_phase > 0.62)
        }
        _ => 0,
    };
    PoseView::new(base.pose, base.frame, facing, phase)
}

/// How long a pose/facing change is cross-faded. Long enough to read as a
/// transition, short enough that work loops and combat stay responsive.
pub const POSE_BLEND_SECONDS: f32 = 0.14;
/// Two pose switches closer together than this share one blend window.
const POSE_SWITCH_EPSILON: f32 = 0.001;

#[derive(Clone, Copy, Debug)]
struct PoseHold {
    view: PoseView,
    since: f32,
    ghost: Option<PoseView>,
    last_seen: f32,
}

/// Per-citizen pose memory. Only pose/facing changes start a cross-fade; a
/// walk frame, breathing phase or tool-swing phase changes in place.
#[derive(Debug, Default)]
pub struct PoseStabilizer {
    states: HashMap<u64, PoseHold>,
}

impl PoseStabilizer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the current view and, during a transition, the previous view
    /// with its fade weight in `0..1` (1 = fully opaque ghost).
    pub fn resolve(
        &mut self,
        id: u64,
        target: PoseView,
        now: f32,
    ) -> (PoseView, Option<(PoseView, f32)>) {
        if !now.is_finite() {
            return (target, None);
        }
        let state = self.states.entry(id).or_insert(PoseHold {
            view: target,
            since: now,
            ghost: None,
            last_seen: now,
        });
        state.last_seen = now;
        let changed = state.view.pose != target.pose || state.view.facing != target.facing;
        if changed {
            // A rapid second switch restarts the blend from the currently
            // visible pose rather than stacking ghosts.
            if now - state.since > POSE_SWITCH_EPSILON {
                state.ghost = Some(state.view);
                state.since = now;
            }
        }
        state.view = target;
        let ghost = state.ghost.and_then(|prev| {
            let t = ((now - state.since) / POSE_BLEND_SECONDS).clamp(0.0, 1.0);
            if t >= 1.0 {
                None
            } else {
                Some((prev, 1.0 - t))
            }
        });
        if ghost.is_none() {
            state.ghost = None;
        }
        (target, ghost)
    }

    /// Drop citizens that have not been resolved recently, matching the
    /// outfit stabilizer's bounded-memory behaviour.
    pub fn prune(&mut self, now: f32, max_idle_seconds: f32) {
        if !now.is_finite() || !max_idle_seconds.is_finite() {
            return;
        }
        self.states
            .retain(|_, st| now - st.last_seen <= max_idle_seconds);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idle_adult() -> CitizenAnimInput {
        CitizenAnimInput {
            walk_phase: 0.0,
            working: false,
            studying: false,
            carried_mats: 0.0,
            role: CitizenRole::Forager,
            age_days: 40.0,
            health: 1.0,
            emote: ReactionEmote::None,
            courting: false,
            court_phase: 0.0,
            court_face: 1.0,
            pregnancy: 0.0,
            angle: std::f32::consts::FRAC_PI_2,
            anim_time: 0.0,
            seed: 7,
        }
    }

    #[test]
    fn four_headings_cover_every_quadrant() {
        assert_eq!(facing4(0.0), Facing4::East);
        assert_eq!(facing4(std::f32::consts::FRAC_PI_2), Facing4::South);
        assert_eq!(facing4(std::f32::consts::PI), Facing4::West);
        assert_eq!(facing4(-std::f32::consts::FRAC_PI_2), Facing4::North);
        assert!(Facing4::West.flip_x());
        assert!(!Facing4::East.flip_x());
        assert!(Facing4::North.rear());
        assert!(!Facing4::South.rear());
        assert!(Facing4::East.side());
        assert!(!Facing4::North.side());
        assert_eq!(facing4(f32::NAN), Facing4::South);
    }

    #[test]
    fn idle_holds_the_planted_frame_and_a_walk_uses_all_four() {
        let still = citizen_pose(&idle_adult());
        assert_eq!(still.pose, CitizenPose::Idle);
        assert_eq!(still.frame, 0);
        let mut seen = [false; 4];
        for i in 0..4 {
            let mut input = idle_adult();
            input.walk_phase = TAU * (i as f32 + 0.5) / 4.0;
            let pose = citizen_pose(&input);
            assert_eq!(pose.pose, CitizenPose::Walk);
            seen[pose.frame as usize] = true;
        }
        assert!(seen.iter().all(|s| *s));
    }

    #[test]
    fn jobs_courtship_pregnancy_and_death_pick_stable_frames() {
        let mut work = idle_adult();
        work.working = true;
        work.role = CitizenRole::Healer;
        work.walk_phase = TAU * 0.51;
        assert_eq!(citizen_pose(&work).pose, CitizenPose::Work);
        assert_eq!(citizen_pose(&work).frame, 2);

        let mut farm = idle_adult();
        farm.working = true;
        farm.emote = ReactionEmote::Harvest;
        assert_eq!(citizen_pose(&farm).pose, CitizenPose::Farm);

        let mut build = idle_adult();
        build.working = true;
        build.role = CitizenRole::Builder;
        assert_eq!(citizen_pose(&build).pose, CitizenPose::Build);

        let mut carry = idle_adult();
        carry.carried_mats = 8.0;
        assert_eq!(citizen_pose(&carry).pose, CitizenPose::Carry);
        assert_eq!(citizen_pose(&carry).frame, 0);

        let mut fight = idle_adult();
        fight.emote = ReactionEmote::Alert;
        assert_eq!(citizen_pose(&fight).pose, CitizenPose::Fight);
        assert!(matches!(citizen_pose(&fight).frame, 1 | 3));

        let mut court = idle_adult();
        court.courting = true;
        court.court_phase = 0.8;
        court.walk_phase = 1.2;
        assert_eq!(citizen_pose(&court).pose, CitizenPose::Court);
        assert_eq!(citizen_pose(&court).frame, 0);

        let mut pregnant = idle_adult();
        pregnant.pregnancy = 0.5;
        assert_eq!(citizen_pose(&pregnant).pose, CitizenPose::Pregnant);
        pregnant.pregnancy = 0.9;
        assert_eq!(citizen_pose(&pregnant).pose, CitizenPose::Birth);
        assert_eq!(citizen_pose(&pregnant).frame, 0);

        let mut child = idle_adult();
        child.age_days = 4.0;
        assert_eq!(citizen_pose(&child).pose, CitizenPose::Child);
        let mut elder = idle_adult();
        elder.age_days = 200.0;
        assert_eq!(citizen_pose(&elder).pose, CitizenPose::Elder);

        let mut dead = idle_adult();
        dead.health = 0.0;
        dead.walk_phase = 2.0;
        assert_eq!(citizen_pose(&dead).pose, CitizenPose::Death);
        assert_eq!(citizen_pose(&dead).frame, 0);
    }

    #[test]
    fn a_pose_never_asks_for_a_frame_outside_the_sheet() {
        let mut input = idle_adult();
        for phase in [0.0, 0.05, 0.4, 1.7, 3.1, TAU * 0.51, f32::NAN] {
            input.walk_phase = phase;
            for health in [0.0, 1.0] {
                input.health = health;
                for pregnancy in [0.0, 0.3, 0.9] {
                    input.pregnancy = pregnancy;
                    let pose = citizen_pose(&input);
                    assert!(pose.frame < 4);
                }
            }
        }
    }

    #[test]
    fn every_pose_and_facing_stays_inside_the_four_cell_contract() {
        for pose in CitizenPose::ALL {
            for facing in Facing4::ALL {
                for frame in 0..4u8 {
                    for phase in 0..2u8 {
                        let view = PoseView::new(pose, frame, facing, phase);
                        assert!(view.frame < 4, "{pose:?}/{facing:?} frame escaped");
                        assert!(view.phase < 2, "{pose:?}/{facing:?} phase escaped");
                        assert!(facing.flip_x() || !matches!(facing, Facing4::West));
                        assert!(view.portrait().facing == Facing4::South || pose == CitizenPose::Court);
                        // No layer offset or scale math here may produce a
                        // non-finite anchor.
                        assert!((0..4).contains(&view.frame));
                    }
                }
            }
        }
    }

    #[test]
    fn court_and_carry_use_their_secondary_phase() {
        let mut court = idle_adult();
        court.courting = true;
        court.court_face = -1.0;
        court.court_phase = 0.2;
        let lean = citizen_view(&court);
        assert_eq!(lean.facing, Facing4::West);
        assert_eq!(lean.phase, 0);
        court.court_phase = 0.9;
        assert_eq!(citizen_view(&court).phase, 1);

        let mut carry = idle_adult();
        carry.carried_mats = 9.0;
        carry.walk_phase = TAU * 0.76;
        let view = citizen_view(&carry);
        assert_eq!(view.pose, CitizenPose::Carry);
        assert_eq!(view.phase, 1);
    }

    #[test]
    fn idle_breath_and_work_swing_advance_with_the_clock_not_the_gait() {
        let mut idle = idle_adult();
        idle.walk_phase = 0.0;
        let idle_phases: std::collections::HashSet<u8> = (0..12)
            .map(|k| {
                idle.anim_time = k as f32 * 0.45;
                citizen_view(&idle).phase
            })
            .collect();
        assert_eq!(idle_phases.len(), 2, "idle breath must advance");
        let still = citizen_view(&idle);
        assert_eq!(still.pose, CitizenPose::Idle);
        assert_eq!(still.frame, 0);

        let mut work = idle_adult();
        work.working = true;
        work.role = CitizenRole::Builder;
        let work_phases: std::collections::HashSet<u8> = (0..12)
            .map(|k| {
                work.anim_time = k as f32 * 0.22;
                citizen_view(&work).phase
            })
            .collect();
        assert_eq!(work_phases.len(), 2, "work loop must swing");
        assert!(citizen_pose(&work).pose == CitizenPose::Build);
    }

    #[test]
    fn pose_stabilizer_blends_pose_changes_but_not_gait_frames() {
        let mut stab = PoseStabilizer::new();
        let idle = PoseView::new(CitizenPose::Idle, 0, Facing4::South, 0);
        let walk = PoseView::new(CitizenPose::Walk, 1, Facing4::South, 0);
        assert_eq!(stab.resolve(1, idle, 0.0), (idle, None));
        let (view, ghost) = stab.resolve(1, walk, 1.0);
        assert_eq!(view, walk);
        let (prev, alpha) = ghost.expect("pose change must blend");
        assert_eq!(prev, idle);
        assert!(alpha > 0.0 && alpha <= 1.0);
        // The blend holds for its short window, then clears.
        assert_eq!(stab.resolve(1, walk, 1.2), (walk, None));
        // Same pose with a different gait cell: no ghost.
        let walk2 = PoseView::new(CitizenPose::Walk, 2, Facing4::South, 0);
        assert_eq!(stab.resolve(1, walk2, 1.3), (walk2, None));
        // A later pose change starts a fresh blend.
        let (_, ghost) = stab.resolve(1, idle, 1.4);
        assert!(ghost.is_some());
    }

    #[test]
    fn pose_stabilizer_blends_a_facing_turn() {
        let mut stab = PoseStabilizer::new();
        let front = PoseView::new(CitizenPose::Idle, 0, Facing4::South, 0);
        let back = PoseView::new(CitizenPose::Idle, 0, Facing4::North, 0);
        stab.resolve(2, front, 0.0);
        let (_, ghost) = stab.resolve(2, back, 1.0);
        assert!(ghost.is_some(), "a quarter turn must cross-fade");
    }
}
