//! Pose selection for citizens and wildlife.
//!
//! Every frame index stays inside the four cells the atlases already store.
//! Direction is a quadrant of the citizen's real heading: east and west flip
//! the authored sprite, north reads as the back of the head, south is the
//! authored front. Feet stay on the same ground rect; nothing here scales
//! the body.

use crate::sim::beings::walk_frame_from_phase;
use crate::sim::civilization::CitizenRole;
use crate::sim::fauna::FaunaState;
use crate::ui::pixel_sprites::ReactionEmote;

const TAU: f32 = std::f32::consts::TAU;

/// Authored sheet faces the camera (south). The other three quadrants are
/// derived from the same layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Facing4 {
    East,
    South,
    West,
    North,
}

impl Facing4 {
    pub fn flip_x(self) -> bool {
        matches!(self, Facing4::West)
    }

    /// North shows the hair over the face so the head reads from behind.
    pub fn rear(self) -> bool {
        matches!(self, Facing4::North)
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
    pub pregnancy: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CitizenPoseFrame {
    pub pose: CitizenPose,
    pub frame: u8,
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
            pregnancy: 0.0,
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
}
