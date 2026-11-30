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
use crate::sim::fauna::{FaunaState, Species};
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

/// One authored wildlife pose. Silhouettes stay species-specific because every
/// pose is generated from that species' own body rig, not a shared blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WildlifePose {
    /// Head down, planted feet: grass, browse, carrion or riverbed.
    Graze,
    /// Head and ears up, weight still: a threat was heard or smelled.
    Alert,
    /// Pursuit/flee at speed with a stretched gait.
    Run,
    /// Low, slow approach with the head forward and the body compressed.
    Stalk,
    /// Wings out / body gliding; also the swim glide for aquatic species.
    Soar,
    /// Body on the ground, legs tucked, slow breathing.
    Rest,
    /// Herd travel. Juveniles use this pose while trailing an adult.
    Follow,
}

impl WildlifePose {
    pub const ALL: [WildlifePose; 7] = [
        WildlifePose::Graze,
        WildlifePose::Alert,
        WildlifePose::Run,
        WildlifePose::Stalk,
        WildlifePose::Soar,
        WildlifePose::Rest,
        WildlifePose::Follow,
    ];

    #[inline]
    pub fn index(self) -> usize {
        match self {
            WildlifePose::Graze => 0,
            WildlifePose::Alert => 1,
            WildlifePose::Run => 2,
            WildlifePose::Stalk => 3,
            WildlifePose::Soar => 4,
            WildlifePose::Rest => 5,
            WildlifePose::Follow => 6,
        }
    }

    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            WildlifePose::Graze => "grazing",
            WildlifePose::Alert => "alert",
            WildlifePose::Run => "running",
            WildlifePose::Stalk => "stalking",
            WildlifePose::Soar => "soaring",
            WildlifePose::Rest => "resting",
            WildlifePose::Follow => "following",
        }
    }

    /// Travel keeps the authored four-cell gait sheet; every other pose owns
    /// two cells (contact + secondary) in the packed pose sheet.
    #[inline]
    pub fn uses_gait_sheet(self) -> bool {
        matches!(self, WildlifePose::Follow)
    }

    #[inline]
    pub fn art_frames(self) -> u8 {
        if self.uses_gait_sheet() {
            4
        } else {
            2
        }
    }
}

/// Everything the render pass knows about one animal. Nothing here mutates the
/// simulation: state, displacement and age are read straight from `FaunaWorld`.
#[derive(Clone, Copy, Debug)]
pub struct WildlifeAnimInput {
    pub species: Species,
    pub state: FaunaState,
    /// The simulation only sets this when the animal actually displaced.
    pub moving: bool,
    /// Simulation age in days, used to size juveniles and select follow poses.
    pub age_days: f32,
    /// Simulation-owned gait phase; only advances with real displacement.
    pub walk_phase: f32,
    /// UI clock, drives breathing/chewing/wing beats for planted poses only.
    pub anim_time: f32,
    /// Deterministic rest window exposed by `fauna::resting_now`.
    pub resting: bool,
    /// 0 for solitary animals.
    pub herd_id: u32,
    /// Stable animal id; gives each animal its own scan/breath offset.
    pub seed: u64,
}

impl WildlifeAnimInput {
    #[inline]
    pub fn juvenile(&self) -> bool {
        self.age_days.is_finite() && self.age_days < self.species.mature_age()
    }
}

/// State-to-pose table. Aerial species stay on the wing for hunting and flight;
/// aquatic species glide/swim; ground animals separate walk from run and hold
/// planted graze/alert/rest poses the moment displacement stops.
pub fn wildlife_desired_pose(input: &WildlifeAnimInput) -> WildlifePose {
    let sp = input.species;
    match input.state {
        FaunaState::Fleeing => {
            if sp.is_aerial() {
                WildlifePose::Soar
            } else if input.moving {
                WildlifePose::Run
            } else {
                WildlifePose::Alert
            }
        }
        FaunaState::Hunting => {
            if sp.is_aerial() {
                WildlifePose::Soar
            } else if input.moving {
                WildlifePose::Run
            } else {
                WildlifePose::Stalk
            }
        }
        FaunaState::Soaring => WildlifePose::Soar,
        FaunaState::Swimming => {
            if input.moving {
                WildlifePose::Run
            } else {
                WildlifePose::Rest
            }
        }
        FaunaState::Foraging => {
            if input.moving {
                WildlifePose::Follow
            } else if input.resting {
                WildlifePose::Rest
            } else {
                WildlifePose::Graze
            }
        }
        FaunaState::Wandering | FaunaState::Herding => {
            if input.moving {
                WildlifePose::Follow
            } else if input.resting || sp.is_aquatic() {
                WildlifePose::Rest
            } else if sp.is_predator() {
                // A stopped hunter is listening, not grazing.
                WildlifePose::Alert
            } else {
                WildlifePose::Graze
            }
        }
    }
}

/// Deterministic per-animal phase offset in radians.
fn wildlife_seed_phase(seed: u64) -> f32 {
    ((seed.wrapping_mul(0x9E37_79B1) >> 9) & 0xFFFF) as f32 / 65_536.0 * TAU
}

/// Two-cell pose frame. Planted poses hold frame 0; only displacement (or a
/// slow breathing/scan clock for standing poses) advances the secondary cell.
pub fn wildlife_pose_frame(input: &WildlifeAnimInput, pose: WildlifePose) -> u8 {
    match pose {
        WildlifePose::Follow => {
            if !input.moving || !input.walk_phase.is_finite() {
                0
            } else {
                walk_frame_from_phase(input.walk_phase)
            }
        }
        WildlifePose::Run | WildlifePose::Stalk => {
            if !input.moving || !input.walk_phase.is_finite() {
                0
            } else {
                walk_frame_from_phase(input.walk_phase) & 1
            }
        }
        WildlifePose::Soar => {
            if !input.moving || !input.anim_time.is_finite() {
                0
            } else {
                ((input.anim_time * 2.35 + wildlife_seed_phase(input.seed)).sin() >= 0.0) as u8
            }
        }
        WildlifePose::Graze | WildlifePose::Alert | WildlifePose::Rest => {
            if !input.anim_time.is_finite() || input.anim_time <= 0.0 {
                0
            } else {
                let speed = match pose {
                    WildlifePose::Graze => 1.15,
                    WildlifePose::Alert => 0.55,
                    _ => 0.62,
                };
                ((input.anim_time * speed + wildlife_seed_phase(input.seed)).sin() > 0.0) as u8
            }
        }
    }
}

/// Real-age juvenile scale. Growth is relative to the species' mature age, not
/// a single 24-day window, so a hare and a bear both reach adult size on time.
pub fn wildlife_age_scale(species: Species, age_days: f32) -> f32 {
    let age = if age_days.is_finite() {
        age_days.max(0.0)
    } else {
        0.0
    };
    let maturity = species.mature_age().max(1.0);
    let growth = (age / maturity).clamp(0.0, 1.0);
    let birth = (age / 0.9).clamp(0.0, 1.0);
    let spawn_scale = 0.22 + 0.78 * birth;
    ((0.58 + 0.42 * growth) * spawn_scale).clamp(0.12, 1.0)
}

fn herd_pair_angle(a: u64, b: u64) -> f32 {
    let h = a
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(21)
        ^ b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    ((h >> 9) & 0xFFFF) as f32 / 65_536.0 * TAU
}

/// Render-only herd spacing. The simulation already does hard separation, but
/// two sprites at the same sub-tile ground point still read as one animal.
/// Push a visible herd member away from already-placed members by at most half
/// a tile; this never writes back to `FaunaWorld`.
pub fn herd_render_offset(
    id: u64,
    herd_id: u32,
    species: Species,
    x: f32,
    y: f32,
    placed: &[(u32, u64, f32, f32)],
) -> (f32, f32) {
    if herd_id == 0
        || !x.is_finite()
        || !y.is_finite()
        || placed.is_empty()
    {
        return (0.0, 0.0);
    }
    let min_dist = (species.personal_space() * 0.62).clamp(0.45, 1.55);
    let mut ox = 0.0f32;
    let mut oy = 0.0f32;
    for &(other_herd, other_id, other_x, other_y) in placed {
        if other_herd != herd_id || other_id == id || !other_x.is_finite() || !other_y.is_finite()
        {
            continue;
        }
        let dx = x + ox - other_x;
        let dy = y + oy - other_y;
        let d2 = dx * dx + dy * dy;
        if d2 >= min_dist * min_dist {
            continue;
        }
        let d = d2.sqrt();
        let (nx, ny) = if d > 1e-3 {
            (dx / d, dy / d)
        } else {
            let a = herd_pair_angle(id, other_id);
            (a.cos(), a.sin())
        };
        let push = (min_dist - d).min(0.5);
        ox += nx * push;
        oy += ny * push;
    }
    // Keep the correction small enough that a sprite never appears to abandon
    // its simulation tile.
    let cap = 0.55;
    (ox.clamp(-cap, cap), oy.clamp(-cap, cap))
}

/// Hysteresis + cross-fade for wildlife state changes. Walk <-> run and
/// alert <-> graze use a longer hold than an actual escape or strike, so a
/// one-tick state wobble cannot make the sprite flicker between poses.
pub const WILDLIFE_BLEND_SECONDS: f32 = 0.13;
const WILDLIFE_SWITCH_EPSILON: f32 = 0.001;

#[derive(Clone, Copy, Debug)]
struct WildlifeHold {
    pose: WildlifePose,
    pending: Option<(WildlifePose, f32)>,
    ghost: Option<(WildlifePose, f32)>,
    last_seen: f32,
}

fn wildlife_hold_seconds(from: WildlifePose, to: WildlifePose) -> f32 {
    match (from, to) {
        (WildlifePose::Graze, WildlifePose::Alert)
        | (WildlifePose::Alert, WildlifePose::Graze) => 0.42,
        (WildlifePose::Follow, WildlifePose::Run)
        | (WildlifePose::Run, WildlifePose::Follow) => 0.20,
        (_, WildlifePose::Rest) | (WildlifePose::Rest, _) => 0.55,
        (_, WildlifePose::Alert) => 0.24,
        _ => 0.28,
    }
}

/// Per-animal pose memory with a bounded, deterministic lifetime.
#[derive(Debug, Default)]
pub struct WildlifePoseStabilizer {
    states: HashMap<u64, WildlifeHold>,
}

impl WildlifePoseStabilizer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Resolve the pose to draw. The optional ghost is the outgoing pose and
    /// its fade weight in `0..1`; it is drawn under the current pose.
    pub fn resolve(
        &mut self,
        id: u64,
        desired: WildlifePose,
        now: f32,
    ) -> (WildlifePose, Option<(WildlifePose, f32)>) {
        if !now.is_finite() {
            return (desired, None);
        }
        let state = self.states.entry(id).or_insert(WildlifeHold {
            pose: desired,
            pending: None,
            ghost: None,
            last_seen: now,
        });
        state.last_seen = now;

        if desired != state.pose {
            let same_pending = matches!(state.pending, Some((p, _)) if p == desired);
            if !same_pending {
                state.pending = Some((desired, now));
            }
            if let Some((_, since)) = state.pending {
                if now >= since && now - since >= wildlife_hold_seconds(state.pose, desired) {
                    if now - since > WILDLIFE_SWITCH_EPSILON {
                        state.ghost = Some((state.pose, now));
                    }
                    state.pose = desired;
                    state.pending = None;
                }
            }
        } else {
            state.pending = None;
        }

        let ghost = state.ghost.and_then(|(pose, since)| {
            if now < since {
                return None;
            }
            let t = ((now - since) / WILDLIFE_BLEND_SECONDS).clamp(0.0, 1.0);
            (t < 1.0).then_some((pose, 1.0 - t))
        });
        if ghost.is_none() {
            state.ghost = None;
        }
        (state.pose, ghost)
    }

    pub fn prune(&mut self, now: f32, max_idle_seconds: f32) {
        if !now.is_finite() || !max_idle_seconds.is_finite() {
            return;
        }
        self.states
            .retain(|_, st| now - st.last_seen <= max_idle_seconds);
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

/// Travel is any gait phase that has not settled onto the planted contact.
///
/// Standing work writes the phase to exactly `0.05` or `TAU * 0.51`, but a
/// real walk passes through that same band every stride. Treating the band as
/// "not travelling" snapped walkers to the idle sprite mid-step. Workers are
/// chosen by the `working` flag before this test, so the band is not needed.
fn travelling(phase: f32) -> bool {
    if !phase.is_finite() {
        return false;
    }
    let p = phase.rem_euclid(TAU);
    let planted = p < 0.08 || p > TAU - 0.08;
    !planted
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
/// Idle/walk (and child/elder/carry) must persist this long before the sprite
/// changes. A gait phase that clips the planted band no longer flashes idle.
const LOCOMOTION_HOLD: f32 = 0.07;
/// A heading that jitters across a quadrant boundary keeps the old facing
/// until the new one has been requested this long.
const FACING_HOLD: f32 = 0.09;

#[derive(Clone, Copy, Debug)]
struct PoseHold {
    view: PoseView,
    since: f32,
    ghost: Option<PoseView>,
    last_seen: f32,
    pending_pose: Option<(CitizenPose, f32)>,
    pending_facing: Option<(Facing4, f32)>,
}

fn locomotion_swap(from: CitizenPose, to: CitizenPose) -> bool {
    let loco = |pose: CitizenPose| {
        matches!(
            pose,
            CitizenPose::Idle
                | CitizenPose::Walk
                | CitizenPose::Child
                | CitizenPose::Elder
                | CitizenPose::Carry
        )
    };
    from != to && loco(from) && loco(to)
}

fn held_long_enough(since: f32, now: f32, hold: f32) -> bool {
    now >= since && now - since >= hold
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
            pending_pose: None,
            pending_facing: None,
        });
        state.last_seen = now;

        let mut shown = target;
        if target.pose != state.view.pose && locomotion_swap(state.view.pose, target.pose) {
            let same = matches!(state.pending_pose, Some((pose, _)) if pose == target.pose);
            if !same {
                state.pending_pose = Some((target.pose, now));
            }
            let ready = state
                .pending_pose
                .is_some_and(|(_, since)| held_long_enough(since, now, LOCOMOTION_HOLD));
            if !ready {
                shown = state.view;
            }
        } else {
            state.pending_pose = None;
        }

        if shown.pose == target.pose && target.facing != state.view.facing {
            let same = matches!(state.pending_facing, Some((facing, _)) if facing == target.facing);
            if !same {
                state.pending_facing = Some((target.facing, now));
            }
            let ready = state
                .pending_facing
                .is_some_and(|(_, since)| held_long_enough(since, now, FACING_HOLD));
            if !ready {
                shown.facing = state.view.facing;
            }
        } else if shown.pose == target.pose {
            state.pending_facing = None;
        }

        let changed = shown.pose != state.view.pose || shown.facing != state.view.facing;
        if changed && now - state.since > POSE_SWITCH_EPSILON {
            state.ghost = Some(state.view);
            state.since = now;
        }
        if changed {
            state.pending_pose = None;
            if shown.facing == target.facing {
                state.pending_facing = None;
            }
        }
        state.view = shown;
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
        (shown, ghost)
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
        carry.walk_phase = TAU * 0.51;
        assert_eq!(citizen_pose(&carry).pose, CitizenPose::Carry);
        assert_eq!(citizen_pose(&carry).frame, 2);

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
        assert_eq!(stab.resolve(1, walk, 1.0).0, idle);
        let committed = 1.0 + LOCOMOTION_HOLD + 0.002;
        let (view, ghost) = stab.resolve(1, walk, committed);
        assert_eq!(view, walk);
        let (prev, alpha) = ghost.expect("pose change must blend");
        assert_eq!(prev, idle);
        assert!(alpha > 0.0 && alpha <= 1.0);
        assert_eq!(
            stab.resolve(1, walk, committed + POSE_BLEND_SECONDS + 0.002),
            (walk, None)
        );
        let walk2 = PoseView::new(CitizenPose::Walk, 2, Facing4::South, 0);
        assert_eq!(
            stab.resolve(1, walk2, committed + POSE_BLEND_SECONDS + 0.05),
            (walk2, None)
        );
        assert_eq!(stab.resolve(1, idle, 2.4).0.pose, CitizenPose::Walk);
        let (_, ghost) = stab.resolve(1, idle, 2.4 + LOCOMOTION_HOLD + 0.002);
        assert!(ghost.is_some());
    }

    #[test]
    fn a_one_frame_idle_dip_does_not_cancel_the_walk() {
        let mut stab = PoseStabilizer::new();
        let walk = PoseView::new(CitizenPose::Walk, 2, Facing4::East, 0);
        let idle = PoseView::new(CitizenPose::Idle, 0, Facing4::East, 1);
        stab.resolve(4, walk, 0.0);
        let (shown, ghost) = stab.resolve(4, idle, 0.016);
        assert_eq!(shown.pose, CitizenPose::Walk);
        assert!(ghost.is_none());
        assert_eq!(stab.resolve(4, walk, 0.032).0.pose, CitizenPose::Walk);
    }

    #[test]
    fn work_poses_are_not_delayed_by_the_walk_hold() {
        let mut stab = PoseStabilizer::new();
        let idle = PoseView::new(CitizenPose::Idle, 0, Facing4::South, 0);
        let work = PoseView::new(CitizenPose::Build, 2, Facing4::South, 1);
        stab.resolve(3, idle, 0.0);
        let (view, ghost) = stab.resolve(3, work, 0.4);
        assert_eq!(view.pose, CitizenPose::Build);
        assert!(ghost.is_some());
    }

    #[test]
    fn pose_stabilizer_blends_a_facing_turn() {
        let mut stab = PoseStabilizer::new();
        let front = PoseView::new(CitizenPose::Idle, 0, Facing4::South, 0);
        let back = PoseView::new(CitizenPose::Idle, 0, Facing4::North, 0);
        stab.resolve(2, front, 0.0);
        assert_eq!(stab.resolve(2, back, 1.0).0.facing, Facing4::South);
        let (_, ghost) = stab.resolve(2, back, 1.0 + FACING_HOLD + 0.002);
        assert!(ghost.is_some(), "a quarter turn must cross-fade");
    }

    fn wildlife_input(
        species: Species,
        state: FaunaState,
        moving: bool,
        age_days: f32,
    ) -> WildlifeAnimInput {
        WildlifeAnimInput {
            species,
            state,
            moving,
            age_days,
            walk_phase: 0.0,
            anim_time: 0.0,
            resting: false,
            herd_id: 0,
            seed: 11,
        }
    }

    #[test]
    fn wildlife_pose_matrix_covers_all_species_states_and_ages() {
        for &sp in &Species::ALL {
            for state in [
                FaunaState::Wandering,
                FaunaState::Foraging,
                FaunaState::Hunting,
                FaunaState::Fleeing,
                FaunaState::Soaring,
                FaunaState::Swimming,
                FaunaState::Herding,
            ] {
                for moving in [false, true] {
                    for age in [0.2, sp.mature_age() * 0.5, sp.mature_age() * 2.0] {
                        for resting in [false, true] {
                            let mut input = wildlife_input(sp, state, moving, age);
                            input.resting = resting;
                            let pose = wildlife_desired_pose(&input);
                            assert!(
                                WildlifePose::ALL.contains(&pose),
                                "{sp:?}/{state:?} produced an unknown pose"
                            );
                            assert!(pose.index() < WildlifePose::ALL.len());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wildlife_frames_are_finite_deterministic_and_in_range() {
        use crate::ui::pixel_sprites::WILDLIFE_POSE_SHEET_FRAMES;
        for &sp in &Species::ALL {
            for pose in WildlifePose::ALL {
                for moving in [false, true] {
                    for phase in [0.0, 0.2, TAU * 0.26, TAU * 0.74, TAU * 3.0, f32::NAN] {
                        for clock in [0.0, 0.31, 2.7, f32::NAN] {
                            let mut input = wildlife_input(sp, FaunaState::Wandering, moving, 9.0);
                            input.walk_phase = phase;
                            input.anim_time = clock;
                            let frame = wildlife_pose_frame(&input, pose);
                            assert_eq!(frame, wildlife_pose_frame(&input, pose));
                            let limit = if pose.uses_gait_sheet() && moving {
                                pose.art_frames()
                            } else {
                                pose.art_frames().min(2)
                            };
                            assert!(
                                frame < limit,
                                "{sp:?}/{pose:?} frame {frame} escaped limit {limit}"
                            );
                            let idx = crate::ui::pixel_sprites::wildlife_pose_frame_index(
                                sp,
                                pose,
                                frame as usize,
                            );
                            assert!(idx < WILDLIFE_POSE_SHEET_FRAMES);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn stopping_plants_the_pose_and_resting_is_deterministic() {
        let deer = wildlife_input(Species::Deer, FaunaState::Foraging, false, 40.0);
        assert_eq!(wildlife_desired_pose(&deer), WildlifePose::Graze);
        assert_eq!(wildlife_pose_frame(&deer, WildlifePose::Graze), 0);

        let mut resting = deer;
        resting.resting = true;
        assert_eq!(wildlife_desired_pose(&resting), WildlifePose::Rest);
        assert_eq!(wildlife_pose_frame(&resting, WildlifePose::Rest), 0);

        let hunting = wildlife_input(Species::Wolf, FaunaState::Hunting, false, 40.0);
        assert_eq!(wildlife_desired_pose(&hunting), WildlifePose::Stalk);
        assert_eq!(wildlife_pose_frame(&hunting, WildlifePose::Stalk), 0);

        let fleeing = wildlife_input(Species::Hare, FaunaState::Fleeing, false, 10.0);
        assert_eq!(wildlife_desired_pose(&fleeing), WildlifePose::Alert);

        let aerial = wildlife_input(Species::Eagle, FaunaState::Hunting, true, 40.0);
        assert_eq!(wildlife_desired_pose(&aerial), WildlifePose::Soar);

        let young_follow = wildlife_input(Species::Deer, FaunaState::Herding, true, 6.0);
        assert!(young_follow.juvenile());
        assert_eq!(wildlife_desired_pose(&young_follow), WildlifePose::Follow);
    }

    #[test]
    fn wildlife_stabilizer_holds_alert_graze_and_walk_run_transitions() {
        let mut stab = WildlifePoseStabilizer::new();
        let (pose, ghost) = stab.resolve(7, WildlifePose::Graze, 0.0);
        assert_eq!(pose, WildlifePose::Graze);
        assert!(ghost.is_none());

        // A single-tick alert blip must not switch the pose.
        assert_eq!(stab.resolve(7, WildlifePose::Alert, 0.10).0, WildlifePose::Graze);
        assert_eq!(stab.resolve(7, WildlifePose::Graze, 0.16).0, WildlifePose::Graze);

        // A sustained alert switches after the hold, with a cross-fade ghost.
        assert_eq!(stab.resolve(7, WildlifePose::Alert, 0.60).0, WildlifePose::Graze);
        let (pose, ghost) = stab.resolve(7, WildlifePose::Alert, 1.03);
        assert_eq!(pose, WildlifePose::Alert);
        let (old, alpha) = ghost.expect("alert switch must cross-fade");
        assert_eq!(old, WildlifePose::Graze);
        assert!(alpha > 0.0 && alpha <= 1.0);
        assert_eq!(stab.resolve(7, WildlifePose::Alert, 1.2), (WildlifePose::Alert, None));

        // Walk <-> run uses its own shorter hold, never a one-frame flicker.
        let mut run = WildlifePoseStabilizer::new();
        assert_eq!(run.resolve(9, WildlifePose::Follow, 0.0).0, WildlifePose::Follow);
        assert_eq!(run.resolve(9, WildlifePose::Run, 0.08).0, WildlifePose::Follow);
        assert_eq!(run.resolve(9, WildlifePose::Run, 0.29).0, WildlifePose::Run);
        assert_eq!(run.resolve(9, WildlifePose::Follow, 0.30).0, WildlifePose::Run);
        assert_eq!(run.resolve(9, WildlifePose::Follow, 0.55).0, WildlifePose::Follow);
    }

    #[test]
    fn young_scale_uses_species_maturity_not_a_fixed_window() {
        let hare_young = wildlife_age_scale(Species::Hare, 4.0);
        let bear_young = wildlife_age_scale(Species::Bear, 4.0);
        assert!(
            hare_young > bear_young,
            "a 4-day hare must be closer to adult than a 4-day bear"
        );
        assert!(wildlife_age_scale(Species::Bear, 0.0) < 0.2);
        assert!((wildlife_age_scale(Species::Deer, 40.0) - 1.0).abs() < 1e-4);
        assert_eq!(
            wildlife_age_scale(Species::Deer, f32::NAN),
            wildlife_age_scale(Species::Deer, 0.0)
        );
    }

    #[test]
    fn herd_render_spacing_is_deterministic_and_bounded() {
        let placed = [(42u32, 1u64, 10.0f32, 10.0f32)];
        let a = herd_render_offset(2, 42, Species::Deer, 10.0, 10.0, &placed);
        let b = herd_render_offset(2, 42, Species::Deer, 10.0, 10.0, &placed);
        assert_eq!(a, b);
        assert!(a.0.hypot(a.1) > 0.2, "stacked herd members must separate");
        assert!(a.0.abs() <= 0.55 && a.1.abs() <= 0.55);

        let other_herd = herd_render_offset(2, 43, Species::Deer, 10.0, 10.0, &placed);
        assert_eq!(other_herd, (0.0, 0.0));
        let solitary = herd_render_offset(2, 0, Species::Deer, 10.0, 10.0, &placed);
        assert_eq!(solitary, (0.0, 0.0));
        let far = herd_render_offset(2, 42, Species::Deer, 40.0, 10.0, &placed);
        assert_eq!(far, (0.0, 0.0));
    }
}
