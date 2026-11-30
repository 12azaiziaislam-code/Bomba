//! Intrinsic curiosity from a learned model of the world.
//!
//! Until now a being only learned from *extrinsic* outcomes: it ate, it was
//! hurt, it reproduced. That teaches what pays, but it gives no reason to
//! explore the unknown or to understand how its own actions change what it
//! sees. This module adds a small, bounded internal world model:
//!
//! * every being predicts its next few observations (food ahead, nearby
//!   hazard, predator and kin distance...) from its current observations and
//!   the actions it just chose;
//! * the model is an online linear regressor updated by the normalised
//!   least-mean-squares rule, so it costs a few dozen multiply-adds a tick;
//! * the reward is **learning progress**, the *drop* in prediction error, and
//!   not the error itself. A being is therefore drawn toward situations it
//!   is actually getting better at understanding, and is not trapped by
//!   unpredictable noise ("noisy TV"): noise keeps the error high and flat,
//!   so the progress, and the reward, stay at zero;
//! * the reward is small and hard-capped, so it can nudge exploration and
//!   skill acquisition without ever outweighing eating, safety or
//!   reproduction.
//!
//! Nothing here is scripted behaviour. It only supplies an additional signal
//! to the same reward-modulated learner the brain already uses.

/// Number of predicted observation features.
pub const OBS: usize = 5;
/// Number of action values fed to the model.
pub const ACT: usize = 3;
pub const CTX: usize = OBS + ACT + 1; // observations, actions, bias

/// Largest intrinsic reward per tick. Food is worth up to 0.6, so curiosity
/// stays an order of magnitude below survival signals.
pub const MAX_INTRINSIC: f32 = 0.06;

const LEARN_RATE: f32 = 0.35;
const FAST: f32 = 0.20;
const SLOW: f32 = 0.02;
const PROGRESS_GAIN: f32 = 6.0;
const WEIGHT_LIMIT: f32 = 4.0;
/// Fraction of the slow error that the fast error must undercut.
const DEAD_BAND: f32 = 0.30;
/// Below this fast error there is nothing left to learn, so no progress
/// reward is paid even while a slow tracker is still catching up. This stops
/// repeated, fully expected outcomes from paying a long tail.
const MIN_PROGRESS_ERROR: f32 = 0.01;

#[derive(Clone, Debug)]
pub struct ForwardModel {
    w: [[f32; CTX]; OBS],
    prev_ctx: [f32; CTX],
    has_prev: bool,
    err_fast: f32,
    err_slow: f32,
    /// Reward from the last completed prediction, in `[0, MAX_INTRINSIC]`.
    /// Telemetry only; the reward itself was already returned by `observe`.
    last_reward: f32,
    /// Ticks of experience. Curiosity fades as the model matures.
    pub updates: u32,
}

/// Complete learned state of a [`ForwardModel`], used by mind export/import.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForwardModelState {
    pub w: [[f32; CTX]; OBS],
    pub prev_ctx: [f32; CTX],
    pub has_prev: bool,
    pub err_fast: f32,
    pub err_slow: f32,
    pub updates: u32,
}

impl Default for ForwardModel {
    fn default() -> Self {
        Self::new()
    }
}

impl ForwardModel {
    pub fn new() -> Self {
        let mut w = [[0.0; CTX]; OBS];
        // Persistence prior: tomorrow looks like today. A newborn starts with
        // the identity mapping and has to learn the *differences*.
        for (i, row) in w.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        Self {
            w,
            prev_ctx: [0.0; CTX],
            has_prev: false,
            err_fast: 0.0,
            err_slow: 0.0,
            last_reward: 0.0,
            updates: 0,
        }
    }

    /// A child inherits the parent's world model, discounted, as a prior. It
    /// still has to relearn its own error statistics.
    pub fn inherit(&self) -> Self {
        let mut child = Self::new();
        for i in 0..OBS {
            for j in 0..CTX {
                let prior = if i == j { 1.0 } else { 0.0 };
                child.w[i][j] = prior + (self.w[i][j] - prior) * 0.5;
            }
        }
        child
    }

    /// Current smoothed prediction error (telemetry and tests).
    pub fn error(&self) -> f32 {
        self.err_fast
    }

    /// A copyable snapshot of every learned value, for mind portability.
    pub fn state(&self) -> ForwardModelState {
        ForwardModelState {
            w: self.w,
            prev_ctx: self.prev_ctx,
            has_prev: self.has_prev,
            err_fast: self.err_fast,
            err_slow: self.err_slow,
            updates: self.updates,
        }
    }

    /// Restore a snapshot. Non-finite values are zeroed and every weight is
    /// clamped to the learning bound, so an imported mind cannot inject an
    /// unbounded regressor into the simulation.
    pub fn from_state(state: ForwardModelState) -> Self {
        let mut model = Self::new();
        for i in 0..OBS {
            for j in 0..CTX {
                let value = state.w[i][j];
                model.w[i][j] = if value.is_finite() {
                    value.clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT)
                } else {
                    0.0
                };
            }
        }
        for (slot, value) in model.prev_ctx.iter_mut().zip(state.prev_ctx) {
            *slot = if value.is_finite() {
                value.clamp(-2.0, 2.0)
            } else {
                0.0
            };
        }
        model.has_prev = state.has_prev;
        model.err_fast = if state.err_fast.is_finite() {
            state.err_fast.clamp(0.0, 4.0)
        } else {
            0.0
        };
        model.err_slow = if state.err_slow.is_finite() {
            state.err_slow.clamp(0.0, 4.0)
        } else {
            0.0
        };
        model.updates = state.updates;
        model
    }

    /// Reward earned for the most recent prediction. Bounded and already
    /// capped, so UI/telemetry cannot inflate it.
    pub fn last_reward(&self) -> f32 {
        self.last_reward
    }

    /// Raw learning progress: how far the fast error has fallen below the
    /// slow error. Positive only while the model is genuinely improving.
    pub fn progress(&self) -> f32 {
        (self.err_slow - self.err_fast).max(0.0)
    }

    /// Model uncertainty in `[0, 1]`: high while predictions are still wrong,
    /// low once the world is understood. Used to drive exploration, so it is
    /// derived only from real prediction error.
    pub fn uncertainty(&self) -> f32 {
        (self.err_fast / (1.0 + self.err_fast)).clamp(0.0, 1.0)
    }

    /// Confidence in the current model, the complement of uncertainty.
    pub fn confidence(&self) -> f32 {
        1.0 - self.uncertainty()
    }

    /// Feed the new observation. `act` are the actions chosen *this* tick,
    /// used as context for predicting the next observation. Returns the
    /// intrinsic reward earned from the improvement of the previous
    /// prediction, in `[0, MAX_INTRINSIC]`.
    pub fn observe(&mut self, obs: [f32; OBS], act: [f32; ACT]) -> f32 {
        let mut reward = 0.0;
        if self.has_prev {
            // 1. Predict what we are now seeing from last tick's context.
            let mut sq = 0.0_f32;
            let mut pred = [0.0_f32; OBS];
            for i in 0..OBS {
                let mut s = 0.0;
                for j in 0..CTX {
                    s += self.w[i][j] * self.prev_ctx[j];
                }
                pred[i] = s;
                let e = obs[i] - s;
                sq += e * e;
            }
            let mse = (sq / OBS as f32).min(4.0);

            // 2. Normalised LMS update, bounded per weight.
            let norm: f32 = self.prev_ctx.iter().map(|v| v * v).sum::<f32>() + 1.0;
            let step = LEARN_RATE / norm;
            for i in 0..OBS {
                let e = obs[i] - pred[i];
                for j in 0..CTX {
                    let nw = self.w[i][j] + step * e * self.prev_ctx[j];
                    self.w[i][j] = nw.clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT);
                }
            }

            // 3. Learning progress: slow average minus fast average. It is
            // positive only while error is genuinely falling.
            if self.updates == 0 {
                self.err_fast = mse;
                self.err_slow = mse;
            }
            self.err_fast += FAST * (mse - self.err_fast);
            self.err_slow += SLOW * (mse - self.err_slow);
            // Dead band: fluctuations of a few tens of percent are what pure
            // noise produces on its own, so only a clearly falling error
            // counts as progress. Without it, rectified noise would pay.
            let gap = self.err_slow - self.err_fast;
            let progress = if self.err_fast > MIN_PROGRESS_ERROR {
                (gap - DEAD_BAND * self.err_slow).max(0.0)
            } else {
                0.0
            };
            // Fades with experience so mature minds are not endlessly lured.
            let maturity = 1.0 / (1.0 + self.updates as f32 / 4000.0);
            reward = (progress * PROGRESS_GAIN * maturity).clamp(0.0, MAX_INTRINSIC);
            self.updates = self.updates.saturating_add(1);
        }

        // 4. Remember the context for the next prediction.
        for i in 0..OBS {
            self.prev_ctx[i] = obs[i].clamp(-2.0, 2.0);
        }
        for k in 0..ACT {
            self.prev_ctx[OBS + k] = act[k].clamp(-1.5, 1.5);
        }
        self.prev_ctx[CTX - 1] = 1.0;
        self.has_prev = true;
        self.last_reward = reward;
        reward
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random stream in [-1, 1].
    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 33) as f32 / (u32::MAX >> 1) as f32) * 2.0 - 1.0
    }

    #[test]
    fn reward_is_always_bounded_and_finite() {
        let mut m = ForwardModel::new();
        let mut s = 99u64;
        for _ in 0..5000 {
            let obs = [lcg(&mut s), lcg(&mut s), lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let act = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let r = m.observe(obs, act);
            assert!(r.is_finite());
            assert!((0.0..=MAX_INTRINSIC + 1e-6).contains(&r));
        }
    }

    #[test]
    fn learnable_dynamics_pay_a_curiosity_reward_while_error_falls() {
        // The world responds to the action: obs[0] follows 0.8 * action.
        let mut m = ForwardModel::new();
        let mut s = 7u64;
        let mut total = 0.0;
        let mut obs0 = 0.0_f32;
        for _ in 0..600 {
            let a = [lcg(&mut s), 0.0, 0.0];
            let next = [0.8 * a[0], 0.0, 0.0, 0.0, 0.0];
            let r = m.observe([obs0, 0.0, 0.0, 0.0, 0.0], a);
            total += r;
            obs0 = next[0];
        }
        assert!(total > 0.0, "learning a real regularity must be rewarded");
        assert!(m.error() < 0.05, "model must actually learn, err {}", m.error());
    }

    #[test]
    fn pure_noise_is_not_rewarded_after_it_settles() {
        // The noisy-TV problem: unpredictable input must not keep paying.
        let mut m = ForwardModel::new();
        let mut s = 5u64;
        let mut late_total = 0.0;
        for t in 0..4000 {
            let obs = [lcg(&mut s), lcg(&mut s), lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let r = m.observe(obs, [0.0; ACT]);
            if t > 2000 {
                late_total += r;
            }
        }
        let per_tick = late_total / 2000.0;
        assert!(
            per_tick < 0.01,
            "noise paid {per_tick} per tick after settling; curiosity is being exploited"
        );
    }

    #[test]
    fn curiosity_fades_as_the_model_matures() {
        let mut young = ForwardModel::new();
        let mut old = ForwardModel::new();
        old.updates = 200_000;
        let mut s = 3u64;
        let (mut ry, mut ro) = (0.0, 0.0);
        for _ in 0..300 {
            let a = [lcg(&mut s), 0.0, 0.0];
            let obs = [0.9 * a[0], 0.0, 0.0, 0.0, 0.0];
            ry += young.observe(obs, a);
            ro += old.observe(obs, a);
        }
        assert!(ry >= ro);
    }

    #[test]
    fn a_child_inherits_a_discounted_prior_and_fresh_statistics() {
        let mut parent = ForwardModel::new();
        let mut s = 11u64;
        for _ in 0..800 {
            let a = [lcg(&mut s), 0.0, 0.0];
            parent.observe([0.7 * a[0], 0.0, 0.0, 0.0, 0.0], a);
        }
        let child = parent.inherit();
        assert_eq!(child.updates, 0);
        assert!(child.error() == 0.0);
        assert!(child.last_reward() == 0.0);
    }

    #[test]
    fn intrinsic_reward_falls_as_the_model_learns() {
        // Same learnable world throughout. Early learning should pay much
        // more than late learning once the mapping is understood.
        let mut m = ForwardModel::new();
        let mut s = 21u64;
        let mut obs0 = 0.0_f32;
        let (mut early, mut late) = (0.0_f32, 0.0_f32);
        for t in 0..900 {
            let a = [lcg(&mut s), 0.0, 0.0];
            let next = [0.0, 0.7 * a[0], 0.0, 0.0, 0.0];
            let r = m.observe([obs0, 0.0, 0.0, 0.0, 0.0], a);
            if t < 80 {
                early += r;
            } else if t >= 700 {
                late += r;
            }
            obs0 = next[1];
        }
        assert!(early > 0.0, "early learning must be rewarded");
        assert!(
            late < early * 0.25,
            "reward must fall as the model learns: early {early}, late {late}"
        );
        assert!(m.error() < 0.05, "model must converge, err {}", m.error());
        assert!(m.confidence() > 0.9, "confidence should rise with learning");
    }

    #[test]
    fn repeated_expected_outcomes_pay_no_reward() {
        // First learn a real action-dependent regularity, which must pay.
        let mut m = ForwardModel::new();
        let mut s = 29u64;
        let mut obs0 = 0.0_f32;
        let mut teaching = 0.0;
        for _ in 0..400 {
            let a = [lcg(&mut s), 0.0, 0.0];
            let next = 0.6 * a[0];
            teaching += m.observe([obs0, 0.0, 0.0, 0.0, 0.0], a);
            obs0 = next;
        }
        assert!(teaching > 0.0, "learning a real regularity must pay");

        // Then live through the same expected outcome again and again. Once
        // it is fully predicted, intrinsic reward must fall to zero.
        let obs = [0.45, -0.20, 0.10, 0.30, 0.05];
        let act = [0.25, -0.10, 0.0];
        for _ in 0..200 {
            let _ = m.observe(obs, act);
        }
        let mut late = 0.0;
        for _ in 0..400 {
            late += m.observe(obs, act);
        }
        assert!(
            late < 1e-4,
            "repeated expected outcomes still paid {late}; reward is gameable"
        );
        assert!(m.progress() < 1e-3);
    }

    #[test]
    fn intrinsic_reward_is_deterministic_for_the_same_history() {
        let run = || {
            let mut m = ForwardModel::new();
            let mut s = 33u64;
            let mut out = Vec::new();
            for _ in 0..500 {
                let obs = [lcg(&mut s), lcg(&mut s), lcg(&mut s), lcg(&mut s), lcg(&mut s)];
                let act = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
                out.push(m.observe(obs, act));
            }
            out
        };
        let a = run();
        let b = run();
        assert_eq!(a, b, "same history must yield identical curiosity rewards");
        assert!(a.iter().all(|r| r.is_finite() && *r <= MAX_INTRINSIC));
    }
}
