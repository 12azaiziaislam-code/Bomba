//! Presentation-only combat VFX and the combat event feed.
//!
//! Effects are derived from the same reports that drive real combat: a clash
//! only produces dust, sparks, rings, shield flashes, projectile trails or a
//! morale shockwave when `apply_area_damage` actually reported exposure. There
//! is no fake damage and no gore.
//!
//! The layer is deterministic (stable hashes, never the simulation RNG),
//! bounded per step and in total, and nothing here is serialized: effects and
//! feed entries are rebuilt from live events after a load.

use crate::sim::planet::{GRID_H, GRID_W};
use std::collections::VecDeque;

/// Hard cap on simultaneously live effects.
pub const MAX_COMBAT_EFFECTS: usize = 192;
/// Effects a single simulation step may spawn, so a world war cannot flood a
/// frame with markers.
pub const MAX_SPAWNS_PER_STEP: usize = 24;
/// How many recent hits the UI feed keeps.
pub const MAX_COMBAT_FEED: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombatEffectKind {
    DustPuff,
    Spark,
    ImpactRing,
    ShieldFlash,
    ArrowTrail,
    MoraleShockwave,
}

impl CombatEffectKind {
    /// Real-time lifetime. Effects live for well under a second so the map
    /// stays readable at normal speed and cannot accumulate visually.
    pub fn lifetime_secs(self) -> f32 {
        match self {
            CombatEffectKind::DustPuff => 0.62,
            CombatEffectKind::Spark => 0.30,
            CombatEffectKind::ImpactRing => 0.58,
            CombatEffectKind::ShieldFlash => 0.26,
            CombatEffectKind::ArrowTrail => 0.38,
            CombatEffectKind::MoraleShockwave => 1.10,
        }
    }
}

/// One live, presentation-only effect. Position and intensity come from the
/// real hit; `seed` only drives deterministic visual jitter.
#[derive(Clone, Copy, Debug)]
pub struct CombatEffect {
    pub kind: CombatEffectKind,
    pub x: f32,
    pub y: f32,
    /// Direction the strike travelled, in radians.
    pub angle: f32,
    /// 0..1, derived from actual killed/injured/exposure counts.
    pub intensity: f32,
    pub seed: u32,
    pub age_secs: f32,
    pub lifetime_secs: f32,
}

impl CombatEffect {
    /// 1 when fresh, falling to 0 as the effect expires.
    pub fn freshness(&self) -> f32 {
        let life = self.lifetime_secs.max(0.001);
        let progress = (self.age_secs / life).clamp(0.0, 1.0);
        (1.0 - progress).powf(1.35)
    }

    pub fn progress(&self) -> f32 {
        let life = self.lifetime_secs.max(0.001);
        (self.age_secs / life).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombatOutcome {
    AttackerBrokeThrough,
    DefenderHeld,
    Skirmish,
    NuclearStrike,
}

impl CombatOutcome {
    pub fn name(self) -> &'static str {
        match self {
            CombatOutcome::AttackerBrokeThrough => "attacker broke through",
            CombatOutcome::DefenderHeld => "defender held",
            CombatOutcome::Skirmish => "skirmish",
            CombatOutcome::NuclearStrike => "nuclear strike",
        }
    }
}

/// One line in the bounded combat feed. Names are copied so UI rendering never
/// borrows simulation state.
#[derive(Clone, Debug)]
pub struct CombatFeedEntry {
    pub year: f64,
    pub attacker: u32,
    pub attacker_name: String,
    pub defender: u32,
    pub defender_name: String,
    pub outcome: CombatOutcome,
    pub x: f32,
    pub y: f32,
    pub killed: u32,
    pub injured: u32,
    pub displaced: u32,
}

impl CombatFeedEntry {
    /// Compact English-only summary for the UI. No emoji or gore terms.
    pub fn summary(&self) -> String {
        if self.displaced > 0 {
            format!(
                "Yr {:.1}  {} -> {}: {} ({} killed, {} injured, {} displaced)",
                self.year,
                self.attacker_name,
                self.defender_name,
                self.outcome.name(),
                self.killed,
                self.injured,
                self.displaced
            )
        } else {
            format!(
                "Yr {:.1}  {} -> {}: {} ({} killed, {} injured)",
                self.year,
                self.attacker_name,
                self.defender_name,
                self.outcome.name(),
                self.killed,
                self.injured
            )
        }
    }
}

/// Inputs for a real battlefield clash. All counts come from the same
/// `DamageReport` the simulation uses for deaths and refugees.
#[derive(Clone, Copy, Debug)]
pub struct BattleVfxEvent<'a> {
    pub year: f64,
    pub attacker: u32,
    pub attacker_name: &'a str,
    pub defender: u32,
    pub defender_name: &'a str,
    pub winner: u32,
    pub x: f32,
    pub y: f32,
    /// Direction from the winning side toward the impact.
    pub angle: f32,
    pub killed: u32,
    pub injured: u32,
    pub exposed: u32,
    pub displaced: u32,
    pub severity: f32,
    pub ranged: bool,
}

/// Inputs for a successful nuclear strike.
#[derive(Clone, Copy, Debug)]
pub struct NuclearVfxEvent<'a> {
    pub year: f64,
    pub attacker: u32,
    pub attacker_name: &'a str,
    pub defender: u32,
    pub defender_name: &'a str,
    pub x: f32,
    pub y: f32,
    pub killed: u32,
    pub injured: u32,
    pub displaced: u32,
}

/// Bounded pool plus the recent-hit feed.
#[derive(Clone, Debug)]
pub struct CombatVfxWorld {
    effects: Vec<CombatEffect>,
    feed: VecDeque<CombatFeedEntry>,
    next_hit_id: u64,
    spawned_this_step: usize,
    pub total_spawned: u64,
    pub total_dropped: u64,
    pub total_hits: u64,
}

impl Default for CombatVfxWorld {
    fn default() -> Self {
        Self {
            effects: Vec::new(),
            feed: VecDeque::with_capacity(MAX_COMBAT_FEED),
            next_hit_id: 1,
            spawned_this_step: 0,
            total_spawned: 0,
            total_dropped: 0,
            total_hits: 0,
        }
    }
}

impl CombatVfxWorld {
    pub fn new() -> Self {
        Self::default()
    }

    /// Called once per simulation step before battles run. This is the
    /// per-frame/per-step spawn budget; the pool cap still applies on top.
    pub fn begin_step(&mut self) {
        self.spawned_this_step = 0;
    }

    /// Advances animation age in real seconds. Clamped so a stalled frame or a
    /// test fast-forward cannot overflow near the lifetime boundary.
    pub fn tick(&mut self, dt_secs: f32) {
        if !dt_secs.is_finite() {
            return;
        }
        let dt = dt_secs.clamp(0.0, 2.0);
        if dt <= 0.0 {
            return;
        }
        for effect in &mut self.effects {
            effect.age_secs += dt;
        }
        self.effects
            .retain(|effect| effect.age_secs < effect.lifetime_secs);
    }

    /// Spawn one effect with a deterministic seed derived from its position
    /// and kind. Returns false when the position is invalid or a cap is hit.
    pub fn spawn_effect(
        &mut self,
        kind: CombatEffectKind,
        x: f32,
        y: f32,
        angle: f32,
        intensity: f32,
    ) -> bool {
        let seed = deterministic_seed(x, y, kind);
        self.spawn_seeded(kind, x, y, angle, intensity, seed)
    }

    fn spawn_seeded(
        &mut self,
        kind: CombatEffectKind,
        x: f32,
        y: f32,
        angle: f32,
        intensity: f32,
        seed: u32,
    ) -> bool {
        let Some((x, y)) = sanitize_position(x, y) else {
            return false;
        };
        if self.spawned_this_step >= MAX_SPAWNS_PER_STEP
            || self.effects.len() >= MAX_COMBAT_EFFECTS
        {
            self.total_dropped = self.total_dropped.saturating_add(1);
            return false;
        }
        let intensity = if intensity.is_finite() {
            intensity.clamp(0.05, 1.0)
        } else {
            0.05
        };
        let angle = if angle.is_finite() {
            angle.rem_euclid(std::f32::consts::TAU)
        } else {
            0.0
        };
        let lifetime_secs = kind.lifetime_secs();
        self.effects.push(CombatEffect {
            kind,
            x,
            y,
            angle,
            intensity,
            seed,
            age_secs: 0.0,
            lifetime_secs,
        });
        self.spawned_this_step += 1;
        self.total_spawned = self.total_spawned.saturating_add(1);
        true
    }

    /// Record a real battlefield hit: exactly one feed line plus bounded,
    /// non-gory effects whose intensity follows the actual damage report.
    pub fn record_battle(&mut self, event: BattleVfxEvent<'_>) -> bool {
        let Some((x, y)) = sanitize_position(event.x, event.y) else {
            return false;
        };
        let severity = if event.severity.is_finite() {
            event.severity.clamp(0.0, 4.0)
        } else {
            0.0
        };
        let attacker_won = event.winner == event.attacker;
        let outcome = if attacker_won && event.killed > 0 {
            CombatOutcome::AttackerBrokeThrough
        } else if !attacker_won {
            CombatOutcome::DefenderHeld
        } else {
            CombatOutcome::Skirmish
        };
        let id = self.next_hit_id;
        self.next_hit_id = self.next_hit_id.saturating_add(1);
        self.push_feed(CombatFeedEntry {
            year: event.year,
            attacker: event.attacker,
            attacker_name: event.attacker_name.to_string(),
            defender: event.defender,
            defender_name: event.defender_name.to_string(),
            outcome,
            x,
            y,
            killed: event.killed,
            injured: event.injured,
            displaced: event.displaced,
        });

        let intensity = (0.14
            + severity * 1.35
            + event.killed as f32 * 0.055
            + event.injured as f32 * 0.018
            + event.exposed as f32 * 0.004
            + event.displaced as f32 * 0.006)
            .clamp(0.12, 1.0);
        let angle = if event.angle.is_finite() {
            event.angle
        } else {
            0.0
        };
        let seed = hash_u32(id as u32 ^ 0xC0BA_17ED);
        let mut salt = 0u32;
        let next_seed = |salt_ref: &mut u32| {
            *salt_ref = salt_ref.wrapping_add(0x9E37_79B9);
            hash_u32(seed ^ *salt_ref)
        };

        // Dust kicked up at the real impact point.
        let dust_count = (2 + (intensity * 3.0) as usize).min(4);
        for i in 0..dust_count {
            let a = unit(seed, 11 + i as u32 * 7) * std::f32::consts::TAU;
            let r = 0.5 + unit(seed, 101 + i as u32 * 7) * (1.5 + intensity * 3.5);
            let _ = self.spawn_seeded(
                CombatEffectKind::DustPuff,
                x + a.cos() * r,
                y + a.sin() * r,
                a,
                intensity * (0.55 + unit(seed, 201 + i as u32) * 0.35),
                next_seed(&mut salt),
            );
        }

        // Sparks fly away from the line of attack.
        let spark_count = (1 + event.killed.min(3) as usize + usize::from(intensity > 0.55))
            .min(5);
        for i in 0..spark_count {
            let a = angle + signed(seed, 31 + i as u32 * 5) * 0.95;
            let r = 0.35 + unit(seed, 131 + i as u32 * 5) * (0.8 + intensity * 1.9);
            let _ = self.spawn_seeded(
                CombatEffectKind::Spark,
                x + a.cos() * r,
                y + a.sin() * r,
                a,
                intensity * (0.6 + unit(seed, 231 + i as u32) * 0.35),
                next_seed(&mut salt),
            );
        }

        let _ = self.spawn_seeded(
            CombatEffectKind::ImpactRing,
            x,
            y,
            angle,
            0.3 + intensity * 0.7,
            next_seed(&mut salt),
        );

        // A held line reads as shields/parries. A bloody break-through can
        // still flash a parry, but only deterministically and sparingly.
        if event.killed == 0 || intensity < 0.52 || (hash_u32(id as u32) & 3) == 0 {
            let flash_count = if event.killed == 0 { 2 } else { 1 };
            for i in 0..flash_count {
                let a = angle + std::f32::consts::PI
                    + signed(seed, 41 + i as u32 * 3) * 0.7;
                let r = 0.4 + unit(seed, 151 + i as u32) * 1.1;
                let _ = self.spawn_seeded(
                    CombatEffectKind::ShieldFlash,
                    x + a.cos() * r,
                    y + a.sin() * r,
                    a,
                    0.4 + intensity * 0.45,
                    next_seed(&mut salt),
                );
            }
        }

        // Projectile trails only when the era actually fields ranged weapons.
        if event.ranged {
            let trail_count = (1 + (intensity * 2.0) as usize).min(3);
            let lateral = std::f32::consts::FRAC_PI_2;
            for i in 0..trail_count {
                let offset = signed(seed, 51 + i as u32 * 3) * (0.8 + intensity * 2.8);
                let _ = self.spawn_seeded(
                    CombatEffectKind::ArrowTrail,
                    x + lateral.cos() * offset,
                    y + lateral.sin() * offset,
                    angle,
                    0.35 + intensity * 0.6,
                    next_seed(&mut salt),
                );
            }
        }

        // Morale only breaks when the report actually contains casualties or
        // a serious mass of wounded.
        if event.killed > 0 || event.injured >= 4 {
            let shock = (0.35 + event.killed as f32 * 0.07 + event.injured as f32 * 0.015)
                .clamp(0.35, 1.0);
            let _ = self.spawn_seeded(
                CombatEffectKind::MoraleShockwave,
                x,
                y,
                angle,
                shock,
                next_seed(&mut salt),
            );
        }
        true
    }

    /// Record a successful nuclear strike. Still no gore: a large dust plume,
    /// a double ring and one morale shockwave, all bounded like other effects.
    pub fn record_nuclear_strike(&mut self, event: NuclearVfxEvent<'_>) -> bool {
        let Some((x, y)) = sanitize_position(event.x, event.y) else {
            return false;
        };
        let id = self.next_hit_id;
        self.next_hit_id = self.next_hit_id.saturating_add(1);
        self.push_feed(CombatFeedEntry {
            year: event.year,
            attacker: event.attacker,
            attacker_name: event.attacker_name.to_string(),
            defender: event.defender,
            defender_name: event.defender_name.to_string(),
            outcome: CombatOutcome::NuclearStrike,
            x,
            y,
            killed: event.killed,
            injured: event.injured,
            displaced: event.displaced,
        });
        let intensity = (0.72
            + event.killed as f32 * 0.012
            + event.injured as f32 * 0.004
            + event.displaced as f32 * 0.005)
            .clamp(0.72, 1.0);
        let seed = hash_u32(id as u32 ^ 0x51F7_0E12);
        let mut salt = 0u32;
        let next_seed = |salt_ref: &mut u32| {
            *salt_ref = salt_ref.wrapping_add(0x9E37_79B9);
            hash_u32(seed ^ *salt_ref)
        };
        for i in 0..4u32 {
            let a = unit(seed, 17 + i * 9) * std::f32::consts::TAU;
            let r = 2.0 + unit(seed, 91 + i * 9) * 9.0;
            let _ = self.spawn_seeded(
                CombatEffectKind::DustPuff,
                x + a.cos() * r,
                y + a.sin() * r,
                a,
                intensity,
                next_seed(&mut salt),
            );
        }
        for i in 0..2u32 {
            let _ = self.spawn_seeded(
                CombatEffectKind::ImpactRing,
                x,
                y,
                i as f32 * 0.7,
                intensity,
                next_seed(&mut salt),
            );
        }
        for i in 0..4u32 {
            let a = unit(seed, 61 + i * 5) * std::f32::consts::TAU;
            let r = 1.0 + unit(seed, 121 + i * 5) * 7.0;
            let _ = self.spawn_seeded(
                CombatEffectKind::Spark,
                x + a.cos() * r,
                y + a.sin() * r,
                a,
                intensity,
                next_seed(&mut salt),
            );
        }
        let _ = self.spawn_seeded(
            CombatEffectKind::MoraleShockwave,
            x,
            y,
            0.0,
            1.0,
            next_seed(&mut salt),
        );
        true
    }

    fn push_feed(&mut self, entry: CombatFeedEntry) {
        if self.feed.len() >= MAX_COMBAT_FEED {
            self.feed.pop_front();
        }
        self.feed.push_back(entry);
        self.total_hits = self.total_hits.saturating_add(1);
    }

    pub fn effects(&self) -> &[CombatEffect] {
        &self.effects
    }

    pub fn effects_len(&self) -> usize {
        self.effects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.effects.is_empty()
    }

    pub fn feed(&self) -> impl DoubleEndedIterator<Item = &CombatFeedEntry> {
        self.feed.iter()
    }

    pub fn feed_len(&self) -> usize {
        self.feed.len()
    }

    pub fn last_feed(&self) -> Option<&CombatFeedEntry> {
        self.feed.back()
    }

    /// Camera/LOD query: only effects inside the box, capped by `max_count`.
    /// The renderer asks for fewer effects at far zoom.
    pub fn lod_effects(
        &self,
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
        max_count: usize,
    ) -> Vec<CombatEffect> {
        let cap = max_count.min(self.effects.len());
        let mut out = Vec::with_capacity(cap);
        for effect in &self.effects {
            if effect.x >= min_x
                && effect.x <= max_x
                && effect.y >= min_y
                && effect.y <= max_y
            {
                out.push(*effect);
                if out.len() >= cap {
                    break;
                }
            }
        }
        out
    }
}

fn sanitize_position(x: f32, y: f32) -> Option<(f32, f32)> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    Some((
        x.rem_euclid(GRID_W as f32),
        y.clamp(0.0, (GRID_H - 1) as f32),
    ))
}

fn deterministic_seed(x: f32, y: f32, kind: CombatEffectKind) -> u32 {
    let salt = match kind {
        CombatEffectKind::DustPuff => 0x1111_1111u32,
        CombatEffectKind::Spark => 0x2222_2222,
        CombatEffectKind::ImpactRing => 0x3333_3333,
        CombatEffectKind::ShieldFlash => 0x4444_4444,
        CombatEffectKind::ArrowTrail => 0x5555_5555,
        CombatEffectKind::MoraleShockwave => 0x6666_6666,
    };
    hash_u32(
        x.to_bits()
            .wrapping_mul(0x9E37_79B9)
            .wrapping_add(y.to_bits())
            ^ salt,
    )
}

fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

/// Deterministic 0..1 value. No RNG state is touched, so replays and saves are
/// unaffected by how many effects were drawn.
fn unit(seed: u32, salt: u32) -> f32 {
    let h = hash_u32(seed ^ salt.wrapping_mul(0x9E37_79B9));
    (h >> 8) as f32 / (1u32 << 24) as f32
}

fn signed(seed: u32, salt: u32) -> f32 {
    unit(seed, salt) * 2.0 - 1.0
}

/// Deterministic 0..1 visual jitter shared with the renderer. Kept public so
/// the draw pass can scatter dust and spark pixels without its own RNG.
pub fn vfx_unit(seed: u32, salt: u32) -> f32 {
    unit(seed, salt)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn battle<'a>(
        winner: u32,
        killed: u32,
        injured: u32,
        ranged: bool,
    ) -> BattleVfxEvent<'a> {
        BattleVfxEvent {
            year: 12.5,
            attacker: 1,
            attacker_name: "Ash",
            defender: 2,
            defender_name: "Birch",
            winner,
            x: 210.0,
            y: 180.0,
            angle: 0.35,
            killed,
            injured,
            exposed: injured + killed + 2,
            displaced: killed / 2,
            severity: 0.26,
            ranged,
        }
    }

    #[test]
    fn combat_event_spawns_effects_and_feed() {
        let mut vfx = CombatVfxWorld::new();
        vfx.begin_step();
        assert!(vfx.record_battle(battle(1, 5, 3, true)));
        assert_eq!(vfx.feed_len(), 1);
        assert!(vfx.effects_len() >= 4);
        let kinds: Vec<CombatEffectKind> = vfx.effects().iter().map(|e| e.kind).collect();
        assert!(kinds.contains(&CombatEffectKind::DustPuff));
        assert!(kinds.contains(&CombatEffectKind::Spark));
        assert!(kinds.contains(&CombatEffectKind::ImpactRing));
        assert!(kinds.contains(&CombatEffectKind::ArrowTrail));
        assert!(kinds.contains(&CombatEffectKind::MoraleShockwave));

        let entry = vfx.last_feed().expect("feed entry");
        assert_eq!(entry.attacker_name, "Ash");
        assert_eq!(entry.defender_name, "Birch");
        assert_eq!(entry.outcome, CombatOutcome::AttackerBrokeThrough);
        assert!(entry.summary().is_ascii(), "feed must stay English-only");
        for effect in vfx.effects() {
            assert!(effect.x.is_finite() && effect.y.is_finite());
            assert!(effect.intensity.is_finite());
            assert!(effect.intensity > 0.0 && effect.intensity <= 1.0);
            assert!(effect.age_secs < effect.lifetime_secs);
        }
    }

    #[test]
    fn combat_effects_cover_held_line_and_rout() {
        let mut vfx = CombatVfxWorld::new();
        vfx.begin_step();
        // A bloodless clash where the defender holds: shield flashes appear.
        assert!(vfx.record_battle(battle(2, 0, 2, true)));
        assert!(vfx
            .effects()
            .iter()
            .any(|e| e.kind == CombatEffectKind::ShieldFlash));
        assert_eq!(
            vfx.last_feed().map(|e| e.outcome),
            Some(CombatOutcome::DefenderHeld)
        );

        vfx.begin_step();
        // A lethal break-through: morale shockwave and sparks appear.
        assert!(vfx.record_battle(battle(1, 8, 6, false)));
        assert!(vfx
            .effects()
            .iter()
            .any(|e| e.kind == CombatEffectKind::MoraleShockwave));
        assert_eq!(
            vfx.last_feed().map(|e| e.outcome),
            Some(CombatOutcome::AttackerBrokeThrough)
        );
    }

    #[test]
    fn combat_effects_are_capped_and_expire() {
        let mut vfx = CombatVfxWorld::new();
        for _ in 0..64 {
            vfx.begin_step();
            for i in 0..64 {
                vfx.spawn_effect(
                    CombatEffectKind::DustPuff,
                    (i * 3) as f32 % GRID_W as f32,
                    (i * 2) as f32 % GRID_H as f32,
                    0.0,
                    0.6,
                );
            }
            assert!(vfx.spawned_this_step <= MAX_SPAWNS_PER_STEP);
            assert!(vfx.effects_len() <= MAX_COMBAT_EFFECTS);
        }
        assert_eq!(vfx.effects_len(), MAX_COMBAT_EFFECTS);
        assert!(vfx.total_dropped > 0);
        vfx.tick(2.0);
        assert!(vfx.is_empty(), "all bounded effects must expire");
    }

    #[test]
    fn combat_effects_fade_deterministically() {
        let mut a = CombatVfxWorld::new();
        let mut b = CombatVfxWorld::new();
        for world in [&mut a, &mut b] {
            world.begin_step();
            assert!(world.record_battle(battle(1, 4, 2, true)));
        }
        assert_eq!(a.feed_len(), b.feed_len());
        assert_eq!(a.effects_len(), b.effects_len());
        for (ea, eb) in a.effects().iter().zip(b.effects()) {
            assert_eq!(ea.kind, eb.kind);
            assert_eq!(ea.x.to_bits(), eb.x.to_bits());
            assert_eq!(ea.y.to_bits(), eb.y.to_bits());
            assert_eq!(ea.seed, eb.seed);
            assert_eq!(ea.intensity.to_bits(), eb.intensity.to_bits());
        }
        let fresh = a.effects()[0].freshness();
        assert!((fresh - 1.0).abs() < 1e-6);
        a.tick(0.12);
        let faded = a.effects()[0].freshness();
        assert!(faded < fresh && faded > 0.0);
        a.tick(2.0);
        assert!(a.is_empty());
        // Feed history survives effect expiry and stays bounded.
        assert_eq!(a.feed_len(), 1);
        for _ in 0..(MAX_COMBAT_FEED + 10) {
            a.begin_step();
            a.record_battle(battle(1, 1, 0, false));
        }
        assert_eq!(a.feed_len(), MAX_COMBAT_FEED);
    }

    #[test]
    fn combat_effects_reject_invalid_positions() {
        let mut vfx = CombatVfxWorld::new();
        vfx.begin_step();
        assert!(!vfx.spawn_effect(CombatEffectKind::Spark, f32::NAN, 10.0, 0.0, 0.5));
        assert!(!vfx.spawn_effect(CombatEffectKind::Spark, 10.0, f32::INFINITY, 0.0, 0.5));
        let mut bad = battle(1, 1, 1, true);
        bad.x = f32::NAN;
        assert!(!vfx.record_battle(bad));
        assert!(vfx.is_empty());
        assert_eq!(vfx.feed_len(), 0);

        assert!(vfx.spawn_effect(CombatEffectKind::Spark, -9.0, 9_999.0, 99.0, 3.0));
        let e = vfx.effects()[0];
        assert!(e.x >= 0.0 && e.x < GRID_W as f32);
        assert!(e.y >= 0.0 && e.y <= (GRID_H - 1) as f32);
        assert!(e.angle.is_finite());
        assert!(e.intensity <= 1.0);
    }

    #[test]
    fn combat_lod_query_is_bounded() {
        let mut vfx = CombatVfxWorld::new();
        for i in 0..12 {
            vfx.begin_step();
            vfx.spawn_effect(CombatEffectKind::Spark, 20.0 + i as f32, 20.0, 0.0, 0.7);
        }
        let visible = vfx.lod_effects(0.0, 0.0, 40.0, 40.0, 5);
        assert_eq!(visible.len(), 5);
        let outside = vfx.lod_effects(400.0, 400.0, 420.0, 420.0, 5);
        assert!(outside.is_empty());
    }
}
