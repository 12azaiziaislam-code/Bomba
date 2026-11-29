//! Bounded, deterministic chronicle of loss.
//!
//! The simulation already computes *that* people died (injury, infection,
//! starvation, combat) and *that* a tribe vanished (`CivilizationSystem` drops
//! zero-member tribes). What it never explained was *why* a village emptied or
//! a house lost its residents. This layer turns those existing signals into a
//! short, human-readable history:
//!
//! ```text
//! Year 3.2: 47 died of fever near (214, 96)
//! Year 3.3: Keshia was abandoned — 12 gone near (210, 94)
//! Year 3.4: Keshia is gone — last 4 lost near (210, 94)
//! ```
//!
//! Design constraints:
//! * **Bounded**: at most [`MAX_AFTERMATH_EVENTS`] events, [`MAX_WATCHES`]
//!   tracked settlements and [`MAX_PENDING_DEATHS`] partial death buckets.
//! * **Deterministic**: no RNG is consumed. Everything is a fold over iteration
//!   order that is already deterministic (being rows, tribe order, pulse order).
//! * **Rebuildable / in-memory**: the event log is persisted from
//!   `WORLD_VERSION` 10 on, but the per-settlement watches and pending death
//!   buckets are rebuilt from live signals. Older saves load with an empty log.
//! * **No repeat spam**: abandonment, famine, outbreak and extinction are each
//!   latched per settlement, so one collapse produces one line, not one per
//!   frame.

use std::collections::VecDeque;

use crate::sim::beings::DeathCause;
use crate::sim::planet::{GRID_H, GRID_W};

/// Hard cap on remembered aftermath events.
pub const MAX_AFTERMATH_EVENTS: usize = 512;
/// Hard cap on per-settlement watch records.
pub const MAX_WATCHES: usize = 64;
/// Hard cap on partial (sub-threshold) death buckets.
pub const MAX_PENDING_DEATHS: usize = 64;
/// Hard cap on per-step death reports carried out of the beings layer.
pub const MAX_DEATH_PULSES: usize = 256;
/// Hard cap on tribe-fall notices retained by the civilization layer.
pub const MAX_TRIBE_FALLS: usize = 32;
/// Deaths of one cause in one place needed before a line is written.
pub const MASS_DEATH_THRESHOLD: u32 = 3;
/// Spatial bucket size (tiles) used to coalesce deaths into one event.
const DEATH_BUCKET: f32 = 24.0;
/// Settlement size below which "most members left" is not treated as a collapse.
const MIN_SETTLEMENT_FOR_ABANDONMENT: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    Migration,
    MassDeath,
    PlagueOutbreak,
    Famine,
    WarRaid,
    BuildingCollapse,
    Abandonment,
    Extinction,
}

impl EventKind {
    pub const ALL: [EventKind; 8] = [
        EventKind::Migration,
        EventKind::MassDeath,
        EventKind::PlagueOutbreak,
        EventKind::Famine,
        EventKind::WarRaid,
        EventKind::BuildingCollapse,
        EventKind::Abandonment,
        EventKind::Extinction,
    ];

    pub fn label(self) -> &'static str {
        match self {
            EventKind::Migration => "migration",
            EventKind::MassDeath => "mass death",
            EventKind::PlagueOutbreak => "outbreak",
            EventKind::Famine => "famine",
            EventKind::WarRaid => "raid",
            EventKind::BuildingCollapse => "collapse",
            EventKind::Abandonment => "abandonment",
            EventKind::Extinction => "extinction",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    Famine,
    Plague,
    War,
    Disaster,
    Starvation,
    Disease,
    Unknown,
}

impl Cause {
    pub const ALL: [Cause; 7] = [
        Cause::Famine,
        Cause::Plague,
        Cause::War,
        Cause::Disaster,
        Cause::Starvation,
        Cause::Disease,
        Cause::Unknown,
    ];

    /// Human-readable cause, used inside event text.
    pub fn phrase(self) -> &'static str {
        match self {
            Cause::Famine => "hunger",
            Cause::Plague => "plague",
            Cause::War => "war",
            Cause::Disaster => "the disaster",
            Cause::Starvation => "starvation",
            Cause::Disease => "fever",
            Cause::Unknown => "unknown causes",
        }
    }

    pub fn from_death(cause: DeathCause) -> Cause {
        match cause {
            DeathCause::Starvation => Cause::Starvation,
            DeathCause::Disease | DeathCause::Infection => Cause::Disease,
            DeathCause::Wound
            | DeathCause::Bleeding
            | DeathCause::Shock
            | DeathCause::Combat => Cause::War,
            DeathCause::Disaster | DeathCause::Nuclear => Cause::Disaster,
            DeathCause::OldAge | DeathCause::Predation | DeathCause::Unknown => Cause::Unknown,
        }
    }
}

/// One line in the chronicle.
#[derive(Clone, Debug)]
pub struct AftermathEvent {
    pub year: f64,
    pub x: f32,
    pub y: f32,
    pub tribe: Option<u32>,
    pub kind: EventKind,
    pub count: u32,
    pub cause: Cause,
    pub text: String,
}

impl AftermathEvent {
    pub fn line(&self) -> &str {
        &self.text
    }
}

/// Bounded ring of aftermath events plus lifetime counters.
#[derive(Clone, Debug, Default)]
pub struct AftermathLog {
    events: VecDeque<AftermathEvent>,
    pub total_recorded: u64,
    pub dropped: u64,
}

impl AftermathLog {
    /// Appends an event, dropping the oldest once the cap is reached.
    pub fn record(&mut self, event: AftermathEvent) {
        while self.events.len() >= MAX_AFTERMATH_EVENTS {
            self.events.pop_front();
            self.dropped = self.dropped.saturating_add(1);
        }
        self.events.push_back(event);
        self.total_recorded = self.total_recorded.saturating_add(1);
    }

    /// The most recent `limit` events, oldest first.
    pub fn recent(&self, limit: usize) -> Vec<&AftermathEvent> {
        let skip = self.events.len().saturating_sub(limit);
        self.events.iter().skip(skip).collect()
    }

    /// Events within `radius` tiles of `(x, y)`, oldest first. The world is
    /// toroidal horizontally and vertically, so distance wraps.
    pub fn near(&self, x: f32, y: f32, radius: f32) -> Vec<&AftermathEvent> {
        let r2 = radius.max(0.0) * radius.max(0.0);
        self.events
            .iter()
            .filter(|ev| {
                let dx = wrapped_delta(ev.x, x, GRID_W as f32);
                let dy = wrapped_delta(ev.y, y, GRID_H as f32);
                dx * dx + dy * dy <= r2
            })
            .collect()
    }

    /// A short chronicle for one settlement, newest last.
    pub fn summary_for_tribe(&self, tribe: u32) -> String {
        let mut lines: Vec<&str> = self
            .events
            .iter()
            .filter(|ev| ev.tribe == Some(tribe))
            .map(|ev| ev.text.as_str())
            .collect();
        if lines.is_empty() {
            return format!("No aftermath recorded for tribe #{}.", tribe);
        }
        if lines.len() > 6 {
            lines.drain(..lines.len() - 6);
        }
        lines.join("\n")
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &AftermathEvent> {
        self.events.iter()
    }

    pub fn clear(&mut self) {
        self.events.clear();
    }

    /// Rebuild the ring from a checkpoint. More than
    /// [`MAX_AFTERMATH_EVENTS`] restored rows keep only the newest, matching
    /// [`AftermathLog::record`]'s eviction order.
    pub fn restore(
        mut events: VecDeque<AftermathEvent>,
        total_recorded: u64,
        dropped: u64,
    ) -> Self {
        if events.len() > MAX_AFTERMATH_EVENTS {
            let excess = events.len() - MAX_AFTERMATH_EVENTS;
            events.drain(..excess);
        }
        Self {
            events,
            total_recorded,
            dropped,
        }
    }
}

/// One death reported by [`crate::sim::beings::BeingsWorld`] during a step.
/// The simulation already knows where and for whom the being died; this carries
/// that context out of the hot loop without changing the save format.
#[derive(Clone, Copy, Debug)]
pub struct DeathPulse {
    pub year: f64,
    pub x: f32,
    pub y: f32,
    pub tribe: Option<u32>,
    pub cause: DeathCause,
}

/// A settlement removed by [`crate::sim::civilization::CivilizationSystem`]
/// after its last member died or left. Owned because the tribe itself is gone.
#[derive(Clone, Debug)]
pub struct TribeFall {
    pub year: f64,
    pub id: u32,
    pub name: String,
    pub x: f32,
    pub y: f32,
    pub members: u32,
    pub buildings: u32,
    pub food: f32,
}

/// Borrowed per-tick view of a living settlement. Using a view keeps this
/// module independent of the full `Tribe` layout and easy to test.
#[derive(Clone, Copy, Debug)]
pub struct TribeView<'a> {
    pub id: u32,
    pub name: &'a str,
    pub x: f32,
    pub y: f32,
    pub members: u32,
    pub buildings: u32,
    pub food: f32,
    pub at_war: bool,
}

#[derive(Clone, Debug)]
struct TribeWatch {
    id: u32,
    name: String,
    x: f32,
    y: f32,
    members: u32,
    buildings: u32,
    food: f32,
    at_war: bool,
    /// Extinction already written; never write it again for this id.
    ended: bool,
    abandonment_logged: bool,
    famine_logged: bool,
}

#[derive(Clone, Debug)]
struct PendingDeaths {
    tribe: Option<u32>,
    cause: Cause,
    x: f32,
    y: f32,
    count: u32,
}

/// World-level aftermath state owned by [`crate::sim::Simulation`].
#[derive(Clone, Debug, Default)]
pub struct AftermathWorld {
    pub log: AftermathLog,
    watches: VecDeque<TribeWatch>,
    pending: Vec<PendingDeaths>,
    last_alive: usize,
    last_infected: usize,
    outbreak_active: bool,
    pub total_deaths_seen: u64,
}

impl AftermathWorld {
    pub fn new() -> Self {
        Self::default()
    }

    /// Runs one attribution pass. `pulses` are deaths drained from the beings
    /// layer for this frame, `falls` are tribes the civilization layer removed,
    /// and `tribes` is the surviving settlement list.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        year: f64,
        tribes: &[TribeView<'_>],
        falls: &[TribeFall],
        pulses: &[DeathPulse],
        alive: usize,
        infected: usize,
    ) {
        let deaths_by_tribe = self.ingest_deaths(year, pulses);
        for fall in falls {
            self.record_fall(year, fall);
        }
        self.observe_tribes(year, tribes, &deaths_by_tribe);
        self.observe_outbreak(year, tribes, infected);
        self.last_alive = alive;
        self.last_infected = infected;
    }

    /// Drain-safe entry point for callers that attribute a single death
    /// immediately. Returns the public log for convenient inspection.
    pub fn record_death(&mut self, year: f64, pulse: DeathPulse) {
        self.ingest_deaths(year, &[pulse]);
    }

    /// Feeds accumulated deaths into per-place/per-cause buckets. Counts below
    /// [`MASS_DEATH_THRESHOLD`] stay pending so a slow famine still becomes one
    /// readable line instead of vanishing or spamming one line per day.
    fn ingest_deaths(
        &mut self,
        year: f64,
        pulses: &[DeathPulse],
    ) -> Vec<(Option<u32>, u32)> {
        let mut by_tribe: Vec<(Option<u32>, u32)> = Vec::new();
        for pulse in pulses {
            self.total_deaths_seen = self.total_deaths_seen.saturating_add(1);
            if let Some(entry) = by_tribe.iter_mut().find(|(t, _)| *t == pulse.tribe) {
                entry.1 += 1;
            } else {
                by_tribe.push((pulse.tribe, 1));
            }
            let cause = Cause::from_death(pulse.cause);
            if let Some(bucket) = self.pending.iter_mut().find(|b| {
                b.tribe == pulse.tribe
                    && b.cause == cause
                    && wrapped_delta(b.x, pulse.x, GRID_W as f32).abs() <= DEATH_BUCKET
                    && wrapped_delta(b.y, pulse.y, GRID_H as f32).abs() <= DEATH_BUCKET
            }) {
                bucket.count = bucket.count.saturating_add(1);
            } else {
                if self.pending.len() >= MAX_PENDING_DEATHS {
                    // Deterministic eviction: flush the oldest bucket if it is
                    // already meaningful, otherwise drop the partial count.
                    let old = self.pending.remove(0);
                    if old.count >= MASS_DEATH_THRESHOLD {
                        self.record_death_bucket(year, old);
                    }
                }
                self.pending.push(PendingDeaths {
                    tribe: pulse.tribe,
                    cause,
                    x: pulse.x,
                    y: pulse.y,
                    count: 1,
                });
            }
        }

        let mut keep: Vec<PendingDeaths> = Vec::with_capacity(self.pending.len());
        let drained: Vec<PendingDeaths> = self.pending.drain(..).collect();
        for bucket in drained {
            if bucket.count >= MASS_DEATH_THRESHOLD {
                self.record_death_bucket(year, bucket);
            } else {
                keep.push(bucket);
            }
        }
        self.pending = keep;
        by_tribe
    }

    fn record_death_bucket(&mut self, year: f64, bucket: PendingDeaths) {
        let kind = if bucket.count >= MASS_DEATH_THRESHOLD * 4 {
            EventKind::MassDeath
        } else {
            match bucket.cause {
                Cause::Starvation | Cause::Famine => EventKind::Famine,
                Cause::Disease | Cause::Plague => EventKind::PlagueOutbreak,
                Cause::War => EventKind::WarRaid,
                _ => EventKind::MassDeath,
            }
        };
        let name = self
            .watch_name(bucket.tribe)
            .unwrap_or("the settlement")
            .to_string();
        let text = render_death(year, kind, bucket.count, bucket.cause, bucket.x, bucket.y, &name);
        self.log.record(AftermathEvent {
            year,
            x: bucket.x,
            y: bucket.y,
            tribe: bucket.tribe,
            kind,
            count: bucket.count,
            cause: bucket.cause,
            text,
        });
    }

    fn record_fall(&mut self, year: f64, fall: &TribeFall) {
        // The civilization layer drains falls once, but guard against a
        // caller that replays history so extinction is never spammed.
        if self
            .log
            .iter()
            .rev()
            .any(|ev| ev.tribe == Some(fall.id) && ev.kind == EventKind::Extinction)
        {
            return;
        }
        let mut members = fall.members;
        if let Some(watch) = self.watches.iter_mut().find(|w| w.id == fall.id) {
            if watch.ended {
                return;
            }
            members = members.max(watch.members);
            watch.ended = true;
            watch.members = 0;
        }
        members = members.max(1);
        let cause = self
            .last_cause_for_tribe(fall.id)
            .unwrap_or(Cause::Unknown);
        let text = format!(
            "Year {:.1}: {} is gone — last {} lost near ({:.0}, {:.0})",
            year,
            fall.name,
            members,
            fall.x,
            fall.y
        );
        self.log.record(AftermathEvent {
            year,
            x: fall.x,
            y: fall.y,
            tribe: Some(fall.id),
            kind: EventKind::Extinction,
            count: members,
            cause,
            text,
        });
    }

    fn observe_tribes(
        &mut self,
        year: f64,
        tribes: &[TribeView<'_>],
        deaths_by_tribe: &[(Option<u32>, u32)],
    ) {
        for view in tribes {
            let Some(pos) = self.watches.iter().position(|w| w.id == view.id) else {
                self.push_watch(view);
                continue;
            };
            if self.watches[pos].ended {
                continue;
            }
            let deaths = deaths_by_tribe
                .iter()
                .filter(|(t, _)| *t == Some(view.id))
                .map(|(_, n)| *n)
                .sum::<u32>();
            let mut events: Vec<AftermathEvent> = Vec::with_capacity(3);
            {
                let watch = &self.watches[pos];
                let prev_members = watch.members;
                let drop = prev_members.saturating_sub(view.members);

                if view.members == 0 {
                    events.push(self.make_event(
                        year,
                        view,
                        EventKind::Extinction,
                        prev_members.max(1),
                        Cause::Unknown,
                        format!(
                            "Year {:.1}: {} is empty — {} gone near ({:.0}, {:.0})",
                            year, view.name, prev_members, view.x, view.y
                        ),
                    ));
                } else if prev_members >= MIN_SETTLEMENT_FOR_ABANDONMENT
                    && view.members * 100 <= prev_members * 12
                    && !watch.abandonment_logged
                {
                    events.push(self.make_event(
                        year,
                        view,
                        EventKind::Abandonment,
                        drop,
                        if view.at_war {
                            Cause::War
                        } else {
                            Cause::Unknown
                        },
                        format!(
                            "Year {:.1}: {} was abandoned — {} gone, {} remained near ({:.0}, {:.0})",
                            year, view.name, drop, view.members, view.x, view.y
                        ),
                    ));
                } else if drop >= 4 && drop > deaths.saturating_add(2) {
                    // People are missing but the settlement survives: this is
                    // emigration, not a massacre.
                    events.push(self.make_event(
                        year,
                        view,
                        EventKind::Migration,
                        drop.saturating_sub(deaths),
                        if view.food < view.members as f32 * 0.5 {
                            Cause::Famine
                        } else {
                            Cause::Unknown
                        },
                        format!(
                            "Year {:.1}: {} people left {} near ({:.0}, {:.0})",
                            year,
                            drop.saturating_sub(deaths),
                            view.name,
                            view.x,
                            view.y
                        ),
                    ));
                }

                if view.buildings < watch.buildings && view.members > 0 {
                    events.push(self.make_event(
                        year,
                        view,
                        EventKind::BuildingCollapse,
                        watch.buildings - view.buildings,
                        Cause::Disaster,
                        format!(
                            "Year {:.1}: {} buildings collapsed in {} near ({:.0}, {:.0})",
                            year,
                            watch.buildings - view.buildings,
                            view.name,
                            view.x,
                            view.y
                        ),
                    ));
                }

                let hungry = view.members >= 5 && view.food < view.members as f32 * 0.15;
                if hungry && !watch.famine_logged {
                    events.push(self.make_event(
                        year,
                        view,
                        EventKind::Famine,
                        view.members,
                        Cause::Famine,
                        format!(
                            "Year {:.1}: food ran out in {} — {} at risk near ({:.0}, {:.0})",
                            year, view.name, view.members, view.x, view.y
                        ),
                    ));
                }
            }

            let watch = &mut self.watches[pos];
            watch.name.clear();
            watch.name.push_str(view.name);
            watch.x = view.x;
            watch.y = view.y;
            watch.members = view.members;
            watch.buildings = view.buildings;
            watch.food = view.food;
            watch.at_war = view.at_war;
            if watch.famine_logged && view.food > view.members as f32 * 0.75 {
                watch.famine_logged = false;
            }
            if watch.abandonment_logged && view.members > MIN_SETTLEMENT_FOR_ABANDONMENT {
                // Only suppress duplicates while the settlement stays small.
                watch.abandonment_logged = false;
            }
            for ev in events {
                let is_abandonment = ev.kind == EventKind::Abandonment;
                let is_famine = ev.kind == EventKind::Famine;
                let is_extinction = ev.kind == EventKind::Extinction;
                self.log.record(ev);
                let watch = &mut self.watches[pos];
                if is_abandonment {
                    watch.abandonment_logged = true;
                }
                if is_famine {
                    watch.famine_logged = true;
                }
                if is_extinction {
                    watch.ended = true;
                }
            }
        }

        // A watched settlement that is no longer in the live list vanished
        // without a fall notice (for example a scripted removal or a test).
        let missing: Vec<(usize, u32, String, f32, f32, u32)> = self
            .watches
            .iter()
            .enumerate()
            .filter(|(_, w)| !w.ended && !tribes.iter().any(|v| v.id == w.id))
            .map(|(pos, w)| (pos, w.id, w.name.clone(), w.x, w.y, w.members.max(1)))
            .collect();
        for (pos, id, name, x, y, members) in missing {
            self.watches[pos].ended = true;
            let cause = self.last_cause_for_tribe(id).unwrap_or(Cause::Unknown);
            let text = format!(
                "Year {:.1}: {} is gone — last {} lost near ({:.0}, {:.0})",
                year, name, members, x, y
            );
            self.log.record(AftermathEvent {
                year,
                x,
                y,
                tribe: Some(id),
                kind: EventKind::Extinction,
                count: members,
                cause,
                text,
            });
        }
    }

    fn observe_outbreak(&mut self, year: f64, tribes: &[TribeView<'_>], infected: usize) {
        let rising = infected > self.last_infected;
        let threshold = (self.last_alive.max(40) / 40).clamp(1, 4);
        if !self.outbreak_active && rising && infected >= 3 && infected >= self.last_infected + threshold
        {
            self.outbreak_active = true;
            if let Some(tribe) = tribes.iter().max_by_key(|t| t.members) {
                // A disease death bucket may already have written an outbreak
                // line for this settlement this frame; do not double-report.
                let already = self.log.iter().any(|ev| {
                    ev.year == year
                        && ev.tribe == Some(tribe.id)
                        && ev.kind == EventKind::PlagueOutbreak
                });
                if already {
                    return;
                }
                let text = format!(
                    "Year {:.1}: fever spread through {} — {} infected near ({:.0}, {:.0})",
                    year, tribe.name, infected, tribe.x, tribe.y
                );
                self.log.record(AftermathEvent {
                    year,
                    x: tribe.x,
                    y: tribe.y,
                    tribe: Some(tribe.id),
                    kind: EventKind::PlagueOutbreak,
                    count: infected.min(u32::MAX as usize) as u32,
                    cause: Cause::Disease,
                    text,
                });
            }
        } else if self.outbreak_active && infected < self.last_infected.max(2) / 2 {
            self.outbreak_active = false;
        }
    }

    fn make_event(
        &self,
        year: f64,
        view: &TribeView<'_>,
        kind: EventKind,
        count: u32,
        cause: Cause,
        text: String,
    ) -> AftermathEvent {
        AftermathEvent {
            year,
            x: view.x,
            y: view.y,
            tribe: Some(view.id),
            kind,
            count,
            cause,
            text,
        }
    }

    fn push_watch(&mut self, view: &TribeView<'_>) {
        if self.watches.len() >= MAX_WATCHES {
            // Prefer evicting a settlement that already ended, then the oldest
            // record. Deterministic and bounded.
            let pos = self
                .watches
                .iter()
                .position(|w| w.ended)
                .unwrap_or(0);
            self.watches.remove(pos);
        }
        self.watches.push_back(TribeWatch {
            id: view.id,
            name: view.name.to_string(),
            x: view.x,
            y: view.y,
            members: view.members,
            buildings: view.buildings,
            food: view.food,
            at_war: view.at_war,
            ended: false,
            abandonment_logged: false,
            famine_logged: false,
        });
    }

    fn watch_name(&self, tribe: Option<u32>) -> Option<&str> {
        let id = tribe?;
        self.watches
            .iter()
            .find(|w| w.id == id)
            .map(|w| w.name.as_str())
    }

    fn last_cause_for_tribe(&self, tribe: u32) -> Option<Cause> {
        self.log
            .events
            .iter()
            .rev()
            .find(|ev| ev.tribe == Some(tribe) && ev.cause != Cause::Unknown)
            .map(|ev| ev.cause)
    }

    pub fn recent(&self, limit: usize) -> Vec<&AftermathEvent> {
        self.log.recent(limit)
    }

    pub fn near(&self, x: f32, y: f32, radius: f32) -> Vec<&AftermathEvent> {
        self.log.near(x, y, radius)
    }

    pub fn summary_for_tribe(&self, tribe: u32) -> String {
        self.log.summary_for_tribe(tribe)
    }

    pub fn len(&self) -> usize {
        self.log.len()
    }

    pub fn is_empty(&self) -> bool {
        self.log.is_empty()
    }

    pub fn watched_len(&self) -> usize {
        self.watches.len()
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
}

fn render_death(
    year: f64,
    kind: EventKind,
    count: u32,
    cause: Cause,
    x: f32,
    y: f32,
    tribe_name: &str,
) -> String {
    match kind {
        EventKind::Famine => format!(
            "Year {:.1}: {} starved in {} near ({:.0}, {:.0})",
            year, count, tribe_name, x, y
        ),
        EventKind::WarRaid => format!(
            "Year {:.1}: {} killed in a raid on {} near ({:.0}, {:.0})",
            year, count, tribe_name, x, y
        ),
        EventKind::PlagueOutbreak => format!(
            "Year {:.1}: {} fell to {} in {} near ({:.0}, {:.0})",
            year,
            count,
            cause.phrase(),
            tribe_name,
            x,
            y
        ),
        _ => format!(
            "Year {:.1}: {} died of {} near ({:.0}, {:.0})",
            year,
            count,
            cause.phrase(),
            x,
            y
        ),
    }
}

/// Shortest signed delta on a wrapping axis.
#[inline]
fn wrapped_delta(from: f32, to: f32, size: f32) -> f32 {
    let mut d = to - from;
    if d > size * 0.5 {
        d -= size;
    } else if d < -size * 0.5 {
        d += size;
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pulse(x: f32, y: f32, tribe: Option<u32>, cause: DeathCause) -> DeathPulse {
        DeathPulse {
            year: 0.0,
            x,
            y,
            tribe,
            cause,
        }
    }

    fn view<'a>(id: u32, name: &'a str, members: u32, food: f32) -> TribeView<'a> {
        TribeView {
            id,
            name,
            x: 100.0,
            y: 80.0,
            members,
            buildings: 10,
            food,
            at_war: false,
        }
    }

    #[test]
    fn deaths_are_attributed_by_cause_place_and_text() {
        let mut world = AftermathWorld::new();
        let tribes = [view(7, "Keshia", 40, 90.0)];
        world.step(0.0, &tribes, &[], &[], 40, 0);
        let pulses: Vec<DeathPulse> = (0..5)
            .map(|_| pulse(104.0, 82.0, Some(7), DeathCause::Disease))
            .collect();
        world.step(3.2, &tribes, &[], &pulses, 35, 5);

        assert_eq!(world.len(), 1);
        let ev = world.recent(1)[0];
        assert_eq!(ev.kind, EventKind::PlagueOutbreak);
        assert_eq!(ev.cause, Cause::Disease);
        assert_eq!(ev.count, 5);
        assert_eq!(ev.year, 3.2);
        assert!(ev.text.starts_with("Year 3.2: 5 fell to fever"));
        assert!(ev.text.contains("(104, 82)"));
        assert!(world.summary_for_tribe(7).contains("fever"));
    }

    #[test]
    fn slow_famine_accumulates_into_one_line() {
        let mut world = AftermathWorld::new();
        let tribes = [view(3, "Rill", 30, 2.0)];
        world.step(0.0, &tribes, &[], &[], 30, 0);
        for day in 1..=5 {
            world.step(
                day as f64 * 0.1,
                &tribes,
                &[],
                &[pulse(100.0, 80.0, Some(3), DeathCause::Starvation)],
                30,
                0,
            );
        }
        let events = world.recent(10);
        let starvation: Vec<&AftermathEvent> = events
            .into_iter()
            .filter(|e| e.cause == Cause::Starvation)
            .collect();
        assert_eq!(starvation.len(), 1, "sub-threshold deaths coalesce");
        assert_eq!(starvation[0].kind, EventKind::Famine);
        assert_eq!(starvation[0].count, 3);
        assert_eq!(starvation[0].cause, Cause::Starvation);
    }

    #[test]
    fn extinction_is_detected_once_even_with_repeated_steps() {
        let mut world = AftermathWorld::new();
        let tribes = [view(9, "Orem", 25, 10.0)];
        world.step(1.0, &tribes, &[], &[], 25, 0);
        let fall = TribeFall {
            year: 2.0,
            id: 9,
            name: "Orem".into(),
            x: 100.0,
            y: 80.0,
            members: 0,
            buildings: 4,
            food: 0.0,
        };
        world.step(2.0, &[], &[fall.clone()], &[], 0, 0);
        world.step(2.5, &[], &[fall.clone()], &[], 0, 0);
        world.step(3.0, &[], &[], &[], 0, 0);

        let extinctions: Vec<&AftermathEvent> = world
            .recent(MAX_AFTERMATH_EVENTS)
            .into_iter()
            .filter(|e| e.kind == EventKind::Extinction)
            .collect();
        assert_eq!(extinctions.len(), 1);
        assert_eq!(extinctions[0].count, 25, "last known population is used");
        assert!(extinctions[0].text.contains("Orem is gone"));
    }

    #[test]
    fn abandonment_and_migration_are_distinguished() {
        let mut world = AftermathWorld::new();
        let big = [view(4, "Sarn", 60, 40.0)];
        world.step(1.0, &big, &[], &[], 60, 0);

        // The settlement still exists but most people are gone.
        let small = [view(4, "Sarn", 4, 40.0)];
        world.step(1.2, &small, &[], &[], 4, 0);
        let recent = world.recent(4);
        assert!(recent.iter().any(|e| e.kind == EventKind::Abandonment));

        // Another settlement loses people to emigration but survives.
        let before = [view(5, "Tesh", 40, 90.0)];
        world.step(2.0, &before, &[], &[], 40, 0);
        let after = [view(5, "Tesh", 30, 90.0)];
        world.step(2.1, &after, &[], &[], 30, 0);
        let migrations: Vec<&AftermathEvent> = world
            .recent(10)
            .into_iter()
            .filter(|e| e.kind == EventKind::Migration)
            .collect();
        assert_eq!(migrations.len(), 1);
        assert_eq!(migrations[0].count, 10);
        assert!(migrations[0].text.contains("people left Tesh"));
    }

    #[test]
    fn log_is_bounded_and_torus_aware() {
        let mut log = AftermathLog::default();
        for i in 0..(MAX_AFTERMATH_EVENTS * 3) {
            log.record(AftermathEvent {
                year: i as f64,
                x: 5.0,
                y: 5.0,
                tribe: Some(1),
                kind: EventKind::MassDeath,
                count: 1,
                cause: Cause::Unknown,
                text: format!("event {i}"),
            });
        }
        assert_eq!(log.len(), MAX_AFTERMATH_EVENTS);
        assert_eq!(log.recent(10).len(), 10);
        assert!(log.total_recorded > MAX_AFTERMATH_EVENTS as u64);
        assert!(log.dropped > 0);

        // Wrap-around: an event at x=2 is near x=GRID_W-2.
        log.clear();
        log.record(AftermathEvent {
            year: 1.0,
            x: 2.0,
            y: 2.0,
            tribe: Some(1),
            kind: EventKind::Famine,
            count: 4,
            cause: Cause::Famine,
            text: "wrapped".into(),
        });
        assert_eq!(
            log.near(GRID_W as f32 - 2.0, GRID_H as f32 - 2.0, 6.0).len(),
            1
        );
        assert!(log.near(300.0, 300.0, 6.0).is_empty());
    }

    #[test]
    fn pending_and_watches_stay_bounded_under_churn() {
        let mut world = AftermathWorld::new();
        for i in 0..300 {
            let name = format!("T{i}");
            let v = TribeView {
                id: i as u32,
                name: &name,
                x: (i as f32 * 7.0) % GRID_W as f32,
                y: (i as f32 * 5.0) % GRID_H as f32,
                members: 10,
                buildings: 2,
                food: 10.0,
                at_war: false,
            };
            world.step(i as f64, &[v], &[], &[], 10, 0);
            // One death per settlement stays below the event threshold.
            world.step(
                i as f64,
                &[v],
                &[],
                &[pulse(v.x, v.y, Some(i as u32), DeathCause::Unknown)],
                10,
                0,
            );
        }
        assert!(world.len() <= MAX_AFTERMATH_EVENTS);
        assert!(world.watched_len() <= MAX_WATCHES);
        assert!(world.pending_len() <= MAX_PENDING_DEATHS);
    }

    #[test]
    fn building_collapse_and_outbreak_are_attributed() {
        let mut world = AftermathWorld::new();
        let intact = [view(2, "Bree", 30, 80.0)];
        world.step(1.0, &intact, &[], &[], 30, 0);

        let damaged = [TribeView {
            buildings: 6,
            ..intact[0]
        }];
        world.step(1.1, &damaged, &[], &[], 30, 0);
        assert!(world
            .recent(4)
            .iter()
            .any(|e| e.kind == EventKind::BuildingCollapse && e.count == 4));

        world.step(1.2, &damaged, &[], &[], 30, 30);
        assert!(world
            .recent(4)
            .iter()
            .any(|e| e.kind == EventKind::PlagueOutbreak));
    }
}
