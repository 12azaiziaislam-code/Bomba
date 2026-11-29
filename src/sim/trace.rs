//! Bounded, per-being decision traces.
//!
//! Every full cognition tick records the sensor vector fed to the brain, the
//! output vector it produced, the winning action and the reward actually
//! applied that tick. Traces live in memory only (they are not part of the save
//! stream) and each ring is capped, so tracing cannot grow without bound.
//!
//! The hot path only copies fixed-size arrays into a pre-allocated ring. CSV
//! formatting allocates, but it is an explicit inspector action, never part of
//! the simulation loop.

use crate::sim::brain::{NUM_INPUTS, NUM_OUTPUTS, OUTPUT_LABELS};

/// Maximum number of retained decisions per being. Oldest entries are dropped.
pub const TRACE_CAP: usize = 96;
/// Compact inspector window.
pub const RECENT_TRACE_ENTRIES: usize = 12;

/// One replayable decision: what the citizen sensed, what it did and what the
/// world returned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TraceEntry {
    pub tick: u64,
    pub day: f64,
    pub inputs: [f32; NUM_INPUTS],
    pub outputs: [f32; NUM_OUTPUTS],
    /// Index of the strongest output (see [`action_from_outputs`]).
    pub action: u8,
    /// Reward actually applied to the brain for this decision.
    pub reward: f32,
    pub energy: f32,
    pub recurrent: bool,
}

impl TraceEntry {
    /// Replace non-finite sensor/state values so the inspector and CSV can
    /// never leak `NaN` or `inf` into the UI.
    fn sanitize(&mut self) {
        for value in &mut self.inputs {
            *value = finite_or_zero(*value);
        }
        for value in &mut self.outputs {
            *value = finite_or_zero(*value);
        }
        self.reward = finite_or_zero(self.reward);
        self.energy = finite_or_zero(self.energy);
        if !self.day.is_finite() {
            self.day = 0.0;
        }
    }
}

/// Last-action summary for the inspector card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TraceSummary {
    pub entries: usize,
    pub last_tick: Option<u64>,
    pub last_action: Option<u8>,
    pub last_reward: Option<f32>,
    /// Mean applied reward over the retained window.
    pub mean_reward: f32,
}

/// Fixed-capacity ring buffer for one being.
///
/// The backing allocation is made once, on the first push, at the full
/// `TRACE_CAP`. Subsequent pushes only overwrite a slot.
#[derive(Clone, Debug, Default)]
pub struct BeingTrace {
    entries: Vec<TraceEntry>,
    /// Index of the oldest entry once the ring is full.
    head: usize,
}

impl BeingTrace {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append one decision, dropping the oldest when the ring is full.
    #[inline]
    pub fn push(&mut self, mut entry: TraceEntry) {
        entry.sanitize();
        if self.entries.capacity() == 0 {
            // Warm-up allocation: never allocate again for this being.
            self.entries.reserve_exact(TRACE_CAP);
        }
        if self.entries.len() < TRACE_CAP {
            self.entries.push(entry);
        } else {
            self.entries[self.head] = entry;
            self.head = (self.head + 1) % TRACE_CAP;
        }
    }

    /// Chronological entries, oldest first. Reversing yields newest first.
    pub fn entries(&self) -> impl DoubleEndedIterator<Item = &TraceEntry> + ExactSizeIterator {
        let len = self.entries.len();
        let start = if len < TRACE_CAP { 0 } else { self.head };
        (0..len).map(move |offset| {
            let index = if len == 0 {
                0
            } else {
                (start + offset) % len
            };
            &self.entries[index]
        })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.head = 0;
    }

    /// Newest entry, if any.
    pub fn last(&self) -> Option<&TraceEntry> {
        let len = self.entries.len();
        if len == 0 {
            return None;
        }
        let index = if len < TRACE_CAP {
            len - 1
        } else {
            (self.head + TRACE_CAP - 1) % TRACE_CAP
        };
        self.entries.get(index)
    }

    fn last_mut(&mut self) -> Option<&mut TraceEntry> {
        let len = self.entries.len();
        if len == 0 {
            return None;
        }
        let index = if len < TRACE_CAP {
            len - 1
        } else {
            (self.head + TRACE_CAP - 1) % TRACE_CAP
        };
        self.entries.get_mut(index)
    }

    /// Record the reward that the brain actually received for the newest
    /// decision. Never fabricated: callers pass the real `apply_reward` value.
    pub fn set_last_reward(&mut self, reward: f32) {
        if let Some(entry) = self.last_mut() {
            entry.reward = finite_or_zero(reward);
        }
    }

    /// Add a later real reward (for example reproduction) to the newest
    /// decision without inventing anything.
    pub fn add_last_reward(&mut self, reward: f32) {
        if let Some(entry) = self.last_mut() {
            entry.reward = finite_or_zero(entry.reward + finite_or_zero(reward));
        }
    }

    pub fn summary(&self) -> TraceSummary {
        let entries = self.entries.len();
        let last = self.last();
        let mean_reward = if entries == 0 {
            0.0
        } else {
            let sum: f32 = self.entries().map(|entry| entry.reward).sum();
            finite_or_zero(sum / entries as f32)
        };
        TraceSummary {
            entries,
            last_tick: last.map(|entry| entry.tick),
            last_action: last.map(|entry| entry.action),
            last_reward: last.map(|entry| entry.reward),
            mean_reward,
        }
    }

    /// Bounded CSV export. Header plus at most [`TRACE_CAP`] rows.
    pub fn to_csv(&self) -> String {
        use std::fmt::Write as _;

        let mut csv = String::with_capacity(256 + self.entries.len() * 256);
        csv.push_str("tick,day,action,action_label,reward,energy,recurrent");
        for index in 0..NUM_INPUTS {
            let _ = write!(csv, ",in_{index}");
        }
        for index in 0..NUM_OUTPUTS {
            let _ = write!(csv, ",out_{index}");
        }
        csv.push('\n');

        for entry in self.entries() {
            let _ = write!(
                csv,
                "{},{:.5},{},{},{:.5},{:.3},{}",
                entry.tick,
                entry.day,
                entry.action,
                action_label(entry.action),
                entry.reward,
                entry.energy,
                u8::from(entry.recurrent),
            );
            for value in &entry.inputs {
                let _ = write!(csv, ",{value:.5}");
            }
            for value in &entry.outputs {
                let _ = write!(csv, ",{value:.5}");
            }
            csv.push('\n');
        }
        csv
    }

    /// Stream the same bounded CSV to a writer.
    pub fn write_csv<W: std::io::Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(self.to_csv().as_bytes())
    }
}

/// The strongest output drives the readable action label. Magnitudes are
/// compared because negative steering outputs are still real actions.
pub fn action_from_outputs(outputs: &[f32; NUM_OUTPUTS]) -> u8 {
    let mut best = 0u8;
    let mut best_magnitude = -1.0f32;
    for (index, value) in outputs.iter().enumerate() {
        let magnitude = finite_or_zero(*value).abs();
        if magnitude > best_magnitude {
            best_magnitude = magnitude;
            best = index as u8;
        }
    }
    best
}

/// Human-readable output/action name. Unknown indices never panic.
pub fn action_label(action: u8) -> &'static str {
    OUTPUT_LABELS
        .get(action as usize)
        .copied()
        .unwrap_or("Unknown")
}

/// Three strongest outputs (by magnitude), signed, largest first.
pub fn top_outputs(outputs: &[f32; NUM_OUTPUTS]) -> [(u8, f32); 3] {
    let mut indices = [0u8; 3];
    let mut magnitudes = [-1.0f32; 3];
    for (index, value) in outputs.iter().enumerate() {
        let magnitude = finite_or_zero(*value).abs();
        let mut slot = 3;
        for (candidate, threshold) in magnitudes.iter().enumerate() {
            if magnitude > *threshold {
                slot = candidate;
                break;
            }
        }
        if slot < 3 {
            for shift in (slot + 1..3).rev() {
                indices[shift] = indices[shift - 1];
                magnitudes[shift] = magnitudes[shift - 1];
            }
            indices[slot] = index as u8;
            magnitudes[slot] = magnitude;
        }
    }

    let mut top = [(0u8, 0.0f32); 3];
    for (slot, (index, magnitude)) in indices.iter().zip(magnitudes).enumerate() {
        top[slot] = if magnitude < 0.0 {
            (0, 0.0)
        } else {
            (*index, finite_or_zero(outputs[*index as usize]))
        };
    }
    top
}

#[inline]
fn finite_or_zero(value: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(tick: u64, action: u8, reward: f32) -> TraceEntry {
        let mut inputs = [0.0f32; NUM_INPUTS];
        let mut outputs = [0.0f32; NUM_OUTPUTS];
        for (index, value) in inputs.iter_mut().enumerate() {
            *value = tick as f32 * 0.01 + index as f32 * 0.001;
        }
        for (index, value) in outputs.iter_mut().enumerate() {
            *value = (index as f32 - tick as f32 * 0.02).sin();
        }
        TraceEntry {
            tick,
            day: tick as f64 * 0.25,
            inputs,
            outputs,
            action,
            reward,
            energy: 80.0 - (tick % 20) as f32,
            recurrent: tick % 2 == 0,
        }
    }

    #[test]
    fn trace_ring_is_bounded_and_keeps_newest() {
        let mut trace = BeingTrace::new();
        for tick in 0..(TRACE_CAP as u64 * 2 + 17) {
            trace.push(entry(tick, (tick % NUM_OUTPUTS as u64) as u8, 0.1));
        }
        assert_eq!(trace.len(), TRACE_CAP);
        assert_eq!(trace.entries().count(), TRACE_CAP);

        let first = trace.entries().next().unwrap();
        assert_eq!(first.tick, 113);
        assert_eq!(trace.last().unwrap().tick, 208);

        let ticks: Vec<u64> = trace.entries().map(|entry| entry.tick).collect();
        assert!(ticks.windows(2).all(|pair| pair[1] == pair[0] + 1));
    }

    #[test]
    fn trace_content_is_deterministic() {
        let build = || {
            let mut trace = BeingTrace::new();
            for tick in 0..(TRACE_CAP as u64 + 9) {
                trace.push(entry(tick, (tick % 7) as u8, (tick as f32 * 0.03).cos()));
            }
            trace
        };
        let a = build();
        let b = build();
        assert_eq!(a.len(), b.len());
        let a_entries: Vec<TraceEntry> = a.entries().copied().collect();
        let b_entries: Vec<TraceEntry> = b.entries().copied().collect();
        assert_eq!(a_entries, b_entries);
        assert_eq!(a.summary(), b.summary());
    }

    #[test]
    fn trace_reward_updates_only_the_newest_entry() {
        let mut trace = BeingTrace::new();
        trace.push(entry(10, 3, 0.0));
        trace.push(entry(11, 4, 0.0));
        trace.set_last_reward(0.75);
        assert_eq!(trace.entries().next().unwrap().reward, 0.0);
        assert_eq!(trace.last().unwrap().reward, 0.75);
        trace.add_last_reward(0.25);
        assert_eq!(trace.last().unwrap().reward, 1.0);
        assert_eq!(trace.summary().last_action, Some(4));
        assert_eq!(trace.summary().last_reward, Some(1.0));
        assert_eq!(trace.summary().last_tick, Some(11));
    }

    #[test]
    fn trace_csv_has_header_and_one_row_per_entry() {
        let mut trace = BeingTrace::new();
        for tick in 0..5 {
            trace.push(entry(tick, 2, 0.2));
        }
        let csv = trace.to_csv();
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 6);
        assert!(lines[0].starts_with("tick,day,action,action_label,reward,energy,recurrent"));
        let expected_columns = 7 + NUM_INPUTS + NUM_OUTPUTS;
        assert_eq!(lines[0].split(',').count(), expected_columns);
        assert!(lines.iter().all(|line| line.split(',').count() == expected_columns));

        trace.clear();
        let empty = trace.to_csv();
        assert_eq!(empty.lines().count(), 1);
        assert!(trace.is_empty());
    }

    #[test]
    fn trace_never_stores_nan_or_infinite() {
        let mut trace = BeingTrace::new();
        let mut bad = entry(1, 0, f32::NAN);
        bad.inputs[0] = f32::NAN;
        bad.inputs[1] = f32::INFINITY;
        bad.inputs[2] = f32::NEG_INFINITY;
        bad.outputs[0] = f32::NAN;
        bad.outputs[3] = f32::INFINITY;
        bad.energy = f32::NAN;
        bad.day = f64::NAN;
        trace.push(bad);
        trace.set_last_reward(f32::INFINITY);

        let stored = trace.last().unwrap();
        assert!(stored.inputs.iter().all(|value| value.is_finite()));
        assert!(stored.outputs.iter().all(|value| value.is_finite()));
        assert!(stored.reward.is_finite());
        assert!(stored.energy.is_finite());
        assert!(stored.day.is_finite());
        assert!(trace.summary().mean_reward.is_finite());
        let csv = trace.to_csv();
        assert!(!csv.contains("NaN"));
        assert!(!csv.contains("inf"));
    }

    #[test]
    fn trace_action_helpers_are_stable() {
        let mut outputs = [0.0f32; NUM_OUTPUTS];
        outputs[3] = 0.9;
        outputs[12] = -0.95;
        assert_eq!(action_from_outputs(&outputs), 12);
        assert_eq!(action_label(12), "Give/Share");
        assert_eq!(action_label(200), "Unknown");
        let top = top_outputs(&outputs);
        assert_eq!(top[0], (12, -0.95));
        assert_eq!(top[1], (3, 0.9));
        assert!(top[2].1.abs() <= top[1].1.abs());
    }
}
