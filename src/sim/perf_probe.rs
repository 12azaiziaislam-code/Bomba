//! Test-only phase timing used by the 2,500-citizen benchmark.
//!
//! This is compiled only under `cfg(test)` and records the current thread's
//! lap times. Rayon work is timed as one enclosing lap on the calling thread.

use std::cell::RefCell;
use std::time::Instant;

thread_local! {
    static PHASES: RefCell<Vec<(&'static str, f64)>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn reset() {
    PHASES.with(|phases| phases.borrow_mut().clear());
}

pub(crate) fn add(name: &'static str, start: Instant) {
    let ms = start.elapsed().as_secs_f64() * 1_000.0;
    add_ms(name, ms);
}

/// Record an already-measured duration. Used by inner loops that accumulate
/// many small sections into local buckets before one probe update per frame.
pub(crate) fn add_ms(name: &'static str, ms: f64) {
    PHASES.with(|phases| {
        let mut phases = phases.borrow_mut();
        if let Some(row) = phases.iter_mut().find(|row| row.0 == name) {
            row.1 += ms;
        } else {
            phases.push((name, ms));
        }
    });
}

pub(crate) fn lap(name: &'static str, start: &mut Instant) {
    let now = Instant::now();
    add(name, *start);
    *start = now;
}

pub(crate) fn snapshot() -> Vec<(&'static str, f64)> {
    PHASES.with(|phases| phases.borrow().clone())
}
