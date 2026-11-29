//! Minimal deterministic research world for large agent populations.
//!
//! This module is deliberately independent of the renderer, the game
//! simulation and the UI. It provides only the *environment*: a fixed,
//! toroidal grid of food, hazards, water and barren ground. Agents live
//! outside the world; the world never owns or iterates over them, so queries
//! are O(1) and don't scale with population.
//!
//! Design constraints:
//!
//! * **Deterministic**: every field is generated from `seed` with a small
//!   integer hash (no `HashMap`, no floating-point-dependent iteration order).
//!   The same seed and size always produce the same world.
//! * **Bounded**: memory is exactly one `Vec<Cell>` of `width * height`
//!   entries. `tick` never grows anything and food is clamped to per-cell
//!   capacity, so arbitrarily long runs stay bounded.
//! * **Cheap queries**: `food_at`, `hazard_at`, `is_water`, `sense`, `eat` and
//!   the movement helpers are O(1).
//!
//! Terrain is a value-noise field: low-elevation cells become water, very
//! low-fertility land becomes barren, and the remaining cells grow food up to
//! their fertility-derived capacity. A separate noise field places hazards.
//!
//! Coordinate convention: `x` grows east, `y` grows south, heading `0` points
//! east and headings increase towards south (`PI / 2`). Out-of-range
//! coordinates wrap toroidally in every accessor.
//!
//! Energy rule: the world stores food only. [`LabWorld::eat`] is the *only*
//! operation that removes food from the grid, and it returns the removed
//! amount. Callers add that value to an agent's energy. Nothing else silently
//! converts food into energy.

/// Default grid width.
pub const DEFAULT_WIDTH: usize = 96;
/// Default grid height.
pub const DEFAULT_HEIGHT: usize = 96;
/// Default world seed.
pub const DEFAULT_SEED: u64 = 0x5eed_1ab0;
/// Default initial food density (fraction of each cell's capacity).
pub const DEFAULT_FOOD_DENSITY: f32 = 0.35;
/// Food is never stored above this per-cell value.
pub const FOOD_CAP: f32 = 1.0;
/// Maximum food an [`LabWorld::eat`] call can remove from one cell.
pub const BITE: f32 = 0.25;
/// Fraction of the remaining gap to capacity restored per unit of time.
pub const REGROW_RATE: f32 = 0.08;
/// Largest dimension accepted by [`LabWorld::new`], to keep memory bounded.
pub const MAX_DIM: usize = 4096;
/// Largest sensing radius used by [`LabWorld::sense`].
pub const MAX_SENSE_RADIUS: f32 = 64.0;

const WATER_FLAG: u8 = 1;
const BARREN_FLAG: u8 = 2;

/// One grid cell. Kept to 16 bytes so a full default world is ~144 KiB.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cell {
    food: f32,
    capacity: f32,
    hazard: f32,
    flags: u8,
}

impl Cell {
    #[inline]
    fn is_water(self) -> bool {
        self.flags & WATER_FLAG != 0
    }

    #[inline]
    fn is_barren(self) -> bool {
        self.flags & BARREN_FLAG != 0
    }
}

/// A deterministic, toroidal research environment.
#[derive(Clone, Debug)]
pub struct LabWorld {
    seed: u64,
    width: usize,
    height: usize,
    cells: Vec<Cell>,
}

impl Default for LabWorld {
    fn default() -> Self {
        Self::new(
            DEFAULT_SEED,
            DEFAULT_WIDTH,
            DEFAULT_HEIGHT,
            DEFAULT_FOOD_DENSITY,
        )
    }
}

impl LabWorld {
    /// Builds a world of `width x height` cells from `seed`.
    ///
    /// `food_density` is clamped to `0.0..=1.0` and scales every cell's
    /// initial food relative to its capacity. Dimensions are clamped to
    /// `1..=MAX_DIM`.
    pub fn new(seed: u64, width: usize, height: usize, food_density: f32) -> Self {
        let width = width.clamp(1, MAX_DIM);
        let height = height.clamp(1, MAX_DIM);
        let density = if food_density.is_finite() {
            food_density.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut cells = Vec::with_capacity(width * height);

        for y in 0..height {
            for x in 0..width {
                cells.push(generate_cell(seed, x as i32, y as i32, density));
            }
        }

        Self {
            seed,
            width,
            height,
            cells,
        }
    }

    /// World seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Grid width in cells.
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Grid height in cells.
    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Number of cells.
    #[inline]
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Wraps `(x, y)` into the grid.
    #[inline]
    pub fn wrap(&self, x: i32, y: i32) -> (i32, i32) {
        (
            x.rem_euclid(self.width as i32),
            y.rem_euclid(self.height as i32),
        )
    }

    #[inline]
    fn index(&self, x: i32, y: i32) -> usize {
        let (x, y) = self.wrap(x, y);
        y as usize * self.width + x as usize
    }

    /// Food currently stored at `(x, y)`, in `0.0..=FOOD_CAP`.
    #[inline]
    pub fn food_at(&self, x: i32, y: i32) -> f32 {
        self.cells[self.index(x, y)].food
    }

    /// Food capacity of `(x, y)`, in `0.0..=FOOD_CAP`. Water and barren cells
    /// have capacity zero.
    #[inline]
    pub fn capacity_at(&self, x: i32, y: i32) -> f32 {
        self.cells[self.index(x, y)].capacity
    }

    /// Hazard intensity at `(x, y)`, in `0.0..=1.0`.
    #[inline]
    pub fn hazard_at(&self, x: i32, y: i32) -> f32 {
        self.cells[self.index(x, y)].hazard
    }

    /// Whether `(x, y)` is water.
    #[inline]
    pub fn is_water(&self, x: i32, y: i32) -> bool {
        self.cells[self.index(x, y)].is_water()
    }

    /// Whether `(x, y)` is barren land.
    #[inline]
    pub fn is_barren(&self, x: i32, y: i32) -> bool {
        self.cells[self.index(x, y)].is_barren()
    }

    /// Total food in the world (f64 sum for stable long-run metrics).
    pub fn total_food(&self) -> f64 {
        self.cells.iter().map(|c| c.food as f64).sum()
    }

    /// Total food capacity in the world.
    pub fn total_capacity(&self) -> f64 {
        self.cells.iter().map(|c| c.capacity as f64).sum()
    }

    /// Removes up to [`BITE`] food from `(x, y)` and returns the amount
    /// removed. This is the only way food leaves the grid. Returns `0.0` for
    /// empty, water or barren cells.
    pub fn eat(&mut self, x: i32, y: i32) -> f32 {
        let idx = self.index(x, y);
        let cell = &mut self.cells[idx];
        let taken = cell.food.min(BITE).max(0.0);
        cell.food -= taken;
        if cell.food < 0.0 {
            cell.food = 0.0;
        }
        taken
    }

    /// Advances food regrowth by `dt` (same time units as [`REGROW_RATE`]).
    ///
    /// Each fertile cell approaches its capacity exponentially. `dt <= 0`,
    /// NaN and infinite values are ignored. Hazards are static.
    pub fn tick(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(60.0);
        // Precompute the per-tick recovery fraction once.
        let k = 1.0 - (-REGROW_RATE * dt).exp();
        for cell in &mut self.cells {
            if cell.capacity > 0.0 {
                let gap = cell.capacity - cell.food;
                if gap > 0.0 {
                    cell.food = (cell.food + gap * k).min(cell.capacity);
                }
            }
        }
    }

    /// Eight bounded sensor values for an agent at `(x, y)` facing `heading`
    /// (radians) with the given sensing `radius` (cells):
    ///
    /// `[food_here, food_ahead, grad_n, grad_s, grad_e, grad_w, hazard, water]`
    ///
    /// Food/gradient values are normalised to `0.0..=1.0` (`grad_*` is the
    /// signed difference from `food_here`, so `-1.0..=1.0`). `hazard` is the
    /// hazard at the agent's cell; `water` is `1.0` on water and `0.0`
    /// otherwise. Every value is finite.
    pub fn sense(&self, x: i32, y: i32, heading: f32, radius: f32) -> [f32; 8] {
        let (cx, cy) = self.wrap(x, y);
        let d = if radius.is_finite() {
            radius.clamp(1.0, MAX_SENSE_RADIUS)
        } else {
            1.0
        };
        let probe = d.round().max(1.0) as i32;
        let heading = if heading.is_finite() { heading } else { 0.0 };
        let (sin_h, cos_h) = heading.sin_cos();

        let here = self.food_at(cx, cy).clamp(0.0, FOOD_CAP);
        let ahead = self
            .food_at(
                (cx as f32 + cos_h * d).round() as i32,
                (cy as f32 + sin_h * d).round() as i32,
            )
            .clamp(0.0, FOOD_CAP);

        let north = self.food_at(cx, cy - probe).clamp(0.0, FOOD_CAP);
        let south = self.food_at(cx, cy + probe).clamp(0.0, FOOD_CAP);
        let east = self.food_at(cx + probe, cy).clamp(0.0, FOOD_CAP);
        let west = self.food_at(cx - probe, cy).clamp(0.0, FOOD_CAP);

        [
            here,
            ahead,
            (north - here).clamp(-1.0, 1.0),
            (south - here).clamp(-1.0, 1.0),
            (east - here).clamp(-1.0, 1.0),
            (west - here).clamp(-1.0, 1.0),
            self.hazard_at(cx, cy).clamp(0.0, 1.0),
            if self.is_water(cx, cy) { 1.0 } else { 0.0 },
        ]
    }

    /// Moves an agent at `(x, y)` along `heading` by `distance` cells,
    /// wrapping at the grid edges. Non-finite inputs are treated as zero.
    pub fn step_agent_move(&self, x: i32, y: i32, heading: f32, distance: f32) -> (i32, i32) {
        let distance = if distance.is_finite() {
            distance.clamp(-(MAX_DIM as f32), MAX_DIM as f32)
        } else {
            0.0
        };
        let heading = if heading.is_finite() { heading } else { 0.0 };
        let (sin_h, cos_h) = heading.sin_cos();
        let nx = x as f32 + cos_h * distance;
        let ny = y as f32 + sin_h * distance;
        self.wrap(nx.round() as i32, ny.round() as i32)
    }

    /// Moves at most `max_step` cells from `(x, y)` towards `(tx, ty)`,
    /// choosing the shortest toroidal direction. Returns the new position.
    pub fn step_toward(&self, x: i32, y: i32, tx: i32, ty: i32, max_step: f32) -> (i32, i32) {
        let (x, y) = self.wrap(x, y);
        let (tx, ty) = self.wrap(tx, ty);
        let max_step = if max_step.is_finite() {
            max_step.max(0.0).min(MAX_DIM as f32)
        } else {
            0.0
        };
        let mut dx = (tx - x) as f32;
        let mut dy = (ty - y) as f32;
        let w = self.width as f32;
        let h = self.height as f32;
        if dx > w * 0.5 {
            dx -= w;
        } else if dx < -w * 0.5 {
            dx += w;
        }
        if dy > h * 0.5 {
            dy -= h;
        } else if dy < -h * 0.5 {
            dy += h;
        }
        let dist = (dx * dx + dy * dy).sqrt();
        if dist <= max_step || dist <= f32::EPSILON {
            return (tx, ty);
        }
        let scale = max_step / dist;
        self.wrap(
            (x as f32 + dx * scale).round() as i32,
            (y as f32 + dy * scale).round() as i32,
        )
    }

    /// Read-only access to a cell, exposed for analysis/tests.
    #[cfg(test)]
    fn cell(&self, x: i32, y: i32) -> Cell {
        self.cells[self.index(x, y)]
    }
}

// ---------------------------------------------------------------------------
// Deterministic field generation
// ---------------------------------------------------------------------------

const FERT_SEED: u64 = 0x9e37_79b9_7f4a_7c15;
const ELEV_SEED: u64 = 0xc2b2_ae3d_27d4_eb4f;
const HAZARD_SEED: u64 = 0x1656_67b1_9e37_79f9;

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn hash2(seed: u64, x: i32, y: i32) -> u64 {
    let mut h = seed;
    h ^= (x as i64 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= (y as i64 as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    mix64(h)
}

#[inline]
fn rand01(seed: u64, x: i32, y: i32) -> f32 {
    // Top 24 random bits -> exactly representable f32 in [0, 1).
    (hash2(seed, x, y) >> 40) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn value_noise(seed: u64, x: f32, y: f32) -> f32 {
    let xf = x.floor();
    let yf = y.floor();
    let x0 = xf as i32;
    let y0 = yf as i32;
    let tx = smoothstep(x - xf);
    let ty = smoothstep(y - yf);

    let v00 = rand01(seed, x0, y0);
    let v10 = rand01(seed, x0 + 1, y0);
    let v01 = rand01(seed, x0, y0 + 1);
    let v11 = rand01(seed, x0 + 1, y0 + 1);

    lerp(lerp(v00, v10, tx), lerp(v01, v11, tx), ty)
}

/// Fractal value noise in `0.0..=1.0`.
fn fbm(seed: u64, x: f32, y: f32, octaves: u32) -> f32 {
    let mut freq = 1.0;
    let mut amp = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for _ in 0..octaves.max(1) {
        sum += value_noise(seed, x * freq, y * freq) * amp;
        norm += amp;
        freq *= 2.0;
        amp *= 0.5;
    }
    (sum / norm).clamp(0.0, 1.0)
}

fn generate_cell(seed: u64, x: i32, y: i32, density: f32) -> Cell {
    let fx = x as f32;
    let fy = y as f32;

    let elevation = fbm(seed ^ ELEV_SEED, fx * 0.070, fy * 0.070, 3);
    let fertility_noise = fbm(seed ^ FERT_SEED, fx * 0.105 + 17.3, fy * 0.105 - 9.1, 4);
    let hazard_noise = fbm(seed ^ HAZARD_SEED, fx * 0.135 - 5.7, fy * 0.135 + 3.2, 3);

    let water = elevation < 0.22;
    let barren = !water && fertility_noise < 0.28;

    let mut flags = 0u8;
    if water {
        flags |= WATER_FLAG;
    }
    if barren {
        flags |= BARREN_FLAG;
    }

    // Fertility ramps up smoothly above the barren threshold; water and
    // barren cells hold no food at all.
    let fertility = if water || barren {
        0.0
    } else {
        smoothstep(((fertility_noise - 0.28) / 0.72).clamp(0.0, 1.0))
    };
    let capacity = (fertility * FOOD_CAP).clamp(0.0, FOOD_CAP);
    let food = (density * capacity).clamp(0.0, capacity);

    // Hazards live on land only, and stay in 0..=1.
    let hazard = if water {
        0.0
    } else {
        smoothstep(((hazard_noise - 0.55) / 0.30).clamp(0.0, 1.0)).clamp(0.0, 1.0)
    };

    Cell {
        food,
        capacity,
        hazard,
        flags,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn deterministic_generation() {
        let a = LabWorld::new(42, 40, 24, 0.5);
        let b = LabWorld::new(42, 40, 24, 0.5);
        assert_eq!(a.cells.len(), 40 * 24);
        assert_eq!(a.cells, b.cells);
        assert_eq!(a.total_food(), b.total_food());
        assert_eq!(a.total_capacity(), b.total_capacity());

        // Different seeds should cover different terrain.
        let c = LabWorld::new(43, 40, 24, 0.5);
        assert_ne!(
            a.cells.iter().map(|c| c.flags).collect::<Vec<_>>(),
            c.cells.iter().map(|c| c.flags).collect::<Vec<_>>()
        );
    }

    #[test]
    fn generation_is_bounded_and_has_all_terrain() {
        let w = LabWorld::new(7, 64, 64, 0.5);
        let mut water = 0;
        let mut barren = 0;
        let mut fertile = 0;
        for y in 0..64 {
            for x in 0..64 {
                let c = w.cell(x, y);
                assert!(c.food.is_finite() && c.capacity.is_finite() && c.hazard.is_finite());
                assert!(c.food >= 0.0 && c.food <= c.capacity + 1e-6);
                assert!(c.capacity >= 0.0 && c.capacity <= FOOD_CAP);
                assert!(c.hazard >= 0.0 && c.hazard <= 1.0);
                if c.is_water() {
                    water += 1;
                    assert!(!c.is_barren());
                    assert_eq!(c.capacity, 0.0);
                    assert_eq!(c.food, 0.0);
                } else if c.is_barren() {
                    barren += 1;
                    assert_eq!(c.capacity, 0.0);
                } else {
                    fertile += 1;
                    assert!(c.capacity > 0.0);
                }
            }
        }
        assert!(water > 0, "expected some water");
        assert!(barren > 0, "expected some barren land");
        assert!(fertile > 0, "expected some fertile land");
    }

    #[test]
    fn regrowth_is_deterministic_and_bounded() {
        let mut a = LabWorld::new(11, 32, 32, 0.0);
        let mut b = LabWorld::new(11, 32, 32, 0.0);
        // Start from empty food, then let both worlds regrow identically.
        assert_eq!(a.total_food(), 0.0);
        for _ in 0..120 {
            a.tick(0.25);
            b.tick(0.25);
        }
        assert_eq!(a.cells, b.cells);
        assert!(a.total_food() > 0.0);
        assert!(a.total_food() <= a.total_capacity() + 1e-3);
        for c in &a.cells {
            assert!(c.food.is_finite());
            assert!(c.food >= 0.0 && c.food <= c.capacity + 1e-6);
        }

        // More time never decreases food, and capacity is a hard ceiling.
        let before = a.total_food();
        a.tick(10_000.0);
        assert!(a.total_food() >= before);
        assert!(a.total_food() <= a.total_capacity() + 1e-3);
    }

    #[test]
    fn food_leaves_only_through_eat() {
        let mut w = LabWorld::new(3, 24, 24, 0.9);
        let before = w.total_food();
        assert!(before > 0.0);

        let eaten = w.eat(5, 6);
        assert!(eaten > 0.0 && eaten <= BITE);
        let after = w.total_food();
        assert!(approx((before - after) as f32, eaten, 1e-4));

        // Draining a cell yields at most BITE per call and never negative.
        let mut drained = eaten;
        for _ in 0..100 {
            let again = w.eat(5, 6);
            assert!(again >= 0.0 && again <= BITE);
            drained += again;
            if again == 0.0 {
                break;
            }
        }
        assert!(w.food_at(5, 6) >= 0.0);
        assert!(w.food_at(5, 6) <= 1e-6);
        assert!(drained <= 1.0);

        // Regrowth does not remove food, and tick alone cannot create energy.
        let before_tick = w.total_food();
        w.tick(1.0);
        assert!(w.total_food() >= before_tick);

        // Out-of-range coordinates address the wrapped cell.
        assert_eq!(w.food_at(-19, -18), w.food_at(5, 6));
    }

    #[test]
    fn hazard_and_water_flags_are_consistent() {
        let w = LabWorld::new(99, 48, 48, 0.5);
        for y in -48..96 {
            for x in -48..96 {
                let (wx, wy) = w.wrap(x, y);
                assert_eq!(w.food_at(x, y), w.food_at(wx, wy));
                assert_eq!(w.hazard_at(x, y), w.hazard_at(wx, wy));
                assert_eq!(w.is_water(x, y), w.is_water(wx, wy));
            }
        }
        for y in 0..48 {
            for x in 0..48 {
                let c = w.cell(x, y);
                if c.is_water() {
                    assert!(!w.is_barren(x, y));
                    assert_eq!(w.hazard_at(x, y), 0.0);
                }
                assert!(w.hazard_at(x, y) >= 0.0 && w.hazard_at(x, y) <= 1.0);
            }
        }
    }

    #[test]
    fn sensors_are_finite_and_bounded() {
        let w = LabWorld::new(2024, 40, 40, 0.6);
        let radii = [0.0f32, 1.0, 2.5, 7.0, 1000.0, f32::NAN];
        let headings = [
            0.0f32,
            0.7,
            1.570_796_3,
            -2.0,
            6.28,
            f32::INFINITY,
            f32::NAN,
        ];
        for y in -40..80 {
            for x in -40..80 {
                for (i, h) in headings.iter().enumerate() {
                    let s = w.sense(x, y, *h, radii[i % radii.len()]);
                    for (k, v) in s.iter().enumerate() {
                        assert!(v.is_finite(), "sensor {k} not finite: {v}");
                    }
                    assert!((0.0..=1.0).contains(&s[0]));
                    assert!((0.0..=1.0).contains(&s[1]));
                    for v in &s[2..6] {
                        assert!((-1.0..=1.0).contains(v));
                    }
                    assert!((0.0..=1.0).contains(&s[6]));
                    assert!(s[7] == 0.0 || s[7] == 1.0);
                }
            }
        }
    }

    #[test]
    fn sensor_ahead_follows_heading_and_toroid() {
        // A one-row world makes wrapping unambiguous.
        let mut w = LabWorld::new(5, 8, 1, 0.0);
        w.cell_mut_for_test(3, 0).food = FOOD_CAP;
        // Heading east from x=2, radius 1 reaches the food at x=3.
        let s = w.sense(2, 0, 0.0, 1.0);
        assert!(approx(s[1], FOOD_CAP, 1e-5));
        // Heading west from x=0, radius 1 wraps to x=7 (no food).
        let s = w.sense(0, 0, std::f32::consts::PI, 1.0);
        assert!(approx(s[1], 0.0, 1e-6));
        // Heading west from x=4 wraps to x=3 (food).
        let s = w.sense(4, 0, std::f32::consts::PI, 1.0);
        assert!(approx(s[1], FOOD_CAP, 1e-5));
    }

    #[test]
    fn toroidal_wrap_and_movement() {
        let w = LabWorld::new(1, 16, 10, 0.5);
        assert_eq!(w.wrap(-1, -1), (15, 9));
        assert_eq!(w.wrap(16, 10), (0, 0));
        assert_eq!(w.wrap(17, -1), (1, 9));

        // One step east from the last column wraps to column zero.
        assert_eq!(w.step_agent_move(15, 4, 0.0, 1.0), (0, 4));
        // One step west from column zero wraps to the last column.
        assert_eq!(
            w.step_agent_move(0, 4, std::f32::consts::PI, 1.0),
            (15, 4)
        );
        // Movement is deterministic and non-finite input is inert.
        assert_eq!(
            w.step_agent_move(3, 3, 1.0, 2.0),
            w.step_agent_move(3, 3, 1.0, 2.0)
        );
        assert_eq!(w.step_agent_move(3, 3, f32::NAN, 5.0), (8, 3));

        // Walking around the long way is the shortest path and stays wrapped.
        let (nx, ny) = w.step_toward(15, 9, 0, 0, 3.0);
        assert!(nx >= 0 && nx < 16 && ny >= 0 && ny < 10);
    }

    #[test]
    fn long_run_stays_bounded() {
        let mut w = LabWorld::new(77, 48, 48, 0.4);
        let cap = w.total_capacity();
        let hazards: Vec<f32> = w.cells.iter().map(|c| c.hazard).collect();
        for step in 0..5_000u32 {
            w.tick(0.05);
            if step % 7 == 0 {
                // Harvest a fixed pattern of cells, wrapping around.
                let x = (step as i32 * 13) % 48;
                let y = (step as i32 * 7) % 48;
                let _ = w.eat(x, y);
            }
            let food = w.total_food();
            assert!(food.is_finite());
            assert!(food >= 0.0);
            assert!(food <= cap + 1e-2);
        }
        for (i, c) in w.cells.iter().enumerate() {
            assert!(c.food.is_finite() && c.food >= 0.0 && c.food <= c.capacity + 1e-6);
            assert_eq!(c.hazard, hazards[i], "hazards are static");
        }
        assert_eq!(w.cells.len(), w.cell_count());
    }

    #[test]
    fn zero_food_density_starts_empty_but_can_regrow() {
        let mut w = LabWorld::new(8, 32, 32, 0.0);
        assert_eq!(w.total_food(), 0.0);
        w.tick(0.0);
        w.tick(-1.0);
        w.tick(f32::NAN);
        assert_eq!(w.total_food(), 0.0);
        w.tick(1.0);
        assert!(w.total_food() > 0.0);
    }
}

#[cfg(test)]
impl LabWorld {
    fn cell_mut_for_test(&mut self, x: i32, y: i32) -> &mut Cell {
        let idx = self.index(x, y);
        &mut self.cells[idx]
    }
}
